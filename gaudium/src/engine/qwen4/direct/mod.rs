//! Standalone Qwen4-35B-A3B BF16 decode and validation on Direct-SCAL.
//! Generation owns the complete checkpoint and caches. The smaller replay
//! tools read tensor captures from separate processes. No address survives
//! the end of a device session.
mod abi;
mod combine;
mod dag;
pub(in crate::engine) mod decode;
#[cfg(feature = "rapid-family")]
pub(crate) use decode::rapid;
mod device;
mod experts;
mod fp8;
pub(crate) mod group;
mod hc;
mod host;
pub(crate) mod nic_profile;
mod options;
mod point;
pub(super) mod prefix;
mod resident;
mod sequence;
pub(crate) mod shortlist;
mod v5;
mod values;
mod weights;
mod wide_prompt;
pub mod batch_worker;
/// The worker hosts the Qwen 3 engine too, so it lives above the families; this name stays for the callers that start it.
pub(crate) use crate::engine::direct_worker as worker;

pub(super) use crate::engine::direct_abi::Pinned as Program;
use crate::engine::direct_experts::rows;
pub use replay::{prefill_commit_asked, prefill_commit_env};
pub(crate) use replay::PREFILL_COMMIT_ENV;
pub use decode::{load, load_with_profile, validate_sampler};
pub(crate) use decode::{admit_load, load_calibrator, resolve_formats, serving_bytes};
#[cfg(test)]
pub(crate) use decode::{add_tower, fp8_request};
#[cfg(test)]
pub(crate) use multi::live::{draft_headers, draft_headers_with};
pub use nic_profile::nic_profile;
pub use experts::{replay_dag, replay_experts};
pub use options::Options;
pub use v5::replay_v5_experts;
pub use v5::head::replay_v5_readout;
pub mod planner;

use crate::sha256::sha256_hex;
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use g2cf_exec::packets::{self, Group, Job};
use g2cf_mme_desc::{Gemm, CMD_COMMIT, K, N};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

const EXPERTS: usize = 8;
const PROGRAMS: usize = 2 * EXPERTS;
const BANK_BYTES: u64 = (EXPERTS * MATRIX) as u64;
const ROW: usize = 2 * K as usize;
const OUT: usize = 2 * N as usize;
const MATRIX: usize = ROW * N as usize;
const PAYLOAD: usize = ROW + EXPERTS * (MATRIX + OUT);
const ACT: usize = OUT / 2;
const DOWN: usize = ACT * K as usize;
const EXTRA: usize = EXPERTS * (DOWN + ACT + ROW);
const EXPERT_MAGIC: &[u8; 8] = b"Q4W12\x02\0\0";
const HEADER: usize = EXPERT_MAGIC.len() + 64;
const PAGE: u64 = 4096;
const POISON: u8 = 0xa5;

// TODO(proof #1217): Only complete, finite BF16 operands at the pinned geometry enter replay.
fn validate(input: &[u8], weights: &[u8], expected: &[u8]) -> Result<(), String> {
    if (input.len(), weights.len(), expected.len()) != (ROW, EXPERTS * MATRIX, EXPERTS * OUT) {
        return Err("Qwen4 expert capture has the wrong geometry".into());
    }
    finite(&[input, weights, expected])
}

fn finite(parts: &[&[u8]]) -> Result<(), String> {
    for bytes in parts {
        // (a block without an early way out is checked many values at a time)
        if bytes
            .as_chunks::<2>()
            .0
            .chunks(4096)
            .any(|block| block.iter().fold(false, |bad, b| bad | (u16::from_le_bytes(*b) & 0x7f80 == 0x7f80)))
        {
            return Err("nonfinite BF16 data in Direct-SCAL Qwen4".into());
        }
    }
    Ok(())
}

/// [`finite`] of one piece of a weight on its way to the card.
fn finite_piece(piece: &[u8]) -> Result<(), String> {
    finite(&[piece])
}

fn save_private(path: &Path, magic: &[u8; 8], payload: &[u8], what: &str) -> Result<(), String> {
    let hash = sha256_hex(payload);
    // Captures contain prompt-derived activations and may include checkpoint bytes.
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("create new Qwen4 capture: {e}"))?;
    file.write_all(magic)
        .and_then(|_| file.write_all(hash.as_bytes()))
        .and_then(|_| file.write_all(payload))
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("write Qwen4 capture: {e}"))?;
    eprintln!("[gaudium] captured Qwen4 BF16 {what}, SHA-256 {hash}");
    Ok(())
}

fn read_capture(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open expert capture: {e}"))?;
    decode_capture(file)
}

fn decode_capture(file: impl Read) -> Result<Vec<u8>, String> {
    let size = HEADER + PAYLOAD + EXTRA + combine::SIZE;
    let mut data = Vec::with_capacity(size + 1);
    file.take(size as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("read expert capture: {e}"))?;
    if !data.starts_with(EXPERT_MAGIC)
        || data.len() != size
        || &data[EXPERT_MAGIC.len()..HEADER] != sha256_hex(&data[HEADER..]).as_bytes()
    {
        return Err("invalid expert capture version, size or SHA-256".into());
    }
    let (x, w, y) = tensors(&data);
    validate(x, w, y)?;
    let (bf16, tail) = data[HEADER + PAYLOAD..].split_at(EXTRA);
    finite(&[bf16])?;
    combine::validate(tail)?;
    Ok(data)
}

fn tensors(data: &[u8]) -> (&[u8], &[u8], &[u8]) {
    let (x, rest) = data[HEADER..HEADER + PAYLOAD].split_at(ROW);
    let (w, y) = rest.split_at(EXPERTS * MATRIX);
    (x, w, y)
}

/// The whole SRAM, the command pages and the HBM weight bank of one session.
#[derive(Clone, Copy)]
struct Memory {
    sram: Span,
    pages: Span,
    weights: Span,
}

impl Memory {
    // TODO(proof #1217): The data pool cannot overlap any byte of the executable pages.
    fn new(sram: Span, pages: Span, weights: Span) -> Result<Self, String> {
        if sram
            != Arena::sram(SRAM_BYTES)
                .map_err(|e| e.to_string())?
                .backing()
            || pages.bytes() != PROGRAMS as u64 * PAGE
            || weights.bytes() != BANK_BYTES
            || [pages, weights]
                .iter()
                .any(|b| b.address() % PAGE != 0 || Arena::hbm(b.address(), b.bytes()).is_err())
            || (weights.address() < pages.address() + pages.bytes()
                && pages.address() < weights.address() + weights.bytes())
        {
            return Err("invalid or overlapping command and weight banks".into());
        }
        Ok(Self {
            sram,
            pages,
            weights,
        })
    }
}

// TODO(proof #1217): Two complete engine programs, one WD and the per-engine ECB lists fit a single page.
// Pinned G2CFirm direct MME layout, Tier A. The static and dynamic fetches
// share the command page. A program length describes one engine.
fn mme_page(page: Span, gemm: &Gemm, signals: u32) -> Result<(Job, Vec<u8>), String> {
    if gemm.tile_count() != 1 {
        return Err("expected a single activation".into());
    }
    if page.bytes() != PAGE || !page.address().is_multiple_of(PAGE) || signals != 4 {
        return Err("invalid single-activation MME page".into());
    }
    let mut image = vec![0; PAGE as usize];
    let mut put = |offset: usize, words: &[u32], size: usize| -> Result<(), String> {
        if words.len() * 4 != size || offset + size > image.len() {
            return Err("unexpected MME command length".into());
        }
        for (dst, word) in image[offset..offset + size].chunks_exact_mut(4).zip(words) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    };
    for engine in 0..2 {
        let desc = gemm.descriptor(0, engine, 0).map_err(|e| e.to_string())?;
        let program = packets::mme_program(desc.words()).map_err(|e| e.to_string())?;
        put(engine as usize * 736, &program, 736)?;
    }
    put(2048, &packets::mme_context(CMD_COMMIT), 36)?;
    put(
        2304,
        &packets::mme_ecb(736, true).map_err(|e| e.to_string())?,
        768,
    )?;
    let program = page.address();
    let job = Job {
        group: Group::Mme,
        program,
        program_bytes: 736,
        context: Some(program + 2048),
        ecb: (program + 2304) as u32,
        per_engine: true,
        completions: signals,
    };
    Ok((job, image))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_accepts_only_the_owned_disjoint_pools() {
        let s = Arena::sram(SRAM_BYTES).unwrap().backing();
        let hbm = |at, bytes| Arena::hbm(at, bytes).unwrap().backing();
        let pages = hbm(0x1001_6000_5200_0000, PROGRAMS as u64 * PAGE);
        let weights = hbm(0x1001_6000_6000_0000, BANK_BYTES);
        Memory::new(s, pages, weights).unwrap();
        assert!(Memory::new(pages, s, weights).is_err());
        assert!(Memory::new(s, pages.subspan(1, 7 * PAGE).unwrap(), weights).is_err());
        assert!(Memory::new(s.subspan(0, SRAM_BYTES - 2048).unwrap(), pages, weights).is_err());
        let overlap = weights
            .subspan(BANK_BYTES - pages.bytes(), pages.bytes())
            .unwrap();
        assert!(Memory::new(s, overlap, weights).is_err());
        assert!(Memory::new(s, pages, weights.subspan(0, BANK_BYTES - 1).unwrap()).is_err());
    }

    #[test]
    fn a_command_page_holds_both_engines_of_one_activation() {
        let s = Arena::sram(SRAM_BYTES).unwrap().backing();
        let page = Arena::hbm(0x1001_6000_5200_0000, PAGE).unwrap().backing();
        let at = |mib: u64| s.address() + (mib << 20);
        let gemm = Gemm::new(1, g2cf_mme_desc::Input::Bf16, at(0), at(8), at(16)).unwrap();
        let (job, image) = mme_page(page, &gemm, 4).unwrap();
        assert_eq!(job.program, page.address());
        assert_eq!(job.context, Some(job.program + 2048));
        assert_eq!(job.ecb, (job.program + 2304) as u32);
        assert_eq!(image.len(), PAGE as usize);
        assert_ne!(&image[..736], &image[736..1472]);
        assert!(mme_page(page, &gemm, 2).is_err());
        assert!(mme_page(page.subspan(0, PAGE / 2).unwrap(), &gemm, 4).is_err());
    }

    #[test]
    fn rejects_short_or_old_capture_before_acquiring_a_device() {
        use std::io::Cursor;
        // (version 1 held the first projection only, and nothing reads it any more)
        let payload = vec![0u8; PAYLOAD];
        let old = [b"Q4W12\x01\0\0".as_slice(), sha256_hex(&payload).as_bytes(), &payload].concat();
        for data in [
            b"".as_slice(),
            EXPERT_MAGIC.as_slice(),
            &[0u8; HEADER + 1],
            &old,
        ] {
            assert!(decode_capture(Cursor::new(data)).is_err());
        }
    }

    #[test]
    fn capture_tensors_need_the_pinned_geometry_and_finite_values() {
        let mut weights = vec![0; EXPERTS * MATRIX];
        let expected = vec![0; EXPERTS * OUT];
        validate(&[0; ROW], &weights, &expected).unwrap();
        assert!(validate(&[], &weights, &expected).is_err());
        weights[..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(validate(&[0; ROW], &weights, &expected).is_err());
    }
}

mod draft;
pub(in crate::engine) mod replay;
pub mod multi;
