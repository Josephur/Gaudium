//! Standalone Qwen4-35B-A3B BF16 decode and validation on Direct-SCAL.
//! Generation owns the complete checkpoint and caches. The smaller replay
//! tools read tensor captures from separate processes. No address survives
//! the end of a device session.
mod abi;
pub(crate) mod capture;
mod combine;
mod dag;
pub(in crate::engine) mod decode;
#[cfg(feature = "rapid-family")]
pub(crate) use decode::rapid;
pub(crate) mod device;
mod experts;
mod fp8;
pub(crate) mod group;
mod hc;
mod host;
mod hot;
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
pub use decode::{load, load_with_options, load_with_profile, load_with_readout, validate_sampler};
pub(crate) use decode::{admit_load, admit_worker, resolve_formats, serving_bytes};
#[cfg(test)]
pub(crate) use decode::{add_tower, fp8_request};
#[cfg(test)]
pub(crate) use multi::live::{draft_headers, draft_headers_with};
pub use nic_profile::nic_profile;
pub use experts::{replay_dag, replay_experts};
pub use hot::{replay_hc, replay_hot};
pub use options::Options;
pub use v5::replay_v5_experts;
pub use v5::head::replay_v5_readout;
pub mod planner;

use crate::synapse::recipe_cache::sha256_hex;
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use g2cf_exec::packets::{self, Group, Job};
use g2cf_mme_desc::{Gemm, Input, CMD_COMMIT, K, N, TILE_ROWS};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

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
const MAGIC: &[u8; 8] = b"Q4W12\x01\0\0";
const HEADER: usize = MAGIC.len() + 64;
const PAGE: u64 = 4096;
const POISON: u8 = 0xa5;

// TODO(rusty-bends-overhaul): Only complete, finite BF16 operands at the pinned geometry enter replay.
fn validate(input: &[u8], weights: &[u8], expected: &[u8]) -> Result<(), String> {
    if (input.len(), weights.len(), expected.len()) != (ROW, EXPERTS * MATRIX, EXPERTS * OUT) {
        return Err("Qwen4 W12 capture has the wrong geometry".into());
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

pub(crate) fn write_capture(path: &Path, parts: [&[u8]; 7]) -> Result<(), String> {
    let [input, weights, expected, down, act, y, tail] = parts;
    combine::validate(tail)?;
    validate(input, weights, expected)?;
    if (down.len(), act.len(), y.len()) != (EXPERTS * DOWN, EXPERTS * ACT, EXPERTS * ROW) {
        return Err("invalid BF16 expert capture extent".into());
    }
    finite(&[down, act, y])?;
    let payload = parts.concat();
    save_private(
        path,
        EXPERT_MAGIC,
        &payload,
        "W12/SwiGLU/W3, 8 active experts",
    )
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
    let file = File::open(path).map_err(|e| format!("open W12 capture: {e}"))?;
    decode_capture(file)
}

fn decode_capture(file: impl Read) -> Result<Vec<u8>, String> {
    let mut data = Vec::with_capacity(HEADER + PAYLOAD + EXTRA + combine::SIZE + 1);
    file.take((HEADER + PAYLOAD + EXTRA + combine::SIZE + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|e| format!("read W12 capture: {e}"))?;
    let v1 = data.starts_with(MAGIC) && data.len() == HEADER + PAYLOAD;
    let v2 =
        data.starts_with(EXPERT_MAGIC) && data.len() == HEADER + PAYLOAD + EXTRA + combine::SIZE;
    if !(v1 || v2) || &data[MAGIC.len()..HEADER] != sha256_hex(&data[HEADER..]).as_bytes() {
        return Err("invalid W12 capture version, size or SHA-256".into());
    }
    let (x, w, y) = tensors(&data);
    validate(x, w, y)?;
    if v2 {
        let (bf16, tail) = data[HEADER + PAYLOAD..].split_at(EXTRA);
        finite(&[bf16])?;
        combine::validate(tail)?;
    }
    Ok(data)
}

fn tensors(data: &[u8]) -> (&[u8], &[u8], &[u8]) {
    let (x, rest) = data[HEADER..HEADER + PAYLOAD].split_at(ROW);
    let (w, y) = rest.split_at(EXPERTS * MATRIX);
    (x, w, y)
}

// Preserve every BF16 bit. Wave stores B as N contiguous rows of K, the
// pinned direct descriptor consumes K contiguous rows of N.
fn transpose(source: &[u8]) -> Vec<u8> {
    transpose_bf16(source, ROW, OUT)
}

fn transpose_bf16(source: &[u8], row: usize, out_row: usize) -> Vec<u8> {
    debug_assert_eq!(source.len(), row * out_row / 2);
    let mut out = vec![0; source.len()];
    for (n, row) in source.chunks_exact(row).enumerate() {
        for (k, pair) in row.chunks_exact(2).enumerate() {
            let dst = k * out_row + 2 * n;
            out[dst..dst + 2].copy_from_slice(pair);
        }
    }
    out
}

/// The only accepted data placements are the two full banks we allocated.
/// Program indices 0..8 read SRAM, 8..16 read the corresponding HBM matrix.
/// Both variants read and write the very same SRAM activation and result rows.
#[derive(Clone, Copy)]
struct Memory {
    sram: Span,
    pages: Span,
    weights: Span,
}

impl Memory {
    // TODO(rusty-bends-overhaul): The data pool cannot overlap any byte of the executable pages.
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
            return Err("invalid or overlapping W12 command and weight banks".into());
        }
        Ok(Self {
            sram,
            pages,
            weights,
        })
    }
}

struct Plan {
    x: Span,
    w: Span,
    guarded: Span,
    y: Span,
    page: Span,
}

// TODO(rusty-bends-overhaul): All resident tensors and guarded scratch are disjoint, with one whole page per slot.
fn plan(memory: Memory, program: usize) -> Result<Plan, String> {
    if program >= PROGRAMS {
        return Err("W12 program out of range".into());
    }
    let mut arena = Arena::sram(memory.sram.bytes()).map_err(|e| e.to_string())?;
    let index = program % EXPERTS;
    let bytes = (TILE_ROWS as usize + 2) * OUT;
    let mut allocate = || -> Result<Plan, g2cf_exec::arena::Error> {
        let hot = arena.persistent(BANK_BYTES, PAGE)?;
        let bank = if program < EXPERTS {
            hot
        } else {
            memory.weights
        };
        let w = bank.subspan((index * MATRIX) as u64, MATRIX as u64)?;
        let input = arena.scratch(TILE_ROWS as u64 * ROW as u64, PAGE)?;
        let x = input.subspan(0, ROW as u64)?;
        let outputs = arena.scratch((EXPERTS * bytes) as u64, PAGE)?;
        let guarded = outputs.subspan((index * bytes) as u64, bytes as u64)?;
        let y = guarded.subspan(OUT as u64, OUT as u64)?;
        let page = memory.pages.subspan(program as u64 * PAGE, PAGE)?;
        Ok(Plan {
            x,
            w,
            guarded,
            y,
            page,
        })
    };
    allocate().map_err(|e| e.to_string())
}

// TODO(rusty-bends-overhaul): Two complete engine programs, one WD and the per-engine ECB lists fit a single page.
// Pinned G2CFirm direct MME layout, Tier A. The static and dynamic fetches
// share the command page. A program length describes one engine.
fn command(memory: Memory, index: usize, signals: u32) -> Result<(Job, Vec<u8>), String> {
    let p = plan(memory, index)?;
    if signals != 4 {
        return Err(format!(
            "unexpected MME cluster contribution count {signals}"
        ));
    }
    let gemm = Gemm::new(1, Input::Bf16, p.x.address(), p.w.address(), p.y.address())
        .map_err(|e| e.to_string())?;
    mme_page(p.page, &gemm, signals)
}

fn mme_page(page: Span, gemm: &Gemm, signals: u32) -> Result<(Job, Vec<u8>), String> {
    tile_page(page, &planner::Product::Bf16(*gemm), signals)
}

fn tile_page(page: Span, tile: &planner::Product, signals: u32) -> Result<(Job, Vec<u8>), String> {
    if tile.tile_count() != 1 {
        return Err("expected a single activation".into());
    }
    mme_activation(page, signals, |engine| tile.descriptor(0, engine, 0))
}

fn mme_activation(
    page: Span,
    signals: u32,
    descriptor: impl Fn(u32) -> Result<g2cf_mme_desc::Descriptor, g2cf_mme_desc::Error>,
) -> Result<(Job, Vec<u8>), String> {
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
        let desc = descriptor(engine).map_err(|e| e.to_string())?;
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

// TODO(rusty-bends-overhaul): No disabled output row or guard changes, including on repeated submissions.
fn compare(index: usize, bytes: &[u8], expected: &[u8]) -> Result<(), String> {
    if bytes.len() != (TILE_ROWS as usize + 2) * OUT
        || expected.len() != OUT
        || bytes[..OUT]
            .iter()
            .chain(&bytes[2 * OUT..])
            .any(|&b| b != POISON)
    {
        return Err(format!("W12 output guard changed for slot {index}"));
    }
    let actual = &bytes[OUT..2 * OUT];
    let mismatches = actual
        .chunks_exact(2)
        .zip(expected.chunks_exact(2))
        .filter(|(a, b)| a != b)
        .count();
    if mismatches != 0 {
        return Err(format!(
            "W12 slot {index}: {mismatches} of {N} BF16 outputs differ from Wave"
        ));
    }
    Ok(())
}

/// Live execution of a captured projection. No model loading, Synapse graph or sampling here.
pub fn replay(path: &Path) -> Result<(), String> {
    let data = read_capture(path)?;
    let (input, weights, expected) = tensors(&data);
    let mut dev = device::Device::open()?;
    let memory = dev.memory();
    let mut jobs = Vec::with_capacity(PROGRAMS);
    let mut outputs = Vec::with_capacity(EXPERTS);
    for i in 0..PROGRAMS {
        let p = plan(memory, i)?;
        let (job, image) = command(memory, i, dev.mme_signals())?;
        if i == 0 {
            dev.upload(p.x, input)?;
        }
        if i < EXPERTS {
            outputs.push(p.guarded);
        }
        let j = i % EXPERTS;
        let weight = transpose(&weights[j * MATRIX..(j + 1) * MATRIX]);
        dev.upload(p.w, &weight)?;
        if dev.download(p.w)? != weight {
            return Err(format!("W12 weight tile {i} did not survive readback"));
        }
        dev.upload(p.page, &image)?;
        if dev.download(p.page)? != image {
            return Err(format!("W12 command page {i} did not survive readback"));
        }
        jobs.push(job);
    }
    let check = |dev: &mut device::Device| -> Result<(), String> {
        for (i, &span) in outputs.iter().enumerate() {
            compare(i, &dev.download(span)?, &expected[i * OUT..(i + 1) * OUT])?;
        }
        Ok(())
    };
    let (hot, cold) = jobs.split_at(EXPERTS);
    let poison = vec![POISON; outputs[0].bytes() as usize];
    let run = |dev: &mut device::Device, batch: &[Job], group: usize| -> Result<[f64; 2], String> {
        let mut submitted = Duration::ZERO;
        let start = Instant::now();
        for part in batch.chunks(group) {
            submitted += dev.compute(part)?;
        }
        Ok([start.elapsed(), submitted].map(|d| d.as_secs_f64() * 1e6))
    };
    // Match A, C, the eight completion increments and publication count between
    // placements. Poison and compare every arm separately outside the timer.
    let arms = [(hot, 1), (hot, EXPERTS), (cold, EXPERTS)];
    let mut timings = [[[0.0; 2]; 31]; 3];
    for trial in 0..=31 {
        for offset in 0..arms.len() {
            let arm = (trial + offset) % arms.len();
            let (batch, group) = arms[arm];
            for &span in &outputs {
                dev.upload(span, &poison)?;
            }
            let us = run(&mut dev, batch, group)?;
            check(&mut dev)?;
            if trial != 0 {
                timings[arm][trial - 1] = us;
            }
        }
    }
    dev.close()?;
    println!("PASS Qwen4 L0 W12 BF16 direct, 8 experts, 8192/8192 exact outputs per arm, guards intact, 32 MiB weights per placement (31 rotated trials)");
    for (label, trials) in ["SRAM serial", "SRAM batch", "HBM batch"]
        .into_iter()
        .zip(timings)
    {
        let [total, submit] = [0, 1].map(|i| {
            let mut row = trials.map(|pair| pair[i]);
            row.sort_by(f64::total_cmp);
            row[row.len() / 2]
        });
        println!("{label} median host {total:.3} us, submit through drain {submit:.3} us");
    }
    let wins = timings[1]
        .iter()
        .zip(timings[2])
        .filter(|(s, h)| s[1] < h[1])
        .count();
    println!("SRAM batch faster than HBM batch on {wins}/31 paired submit intervals");
    Ok(())
}

#[cfg(test)]
fn test_memory() -> Memory {
    Memory::new(
        Arena::sram(SRAM_BYTES).unwrap().backing(),
        Arena::hbm(0x1001_6000_5200_0000, PROGRAMS as u64 * PAGE)
            .unwrap()
            .backing(),
        Arena::hbm(0x1001_6000_6000_0000, BANK_BYTES)
            .unwrap()
            .backing(),
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_derived_only_from_the_owned_pools() {
        let s = Arena::sram(SRAM_BYTES).unwrap().backing();
        let memory = test_memory();
        let Memory { pages, weights, .. } = memory;
        for i in 0..EXPERTS {
            let p = plan(memory, i).unwrap();
            let q = plan(memory, i + EXPERTS).unwrap();
            assert!(s.contains(p.w) && s.contains(p.x) && s.contains(p.guarded));
            assert!(p.guarded.contains(p.y));
            assert!(p.w.address() + p.w.bytes() <= p.guarded.address());
            assert!(p.guarded.address() + p.guarded.bytes() <= p.x.address());
            assert_eq!((p.x, p.y, p.guarded), (q.x, q.y, q.guarded));
            assert_eq!(
                q.w,
                weights.subspan((i * MATRIX) as u64, MATRIX as u64).unwrap()
            );
            let (job, image) = command(memory, i, 4).unwrap();
            let (cold, cold_image) = command(memory, i + EXPERTS, 4).unwrap();
            assert_eq!(job.program, pages.address() + PAGE * i as u64);
            assert_eq!(cold.program, job.program + PAGE * EXPERTS as u64);
            assert_eq!(job.context, Some(job.program + 2048));
            assert_eq!(job.ecb, (job.program + 2304) as u32);
            assert_eq!(image.len(), 4096);
            assert_ne!(&image[..736], &image[736..1472]);
            assert_ne!(&image[..736], &cold_image[..736]);
            assert_eq!(&image[1472..], &cold_image[1472..]);
        }
        assert!(command(memory, PROGRAMS, 4).is_err());
        assert!(command(memory, 0, 2).is_err());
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
    fn rejects_short_capture_before_acquiring_a_device() {
        use std::io::Cursor;
        for data in [
            b"".as_slice(),
            MAGIC.as_slice(),
            EXPERT_MAGIC.as_slice(),
            &[0u8; HEADER + 1],
        ] {
            assert!(decode_capture(Cursor::new(data)).is_err());
        }
    }

    #[test]
    fn transpose_and_guard_check_preserve_bits() {
        let mut src = vec![0; MATRIX];
        src[ROW + 8..ROW + 10].copy_from_slice(&0x8000u16.to_le_bytes());
        let dst = transpose(&src);
        assert_eq!(&dst[4 * OUT + 2..4 * OUT + 4], &0x8000u16.to_le_bytes());
        let mut out = vec![POISON; (TILE_ROWS as usize + 2) * OUT];
        let expected = [0; OUT];
        out[OUT..2 * OUT].fill(0);
        compare(0, &out, &expected).unwrap();
        for bad in [0, OUT + 1, 2 * OUT, out.len() - 1] {
            out[bad] ^= 1;
            assert!(compare(0, &out, &expected).is_err());
            out[bad] ^= 1;
        }
        assert!(validate(&[], &src, &expected).is_err());
        src[..2].copy_from_slice(&0x7fc0u16.to_le_bytes());
        assert!(validate(&[0; ROW], &src.repeat(EXPERTS), &[0; EXPERTS * OUT]).is_err());
    }
}

mod draft;
pub(in crate::engine) mod replay;
pub mod multi;
