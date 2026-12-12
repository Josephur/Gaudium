//! Replay the eight first-layer Qwen4 BF16 gate/up products of a real decode
//! step with stock SCAL. Capture and replay run in separate processes. Only
//! tensor bytes cross the boundary. All addresses come from the live owner.
pub(crate) mod capture;
mod device;

use crate::synapse::recipe_cache::sha256_hex;
use g2cf_exec::arena::{Arena, Span, SRAM_BYTES};
use g2cf_exec::packets::{self, Group, Job};
use g2cf_mme_desc::{Gemm, Input, CMD_COMMIT, K, N, TILE_ROWS};
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::time::Instant;

const EXPERTS: usize = 8;
const ROW: usize = 2 * K as usize;
const OUT: usize = 2 * N as usize;
const MATRIX: usize = ROW * N as usize;
const PAYLOAD: usize = ROW + EXPERTS * (MATRIX + OUT);
const MAGIC: &[u8; 8] = b"Q4W12\x01\0\0";
const HEADER: usize = MAGIC.len() + 64;
const PAGE: u64 = 4096;
const POISON: u8 = 0xa5;

// TODO(rusty-bends-overhaul): Only complete, finite BF16 operands at the pinned geometry enter replay.
fn validate(input: &[u8], weights: &[u8], expected: &[u8]) -> Result<(), String> {
    if (input.len(), weights.len(), expected.len()) != (ROW, EXPERTS * MATRIX, EXPERTS * OUT) {
        return Err("Qwen4 W12 capture has the wrong geometry".into());
    }
    for bytes in [input, weights, expected] {
        if bytes
            .as_chunks::<2>()
            .0
            .iter()
            .any(|b| u16::from_le_bytes(*b) & 0x7f80 == 0x7f80)
        {
            return Err("nonfinite BF16 data in Qwen4 W12 capture".into());
        }
    }
    Ok(())
}

pub(crate) fn write_capture(
    path: &Path,
    input: &[u8],
    weights: &[u8],
    expected: &[u8],
) -> Result<(), String> {
    validate(input, weights, expected)?;
    let payload = [input, weights, expected].concat();
    let hash = sha256_hex(&payload);
    // The capture contains original checkpoint bytes and a prompt-derived activation.
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(path)
        .map_err(|e| format!("create new W12 capture: {e}"))?;
    file.write_all(MAGIC)
        .and_then(|_| file.write_all(hash.as_bytes()))
        .and_then(|_| file.write_all(&payload))
        .and_then(|_| file.sync_all())
        .map_err(|e| format!("write W12 capture: {e}"))?;
    eprintln!("[gaudium] captured Qwen4 layer 0 BF16 W12, 8 active experts, SHA-256 {hash}");
    Ok(())
}

fn read_capture(path: &Path) -> Result<Vec<u8>, String> {
    let file = File::open(path).map_err(|e| format!("open W12 capture: {e}"))?;
    decode_capture(file)
}

fn decode_capture(file: impl Read) -> Result<Vec<u8>, String> {
    let mut data = Vec::with_capacity(HEADER + PAYLOAD + 1);
    file.take((HEADER + PAYLOAD + 1) as u64)
        .read_to_end(&mut data)
        .map_err(|e| format!("read W12 capture: {e}"))?;
    if data.len() != HEADER + PAYLOAD
        || !data.starts_with(MAGIC)
        || &data[MAGIC.len()..HEADER] != sha256_hex(&data[HEADER..]).as_bytes()
    {
        return Err("invalid W12 capture version, size or SHA-256".into());
    }
    let (x, w, y) = tensors(&data);
    validate(x, w, y)?;
    Ok(data)
}

fn tensors(data: &[u8]) -> (&[u8], &[u8], &[u8]) {
    let (x, rest) = data[HEADER..].split_at(ROW);
    let (w, y) = rest.split_at(EXPERTS * MATRIX);
    (x, w, y)
}

// Preserve every BF16 bit. Wave stores B as N contiguous rows of K, the
// pinned direct descriptor consumes K contiguous rows of N.
fn transpose(source: &[u8]) -> Vec<u8> {
    let mut out = vec![0; MATRIX];
    for (n, row) in source.chunks_exact(ROW).enumerate() {
        for (k, pair) in row.chunks_exact(2).enumerate() {
            let dst = k * OUT + 2 * n;
            out[dst..dst + 2].copy_from_slice(pair);
        }
    }
    out
}

struct Plan {
    x: Span,
    w: Span,
    guarded: Span,
    y: Span,
    page: Span,
}

// TODO(rusty-bends-overhaul): All resident tensors and guarded scratch are disjoint, with one whole page per slot.
fn plan(sram: Span, pages: Span, index: usize) -> Result<Plan, String> {
    let mut arena = Arena::sram(SRAM_BYTES).map_err(|e| e.to_string())?;
    if sram != arena.backing()
        || index >= EXPERTS
        || pages.bytes() < PAGE * EXPERTS as u64
        || pages.address() % PAGE != 0
        || Arena::hbm(pages.address(), pages.bytes()).is_err()
    {
        return Err(
            "W12 requires the full SRAM allocation and eight aligned shared HBM pages".into(),
        );
    }
    let bytes = (TILE_ROWS as usize + 2) * OUT;
    let mut allocate = || -> Result<Plan, g2cf_exec::arena::Error> {
        let bank = arena.persistent((EXPERTS * MATRIX) as u64, PAGE)?;
        let w = bank.subspan((index * MATRIX) as u64, MATRIX as u64)?;
        let input = arena.scratch(TILE_ROWS as u64 * ROW as u64, PAGE)?;
        let x = input.subspan(0, ROW as u64)?;
        let outputs = arena.scratch((EXPERTS * bytes) as u64, PAGE)?;
        let guarded = outputs.subspan((index * bytes) as u64, bytes as u64)?;
        let y = guarded.subspan(OUT as u64, OUT as u64)?;
        let page = pages.subspan(index as u64 * PAGE, PAGE)?;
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
fn command(sram: Span, pages: Span, index: usize, signals: u32) -> Result<(Job, Vec<u8>), String> {
    let p = plan(sram, pages, index)?;
    if signals != 4 {
        return Err(format!(
            "unexpected MME cluster contribution count {signals}"
        ));
    }
    let gemm = Gemm::new(1, Input::Bf16, p.x.address(), p.w.address(), p.y.address())
        .map_err(|e| e.to_string())?;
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
    let program = p.page.address();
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
    let sram = dev.sram();
    let pages = dev.pages();
    let mut projections = Vec::with_capacity(EXPERTS);
    for i in 0..EXPERTS {
        let p = plan(sram, pages, i)?;
        let (job, image) = command(sram, pages, i, dev.mme_signals())?;
        if i == 0 {
            dev.upload(p.x, input)?;
        }
        let weight = transpose(&weights[i * MATRIX..(i + 1) * MATRIX]);
        dev.upload(p.w, &weight)?;
        dev.upload(p.guarded, &vec![POISON; p.guarded.bytes() as usize])?;
        dev.upload(p.page, &image)?;
        if dev.download(p.page)? != image {
            return Err(format!("W12 command page {i} did not survive readback"));
        }
        projections.push((p, job));
    }
    let check = |dev: &mut device::Device| -> Result<(), String> {
        for (i, (p, _)) in projections.iter().enumerate() {
            compare(
                i,
                &dev.download(p.guarded)?,
                &expected[i * OUT..(i + 1) * OUT],
            )?;
        }
        Ok(())
    };
    let jobs: Vec<_> = projections.iter().map(|(_, job)| *job).collect();
    let run = |dev: &mut device::Device, batch: bool| -> Result<(), String> {
        for group in jobs.chunks(if batch { EXPERTS } else { 1 }) {
            dev.compute(group)?;
        }
        Ok(())
    };
    // Check both forms independently against freshly poisoned destinations.
    for batch in [false, true] {
        if batch {
            for (p, _) in &projections {
                dev.upload(p.guarded, &vec![POISON; p.guarded.bytes() as usize])?;
            }
        }
        run(&mut dev, batch)?;
        check(&mut dev)?;
    }
    let mut serial = [0.0; 31];
    let mut batched = [0.0; 31];
    for trial in 0..serial.len() {
        // Alternate order, with one grant check per publication in both arms.
        for batch in [trial % 2 == 0, trial % 2 != 0] {
            let start = Instant::now();
            run(&mut dev, batch)?;
            let elapsed = start.elapsed().as_secs_f64() * 1e6;
            if batch {
                batched[trial] = elapsed;
            } else {
                serial[trial] = elapsed;
            }
        }
    }
    check(&mut dev)?;
    dev.close()?;
    serial.sort_by(f64::total_cmp);
    batched.sort_by(f64::total_cmp);
    println!("PASS Qwen4 L0 W12 BF16 direct SRAM, 8 experts, 8192/8192 exact outputs, guards intact, 32 MiB weights, serial {:.3} us, batch {:.3} us (31 paired trials, medians)", serial[15],batched[15]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn addresses_are_derived_only_from_the_owned_pools() {
        let s = Arena::sram(SRAM_BYTES).unwrap().backing();
        let pages = Arena::hbm(0x1001_6000_5200_0000, 8 * PAGE)
            .unwrap()
            .backing();
        for i in 0..EXPERTS {
            let p = plan(s, pages, i).unwrap();
            assert!(s.contains(p.w) && s.contains(p.x) && s.contains(p.guarded));
            assert!(p.guarded.contains(p.y));
            assert!(p.w.address() + p.w.bytes() <= p.guarded.address());
            assert!(p.guarded.address() + p.guarded.bytes() <= p.x.address());
            let (job, image) = command(s, pages, i, 4).unwrap();
            assert_eq!(job.program, pages.address() + PAGE * i as u64);
            assert_eq!(job.context, Some(job.program + 2048));
            assert_eq!(job.ecb, (job.program + 2304) as u32);
            assert_eq!(image.len(), 4096);
            assert_ne!(&image[..736], &image[736..1472]);
        }
        assert!(command(s, pages, EXPERTS, 4).is_err());
        assert!(command(s, pages, 0, 2).is_err());
        assert!(plan(pages, s, 0).is_err());
        assert!(plan(s, pages.subspan(1, 7 * PAGE).unwrap(), 0).is_err());
        assert!(plan(s.subspan(0, SRAM_BYTES - 2048).unwrap(), pages, 0).is_err());
    }

    #[test]
    fn rejects_short_capture_before_acquiring_a_device() {
        use std::io::Cursor;
        for data in [b"".as_slice(), MAGIC.as_slice(), &[0u8; HEADER + 1]] {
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
