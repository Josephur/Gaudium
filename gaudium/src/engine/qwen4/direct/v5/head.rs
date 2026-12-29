//! A separate V5 readout session. One bank holds one vocabulary slice.
//! Check every BF16 logit before running the pinned argmax on the full row.
use super::super::{experts::ONE, finite, point, save_private, HEADER, POISON};
use super::{
    kernel, sched, CompiledProgram, Feedback, MmeStage, ProgramLayout, ProgramOptions,
    ProgramOwner, ProgramRequest, Result, StepStage, StreamAction, TpcKernelDef, TpcStage,
};
use crate::engine::direct_load::Bank;
use crate::engine::shared::lease::Lease;
use crate::safetensors::SafetensorsStore;
use crate::synapse::recipe_cache::{sha256_hex, Sha256};
use g2cf_exec::{
    arena::{Arena, Span, CACHE_LINE},
    runtime::scheduler_program::DirectFeedback,
    tpc::{KernelSpec, Refresh, Tensor, TypedBinding},
};
use g2cf_mme_desc::{Bf16Matrix, Gemm};
use std::{fs::File, io::Read, path::Path, sync::OnceLock};

const MAGIC: &[u8; 8] = b"Q4HEAD\x01\0";
const SHARED: u64 = 24 << 20;
const PAGE: u64 = 4096;
const WIDTH: usize = 2048;
const VOCAB: usize = 248_320;
const HIDDEN: usize = WIDTH * 2;
const LOGITS: usize = VOCAB * 2;
const STRIDE: usize = 4 + 32 + HIDDEN;
const TILE: usize = 4096;
const TAIL: usize = VOCAB % TILE;
const GROUP: usize = 32;
pub(in super::super) const ROWS: usize = GROUP * 4;

fn digest(bytes: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(bytes);
    hash.finalize()
}

/// Versioned, bounded records of ID, complete logits digest and normalized
/// hidden vector. No weight bytes or device addresses cross the boundary.
#[derive(Default)]
pub(in super::super) struct Capture(Vec<u8>);

impl Capture {
    pub(in super::super) fn push(
        &mut self,
        token: i32,
        logits: &[u8],
        hidden: &[u8],
    ) -> Result<()> {
        if !(0..VOCAB as i32).contains(&token)
            || logits.len() != LOGITS
            || hidden.len() != HIDDEN
            || self.0.len() >= STRIDE * ROWS
        {
            return Err("invalid Qwen4 readout capture".into());
        }
        finite(&[hidden, logits])?;
        self.0.extend_from_slice(&token.to_le_bytes());
        self.0.extend_from_slice(&digest(logits));
        self.0.extend_from_slice(hidden);
        Ok(())
    }

    pub(in super::super) fn save(&self, path: &Path, tokens: &[i32]) -> Result<()> {
        if tokens.is_empty()
            || tokens.len() * STRIDE != self.0.len()
            || self
                .0
                .chunks_exact(STRIDE)
                .zip(tokens)
                .any(|(row, id)| row[..4] != id.to_le_bytes())
        {
            return Err("incomplete Qwen4 readout capture".into());
        }
        save_private(path, MAGIC, &self.0, "readout rows")?;
        Ok(())
    }
}

// TODO(rusty-bends-overhaul): check the entire bounded file before exposing
// any activation, including the exact number of full records and every ID.
fn parse(file: &[u8]) -> Result<Vec<&[u8]>> {
    let data = file.get(HEADER..).ok_or("short readout header")?;
    if !file.starts_with(MAGIC)
        || data.is_empty()
        || data.len() > ROWS * STRIDE
        || !data.len().is_multiple_of(STRIDE)
        || &file[MAGIC.len()..HEADER] != sha256_hex(data).as_bytes()
    {
        return Err("invalid readout version, size or SHA-256".into());
    }
    data.chunks_exact(STRIDE)
        .map(|row| {
            if u32::from_le_bytes(row[..4].try_into()?) >= VOCAB as u32 {
                return Err("invalid readout ID".into());
            }
            finite(&[&row[36..]])?;
            Ok(row)
        })
        .collect()
}

struct Memory {
    input: Span,
    weight: Span,
    output: Span,
    row: Span,
}

impl Memory {
    // TODO(rusty-bends-overhaul): all tiles, including the short tail, stay
    // between the two output guards. Every upload covers whole owner pages.
    fn new(layout: ProgramLayout) -> Result<Self> {
        if layout.h6().is_some() || layout.sram().is_some() {
            return Err("V5 readout requires the Compact profile".into());
        }
        let d = layout.data();
        let mut a = Arena::hbm(d.address(), d.bytes())?;
        Ok(Self {
            input: a.persistent((ROWS * HIDDEN) as u64, PAGE)?,
            weight: a.persistent((TILE * HIDDEN) as u64, PAGE)?,
            output: a.persistent((ROWS * TILE * 2) as u64 + PAGE, PAGE)?,
            row: a.persistent((LOGITS as u64).next_multiple_of(PAGE), PAGE)?,
        })
    }

    fn projection(&self, layout: ProgramLayout, n: usize) -> Result<CompiledProgram> {
        if !matches!(n, TILE | TAIL) {
            return Err("unqualified V5 vocabulary tile".into());
        }
        let weight = self.weight.subspan(0, (HIDDEN * n) as u64)?;
        let output = self.output.subspan(CACHE_LINE, (ROWS * n * 2) as u64)?;
        let view = |s: Span, width: usize| Bf16Matrix::new(s.address(), s.bytes(), width as u32);
        let mut products = Vec::new();
        let mut ops = Vec::new();
        for i in (0..ROWS).step_by(GROUP) {
            let input = self
                .input
                .subspan((i * HIDDEN) as u64, (GROUP * HIDDEN) as u64)?;
            let out = output.subspan((i * 2 * n) as u64, (GROUP * 2 * n) as u64)?;
            let g = Gemm::bf16(
                GROUP as u32,
                WIDTH as u32,
                n as u32,
                view(input, WIDTH),
                view(weight, n),
                view(out, n),
            )?;
            if g.tile_count() != 1
                || g.matrix_spans() != [input, weight, out].map(|s| (s.address(), s.bytes()))
            {
                return Err("V5 vocabulary tile extent mismatch".into());
            }
            ops.push(StepStage::Mme(products.len()));
            products.push(MmeStage::Stock(g));
        }
        ops.push(StepStage::Edma);
        let p = layout.compile(ProgramRequest {
            inputs: &[self.input, weight],
            outputs: &[output],
            mme_stages: &products,
            tpc_kernels: &[],
            tpc_stages: &[],
            step_ops: &ops,
            feedback: Some(Feedback {
                first: output.subspan(((ROWS - GROUP) * 2 * n) as u64, CACHE_LINE)?,
                advance: 0,
                payload: 0,
                stop: None,
            }),
            direct_feedback: None,
            limit: 1,
            stream: true,
            refresh: Refresh::Resident,
        })?;
        if p.ops().len() != ops.len()
            || p.ops()[products.len()].flags & g2cf_proto::sched_loop::OP_FLAG_WAIT_MME == 0
        {
            return Err("missing V5 projection completion".into());
        }
        p.encode_commands(1, ProgramOptions::default())?;
        Ok(p)
    }

    fn argmax(&self, layout: ProgramLayout, kernel: TpcKernelDef) -> Result<CompiledProgram> {
        let row = self.row.subspan(0, LOGITS as u64)?;
        let token = layout.flag().subspan(CACHE_LINE, 4)?;
        let binding = |buf, dims: &[u32]| -> Result<_> {
            Ok(TypedBinding {
                tensor: Tensor::dense(buf, dims)?,
                step: 0,
            })
        };
        let p = layout.compile(ProgramRequest {
            inputs: &[row],
            outputs: &[],
            mme_stages: &[],
            tpc_kernels: &[kernel],
            tpc_stages: &[TpcStage {
                kernel: 0,
                bindings: vec![binding(row, &[VOCAB as u32, 1])?, binding(token, &[1, 1])?],
                scalars: vec![],
                publishes_route: None,
            }],
            step_ops: &[StepStage::Tpc(0)],
            feedback: None,
            direct_feedback: Some(DirectFeedback {
                payload_off: CACHE_LINE as u32,
                payload_stride: 0,
                stop_off: 0,
            }),
            limit: 1,
            stream: true,
            refresh: Refresh::Resident,
        })?;
        p.encode_commands(1, ProgramOptions::default())?;
        Ok(p)
    }
}

fn execute(owner: &mut ProgramOwner<'_>, p: &CompiledProgram, reuse: bool) -> Result<u32> {
    let mut seen = Vec::new();
    let report = owner.run_streaming(p, ProgramOptions::default(), |i, word| {
        seen.push((i, word));
        StreamAction::Continue
    })?;
    if report.control.count != 1
        || report.tokens.len() != 1
        || seen != [(0, report.tokens[0])]
        || report.mme_patched != 0
        || report.mme_skipped != 0
        || report.mme_passthrough != p.counts().mme_per_step
        || (reuse && !report.reused_images)
    {
        return Err("V5 readout completion mismatch".into());
    }
    Ok(report.tokens[0])
}

// TODO(rusty-bends-overhaul): each row receives all vocabulary slices in
// order exactly once. Extra execution rows are zero padded and discarded.
fn append(rows: &mut [Vec<u8>], column: usize, n: usize, data: &[u8], receipt: u32) -> Result<()> {
    if !matches!(n, TILE | TAIL)
        || !column.is_multiple_of(TILE)
        || column.checked_add(n).is_none_or(|v| v > VOCAB)
        || (n == TAIL && column != VOCAB - TAIL)
        || rows.is_empty()
        || rows.len() > ROWS
        || rows.iter().any(|r| r.len() != column * 2)
        || data.len() != ROWS * TILE * 2 + PAGE as usize
    {
        return Err("invalid V5 vocabulary partition".into());
    }
    let start = CACHE_LINE as usize;
    let end = start + ROWS * 2 * n;
    let feedback = start + (ROWS - GROUP) * 2 * n;
    if data[..start]
        .iter()
        .chain(&data[end..])
        .any(|&b| b != POISON)
        || data[feedback..feedback + 4] != receipt.to_le_bytes()
    {
        return Err("V5 projection guard or eDMA feedback mismatch".into());
    }
    for (r, slice) in rows.iter_mut().zip(data[start..end].chunks_exact(2 * n)) {
        r.extend_from_slice(slice);
    }
    Ok(())
}

fn argmax_kernel(dir: &Path) -> Result<TpcKernelDef> {
    static SPEC: OnceLock<KernelSpec<'static>> = OnceLock::new();
    let p = point::contract("argmax_fwd_bf16").ok_or("missing argmax contract")?;
    if p.space != ONE || !p.scalars.is_empty() {
        return Err("unsupported V5 argmax".into());
    }
    kernel(dir, p.file, SPEC.get_or_init(|| p.spec), p.space)
}

fn verify(file: &Path, model: &Path, kernels: &Path) -> Result<()> {
    let mut bytes = Vec::new();
    File::open(file)?
        .take((HEADER + STRIDE * ROWS + 1) as u64)
        .read_to_end(&mut bytes)?;
    let expected = parse(&bytes)?;
    let kernel = argmax_kernel(kernels)?;
    let store = SafetensorsStore::open(model)?;
    let key = "lm_head.weight";
    let meta = store.get(key)?;
    let raw = store.tensor_bytes(key)?.ok_or("missing BF16 head")?;
    if meta.dtype != "BF16"
        || meta.shape != [VOCAB as u64, WIDTH as u64]
        || raw.len() != VOCAB * HIDDEN
    {
        return Err("V5 requires the Qwen4-35B-A3B BF16 head".into());
    }
    finite(&[raw])?;
    sched::preflight(true)?;
    let (_exclusive, lease) = Lease::acquire()?;
    let inputs: Vec<u8> = expected
        .iter()
        .flat_map(|r| r[36..].iter().copied())
        .collect();
    let mut rows: Vec<_> = expected
        .iter()
        .map(|_| Vec::with_capacity(LOGITS))
        .collect();
    let ids = sched::with_program_owner(SHARED, false, |owner| {
        let layout = owner.layout();
        let m = Memory::new(layout)?;
        let full = m.projection(layout, TILE)?;
        let tail = m.projection(layout, TAIL)?;
        let select = m.argmax(layout, kernel)?;
        let poison = vec![POISON; m.output.bytes() as usize];
        owner.put_data(m.input, &inputs)?;
        let mut packed = vec![0; HIDDEN * TILE];
        for col in (0..VOCAB).step_by(TILE) {
            lease.before_program()?;
            let n = TILE.min(VOCAB - col);
            let w = &mut packed[..n * HIDDEN];
            Bank { k: WIDTH, n, count: 1, code: 2 }.rows(&raw[col * HIDDEN..(col + n) * HIDDEN], 0, w);
            owner.put_data(m.weight.subspan(0, w.len() as u64)?, w)?;
            owner.put_data(m.output, &poison)?;
            let reply = execute(
                owner,
                if n == TILE { &full } else { &tail },
                n == TILE && col != 0,
            )?;
            append(&mut rows, col, n, &owner.get_data(m.output)?, reply)?;
        }
        let mut ids = Vec::new();
        for (i, (actual, r)) in rows.iter().zip(&expected).enumerate() {
            lease.before_program()?;
            if actual.len() != LOGITS || digest(actual) != r[4..36] {
                return Err(format!("V5 logits differ at prediction {i}").into());
            }
            owner.put_data(m.row, actual)?;
            let id = execute(owner, &select, i > 0)?;
            if id.to_le_bytes() != r[..4] {
                return Err(format!("V5 argmax differs at prediction {i}").into());
            }
            ids.push(id);
        }
        let mut padded = inputs;
        padded.resize(m.input.bytes() as usize, 0);
        if owner.get_data(m.input)? != padded {
            return Err("V5 input or padding changed".into());
        }
        Ok(ids)
    })?;
    lease.verify()?;
    eprintln!(
        "[gaudium] V5 readout exact: {} IDs, {} BF16 logits, {} tiles",
        ids.len(),
        ids.len() * VOCAB,
        VOCAB.div_ceil(TILE)
    );
    eprintln!("TOKENS: {ids:?}");
    Ok(())
}

pub fn replay_v5_readout(
    file: &Path,
    model: &Path,
    kernels: &Path,
) -> std::result::Result<(), String> {
    verify(file, model, kernels).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(payload: &[u8]) -> Vec<u8> {
        [MAGIC.as_slice(), sha256_hex(payload).as_bytes(), payload].concat()
    }

    #[test]
    fn capture_authenticates_each_predicted_id_and_finite_hidden_row() -> Result<()> {
        let mut capture = Capture::default();
        let row = vec![0; LOGITS];
        let hidden = vec![0; HIDDEN];
        assert!(capture.push(-1, &row, &hidden).is_err());
        assert!(capture.push(0, &row[1..], &hidden).is_err());
        assert!(capture.push(0, &row, &hidden[1..]).is_err());
        capture.push(72, &row, &hidden)?;
        let file = fixture(&capture.0);
        let records = parse(&file)?;
        assert_eq!(records.len(), 1);
        assert_eq!(&records[0][..4], &72u32.to_le_bytes());
        assert_eq!(records[0][4..36], digest(&row));
        assert!(parse(&file[1..]).is_err());
        assert!(parse(&fixture(&[])).is_err());
        assert!(parse(&fixture(&capture.0[..STRIDE - 1])).is_err());
        assert!(parse(&fixture(&capture.0.repeat(ROWS + 1))).is_err());
        let mut changed = file;
        changed[HEADER + 30] ^= 1;
        assert!(parse(&changed).is_err());
        let mut bad = capture.0.clone();
        bad[..4].copy_from_slice(&(VOCAB as u32).to_le_bytes());
        assert!(parse(&fixture(&bad)).is_err());
        bad = capture.0;
        bad[36..38].copy_from_slice(&0x7f80u16.to_le_bytes());
        assert!(parse(&fixture(&bad)).is_err());
        Ok(())
    }

    #[test]
    fn last_vocabulary_tile_has_no_hole_overwrite_or_padding_leak() -> Result<()> {
        let mut rows = vec![vec![], vec![]];
        let mut page = vec![POISON; ROWS * TILE * 2 + PAGE as usize];
        let begin = CACHE_LINE as usize;
        page[begin..begin + ROWS * TILE * 2].fill(0);
        assert!(append(&mut rows, TILE, TILE, &page, 0).is_err());
        assert!(append(&mut rows, 0, TAIL, &page, 0).is_err());
        assert!(append(&mut rows, 0, TILE, &page, 1).is_err());
        assert!(append(&mut rows, 0, TILE, &page[1..], 0).is_err());
        for col in (0..VOCAB - TAIL).step_by(TILE) {
            append(&mut rows, col, TILE, &page, 0)?;
        }
        assert!(append(&mut rows, VOCAB - TAIL, TILE, &page, 0).is_err());
        assert!(append(&mut rows, VOCAB - TAIL, TAIL, &page, 0).is_err());
        page[begin + ROWS * TAIL * 2..].fill(POISON);
        page[begin + TAIL * 2] = 42;
        append(&mut rows, VOCAB - TAIL, TAIL, &page, 0)?;
        assert!(rows.iter().all(|r| r.len() == LOGITS));
        assert_eq!(rows[0][LOGITS - TAIL * 2], 0);
        assert_eq!(rows[1][LOGITS - TAIL * 2], 42);
        assert!(append(&mut rows, VOCAB - TAIL, TAIL, &page, 0).is_err());
        Ok(())
    }

    #[test]
    fn head_owner_is_compact_only_and_has_two_checked_tile_widths() -> Result<()> {
        let region = Arena::hbm(0x1001_6000_5000_0000, SHARED)?.backing();
        let layout = ProgramLayout::new(region, false)?;
        let m = Memory::new(layout)?;
        m.projection(layout, TILE)?;
        m.projection(layout, TAIL)?;
        assert!(m.projection(layout, TAIL + 1).is_err());
        assert!(Memory::new(ProgramLayout::new(region, true)?).is_err());
        assert!(Memory::new(ProgramLayout::with_sram(region, false)?).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the pinned Qwen4 objects in GAUDIUM_KERNELS, no card"]
    fn offline_head_argmax() -> Result<()> {
        let dir = std::env::var("GAUDIUM_KERNELS")?;
        let region = Arena::hbm(0x1001_6000_5000_0000, SHARED)?.backing();
        let layout = ProgramLayout::new(region, false)?;
        let m = Memory::new(layout)?;
        m.argmax(layout, argmax_kernel(Path::new(&dir))?)?;
        Ok(())
    }
}
