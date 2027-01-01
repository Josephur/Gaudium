//! Shared eDMA gather and background reduction for Direct observatory frames.
//!
//! Two additive payloads use this module without changing the pinned NIC firmware
//! or adding TPC kernels:
//! - **Dense `cells`**: gathers one committed output row (`hidden` BF16 values) per
//!   layer into a single planned HBM staging buffer, downloads it in one transfer,
//!   and reduces each layer into up to 256 contiguous channel-group peak magnitudes
//!   on the observer background thread.
//! - **Routed `routes`**: gathers `L{l}_rid` (`top_k` little-endian `i32` expert IDs
//!   per layer) for the active row of one or several lanes into the same planned
//!   staging buffer and decodes/validates distinct IDs in `0..experts`.
use super::super::{own_rows, View};
use crate::engine::{direct_prefix::{one_way, release}, direct_refusal::{left_something, preparation_failed}};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

/// Default number of channel-group cells per layer (16 × 16).
pub(crate) const CELL_COUNT: usize = 256;
/// Wire encoding tag for quantized BF16 cell peak magnitudes.
pub(crate) const CELL_ENCODING: &str = "bf16-u8-v1";
/// Lowest BF16 magnitude exponent represented linearly in `bf16-u8-v1` (2^-15).
const BASE_BITS: u16 = 0x3800;
/// Mantissa bits dropped (4 of 7 -> 8 steps per octave, ~9% step size).
const STEP_SHIFT: u32 = 4;

/// Quantized cell activation grid for one committed decode row across all layers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CellGrid {
    pub count: usize,
    pub hidden: usize,
    pub row: u32,
    pub data: Vec<u8>,
}

/// Maps a BF16 bit pattern to a monotonic 8-bit magnitude code:
/// - `0`: exact zero (`±0.0`)
/// - `1..=254`: finite nonzero magnitude, 8 steps per octave from `2^-15` (`0x3800`) to `~1.23e5` (`0x47e0`)
/// - `255`: nonfinite (`Inf` or `NaN`, magnitude bits `>= 0x7f80`)
// TODO(proof #1217): `encode_bf16_u8` is monotonic on `0..=0x7fff`, maps
// `0` to `0`, and maps `>= 0x7f80` to `255` so nonfinite channels are never hidden.
pub(crate) fn encode_bf16_u8(bits: u16) -> u8 {
    let mag = bits & 0x7fff;
    if mag == 0 {
        0
    } else if mag >= 0x7f80 {
        255
    } else {
        (mag.saturating_sub(BASE_BITS) >> STEP_SHIFT).clamp(1, 254) as u8
    }
}

/// Reduces `layers` packed BF16 rows (`row_bytes` each, leading `hidden` channels)
/// into `layers × count` contiguous channel-group peak magnitudes.
// TODO(proof #1217): every channel in `0..hidden` belongs to exactly one
// cell group in `0..count`, and any nonfinite channel in a group yields `255`.
pub(crate) fn reduce_cells(
    raw: &[u8],
    layers: usize,
    hidden: usize,
    row_bytes: usize,
    row: u32,
) -> Option<CellGrid> {
    if layers == 0 || hidden == 0 || row_bytes < hidden.checked_mul(2)? || raw.len() != layers.checked_mul(row_bytes)? {
        return None;
    }
    let count = CELL_COUNT.min(hidden);
    let mut data = Vec::with_capacity(layers * count);
    for l in 0..layers {
        let slice = &raw[l * row_bytes..l * row_bytes + hidden * 2];
        for g in 0..count {
            let start = g * hidden / count;
            let end = (g + 1) * hidden / count;
            let mut peak: u16 = 0;
            for ch in start..end {
                let mag = u16::from_le_bytes([slice[2 * ch], slice[2 * ch + 1]]) & 0x7fff;
                if mag > peak {
                    peak = mag;
                }
            }
            data.push(encode_bf16_u8(peak));
        }
    }
    Some(CellGrid { count, hidden, row, data })
}

/// Decodes `layers × top_k` little-endian `i32` expert IDs gathered from `L{l}_rid`.
/// Returns `None` if any ID is out of `0..experts` or duplicated within a layer.
// TODO(proof #1217): every decoded expert ID lies in `0..experts` and is
// distinct within its layer.
pub(crate) fn decode_routes_strided(
    raw: &[u8],
    layers: usize,
    top_k: usize,
    experts: usize,
    layer_stride: usize,
) -> Option<Vec<u16>> {
    if layers == 0 || top_k == 0 || experts == 0 || top_k > experts || experts > u16::MAX as usize {
        return None;
    }
    let row_bytes = top_k.checked_mul(4)?;
    if layer_stride < row_bytes || raw.len() != layers.checked_mul(layer_stride)? {
        return None;
    }
    let mut out = Vec::with_capacity(layers * top_k);
    for layer in raw.chunks_exact(layer_stride) {
        let base = out.len();
        for word in layer[..row_bytes].chunks_exact(4) {
            let id = i32::from_le_bytes([word[0], word[1], word[2], word[3]]);
            let Ok(id) = usize::try_from(id) else {
                return None;
            };
            if id >= experts {
                return None;
            }
            let id = id as u16;
            if out[base..].contains(&id) {
                return None;
            }
            out.push(id);
        }
    }
    Some(out)
}

#[cfg(test)]
pub(crate) fn decode_routes(
    raw: &[u8],
    layers: usize,
    top_k: usize,
    experts: usize,
) -> Option<Vec<u16>> {
    decode_routes_strided(raw, layers, top_k, experts, top_k.checked_mul(4)?)
}

/// Drop guard that releases an in-flight gather slot even if the channel is full or closed.
pub(crate) struct FlightGuard {
    counter: Arc<AtomicUsize>,
}

impl FlightGuard {
    /// Claims one slot up to `limit`, returning `None` immediately if the background worker is busy.
    pub(crate) fn try_acquire(counter: &Arc<AtomicUsize>, limit: usize) -> Option<Self> {
        let mut cur = counter.load(Ordering::Acquire);
        loop {
            if cur >= limit {
                return None;
            }
            match counter.compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(Self { counter: Arc::clone(counter) }),
                Err(next) => cur = next,
            }
        }
    }
}

impl Drop for FlightGuard {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Planned HBM staging bytes for one dense row across `layers` layers (`hidden` BF16 values),
/// rounded up to 128-byte eDMA cache lines and whole 4 KiB pages. Also covers routed `L{l}_rid`
/// gathers (up to 64 active rows × 32 B = 2 KiB/layer <= `hidden * 2`).
// TODO(proof #1217): every byte copied into the staging buffer fits inside
// `staging_bytes`, which is counted in `DirectPlan::hbm_bytes()` before launch.
pub(crate) fn staging_bytes(layers: u64, hidden: u64) -> Option<u64> {
    let row = hidden.checked_mul(2)?.checked_next_multiple_of(CACHE_LINE)?;
    layers.checked_mul(row)?.checked_next_multiple_of(4096)
}

/// The planes of a step, one for each layer, whose handles the open session took for its own. The copies and the
/// gathers are prepared from nothing else: a program names addresses alone, and a handle of a session that is gone
/// may name the same ones as a live handle.
pub(crate) struct Owned(Vec<View>);

impl Owned {
    /// Asks `session` for each distinct handle, before anything is prepared from `planes` and before planes of the
    /// same addresses are taken for the same.
    pub(crate) fn of(session: &mut DagSession, planes: Vec<View>) -> Result<Self, String> {
        own_rows(session, planes.iter().copied())?;
        Ok(Self(planes))
    }

    /// The part `part` of each plane, inside the same handle.
    pub(crate) fn cut(&self, part: impl Fn(View) -> Result<Span, String>) -> Result<Self, String> {
        let of = |&(handle, span): &View| {
            let cut = part((handle, span))?;
            handle.span().contains(cut).then_some((handle, cut)).ok_or_else(|| "a part of a tapped plane outside its handle".to_string())
        };
        self.0.iter().map(of).collect::<Result<_, _>>().map(Self)
    }

    pub(crate) fn planes(&self) -> &[View] {
        &self.0
    }

    /// Where each of them begins.
    pub(crate) fn begins(&self) -> Vec<u64> {
        self.0.iter().map(|(_, span)| span.address()).collect()
    }
}

/// Maps a 128-byte-aligned `span` inside `buf` to a `copy_bytes`-wide span (a `CACHE_LINE`
/// multiple) for Gaudi 2 eDMA. `copy_bytes` may be smaller than `span.bytes()` (reading leading
/// rows of a wider tensor) or padded up to the next `CACHE_LINE` inside `buf`.
pub(crate) fn align_copy_span(buf: ResidentBuffer, span: Span, copy_bytes: u64) -> Result<Span, String> {
    if copy_bytes == 0 || !copy_bytes.is_multiple_of(CACHE_LINE) {
        return Err("invalid Direct observatory eDMA copy width".into());
    }
    if !span.address().is_multiple_of(CACHE_LINE) {
        return Err("unaligned Direct observatory eDMA source span".into());
    }
    let off = span
        .address()
        .checked_sub(buf.span().address())
        .ok_or("Direct observatory source outside resident buffer")?;
    buf.span().subspan(off, copy_bytes).map_err(|e| e.to_string())
}

/// Leaves out the gather `what`, which could not be prepared for `why`, and releases what was `made` of it.
/// The observer goes on without it, but not behind a program that could not be released.
pub(crate) fn skip(session: &mut DagSession, what: &str, why: String, made: impl IntoIterator<Item = PreparedDag>) -> Result<(), String> {
    let skipped = left_out(what, why, release(session, made))?;
    eprintln!("[gaudium] {skipped}");
    Ok(())
}

// TODO(proof #1217): a gather is left out only where every program of it was released.
fn left_out(what: &str, why: String, undo: Result<(), impl Into<Box<dyn std::error::Error>>>) -> Result<String, String> {
    let why = preparation_failed(why, undo).to_string();
    if left_something(&why) { Err(format!("{what}: {why}")) } else { Ok(format!("{what} skipped: {why}")) }
}

/// Runs one or more prepared eDMA copy programs in a single streamed sequence so
/// multi-program gathers pay only one host submit/drain round-trip.
pub(crate) fn run_dags(session: &mut DagSession, dags: &[PreparedDag]) -> Result<(), String> {
    run_dags_chained(session, dags, &[])
}

/// Chains two slices of prepared eDMA programs into a single streamed submission.
pub(crate) fn run_dags_chained(
    session: &mut DagSession,
    first: &[PreparedDag],
    second: &[PreparedDag],
) -> Result<(), String> {
    match first.len() + second.len() {
        0 => Ok(()),
        1 => {
            let one = first.first().or_else(|| second.first()).unwrap();
            session.run_streamed(one).map(drop).map_err(|e| e.to_string())
        }
        total => {
            let mut refs = Vec::with_capacity(total);
            refs.extend(first.iter());
            refs.extend(second.iter());
            session.run_sequence_streamed(&refs).map(drop).map_err(|e| e.to_string())
        }
    }
}

/// Prepares `one_way` eDMA gather programs copying each `(src_buf, src_span)` of `width` bytes
/// (a multiple of `CACHE_LINE`) consecutively into `staging` starting at `dst_offset`.
/// Groups moves by source buffer so activations split across SRAM and HBM gather cleanly.
/// On error, any programs already prepared in earlier buffer groups are released.
pub(crate) fn prepare_gather(
    session: &mut DagSession,
    sources: &Owned,
    staging: ResidentBuffer,
    dst_offset: u64,
    width: u64,
) -> Result<Vec<PreparedDag>, String> {
    let sources = sources.planes();
    if sources.is_empty()
        || width == 0
        || !width.is_multiple_of(CACHE_LINE)
        || !dst_offset.is_multiple_of(CACHE_LINE)
    {
        return Err("invalid Direct observatory gather geometry".into());
    }
    let total = (sources.len() as u64)
        .checked_mul(width)
        .and_then(|n| dst_offset.checked_add(n))
        .ok_or("Direct observatory gather overflow")?;
    if total > staging.bytes() {
        return Err(format!(
            "Direct observatory gather needs {total} bytes, staging holds {}",
            staging.bytes()
        ));
    }
    let mut by_buf: Vec<(ResidentBuffer, Vec<(Span, Span)>)> = Vec::new();
    for (i, &(buf, src)) in sources.iter().enumerate() {
        if src.bytes() != width || !src.address().is_multiple_of(CACHE_LINE) || !buf.span().contains(src) {
            return Err(format!("invalid Direct observatory gather source {i}"));
        }
        let dst = staging
            .span()
            .subspan(dst_offset + i as u64 * width, width)
            .map_err(|e| e.to_string())?;
        if let Some((_, moves)) = by_buf.iter_mut().find(|(b, _)| *b == buf) {
            moves.push((src, dst));
        } else {
            by_buf.push((buf, vec![(src, dst)]));
        }
    }
    let mut programs = Vec::new();
    for (buf, moves) in by_buf {
        match one_way(session, &moves, [buf.span(), staging.span()]) {
            Ok(mut built) => programs.append(&mut built),
            Err(e) => {
                let why = format!("Direct observatory gather: {e}");
                return Err(preparation_failed(why, release(session, programs)).to_string());
            }
        }
    }
    Ok(programs)
}

/// Prepares `one_way` eDMA gather programs copying each layer's contiguous `L{l}_rid` tensor
/// (`lanes * each * row_bytes`, rounded up to `CACHE_LINE`) into `staging` at `layer * layer_copy`.
/// Every transfer is 128-byte aligned and 128-byte wide (1 linear eDMA transfer per layer).
pub(crate) fn prepare_shared_routes(
    session: &mut DagSession,
    layer_spans: &Owned,
    lanes: usize,
    each: u32,
    row_bytes: u64,
    staging: ResidentBuffer,
) -> Result<(Vec<PreparedDag>, usize), String> {
    if layer_spans.planes().is_empty() || lanes == 0 || each == 0 || row_bytes == 0 || !row_bytes.is_multiple_of(4) {
        return Err("invalid Direct shared route gather geometry".into());
    }
    let logical = (lanes as u64)
        .checked_mul(u64::from(each))
        .and_then(|n| n.checked_mul(row_bytes))
        .ok_or("Direct shared route gather overflow")?;
    let layer_copy = logical
        .checked_next_multiple_of(CACHE_LINE)
        .ok_or("Direct shared route alignment overflow")?;
    if let Some(layer) = layer_spans.planes().iter().position(|(_, span)| span.bytes() < logical) {
        return Err(format!("invalid Direct shared route tensor at layer {layer}"));
    }
    let sources = layer_spans.cut(|(buf, span)| align_copy_span(buf, span, layer_copy))?;
    let programs = prepare_gather(session, &sources, staging, 0, layer_copy)?;
    Ok((programs, layer_copy as usize))
}

/// Extracts lane `lane`'s row-0 `layers × row_bytes` packed slice from a shared route buffer
/// downloaded by [`prepare_shared_routes`] (where each layer occupies `layer_stride` bytes and
/// holds `lanes` lanes of `each` rows each).
pub(crate) fn extract_lane_routes(
    all: &[u8],
    layers: usize,
    lanes: usize,
    each: u32,
    lane: usize,
    row_bytes: usize,
    layer_stride: usize,
) -> Option<Vec<u8>> {
    let lane_stride = usize::try_from(each).ok()?.checked_mul(row_bytes)?;
    let logical = lanes.checked_mul(lane_stride)?;
    if lane >= lanes || layer_stride < logical || all.len() != layers.checked_mul(layer_stride)? {
        return None;
    }
    let lane_off = lane.checked_mul(lane_stride)?;
    let mut out = Vec::with_capacity(layers * row_bytes);
    for l in 0..layers {
        let at = l * layer_stride + lane_off;
        out.extend_from_slice(&all[at..at + row_bytes]);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gather without room is left out. One that left a program behind, itself or in the parts made before
    /// it, ends the load with both errors.
    #[test]
    fn a_gather_is_left_out_only_when_all_of_it_was_released() {
        const FULL: &str = "insufficient free shared HBM command pages";
        let inner = preparation_failed(FULL, Err("part 0 busy")).to_string();
        assert_eq!(left_out("gather", FULL.into(), Ok::<_, String>(())), Ok(format!("gather skipped: {FULL}")));
        for (why, undo, causes) in [
            (FULL, Err("bank 0 busy"), &["bank 0 busy"][..]),
            (&inner, Ok(()), &["part 0 busy"]),
            (&inner, Err("bank 0 busy"), &["part 0 busy", "bank 0 busy"]),
        ] {
            let told = left_out("gather", why.into(), undo).unwrap_err();
            assert!(told.starts_with(&format!("gather: {FULL}")) && causes.iter().all(|c| told.contains(c)), "{told}");
        }
    }

    #[test]
    fn bf16_u8_encoding_is_monotonic_and_preserves_zero_and_nonfinite() {
        assert_eq!(encode_bf16_u8(0x0000), 0);
        assert_eq!(encode_bf16_u8(0x8000), 0); // -0.0
        assert_eq!(encode_bf16_u8(0x3f80), 120); // 1.0
        assert_eq!(encode_bf16_u8(0xbf80), 120); // -1.0
        assert_eq!(encode_bf16_u8(0x4000), 128); // 2.0
        assert_eq!(encode_bf16_u8(0x4080), 136); // 4.0
        assert_eq!(encode_bf16_u8(0x7f80), 255); // +Inf
        assert_eq!(encode_bf16_u8(0x7fc0), 255); // NaN
        assert_eq!(encode_bf16_u8(0xffff), 255); // -NaN
        let mut prev = 0u8;
        for mag in 0u16..=0x7fff {
            let code = encode_bf16_u8(mag);
            assert!(code >= prev, "non-monotonic at {mag:#06x}: {code} < {prev}");
            if mag == 0 {
                assert_eq!(code, 0);
            } else if mag >= 0x7f80 {
                assert_eq!(code, 255);
            } else {
                assert!((1..=254).contains(&code));
            }
            prev = code;
        }
    }

    #[test]
    fn reduce_cells_covers_every_channel_and_flags_nonfinite() {
        // Test exact multiples (Glimmer 6656, Qwen3.8 5120) and non-multiple (300).
        for hidden in [256usize, 300, 1536, 5120, 6656] {
            let row_bytes = (hidden * 2).next_multiple_of(4);
            let mut raw = vec![0u8; 2 * row_bytes];
            // Layer 0: put 1.0 (0x3f80) at channel 0, -4.0 (0xc080) at last channel.
            raw[0..2].copy_from_slice(&0x3f80u16.to_le_bytes());
            let last = (hidden - 1) * 2;
            raw[last..last + 2].copy_from_slice(&0xc080u16.to_le_bytes());
            // Layer 1: put NaN (0x7fc1) at channel hidden / 2.
            let mid = row_bytes + (hidden / 2) * 2;
            raw[mid..mid + 2].copy_from_slice(&0x7fc1u16.to_le_bytes());

            let grid = reduce_cells(&raw, 2, hidden, row_bytes, 0).unwrap();
            assert_eq!((grid.count, grid.hidden, grid.data.len()), (256, hidden, 512));
            assert_eq!(grid.data[0], 120); // 1.0
            assert_eq!(grid.data[255], 136); // |-4.0|
            assert!(grid.data[1..255].iter().all(|&b| b == 0));
            assert_eq!(grid.data[256 + 128], 255); // NaN preserved
            assert_eq!(grid.data[256..].iter().filter(|&&b| b == 255).count(), 1);
        }
        // Small hidden < 256 uses hidden cells without empty groups.
        let mut small = vec![0u8; 8 * 2];
        small[6..8].copy_from_slice(&0x4000u16.to_le_bytes());
        let g = reduce_cells(&small, 1, 8, 16, 0).unwrap();
        assert_eq!((g.count, g.data.len(), g.data[3]), (8, 8, 128));
        assert!(reduce_cells(&small, 1, 9, 16, 0).is_none());
    }

    #[test]
    fn decode_routes_validates_bounds_and_distinctness() {
        let pack = |ids: &[i32]| ids.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
        let ok = pack(&[0, 5, 17, 42, 99, 128, 200, 255, 1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(
            decode_routes(&ok, 2, 8, 256).unwrap(),
            vec![0, 5, 17, 42, 99, 128, 200, 255, 1, 2, 3, 4, 5, 6, 7, 8]
        );
        // Duplicate in layer 0
        assert!(decode_routes(&pack(&[0, 5, 5, 42, 99, 128, 200, 255]), 1, 8, 256).is_none());
        // Out of range (>= experts or negative)
        assert!(decode_routes(&pack(&[0, 1, 2, 3, 4, 5, 6, 256]), 1, 8, 256).is_none());
        assert!(decode_routes(&pack(&[-1, 1, 2, 3, 4, 5, 6, 7]), 1, 8, 256).is_none());
        // Different expert count (128 experts, top-4)
        assert_eq!(decode_routes(&pack(&[3, 19, 64, 127]), 1, 4, 128).unwrap(), vec![3, 19, 64, 127]);
        assert!(decode_routes(&pack(&[3, 19, 64, 128]), 1, 4, 128).is_none());
    }

    #[test]
    fn shared_route_extraction_separates_lanes_across_layers_and_edma_padding() {
        // 3 layers, 4 lanes, 2 rows/lane, 8 bytes/row -> 64 B logical, padded to 128 B/layer.
        let (layers, lanes, each, row_bytes, stride) = (3, 4, 2u32, 8, 128);
        let mut all = vec![0xAAu8; layers * stride];
        for layer in 0..layers {
            for lane in 0..lanes {
                for r in 0..each as usize {
                    let at = layer * stride + (lane * each as usize + r) * row_bytes;
                    let a = (layer * 10 + lane + r * 50) as u32;
                    let b = (100 + layer * 10 + lane + r * 50) as u32;
                    all[at..at + 4].copy_from_slice(&a.to_le_bytes());
                    all[at + 4..at + 8].copy_from_slice(&b.to_le_bytes());
                }
            }
        }
        for lane in 0..lanes {
            let slice = extract_lane_routes(&all, layers, lanes, each, lane, row_bytes, stride).unwrap();
            let decoded = decode_routes(&slice, layers, 2, 256).unwrap();
            let expect: Vec<u16> = (0..layers as u16)
                .flat_map(|l| [l * 10 + lane as u16, 100 + l * 10 + lane as u16])
                .collect();
            assert_eq!(decoded, expect);
        }
        assert!(extract_lane_routes(&all, layers, lanes, each, 4, row_bytes, stride).is_none());
        let mut padded = vec![0xFFu8; 2 * 128];
        for (l, pair) in [[3i32, 9], [14, 27]].into_iter().enumerate() {
            padded[l * 128..l * 128 + 4].copy_from_slice(&pair[0].to_le_bytes());
            padded[l * 128 + 4..l * 128 + 8].copy_from_slice(&pair[1].to_le_bytes());
        }
        assert_eq!(decode_routes_strided(&padded, 2, 2, 256, 128), Some(vec![3, 9, 14, 27]));
    }

    #[test]
    fn route_and_cell_copy_widths_satisfy_edma_cache_line_alignment() {
        use g2cf_exec::{packets::dag::EdmaTransfer, tpc::Element};
        let arena = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, 16 << 20).unwrap().backing();
        for (span_bytes, width) in [(32u64, 128u64), (256, 128), (512, 512), (13312, 13312)] {
            let src = arena.subspan(0, span_bytes.max(width)).unwrap().subspan(0, width).unwrap();
            let dst = arena.subspan(1 << 20, width).unwrap();
            EdmaTransfer::linear(src, dst, width as u32, Element::U32).unwrap();
        }
    }

    #[test]
    fn flight_guard_bounds_in_flight_work_and_releases_on_drop() {
        let c = Arc::new(AtomicUsize::new(0));
        let g1 = FlightGuard::try_acquire(&c, 2).unwrap();
        let g2 = FlightGuard::try_acquire(&c, 2).unwrap();
        assert!(FlightGuard::try_acquire(&c, 2).is_none());
        drop(g1);
        let g3 = FlightGuard::try_acquire(&c, 2).unwrap();
        drop((g2, g3));
        assert_eq!(c.load(Ordering::Acquire), 0);
    }
}
