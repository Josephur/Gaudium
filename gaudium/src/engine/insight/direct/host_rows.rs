//! Shared host-side reader for committed BF16 hidden rows retained in HBM until step drain.
//!
//! Both decode capture (`decode_capture::Capture`) and per-token Direct steering readouts bind
//! their requested tap keys into one [`HostRows`] instance sitting beside them in the worker's
//! step context. Within one drained step (`begin_step`), two consumers whose tap keys resolve to
//! the exact same bound device slice `(buffer, offset, bytes)` share a single `download_range`
//! transfer; keys resolving to different buffers or spans (for example a distinct pre-steer
//! residual vs. a post-steer capture output) are downloaded separately.

use super::{
    lanes::{Shape, StepPlanes},
    TapSource, View,
};
use g2cf_exec::{
    arena::Span,
    runtime::dag::ResidentBuffer,
};
use std::collections::BTreeMap;

/// Backing buffer handle exposing its full resident span (real [`ResidentBuffer`] in production,
/// [`Span`] in card-free host tests).
pub(crate) trait BufferSpan: Copy + Eq {
    fn buffer_span(self) -> Span;
}

impl BufferSpan for ResidentBuffer {
    fn buffer_span(self) -> Span {
        self.span()
    }
}

#[cfg(test)]
impl BufferSpan for Span {
    fn buffer_span(self) -> Span {
        self
    }
}

/// Position of a hidden-row tap relative to activation steering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum TapPosition {
    /// Default post-layer hidden output exposed by `TapSource::hidden` / `hidden_of_set`.
    Hidden,
    /// Explicit unsteered residual immediately before `gaudium_steer` (when distinct from
    /// `Hidden`).
    PreSteer,
}

/// Logical identity of one host-readable hidden row tap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TapKey {
    pub(crate) unit: u64,
    pub(crate) pos: TapPosition,
}

impl TapKey {
    pub(crate) const fn hidden(unit: u64) -> Self {
        Self { unit, pos: TapPosition::Hidden }
    }

    #[allow(dead_code)]
    pub(crate) const fn pre_steer(unit: u64) -> Self {
        Self { unit, pos: TapPosition::PreSteer }
    }
}

/// Exact physical slice in HBM for intra-step download deduplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SliceKey<B> {
    buffer: B,
    offset: u64,
    bytes: u64,
}

/// Validates that `width` rows of `row_bytes` (spaced `stride` bytes apart) fit within `span`
/// inside `buffer`, and that the packed row payload fits within `u32::MAX`.
// TODO(proof #1217): the visible bytes of every bound row lie within both the tensor
// view and its resident allocation, and fit in a GDMTAPS1 / wire record.
pub(crate) fn checked(
    buffer: Span,
    span: Span,
    width: u32,
    row_bytes: u64,
    stride: u64,
) -> Result<(), String> {
    if row_bytes == 0 || row_bytes > stride {
        return Err("host rows: invalid stride of a hidden row".into());
    }
    let extent = u64::from(width.saturating_sub(1))
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes));
    let end = span
        .address()
        .checked_sub(buffer.address())
        .and_then(|offset| offset.checked_add(span.bytes()));
    if width == 0
        || extent.is_none_or(|n| n > span.bytes())
        || end.is_none_or(|end| end > buffer.bytes())
        || row_bytes
            .checked_mul(u64::from(width))
            .is_none_or(|n| n > u64::from(u32::MAX))
    {
        return Err("host rows: hidden rows exceed their bound view".into());
    }
    Ok(())
}

/// Strips HBM row-stride padding from `accepted` leading committed rows in place.
// TODO(proof #1217): returns exact `accepted * row_bytes` packed bytes for `accepted > 0`.
pub(crate) fn pack_rows(
    mut bytes: Vec<u8>,
    accepted: usize,
    row_bytes: usize,
    stride: usize,
) -> Result<Vec<u8>, String> {
    if accepted == 0 || row_bytes == 0 || row_bytes > stride {
        return Err("host rows: invalid row packing parameters".into());
    }
    let expected = (accepted - 1)
        .checked_mul(stride)
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or("host rows: row byte length overflow")?;
    if bytes.len() != expected {
        return Err("host rows: incomplete hidden rows".into());
    }
    if row_bytes != stride {
        for row in 1..accepted {
            bytes.copy_within(row * stride..row * stride + row_bytes, row * row_bytes);
        }
        bytes.truncate(accepted * row_bytes);
    }
    Ok(bytes)
}

/// Shared committed-row reader bound once against a Direct engine's retained hidden planes.
pub(crate) struct HostRows<B: BufferSpan = ResidentBuffer> {
    lanes: usize,
    row_bytes: u64,
    stride: u64,
    keys: Vec<TapKey>,
    own: BTreeMap<(usize, u32, bool), Vec<Option<(B, Span)>>>,
    shared: BTreeMap<Shape, Vec<Option<(B, Span)>>>,
    step_cache: Vec<(SliceKey<B>, Vec<u8>)>,
}

impl HostRows<ResidentBuffer> {
    /// Binds every requested [`TapKey`] (all `TapPosition::Hidden`) against `source` across all
    /// own-lane widths/parities and (when `lanes > 1`) shared multi-lane step shapes.
    pub(crate) fn bind(
        source: &dyn TapSource,
        lanes: usize,
        row_bytes: u64,
        stride: u64,
        requested: &[TapKey],
    ) -> Result<Self, String> {
        Self::bind_union(source, lanes, row_bytes, stride, requested, &[])
    }

    /// Binds the deduplicated union of `required` keys (which MUST resolve on every step width,
    /// parity, and shared shape) and `optional` keys (kept when `source` exposes them, bound as
    /// `None` when not retained in this layout) against `source`.
    pub(crate) fn bind_union(
        source: &dyn TapSource,
        lanes: usize,
        row_bytes: u64,
        stride: u64,
        required: &[TapKey],
        optional: &[TapKey],
    ) -> Result<Self, String> {
        if lanes == 0 {
            return Err("host rows: lane count must be non-zero".into());
        }
        if row_bytes == 0 || row_bytes > stride {
            return Err("host rows: invalid stride of a hidden row".into());
        }
        let mut keys = Vec::new();
        let mut is_req = Vec::new();
        for &key in required {
            if key.pos != TapPosition::Hidden {
                return Err("host rows: TapSource::hidden binds TapPosition::Hidden keys only".into());
            }
            if !keys.contains(&key) {
                keys.push(key);
                is_req.push(true);
            }
        }
        for &key in optional {
            if key.pos != TapPosition::Hidden {
                return Err("host rows: TapSource::hidden binds TapPosition::Hidden keys only".into());
            }
            if !keys.contains(&key) {
                keys.push(key);
                is_req.push(false);
            }
        }
        let mut own = BTreeMap::new();
        for lane in 0..lanes {
            for width in source.widths() {
                for &odd in source.parities() {
                    let views: Vec<Option<View>> = keys
                        .iter()
                        .zip(&is_req)
                        .map(|(key, &req)| match source.hidden(key.unit, lane, width, odd) {
                            Ok(view) => Ok(Some(view)),
                            Err(e) if req => Err(e),
                            Err(_) => Ok(None),
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    own.insert((lane, width, odd), views);
                }
            }
        }
        let mut shared = BTreeMap::new();
        if lanes > 1 {
            let lane_u32 = u32::try_from(lanes).map_err(|_| "host rows: lane count overflow")?;
            for shape in source.sets(lane_u32) {
                let views: Vec<Option<View>> = keys
                    .iter()
                    .zip(&is_req)
                    .map(|(key, &req)| match source.hidden_of_set(key.unit, shape) {
                        Ok(view) => Ok(Some(view)),
                        Err(e) if req => Err(e),
                        Err(_) => Ok(None),
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                shared.insert(shape, views);
            }
        }
        Self::bind_with_views(lanes, row_bytes, stride, keys, own, shared)
    }

    /// Binds one shared [`HostRows`] for whichever of `capture` and `steer` are active on this
    /// load. Returns `Ok(None)` when neither consumer is configured (zero host/device cost).
    ///
    /// Capture units and the steering trigger layer are required; non-trigger layers of the
    /// steering patch are optional (retained when the family keeps them, `None` -> JSON `null`
    /// otherwise).
    pub(crate) fn bind_for_consumers(
        source: &dyn TapSource,
        lanes: usize,
        row_bytes: u64,
        stride: u64,
        capture: Option<&super::decode_capture::Plan>,
        steer: Option<&crate::engine::direct_steer::SteerPlan>,
    ) -> Result<Option<Self>, String> {
        if capture.is_none() && steer.is_none() {
            return Ok(None);
        }
        let mut required = Vec::new();
        let mut optional = Vec::new();
        if let Some(plan) = capture {
            required.extend(plan.units().map(|u| TapKey::hidden(u as u64)));
        }
        if let Some(st) = steer {
            required.push(TapKey::hidden(st.layer as u64));
            for l in &st.steering.patch.layers {
                if l.layer as usize != st.layer {
                    optional.push(TapKey::hidden(l.layer));
                }
            }
        }
        Self::bind_union(source, lanes, row_bytes, stride, &required, &optional).map(Some)
    }
}

impl<B: BufferSpan> HostRows<B> {
    /// Constructs a validated [`HostRows`] from explicit per-key `Option<(B, Span)>` tables (used
    /// when distinct pre-steer views or optional non-trigger patch layers are present).
    pub(crate) fn bind_with_views(
        lanes: usize,
        row_bytes: u64,
        stride: u64,
        keys: Vec<TapKey>,
        own: BTreeMap<(usize, u32, bool), Vec<Option<(B, Span)>>>,
        shared: BTreeMap<Shape, Vec<Option<(B, Span)>>>,
    ) -> Result<Self, String> {
        if lanes == 0 {
            return Err("host rows: lane count must be non-zero".into());
        }
        if row_bytes == 0 || row_bytes > stride {
            return Err("host rows: invalid stride of a hidden row".into());
        }
        if own.is_empty() && shared.is_empty() {
            return Err("host rows: no bound decode width".into());
        }
        let n_keys = keys.len();
        for (&(lane, width, _), views) in &own {
            if lane >= lanes || views.len() != n_keys {
                return Err("host rows: invalid own-step view table".into());
            }
            for &(buf, span) in views.iter().flatten() {
                checked(buf.buffer_span(), span, width, row_bytes, stride)?;
            }
        }
        for (&(n, each), views) in &shared {
            let total_rows = n
                .checked_mul(each)
                .filter(|&r| r > 0)
                .ok_or("host rows: invalid shared-step shape")?;
            if usize::try_from(n).ok().is_none_or(|c| c > lanes) || views.len() != n_keys {
                return Err("host rows: invalid shared-step view table".into());
            }
            for &(buf, span) in views.iter().flatten() {
                checked(buf.buffer_span(), span, total_rows, row_bytes, stride)?;
            }
        }
        Ok(Self {
            lanes,
            row_bytes,
            stride,
            keys,
            own,
            shared,
            step_cache: Vec::new(),
        })
    }

    /// Starts a new drained step, clearing intra-step download deduplication state while retaining
    /// backing capacity.
    pub(crate) fn begin_step(&mut self) {
        self.step_cache.clear();
    }

    /// Resolves `(buffer, byte_offset, byte_len)` for `lane`'s `committed` leading rows of `key`
    /// in step `of`. Returns `Ok(None)` if `key` was bound as unretained (`None`) for this step.
    pub(crate) fn resolve_slice(
        &self,
        of: StepPlanes,
        lane: usize,
        committed: usize,
        key: TapKey,
    ) -> Result<Option<(B, u64, u64)>, String> {
        if committed == 0 {
            return Err("host rows: committed row count must be non-zero".into());
        }
        let key_idx = self
            .keys
            .iter()
            .position(|&k| k == key)
            .ok_or("host rows: requested tap key is not bound")?;
        let (view, row_start) = match of {
            StepPlanes::Own { width, odd } => {
                if lane >= self.lanes || committed > width as usize {
                    return Err("host rows: invalid lane or committed count".into());
                }
                let views = self
                    .own
                    .get(&(lane, width, odd))
                    .or_else(|| self.own.get(&(lane, width, false)))
                    .ok_or("host rows: unbound decode width or parity")?;
                (views[key_idx], 0u64)
            }
            StepPlanes::Shared(_) | StepPlanes::Set { .. } => {
                let (shape @ (_, each), place) = of
                    .part(self.lanes, lane)
                    .ok_or("host rows: lane absent from shared step")?;
                if committed > each as usize {
                    return Err("host rows: committed count exceeds lane step width".into());
                }
                let views = self
                    .shared
                    .get(&shape)
                    .ok_or("host rows: unbound shared decode shape")?;
                (views[key_idx], place * u64::from(each))
            }
        };
        let Some((buffer, span)) = view else {
            return Ok(None);
        };
        let base_off = span
            .address()
            .checked_sub(buffer.buffer_span().address())
            .ok_or("host rows: span outside resident buffer")?;
        let lane_off = row_start
            .checked_mul(self.stride)
            .and_then(|o| base_off.checked_add(o))
            .ok_or("host rows: slice offset overflow")?;
        let bytes = u64::try_from(committed - 1)
            .ok()
            .and_then(|r| r.checked_mul(self.stride))
            .and_then(|n| n.checked_add(self.row_bytes))
            .ok_or("host rows: slice byte length overflow")?;
        Ok(Some((buffer, lane_off, bytes)))
    }

    /// Reads and stride-packs `committed` rows for `(of, lane, key)`, reusing an earlier download
    /// from the same drained step whenever `(buffer handle, offset, bytes)` matches identically.
    pub(crate) fn read_key_with<F>(
        &mut self,
        of: StepPlanes,
        lane: usize,
        committed: usize,
        key: TapKey,
        mut download: F,
    ) -> Result<Option<&[u8]>, String>
    where
        F: FnMut(B, u64, u64) -> Result<Vec<u8>, String>,
    {
        let Some((buffer, offset, bytes)) = self.resolve_slice(of, lane, committed, key)? else {
            return Ok(None);
        };
        // TODO(proof #1217): deduplicate only a slice of the same SDK handle, including its session.
        let slice_key = SliceKey {
            buffer,
            offset,
            bytes,
        };
        if let Some(pos) = self.step_cache.iter().position(|(k, _)| *k == slice_key) {
            return Ok(Some(&self.step_cache[pos].1));
        }
        let raw = download(buffer, offset, bytes)?;
        let packed = pack_rows(raw, committed, self.row_bytes as usize, self.stride as usize)?;
        self.step_cache.push((slice_key, packed));
        Ok(Some(&self.step_cache.last().unwrap().1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn checked_validates_bounds_stride_and_record_limits() {
        let backing = Arena::hbm(0x1001_6000_0000_0000, 32 << 30).unwrap().backing();
        let buffer = backing.subspan(4096, 4096).unwrap();
        let view = buffer.subspan(64, 32).unwrap();
        assert!(checked(buffer, view, 3, 4, 8).is_ok());
        assert!(checked(buffer, view, 0, 4, 8).is_err());
        assert!(checked(buffer, view, 5, 4, 8).is_err());
        assert!(checked(buffer, view, 1, 0, 8).is_err());
        assert!(checked(buffer, view, 1, 10, 8).is_err());
        assert!(checked(buffer, backing.subspan(0, 32).unwrap(), 1, 4, 8).is_err());
        assert!(checked(buffer, backing.subspan(8192 - 8, 32).unwrap(), 1, 4, 8).is_err());
        assert!(checked(backing, backing, 1 << 16, 1 << 16, 1 << 16).is_err());
    }

    #[test]
    fn deduplicates_identical_views_and_separates_distinct_pre_vs_post_steer_views() {
        let backing = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let shared_span = backing.subspan(128, 64).unwrap();
        let distinct_span = backing.subspan(256, 64).unwrap();

        let k_hidden_same = TapKey::hidden(5);
        let k_pre_same = TapKey::pre_steer(5);
        let k_hidden_post = TapKey::hidden(7);
        let k_pre_distinct = TapKey::pre_steer(7);
        let k_unretained = TapKey::hidden(9);

        let keys = vec![k_hidden_same, k_pre_same, k_hidden_post, k_pre_distinct, k_unretained];
        let mut own = BTreeMap::new();
        own.insert(
            (0, 4, false),
            vec![
                Some((backing, shared_span)),
                Some((backing, shared_span)),
                Some((backing, shared_span)),
                Some((backing, distinct_span)),
                None,
            ],
        );
        let mut rows = HostRows::bind_with_views(1, 4, 8, keys, own, BTreeMap::new()).unwrap();
        rows.begin_step();

        let downloads = std::cell::RefCell::new(Vec::new());
        let mut dl = |b: Span, off: u64, n: u64| -> Result<Vec<u8>, String> {
            downloads.borrow_mut().push((b.address(), off, n));
            let base = if off == 128 { 10u8 } else { 50u8 };
            assert_eq!(n, 12);
            Ok(vec![
                base, base + 1, base + 2, base + 3, 99, 99, 99, 99,
                base + 4, base + 5, base + 6, base + 7,
            ])
        };

        let of = StepPlanes::Own { width: 4, odd: false };
        let a = rows.read_key_with(of, 0, 2, k_hidden_same, &mut dl).unwrap().unwrap().to_vec();
        let b = rows.read_key_with(of, 0, 2, k_pre_same, &mut dl).unwrap().unwrap().to_vec();
        assert_eq!(a, vec![10, 11, 12, 13, 14, 15, 16, 17]);
        assert_eq!(b, a);
        assert_eq!(downloads.borrow().len(), 1, "identical bound view and prefix must share one download");

        let c = rows.read_key_with(of, 0, 2, k_pre_distinct, &mut dl).unwrap().unwrap().to_vec();
        assert_eq!(c, vec![50, 51, 52, 53, 54, 55, 56, 57]);
        assert_eq!(downloads.borrow().len(), 2, "distinct pre/post-steer views must download separately");

        assert!(rows.read_key_with(of, 0, 2, k_unretained, &mut dl).unwrap().is_none());
        assert_eq!(downloads.borrow().len(), 2);

        rows.begin_step();
        let _ = rows.read_key_with(of, 0, 2, k_hidden_same, &mut dl).unwrap().unwrap();
        assert_eq!(downloads.borrow().len(), 3);
    }

    #[test]
    fn distinct_handles_at_one_address_are_checked_separately() {
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Handle(Span, u64);
        impl BufferSpan for Handle {
            fn buffer_span(self) -> Span { self.0 }
        }
        let buffer = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let view = buffer.subspan(128, 8).unwrap();
        let keys = [TapKey::hidden(1), TapKey::hidden(2)];
        let views = vec![Some((Handle(buffer, 1), view)), Some((Handle(buffer, 2), view))];
        let own = BTreeMap::from([((0, 1, false), views)]);
        let mut rows = HostRows::bind_with_views(1, 8, 8, keys.to_vec(), own, BTreeMap::new()).unwrap();
        let of = StepPlanes::Own { width: 1, odd: false };
        let download = |handle: Handle, _, bytes| {
            if handle.1 == 1 { Ok(vec![0; bytes as usize]) } else { Err("foreign handle".into()) }
        };
        assert!(rows.read_key_with(of, 0, 1, keys[0], download).unwrap().is_some());
        assert_eq!(rows.read_key_with(of, 0, 1, keys[1], download), Err("foreign handle".into()));
    }

    #[test]
    fn shared_multi_lane_step_slices_each_lane_committed_prefix_independently() {
        let backing = Arena::hbm(0x1001_6000_0000_0000, 4096).unwrap().backing();
        let span = backing.subspan(64, 64).unwrap();
        let key = TapKey::hidden(3);
        let mut shared = BTreeMap::new();
        shared.insert((2, 4), vec![Some((backing, span))]);
        let mut rows = HostRows::bind_with_views(2, 4, 8, vec![key], BTreeMap::new(), shared).unwrap();
        rows.begin_step();

        let mut seen = Vec::new();
        let mut dl = |_: Span, off: u64, n: u64| -> Result<Vec<u8>, String> {
            seen.push((off, n));
            Ok(vec![(off & 0xff) as u8; n as usize])
        };

        let r0 = rows.read_key_with(StepPlanes::Shared(4), 0, 2, key, &mut dl).unwrap().unwrap();
        assert_eq!(r0.len(), 8);
        let r1 = rows.read_key_with(StepPlanes::Shared(4), 1, 1, key, &mut dl).unwrap().unwrap();
        assert_eq!(r1.len(), 4);
        assert_eq!(seen, vec![(64, 12), (96, 4)]);

        let mut shared3 = BTreeMap::new();
        shared3.insert((2, 4), vec![Some((backing, span))]);
        let rows3 = HostRows::bind_with_views(3, 4, 8, vec![key], BTreeMap::new(), shared3).unwrap();
        let (_, off2, bytes2) = rows3
            .resolve_slice(StepPlanes::Set { each: 4, lanes: 0b101 }, 2, 3, key)
            .unwrap()
            .unwrap();
        assert_eq!((off2, bytes2), (64 + 4 * 8, 2 * 8 + 4));
        assert!(rows3.resolve_slice(StepPlanes::Set { each: 4, lanes: 0b101 }, 1, 1, key).is_err());
    }
}
