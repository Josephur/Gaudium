//! A lane's kept state on one card as one block of bytes, whole or as a difference.
//!
//! A stage image in lane-independent order. Only append-only rows can still be read
//! from the device at retirement. All mutable data comes from the READ checkpoint.
use super::*;
use crate::engine::multi_card::worker::{PrefixData, PrefixOp, PrefixPart, PREFIX_CHUNK};

#[derive(Clone, Copy)]
enum Field {
    Slots,
    Hidden,
    State(usize, Span),
    Conv(usize),
    Kp(usize, Span),
    P(usize, Span),
    Rows(Span),
}

impl Field {
    fn span(self) -> Option<Span> {
        match self {
            Self::State(_, s)
            | Self::Kp(_, s)
            | Self::P(_, s)
            | Self::Rows(s) => Some(s),
            _ => None,
        }
    }

    fn saved(self, c: &LaneGdpCheckpoint) -> Option<&[u8]> {
        match self {
            Self::State(i, _) => Some(&c.gdp_state[i]),
            Self::Conv(i) => Some(&c.gdp_conv[i]),
            Self::Kp(i, _) => c.gdp_kp[i].as_deref(),
            Self::P(i, _) => c.gdp_p[i].as_deref(),
            _ => None,
        }
    }
}

struct Layout {
    fields: Vec<(Field, u64)>,
    total: u64,
    rows_bytes: u64,
    hidden: usize,
}

impl Layout {
    // TODO(proof #1217): each field fits the bound lane, and no shifted row reads beyond the key.
    fn new(bound: &BoundLaneState, pos: u64, valid: u64, dim: usize) -> Result<Self, String> {
        let pos = u32::try_from(pos).map_err(|_| "invalid prefix length")?;
        if valid >= u64::from(pos) {
            return Err("MTP prefix includes a token outside the checkpoint".into());
        }
        let hidden = if bound.mtp.is_empty() {
            0
        } else {
            dim.checked_mul(pos as usize - valid as usize)
                .ok_or("hidden prefix overflow")?
        };
        let mut fields = vec![
            (Field::Slots, bound.gdp.len() as u64 * 4),
            (Field::Hidden, hidden as u64 * 2),
        ];
        for (i, block) in bound.gdp.iter().enumerate() {
            // All ring slots have the same size. The import reads their actual
            // indices from Slots before writing the first convolution byte.
            let g = block.checkpoint(u64::from(pos), 0).map_err(|e| e.to_string())?;
            fields.push((Field::State(i, g.state), g.state.bytes()));
            fields.push((Field::Conv(i), g.conv.bytes()));
            if let Some(s) = g.kp {
                fields.push((Field::Kp(i, s), s.bytes()));
            }
            if let Some(s) = g.p {
                fields.push((Field::P(i, s), s.bytes()));
            }
        }
        let mut rows_bytes = 0u64;
        for (mtp, len) in [(false, pos), (true, valid as u32)] {
            for (_, shifted, span) in bound
                .append_only_prefix_spans(len)
                .map_err(|e| e.to_string())?
            {
                if mtp == shifted {
                    rows_bytes = rows_bytes
                        .checked_add(span.bytes())
                        .ok_or("prefix rows overflow")?;
                    fields.push((Field::Rows(span), span.bytes()));
                }
            }
        }
        let total = fields
            .iter()
            .try_fold(0u64, |sum, f| sum.checked_add(f.1))
            .ok_or("prefix size overflow")?;
        Ok(Self {
            fields,
            total,
            rows_bytes,
            hidden,
        })
    }

    // TODO(proof #1217): each reused interval starts at the same lane address and is a prefix of its new field.
    fn delta(&mut self, old: &Layout) -> Result<Vec<u8>, String> {
        let mut plan = Vec::new();
        let mut pair = |before: u64, after: u64| {
            plan.extend(before.to_le_bytes());
            plan.extend(after.to_le_bytes());
        };
        pair(old.total - old.rows_bytes, self.total - self.rows_bytes);
        let mut previous = old
            .fields
            .iter()
            .filter_map(|(f, _)| match f {
                Field::Rows(s) => Some(*s),
                _ => None,
            })
            .peekable();
        for (field, n) in &mut self.fields {
            let Field::Rows(span) = field else { continue };
            // A zero shifted length omits the parent's MTP spans.
            let before = previous
                .next_if(|s| s.address() == span.address())
                .map_or(0, |s| s.bytes());
            pair(before, *n);
            *n = n.checked_sub(before).ok_or("prefix field shrank")?;
            if *n > 0 {
                *span = span.subspan(before, *n).map_err(|e| e.to_string())?;
            }
        }
        if previous.next().is_some() {
            return Err("unmatched prefix field".into());
        }
        self.total -= old.rows_bytes;
        self.rows_bytes -= old.rows_bytes;
        Ok(plan)
    }

    // TODO(proof #1217): intersections partition the chunk and stay within each field.
    fn visit(
        &self,
        offset: u64,
        bytes: &mut [u8],
        mut copy: impl FnMut(Field, usize, &mut [u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        if offset >= self.total
            || !offset.is_multiple_of(PREFIX_CHUNK as u64)
            || bytes.len() as u64 != (self.total - offset).min(PREFIX_CHUNK as u64)
        {
            return Err("invalid prefix chunk extent".into());
        }
        let mut start = 0;
        for &(field, len) in &self.fields {
            let first = start.max(offset);
            let end = (start + len).min(offset + bytes.len() as u64);
            if end > first {
                copy(
                    field,
                    (first - start) as usize,
                    &mut bytes[(first - offset) as usize..(end - offset) as usize],
                )?;
            }
            start += len;
        }
        Ok(())
    }
}

// TODO(proof #1217): the transferred subrange belongs to the same arena as the lane.
fn region(base: Span, span: Span, from: usize, n: usize) -> Result<CardSpan, String> {
    let s = span
        .subspan(from as u64, n as u64)
        .map_err(|e| e.to_string())?;
    let offset = s
        .address()
        .checked_sub(base.address())
        .ok_or("prefix below arena")?;
    base.subspan(offset, s.bytes()).map_err(|e| e.to_string())?;
    CardSpan::checked_hbm(s.address(), 0, offset, s.bytes())
}

pub(super) fn transfer(
    stage: &mut DirectStageBackend,
    mut part: PrefixPart,
) -> Result<PrefixData, String> {
    let bound = stage.bound_lane(part.lane)?;
    if !bound.mtp.is_empty()
        && part.pos.saturating_sub(part.valid) > u64::from(stage.arena.border_rows) + 1
    {
        return Err("unprimed MTP tail exceeds checkpoint capacity".into());
    }
    let mut layout = Layout::new(&bound, part.pos, part.valid, stage.spec.dim as usize)?;
    if let PrefixOp::Delta {
        base,
        shifted,
        offset,
    } = part.op
    {
        if base >= part.pos || shifted >= base || shifted > part.valid {
            return Err("invalid stage delta bounds".into());
        }
        let old = Layout::new(&bound, base, shifted, stage.spec.dim as usize)?;
        let bytes = layout.delta(&old)?;
        let Some(offset) = offset else {
            return Ok(PrefixData {
                total: layout.total,
                rows_bytes: layout.rows_bytes,
                bytes,
            });
        };
        part.op = PrefixOp::Read { offset };
    }
    let mut io = SharedCardMemoryIo::new(stage.shared.clone());
    let base = stage.arena_base()?;
    copy_part(
        &mut io,
        base,
        &bound,
        &layout,
        &mut stage.lane_states[part.lane],
        part,
    )
}

fn copy_part(
    io: &mut impl CardMemoryIo,
    base: Span,
    bound: &BoundLaneState,
    layout: &Layout,
    st: &mut LaneRuntimeState,
    part: PrefixPart,
) -> Result<PrefixData, String> {
    let PrefixPart { pos, valid, op, .. } = part;
    let mut reply = PrefixData {
        total: layout.total,
        rows_bytes: layout.rows_bytes,
        bytes: Vec::new(),
    };
    match op {
        PrefixOp::Delta { .. } => return Err("unplanned delta".into()),
        PrefixOp::Layout => {}
        PrefixOp::Measure | PrefixOp::Read { .. } => {
            let Some(c) = st.checkpoints.get(&pos) else {
                // The local checkpoint policy may already have evicted this position.
                reply.total = 0;
                return Ok(reply);
            };
            if layout.hidden > 0 && (c.mtp_h_base > valid || c.mtp_h.len() < layout.hidden) {
                reply.total = 0;
                return Ok(reply);
            }
            let PrefixOp::Read { offset } = op else {
                return Ok(reply);
            };
            reply.bytes.resize(
                layout.total.saturating_sub(offset).min(PREFIX_CHUNK as u64) as usize,
                0,
            );
            layout.visit(offset, &mut reply.bytes, |field, from, out| {
                match field {
                    Field::Slots => {
                        for (dst, word) in out.chunks_exact_mut(4).zip(&c.conv_slot[from / 4..]) {
                            dst.copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    Field::Hidden => {
                        for (dst, word) in out
                            .chunks_exact_mut(2)
                            .zip(&c.mtp_h[c.mtp_h.len() - layout.hidden + from / 2..])
                        {
                            dst.copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    Field::Rows(span) => {
                        io.read_from_card(region(base, span, from, out.len())?, out)?
                    }
                    _ => {
                        let src = field
                            .saved(c)
                            .and_then(|v| v.get(from..from + out.len()))
                            .ok_or("missing prefix state")?;
                        out.copy_from_slice(src);
                    }
                }
                Ok(())
            })?;
        }
        PrefixOp::Write {
            offset,
            total,
            bytes,
        } => {
            let mut bytes = bytes.into_received()?;
            // TODO(proof #1217): publish a lane cursor only after every ordered chunk was uploaded.
            if layout.total != total || (offset != 0 && st.import != Some((pos, valid, offset))) {
                return Err("incompatible or out-of-order prefix".into());
            }
            if offset == 0 {
                *st = LaneRuntimeState::new(bound.gdp.len());
                st.pending_mtp_h.resize(layout.hidden, 0);
            }
            layout.visit(offset, &mut bytes, |field, from, input| {
                match field {
                    Field::Slots => {
                        for (i, raw) in input.chunks_exact(4).enumerate() {
                            let slot = u32::from_le_bytes(raw.try_into().unwrap());
                            let index = from / 4 + i;
                            if slot >= bound.gdp[index].conv_total_slots() {
                                return Err("invalid prefix convolution slot".into());
                            }
                            st.conv_slot[index] = slot;
                        }
                    }
                    Field::Hidden => {
                        for (dst, raw) in st.pending_mtp_h[from / 2..]
                            .iter_mut()
                            .zip(input.chunks_exact(2))
                        {
                            *dst = u16::from_le_bytes(raw.try_into().unwrap());
                        }
                    }
                    _ => {
                        let target = match field {
                            Field::Conv(i) => bound.gdp[i].conv_slot(st.conv_slot[i]).map_err(|e| e.to_string())?,
                            _ => field.span().ok_or("missing prefix field")?,
                        };
                        io.write_to_card(region(base, target, from, input.len())?, input)?;
                    }
                }
                Ok(())
            })?;
            let end = offset + bytes.len() as u64;
            st.import = (end < total).then_some((pos, valid, end));
            if end == total {
                st.pos = pos;
                st.mtp_pos = valid;
                st.pending_mtp_h_base = valid;
            }
        }
    }
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::nemochonk::{
        spec::tests::{flash_spec_for_tests, nano_spec_for_tests},
        state::{LaneStatePlan, StateLayoutConfig},
    };
    use g2cf_exec::arena::Arena;

    #[test]
    fn cache_ram_stage_layout_includes_grid_scales_and_only_valid_shifted_rows() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            for kv in [KvCacheFormat::Bf16, KvCacheFormat::Fp8Group128F32Scale] {
                for idx in [IndexerCacheFormat::Bf16, IndexerCacheFormat::Fp8Group128] {
                    let cfg = StateLayoutConfig::from_spec(&spec, 131_200, 2, true)
                        .with_cache_formats(Some(kv), Some(idx));
                    let plan = LaneStatePlan::plan(&spec, &cfg).unwrap();
                    let backing = Arena::hbm(
                        0x1001_6000_8000_0000,
                        plan.total_lanes_bytes.next_multiple_of(4096),
                    )
                    .unwrap()
                    .backing();
                    let bound = plan.bind_lane(plan.lane_span(backing, 1).unwrap()).unwrap();
                    let mtp_row = plan
                        .mtp_blocks
                        .iter()
                        .map(|s| {
                            s.k_row_bytes
                                + s.v_row_bytes
                                + s.kv_scale_row_bytes
                                + s.idx_k_row_bytes
                                + s.idx_k_scale_row_bytes
                        })
                        .sum::<u64>();
                    let trunk_row = plan.summary.trunk_kv_bytes_per_token
                        + plan.summary.trunk_indexer_bytes_per_token;
                    assert!(mtp_row > 0 && trunk_row > 0);
                    for pos in [32_768, 65_536, 131_072] {
                        for gap in [1, 17, 1024] {
                            let mut layout =
                                Layout::new(&bound, pos, pos - gap, plan.dim as usize).unwrap();
                            assert_eq!(layout.rows_bytes, trunk_row * pos + mtp_row * (pos - gap));
                            assert_eq!(layout.hidden as u64, gap * u64::from(plan.dim));
                            let recurrent = bound
                                .gdp
                                .iter()
                                .map(|g| g.state_slot_bytes + g.conv_slot_bytes + 4)
                                .sum::<u64>();
                            assert_eq!(
                                layout.total,
                                layout.rows_bytes + recurrent + layout.hidden as u64 * 2
                            );
                            let old = Layout::new(&bound, pos / 2, pos / 2 - 1, plan.dim as usize)
                                .unwrap();
                            let full = layout.total;
                            let pairs = layout.delta(&old).unwrap();
                            assert_eq!(layout.total + old.rows_bytes, full);
                            assert_eq!(
                                layout.rows_bytes,
                                trunk_row * (pos / 2) + mtp_row * (pos / 2 + 1 - gap)
                            );
                            let suffixes = layout
                                .fields
                                .iter()
                                .filter_map(|(field, n)| match field {
                                    Field::Rows(span) => Some((span.address(), *n)),
                                    _ => None,
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(pairs.len(), (1 + suffixes.len()) * 16);
                            for ((start, n), (field, before)) in suffixes.into_iter().zip(
                                old.fields
                                    .iter()
                                    .filter(|(f, _)| matches!(f, Field::Rows(_))),
                            ) {
                                assert_eq!(start, field.span().unwrap().address() + before);
                                assert!(n > 0);
                            }
                        }
                        assert!(Layout::new(&bound, pos, pos, plan.dim as usize).is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn cache_ram_saves_only_the_live_slots_across_chunk_boundaries() {
        for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
            for drafted in [false, true] {
                let cfg = StateLayoutConfig::from_spec(&spec, 4096, 2, drafted);
                let plan = LaneStatePlan::plan(&spec, &cfg).unwrap();
                let backing = Arena::hbm(0x1001_6000_8000_0000, plan.total_lanes_bytes.next_multiple_of(4096)).unwrap().backing();
                let bound = plan.bind_lane(plan.lane_span(backing, 1).unwrap()).unwrap();
                assert!(!bound.gdp.is_empty());
                for g in &bound.gdp {
                    let slots = u64::from(g.slots);
                    let conv = g.conv_total_slots() - 1;
                    assert!(g.checkpoint(16, conv + 1).is_err());
                    for pos in [0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
                        let saved = g.checkpoint(pos, conv).unwrap();
                        let index = (pos / 16) % slots;
                        assert_eq!(saved.state, g.state_slot(index as u32).unwrap());
                        assert_eq!(saved.conv, g.conv_slot(conv).unwrap());
                        for (grid, active) in [(g.kp, saved.kp), (g.p, saved.p)] {
                            let grid = grid.unwrap();
                            let stride = grid.bytes() / slots;
                            let want = (pos % 16 != 0).then(|| grid.subspan(index * stride, stride).unwrap());
                            assert_eq!(active, want);
                        }
                    }
                }
                // The fixed header can grow or shrink. Only append-only rows
                // carry over when the next prompt lands on the opposite side.
                for (a, b) in [(16, 17), (31, 32), (32, 47), (47, 48), (49, 63)] {
                    let old = Layout::new(&bound, a, a - 1, plan.dim as usize).unwrap();
                    let mut new = Layout::new(&bound, b, b - 1, plan.dim as usize).unwrap();
                    let (before, after) = (old.total - old.rows_bytes, new.total - new.rows_bytes);
                    assert_eq!(before.cmp(&after), (a % 16 != 0).cmp(&(b % 16 != 0)));
                    let total = new.total;
                    let delta = new.delta(&old).unwrap();
                    assert_eq!(delta[..8], before.to_le_bytes());
                    assert_eq!(delta[8..16], after.to_le_bytes());
                    assert_eq!(new.total + old.rows_bytes, total);
                }
            }
        }
    }

    #[test]
    fn cache_ram_chunks_cover_each_field_without_a_gap_or_overrun() {
        let size = PREFIX_CHUNK as u64;
        let layout = Layout {
            fields: vec![(Field::Slots, 4), (Field::Hidden, size * 2 + 2)],
            total: size * 2 + 6,
            hidden: PREFIX_CHUNK + 1,
            rows_bytes: 0,
        };
        let mut chunks = Vec::new();
        let mut page = vec![0; PREFIX_CHUNK];
        for (offset, n) in [(0, PREFIX_CHUNK), (size, PREFIX_CHUNK), (size * 2, 6)] {
            layout
                .visit(offset, &mut page[..n], |field, at, bytes| {
                    chunks.push((matches!(field, Field::Slots), at, bytes.len()));
                    Ok(())
                })
                .unwrap();
        }
        assert_eq!(
            chunks,
            [
                (true, 0, 4),
                (false, 0, PREFIX_CHUNK - 4),
                (false, PREFIX_CHUNK - 4, PREFIX_CHUNK),
                (false, 2 * PREFIX_CHUNK - 4, 6)
            ]
        );
        for (offset, n) in [(0, 1), (1, PREFIX_CHUNK), (size * 2, 7), (size * 3, 0)] {
            assert!(layout
                .visit(offset, &mut page[..n], |_, _, _| panic!(
                    "invalid frame reached a field"
                ))
                .is_err());
        }
    }

    #[test]
    fn cache_ram_real_stage_codec_restores_the_read_state_and_only_commits_after_the_last_chunk() {
        use crate::engine::nemochonk::state::BoundGdpBlock;
        struct Memory(Vec<u8>);
        impl CardMemoryIo for Memory {
            fn read_from_card(&mut self, s: CardSpan, dst: &mut [u8]) -> Result<(), String> {
                assert_eq!(s.bytes, dst.len() as u64);
                dst.copy_from_slice(&self.0[s.offset as usize..][..s.bytes as usize]);
                Ok(())
            }
            fn write_to_card(&mut self, s: CardSpan, src: &[u8]) -> Result<(), String> {
                assert_eq!(s.bytes, src.len() as u64);
                self.0[s.offset as usize..][..s.bytes as usize].copy_from_slice(src);
                Ok(())
            }
        }
        let size = PREFIX_CHUNK as u64;
        let base = Arena::hbm(0x1001_6000_8000_0000, size + 4096)
            .unwrap()
            .backing();
        let span = |at| base.subspan(at, 128).unwrap();
        let g = BoundGdpBlock {
            block_idx: 0,
            state: span(0),
            state_slot_bytes: 64,
            conv: span(128),
            conv_slot_bytes: 64,
            kp: Some(span(256)),
            p: Some(span(384)),
            slots: 2,
        };
        let bound = BoundLaneState {
            lane_span: base,
            gdp: vec![g],
            sparse: vec![],
            mtp: vec![],
        };
        for (pos, slot, pending) in [(32, 0, false), (51, 1, true)] {
            check_codec(&bound, base, size, pos, slot, pending);
        }
        assert!(region(span(0), span(128), 0, 1).is_err());

        fn check_codec(bound: &BoundLaneState, base: Span, size: u64, pos: u64, slot: usize, pending: bool) {
            let valid = pos - 2;
            let mut layout = Layout::new(bound, pos, valid, 2).unwrap();
            layout.fields[1].1 = 8;
            layout.hidden = 4;
            layout
                .fields
                .push((Field::Rows(base.subspan(512, size).unwrap()), size));
            layout.total += size + 8;
            layout.rows_bytes = size;
            let mut st = LaneRuntimeState::new(1);
            st.pos = pos + 7;
            st.checkpoints.insert(
                pos,
                LaneGdpCheckpoint {
                    conv_slot: vec![1],
                    gdp_state: vec![vec![1; 64]],
                    gdp_conv: vec![vec![2; 64]],
                    gdp_kp: vec![pending.then(|| vec![3; 64])],
                    gdp_p: vec![pending.then(|| vec![4; 64])],
                    mtp_h_base: valid - 1,
                    mtp_h: vec![11, 12, 13, 14, 15, 16],
                },
            );
            let saved = st.checkpoints.get(&pos).unwrap();
            let parts = saved.restore_parts(bound, pos).unwrap();
            assert_eq!(parts.len(), if pending { 4 } else { 2 });
            assert_eq!(parts[0].0, base.subspan(64 * slot as u64, 64).unwrap());
            assert_eq!(parts[1].0, base.subspan(192, 64).unwrap());
            let mut bad = saved.clone();
            bad.gdp_p[0] = Some(vec![0; 63]);
            assert!(bad.restore_parts(bound, pos).is_err());
            bad.gdp_p[0] = (!pending).then(|| vec![0; 64]);
            assert!(bad.restore_parts(bound, pos).is_err());
            let mut io = Memory(vec![9; size as usize + 4096]);
            let copy = |io: &mut Memory, st: &mut LaneRuntimeState, op| {
                copy_part(
                    io,
                    base,
                    bound,
                    &layout,
                    st,
                    PrefixPart {
                        lane: 0,
                        pos,
                        valid,
                        op,
                    },
                )
            };
            let first = copy(&mut io, &mut st, PrefixOp::Read { offset: 0 }).unwrap();
            let last = copy(&mut io, &mut st, PrefixOp::Read { offset: size }).unwrap();
            // Poison the parent's rows after the full read. The compact request
            // must refresh every state byte but never fetch those poisoned rows.
            let half = size / 2;
            let mut old = Layout::new(bound, 16, 15, 2).unwrap();
            old.fields
                .push((Field::Rows(base.subspan(512, half).unwrap()), half));
            old.rows_bytes = half;
            old.total += half;
            let mut compact = Layout {
                fields: layout.fields.clone(),
                total: layout.total,
                hidden: layout.hidden,
                rows_bytes: layout.rows_bytes,
            };
            compact.delta(&old).unwrap();
            io.0[512..512 + half as usize].fill(77);
            let delta = copy_part(
                &mut io,
                base,
                bound,
                &compact,
                &mut st,
                PrefixPart {
                    lane: 0,
                    pos,
                    valid,
                    op: PrefixOp::Read { offset: 0 },
                },
            )
            .unwrap();
            let state = (layout.total - layout.rows_bytes) as usize;
            assert_eq!(delta.bytes.len(), state + half as usize);
            assert_eq!(delta.bytes[..state], first.bytes[..state]);
            assert!(delta.bytes[state..].iter().all(|&v| v == 9));
            let write = |offset, bytes: Vec<u8>| PrefixOp::Write {
                offset,
                total: layout.total,
                bytes: bytes.into(),
            };
            io.0.fill(0);
            assert!(copy(&mut io, &mut st, write(size, last.bytes.clone())).is_err());
            let mut invalid = first.bytes.clone();
            invalid[0] = 2;
            assert!(copy(&mut io, &mut st, write(0, invalid)).is_err());
            copy(&mut io, &mut st, write(0, first.bytes)).unwrap();
            assert_eq!(st.pos, 0);
            assert!(st.checkpoints.is_empty());
            copy(&mut io, &mut st, write(size, last.bytes)).unwrap();
            assert_eq!((st.pos, st.mtp_pos, st.pending_mtp_h_base), (pos, valid, valid));
            assert_eq!(st.conv_slot, [1]);
            assert_eq!(st.pending_mtp_h, [13, 14, 15, 16]);
            assert_eq!(io.0[slot * 64..][..64], [1; 64]);
            assert_eq!(io.0[(1 - slot) * 64..][..64], [0; 64]);
            assert_eq!(io.0[128..192], [0; 64]);
            assert_eq!(io.0[192..256], [2; 64]);
            for (start, byte) in [(256, 3), (384, 4)] {
                for index in 0..2 {
                    let value = if pending && index == slot { byte } else { 0 };
                    assert_eq!(io.0[start + 64 * index..][..64], [value; 64]);
                }
            }
            assert!(io.0[512..512 + PREFIX_CHUNK].iter().all(|&b| b == 9));
            assert!(io.0[512 + PREFIX_CHUNK..].iter().all(|&b| b == 0));
        }
    }
}
