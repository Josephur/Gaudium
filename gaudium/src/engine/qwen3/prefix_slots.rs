//! Where a Gated DeltaNet layer reads and writes its state when a prefill tile ends on a kept position
//! (`engine::shared::prefix_cache` holds the table of those positions).

use super::*;
use crate::engine::shared::prefix_cache::Plan;
use crate::verified::pc_reads_resume_slot;

/// Device addresses of one slot: `(recurrent state, conv state)` per Gated DeltaNet layer.
pub(super) type SlotAddrs = BTreeMap<usize, (u64, u64)>;

/// State buffers of one prefill tile of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StateIo {
    pub s_in: u64,
    pub s_out: u64,
    pub cs_in: u64,
    pub cs_out: u64,
}

/// The state buffers of layer `l` for the tile that starts after `tile_idx` whole tiles, whose
/// ping-pong buffers are `st.s[parity]` (in) and `st.s[1 - parity]` (out): a tile that starts at
/// a kept position reads the slot, a tile that ends at one writes the slot.
pub(super) fn state_io(
    st: &GdnLayerState,
    slots: &[SlotAddrs],
    plan: &Plan,
    tile: u64,
    l: usize,
    tile_idx: u64,
    parity: usize,
) -> Result<StateIo, String> {
    let mut io = StateIo {
        s_in: st.s[parity],
        s_out: st.s[1 - parity],
        cs_in: st.cs[parity],
        cs_out: st.cs[1 - parity],
    };
    let of = |slot: usize| -> Result<(u64, u64), String> {
        slots
            .get(slot)
            .and_then(|m| m.get(&l))
            .copied()
            .ok_or_else(|| format!("prefix cache: slot {slot} has no state buffer for layer {l}"))
    };
    let resume_tiles = plan.resume / tile.max(1);
    // which tile reads the resume slot is the verified function's decision
    let src = if pc_reads_resume_slot(tile_idx, resume_tiles, plan.resume) {
        plan.resume_slot
    } else {
        plan.capture_at(tile_idx)
    };
    if let Some(slot) = src {
        (io.s_in, io.cs_in) = of(slot)?;
    }
    if let Some(slot) = plan.capture_at(tile_idx + 1) {
        (io.s_out, io.cs_out) = of(slot)?;
    }
    if io.s_in == io.s_out || io.cs_in == io.cs_out {
        return Err(format!(
            "prefix cache: tile {tile_idx} of layer {l} would read and write one state buffer"
        ));
    }
    Ok(io)
}

#[cfg(test)]
mod tests {
    use super::*;

    const T: u64 = 512;

    #[test]
    fn state_buffers_follow_the_plan() {
        let st = GdnLayerState {
            s: [100, 200],
            s_bytes: 1,
            cs: [300, 400],
            cs_bytes: 1,
        };
        let slots: Vec<SlotAddrs> = (0..3u64)
            .map(|i| BTreeMap::from([(0usize, (1000 + i, 2000 + i))]))
            .collect();
        let plan = Plan {
            resume: 2 * T,
            resume_slot: Some(1),
            captures: vec![(4, 0), (5, 2)],
            ..Plan::default()
        };
        let io = |tile_idx: u64, parity: usize| state_io(&st, &slots, &plan, T, 0, tile_idx, parity).unwrap();
        // the first tile reads the resume slot and writes the ping-pong buffer
        assert_eq!(io(2, 0), StateIo { s_in: 1001, s_out: 200, cs_in: 2001, cs_out: 400 });
        // the tile that ends at a kept position writes its slot
        assert_eq!(io(3, 1), StateIo { s_in: 200, s_out: 1000, cs_in: 400, cs_out: 2000 });
        // the next one reads that slot and writes the next kept position
        assert_eq!(io(4, 0), StateIo { s_in: 1000, s_out: 1002, cs_in: 2000, cs_out: 2002 });
        // and the one after it is back on the ping-pong buffers
        assert_eq!(io(5, 1), StateIo { s_in: 1002, s_out: 100, cs_in: 2002, cs_out: 300 });
        assert_eq!(io(6, 0), StateIo { s_in: 100, s_out: 200, cs_in: 300, cs_out: 400 });
        // a cold plan binds what the loop always bound
        let cold = Plan::default();
        assert_eq!(
            state_io(&st, &slots, &cold, T, 0, 0, 0).unwrap(),
            StateIo { s_in: 100, s_out: 200, cs_in: 300, cs_out: 400 }
        );
    }
}
