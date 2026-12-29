//! The checked two-sided Direct prefix transfer planner, asked of the library in OpenRattle:
//! the only module in the engine crate that names `gaudium_rattle::direct_prefix`.
use super::{MovePair, PlanError, PlannedTransfer, Region};
#[cfg(test)]
use super::PlanInto;
use gaudium_rattle::direct_prefix as rt;

fn from_region(r: Region) -> rt::Region {
    rt::Region { base: r.base, bytes: r.bytes }
}

fn from_move(m: MovePair) -> rt::MovePair {
    rt::MovePair {
        addr0: m.addr0,
        bytes0: m.bytes0,
        addr1: m.addr1,
        bytes1: m.bytes1,
    }
}

fn to_transfer(t: rt::PlannedTransfer) -> PlannedTransfer {
    PlannedTransfer {
        off0: t.off0,
        len0: t.len0,
        off1: t.off1,
        len1: t.len1,
        rows: t.rows,
        width: t.width,
        pitch0: t.pitch0,
        pitch1: t.pitch1,
    }
}

fn to_error(e: rt::PlanError) -> PlanError {
    match e {
        rt::PlanError::SizeMismatchOrEmpty => PlanError::SizeMismatchOrEmpty,
        rt::PlanError::OutOfRange => PlanError::OutOfRange,
        rt::PlanError::Overflow => PlanError::Overflow,
    }
}

pub(super) fn plan_in_rattle(
    within: [Region; 2],
    moves: &[MovePair],
) -> std::result::Result<Vec<PlannedTransfer>, PlanError> {
    let regions = [from_region(within[0]), from_region(within[1])];
    const STACK_MOVES: usize = 64;
    if moves.len() <= STACK_MOVES {
        let mut raw = [rt::MovePair { addr0: 0, bytes0: 0, addr1: 0, bytes1: 0 }; STACK_MOVES];
        for (dst, &src) in raw[..moves.len()].iter_mut().zip(moves) {
            *dst = from_move(src);
        }
        return rt::plan(regions, &raw[..moves.len()])
            .map(|list| list.into_iter().map(to_transfer).collect())
            .map_err(to_error);
    }
    let raw: Vec<rt::MovePair> = moves.iter().copied().map(from_move).collect();
    rt::plan(regions, &raw)
        .map(|list| list.into_iter().map(to_transfer).collect())
        .map_err(to_error)
}

#[cfg(test)]
pub(super) fn plan_into_in_rattle(
    within: [Region; 2],
    moves: &[MovePair],
    out: &mut [PlannedTransfer],
) -> std::result::Result<PlanInto, PlanError> {
    let regions = [from_region(within[0]), from_region(within[1])];
    let raw_moves: Vec<rt::MovePair> = moves.iter().copied().map(from_move).collect();
    let mut raw_out = vec![rt::PlannedTransfer::ZERO; out.len()];
    match rt::plan_into(regions, &raw_moves, &mut raw_out).map_err(to_error)? {
        rt::PlanInto::Ok(n) => {
            for (dst, src) in out[..n].iter_mut().zip(raw_out[..n].iter().copied()) {
                *dst = to_transfer(src);
            }
            Ok(PlanInto::Ok(n))
        }
        rt::PlanInto::BufferTooSmall(need) => Ok(PlanInto::BufferTooSmall(need)),
    }
}
