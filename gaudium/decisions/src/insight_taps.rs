//! Which part of the card's memory a radar or probe tap may read, and how the lanes share a cache.
//!
//! The step taps shared by every engine family (`engine/insight/`): the context radar, the mind
//! reader, the circuit breaker's scan on the NIC cores and the tap capture, for any model, any
//! lane count and any drafter.
//!
//! The decisions here are:
//!   - where a feature runs (`it_use`): the firmware answers on its core and the model's shape
//!     fits it. The lane count, the decode loop and the engine family are not reasons;
//!   - which rows of a step tensor a core is given for a lane (`it_lane_row_ok`, `it_row`,
//!     `it_next_row0`, `it_rows_taken`): a batched step holds every lane's rows in one tensor,
//!     slot after slot, and a core is only ever pointed at rows of the lane whose request gets
//!     the readout, and at rows under the firmware's index limit;
//!   - which buffer of a tapped tensor a batched launch writes (`it_turn_slot`): launches in
//!     flight never share one, and every slot is one the plan holds;
//!   - how far the launch clock moves when launches of another kind follow (`it_kind_gap`): buffers
//!     picked by parity and by turn, or rings of two and of four, never mix within a ring;
//!   - where a lane's radar summaries lie in the core's one summary table (`rd_lane_cap`,
//!     `rd_lane_chunk`): every lane has its own range, inside the table;
//!   - which key rows of a step are final for the radar (`it_final_rows`): never more than the step
//!     accepted, nor than lie in place;
//!   - whether a model and a step fit the firmware (`rd_take`, `rd_shape_ok` and `rd_kv_known`,
//!     `it_wd_ok` and `it_wd_fit`, `it_probes_take` and `it_probes_ok`, `it_step_give`,
//!     `it_step_ok` and `it_step_fits`): every configuration and request the caller sends is one the
//!     firmware takes.
//! Which request a readout is pushed to is the caller's: every report carries the tap of the
//! request whose lane's rows and caches it names, built from one slot index. So is the scan that
//! counts a tree step's accepted rows lying in place (`in_place` of `it_final_rows`): its count
//! only sets how far the radar's shown context reaches (a display), and the chain verify, whose
//! rows always lie in place, passes its accepted count without it.

use crate::{
    KvDtype, nc_feature_use, nc_launch_second, nc_probes_fit, nc_tap_ring, nc_tap_slot, NcFeature, NcFeatureUse,
    NcTurn,
};

/// Whether a feature that reads a decode step's buffers can run on a load: the firmware answers on
/// its core. Nothing else of the engine is a reason: every engine family describes its taps, every
/// lane has its own request state, and every decode loop reports its steps (or the request's tap
/// says why it cannot).
#[inline]
pub fn it_feature(cores: bool) -> NcFeature {
    match cores {
        true => NcFeature::NfOn,
        false => NcFeature::NfNoCores,
    }
}

/// What a load does with a feature it was asked for (`nc_feature_use`): run it where its core
/// answers and the model's shape fits; otherwise serve the model without it beside other models,
/// and fail the load of a process that serves that model alone.
#[inline]
pub fn it_use(cores: bool, shape: bool, several: bool) -> NcFeatureUse {
    nc_feature_use(it_feature(cores), shape, several)
}

/// Row `i` of a lane whose rows start at row `row0` of the step tensor.
#[inline]
pub fn it_row(row0: u64, i: u64) -> u64 {
    (row0).checked_add(i).expect("a number past 64 bits")
}

/// Where the rows of the slot after a slot of `width` rows at `row0` start (slots lie one after
/// the other in a batched step's tensor).
#[inline]
pub fn it_next_row0(row0: u64, width: u64) -> u64 {
    (row0).checked_add(width).expect("a number past 64 bits")
}

/// Whether row `i` of a lane of `width` rows at `row0` is given to a core: one of the lane's rows,
/// and under the firmware's row index limit `limit`.
#[inline]
pub fn it_lane_row_ok(row0: u64, width: u64, i: u64, limit: u64) -> bool {
    ((((i) < (width))) && (((it_row(row0, i)) < (limit))))
}

/// How many of a step's `n` accepted rows one request to a core names (the firmware takes at most
/// `max_rows`).
#[inline]
pub fn it_rows_taken(n: u64, max_rows: u64) -> u64 {
    (n).min(max_rows)
}

/// Whether a step of `trows` rows per query head fits a core that reads at most `limit`.
#[inline]
pub fn it_step_fits(trows: u64, limit: u64) -> bool {
    ((trows) <= (limit))
}

/// Whether two flags agree.
#[inline]
pub fn it_bool_same(a: bool, b: bool) -> bool {
    match a {
        true => b,
        false => (!(b)),
    }
}

/// Whether a launch is of the same kind as the one before it: its buffer picked the same way (by
/// the step parity, or by the launch's turn: `turn`) for a loop with as many launches in flight
/// (`ahead`). Launches of one kind write the buffers in their own order.
#[inline]
pub fn it_same_kind(was_turn: bool, was_ahead: bool, turn: bool, ahead: bool) -> bool {
    ((it_bool_same(was_turn, turn)) && (it_bool_same(was_ahead, ahead)))
}

#[inline]
pub fn it_gap_of(same: bool) -> u64 {
    match same {
        true => 0_u64,
        false => nc_tap_ring(true),
    }
}

/// How far the launch clock moves before a launch is counted, after a launch of the kind
/// (`was_turn`, `was_ahead`): a launch of another kind may write any buffer next, so it moves the
/// clock past the ring of every launch before it, and a reader holding one finds it stale
/// (`nc_fresh`).
#[inline]
pub fn it_kind_gap(was_turn: bool, was_ahead: bool, turn: bool, ahead: bool) -> u64 {
    it_gap_of(it_same_kind(was_turn, was_ahead, turn, ahead))
}

/// Whether a step of `trows` rows per query head can be given to a core that reads at most `limit`:
/// it has rows (the firmware refuses a step of none), and it fits.
#[inline]
pub fn it_step_ok(trows: u64, limit: u64) -> bool {
    ((((trows) > (0_u64))) && (it_step_fits(trows, limit)))
}

/// Whether a step is given to a core with `n` of its rows named: the step fits the core
/// (`it_step_ok`) and names a row (the firmware refuses a request that names none).
#[inline]
pub fn it_step_give(trows: u64, n: u64, limit: u64) -> bool {
    ((it_step_ok(trows, limit)) && (((n) > (0_u64))))
}

/// Key rows of a step's `n` accepted rows that hold final keys once the step is collected:
/// `in_place` = how many of them, from the first, already lie at their own position (a tree
/// step's accepted rows after the first one off the spine lie at tree slots, which the next step
/// moves to their positions).
#[inline]
pub fn it_final_rows(n: u64, in_place: u64) -> u64 {
    (n).min(in_place)
}

/// Whether a step whose first accepted row is at context position `cursor` continues the tokens
/// the radar's summaries of its lane were made from (`len` of them, from position 0): it starts
/// inside them or right behind them. A step past their end (after steps that gave no readout)
/// leaves them as they are: a token put at another position than its own would let `rd_keep`
/// keep a summary of text the next prompt does not hold there.
#[inline]
pub fn it_ctx_continues(len: u64, cursor: u64) -> bool {
    ((cursor) <= (len))
}

/// Whether a launch at turn `t` of its cycle of four is an odd one.
#[inline]
pub fn it_turn_odd(t: NcTurn) -> bool {
    match t {
        NcTurn::NcTurn0 => false,
        NcTurn::NcTurn1 => true,
        NcTurn::NcTurn2 => false,
        NcTurn::NcTurn3 => true,
    }
}

/// The buffer of a tapped tensor a batched launch at turn `t` writes (its lanes have state parities
/// of their own, so the launch's turn picks the buffer): two buffers in turn where a launch follows
/// a collected one, four where two launches are in flight (`ahead`).
#[inline]
pub fn it_turn_slot(ahead: bool, t: NcTurn) -> u64 {
    nc_tap_slot(it_turn_odd(t), nc_launch_second(ahead, t))
}

/// Summaries of the core's table of `cap` each of `lanes` lanes keeps.
#[inline]
pub fn rd_lane_cap(cap: u64, lanes: u64) -> u64 {
    { let __a = cap; let __b = lanes; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// Index in the core's table of summary `c` of lane `lane` (`per` summaries per lane); with `c` the
/// count of a lane's summaries, the number of the table's summaries a score of that lane covers.
#[inline]
pub fn rd_lane_chunk(lane: u64, per: u64, c: u64) -> u64 {
    ((lane).checked_mul(per).expect("a number past 64 bits")).checked_add(c).expect("a number past 64 bits")
}

/// The radar's firmware takes a layer of `nkv` kv heads of `dh` channels and `gq` query heads per kv
/// head: at most `max_kv` kv heads, at most `max_row` key elements per position, whole groups of
/// four channels, and at most `max_gq` query heads per kv head.
#[inline]
pub fn rd_shape_ok(nkv: u64, dh: u64, gq: u64, max_kv: u64, max_row: u64, max_gq: u64) -> bool {
    ((((((((nkv) > (0_u64))) && (((nkv) <= (max_kv))))) && (((((dh) > (0_u64))) && (((dh) <= ({ let __a = max_row; let __b = nkv; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))) && ((((({ let __a = dh; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((gq) > (0_u64))) && (((gq) <= (max_gq))))))))
}

/// The watchdog's firmware scans rows of at most `max` elements of a model with layers.
#[inline]
pub fn it_wd_fit(hidden: u64, units: u64, max: u64) -> bool {
    ((((((hidden) > (0_u64))) && (((hidden) <= (max))))) && (((units) > (0_u64))))
}

/// Whether the watchdog takes a model's hidden rows: BF16 elements (`bf16`), rows it scans
/// (`it_wd_fit`), and rows `stride` bytes apart as its firmware reads them: whole words of four
/// bytes, no row running into the next, and no stride above two bytes per element of its limit.
#[inline]
pub fn it_wd_ok(bf16: bool, hidden: u64, units: u64, stride: u64, max: u64) -> bool {
    ((((bf16) && (it_wd_fit(hidden, units, max)))) && ((((({ let __a = stride; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((hidden) <= ({ let __a = stride; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }))) && (((stride) <= ((2_u64).checked_mul(max).expect("a number past 64 bits")))))))))
}

/// Whether the mind reader takes probes for a model: BF16 hidden rows (`bf16`), probes made for
/// the model (`nc_probes_fit`), and rows `stride` bytes apart as its firmware reads them: whole
/// BF16 elements, no row running into the next, and no stride above four bytes per element of its
/// limit `max_hidden`.
#[inline]
pub fn it_probes_ok(bf16: bool, file_hidden: u64, file_layer: u64, hidden: u64, units: u64, stride: u64, max_hidden: u64) -> bool {
    ((((bf16) && (nc_probes_fit(file_hidden, file_layer, hidden, units)))) && ((((({ let __a = stride; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((hidden) <= ({ let __a = stride; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }))) && (((stride) <= ((4_u64).checked_mul(max_hidden).expect("a number past 64 bits")))))))))
}

/// Whether the radar's firmware decodes the key elements of a K/V cache of type `d`: BF16, and
/// FP8 E4M3 through its table; the packed K8V4 cache it does not.
#[inline]
pub fn rd_kv_known(d: KvDtype) -> bool {
    match d {
        KvDtype::KvBf16 => true,
        KvDtype::KvFp8 => true,
        KvDtype::KvK8v4 => false,
    }
}

/// Whether the mind reader takes probes for a model: `it_probes_ok`, and a hidden state its
/// firmware holds (one element or more, at most `max_hidden`).
#[inline]
pub fn it_probes_take(bf16: bool, file_hidden: u64, file_layer: u64, hidden: u64, units: u64, stride: u64, max_hidden: u64) -> bool {
    ((it_probes_ok(bf16, file_hidden, file_layer, hidden, units, stride, max_hidden)) && (((((hidden) > (0_u64))) && (((hidden) <= (max_hidden))))))
}

/// Whether the radar takes a model: its query blocks are in the order the firmware reads
/// (`rows_in_order`), the engine gives the firmware the values of its key elements (`kv_known`),
/// and the firmware takes its attention shape (`rd_shape_ok`).
#[inline]
pub fn rd_take(rows_in_order: bool, kv_known: bool, nkv: u64, dh: u64, gq: u64, max_kv: u64, max_row: u64, max_gq: u64) -> bool {
    ((((rows_in_order) && (kv_known))) && (rd_shape_ok(nkv, dh, gq, max_kv, max_row, max_gq)))
}
