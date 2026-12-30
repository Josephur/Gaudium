//! Which part of the card's memory a radar or probe tap may read, and how the lanes share a cache.
//!
//! The step taps shared by every engine family (`engine/insight/`): the context radar, the mind
//! reader, the circuit breaker's scan on the NIC cores and the tap capture, for any model, any
//! lane count and any drafter.
//!
//! The decisions here are:
//!   - where a feature runs (`it_use`): the firmware answers on its core and the model's shape
//!     fits it. The lane count, the decode loop and the engine family are not reasons;
//!   - where a lane's radar summaries lie in the core's one summary table (`rd_lane_cap`,
//!     `rd_lane_chunk`): every lane has its own range, inside the table;
//!   - whether a model and a step fit the firmware (`rd_take`, `rd_shape_ok` and `rd_kv_known`,
//!     `it_wd_ok` and `it_wd_fit`, `it_probes_take` and `it_probes_ok`): every configuration the
//!     caller sends is one the firmware takes.
//! Which request a readout is pushed to is the caller's: every report carries the tap of the
//! request whose lane's rows and caches it names, built from one slot index. So is the scan that
//! counts a tree step's accepted rows lying in place: its count
//! only sets how far the radar's shown context reaches (a display), and the chain verify, whose
//! rows always lie in place, passes its accepted count without it.

use crate::{
    KvDtype, nc_feature_use, nc_probes_fit, NcFeature, NcFeatureUse,
};

/// Whether a feature that reads a decode step's buffers can run on a load: the firmware answers on
/// its core. Nothing else of the engine is a reason: every engine family describes its taps, every
/// lane has its own request state, and every decode loop reports its steps (or the request's tap
/// says why it cannot).
#[inline]
pub(crate) fn it_feature(cores: bool) -> NcFeature {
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
pub(crate) fn rd_shape_ok(nkv: u64, dh: u64, gq: u64, max_kv: u64, max_row: u64, max_gq: u64) -> bool {
    ((((((((nkv) > (0_u64))) && (((nkv) <= (max_kv))))) && (((((dh) > (0_u64))) && (((dh) <= ({ let __a = max_row; let __b = nkv; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))))) && ((((({ let __a = dh; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((gq) > (0_u64))) && (((gq) <= (max_gq))))))))
}

/// The watchdog's firmware scans rows of at most `max` elements of a model with layers.
#[inline]
pub(crate) fn it_wd_fit(hidden: u64, units: u64, max: u64) -> bool {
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
pub(crate) fn it_probes_ok(bf16: bool, file_hidden: u64, file_layer: u64, hidden: u64, units: u64, stride: u64, max_hidden: u64) -> bool {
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
