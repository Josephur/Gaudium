//! Work on the network cores: when their firmware starts and which addresses, lengths and rows a core gets.
//!
//! Work on the card's idle NIC cores (`--nic-firmware`): what the engine decides before it hands a
//! core an address, a length or a row number.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcStart {
    NcRun,
    NcCommLayerOn,
    NcBadImage,
}

/// Whether the engine's NIC firmware is started, for a process that was given an image. The
/// runtime's communication layer sends a command to every NIC core at device acquire and waits
/// for the stock firmware's answer without limit, so the layer must be off; and only an image
/// that carries this engine's tag is loaded.
#[inline]
pub fn nc_start(comm_off: bool, image_ok: bool) -> NcStart {
    match (comm_off, image_ok) {
        (false, _) => NcStart::NcCommLayerOn,
        (true, false) => NcStart::NcBadImage,
        (true, true) => NcStart::NcRun,
    }
}

#[inline]
pub fn nc_started(s: NcStart) -> bool {
    match s {
        NcStart::NcRun => true,
        NcStart::NcCommLayerOn => false,
        NcStart::NcBadImage => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcFeature {
    NfOn,
    NfNoCores,
    NfLanes,
    NfEngine,
}

/// Whether a feature that reads a decode step's buffers runs: the firmware answers on its core, the
/// engine decodes one request at a time (every lane has its own buffers; the cores follow one),
/// and the engine's decode loop is one that reports its steps.
#[inline]
pub fn nc_feature(cores: bool, single: bool, engine: bool) -> NcFeature {
    match (cores, single, engine) {
        (false, _, _) => NcFeature::NfNoCores,
        (true, false, _) => NcFeature::NfLanes,
        (true, true, false) => NcFeature::NfEngine,
        (true, true, true) => NcFeature::NfOn,
    }
}

#[inline]
pub fn nc_feature_on(f: NcFeature) -> bool {
    match f {
        NcFeature::NfOn => true,
        NcFeature::NfNoCores => false,
        NcFeature::NfLanes => false,
        NcFeature::NfEngine => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcFeatureUse {
    NuRun,
    NuOff,
    NuRefuse,
}

#[inline]
pub fn nc_use_unfit(several: bool) -> NcFeatureUse {
    match several {
        true => NcFeatureUse::NuOff,
        false => NcFeatureUse::NuRefuse,
    }
}

#[inline]
pub fn nc_use_shape(shape: bool, several: bool) -> NcFeatureUse {
    match shape {
        true => NcFeatureUse::NuRun,
        false => nc_use_unfit(several),
    }
}

/// What a load does with a feature it was asked for: run it, serve the model without it (the
/// server says so in /props and the Web UI), or fail. `fit`: the answer of nc_feature; `shape`:
/// the model fits the feature (its layer, the firmware's limits, the probes' model); `several`:
/// the process serves several models. A feature runs where it can. A reason of the model (its
/// lanes, its decode loop, its shape) leaves the feature off on a server of several models, where
/// another model may use it, and fails the load of a process that serves that model alone. Cores
/// that do not answer fail the load.
#[inline]
pub fn nc_feature_use(fit: NcFeature, shape: bool, several: bool) -> NcFeatureUse {
    match fit {
        NcFeature::NfOn => nc_use_shape(shape, several),
        NcFeature::NfNoCores => NcFeatureUse::NuRefuse,
        NcFeature::NfLanes => nc_use_unfit(several),
        NcFeature::NfEngine => nc_use_unfit(several),
    }
}

/// The caller reads the decision through these two: run, else off, else the load fails.
#[inline]
pub fn nc_use_runs(u: NcFeatureUse) -> bool {
    match u {
        NcFeatureUse::NuRun => true,
        NcFeatureUse::NuOff => false,
        NcFeatureUse::NuRefuse => false,
    }
}

#[inline]
pub fn nc_use_off(u: NcFeatureUse) -> bool {
    match u {
        NcFeatureUse::NuRun => false,
        NcFeatureUse::NuOff => true,
        NcFeatureUse::NuRefuse => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcCore {
    NcOff,
    NcReady,
    NcConfigured,
    NcFailed,
    NcLost,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcEvent {
    NcVerified,
    NcConfigOk,
    NcAnswer,
    NcTrouble,
    NcSilent,
    NcStop,
}

/// What a core is asked for: an answer only, a configuration, work on device memory, or to stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcAsk {
    NcAskPing,
    NcAskConfig,
    NcAskWork,
    NcAskStop,
}

#[inline]
pub fn nc_core_step(s: NcCore, e: NcEvent) -> NcCore {
    match (s, e) {
        (NcCore::NcOff, NcEvent::NcVerified) => NcCore::NcReady,
        (NcCore::NcOff, _) => NcCore::NcOff,
        (NcCore::NcReady, NcEvent::NcConfigOk) => NcCore::NcConfigured,
        (NcCore::NcReady, NcEvent::NcTrouble) => NcCore::NcFailed,
        (NcCore::NcReady, NcEvent::NcSilent) => NcCore::NcLost,
        (NcCore::NcReady, NcEvent::NcStop) => NcCore::NcOff,
        (NcCore::NcReady, _) => NcCore::NcReady,
        (NcCore::NcConfigured, NcEvent::NcTrouble) => NcCore::NcFailed,
        (NcCore::NcConfigured, NcEvent::NcSilent) => NcCore::NcLost,
        (NcCore::NcConfigured, NcEvent::NcStop) => NcCore::NcOff,
        (NcCore::NcConfigured, _) => NcCore::NcConfigured,
        (NcCore::NcFailed, _) => NcCore::NcFailed,
        (NcCore::NcLost, _) => NcCore::NcLost,
    }
}

/// A core that missed an answer, looked at again: `seen` = the missed answer, or the core's halt,
/// is there now. Only that takes it from `NcLost` to `NcFailed`; every other state stays.
#[inline]
pub fn nc_settle(s: NcCore, seen: bool) -> NcCore {
    match s {
        NcCore::NcLost => match seen {
        true => NcCore::NcFailed,
        false => NcCore::NcLost,
    },
        NcCore::NcOff => NcCore::NcOff,
        NcCore::NcReady => NcCore::NcReady,
        NcCore::NcConfigured => NcCore::NcConfigured,
        NcCore::NcFailed => NcCore::NcFailed,
    }
}

#[inline]
pub fn nc_admits(s: NcCore, k: NcAsk) -> bool {
    match s {
        NcCore::NcOff => false,
        NcCore::NcFailed => false,
        NcCore::NcLost => false,
        NcCore::NcConfigured => true,
        NcCore::NcReady => match k {
        NcAsk::NcAskWork => false,
        NcAsk::NcAskPing => true,
        NcAsk::NcAskConfig => true,
        NcAsk::NcAskStop => true,
    },
    }
}

/// Whether a core is known to read no device memory any more, so that the memory may be freed: it
/// was never sent a request or acknowledged its stop (`NcOff`), or it went out of use with its last
/// request answered or the core halted (`NcFailed`). A core in use, and one with a request still
/// unanswered (`NcLost`), are not.
#[inline]
pub fn nc_quiet(s: NcCore) -> bool {
    match s {
        NcCore::NcOff => true,
        NcCore::NcFailed => true,
        NcCore::NcReady => false,
        NcCore::NcConfigured => false,
        NcCore::NcLost => false,
    }
}

#[inline]
pub fn nc_piece_len(addr: u64, left: u64, span: u64) -> u64 {
    (left).min((span).saturating_sub({ let __a = addr; let __b = span; if __b == 0_u64 { __a } else { __a % __b } }))
}

/// Byte offset of row `r` in a buffer of rows `stride` bytes apart.
#[inline]
pub fn nc_row_off(r: u64, stride: u64) -> u64 {
    (r).checked_mul(stride).expect("a number past 64 bits")
}

/// Bytes of a buffer of `n` rows `stride` bytes apart.
#[inline]
pub fn nc_rows_bytes(n: u64, stride: u64) -> u64 {
    (n).checked_mul(stride).expect("a number past 64 bits")
}

/// Bytes of one row of `n` BF16 values in a step tensor: the bytes from one hidden-state row to
/// the next.
#[inline]
pub fn nc_bf16_row(n: u64) -> u64 {
    (n).checked_mul(2_u64).expect("a number past 64 bits")
}

/// `n` items of `each` words fit `room` words (written so that it cannot overflow).
#[inline]
pub fn nc_count_fits(n: u64, each: u64, room: u64) -> bool {
    ((((each) > (0_u64))) && (((n) <= ({ let __a = room; let __b = each; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))
}

#[inline]
pub fn nc_fresh(step: u64, launched: u64, ring: u64) -> bool {
    ((launched) <= ((step).checked_add(ring).expect("a number past 64 bits")))
}

/// Whether `len` bytes at `addr` lie in one window of `span` bytes. A core reads a summary
/// buffer, a weight buffer and a step's tapped tensor through one window setting each, and its
/// firmware refuses a range that reaches past the window's end.
#[inline]
pub fn nc_in_window(addr: u64, len: u64, span: u64) -> bool {
    ((({ let __a = addr; let __b = span; if __b == 0_u64 { __a } else { __a % __b } }).checked_add(len).expect("a number past 64 bits")) <= (span))
}

/// Bytes planned for a buffer of `len` bytes that must lie in one window: the allocator decides
/// where the room starts, and the buffer is placed in it afterwards (`nc_window_place`).
#[inline]
pub fn nc_window_room(len: u64) -> u64 {
    (len).checked_add(len).expect("a number past 64 bits")
}

#[inline]
pub fn nc_window_pick(first: bool, addr: u64, len: u64) -> u64 {
    match first {
        true => addr,
        false => (addr).checked_add(len).expect("a number past 64 bits"),
    }
}

/// Where a buffer of `len` bytes is placed in its room at `addr`: at the room's start when it lies
/// in one window there, else in the room's second half (which lies past the window's end the
/// first half reaches over, and in one window when the buffer is no longer than half a window;
/// the engine checks the placed range with `nc_in_window` before a core is given it).
#[inline]
pub fn nc_window_place(addr: u64, len: u64, span: u64) -> u64 {
    nc_window_pick(nc_in_window(addr, len, span), addr, len)
}

/// The position of a launch in a request's cycle of four.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NcTurn {
    NcTurn0,
    NcTurn1,
    NcTurn2,
    NcTurn3,
}

#[inline]
pub fn nc_turn_next(t: NcTurn) -> NcTurn {
    match t {
        NcTurn::NcTurn0 => NcTurn::NcTurn1,
        NcTurn::NcTurn1 => NcTurn::NcTurn2,
        NcTurn::NcTurn2 => NcTurn::NcTurn3,
        NcTurn::NcTurn3 => NcTurn::NcTurn0,
    }
}

/// Whether a launch is in the second pair of its four.
#[inline]
pub fn nc_turn_second(t: NcTurn) -> bool {
    match t {
        NcTurn::NcTurn0 => false,
        NcTurn::NcTurn1 => false,
        NcTurn::NcTurn2 => true,
        NcTurn::NcTurn3 => true,
    }
}

/// Whether a launch is bound to the second pair of its tapped tensors' buffers: only in a loop
/// that launches ahead, by the launch's turn.
#[inline]
pub fn nc_launch_second(ahead: bool, t: NcTurn) -> bool {
    ((ahead) && (nc_turn_second(t)))
}

/// Buffers of a tapped tensor. A loop that launches a step only after it collected the one before
/// uses two, by the step parity that already alternates. A loop that launches ahead (two launches
/// in flight) launches the step two after a collected one at once, so two buffers would leave a
/// reader no time at all: it uses four.
#[inline]
pub fn nc_tap_ring(ahead: bool) -> u64 {
    match ahead {
        false => 2_u64,
        true => 4_u64,
    }
}

/// The buffer of a tapped tensor a launch writes: `odd` = the launch's step parity, `second` =
/// whether it is in the second pair of its four (always the first pair where nothing is launched
/// ahead).
#[inline]
pub fn nc_tap_slot(odd: bool, second: bool) -> u64 {
    match (odd, second) {
        (false, false) => 0_u64,
        (true, false) => 1_u64,
        (false, true) => 2_u64,
        (true, true) => 3_u64,
    }
}

/// Bytes of one summary row of the radar: `dh` bytes for each of `nkv` heads, then `pad` bytes
/// that hold the heads' exponents (the firmware's row format).
#[inline]
pub fn rd_row_bytes(nkv: u64, dh: u64, pad: u64) -> u64 {
    ((nkv).checked_mul(dh).expect("a number past 64 bits")).checked_add(pad).expect("a number past 64 bits")
}

/// Row of a step's query block that holds query head `hl` (of the `gq` heads of kv head `g`) for
/// step row `t` of `trows`: the attention kernel writes kv head `g`'s rows as one batch, head by
/// head.
#[inline]
pub fn rd_q_row(g: u64, hl: u64, t: u64, gq: u64, trows: u64) -> u64 {
    ((((g).checked_mul(gq).expect("a number past 64 bits")).checked_add(hl).expect("a number past 64 bits")).checked_mul(trows).expect("a number past 64 bits")).checked_add(t).expect("a number past 64 bits")
}

/// Probes made for hidden states of `file_hidden` values at layer `file_layer` fit a model whose
/// hidden states hold `model_hidden` values and that has `n_layers` layers: the core then reads
/// one of the model's hidden-state rows, and no more than it.
#[inline]
pub fn nc_probes_fit(file_hidden: u64, file_layer: u64, model_hidden: u64, n_layers: u64) -> bool {
    ((((file_hidden) == (model_hidden))) && (((file_layer) < (n_layers))))
}
