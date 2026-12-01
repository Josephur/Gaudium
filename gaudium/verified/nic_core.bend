import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Work on the card's idle NIC cores (`--nic-firmware`): what the engine decides before it hands a
# core an address, a length or a row number.
#
# A NIC core reaches the process's device memory through an address window of a fixed span that
# the core points itself; the engine tells it which bytes to read. The decisions are:
#   - whether the firmware is started at all, and whether a feature built on it runs
#     (`nc_start`, `nc_feature`), which requests a core may be sent (`nc_core_step`, `nc_admits`),
#     and when it is known to read no device memory any more (`nc_quiet`, `nc_settle`);
#   - how a run of bytes is cut at window ends (`nc_piece_len`);
#   - where row `r` of a buffer of equal rows starts, and how large the buffer is
#     (`nc_row_off`, `nc_rows_bytes`), and whether a count of results fits where the core
#     writes them (`nc_count_fits`);
#   - where a buffer that a core reads through one window setting is placed in the room planned
#     for it (`nc_window_room`, `nc_window_place`, `nc_in_window`);
#   - which of a tapped tensor's buffers a launch writes (`nc_tap_slot`, `nc_turn_next`,
#     `nc_tap_ring`), and whether the buffer a launch wrote is still that launch's when a core
#     has finished reading it (`nc_fresh`).
# The words of a core's own data memory the engine reads and writes are bounded by the rules of
# `flight_recorder.bend` (one word of a mapped device block: `fr_obj_offset`, `fr_obj_readable`),
# and a range inside a device buffer by `kv_cache.bend`'s `kv_range_inside`.
# What a core computes with the bytes (sums, products) and how the engine shows the results are
# telemetry that decides nothing else; they live in the firmware and in Rust with tests.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

# `a <= a + b`.
def nc_le_add(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  L.nat_le_subst_r(a, Nat.add(Nat.add(a, b), 0n), Nat.add(a, b), L.nat_add_zero_r(Nat.add(a, b)), L.nat_le_add_add(a, b, 0n))

# `(1 + r) * s` is `r * s + s`.
def nc_end_eq(+r: Nat, +s: Nat) -> {Nat.mul(1n+r, s) == Nat.add(Nat.mul(r, s), s) : Nat}:
  L.nat_add_comm(s, Nat.mul(r, s))

# `a < b` leaves a positive difference.
def nc_sub_pos(+a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_gt(Nat.sub(b, a), 0n) == True{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd({Nat.is_gt(Nat.sub(0n, 0n), 0n) == True{} : Bool}, h)
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.is_gt(Nat.sub(0n, 1n+ap), 0n) == True{} : Bool}, h)
    case 1n+ap 1n+bp:
      nc_sub_pos(ap, bp, h)

# The smaller of two positive numbers is positive.
def nc_min_pos(+a: Nat, +b: Nat, hb: {Nat.is_gt(b, 0n) == True{} : Bool}) -> {Nat.is_gt(Nat.min(1n+a, b), 0n) == True{} : Bool}:
  match b:
    case 0n:
      L.bool_absurd({Nat.is_gt(Nat.min(1n+a, 0n), 0n) == True{} : Bool}, hb)
    case 1n+bp:
      {==}

# `a <= b` and `b < a` never hold together.
def nc_le_lt_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_le(a, b), Nat.is_lt(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      nc_le_lt_excl(ap, bp)

# `a < b` and `b <= a` never hold together.
def nc_lt_le_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_lt(a, b), Nat.is_le(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      nc_lt_le_excl(ap, bp)

# A conjunction whose second part excludes `w` excludes `w`.
def nc_and_l(+a: Bool, -b: Bool, -w: Bool, h: {Bool.and(b, w) == False{} : Bool}) -> {Bool.and(Bool.and(a, b), w) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      h

# A conjunction whose first part excludes `w` excludes `w`.
def nc_and_r(+a: Bool, +b: Bool, -w: Bool, h: {Bool.and(a, w) == False{} : Bool}) -> {Bool.and(Bool.and(a, b), w) == False{} : Bool}:
  match a:
    case False{}:
      {==}
    case True{}:
      match b:
        case False{}:
          {==}
        case True{}:
          h

# The cache chunk's whole radar chunks lie inside it.
def nc_per_le(+k: Nat, +tp: Nat, +p: Nat, e: {p == Nat.div(k, 1n+tp) : Nat}) -> {Nat.is_le(Nat.mul(p, 1n+tp), k) == True{} : Bool}:
  %Equal.sym(Nat, p, Nat.div(k, 1n+tp), e) : {Nat.is_le(Nat.mul(_, 1n+tp), k) == True{} : Bool}
  L.nat_align_down_le(k, tp)

# ============================================================================
# 2. Starting the firmware, running a feature, sending a core work
# ============================================================================

type NcStart is Data:
  NcRun{}
  NcCommLayerOn{}
  NcBadImage{}

# Whether the engine's NIC firmware is started, for a process that was given an image. The
# runtime's communication layer sends a command to every NIC core at device acquire and waits
# for the stock firmware's answer without limit, so the layer must be off; and only an image
# that carries this engine's tag is loaded.
def nc_start(+comm_off: Bool, +image_ok: Bool) -> NcStart:
  match comm_off image_ok:
    case False{} _:
      NcCommLayerOn{}
    case True{} False{}:
      NcBadImage{}
    case True{} True{}:
      NcRun{}

def nc_started(s: NcStart) -> Bool:
  match s:
    case NcRun{}:
      True{}
    case NcCommLayerOn{}:
      False{}
    case NcBadImage{}:
      False{}

type NcFeature is Data:
  NfOn{}
  NfNoCores{}
  NfLanes{}
  NfEngine{}

# Whether a feature that reads a decode step's buffers runs: the firmware answers on its core, the
# engine decodes one request at a time (every lane has its own buffers; the cores follow one),
# and the engine's decode loop is one that reports its steps.
def nc_feature(+cores: Bool, +single: Bool, +engine: Bool) -> NcFeature:
  match cores single engine:
    case False{} _ _:
      NfNoCores{}
    case True{} False{} _:
      NfLanes{}
    case True{} True{} False{}:
      NfEngine{}
    case True{} True{} True{}:
      NfOn{}

def nc_feature_on(f: NcFeature) -> Bool:
  match f:
    case NfOn{}:
      True{}
    case NfNoCores{}:
      False{}
    case NfLanes{}:
      False{}
    case NfEngine{}:
      False{}

type NcFeatureUse is Data:
  NuRun{}
  NuOff{}
  NuRefuse{}

def nc_use_unfit(+several: Bool) -> NcFeatureUse:
  match several:
    case True{}:
      NuOff{}
    case False{}:
      NuRefuse{}

def nc_use_shape(+shape: Bool, +several: Bool) -> NcFeatureUse:
  match shape:
    case True{}:
      NuRun{}
    case False{}:
      nc_use_unfit(several)

# What a load does with a feature it was asked for: run it, serve the model without it (the
# server says so in /props and the Web UI), or fail. `fit`: the answer of nc_feature; `shape`:
# the model fits the feature (its layer, the firmware's limits, the probes' model); `several`:
# the process serves several models. A feature runs where it can. A reason of the model (its
# lanes, its decode loop, its shape) leaves the feature off on a server of several models, where
# another model may use it, and fails the load of a process that serves that model alone. Cores
# that do not answer fail the load.
def nc_feature_use(+fit: NcFeature, +shape: Bool, +several: Bool) -> NcFeatureUse:
  match fit:
    case NfOn{}:
      nc_use_shape(shape, several)
    case NfNoCores{}:
      NuRefuse{}
    case NfLanes{}:
      nc_use_unfit(several)
    case NfEngine{}:
      nc_use_unfit(several)

# The shell reads the decision through these two: run, else off, else the load fails.
def nc_use_runs(u: NcFeatureUse) -> Bool:
  match u:
    case NuRun{}:
      True{}
    case NuOff{}:
      False{}
    case NuRefuse{}:
      False{}

def nc_use_off(u: NcFeatureUse) -> Bool:
  match u:
    case NuRun{}:
      False{}
    case NuOff{}:
      True{}
    case NuRefuse{}:
      False{}

type NcCore is Data:
  NcOff{}
  NcReady{}
  NcConfigured{}
  NcFailed{}
  NcLost{}

type NcEvent is Data:
  NcVerified{}
  NcConfigOk{}
  NcAnswer{}
  NcTrouble{}
  NcSilent{}
  NcStop{}

# What a core is asked for: an answer only, a configuration, work on device memory, or to stop.
type NcAsk is Data:
  NcAskPing{}
  NcAskConfig{}
  NcAskWork{}
  NcAskStop{}

# One core's session. A core is verified once after the device is acquired and configured by its
# feature. Its first refusal, wrong answer or fault (`NcTrouble`: the core answered, or halted)
# and its first missed answer (`NcSilent`: the core may still be working on the request) take it
# out of use for good: no event leads out of `NcFailed` or `NcLost`. `NcStop`: the core
# acknowledged a stop.
def nc_core_step(s: NcCore, e: NcEvent) -> NcCore:
  match s e:
    case NcOff{} NcVerified{}:
      NcReady{}
    case NcOff{} _:
      NcOff{}
    case NcReady{} NcConfigOk{}:
      NcConfigured{}
    case NcReady{} NcTrouble{}:
      NcFailed{}
    case NcReady{} NcSilent{}:
      NcLost{}
    case NcReady{} NcStop{}:
      NcOff{}
    case NcReady{} _:
      NcReady{}
    case NcConfigured{} NcTrouble{}:
      NcFailed{}
    case NcConfigured{} NcSilent{}:
      NcLost{}
    case NcConfigured{} NcStop{}:
      NcOff{}
    case NcConfigured{} _:
      NcConfigured{}
    case NcFailed{} _:
      NcFailed{}
    case NcLost{} _:
      NcLost{}

# A core that missed an answer, looked at again: `seen` = the missed answer, or the core's halt,
# is there now. Only that takes it from `NcLost` to `NcFailed`; every other state stays.
def nc_settle(s: NcCore, +seen: Bool) -> NcCore:
  match s:
    case NcLost{}:
      match seen:
        case True{}:
          NcFailed{}
        case False{}:
          NcLost{}
    case NcOff{}:
      NcOff{}
    case NcReady{}:
      NcReady{}
    case NcConfigured{}:
      NcConfigured{}
    case NcFailed{}:
      NcFailed{}

# Whether a core in state `s` may be sent a request of kind `k`. A verified core takes a ping, a
# configuration and a stop; work on device memory only once it has accepted a configuration.
def nc_admits(s: NcCore, k: NcAsk) -> Bool:
  match s:
    case NcOff{}:
      False{}
    case NcFailed{}:
      False{}
    case NcLost{}:
      False{}
    case NcConfigured{}:
      True{}
    case NcReady{}:
      match k:
        case NcAskWork{}:
          False{}
        case NcAskPing{}:
          True{}
        case NcAskConfig{}:
          True{}
        case NcAskStop{}:
          True{}

# Whether a core is known to read no device memory any more, so that the memory may be freed: it
# was never sent a request or acknowledged its stop (`NcOff`), or it went out of use with its last
# request answered or the core halted (`NcFailed`). A core in use, and one with a request still
# unanswered (`NcLost`), are not.
def nc_quiet(s: NcCore) -> Bool:
  match s:
    case NcOff{}:
      True{}
    case NcFailed{}:
      True{}
    case NcReady{}:
      False{}
    case NcConfigured{}:
      False{}
    case NcLost{}:
      False{}

# ============================================================================
# 3. Windows, rows and counts
# ============================================================================

# The bytes of a run of `left` bytes at `addr` that lie in the window holding `addr`. A window
# is `span` bytes at a multiple of `span` (the core's window registers take such a base), so
# `addr` lies `Nat.mod(addr, span)` bytes into its window.
def nc_piece_len(+addr: Nat, +left: Nat, +span: Nat) -> Nat:
  Nat.min(left, Nat.sub(span, Nat.mod(addr, span)))

# Byte offset of row `r` in a buffer of rows `stride` bytes apart.
def nc_row_off(r: Nat, +stride: Nat) -> Nat:
  Nat.mul(r, stride)

# Bytes of a buffer of `n` rows `stride` bytes apart.
def nc_rows_bytes(n: Nat, +stride: Nat) -> Nat:
  Nat.mul(n, stride)

# Bytes of one row of `n` BF16 values in a step tensor: the bytes from one hidden-state row to
# the next.
def nc_bf16_row(+n: Nat) -> Nat:
  Nat.mul(n, 2n)

# `n` items of `each` words fit `room` words (written so that it cannot overflow).
def nc_count_fits(+n: Nat, +each: Nat, +room: Nat) -> Bool:
  Bool.and(Nat.is_gt(each, 0n), Nat.is_le(n, Nat.div(room, each)))

# The buffer that launch number `step` wrote is still that launch's. A tapped tensor has `ring`
# buffers that the launches write in turn, so the buffer is written again by launch
# `step + ring`, and that launch cannot run on the card before the engine has made it. While at
# most `step + ring` launches were made (numbers `0` to `step + ring - 1`) the buffer is intact,
# whatever the card has finished of them. `launched` = launches made so far, counted before each
# is submitted. (What the engine has collected proves nothing here: a launch queued behind
# another starts the moment that one ends on the card.)
def nc_fresh(+step: Nat, +launched: Nat, +ring: Nat) -> Bool:
  Nat.is_le(launched, Nat.add(step, ring))

# Whether `len` bytes at `addr` lie in one window of `span` bytes. A core reads a summary
# buffer, a weight buffer and a step's tapped tensor through one window setting each, and its
# firmware refuses a range that reaches past the window's end.
def nc_in_window(+addr: Nat, +len: Nat, +span: Nat) -> Bool:
  Nat.is_le(Nat.add(Nat.mod(addr, span), len), span)

# Bytes planned for a buffer of `len` bytes that must lie in one window: the allocator decides
# where the room starts, and the buffer is placed in it afterwards (`nc_window_place`).
def nc_window_room(+len: Nat) -> Nat:
  Nat.add(len, len)

def nc_window_pick(+first: Bool, +addr: Nat, +len: Nat) -> Nat:
  match first:
    case True{}:
      addr
    case False{}:
      Nat.add(addr, len)

# Where a buffer of `len` bytes is placed in its room at `addr`: at the room's start when it lies
# in one window there, else in the room's second half (which lies past the window's end the
# first half reaches over, and in one window when the buffer is no longer than half a window;
# the engine checks the placed range with `nc_in_window` before a core is given it).
def nc_window_place(+addr: Nat, +len: Nat, +span: Nat) -> Nat:
  nc_window_pick(nc_in_window(addr, len, span), addr, len)

# The position of a launch in a request's cycle of four.
type NcTurn is Data:
  NcTurn0{}
  NcTurn1{}
  NcTurn2{}
  NcTurn3{}

def nc_turn_next(t: NcTurn) -> NcTurn:
  match t:
    case NcTurn0{}:
      NcTurn1{}
    case NcTurn1{}:
      NcTurn2{}
    case NcTurn2{}:
      NcTurn3{}
    case NcTurn3{}:
      NcTurn0{}

# Whether a launch is in the second pair of its four.
def nc_turn_second(t: NcTurn) -> Bool:
  match t:
    case NcTurn0{}:
      False{}
    case NcTurn1{}:
      False{}
    case NcTurn2{}:
      True{}
    case NcTurn3{}:
      True{}

# Whether a launch is bound to the second pair of its tapped tensors' buffers: only in a loop
# that launches ahead, by the launch's turn.
def nc_launch_second(+ahead: Bool, t: NcTurn) -> Bool:
  Bool.and(ahead, nc_turn_second(t))

# Buffers of a tapped tensor. A loop that launches a step only after it collected the one before
# uses two, by the step parity that already alternates. A loop that launches ahead (two launches
# in flight) launches the step two after a collected one at once, so two buffers would leave a
# reader no time at all: it uses four.
def nc_tap_ring(+ahead: Bool) -> Nat:
  match ahead:
    case False{}:
      2n
    case True{}:
      4n

# The buffer of a tapped tensor a launch writes: `odd` = the launch's step parity, `second` =
# whether it is in the second pair of its four (always the first pair where nothing is launched
# ahead).
def nc_tap_slot(+odd: Bool, +second: Bool) -> Nat:
  match odd second:
    case False{} False{}:
      0n
    case True{} False{}:
      1n
    case False{} True{}:
      2n
    case True{} True{}:
      3n

# Bytes of one summary row of the radar: `dh` bytes for each of `nkv` heads, then `pad` bytes
# that hold the heads' exponents (the firmware's row format).
def rd_row_bytes(+nkv: Nat, +dh: Nat, +pad: Nat) -> Nat:
  Nat.add(Nat.mul(nkv, dh), pad)

# Row of a step's query block that holds query head `hl` (of the `gq` heads of kv head `g`) for
# step row `t` of `trows`: the attention kernel writes kv head `g`'s rows as one batch, head by
# head.
def rd_q_row(+g: Nat, +hl: Nat, +t: Nat, +gq: Nat, +trows: Nat) -> Nat:
  Nat.add(Nat.mul(Nat.add(Nat.mul(g, gq), hl), trows), t)

# ============================================================================
# 4. Laws
# ============================================================================

# promise: the firmware is never started while the runtime's communication layer is on.
# harm: the layer's start waits without limit for an answer only the stock firmware gives; the device acquire would hang with a command queued.
# catches: nc_start ignores comm_off (the layer-on case returns NcRun{})
law nc_start_needs_comm_off:
  for +i: Bool
  {nc_started(nc_start(False{}, i)) == False{} : Bool}

def nc_start_needs_comm_off(i):
  {==}

# promise: an image that does not carry this engine's tag is never loaded on the cores.
# harm: another program would run on 24 cores of the card with the process's address space.
# catches: the image check dropped (the bad-image case returns NcRun{})
law nc_start_needs_image:
  for +c: Bool
  {nc_started(nc_start(c, False{})) == False{} : Bool}

def nc_start_needs_image(c):
  match c:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: an image with the engine's tag is started when the communication layer is off.
# catches: nc_start refuses everything (constant NcBadImage{})
law nc_start_runs:
  {nc_start(True{}, True{}) == NcRun{} : NcStart}

def nc_start_runs():
  {==}

# promise: a feature never runs without the firmware answering on its core.
# catches: nc_feature ignores the cores (the first case returns NfOn{})
law nc_feature_needs_cores:
  for +s: Bool
  for +e: Bool
  {nc_feature_on(nc_feature(False{}, s, e)) == False{} : Bool}

def nc_feature_needs_cores(s, e):
  {==}

# promise: a feature never runs on an engine that decodes several requests at once.
# harm: a core would read one lane's buffers and the readout would be shown beside another lane's reply.
# catches: the lane check dropped (the several-lanes case returns NfOn{})
law nc_feature_needs_one_stream:
  for +c: Bool
  for +e: Bool
  {nc_feature_on(nc_feature(c, False{}, e)) == False{} : Bool}

def nc_feature_needs_one_stream(c, e):
  match c:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a feature never runs with a decode loop that does not report its steps.
# catches: the engine check dropped (the unsupported-engine case returns NfOn{})
law nc_feature_needs_engine:
  for +c: Bool
  for +s: Bool
  {nc_feature_on(nc_feature(c, s, False{})) == False{} : Bool}

def nc_feature_needs_engine(c, s):
  match c s:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      {==}

# promise: with the firmware answering, one stream and a reporting decode loop, the feature runs.
# catches: nc_feature refuses everything (constant NfNoCores{})
law nc_feature_runs:
  {nc_feature(True{}, True{}, True{}) == NfOn{} : NcFeature}

def nc_feature_runs():
  {==}

# promise: a feature asked for runs on a load exactly when its cores, its lanes, its decode loop and the model's shape all fit.
# harm: a core would read buffers the model does not have (or another lane's), or a model that can take the feature would be served without it.
# catches: the model's shape ignored (nc_use_shape's False{} case returns NuRun{})
law nc_use_runs_exactly_when_fit:
  for f: NcFeature
  for +s: Bool
  for +v: Bool
  {nc_use_runs(nc_feature_use(f, s, v)) == Bool.and(nc_feature_on(f), s) : Bool}

def nc_use_runs_exactly_when_fit(f, s, v):
  match f s v:
    case NfOn{} True{} _:
      {==}
    case NfOn{} False{} True{}:
      {==}
    case NfOn{} False{} False{}:
      {==}
    case NfNoCores{} _ _:
      {==}
    case NfLanes{} _ True{}:
      {==}
    case NfLanes{} _ False{}:
      {==}
    case NfEngine{} _ True{}:
      {==}
    case NfEngine{} _ False{}:
      {==}

# promise: a process that serves one model never serves it without a feature it was asked for: the load runs the feature or fails.
# harm: an operator who asked for the readouts of the one model would get a server that has none.
# catches: the number of models ignored (nc_use_unfit's False{} case returns NuOff{})
law nc_use_one_model_never_off:
  for f: NcFeature
  for +s: Bool
  {nc_use_off(nc_feature_use(f, s, False{})) == False{} : Bool}

def nc_use_one_model_never_off(f, s):
  match f s:
    case NfOn{} True{}:
      {==}
    case NfOn{} False{}:
      {==}
    case NfNoCores{} _:
      {==}
    case NfLanes{} _:
      {==}
    case NfEngine{} _:
      {==}

# promise: on a server of several models, a model that cannot take a feature (its lanes, its decode loop or its shape) still loads, with the feature off.
# harm: one flag meant for some models would keep every other model of the server from loading.
# catches: the decode loop's reason fails the load on several models too (nc_feature_use's NfEngine{} case returns NuRefuse{})
law nc_use_several_keeps_the_model:
  for +s: Bool
  {Bool.and(nc_use_off(nc_feature_use(NfEngine{}, s, True{})), Bool.and(nc_use_off(nc_feature_use(NfLanes{}, s, True{})), nc_use_off(nc_feature_use(NfOn{}, False{}, True{})))) == True{} : Bool}

def nc_use_several_keeps_the_model(s):
  match s:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a core that refused, answered wrongly or faulted stays out of use: no event leads out of that state.
# harm: a core whose state is unknown would be handed device addresses again.
# catches: a stop takes a failed core back to the start (NcFailed{} NcStop{} gives NcOff{}), from where a verification readmits it
law nc_failed_stays_out:
  for e: NcEvent
  {nc_core_step(NcFailed{}, e) == NcFailed{} : NcCore}

def nc_failed_stays_out(e):
  match e:
    case NcVerified{}:
      {==}
    case NcConfigOk{}:
      {==}
    case NcAnswer{}:
      {==}
    case NcTrouble{}:
      {==}
    case NcSilent{}:
      {==}
    case NcStop{}:
      {==}

# promise: a core that missed an answer stays in that state under every event: only the look at its answer (nc_settle) leads out of it.
# harm: a second request would be written over the one the core may still be working on, or the core would count as quiet with its request unanswered.
# catches: a verification takes a lost core back to the start (NcLost{} NcVerified{} gives NcOff{}), which counts as quiet
law nc_lost_stays_out:
  for e: NcEvent
  {nc_core_step(NcLost{}, e) == NcLost{} : NcCore}

def nc_lost_stays_out(e):
  match e:
    case NcVerified{}:
      {==}
    case NcConfigOk{}:
      {==}
    case NcAnswer{}:
      {==}
    case NcTrouble{}:
      {==}
    case NcSilent{}:
      {==}
    case NcStop{}:
      {==}

# promise: trouble in any state takes the core out of use.
# catches: trouble while configured is ignored (NcConfigured{} NcTrouble{} stays NcConfigured{})
law nc_trouble_ends_work:
  for s: NcCore
  for k: NcAsk
  {nc_admits(nc_core_step(s, NcTrouble{}), k) == False{} : Bool}

def nc_trouble_ends_work(s, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a missed answer in any state takes the core out of use.
# catches: a missed answer while configured is ignored (NcConfigured{} NcSilent{} stays NcConfigured{})
law nc_silence_ends_work:
  for s: NcCore
  for k: NcAsk
  {nc_admits(nc_core_step(s, NcSilent{}), k) == False{} : Bool}

def nc_silence_ends_work(s, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a core that had trouble or missed an answer is not brought back by a later verification.
# harm: a core that went out of use would be handed requests again in the same session.
# catches: trouble lands at the start (NcConfigured{} NcTrouble{} gives NcOff{}), where a verification readmits the core
law nc_out_stays_out_over_verify:
  for s: NcCore
  for k: NcAsk
  {Bool.and(nc_admits(s, NcAskPing{}), Bool.or(nc_admits(nc_core_step(nc_core_step(s, NcTrouble{}), NcVerified{}), k), nc_admits(nc_core_step(nc_core_step(s, NcSilent{}), NcVerified{}), k))) == False{} : Bool}

def nc_out_stays_out_over_verify(s, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a core that was never verified is not sent work by any single event.
# harm: work would go to a core running the stock firmware, or none.
# catches: a configuration is accepted before the verification (NcOff{} NcConfigOk{} gives NcConfigured{})
law nc_unverified_never_works:
  for e: NcEvent
  {nc_admits(nc_core_step(NcOff{}, e), NcAskWork{}) == False{} : Bool}

def nc_unverified_never_works(e):
  match e:
    case NcVerified{}:
      {==}
    case NcConfigOk{}:
      {==}
    case NcAnswer{}:
      {==}
    case NcTrouble{}:
      {==}
    case NcSilent{}:
      {==}
    case NcStop{}:
      {==}

# promise: a core that was not verified is sent no request of any kind.
# catches: an unverified core is pinged (NcOff{} admits NcAskPing{})
law nc_unverified_takes_nothing:
  for k: NcAsk
  {nc_admits(NcOff{}, k) == False{} : Bool}

def nc_unverified_takes_nothing(k):
  {==}

# promise: only its verification takes a core from the start to a state that is sent requests.
# harm: a core whose firmware was never checked would be pinged or configured.
# catches: an answer verifies (NcOff{} NcAnswer{} gives NcReady{})
law nc_only_verify_leaves_off:
  {Bool.or(nc_admits(nc_core_step(NcOff{}, NcConfigOk{}), NcAskPing{}), Bool.or(nc_admits(nc_core_step(NcOff{}, NcAnswer{}), NcAskPing{}), Bool.or(nc_admits(nc_core_step(NcOff{}, NcTrouble{}), NcAskPing{}), Bool.or(nc_admits(nc_core_step(NcOff{}, NcSilent{}), NcAskPing{}), nc_admits(nc_core_step(NcOff{}, NcStop{}), NcAskPing{}))))) == False{} : Bool}

def nc_only_verify_leaves_off():
  {==}

# promise: a verified core is sent no work on device memory before it has accepted a configuration: no other event takes it to a state that admits work.
# harm: the core would be handed addresses for buffers whose shape it was never told.
# catches: any answer configures (NcReady{} NcAnswer{} gives NcConfigured{}), so the ping every verified core answers would admit work
law nc_ready_takes_no_work:
  {Bool.or(nc_admits(nc_core_step(NcOff{}, NcVerified{}), NcAskWork{}), Bool.or(nc_admits(nc_core_step(NcReady{}, NcVerified{}), NcAskWork{}), Bool.or(nc_admits(nc_core_step(NcReady{}, NcAnswer{}), NcAskWork{}), Bool.or(nc_admits(nc_core_step(NcReady{}, NcTrouble{}), NcAskWork{}), Bool.or(nc_admits(nc_core_step(NcReady{}, NcSilent{}), NcAskWork{}), nc_admits(nc_core_step(NcReady{}, NcStop{}), NcAskWork{})))))) == False{} : Bool}

def nc_ready_takes_no_work():
  {==}

# promise: a verified core can be configured.
# catches: nc_admits refuses a verified core everything (NcReady{} gives False{} for every kind)
law nc_ready_takes_config:
  {nc_admits(nc_core_step(NcOff{}, NcVerified{}), NcAskConfig{}) == True{} : Bool}

def nc_ready_takes_config():
  {==}

# promise: a core that has just been stopped is sent nothing until it is verified again.
# catches: a configured core stays configured on stop (NcConfigured{} NcStop{} falls to the catch-all)
law nc_stop_ends:
  for s: NcCore
  for k: NcAsk
  {nc_admits(nc_core_step(s, NcStop{}), k) == False{} : Bool}

def nc_stop_ends(s, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a verified core that accepts its configuration may be sent work, and keeps working over answers.
# catches: nc_admits is constant False{}, so no core ever gets work
law nc_configured_works:
  {nc_admits(nc_core_step(nc_core_step(nc_core_step(NcOff{}, NcVerified{}), NcConfigOk{}), NcAnswer{}), NcAskWork{}) == True{} : Bool}

def nc_configured_works():
  {==}

# promise: a core that may still be sent a request is never counted as quiet.
# harm: device memory would be freed under a core that was not stopped and still has its windows on it.
# catches: a configured core counts as quiet (nc_quiet(NcConfigured{}) gives True{})
law nc_in_use_not_quiet:
  for s: NcCore
  for k: NcAsk
  {Bool.and(nc_admits(s, k), nc_quiet(s)) == False{} : Bool}

def nc_in_use_not_quiet(s, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      match k:
        case NcAskPing{}:
          {==}
        case NcAskConfig{}:
          {==}
        case NcAskWork{}:
          {==}
        case NcAskStop{}:
          {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a core in use that misses an answer is not counted as quiet.
# harm: device memory would be freed while the core may still be reading it for the unanswered request.
# catches: a missed answer is taken for a failure the core answered (NcConfigured{} NcSilent{} gives NcFailed{})
law nc_silence_not_quiet:
  for s: NcCore
  {Bool.and(nc_admits(s, NcAskPing{}), nc_quiet(nc_core_step(s, NcSilent{}))) == False{} : Bool}

def nc_silence_not_quiet(s):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a look at a core's answer changes nothing unless the answer, or the core's halt, is there.
# harm: a core with its request unanswered would count as quiet because the engine looked, and memory would be freed under it.
# catches: every look settles (nc_settle ignores `seen`: NcLost{} gives NcFailed{} either way)
law nc_settle_needs_the_answer:
  for s: NcCore
  {nc_settle(s, False{}) == s : NcCore}

def nc_settle_needs_the_answer(s):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      {==}

# promise: a look at its answer never makes a core in use quiet, and never makes any core take requests it did not take.
# harm: a configured core that was not stopped would count as quiet, with its windows still on the engine's buffers.
# catches: nc_settle takes a configured core out of use when an answer is seen (NcConfigured{} gives NcFailed{})
law nc_settle_only_lost:
  for s: NcCore
  for +b: Bool
  for k: NcAsk
  {Bool.or(Bool.and(nc_admits(s, NcAskPing{}), nc_quiet(nc_settle(s, b))), Bool.and(nc_admits(nc_settle(s, b), k), Bool.not(nc_admits(s, k)))) == False{} : Bool}

def nc_settle_only_lost(s, b, k):
  match s:
    case NcOff{}:
      {==}
    case NcReady{}:
      match k:
        case NcAskPing{}:
          {==}
        case NcAskConfig{}:
          {==}
        case NcAskWork{}:
          {==}
        case NcAskStop{}:
          {==}
    case NcConfigured{}:
      {==}
    case NcFailed{}:
      {==}
    case NcLost{}:
      match b:
        case True{}:
          {==}
        case False{}:
          {==}

# promise: a core whose missed answer, or halt, was seen afterwards counts as quiet.
# catches: a lost core never leaves that state (nc_settle gives NcLost{} for NcLost{} whatever was seen)
law nc_settled_is_quiet:
  {nc_quiet(nc_settle(nc_core_step(NcConfigured{}, NcSilent{}), True{})) == True{} : Bool}

def nc_settled_is_quiet():
  {==}

# promise: a configured core that acknowledged its stop counts as quiet.
# catches: nc_quiet is constant False{}, so device memory is never freed while the firmware runs
law nc_stopped_is_quiet:
  {nc_quiet(nc_core_step(NcConfigured{}, NcStop{})) == True{} : Bool}

def nc_stopped_is_quiet():
  {==}

# promise: a piece never has more bytes than are left of its run.
# harm: the core would be told to read past the end of the buffer.
# catches: the piece is always the rest of the window (Nat.sub(span, Nat.mod(addr, span)))
law nc_piece_within_run:
  for +a: Nat
  for +l: Nat
  for +s: Nat
  {Nat.is_le(nc_piece_len(a, l, s), l) == True{} : Bool}

def nc_piece_within_run(a, l, s):
  L.nat_min_le_l(l, Nat.sub(s, Nat.mod(a, s)))

# promise: a piece ends inside the window that holds its first byte: its bytes and the address's offset in that window (the remainder by the span) never exceed the span.
# harm: a core's read past its window's end lands in the next region of its address map, which is not the process's buffer.
# catches: the offset of the address in its window is taken as 0 (Nat.min(left, span))
law nc_piece_within_window:
  for +a: Nat
  for +l: Nat
  for +sp: Nat
  {Nat.is_le(Nat.add(Nat.mod(a, 1n+sp), nc_piece_len(a, l, 1n+sp)), 1n+sp) == True{} : Bool}

def nc_piece_within_window(a, l, sp):
  +off = Nat.mod(a, 1n+sp)
  +rest = Nat.sub(1n+sp, off)
  +hle = L.nat_lt_imp_le(off, 1n+sp, L.nat_mod_lt(a, sp))
  +h1 = L.nat_add_le_mono(off, off, Nat.min(l, rest), rest, L.nat_le_refl(off), L.nat_min_le_r(l, rest))
  L.nat_le_subst_r(Nat.add(off, Nat.min(l, rest)), Nat.add(off, rest), 1n+sp, Equal.trans(Nat, Nat.add(off, rest), Nat.add(rest, off), 1n+sp, L.nat_add_comm(off, rest), L.nat_sub_add_cancel(1n+sp, off, hle)), h1)

# promise: while bytes are left, a piece has at least one byte, so cutting a run into pieces ends.
# catches: the piece of a run is empty at a window's start (Nat.min(left, Nat.mod(addr, span)))
law nc_piece_progress:
  for +a: Nat
  for +lp: Nat
  for +sp: Nat
  {Nat.is_gt(nc_piece_len(a, 1n+lp, 1n+sp), 0n) == True{} : Bool}

def nc_piece_progress(a, lp, sp):
  nc_min_pos(lp, Nat.sub(1n+sp, Nat.mod(a, 1n+sp)), nc_sub_pos(Nat.mod(a, 1n+sp), 1n+sp, L.nat_mod_lt(a, sp)))

# promise: a row below the row count ends inside the buffer of that many rows.
# harm: a summary, a weight row or a hidden-state row would be read or written past its buffer.
# catches: nc_rows_bytes is one row short (Nat.mul(Nat.sub(n, 1n), stride))
law nc_row_inside:
  for +r: Nat
  for +n: Nat
  for +s: Nat
  {Bool.and(Nat.is_lt(r, n), Nat.is_lt(nc_rows_bytes(n, s), Nat.add(nc_row_off(r, s), s))) == False{} : Bool}

def nc_row_inside.dec(+r: Nat, +n: Nat, +s: Nat, b: Bool, e: {b == Nat.is_lt(r, n) : Bool}) -> {Bool.and(b, Nat.is_lt(Nat.mul(n, s), Nat.add(Nat.mul(r, s), s))) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +lt = Equal.sym(Bool, True{}, Nat.is_lt(r, n), e)
      +le1 = G.g_nat_lt_succ_le(r, n, lt)
      +le2 = L.nat_mul_le_mono_r(1n+r, n, s, le1)
      %nc_end_eq(r, s) : {Nat.is_lt(Nat.mul(n, s), _) == False{} : Bool}
      L.nat_le_lt_false(Nat.mul(n, s), Nat.mul(1n+r, s), le2)

def nc_row_inside(r, n, s):
  nc_row_inside.dec(r, n, s, Nat.is_lt(r, n), {==})

# promise: two consecutive rows never overlap.
# catches: nc_row_off ignores the row (returns 0n for every row)
law nc_rows_disjoint:
  for +r: Nat
  for +s: Nat
  {Nat.is_le(Nat.add(nc_row_off(r, s), s), nc_row_off(1n+r, s)) == True{} : Bool}

def nc_rows_disjoint(r, s):
  L.nat_le_subst_r(Nat.add(Nat.mul(r, s), s), Nat.add(Nat.mul(r, s), s), Nat.mul(1n+r, s), Equal.sym(Nat, Nat.mul(1n+r, s), Nat.add(Nat.mul(r, s), s), nc_end_eq(r, s)), L.nat_le_refl(Nat.add(Nat.mul(r, s), s)))

# promise: rows lie exactly one stride apart: nothing lies between a row's end and the next row's start.
# harm: a buffer planned for its rows would be read or written at offsets its plan does not cover.
# catches: the rows lie two strides apart (Nat.mul(Nat.mul(r, 2n), stride))
law nc_rows_adjacent:
  for +r: Nat
  for +s: Nat
  {nc_row_off(1n+r, s) == Nat.add(nc_row_off(r, s), s) : Nat}

def nc_rows_adjacent(r, s):
  nc_end_eq(r, s)

# promise: the first row of a buffer starts at the buffer's start.
# catches: the rows start one stride in (Nat.mul(Nat.add(r, 1n), stride))
law nc_row_zero_at_start:
  for +s: Nat
  {nc_row_off(0n, s) == 0n : Nat}

def nc_row_zero_at_start(s):
  {==}

# promise: a buffer of rows ends where the row after its last would begin: it holds no byte past its rows.
# harm: a read of a whole buffer would run past it, and the plan would hold room nothing uses.
# catches: one row too many (Nat.mul(Nat.add(n, 1n), stride))
law nc_rows_bytes_end_at_next_row:
  for +n: Nat
  for +s: Nat
  {nc_rows_bytes(n, s) == nc_row_off(n, s) : Nat}

def nc_rows_bytes_end_at_next_row(n, s):
  {==}

# promise: a row of BF16 values is exactly two bytes for each value, the element size of the tensor the step writes.
# harm: a core would be told to read a token's hidden state from the middle of another token's.
# catches: one byte for each value (Nat.mul(n, 1n))
law nc_bf16_row_two_bytes_each:
  for +n: Nat
  {nc_bf16_row(n) == Nat.add(n, n) : Nat}

def nc_bf16_row_two_bytes_each(n):
  %L.nat_mul_one_r(n) : {Nat.mul(n, 2n) == Nat.add(n, _) : Nat}
  L.nat_mul_succ_r(n, 1n)

# promise: a count that fits never needs more words than there is room for.
# harm: a core's results would run past its result area into its own work memory.
# catches: the quotient rounded up (Nat.div(Nat.add(room, Nat.sub(each, 1n)), each))
law nc_count_within:
  for +n: Nat
  for +e: Nat
  for +room: Nat
  {Bool.and(nc_count_fits(n, e, room), Nat.is_lt(room, Nat.mul(n, e))) == False{} : Bool}

def nc_count_within(n, e, room):
  match e:
    case 0n:
      {==}
    case 1n+ep:
      G.g_fit_within(n, ep, room, Nat.is_le(n, Nat.div(room, 1n+ep)), {==})

# promise: a count whose words are there fits.
# catches: nc_count_fits refuses every count (constant False{})
law nc_count_fits_some:
  for +n: Nat
  for +ep: Nat
  for +x: Nat
  {nc_count_fits(n, 1n+ep, Nat.add(Nat.mul(n, 1n+ep), x)) == True{} : Bool}

def nc_count_fits_some(n, ep, x):
  G.g_div_mul_add_ge(n, ep, x)

# promise: a launch's buffer is never taken for fresh once the launch that writes it again has been made.
# harm: a readout computed from a buffer a later step was already writing would be shown as this step's.
# catches: the comparison admits one launch more (Nat.is_le(launched, Nat.add(Nat.add(step, ring), 1n)))
law nc_fresh_bounded:
  for +s: Nat
  for +l: Nat
  for +r: Nat
  {Bool.and(nc_fresh(s, l, r), Nat.is_lt(Nat.add(s, r), l)) == False{} : Bool}

def nc_fresh_bounded(s, l, r):
  nc_le_lt_excl(l, Nat.add(s, r))

# promise: a launch's buffer is fresh while no launch after its own was made, with a ring of one buffer or more.
# catches: nc_fresh is constant False{}, so every readout is dropped
law nc_fresh_just_launched:
  for +s: Nat
  for +r: Nat
  {nc_fresh(s, 1n+s, 1n+r) == True{} : Bool}

def nc_fresh_just_launched(s, r):
  G.g_nat_lt_succ_le(s, Nat.add(s, 1n+r), G.g_nat_lt_add_succ(s, r))

# promise: a range taken as lying in one window does not reach past the window's end from its offset in it.
# harm: a core would be handed a buffer its firmware refuses, and the feature would stay silent after a load that said it was on.
# catches: the offset of the address in its window is left out (Nat.is_le(len, span))
law nc_in_window_within_span:
  for +a: Nat
  for +l: Nat
  for +sp: Nat
  {Bool.and(nc_in_window(a, l, 1n+sp), Nat.is_lt(1n+sp, Nat.add(Nat.mod(a, 1n+sp), l))) == False{} : Bool}

def nc_in_window_within_span(a, l, sp):
  nc_le_lt_excl(Nat.add(Nat.mod(a, 1n+sp), l), 1n+sp)

# promise: a buffer is never placed before the start of its room.
# harm: the buffer would overlap the allocation before it.
# catches: the second half is taken downwards (Nat.sub(addr, len))
law nc_window_place_not_before:
  for +a: Nat
  for +l: Nat
  for +s: Nat
  {Nat.is_le(a, nc_window_place(a, l, s)) == True{} : Bool}

def nc_window_place_not_before.dec(+a: Nat, +l: Nat, b: Bool) -> {Nat.is_le(a, nc_window_pick(b, a, l)) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_le_refl(a)
    case False{}:
      nc_le_add(a, l)

def nc_window_place_not_before(a, l, s):
  nc_window_place_not_before.dec(a, l, nc_in_window(a, l, s))

# promise: a placed buffer ends inside its room.
# harm: the buffer would overlap the allocation after it: a step would write a tapped tensor over another buffer.
# catches: the room is the buffer's own length (nc_window_room gives len)
law nc_window_place_within_room:
  for +a: Nat
  for +l: Nat
  for +s: Nat
  {Nat.is_le(Nat.add(nc_window_place(a, l, s), l), Nat.add(a, nc_window_room(l))) == True{} : Bool}

def nc_window_place_within_room.dec(+a: Nat, +l: Nat, b: Bool) -> {Nat.is_le(Nat.add(nc_window_pick(b, a, l), l), Nat.add(a, Nat.add(l, l))) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_add_le_mono(a, a, l, Nat.add(l, l), L.nat_le_refl(a), nc_le_add(l, l))
    case False{}:
      L.nat_le_subst_r(Nat.add(Nat.add(a, l), l), Nat.add(Nat.add(a, l), l), Nat.add(a, Nat.add(l, l)), L.nat_add_assoc(a, l, l), L.nat_le_refl(Nat.add(Nat.add(a, l), l)))

def nc_window_place_within_room(a, l, s):
  nc_window_place_within_room.dec(a, l, nc_in_window(a, l, s))

# promise: a buffer that lies in one window at the start of its room is placed there.
# catches: the second half is always taken (nc_window_pick ignores its first argument)
law nc_window_place_keeps_a_fit:
  for +a: Nat
  for +l: Nat
  for +s: Nat
  {Bool.and(nc_in_window(a, l, s), Bool.not(Nat.is_eq(nc_window_place(a, l, s), a))) == False{} : Bool}

def nc_window_place_keeps_a_fit.dec(+a: Nat, +l: Nat, b: Bool) -> {Bool.and(b, Bool.not(Nat.is_eq(nc_window_pick(b, a, l), a))) == False{} : Bool}:
  match b:
    case True{}:
      %Equal.sym(Bool, Nat.is_eq(a, a), True{}, G.g_nat_eq_refl(a)) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
      {==}
    case False{}:
      {==}

def nc_window_place_keeps_a_fit(a, l, s):
  nc_window_place_keeps_a_fit.dec(a, l, nc_in_window(a, l, s))

# The room's second half, `a + l`, written as a whole number of windows plus the `d` bytes the
# buffer reached past the end of `a`'s window (`d + span == a % span + l`).
def nc_window_place_half_fits.split(+a: Nat, +l: Nat, +sp: Nat, +d: Nat, +ed: {Nat.add(d, 1n+sp) == Nat.add(Nat.mod(a, 1n+sp), l) : Nat}) -> {Nat.add(Nat.mul(1n+Nat.div(a, 1n+sp), 1n+sp), d) == Nat.add(a, l) : Nat}:
  +q = Nat.div(a, 1n+sp)
  +qs = Nat.mul(q, 1n+sp)
  +r = Nat.mod(a, 1n+sp)
  %L.nat_div_mod_r(a, sp) : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == Nat.add(_, l) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(qs, r), l), Nat.add(qs, Nat.add(r, l)), L.nat_add_assoc(qs, r, l)) : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == _ : Nat}
  %ed : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == Nat.add(qs, _) : Nat}
  %L.nat_add_comm(1n+sp, d) : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == Nat.add(qs, _) : Nat}
  %L.nat_add_assoc(qs, 1n+sp, d) : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == _ : Nat}
  %L.nat_add_comm(1n+sp, qs) : {Nat.add(Nat.mul(1n+q, 1n+sp), d) == Nat.add(_, d) : Nat}
  {==}

# A buffer no longer than half a window that reaches past the end of `a`'s window lies in one
# window at `a + l`: it starts `d < l` bytes into the next window and ends before its end.
def nc_window_place_half_fits.moved(+a: Nat, +l: Nat, +sp: Nat, +hh: {Nat.is_le(Nat.add(l, l), 1n+sp) == True{} : Bool}, +hb: {Nat.is_le(Nat.add(Nat.mod(a, 1n+sp), l), 1n+sp) == False{} : Bool}) -> {nc_in_window(Nat.add(a, l), l, 1n+sp) == True{} : Bool}:
  +r = Nat.mod(a, 1n+sp)
  +rl = Nat.add(r, l)
  +d = Nat.sub(rl, 1n+sp)
  +hlt = G.g_nat_not_le_imp_lt(rl, 1n+sp, hb)
  +ed = L.nat_sub_add_cancel(rl, 1n+sp, L.nat_lt_imp_le(1n+sp, rl, hlt))
  +h1 = L.nat_add_lt_le_mono(r, 1n+sp, l, l, L.nat_mod_lt(a, sp), L.nat_le_refl(l))
  +esd = Equal.trans(Nat, Nat.add(1n+sp, d), Nat.add(d, 1n+sp), rl, L.nat_add_comm(1n+sp, d), ed)
  +h2 = L.nat_lt_subst_l(rl, Nat.add(1n+sp, d), Nat.add(1n+sp, l), Equal.sym(Nat, Nat.add(1n+sp, d), rl, esd), h1)
  +hdl = G.g_nat_lt_add_cancel_l(1n+sp, d, l, h2)
  +hls = L.nat_le_trans(l, Nat.add(l, l), 1n+sp, L.nat_add_le_r(l, l), hh)
  +hds = L.nat_lt_le_trans(d, l, 1n+sp, hdl, hls)
  +hdls = L.nat_lt_imp_le(Nat.add(d, l), 1n+sp, L.nat_lt_le_trans(Nat.add(d, l), Nat.add(l, l), 1n+sp, L.nat_add_lt_le_mono(d, l, l, l, hdl, L.nat_le_refl(l)), hh))
  +hm = L.nat_mod_split(1n+Nat.div(a, 1n+sp), d, sp, hds)
  %nc_window_place_half_fits.split(a, l, sp, d, ed) : {Nat.is_le(Nat.add(Nat.mod(_, 1n+sp), l), 1n+sp) == True{} : Bool}
  %Equal.sym(Nat, Nat.mod(Nat.add(Nat.mul(1n+Nat.div(a, 1n+sp), 1n+sp), d), 1n+sp), d, hm) : {Nat.is_le(Nat.add(_, l), 1n+sp) == True{} : Bool}
  hdls

# promise: a buffer no longer than half a window is placed where it lies in one window.
# harm: the load would fail by where the allocator put the room, although the doubled room always has a place for it.
# catches: the start of the room is always taken (nc_window_pick gives addr for both cases)
law nc_window_place_half_fits:
  for +a: Nat
  for +l: Nat
  for +sp: Nat
  {Bool.and(Nat.is_le(Nat.add(l, l), 1n+sp), Bool.not(nc_in_window(nc_window_place(a, l, 1n+sp), l, 1n+sp))) == False{} : Bool}

def nc_window_place_half_fits.dec(+a: Nat, +l: Nat, +sp: Nat, h: Bool, eh: {h == Nat.is_le(Nat.add(l, l), 1n+sp) : Bool}, b: Bool, eb: {b == nc_in_window(a, l, 1n+sp) : Bool}) -> {Bool.and(h, Bool.not(nc_in_window(nc_window_pick(b, a, l), l, 1n+sp))) == False{} : Bool}:
  match h:
    case False{}:
      {==}
    case True{}:
      match b:
        case True{}:
          %eb : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
          {==}
        case False{}:
          %Equal.sym(Bool, nc_in_window(Nat.add(a, l), l, 1n+sp), True{}, nc_window_place_half_fits.moved(a, l, sp, Equal.sym(Bool, True{}, Nat.is_le(Nat.add(l, l), 1n+sp), eh), Equal.sym(Bool, False{}, nc_in_window(a, l, 1n+sp), eb))) : {Bool.and(True{}, Bool.not(_)) == False{} : Bool}
          {==}

def nc_window_place_half_fits(a, l, sp):
  nc_window_place_half_fits.dec(a, l, sp, Nat.is_le(Nat.add(l, l), 1n+sp), {==}, nc_in_window(a, l, 1n+sp), {==})

# promise: a launch's tap buffer is one of its loop's ring.
# harm: a launch would be bound to a buffer the plan does not hold, or the freshness rule would be given a ring the launches do not follow.
# catches: the second pair starts one buffer late (slots 3 and 4), past a ring of four
law nc_tap_slot_within:
  for +o: Bool
  for +sec: Bool
  {Nat.is_lt(nc_tap_slot(o, sec), nc_tap_ring(True{})) == True{} : Bool}

def nc_tap_slot_within(o, sec):
  match o sec:
    case False{} False{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case True{} True{}:
      {==}

# promise: where nothing is launched ahead, a launch's tap buffer is one of that loop's ring.
# catches: the odd parity of the first pair takes buffer 2
law nc_tap_slot_plain_within:
  for +o: Bool
  {Nat.is_lt(nc_tap_slot(o, False{}), nc_tap_ring(False{})) == True{} : Bool}

def nc_tap_slot_plain_within(o):
  match o:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: where nothing is launched ahead, a buffer is never taken for fresh once the launch two after its own, which writes it again, has been made.
# harm: a readout computed from a buffer the step two later was already writing would be shown as this step's.
# catches: a ring of three for the plain loop (nc_tap_ring's False{} case returns 3n)
law nc_tap_ring_plain_within_cycle:
  for +s: Nat
  {nc_fresh(s, Nat.add(s, 3n), nc_tap_ring(False{})) == False{} : Bool}

def nc_tap_ring_plain_within_cycle(s):
  match s:
    case 0n:
      {==}
    case 1n+p:
      nc_tap_ring_plain_within_cycle(p)

# promise: where launches are made ahead, a buffer is never taken for fresh once the launch four after its own, the next with the same parity and pair, has been made.
# harm: a readout computed from a buffer the launch four later was already writing would be shown as this step's.
# catches: a ring of five for the loops that launch ahead (nc_tap_ring's True{} case returns 5n)
law nc_tap_ring_ahead_within_cycle:
  for +s: Nat
  {nc_fresh(s, Nat.add(s, 5n), nc_tap_ring(True{})) == False{} : Bool}

def nc_tap_ring_ahead_within_cycle(s):
  match s:
    case 0n:
      {==}
    case 1n+p:
      nc_tap_ring_ahead_within_cycle(p)

# promise: no loop's ring is larger than the ring of the loops that launch ahead.
# harm: the engine puts every outstanding readout out of date by counting that many launches; a larger ring would leave some in date.
# catches: the plain loop given a ring of eight
law nc_tap_ring_ahead_is_largest:
  for +a: Bool
  {Nat.is_le(nc_tap_ring(a), nc_tap_ring(True{})) == True{} : Bool}

def nc_tap_ring_ahead_is_largest(a):
  match a:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a launch of a loop that launches nothing ahead is never bound to the second pair's buffers.
# harm: the plain loop's steps would write buffers its ring of two does not count, and a reader would be told a stale one is fresh.
# catches: the turn alone decides (nc_turn_second(t), whatever the loop)
law nc_launch_second_only_ahead:
  for t: NcTurn
  {nc_launch_second(False{}, t) == False{} : Bool}

def nc_launch_second_only_ahead(t):
  {==}

# promise: in a loop that launches ahead, the launch two after another is bound to the other pair of buffers.
# harm: the loop would cycle through two buffers while its freshness ring counts four, and a stale query block or hidden state would be scored as fresh.
# catches: the turn ignored (nc_launch_second gives ahead alone)
law nc_launch_ahead_alternates:
  for t: NcTurn
  {Bool.xor(nc_launch_second(True{}, nc_turn_next(nc_turn_next(t))), nc_launch_second(True{}, t)) == True{} : Bool}

def nc_launch_ahead_alternates(t):
  match t:
    case NcTurn0{}:
      {==}
    case NcTurn1{}:
      {==}
    case NcTurn2{}:
      {==}
    case NcTurn3{}:
      {==}

# promise: launches of different parity never write the same tap buffer.
# harm: the launch after a step would overwrite the buffer a core is reading for that step.
# catches: the slot ignores the parity (0n and 2n only)
law nc_tap_slot_parity_apart:
  for +a: Bool
  for +b: Bool
  {Nat.is_eq(nc_tap_slot(False{}, a), nc_tap_slot(True{}, b)) == False{} : Bool}

def nc_tap_slot_parity_apart(a, b):
  match a b:
    case False{} False{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case True{} True{}:
      {==}

# promise: launches of the same parity in different pairs never write the same tap buffer.
# harm: with launches made ahead, the launch two after a step would overwrite the buffer a core is reading for that step.
# catches: the slot ignores the pair (a ring of two where steps are launched ahead)
law nc_tap_slot_pair_apart:
  for +o: Bool
  {Nat.is_eq(nc_tap_slot(o, False{}), nc_tap_slot(o, True{})) == False{} : Bool}

def nc_tap_slot_pair_apart(o):
  match o:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: the launch two after another is in the other pair of the four.
# harm: two launches of the same parity that follow each other would share a tap buffer.
# catches: the turn stands still (nc_turn_next gives its argument back)
law nc_turn_two_on_other_pair:
  for t: NcTurn
  {Bool.xor(nc_turn_second(nc_turn_next(nc_turn_next(t))), nc_turn_second(t)) == True{} : Bool}

def nc_turn_two_on_other_pair(t):
  match t:
    case NcTurn0{}:
      {==}
    case NcTurn1{}:
      {==}
    case NcTurn2{}:
      {==}
    case NcTurn3{}:
      {==}

# promise: a summary row is its heads' bytes followed by exactly the exponent bytes.
# harm: the engine would plan a summary buffer whose rows the firmware writes at other offsets.
# catches: the exponent bytes left out (Nat.mul(nkv, dh) alone)
law rd_row_holds_pad:
  for +n: Nat
  for +d: Nat
  for +p: Nat
  {Nat.sub(rd_row_bytes(n, d, p), Nat.mul(n, d)) == p : Nat}

def rd_row_holds_pad(n, d, p):
  L.nat_add_sub_cancel_l(Nat.mul(n, d), p)

# promise: the query row of a kv head, a query head and a step row inside their counts lies inside the rows of the query block.
# harm: a query would be read from past the step's query block.
# catches: the step row scaled as well (Nat.mul(Nat.add(Nat.add(Nat.mul(g, gq), hl), t), trows))
law rd_q_row_within:
  for +g: Nat
  for +hl: Nat
  for +t: Nat
  for +nkv: Nat
  for +gp: Nat
  for +tp: Nat
  for hg: {Nat.is_lt(g, nkv) == True{} : Bool}
  for hh: {Nat.is_lt(hl, 1n+gp) == True{} : Bool}
  for ht: {Nat.is_lt(t, 1n+tp) == True{} : Bool}
  {Nat.is_lt(rd_q_row(g, hl, t, 1n+gp, 1n+tp), Nat.mul(Nat.mul(nkv, 1n+gp), 1n+tp)) == True{} : Bool}

def rd_q_row_within(g, hl, t, nkv, gp, tp, hg, hh, ht):
  L.nat_split_lt(Nat.add(Nat.mul(g, 1n+gp), hl), t, Nat.mul(nkv, 1n+gp), tp, L.nat_split_lt(g, hl, nkv, gp, hg, hh), ht)

# Probes made for hidden states of `file_hidden` values at layer `file_layer` fit a model whose
# hidden states hold `model_hidden` values and that has `n_layers` layers: the core then reads
# one of the model's hidden-state rows, and no more than it.
def nc_probes_fit(file_hidden: Nat, file_layer: Nat, model_hidden: Nat, n_layers: Nat) -> Bool:
  Bool.and(Nat.is_eq(file_hidden, model_hidden), Nat.is_lt(file_layer, n_layers))

# `a == b` and `b < a` never hold together.
def nc_eq_lt_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_eq(a, b), Nat.is_lt(b, a)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      nc_eq_lt_excl(ap, bp)

# `a == b` and `a < b` never hold together.
def nc_eq_lt_excl_r(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_eq(a, b), Nat.is_lt(a, b)) == False{} : Bool}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      nc_eq_lt_excl_r(ap, bp)

# `a == a`.
def nc_eq_refl(+a: Nat) -> {Nat.is_eq(a, a) == True{} : Bool}:
  match a:
    case 0n:
      {==}
    case 1n+ap:
      nc_eq_refl(ap)

# Both parts hold, so the conjunction does.
def nc_and_true(+a: Bool, -b: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  match a:
    case True{}:
      hb
    case False{}:
      L.bool_absurd({Bool.and(False{}, b) == True{} : Bool}, ha)

# promise: probes that fit are read at a layer the model has.
# harm: the core would be pointed at a hidden-state buffer the model does not have.
# catches: the layer compared with <= (Nat.is_le(file_layer, n_layers))
law nc_probes_layer_inside:
  for +h: Nat
  for +l: Nat
  for +mh: Nat
  for +n: Nat
  {Bool.and(nc_probes_fit(h, l, mh, n), Nat.is_le(n, l)) == False{} : Bool}

def nc_probes_layer_inside(h, l, mh, n):
  nc_and_l(Nat.is_eq(h, mh), Nat.is_lt(l, n), Nat.is_le(n, l), nc_lt_le_excl(l, n))

# promise: probes that fit never read a hidden-state row wider than the model's.
# harm: the core would read past the end of each tapped hidden-state row into the next one.
# catches: the hidden sizes compared with >= (Nat.is_ge(file_hidden, model_hidden))
law nc_probes_row_inside:
  for +h: Nat
  for +l: Nat
  for +mh: Nat
  for +n: Nat
  {Bool.and(nc_probes_fit(h, l, mh, n), Nat.is_lt(mh, h)) == False{} : Bool}

def nc_probes_row_inside(h, l, mh, n):
  nc_and_r(Nat.is_eq(h, mh), Nat.is_lt(l, n), Nat.is_lt(mh, h), nc_eq_lt_excl(h, mh))

# promise: probes that fit read whole rows of the model, never a narrower row at a narrower stride.
# harm: the core would read each step row at the wrong offset, mixing parts of neighbouring rows.
# catches: the hidden sizes compared with <= (Nat.is_le(file_hidden, model_hidden))
law nc_probes_row_whole:
  for +h: Nat
  for +l: Nat
  for +mh: Nat
  for +n: Nat
  {Bool.and(nc_probes_fit(h, l, mh, n), Nat.is_lt(h, mh)) == False{} : Bool}

def nc_probes_row_whole(h, l, mh, n):
  nc_and_r(Nat.is_eq(h, mh), Nat.is_lt(l, n), Nat.is_lt(h, mh), nc_eq_lt_excl_r(h, mh))

# promise: probes made for this model's hidden size at a layer it has are accepted.
# catches: nc_probes_fit refuses every file (constant False{})
law nc_probes_fit_some:
  for +mh: Nat
  for +l: Nat
  {nc_probes_fit(mh, l, mh, 1n+l) == True{} : Bool}

def nc_probes_fit_some(mh, l):
  nc_and_true(Nat.is_eq(mh, mh), Nat.is_lt(l, 1n+l), nc_eq_refl(mh), L.nat_lt_succ_self(l))
