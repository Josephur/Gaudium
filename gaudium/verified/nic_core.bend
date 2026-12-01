import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Work on the card's idle NIC cores (`--nic-firmware`): what the engine decides before it hands a
# core an address, a length or a row number.
#
# A NIC core reaches the process's device memory through an address window of a fixed span that
# the core points itself; the engine tells it which bytes to read. The decisions are:
#   - whether the firmware is started at all (`nc_start`), which requests a core may be sent
#     (`nc_core_step`, `nc_admits`), and when it is known to read no device memory any more
#     (`nc_quiet`, `nc_settle`);
#   - how a run of bytes is cut at window ends (`nc_piece_len`);
#   - where row `r` of a buffer of equal rows starts, and how large the buffer is
#     (`nc_row_off`, `nc_rows_bytes`), and whether a count of results fits where the core
#     writes them (`nc_count_fits`).
# The words of a core's own data memory the engine reads and writes are bounded by the rules of
# `flight_recorder.bend` (one word of a mapped device block: `fr_obj_offset`, `fr_obj_readable`),
# and a range inside a device buffer by `kv_cache.bend`'s `kv_range_inside`.
# What a core computes with the bytes (sums, products) and how the engine shows the results are
# telemetry that decides nothing else; they live in the firmware and in Rust with tests.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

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
# 2. Starting the firmware, sending a core work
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
