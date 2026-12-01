import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Circuit breaker (`--circuit-breaker`): the decisions of the watchdog that ends a request whose
# logits hold a NaN or an infinity, or whose reply has fallen into a repetition loop.
#
# Decisions kept here:
#   - BF16 logit classification (`cb_classify_bf16`, `cb_logit_ok`): exponent field 255 with a
#     non-zero mantissa is a NaN, with a zero mantissa an infinity; every other value is finite;
#   - the repetition-loop detector (`cb_loop_step`): counts consecutive tokens whose n-gram
#     repeats at the same period, against a threshold (0 never trips), and stays tripped;
#   - the threshold of a loop (`cb_loop_need`): a loop must have run the asked number of whole
#     periods and the asked span of tokens before it trips;
#   - the guard (`cb_guard_step`): a NaN / infinity or a device fault ends the request at once;
#     a repetition loop spends at most `max_nudges` nudges, then ends it; the end is final;
#   - what an answer of the NIC watchdog core means (`cb_scan_event`): only an answer about the
#     buffer as the step wrote it, with a non-finite element in it, is a NaN / infinity event;
#   - which decode loops a request may take (`cb_fast_paths_kept`): the breaker without nudges
#     never takes a request off the pipelined or speculative loops;
#   - the snapshot ring (`cb_ring_slot`).

# ============================================================================
# 1. Types
# ============================================================================

type CbLogitKind is Data:
  CbFinite{}
  CbInf{}
  CbNan{}

type CbLoopState is Data:
  CbLoopArmed{last_hash: Nat, streak: Nat}
  CbLoopTripped{trip_hash: Nat, streak: Nat}

type CbTripReason is Data:
  CbReasonNanInf{}
  CbReasonRepLoop{}
  CbReasonHang{}

type CbGuardState is Data:
  CbWatching{nudges: Nat}
  CbNudgeActive{nudges: Nat}
  CbAborted{reason: CbTripReason}

type CbEvent is Data:
  CbEvHealthy{}
  CbEvNanInf{}
  CbEvRepLoop{}
  CbEvHang{}

# ============================================================================
# 2. Helper lemmas (erased before Rust codegen)
# ============================================================================

def cb_and_tt(a: Bool, b: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  G.g_bool_and_tt(a, b, ha, hb)

def cb_eq_refl(n: Nat) -> {Nat.is_eq(n, n) == True{} : Bool}:
  G.g_nat_eq_refl(n)

# ============================================================================
# 3. BF16 Logit Health Classification
# ============================================================================

def cb_bf16_exp(bits: Nat) -> Nat:
  Nat.mod(Nat.div(bits, 128n), 256n)

def cb_bf16_mant(bits: Nat) -> Nat:
  Nat.mod(bits, 128n)

def cb_classify_mant(is_zero_mant: Bool) -> CbLogitKind:
  match is_zero_mant:
    case True{}:
      CbInf{}
    case False{}:
      CbNan{}

def cb_classify_exp(is_ff: Bool, mant: Nat) -> CbLogitKind:
  match is_ff:
    case True{}:
      cb_classify_mant(Nat.is_eq(mant, 0n))
    case False{}:
      CbFinite{}

def cb_classify_fields(exp: Nat, mant: Nat) -> CbLogitKind:
  cb_classify_exp(Nat.is_eq(exp, 255n), mant)

def cb_classify_bf16(+bits: Nat) -> CbLogitKind:
  cb_classify_fields(cb_bf16_exp(bits), cb_bf16_mant(bits))

def cb_kind_ok(k: CbLogitKind) -> Bool:
  match k:
    case CbFinite{}:
      True{}
    case CbInf{}:
      False{}
    case CbNan{}:
      False{}

def cb_logit_ok(+bits: Nat) -> Bool:
  cb_kind_ok(cb_classify_bf16(bits))

def cb_is_nan(k: CbLogitKind) -> Bool:
  match k:
    case CbNan{}:
      True{}
    case CbInf{}:
      False{}
    case CbFinite{}:
      False{}

def cb_is_inf(k: CbLogitKind) -> Bool:
  match k:
    case CbInf{}:
      True{}
    case CbNan{}:
      False{}
    case CbFinite{}:
      False{}

# Pack helper (used in laws and tests to construct arbitrary BF16 words).
def cb_bf16_pack(sign: Nat, exp: Nat, mant: Nat) -> Nat:
  Nat.add(Nat.mul(Nat.add(Nat.mul(sign, 256n), exp), 128n), mant)

# ============================================================================
# 4. Rolling Repetition-Loop State Machine
# ============================================================================

def cb_loop_is_tripped(st: CbLoopState) -> Bool:
  match st:
    case CbLoopArmed{last_hash, streak}:
      False{}
    case CbLoopTripped{trip_hash, streak}:
      True{}

def cb_loop_pick(over: Bool, ngram_hash: Nat, next_s: Nat) -> CbLoopState:
  match over:
    case True{}:
      CbLoopTripped{ngram_hash, next_s}
    case False{}:
      CbLoopArmed{ngram_hash, next_s}

def cb_loop_on_match_same(+next_s: Nat, +ngram_hash: Nat, max_repeats: Nat) -> CbLoopState:
  cb_loop_pick(Nat.is_le(max_repeats, next_s), ngram_hash, next_s)

def cb_loop_on_match(same: Bool, streak: Nat, +ngram_hash: Nat, max_repeats: Nat) -> CbLoopState:
  match same:
    case True{}:
      cb_loop_on_match_same(1n+streak, ngram_hash, max_repeats)
    case False{}:
      cb_loop_pick(Nat.is_le(max_repeats, 1n), ngram_hash, 1n)

def cb_loop_armed_nz(disabled: Bool, last_hash: Nat, streak: Nat, +ngram_hash: Nat, +max_repeats: Nat) -> CbLoopState:
  match disabled:
    case True{}:
      CbLoopArmed{ngram_hash, 1n}
    case False{}:
      cb_loop_on_match(Nat.is_eq(last_hash, ngram_hash), streak, ngram_hash, max_repeats)

def cb_loop_step_armed(last_hash: Nat, streak: Nat, +ngram_hash: Nat, +max_repeats: Nat) -> CbLoopState:
  cb_loop_armed_nz(Nat.is_eq(max_repeats, 0n), last_hash, streak, ngram_hash, max_repeats)

def cb_loop_step(st: CbLoopState, ngram_hash: Nat, max_repeats: Nat) -> CbLoopState:
  match st:
    case CbLoopTripped{trip_hash, streak}:
      CbLoopTripped{trip_hash, streak}
    case CbLoopArmed{last_hash, streak}:
      cb_loop_step_armed(last_hash, streak, ngram_hash, max_repeats)

# Resets the repetition-loop detector back to a fresh armed state after a recovery nudge.
def cb_loop_rearm(_st: CbLoopState) -> CbLoopState:
  CbLoopArmed{0n, 0n}

# The threshold `cb_loop_step` is given for a run of matches at period `period`: 0 (never trips)
# when `cycles` is 0; otherwise the larger of `cycles` whole periods and `span` tokens.
def cb_loop_need_on(on: Bool, +period: Nat, +cycles: Nat, +span: Nat) -> Nat:
  match on:
    case False{}:
      0n
    case True{}:
      Nat.max(Nat.mul(cycles, period), span)

def cb_loop_need(+period: Nat, +cycles: Nat, +span: Nat) -> Nat:
  cb_loop_need_on(Nat.is_gt(cycles, 0n), period, cycles, span)

# What an answer of the NIC watchdog core is to the guard: a NaN / infinity event only when the
# core read the buffer as the step wrote it (`fresh`, the verified `nc_fresh`) and found a
# non-finite element in it.
def cb_scan_event_bad(found: Bool) -> CbEvent:
  match found:
    case False{}:
      CbEvHealthy{}
    case True{}:
      CbEvNanInf{}

def cb_scan_event_fresh(fresh: Bool, +bad: Nat) -> CbEvent:
  match fresh:
    case False{}:
      CbEvHealthy{}
    case True{}:
      cb_scan_event_bad(Nat.is_gt(bad, 0n))

def cb_scan_event(fresh: Bool, +bad: Nat) -> CbEvent:
  cb_scan_event_fresh(fresh, bad)

# May a request of a breaker with `nudges_on` take the pipelined greedy loop or speculative
# decoding? A nudge changes how the next token is sampled, which only the plain loop can do; a
# breaker without nudges only watches, and keeps every loop the request would take without it.
def cb_fast_paths_kept(nudges_on: Bool) -> Bool:
  Bool.not(nudges_on)

# ============================================================================
# 5. Circuit-Breaker Policy & Recovery State Machine
# ============================================================================

def cb_is_aborted(st: CbGuardState) -> Bool:
  match st:
    case CbWatching{nudges}:
      False{}
    case CbNudgeActive{nudges}:
      False{}
    case CbAborted{reason}:
      True{}

def cb_is_nudge_active(st: CbGuardState) -> Bool:
  match st:
    case CbWatching{nudges}:
      False{}
    case CbNudgeActive{nudges}:
      True{}
    case CbAborted{reason}:
      False{}

def cb_nudges_used(st: CbGuardState) -> Nat:
  match st:
    case CbWatching{nudges}:
      nudges
    case CbNudgeActive{nudges}:
      nudges
    case CbAborted{reason}:
      0n

def cb_rep_pick(can_nudge: Bool, nudges: Nat) -> CbGuardState:
  match can_nudge:
    case True{}:
      CbNudgeActive{1n+nudges}
    case False{}:
      CbAborted{CbReasonRepLoop{}}

def cb_guard_step_live(+nudges: Nat, ev: CbEvent, max_nudges: Nat) -> CbGuardState:
  match ev:
    case CbEvHealthy{}:
      CbWatching{nudges}
    case CbEvNanInf{}:
      CbAborted{CbReasonNanInf{}}
    case CbEvHang{}:
      CbAborted{CbReasonHang{}}
    case CbEvRepLoop{}:
      cb_rep_pick(Nat.is_lt(nudges, max_nudges), nudges)

def cb_guard_step(st: CbGuardState, ev: CbEvent, max_nudges: Nat) -> CbGuardState:
  match st:
    case CbAborted{reason}:
      CbAborted{reason}
    case CbWatching{nudges}:
      cb_guard_step_live(nudges, ev, max_nudges)
    case CbNudgeActive{nudges}:
      cb_guard_step_live(nudges, ev, max_nudges)

# ============================================================================
# 6. Snapshot Ring
# ============================================================================

# Snapshot ring slot index for sequence `seq` in a ring of `cap` slots.
def cb_ring_slot(+seq: Nat, +cap: Nat) -> Nat:
  Nat.mod(seq, cap)

# ============================================================================
# 7. Laws
# ============================================================================

# --- Helper lemmas for BF16 split ---

def cb_bf16_div_eq(+sign: Nat, +exp: Nat, +mant: Nat, hm: {Nat.is_lt(mant, 128n) == True{} : Bool}) -> {Nat.div(cb_bf16_pack(sign, exp, mant), 128n) == Nat.add(Nat.mul(sign, 256n), exp) : Nat}:
  L.nat_div_split(Nat.add(Nat.mul(sign, 256n), exp), mant, 127n, hm)

def cb_bf16_exp_eq(+sign: Nat, +exp: Nat, +mant: Nat, he: {Nat.is_lt(exp, 256n) == True{} : Bool}, hm: {Nat.is_lt(mant, 128n) == True{} : Bool}) -> {cb_bf16_exp(cb_bf16_pack(sign, exp, mant)) == exp : Nat}:
  +d = Nat.div(cb_bf16_pack(sign, exp, mant), 128n)
  +r = Nat.add(Nat.mul(sign, 256n), exp)
  %Equal.sym(Nat, d, r, cb_bf16_div_eq(sign, exp, mant, hm)) : {Nat.mod(_, 256n) == exp : Nat}
  L.nat_mod_split(sign, exp, 255n, he)

def cb_bf16_mant_eq(+sign: Nat, +exp: Nat, +mant: Nat, hm: {Nat.is_lt(mant, 128n) == True{} : Bool}) -> {cb_bf16_mant(cb_bf16_pack(sign, exp, mant)) == mant : Nat}:
  L.nat_mod_split(Nat.add(Nat.mul(sign, 256n), exp), mant, 127n, hm)

def cb_bf16_classify_eq(+sign: Nat, +exp: Nat, +mant: Nat, he: {Nat.is_lt(exp, 256n) == True{} : Bool}, +hm: {Nat.is_lt(mant, 128n) == True{} : Bool}) -> {cb_classify_bf16(cb_bf16_pack(sign, exp, mant)) == cb_classify_fields(exp, mant) : CbLogitKind}:
  +e1 = cb_bf16_exp(cb_bf16_pack(sign, exp, mant))
  +m1 = cb_bf16_mant(cb_bf16_pack(sign, exp, mant))
  %Equal.sym(Nat, e1, exp, cb_bf16_exp_eq(sign, exp, mant, he, hm)) : {cb_classify_fields(_, m1) == cb_classify_fields(exp, mant) : CbLogitKind}
  %Equal.sym(Nat, m1, mant, cb_bf16_mant_eq(sign, exp, mant, hm)) : {cb_classify_fields(exp, _) == cb_classify_fields(exp, mant) : CbLogitKind}
  {==}

def cb_lt_127_128(+mp: Nat, h: {Nat.is_lt(mp, 127n) == True{} : Bool}) -> {Nat.is_lt(1n+mp, 128n) == True{} : Bool}:
  h

def cb_lt_255_256(+ep: Nat, h: {Nat.is_lt(ep, 255n) == True{} : Bool}) -> {Nat.is_lt(ep, 256n) == True{} : Bool}:
  L.nat_lt_trans(ep, 255n, 256n, h, {==})

# promise: every BF16 encoding with exponent 255 and non-zero mantissa (1..127) is classified as NaN and refused by cb_logit_ok.
# harm: silent NaNs would pass the watchdog undetected and corrupt generated tokens.
# catches: cb_classify_exp treats NaN as finite when mantissa is non-zero
law cb_nan_refused:
  for +sign: Nat
  for +mp: Nat
  {Bool.and(Nat.is_lt(mp, 127n), Bool.or(Bool.not(cb_is_nan(cb_classify_bf16(cb_bf16_pack(sign, 255n, 1n+mp)))), cb_logit_ok(cb_bf16_pack(sign, 255n, 1n+mp)))) == False{} : Bool}

def cb_nan_refused.aux(
  +sign: Nat,
  +mp: Nat,
  b: Bool,
  eb: {b == Nat.is_lt(mp, 127n) : Bool}
) -> {Bool.and(Nat.is_lt(mp, 127n), Bool.or(Bool.not(cb_is_nan(cb_classify_bf16(cb_bf16_pack(sign, 255n, 1n+mp)))), cb_logit_ok(cb_bf16_pack(sign, 255n, 1n+mp)))) == False{} : Bool}:
  match b:
    case False{}:
      %eb : {Bool.and(_, Bool.or(Bool.not(cb_is_nan(cb_classify_bf16(cb_bf16_pack(sign, 255n, 1n+mp)))), cb_logit_ok(cb_bf16_pack(sign, 255n, 1n+mp)))) == False{} : Bool}
      {==}
    case True{}:
      hm = cb_lt_127_128(mp, Equal.sym(Bool, True{}, Nat.is_lt(mp, 127n), eb))
      +pk = cb_bf16_pack(sign, 255n, 1n+mp)
      ec = cb_bf16_classify_eq(sign, 255n, 1n+mp, {==}, hm)
      %Equal.sym(CbLogitKind, cb_classify_bf16(pk), CbNan{}, ec) : {Bool.and(Nat.is_lt(mp, 127n), Bool.or(Bool.not(cb_is_nan(_)), cb_kind_ok(_))) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_lt(mp, 127n))

def cb_nan_refused(sign, mp):
  cb_nan_refused.aux(sign, mp, Nat.is_lt(mp, 127n), {==})

# promise: every BF16 encoding with exponent 255 and zero mantissa is classified as Inf and refused by cb_logit_ok.
# harm: +/-Inf logits would pass the watchdog and break downstream sampling/probabilities.
# catches: cb_classify_mant returns CbFinite instead of CbInf when mantissa is zero
law cb_inf_refused:
  for +sign: Nat
  {Bool.and(cb_is_inf(cb_classify_bf16(cb_bf16_pack(sign, 255n, 0n))), Bool.not(cb_logit_ok(cb_bf16_pack(sign, 255n, 0n)))) == True{} : Bool}

def cb_inf_refused(sign):
  +pk = cb_bf16_pack(sign, 255n, 0n)
  ec = cb_bf16_classify_eq(sign, 255n, 0n, {==}, {==})
  %Equal.sym(CbLogitKind, cb_classify_bf16(pk), CbInf{}, ec) : {Bool.and(cb_is_inf(_), Bool.not(cb_kind_ok(_))) == True{} : Bool}
  {==}

# promise: every BF16 encoding with exponent < 255 and mantissa < 128 is accepted as finite by cb_logit_ok.
# harm: rejecting finite logits would spuriously abort valid inference requests.
# catches: cb_kind_ok returns constant False or rejects normal exponents
law cb_finite_accepted:
  for +sign: Nat
  for +exp: Nat
  for +mant: Nat
  {Bool.and(Bool.and(Nat.is_lt(exp, 255n), Nat.is_lt(mant, 128n)), Bool.not(cb_logit_ok(cb_bf16_pack(sign, exp, mant)))) == False{} : Bool}

def cb_finite_accepted.not_eq_255(+exp: Nat, h: {Nat.is_lt(exp, 255n) == True{} : Bool}, b: Bool, eb: {b == Nat.is_eq(exp, 255n) : Bool}) -> {Nat.is_eq(exp, 255n) == False{} : Bool}:
  match b:
    case False{}:
      Equal.sym(Bool, False{}, Nat.is_eq(exp, 255n), eb)
    case True{}:
      eq255 = G.g_nat_eq_of_is_eq(exp, 255n, Equal.sym(Bool, True{}, Nat.is_eq(exp, 255n), eb))
      hlt255 = L.nat_lt_subst_l(exp, 255n, 255n, eq255, h)
      L.bool_absurd({Nat.is_eq(exp, 255n) == False{} : Bool}, hlt255)

def cb_finite_accepted.aux(
  +sign: Nat,
  +exp: Nat,
  +mant: Nat,
  be: Bool,
  ebe: {be == Nat.is_lt(exp, 255n) : Bool},
  bm: Bool,
  ebm: {bm == Nat.is_lt(mant, 128n) : Bool}
) -> {Bool.and(Bool.and(Nat.is_lt(exp, 255n), Nat.is_lt(mant, 128n)), Bool.not(cb_logit_ok(cb_bf16_pack(sign, exp, mant)))) == False{} : Bool}:
  match be:
    case False{}:
      %ebe : {Bool.and(Bool.and(_, Nat.is_lt(mant, 128n)), Bool.not(cb_logit_ok(cb_bf16_pack(sign, exp, mant)))) == False{} : Bool}
      {==}
    case True{}:
      match bm:
        case False{}:
          %ebm : {Bool.and(Bool.and(Nat.is_lt(exp, 255n), _), Bool.not(cb_logit_ok(cb_bf16_pack(sign, exp, mant)))) == False{} : Bool}
          %Equal.sym(Bool, Bool.and(Nat.is_lt(exp, 255n), False{}), False{}, G.g_bool_and_false_r(Nat.is_lt(exp, 255n))) : {Bool.and(_, Bool.not(cb_logit_ok(cb_bf16_pack(sign, exp, mant)))) == False{} : Bool}
          {==}
        case True{}:
          +he255 = Equal.sym(Bool, True{}, Nat.is_lt(exp, 255n), ebe)
          he256 = cb_lt_255_256(exp, he255)
          hm128 = Equal.sym(Bool, True{}, Nat.is_lt(mant, 128n), ebm)
          +pk = cb_bf16_pack(sign, exp, mant)
          ec = cb_bf16_classify_eq(sign, exp, mant, he256, hm128)
          enot = cb_finite_accepted.not_eq_255(exp, he255, Nat.is_eq(exp, 255n), {==})
          %Equal.sym(CbLogitKind, cb_classify_bf16(pk), cb_classify_fields(exp, mant), ec) : {Bool.and(Bool.and(Nat.is_lt(exp, 255n), Nat.is_lt(mant, 128n)), Bool.not(cb_kind_ok(_))) == False{} : Bool}
          %Equal.sym(Bool, Nat.is_eq(exp, 255n), False{}, enot) : {Bool.and(Bool.and(Nat.is_lt(exp, 255n), Nat.is_lt(mant, 128n)), Bool.not(cb_kind_ok(cb_classify_exp(_, mant)))) == False{} : Bool}
          G.g_bool_and_false_r(Bool.and(Nat.is_lt(exp, 255n), Nat.is_lt(mant, 128n)))

def cb_finite_accepted(sign, exp, mant):
  cb_finite_accepted.aux(sign, exp, mant, Nat.is_lt(exp, 255n), {==}, Nat.is_lt(mant, 128n), {==})

# --- Repetition loop laws ---

# promise: once the repetition-loop detector trips, subsequent hashes keep it tripped.
# harm: resetting a tripped detector on a new hash would allow a loop to escape the breaker.
# catches: cb_loop_step resets CbLoopTripped back to CbLoopArmed on a differing hash
law cb_loop_tripped_absorbing:
  for th: Nat
  for ts: Nat
  for h: Nat
  for m: Nat
  {cb_loop_is_tripped(cb_loop_step(CbLoopTripped{th, ts}, h, m)) == True{} : Bool}

def cb_loop_tripped_absorbing(th, ts, h, m):
  {==}

# promise: with max_repeats == 0, the armed repetition-loop detector never trips.
# harm: setting threshold 0 to disable loop detection would otherwise trip on every token.
# catches: cb_loop_step trips when max_repeats is 0
law cb_loop_zero_never_trips:
  for lh: Nat
  for ls: Nat
  for h: Nat
  {cb_loop_is_tripped(cb_loop_step(CbLoopArmed{lh, ls}, h, 0n)) == False{} : Bool}

def cb_loop_zero_never_trips(lh, ls, h):
  {==}

# promise: repeating the same hash up to a positive threshold trips the loop detector.
# harm: a detector that never transitions to CbLoopTripped fails to catch infinite loops.
# catches: cb_loop_step always stays CbLoopArmed and never trips
law cb_loop_reaches_trip:
  for +h: Nat
  for +p: Nat
  {cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h, p}, h, 1n+p)) == True{} : Bool}

def cb_loop_reaches_trip(h, p):
  %Equal.sym(Bool, Nat.is_eq(h, h), True{}, cb_eq_refl(h)) : {cb_loop_is_tripped(cb_loop_on_match(_, p, h, 1n+p)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(1n+p, 1n+p), True{}, L.nat_le_refl(1n+p)) : {cb_loop_is_tripped(cb_loop_pick(_, h, 1n+p)) == True{} : Bool}
  {==}

# promise: a differing hash resets the streak so it never trips immediately when max_repeats >= 2.
# harm: failing to reset the streak on a non-matching hash causes spurious repetition aborts.
# catches: cb_loop_on_match increments streak even when same is False
law cb_loop_diff_hash_resets:
  for +h1: Nat
  for +h2: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(Nat.is_ne(h1, h2), cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h1, s}, h2, 2n+m))) == False{} : Bool}

def cb_loop_diff_hash_resets.aux(
  +h1: Nat,
  +h2: Nat,
  +s: Nat,
  +m: Nat,
  b: Bool,
  eb: {b == Nat.is_eq(h1, h2) : Bool}
) -> {Bool.and(Nat.is_ne(h1, h2), cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h1, s}, h2, 2n+m))) == False{} : Bool}:
  match b:
    case True{}:
      %eb : {Bool.and(Bool.not(_), cb_loop_is_tripped(cb_loop_on_match(Nat.is_eq(h1, h2), s, h2, 2n+m))) == False{} : Bool}
      {==}
    case False{}:
      %eb : {Bool.and(Nat.is_ne(h1, h2), cb_loop_is_tripped(cb_loop_on_match(_, s, h2, 2n+m))) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_ne(h1, h2))

def cb_loop_diff_hash_resets(h1, h2, s, m):
  cb_loop_diff_hash_resets.aux(h1, h2, s, m, Nat.is_eq(h1, h2), {==})

# promise: cb_loop_step never trips before streak reaches max_repeats (1 + streak < max_repeats).
# harm: tripping earlier than max_repeats aborts or nudges normal non-looping text.
# catches: cb_loop_on_match_same trips immediately on 1 + streak > 0 ignoring max_repeats
law cb_loop_no_early_trip:
  for +h: Nat
  for +s: Nat
  for +m: Nat
  {Bool.and(Nat.is_lt(1n+s, m), cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h, s}, h, m))) == False{} : Bool}

def cb_loop_no_early_trip.nz(
  +h: Nat,
  +s: Nat,
  +mp: Nat,
  b: Bool,
  eb: {b == Nat.is_lt(1n+s, 1n+mp) : Bool}
) -> {Bool.and(Nat.is_lt(1n+s, 1n+mp), cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h, s}, h, 1n+mp))) == False{} : Bool}:
  match b:
    case False{}:
      %eb : {Bool.and(_, cb_loop_is_tripped(cb_loop_step(CbLoopArmed{h, s}, h, 1n+mp))) == False{} : Bool}
      {==}
    case True{}:
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(1n+s, 1n+mp), eb)
      +hnle = L.nat_lt_le_false(1n+s, 1n+mp, hlt)
      %Equal.sym(Bool, Nat.is_eq(h, h), True{}, cb_eq_refl(h)) : {Bool.and(Nat.is_lt(1n+s, 1n+mp), cb_loop_is_tripped(cb_loop_on_match(_, s, h, 1n+mp))) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_le(1n+mp, 1n+s), False{}, hnle) : {Bool.and(Nat.is_lt(1n+s, 1n+mp), cb_loop_is_tripped(cb_loop_pick(_, h, 1n+s))) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_lt(1n+s, 1n+mp))

def cb_loop_no_early_trip(h, s, m):
  match m:
    case 0n:
      {==}
    case 1n+mp:
      cb_loop_no_early_trip.nz(h, s, mp, Nat.is_lt(1n+s, 1n+mp), {==})

# promise: cb_loop_rearm returns any loop state to a non-tripped armed state.
# harm: leaving CbLoopTripped armed after a nudge would re-trip on the very next healthy token.
# catches: cb_loop_rearm returns its argument st unchanged when st is CbLoopTripped
law cb_loop_rearm_arms:
  for st: CbLoopState
  {cb_loop_is_tripped(cb_loop_rearm(st)) == False{} : Bool}

def cb_loop_rearm_arms(st):
  {==}

# promise: stepping a rearmed loop state with max_repeats >= 2 never trips regardless of prior state.
# harm: copying old last_hash or streak across a rearm would cause a spurious immediate re-trip on the next token.
# catches: cb_loop_rearm converts CbLoopTripped{h, s} to CbLoopArmed{h, s} instead of resetting to zero
law cb_loop_rearm_fresh:
  for st: CbLoopState
  for +h: Nat
  for +m: Nat
  {cb_loop_is_tripped(cb_loop_step(cb_loop_rearm(st), h, 2n+m)) == False{} : Bool}

def cb_loop_rearm_fresh(st, h, m):
  match h:
    case 0n:
      {==}
    case 1n+_:
      {==}

# --- Guard policy state machine laws ---

# promise: once the circuit breaker aborts, every later event keeps it aborted.
# harm: resuming from CbAborted on a later healthy check could continue a corrupted request.
# catches: cb_guard_step clears CbAborted back to CbWatching on CbEvHealthy
law cb_aborted_absorbing:
  for r: CbTripReason
  for ev: CbEvent
  for m: Nat
  {cb_is_aborted(cb_guard_step(CbAborted{r}, ev, m)) == True{} : Bool}

def cb_aborted_absorbing(r, ev, m):
  {==}

# promise: a NaN/Inf event always aborts immediately regardless of nudge budget.
# harm: trying a temperature nudge on a NaN/Inf logits row cannot recover numerical validity.
# catches: cb_guard_step enters CbNudgeActive on CbEvNanInf instead of CbAborted
law cb_nan_always_aborts:
  for st: CbGuardState
  for m: Nat
  {cb_is_aborted(cb_guard_step(st, CbEvNanInf{}, m)) == True{} : Bool}

def cb_nan_always_aborts(st, m):
  match st:
    case CbAborted{r}: {==}
    case CbWatching{n}: {==}
    case CbNudgeActive{n}: {==}

# promise: a hang event always aborts immediately regardless of nudge budget.
# harm: ignoring a stalled card counter prevents cleanly failing a hung request.
# catches: cb_guard_step keeps watching on CbEvHang instead of aborting
law cb_hang_always_aborts:
  for st: CbGuardState
  for m: Nat
  {cb_is_aborted(cb_guard_step(st, CbEvHang{}, m)) == True{} : Bool}

def cb_hang_always_aborts(st, m):
  match st:
    case CbAborted{r}: {==}
    case CbWatching{n}: {==}
    case CbNudgeActive{n}: {==}

# promise: nudges_used never exceeds max_nudges after a step from a state within budget.
# harm: unbounded recovery nudging would let an infinite repetition loop run forever.
# catches: cb_guard_step_live increments nudges without checking nudges < max_nudges
law cb_nudges_bounded:
  for +st: CbGuardState
  for +ev: CbEvent
  for +m: Nat
  {Bool.and(Nat.is_le(cb_nudges_used(st), m), Nat.is_lt(m, cb_nudges_used(cb_guard_step(st, ev, m)))) == False{} : Bool}

def cb_lt_zero_false(m: Nat) -> {Nat.is_lt(m, 0n) == False{} : Bool}:
  match m:
    case 0n: {==}
    case 1n+_: {==}

def cb_nudges_bounded.rep(+n: Nat, +m: Nat, b: Bool, +eb: {b == Nat.is_lt(n, m) : Bool}) -> {Nat.is_lt(m, cb_nudges_used(cb_rep_pick(Nat.is_lt(n, m), n))) == False{} : Bool}:
  match b:
    case False{}:
      %eb : {Nat.is_lt(m, cb_nudges_used(cb_rep_pick(_, n))) == False{} : Bool}
      cb_lt_zero_false(m)
    case True{}:
      hlt = Equal.sym(Bool, True{}, Nat.is_lt(n, m), eb)
      hle2 = G.g_nat_lt_succ_le(n, m, hlt)
      %eb : {Nat.is_lt(m, cb_nudges_used(cb_rep_pick(_, n))) == False{} : Bool}
      L.nat_le_lt_false(m, 1n+n, hle2)

def cb_nudges_bounded.live(+n: Nat, +ev: CbEvent, +m: Nat, hn: {Nat.is_le(n, m) == True{} : Bool}) -> {Nat.is_lt(m, cb_nudges_used(cb_guard_step_live(n, ev, m))) == False{} : Bool}:
  match ev:
    case CbEvHealthy{}:
      L.nat_le_lt_false(m, n, hn)
    case CbEvNanInf{}:
      cb_lt_zero_false(m)
    case CbEvHang{}:
      cb_lt_zero_false(m)
    case CbEvRepLoop{}:
      cb_nudges_bounded.rep(n, m, Nat.is_lt(n, m), {==})

def cb_nudges_bounded.st(
  +st: CbGuardState,
  +ev: CbEvent,
  +m: Nat,
  hle: {Nat.is_le(cb_nudges_used(st), m) == True{} : Bool}
) -> {Bool.and(Nat.is_le(cb_nudges_used(st), m), Nat.is_lt(m, cb_nudges_used(cb_guard_step(st, ev, m)))) == False{} : Bool}:
  match st:
    case CbAborted{r}:
      %Equal.sym(Bool, Nat.is_lt(m, 0n), False{}, cb_lt_zero_false(m)) : {Bool.and(Nat.is_le(0n, m), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_le(0n, m))
    case CbWatching{n}:
      %Equal.sym(Bool, Nat.is_lt(m, cb_nudges_used(cb_guard_step_live(n, ev, m))), False{}, cb_nudges_bounded.live(n, ev, m, hle)) : {Bool.and(Nat.is_le(n, m), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_le(n, m))
    case CbNudgeActive{n}:
      %Equal.sym(Bool, Nat.is_lt(m, cb_nudges_used(cb_guard_step_live(n, ev, m))), False{}, cb_nudges_bounded.live(n, ev, m, hle)) : {Bool.and(Nat.is_le(n, m), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_le(n, m))

def cb_nudges_bounded.aux(
  +st: CbGuardState,
  +ev: CbEvent,
  +m: Nat,
  b: Bool,
  eb: {b == Nat.is_le(cb_nudges_used(st), m) : Bool}
) -> {Bool.and(Nat.is_le(cb_nudges_used(st), m), Nat.is_lt(m, cb_nudges_used(cb_guard_step(st, ev, m)))) == False{} : Bool}:
  match b:
    case False{}:
      %eb : {Bool.and(_, Nat.is_lt(m, cb_nudges_used(cb_guard_step(st, ev, m)))) == False{} : Bool}
      {==}
    case True{}:
      cb_nudges_bounded.st(st, ev, m, Equal.sym(Bool, True{}, Nat.is_le(cb_nudges_used(st), m), eb))

def cb_nudges_bounded(st, ev, m):
  cb_nudges_bounded.aux(st, ev, m, Nat.is_le(cb_nudges_used(st), m), {==})

# promise: a repetition loop with remaining nudge budget enters CbNudgeActive and consumes one nudge.
# harm: ignoring the budget turns loops into premature aborts, and failing to charge nudges allows infinite nudging.
# catches: cb_rep_pick keeps nudges at 0 instead of incrementing 1 + nudges
law cb_rep_nudges_when_budget:
  for +n: Nat
  for +x: Nat
  {Bool.and(Bool.and(cb_is_nudge_active(cb_guard_step(CbWatching{n}, CbEvRepLoop{}, 1n+Nat.add(n, x))), Nat.is_eq(cb_nudges_used(cb_guard_step(CbWatching{n}, CbEvRepLoop{}, 1n+Nat.add(n, x))), 1n+n)), Bool.and(cb_is_nudge_active(cb_guard_step(CbNudgeActive{n}, CbEvRepLoop{}, 1n+Nat.add(n, x))), Nat.is_eq(cb_nudges_used(cb_guard_step(CbNudgeActive{n}, CbEvRepLoop{}, 1n+Nat.add(n, x))), 1n+n))) == True{} : Bool}

def cb_lt_add_succ(+n: Nat, +x: Nat) -> {Nat.is_lt(n, 1n+Nat.add(n, x)) == True{} : Bool}:
  match n:
    case 0n:
      {==}
    case 1n+np:
      cb_lt_add_succ(np, x)

def cb_rep_nudges_when_budget(n, x):
  +hlt = cb_lt_add_succ(n, x)
  +heq = cb_eq_refl(1n+n)
  +st = cb_rep_pick(Nat.is_lt(n, 1n+Nat.add(n, x)), n)
  %Equal.sym(Bool, Nat.is_lt(n, 1n+Nat.add(n, x)), True{}, hlt) : {Bool.and(Bool.and(cb_is_nudge_active(cb_rep_pick(_, n)), Nat.is_eq(cb_nudges_used(st), 1n+n)), Bool.and(cb_is_nudge_active(st), Nat.is_eq(cb_nudges_used(st), 1n+n))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(n, 1n+Nat.add(n, x)), True{}, hlt) : {Bool.and(Bool.and(True{}, Nat.is_eq(cb_nudges_used(cb_rep_pick(_, n)), 1n+n)), Bool.and(cb_is_nudge_active(st), Nat.is_eq(cb_nudges_used(st), 1n+n))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(n, 1n+Nat.add(n, x)), True{}, hlt) : {Bool.and(Bool.and(True{}, Nat.is_eq(1n+n, 1n+n)), Bool.and(cb_is_nudge_active(cb_rep_pick(_, n)), Nat.is_eq(cb_nudges_used(st), 1n+n))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(n, 1n+Nat.add(n, x)), True{}, hlt) : {Bool.and(Bool.and(True{}, Nat.is_eq(1n+n, 1n+n)), Bool.and(True{}, Nat.is_eq(cb_nudges_used(cb_rep_pick(_, n)), 1n+n))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(1n+n, 1n+n), True{}, heq) : {Bool.and(Bool.and(True{}, _), Bool.and(True{}, Nat.is_eq(1n+n, 1n+n))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(1n+n, 1n+n), True{}, heq) : {Bool.and(True{}, Bool.and(True{}, _)) == True{} : Bool}
  {==}

# promise: a healthy observation from a live guard state never aborts the request.
# harm: aborting on healthy tokens would kill every generation on its first step.
# catches: cb_is_aborted returns constant True
law cb_healthy_never_aborts:
  for n: Nat
  for m: Nat
  {Bool.or(cb_is_aborted(cb_guard_step(CbWatching{n}, CbEvHealthy{}, m)), cb_is_aborted(cb_guard_step(CbNudgeActive{n}, CbEvHealthy{}, m))) == False{} : Bool}

def cb_healthy_never_aborts(n, m):
  {==}

# promise: CbNudgeActive stays distinct from CbAborted and is reported as nudge-active, not aborted.
# harm: treating CbNudgeActive as aborted would fail every request on its first loop instead of applying a recovery nudge.
# catches: cb_is_aborted returns True on CbNudgeActive
law cb_nudge_active_not_aborted:
  for n: Nat
  {Bool.and(cb_is_nudge_active(CbNudgeActive{n}), Bool.not(cb_is_aborted(CbNudgeActive{n}))) == True{} : Bool}

def cb_nudge_active_not_aborted(n):
  {==}

# promise: a repetition loop with exhausted nudge budget always aborts immediately.
# harm: continuing to watch or nudge past max_nudges lets an infinite repetition loop run forever.
# catches: cb_rep_pick returns CbWatching instead of CbAborted when budget is exhausted
law cb_rep_exhausted_aborts:
  for +m: Nat
  for +extra: Nat
  {Bool.and(cb_is_aborted(cb_guard_step(CbWatching{Nat.add(m, extra)}, CbEvRepLoop{}, m)), cb_is_aborted(cb_guard_step(CbNudgeActive{Nat.add(m, extra)}, CbEvRepLoop{}, m))) == True{} : Bool}

def cb_add_lt_false(+m: Nat, +extra: Nat) -> {Nat.is_lt(Nat.add(m, extra), m) == False{} : Bool}:
  match m:
    case 0n:
      cb_lt_zero_false(extra)
    case 1n+mp:
      cb_add_lt_false(mp, extra)

def cb_rep_exhausted_aborts(m, extra):
  h = cb_add_lt_false(m, extra)
  %Equal.sym(Bool, Nat.is_lt(Nat.add(m, extra), m), False{}, h) : {Bool.and(cb_is_aborted(cb_rep_pick(_, Nat.add(m, extra))), cb_is_aborted(cb_rep_pick(_, Nat.add(m, extra)))) == True{} : Bool}
  {==}

# promise: a healthy step from CbNudgeActive returns to non-nudge watching while preserving nudges_used.
# harm: staying stuck in CbNudgeActive or resetting nudges to 0 breaks subsequent recovery/abort budgets.
# catches: cb_guard_step_live resets nudges to 0 on CbEvHealthy
law cb_healthy_clears_nudge:
  for +n: Nat
  for +m: Nat
  {Bool.and(Bool.not(cb_is_nudge_active(cb_guard_step(CbNudgeActive{n}, CbEvHealthy{}, m))), Nat.is_eq(cb_nudges_used(cb_guard_step(CbNudgeActive{n}, CbEvHealthy{}, m)), n)) == True{} : Bool}

def cb_healthy_clears_nudge(n, m):
  cb_eq_refl(n)

# promise: every ring slot index stays strictly below a positive ring capacity.
# harm: an out-of-range slot would write snapshots past the end of the ring buffer.
# catches: cb_ring_slot returns seq without reducing modulo cap
law cb_ring_slot_lt_cap:
  for +seq: Nat
  for +cp: Nat
  {Nat.is_lt(cb_ring_slot(seq, 1n+cp), 1n+cp) == True{} : Bool}

def cb_ring_slot_lt_cap(seq, cp):
  L.nat_mod_lt(seq, cp)

# promise: sequential indices modulo cap map to their distinct remainder within a positive ring capacity.
# harm: collapsing cb_ring_slot to a constant (e.g. 0) would overwrite slot 0 on every snapshot.
# catches: cb_ring_slot returns constant 0
law cb_ring_slot_wraps:
  for +q: Nat
  for +r: Nat
  for +cp: Nat
  {Bool.and(Nat.is_lt(r, 1n+cp), Nat.is_ne(cb_ring_slot(Nat.add(Nat.mul(q, 1n+cp), r), 1n+cp), r)) == False{} : Bool}

def cb_ring_slot_wraps.aux(
  +q: Nat,
  +r: Nat,
  +cp: Nat,
  b: Bool,
  eb: {b == Nat.is_lt(r, 1n+cp) : Bool}
) -> {Bool.and(Nat.is_lt(r, 1n+cp), Nat.is_ne(cb_ring_slot(Nat.add(Nat.mul(q, 1n+cp), r), 1n+cp), r)) == False{} : Bool}:
  match b:
    case False{}:
      %eb : {Bool.and(_, Nat.is_ne(cb_ring_slot(Nat.add(Nat.mul(q, 1n+cp), r), 1n+cp), r)) == False{} : Bool}
      {==}
    case True{}:
      +hr = Equal.sym(Bool, True{}, Nat.is_lt(r, 1n+cp), eb)
      +hm = L.nat_mod_split(q, r, cp, hr)
      +hself = cb_eq_refl(r)
      %Equal.sym(Nat, cb_ring_slot(Nat.add(Nat.mul(q, 1n+cp), r), 1n+cp), r, hm) : {Bool.and(Nat.is_lt(r, 1n+cp), Bool.not(Nat.is_eq(_, r))) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(r, r), True{}, hself) : {Bool.and(Nat.is_lt(r, 1n+cp), Bool.not(_)) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_lt(r, 1n+cp))

def cb_ring_slot_wraps(q, r, cp):
  cb_ring_slot_wraps.aux(q, r, cp, Nat.is_lt(r, 1n+cp), {==})

# --- The threshold of a loop ---

# promise: a detector asked for no cycles never trips, whatever the period, the span and the state it is armed in.
# harm: --circuit-breaker-repeat 0 is how a user turns loop detection off; a trip would end replies they asked to keep.
# catches: cb_loop_need ignores cycles == 0 and returns the span
law cb_loop_need_off_never_trips:
  for lh: Nat
  for ls: Nat
  for h: Nat
  for +p: Nat
  for +s: Nat
  {cb_loop_is_tripped(cb_loop_step(CbLoopArmed{lh, ls}, h, cb_loop_need(p, 0n, s))) == False{} : Bool}
def cb_loop_need_off_never_trips(lh, ls, h, p, s):
  {==}

# promise: with cycles asked for, a loop trips only after it has repeated its period at least that many times.
# harm: a short repeated phrase (a table rule, a repeated line of code) would end a correct reply.
# catches: cb_loop_need returns cycles instead of cycles * period
law cb_loop_need_covers_cycles:
  for +p: Nat
  for +c: Nat
  for +s: Nat
  {Nat.is_le(Nat.mul(1n+c, p), cb_loop_need(p, 1n+c, s)) == True{} : Bool}
def cb_loop_need_covers_cycles(p, c, s):
  L.nat_max_ge_l(Nat.mul(1n+c, p), s)

# promise: with cycles asked for, a loop trips only after it has run at least the asked span of tokens.
# harm: a loop of a short period would trip after a handful of tokens, inside ordinary replies.
# catches: cb_loop_need drops the span and returns cycles * period
law cb_loop_need_covers_span:
  for +p: Nat
  for +c: Nat
  for +s: Nat
  {Nat.is_le(s, cb_loop_need(p, 1n+c, s)) == True{} : Bool}
def cb_loop_need_covers_span(p, c, s):
  L.nat_max_ge_r(Nat.mul(1n+c, p), s)

# promise: with cycles asked for, the threshold never exceeds the asked periods and span together, so a real loop still trips.
# harm: a threshold past both would let a reply loop on far longer than the user allowed.
# catches: cb_loop_need returns cycles * period + span + period
law cb_loop_need_bounded:
  for +p: Nat
  for +c: Nat
  for +s: Nat
  {Nat.is_le(cb_loop_need(p, 1n+c, s), Nat.add(Nat.mul(1n+c, p), s)) == True{} : Bool}
def cb_loop_need_bounded(p, c, s):
  +a = Nat.mul(1n+c, p)
  G.g_nat_max_le(a, s, Nat.add(a, s), L.nat_add_le_r(a, s), L.nat_add_le_l(a, s))

# --- What an answer of the NIC watchdog core means ---

# promise: an answer about a buffer a later step may have been writing leaves a watched request's guard as it was, whatever the answer found.
# harm: a NaN of a later step (or of a later request) would end, or nudge, the wrong request.
# catches: cb_scan_event_fresh ignores fresh and reports what the scan found
law cb_scan_stale_never_trips:
  for n: Nat
  for +b: Nat
  for m: Nat
  {cb_guard_step(CbWatching{n}, cb_scan_event(False{}, b), m) == CbWatching{n} : CbGuardState}
def cb_scan_stale_never_trips(n, b, m):
  {==}

# promise: an answer that found no non-finite element leaves a watched request's guard as it was.
# harm: a clean step would end or nudge the request.
# catches: cb_scan_event_bad returns CbEvHang (a fault, which ends the request) when nothing was found
law cb_scan_clean_never_trips:
  for n: Nat
  for +f: Bool
  for m: Nat
  {cb_guard_step(CbWatching{n}, cb_scan_event(f, 0n), m) == CbWatching{n} : CbGuardState}
def cb_scan_clean_never_trips(n, f, m):
  match f:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a fresh answer that found a non-finite element ends a watched request.
# harm: the watchdog core would see the NaN and the request would go on emitting tokens read from it.
# catches: cb_scan_event_bad returns CbEvHealthy whatever was found
law cb_scan_fresh_bad_aborts:
  for +n: Nat
  for +b: Nat
  for +m: Nat
  {cb_is_aborted(cb_guard_step(CbWatching{n}, cb_scan_event(True{}, 1n+b), m)) == True{} : Bool}
def cb_scan_fresh_bad_aborts(n, b, m):
  {==}

# --- Which decode loops a request may take ---

# promise: a breaker without nudges never takes a request off the pipelined greedy loop or speculative decoding.
# harm: --circuit-breaker alone would slow every reply down without saying so.
# catches: cb_fast_paths_kept returns False whatever the nudges
law cb_watch_only_keeps_fast_paths:
  {cb_fast_paths_kept(False{}) == True{} : Bool}
def cb_watch_only_keeps_fast_paths():
  {==}
