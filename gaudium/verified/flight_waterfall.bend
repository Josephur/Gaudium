import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# The launch waterfall of the flight recorder (`docs/flight-recorder.md`).
#
# Decisions verified here:
#   - the machine that frames a launch from one signal set's three counters (`fw_sm3_step`): it keeps
#     the launch's highest counts (`max_mme`, `max_tpc`, `max_edma`) and takes the first counter that
#     goes down as the start of the reset (the scheduler zeroes a set's counters one after another), so
#     a sample taken in the middle of the zeroing is not the launch's last progress. The host recorder
#     runs it (`synapse::waterfall::HostTracker`); the NIC core runs the same machine in C, checked
#     against this one through the scenario files (`nic::twin`);
#   - the cursor of the waterfall ring (`fw_wf_pending`, `fw_wf_oldest`, `fw_wf_drain_next`): a reader
#     never gets more frames than the ring holds, never misses one it still holds, and never moves
#     backwards or past the newest frame.

# ============================================================================
# 1. Types & Accessors
# ============================================================================

type FwSm3State is Data:
  FwSm3Idle{}
  FwSm3Active{max_mme: Nat, max_tpc: Nat, max_edma: Nat}
  FwSm3Resetting{peak_mme: Nat, peak_tpc: Nat, peak_edma: Nat}

type FwSm3Out is Data:
  FwSm3Out{next: FwSm3State, commit: Bool, peak_mme: Nat, peak_tpc: Nat, peak_edma: Nat, race: Bool}

def fw_sm3_is_idle(st: FwSm3State) -> Bool:
  match st:
    case FwSm3Idle{}: True{}
    case FwSm3Active{max_mme, max_tpc, max_edma}: False{}
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: False{}

def fw_sm3_is_resetting(st: FwSm3State) -> Bool:
  match st:
    case FwSm3Idle{}: False{}
    case FwSm3Active{max_mme, max_tpc, max_edma}: False{}
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: True{}

def fw_sm3_is_active(st: FwSm3State) -> Bool:
  match st:
    case FwSm3Idle{}: False{}
    case FwSm3Active{max_mme, max_tpc, max_edma}: True{}
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: False{}

def fw_state_mme(st: FwSm3State) -> Nat:
  match st:
    case FwSm3Idle{}: 0n
    case FwSm3Active{max_mme, max_tpc, max_edma}: max_mme
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: peak_mme

def fw_state_tpc(st: FwSm3State) -> Nat:
  match st:
    case FwSm3Idle{}: 0n
    case FwSm3Active{max_mme, max_tpc, max_edma}: max_tpc
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: peak_tpc

def fw_state_edma(st: FwSm3State) -> Nat:
  match st:
    case FwSm3Idle{}: 0n
    case FwSm3Active{max_mme, max_tpc, max_edma}: max_edma
    case FwSm3Resetting{peak_mme, peak_tpc, peak_edma}: peak_edma

def fw_out_next(out: FwSm3Out) -> FwSm3State:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      next

def fw_out_commit(out: FwSm3Out) -> Bool:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      commit

def fw_out_mme(out: FwSm3Out) -> Nat:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      peak_mme

def fw_out_tpc(out: FwSm3Out) -> Nat:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      peak_tpc

def fw_out_edma(out: FwSm3Out) -> Nat:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      peak_edma

def fw_out_race(out: FwSm3Out) -> Bool:
  match out:
    case FwSm3Out{next, commit, peak_mme, peak_tpc, peak_edma, race}:
      race

# ============================================================================
# 2. SM3 Peak-Hold & Reset-Race State Machine
# ============================================================================

def fw_all_zero(+mme: Nat, +tpc: Nat, +edma: Nat) -> Bool:
  Bool.and(Nat.is_eq(mme, 0n), Bool.and(Nat.is_eq(tpc, 0n), Nat.is_eq(edma, 0n)))

def fw_sm3_idle_pick(zero: Bool, +mme: Nat, +tpc: Nat, +edma: Nat) -> FwSm3Out:
  match zero:
    case True{}:
      FwSm3Out{FwSm3Idle{}, False{}, 0n, 0n, 0n, False{}}
    case False{}:
      FwSm3Out{FwSm3Active{mme, tpc, edma}, False{}, mme, tpc, edma, False{}}

def fw_sm3_active_drop(all_z: Bool, +pm: Nat, +pt: Nat, +pe: Nat) -> FwSm3Out:
  match all_z:
    case True{}:
      FwSm3Out{FwSm3Idle{}, True{}, pm, pt, pe, False{}}
    case False{}:
      # Partial zeroing caught: freeze peak counts until remaining counters drain to 0.
      FwSm3Out{FwSm3Resetting{pm, pt, pe}, False{}, pm, pt, pe, True{}}

def fw_sm3_active_step(
  dropped: Bool,
  +pm: Nat,
  +pt: Nat,
  +pe: Nat,
  +mme: Nat,
  +tpc: Nat,
  +edma: Nat
) -> FwSm3Out:
  match dropped:
    case True{}:
      fw_sm3_active_drop(fw_all_zero(mme, tpc, edma), pm, pt, pe)
    case False{}:
      +nm = Nat.max(pm, mme)
      +nt = Nat.max(pt, tpc)
      +ne = Nat.max(pe, edma)
      FwSm3Out{FwSm3Active{nm, nt, ne}, False{}, nm, nt, ne, False{}}

def fw_sm3_reset_step(all_z: Bool, +pm: Nat, +pt: Nat, +pe: Nat) -> FwSm3Out:
  match all_z:
    case True{}:
      FwSm3Out{FwSm3Idle{}, True{}, pm, pt, pe, True{}}
    case False{}:
      FwSm3Out{FwSm3Resetting{pm, pt, pe}, False{}, pm, pt, pe, True{}}

def fw_sm3_step_active(+pm: Nat, +pt: Nat, +pe: Nat, +mme: Nat, +tpc: Nat, +edma: Nat) -> FwSm3Out:
  +dropped = Bool.or(Nat.is_lt(mme, pm), Bool.or(Nat.is_lt(tpc, pt), Nat.is_lt(edma, pe)))
  fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma)

def fw_sm3_step_reset(+pm: Nat, +pt: Nat, +pe: Nat, +mme: Nat, +tpc: Nat, +edma: Nat) -> FwSm3Out:
  fw_sm3_reset_step(fw_all_zero(mme, tpc, edma), pm, pt, pe)

# Steps the SM3 per-signal-set tracker on one sample `(mme, tpc, edma)`.
def fw_sm3_step(st: FwSm3State, +mme: Nat, +tpc: Nat, +edma: Nat) -> FwSm3Out:
  match st:
    case FwSm3Idle{}:
      fw_sm3_idle_pick(fw_all_zero(mme, tpc, edma), mme, tpc, edma)
    case FwSm3Active{pm, pt, pe}:
      fw_sm3_step_active(pm, pt, pe, mme, tpc, edma)
    case FwSm3Resetting{pm, pt, pe}:
      fw_sm3_step_reset(pm, pt, pe, mme, tpc, edma)

# ============================================================================
# 3. Waterfall Ring Consumer Cursor
# ============================================================================

# Pending readable frames bounded by the ring capacity.
def fw_wf_pending(+write_seq: Nat, +read_seq: Nat, +cap: Nat) -> Nat:
  Nat.min(Nat.sub(write_seq, read_seq), cap)

# First sequence number still retained when `write_seq >= read_seq` (exclusive start of unread window).
def fw_wf_oldest(+write_seq: Nat, +read_seq: Nat, +cap: Nat) -> Nat:
  Nat.sub(write_seq, fw_wf_pending(write_seq, read_seq, cap))

def fw_wf_drain_pick(behind: Bool, +write_seq: Nat, +read_seq: Nat, +cap: Nat, +taken: Nat) -> Nat:
  match behind:
    case True{}:
      read_seq
    case False{}:
      +oldest = fw_wf_oldest(write_seq, read_seq, cap)
      Nat.min(Nat.add(oldest, taken), write_seq)

# Advances the waterfall reader cursor after draining up to `taken` pending frames.
def fw_wf_drain_next(+write_seq: Nat, +read_seq: Nat, +cap: Nat, +taken: Nat) -> Nat:
  fw_wf_drain_pick(Nat.is_le(write_seq, read_seq), write_seq, read_seq, cap, taken)

# ============================================================================
# 4. Helper Lemmas (erased before Rust codegen)
# ============================================================================

def fw_and_tt(a: Bool, b: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  G.g_bool_and_tt(a, b, ha, hb)

def fw_lt_zero(+m: Nat) -> {Nat.is_lt(0n, 1n+m) == True{} : Bool}:
  {==}

def fw_or_tt_l(b: Bool) -> {Bool.or(True{}, b) == True{} : Bool}:
  {==}

def fw_or_tt_r(a: Bool) -> {Bool.or(a, True{}) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

def fw_sub_le_self(+w: Nat, +a: Nat) -> {Nat.is_le(Nat.sub(w, a), w) == True{} : Bool}:
  match w a:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+wp 0n: L.nat_le_refl(1n+wp)
    case 1n+wp 1n+ap: L.nat_le_succ_r(Nat.sub(wp, ap), wp, fw_sub_le_self(wp, ap))

def fw_min_sub_diff(+w: Nat, +r: Nat, +cap: Nat, b1: Bool, eb1: {b1 == Nat.is_le(w, r) : Bool}) -> {Nat.is_le(Nat.sub(w, Nat.min(Nat.sub(w, r), cap)), w) == True{} : Bool}:
  fw_sub_le_self(w, Nat.min(Nat.sub(w, r), cap))

# ============================================================================
# 5. Laws
# ============================================================================

# promise: an active launch step never loses any tracked peak counter (mme, tpc, edma) in either its committed output or its next held state.
# harm: zeroing or shrinking tracked peaks in the held state loses launch totals when the launch later commits.
# catches: fw_sm3_active_drop stores FwSm3Resetting{0n, 0n, 0n} instead of preserving (pm, pt, pe)
law fw_sm3_active_peak_monotone:
  for +pm: Nat
  for +pt: Nat
  for +pe: Nat
  for +mme: Nat
  for +tpc: Nat
  for +edma: Nat
  {Bool.pick(Bool, fw_out_commit(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma)), Bool.and(Nat.is_le(pm, fw_out_mme(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma))), Bool.and(Nat.is_le(pt, fw_out_tpc(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma))), Nat.is_le(pe, fw_out_edma(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma))))), Bool.and(Nat.is_le(pm, fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma)))), Bool.and(Nat.is_le(pt, fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma)))), Nat.is_le(pe, fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, mme, tpc, edma))))))) == True{} : Bool}

def fw_sm3_active_peak_monotone.az(
  +pm: Nat, +pt: Nat, +pe: Nat,
  az: Bool
) -> {Bool.pick(Bool, fw_out_commit(fw_sm3_active_drop(az, pm, pt, pe)), Bool.and(Nat.is_le(pm, fw_out_mme(fw_sm3_active_drop(az, pm, pt, pe))), Bool.and(Nat.is_le(pt, fw_out_tpc(fw_sm3_active_drop(az, pm, pt, pe))), Nat.is_le(pe, fw_out_edma(fw_sm3_active_drop(az, pm, pt, pe))))), Bool.and(Nat.is_le(pm, fw_state_mme(fw_out_next(fw_sm3_active_drop(az, pm, pt, pe)))), Bool.and(Nat.is_le(pt, fw_state_tpc(fw_out_next(fw_sm3_active_drop(az, pm, pt, pe)))), Nat.is_le(pe, fw_state_edma(fw_out_next(fw_sm3_active_drop(az, pm, pt, pe))))))) == True{} : Bool}:
  match az:
    case True{}:
      fw_and_tt(Nat.is_le(pm, pm), Bool.and(Nat.is_le(pt, pt), Nat.is_le(pe, pe)), L.nat_le_refl(pm), fw_and_tt(Nat.is_le(pt, pt), Nat.is_le(pe, pe), L.nat_le_refl(pt), L.nat_le_refl(pe)))
    case False{}:
      fw_and_tt(Nat.is_le(pm, pm), Bool.and(Nat.is_le(pt, pt), Nat.is_le(pe, pe)), L.nat_le_refl(pm), fw_and_tt(Nat.is_le(pt, pt), Nat.is_le(pe, pe), L.nat_le_refl(pt), L.nat_le_refl(pe)))

def fw_sm3_active_peak_monotone.by_drop(
  +pm: Nat, +pt: Nat, +pe: Nat, +mme: Nat, +tpc: Nat, +edma: Nat,
  dropped: Bool
) -> {Bool.pick(Bool, fw_out_commit(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma)), Bool.and(Nat.is_le(pm, fw_out_mme(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma))), Bool.and(Nat.is_le(pt, fw_out_tpc(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma))), Nat.is_le(pe, fw_out_edma(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma))))), Bool.and(Nat.is_le(pm, fw_state_mme(fw_out_next(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma)))), Bool.and(Nat.is_le(pt, fw_state_tpc(fw_out_next(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma)))), Nat.is_le(pe, fw_state_edma(fw_out_next(fw_sm3_active_step(dropped, pm, pt, pe, mme, tpc, edma))))))) == True{} : Bool}:
  match dropped:
    case True{}:
      fw_sm3_active_peak_monotone.az(pm, pt, pe, fw_all_zero(mme, tpc, edma))
    case False{}:
      fw_and_tt(Nat.is_le(pm, Nat.max(pm, mme)), Bool.and(Nat.is_le(pt, Nat.max(pt, tpc)), Nat.is_le(pe, Nat.max(pe, edma))), L.nat_max_ge_l(pm, mme), fw_and_tt(Nat.is_le(pt, Nat.max(pt, tpc)), Nat.is_le(pe, Nat.max(pe, edma)), L.nat_max_ge_l(pt, tpc), L.nat_max_ge_l(pe, edma)))

def fw_sm3_active_peak_monotone(pm, pt, pe, mme, tpc, edma):
  +dr = Bool.or(Nat.is_lt(mme, pm), Bool.or(Nat.is_lt(tpc, pt), Nat.is_lt(edma, pe)))
  fw_sm3_active_peak_monotone.by_drop(pm, pt, pe, mme, tpc, edma, dr)

# promise: when an active SM3 set sees one counter drop to zero while another stays non-zero, it enters FwSm3Resetting without committing.
# harm: committing on a partly zeroed sample records truncated engine counts and misattributes reset delay as active time.
# catches: fw_sm3_active_drop emits commit True immediately without waiting in FwSm3Resetting
law fw_sm3_partial_zero_holds_reset:
  for +pmp: Nat
  for +pt: Nat
  for +pe: Nat
  for +tp: Nat
  for +edma: Nat
  {Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 1n+tp, edma))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 1n+tp, edma))), fw_out_race(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 1n+tp, edma)))) == True{} : Bool}

def fw_sm3_partial_zero_holds_reset(pmp, pt, pe, tp, edma):
  {==}

# promise: finishing scheduler zeroing from FwSm3Resetting emits the preserved peak unchanged and returns to idle.
# harm: losing frozen peak counts or staying stuck in reset breaks all subsequent launches on that signal set.
# catches: fw_sm3_reset_step commits zeros instead of frozen (pm, pt, pe)
law fw_sm3_reset_emits_frozen_peak:
  for +pm: Nat
  for +pt: Nat
  for +pe: Nat
  {Bool.and(fw_out_commit(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n)), Bool.and(fw_sm3_is_idle(fw_out_next(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n))), Bool.and(Nat.is_eq(fw_out_mme(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n)), pm), Bool.and(Nat.is_eq(fw_out_tpc(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n)), pt), Nat.is_eq(fw_out_edma(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n)), pe))))) == True{} : Bool}

def fw_sm3_reset_emits_frozen_peak(pm, pt, pe):
  +hm = G.g_nat_eq_refl(pm)
  +ht = G.g_nat_eq_refl(pt)
  +he = G.g_nat_eq_refl(pe)
  fw_and_tt(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(pm, pm), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe)))), {==}, fw_and_tt(True{}, Bool.and(Nat.is_eq(pm, pm), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe))), {==}, fw_and_tt(Nat.is_eq(pm, pm), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe)), hm, fw_and_tt(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe), ht, he))))

# promise: an idle SM3 set stays idle with zero commit and zero state peaks on all-zero counts and enters FwSm3Active holding all three sample counts on any non-zero MME, TPC, or EDMA sample without committing.
# harm: transitioning to resetting, zeroing held peaks, or mixing sample fields corrupts launch start counts.
# catches: fw_sm3_idle_pick stores Nat.max(mme, tpc) in held max_mme on non-zero starts
law fw_sm3_idle_transitions:
  for +mp: Nat
  for +tp: Nat
  for +ep: Nat
  for +t: Nat
  for +e: Nat
  {Bool.and(fw_sm3_is_idle(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n))), Bool.and(Bool.not(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n)))), Bool.and(Bool.not(fw_sm3_is_active(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n)))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n))), 0n), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n))), 0n), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 0n))), 0n), Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_step(FwSm3Idle{}, 1n+mp, t, e))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Idle{}, 1n+mp, t, e))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Idle{}, 1n+mp, t, e))), 1n+mp), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Idle{}, 1n+mp, t, e))), t), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Idle{}, 1n+mp, t, e))), e), Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 1n+tp, e))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Idle{}, 0n, 1n+tp, e))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 1n+tp, e))), 0n), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 1n+tp, e))), 1n+tp), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 1n+tp, e))), e), Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 1n+ep))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 1n+ep))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 1n+ep))), 0n), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 1n+ep))), 0n), Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Idle{}, 0n, 0n, 1n+ep))), 1n+ep)))))))))))))))))))))) == True{} : Bool}

def fw_and4_tt(a: Bool, +b: Bool, +c: Bool, +d: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}, hc: {c == True{} : Bool}, hd: {d == True{} : Bool}) -> {Bool.and(a, Bool.and(b, Bool.and(c, d))) == True{} : Bool}:
  fw_and_tt(a, Bool.and(b, Bool.and(c, d)), ha, fw_and_tt(b, Bool.and(c, d), hb, fw_and_tt(c, d, hc, hd)))

def fw_sm3_idle_transitions(mp, tp, ep, t, e):
  +h_e_tail = fw_and_tt(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep)), {==}, fw_and_tt(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep), {==}, G.g_nat_eq_refl(ep)))
  +h_e = fw_and4_tt(True{}, True{}, Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep)), {==}, {==}, {==}, h_e_tail)
  +h_t = fw_and4_tt(True{}, True{}, Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep))))))), {==}, {==}, {==}, fw_and_tt(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep)))))), G.g_nat_eq_refl(tp), fw_and_tt(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep))))), G.g_nat_eq_refl(e), h_e)))
  +h_m = fw_and4_tt(True{}, True{}, Nat.is_eq(mp, mp), Bool.and(Nat.is_eq(t, t), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep)))))))))))), {==}, {==}, G.g_nat_eq_refl(mp), fw_and_tt(Nat.is_eq(t, t), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep))))))))))), G.g_nat_eq_refl(t), fw_and_tt(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep)))))))))), G.g_nat_eq_refl(e), h_t)))
  fw_and4_tt(True{}, True{}, True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(mp, mp), Bool.and(Nat.is_eq(t, t), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep))))))))))))))))))), {==}, {==}, {==}, fw_and4_tt(True{}, True{}, True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(mp, mp), Bool.and(Nat.is_eq(t, t), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(tp, tp), Bool.and(Nat.is_eq(e, e), Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(0n, 0n), Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(ep, ep))))))))))))))), {==}, {==}, {==}, h_m))

def fw_lt_add_r_f(+a: Nat, +b: Nat) -> {Nat.is_lt(Nat.add(a, b), a) == False{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+ap 0n: fw_lt_add_r_f(ap, 0n)
    case 1n+ap 1n+bp: fw_lt_add_r_f(ap, 1n+bp)

def fw_max_add_r(+a: Nat, +b: Nat) -> {Nat.max(a, Nat.add(a, b)) == Nat.add(a, b) : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+ap 0n:
      +rec = fw_max_add_r(ap, 0n)
      %Equal.sym(Nat, Nat.max(ap, Nat.add(ap, 0n)), Nat.add(ap, 0n), rec) : {1n+_ == 1n+Nat.add(ap, 0n) : Nat}
      {==}
    case 1n+ap 1n+bp:
      +rec = fw_max_add_r(ap, 1n+bp)
      %Equal.sym(Nat, Nat.max(ap, Nat.add(ap, 1n+bp)), Nat.add(ap, 1n+bp), rec) : {1n+_ == 1n+Nat.add(ap, 1n+bp) : Nat}
      {==}

def fw_lt_add_eq_drop(
  +a: Nat, +b: Nat,
  h: {Nat.is_lt(Nat.add(a, b), a) == False{} : Bool}
) -> {Nat.is_lt(Nat.add(a, b), a) == False{} : Bool}:
  h

def fw_or_ff_3(a: Bool, b: Bool, c: Bool, ha: {a == False{} : Bool}, hb: {b == False{} : Bool}, hc: {c == False{} : Bool}) -> {Bool.or(a, Bool.or(b, c)) == False{} : Bool}:
  %Equal.sym(Bool, a, False{}, ha) : {Bool.or(_, Bool.or(b, c)) == False{} : Bool}
  %Equal.sym(Bool, b, False{}, hb) : {Bool.or(False{}, Bool.or(_, c)) == False{} : Bool}
  %Equal.sym(Bool, c, False{}, hc) : {Bool.or(False{}, Bool.or(False{}, _)) == False{} : Bool}
  {==}

# promise: while FwSm3Resetting still observes any non-zero MME, TPC, or EDMA counter, it stays resetting without committing or flagging clean completion.
# harm: emitting before all counters reach 0 splits one reset into phantom launches or drops the true peak.
# catches: fw_sm3_reset_step returns FwSm3Idle on non-zero partial reset counts
law fw_sm3_reset_waits_for_zero:
  for +pm: Nat
  for +pt: Nat
  for +pe: Nat
  for +mp: Nat
  for +tp: Nat
  for +ep: Nat
  {Bool.and(Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 1n+mp, 0n, 0n))), Bool.not(fw_out_commit(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 1n+mp, 0n, 0n)))), Bool.and(Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 1n+tp, 0n))), Bool.not(fw_out_commit(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 1n+tp, 0n)))), Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 1n+ep))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 1n+ep))), fw_out_race(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 1n+ep)))))) == True{} : Bool}

def fw_sm3_reset_waits_for_zero(pm, pt, pe, mp, tp, ep):
  {==}

# promise: a drop to zero on TPC or EDMA while another counter stays non-zero triggers FwSm3Resetting and preserves the state's held peaks without committing.
# harm: checking only MME drops or dropping state peaks lets partial TPC or EDMA reset zeroing corrupt committed launch totals.
# catches: fw_sm3_step_active checks only MME drop and omits tpc and edma comparisons
law fw_sm3_all_counters_trigger_reset:
  for +ptp: Nat
  for +pep: Nat
  {Bool.and(Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Active{0n, 1n+ptp, 0n}, 1n, 0n, 0n))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Active{0n, 1n+ptp, 0n}, 1n, 0n, 0n))), Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Active{0n, 1n+ptp, 0n}, 1n, 0n, 0n))), 1n+ptp))), Bool.and(fw_sm3_is_resetting(fw_out_next(fw_sm3_step(FwSm3Active{0n, 0n, 1n+pep}, 1n, 0n, 0n))), Bool.and(Bool.not(fw_out_commit(fw_sm3_step(FwSm3Active{0n, 0n, 1n+pep}, 1n, 0n, 0n))), Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Active{0n, 0n, 1n+pep}, 1n, 0n, 0n))), 1n+pep)))) == True{} : Bool}

def fw_sm3_all_counters_trigger_reset(ptp, pep):
  +ht = G.g_nat_eq_refl(ptp)
  +he = G.g_nat_eq_refl(pep)
  fw_and_tt(Bool.and(True{}, Bool.and(True{}, Nat.is_eq(ptp, ptp))), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(pep, pep))), fw_and_tt(True{}, Bool.and(True{}, Nat.is_eq(ptp, ptp)), {==}, fw_and_tt(True{}, Nat.is_eq(ptp, ptp), {==}, ht)), fw_and_tt(True{}, Bool.and(True{}, Nat.is_eq(pep, pep)), {==}, fw_and_tt(True{}, Nat.is_eq(pep, pep), {==}, he)))

# promise: non-decreasing counts on an active SM3 set stay FwSm3Active and advance its held state peaks (mme, tpc, edma) to the new totals without committing.
# harm: keeping stale held peaks inside FwSm3Active under-reports peak counts when the launch completes.
# catches: fw_sm3_active_step keeps FwSm3Active{pm, pt, pe} unchanged as next state while returning the new max
law fw_sm3_active_tracks_max:
  for +pm: Nat
  for +pt: Nat
  for +pe: Nat
  for +dm: Nat
  for +dt: Nat
  for +de: Nat
  {Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pm, dm)), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pt, dt)), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_step(FwSm3Active{pm, pt, pe}, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pe, de)), Bool.not(fw_out_commit(fw_sm3_step(FwSm3Active{pm, pt, pe}, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))))))) == True{} : Bool}

def fw_sm3_active_tracks_max.inner(
  +pm: Nat, +pt: Nat, +pe: Nat, +dm: Nat, +dt: Nat, +de: Nat,
  hdr: Bool,
  edr: {hdr == Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))) : Bool}
) -> {Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_active_step(Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_active_step(Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pm, dm)), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_active_step(Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pt, dt)), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_active_step(Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pe, de)), Bool.not(fw_out_commit(fw_sm3_active_step(Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))))))) == True{} : Bool}:
  +hf = fw_or_ff_3(Nat.is_lt(Nat.add(pm, dm), pm), Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe), fw_lt_add_r_f(pm, dm), fw_lt_add_r_f(pt, dt), fw_lt_add_r_f(pe, de))
  %Equal.sym(Bool, Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe))), False{}, hf) : {Bool.and(fw_sm3_is_active(fw_out_next(fw_sm3_active_step(_, pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Bool.and(Nat.is_eq(fw_state_mme(fw_out_next(fw_sm3_active_step(_, pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pm, dm)), Bool.and(Nat.is_eq(fw_state_tpc(fw_out_next(fw_sm3_active_step(_, pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pt, dt)), Bool.and(Nat.is_eq(fw_state_edma(fw_out_next(fw_sm3_active_step(_, pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))), Nat.add(pe, de)), Bool.not(fw_out_commit(fw_sm3_active_step(_, pm, pt, pe, Nat.add(pm, dm), Nat.add(pt, dt), Nat.add(pe, de)))))))) == True{} : Bool}
  +em = fw_max_add_r(pm, dm)
  +et = fw_max_add_r(pt, dt)
  +ee = fw_max_add_r(pe, de)
  %Equal.sym(Nat, Nat.max(pm, Nat.add(pm, dm)), Nat.add(pm, dm), em) : {Bool.and(True{}, Bool.and(Nat.is_eq(_, Nat.add(pm, dm)), Bool.and(Nat.is_eq(Nat.max(pt, Nat.add(pt, dt)), Nat.add(pt, dt)), Bool.and(Nat.is_eq(Nat.max(pe, Nat.add(pe, de)), Nat.add(pe, de)), True{})))) == True{} : Bool}
  %Equal.sym(Nat, Nat.max(pt, Nat.add(pt, dt)), Nat.add(pt, dt), et) : {Bool.and(True{}, Bool.and(Nat.is_eq(Nat.add(pm, dm), Nat.add(pm, dm)), Bool.and(Nat.is_eq(_, Nat.add(pt, dt)), Bool.and(Nat.is_eq(Nat.max(pe, Nat.add(pe, de)), Nat.add(pe, de)), True{})))) == True{} : Bool}
  %Equal.sym(Nat, Nat.max(pe, Nat.add(pe, de)), Nat.add(pe, de), ee) : {Bool.and(True{}, Bool.and(Nat.is_eq(Nat.add(pm, dm), Nat.add(pm, dm)), Bool.and(Nat.is_eq(Nat.add(pt, dt), Nat.add(pt, dt)), Bool.and(Nat.is_eq(_, Nat.add(pe, de)), True{})))) == True{} : Bool}
  fw_and_tt(True{}, Bool.and(Nat.is_eq(Nat.add(pm, dm), Nat.add(pm, dm)), Bool.and(Nat.is_eq(Nat.add(pt, dt), Nat.add(pt, dt)), Bool.and(Nat.is_eq(Nat.add(pe, de), Nat.add(pe, de)), True{}))), {==}, fw_and_tt(Nat.is_eq(Nat.add(pm, dm), Nat.add(pm, dm)), Bool.and(Nat.is_eq(Nat.add(pt, dt), Nat.add(pt, dt)), Bool.and(Nat.is_eq(Nat.add(pe, de), Nat.add(pe, de)), True{})), G.g_nat_eq_refl(Nat.add(pm, dm)), fw_and_tt(Nat.is_eq(Nat.add(pt, dt), Nat.add(pt, dt)), Bool.and(Nat.is_eq(Nat.add(pe, de), Nat.add(pe, de)), True{}), G.g_nat_eq_refl(Nat.add(pt, dt)), fw_and_tt(Nat.is_eq(Nat.add(pe, de), Nat.add(pe, de)), True{}, G.g_nat_eq_refl(Nat.add(pe, de)), {==}))))

def fw_sm3_active_tracks_max(pm, pt, pe, dm, dt, de):
  +dr = Bool.or(Nat.is_lt(Nat.add(pm, dm), pm), Bool.or(Nat.is_lt(Nat.add(pt, dt), pt), Nat.is_lt(Nat.add(pe, de), pe)))
  fw_sm3_active_tracks_max.inner(pm, pt, pe, dm, dt, de, dr, {==})

# promise: completing scheduler zeroing from FwSm3Resetting flags race True on the committed frame.
# harm: omitting the race flag on reset completion hides scheduler zeroing races from waterfall diagnostics.
# catches: fw_sm3_reset_step commits with race False on completion
law fw_sm3_reset_completion_flags_race:
  for +pm: Nat
  for +pt: Nat
  for +pe: Nat
  {fw_out_race(fw_sm3_step(FwSm3Resetting{pm, pt, pe}, 0n, 0n, 0n)) == True{} : Bool}

def fw_sm3_reset_completion_flags_race(pm, pt, pe):
  {==}

# promise: simultaneous zeroing on all counters from an active SM3 set commits the preserved peak, returns to idle, and does not flag a reset race.
# harm: misclassifying a clean simultaneous zero as a race inflates race counts and leaks reset state.
# catches: fw_sm3_active_drop sets race True when all_z is True
law fw_sm3_active_clean_zero_commits:
  for +pmp: Nat
  for +pt: Nat
  for +pe: Nat
  {Bool.and(fw_out_commit(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n)), Bool.and(fw_sm3_is_idle(fw_out_next(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n))), Bool.and(Bool.not(fw_out_race(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n))), Bool.and(Nat.is_eq(fw_out_mme(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n)), 1n+pmp), Bool.and(Nat.is_eq(fw_out_tpc(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n)), pt), Nat.is_eq(fw_out_edma(fw_sm3_step(FwSm3Active{1n+pmp, pt, pe}, 0n, 0n, 0n)), pe)))))) == True{} : Bool}

def fw_sm3_active_clean_zero_commits(pmp, pt, pe):
  +hm = G.g_nat_eq_refl(pmp)
  +ht = G.g_nat_eq_refl(pt)
  +he = G.g_nat_eq_refl(pe)
  fw_and_tt(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(pmp, pmp), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe))))), {==}, fw_and_tt(True{}, Bool.and(True{}, Bool.and(Nat.is_eq(pmp, pmp), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe)))), {==}, fw_and_tt(True{}, Bool.and(Nat.is_eq(pmp, pmp), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe))), {==}, fw_and_tt(Nat.is_eq(pmp, pmp), Bool.and(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe)), hm, fw_and_tt(Nat.is_eq(pt, pt), Nat.is_eq(pe, pe), ht, he)))))

# promise: fw_wf_pending never exceeds ring capacity and stays within write_seq - read_seq.
# harm: draining more frames than capacity or behind read_seq reads uninitialized or overwritten slots.
# catches: fw_wf_pending returns Nat.sub(write_seq, read_seq) without capping at cap
law fw_wf_pending_bounded:
  for +w: Nat
  for +r: Nat
  for +cap: Nat
  {Bool.and(Nat.is_le(fw_wf_pending(w, r, cap), cap), Nat.is_le(fw_wf_pending(w, r, cap), Nat.sub(w, r))) == True{} : Bool}

def fw_wf_pending_bounded(w, r, cap):
  fw_and_tt(Nat.is_le(Nat.min(Nat.sub(w, r), cap), cap), Nat.is_le(Nat.min(Nat.sub(w, r), cap), Nat.sub(w, r)), L.nat_min_le_r(Nat.sub(w, r), cap), L.nat_min_le_l(Nat.sub(w, r), cap))

# promise: advancing the waterfall reader cursor never overtakes write_seq when read_seq <= write_seq.
# harm: advancing past write_seq skips future waterfall frames before they are produced.
# catches: fw_wf_drain_pick adds taken without clamping at write_seq
law fw_wf_drain_bounds:
  for +w: Nat
  for +r: Nat
  for +cap: Nat
  for +taken: Nat
  {Bool.and(Nat.is_le(r, w), Nat.is_gt(fw_wf_drain_next(w, r, cap, taken), w)) == False{} : Bool}

def fw_le_gt_f(+a: Nat, +b: Nat, le: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_gt(a, b) == False{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+ap 0n: L.bool_absurd({Nat.is_gt(1n+ap, 0n) == False{} : Bool}, le)
    case 1n+ap 1n+bp: fw_le_gt_f(ap, bp, le)

def fw_wf_drain_bounds.by_beh(
  +w: Nat, +r: Nat, +cap: Nat, +taken: Nat,
  hle: {Nat.is_le(r, w) == True{} : Bool},
  beh: Bool,
  eb: {beh == Nat.is_le(w, r) : Bool}
) -> {Bool.and(Nat.is_le(r, w), Nat.is_gt(fw_wf_drain_pick(Nat.is_le(w, r), w, r, cap, taken), w)) == False{} : Bool}:
  match beh:
    case True{}:
      +hg = fw_le_gt_f(r, w, hle)
      %eb : {Bool.and(Nat.is_le(r, w), Nat.is_gt(fw_wf_drain_pick(_, w, r, cap, taken), w)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_gt(r, w), False{}, hg) : {Bool.and(Nat.is_le(r, w), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_le(r, w))
    case False{}:
      +avail = fw_wf_pending(w, r, cap)
      +oldest = Nat.sub(w, avail)
      +next = Nat.min(Nat.add(oldest, taken), w)
      +hgf = fw_le_gt_f(next, w, L.nat_min_le_r(Nat.add(oldest, taken), w))
      %eb : {Bool.and(Nat.is_le(r, w), Nat.is_gt(fw_wf_drain_pick(_, w, r, cap, taken), w)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_gt(next, w), False{}, hgf) : {Bool.and(Nat.is_le(r, w), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_le(r, w))

def fw_wf_drain_bounds.aux(
  +w: Nat, +r: Nat, +cap: Nat, +taken: Nat,
  ble: Bool,
  ele: {ble == Nat.is_le(r, w) : Bool}
) -> {Bool.and(Nat.is_le(r, w), Nat.is_gt(fw_wf_drain_next(w, r, cap, taken), w)) == False{} : Bool}:
  match ble:
    case False{}:
      %ele : {Bool.and(_, Nat.is_gt(fw_wf_drain_next(w, r, cap, taken), w)) == False{} : Bool}
      {==}
    case True{}:
      +hle = Equal.sym(Bool, True{}, Nat.is_le(r, w), ele)
      fw_wf_drain_bounds.by_beh(w, r, cap, taken, hle, Nat.is_le(w, r), {==})

def fw_wf_drain_bounds(w, r, cap, taken):
  fw_wf_drain_bounds.aux(w, r, cap, taken, Nat.is_le(r, w), {==})

# promise: when unread frames exist in a positive-capacity ring, fw_wf_pending reports at least 1 frame.
# harm: returning 0 pending frames when unread entries exist would silence live waterfall streaming forever.
# catches: fw_wf_pending returns constant 0
law fw_wf_pending_nonempty:
  for +r: Nat
  for +x: Nat
  for +cp: Nat
  {Nat.is_gt(fw_wf_pending(1n+Nat.add(r, x), r, 1n+cp), 0n) == True{} : Bool}

def fw_add_sub_r_step(+r: Nat, +x: Nat) -> {Nat.sub(1n+Nat.add(r, x), r) == 1n+x : Nat}:
  match r:
    case 0n: {==}
    case 1n+rp: fw_add_sub_r_step(rp, x)

def fw_min_succ_gt0(+x: Nat, +cp: Nat) -> {Nat.is_gt(Nat.min(1n+x, 1n+cp), 0n) == True{} : Bool}:
  match x cp:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+_ 1n+_: {==}

def fw_wf_pending_nonempty(r, x, cp):
  +es = fw_add_sub_r_step(r, x)
  %Equal.sym(Nat, Nat.sub(1n+Nat.add(r, x), r), 1n+x, es) : {Nat.is_gt(Nat.min(_, 1n+cp), 0n) == True{} : Bool}
  fw_min_succ_gt0(x, cp)

# promise: draining at least one frame when write_seq > read_seq in a positive-capacity ring strictly advances the cursor.
# harm: failing to advance read_seq causes the server to stream duplicate waterfall frames forever.
# catches: fw_wf_drain_next returns read_seq unchanged
law fw_wf_drain_advances:
  for +r: Nat
  for +x: Nat
  for +cp: Nat
  for +tp: Nat
  {Nat.is_gt(fw_wf_drain_next(1n+Nat.add(r, x), r, 1n+cp, 1n+tp), r) == True{} : Bool}

def fw_succ_add_le_false(+r: Nat, +x: Nat) -> {Nat.is_le(1n+Nat.add(r, x), r) == False{} : Bool}:
  match r:
    case 0n: {==}
    case 1n+rp: fw_succ_add_le_false(rp, x)

def fw_min_sub_ge_r.step_r(+r: Nat, +a: Nat, +b: Nat, h: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.is_le(r, Nat.sub(Nat.add(r, a), b)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      +ez = L.nat_sub_zero_r(Nat.add(r, 0n))
      +e1 = L.nat_add_zero_r(r)
      %Equal.sym(Nat, Nat.sub(Nat.add(r, 0n), 0n), Nat.add(r, 0n), ez) : {Nat.is_le(r, _) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(r, 0n), r, e1) : {Nat.is_le(r, _) == True{} : Bool}
      L.nat_le_refl(r)
    case 0n 1n+bp:
      L.bool_absurd({Nat.is_le(r, Nat.sub(Nat.add(r, 0n), 1n+bp)) == True{} : Bool}, h)
    case 1n+ap 0n:
      +e1 = L.nat_sub_zero_r(Nat.add(r, 1n+ap))
      %Equal.sym(Nat, Nat.sub(Nat.add(r, 1n+ap), 0n), Nat.add(r, 1n+ap), e1) : {Nat.is_le(r, _) == True{} : Bool}
      L.nat_add_le_r(r, 1n+ap)
    case 1n+ap 1n+bp:
      +e_s = L.nat_add_succ_r(r, ap)
      %Equal.sym(Nat, Nat.add(r, 1n+ap), 1n+Nat.add(r, ap), e_s) : {Nat.is_le(r, Nat.sub(_, 1n+bp)) == True{} : Bool}
      fw_min_sub_ge_r.step_r(r, ap, bp, h)

def fw_min_sub_ge_r(+r: Nat, +x: Nat, +cp: Nat) -> {Nat.is_le(r, Nat.sub(1n+Nat.add(r, x), Nat.min(1n+x, 1n+cp))) == True{} : Bool}:
  match x cp:
    case 0n _:
      fw_min_sub_ge_r.step_r(r, 0n, 0n, {==})
    case 1n+xp 0n:
      fw_min_sub_ge_r.step_r(r, 1n+xp, 0n, {==})
    case 1n+xp 1n+cpp:
      fw_min_sub_ge_r.step_r(r, 1n+xp, 1n+Nat.min(xp, cpp), L.nat_min_le_l(1n+xp, 1n+cpp))

def fw_lt_min(+r: Nat, +a: Nat, +b: Nat, ha: {Nat.is_lt(r, a) == True{} : Bool}, hb: {Nat.is_lt(r, b) == True{} : Bool}) -> {Nat.is_lt(r, Nat.min(a, b)) == True{} : Bool}:
  match r a b:
    case 0n 0n _b: L.bool_absurd({Nat.is_lt(0n, Nat.min(0n, _b)) == True{} : Bool}, ha)
    case 0n 1n+ap 0n: L.bool_absurd({Nat.is_lt(0n, Nat.min(1n+ap, 0n)) == True{} : Bool}, hb)
    case 0n 1n+_ 1n+_: {==}
    case 1n+rp 0n _b: L.bool_absurd({Nat.is_lt(1n+rp, Nat.min(0n, _b)) == True{} : Bool}, ha)
    case 1n+rp 1n+ap 0n: L.bool_absurd({Nat.is_lt(1n+rp, Nat.min(1n+ap, 0n)) == True{} : Bool}, hb)
    case 1n+rp 1n+ap 1n+bp: fw_lt_min(rp, ap, bp, ha, hb)

def fw_gt_of_lt(+r: Nat, +a: Nat, h: {Nat.is_lt(r, a) == True{} : Bool}) -> {Nat.is_gt(a, r) == True{} : Bool}:
  match r a:
    case 0n 0n: L.bool_absurd({Nat.is_gt(0n, 0n) == True{} : Bool}, h)
    case 0n 1n+_: {==}
    case 1n+rp 0n: L.bool_absurd({Nat.is_gt(0n, 1n+rp) == True{} : Bool}, h)
    case 1n+rp 1n+ap: fw_gt_of_lt(rp, ap, h)

def fw_lt_add_succ(+a: Nat, +tp: Nat) -> {Nat.is_lt(a, Nat.add(a, 1n+tp)) == True{} : Bool}:
  match a:
    case 0n: {==}
    case 1n+ap: fw_lt_add_succ(ap, tp)

def fw_lt_succ_add_r(+r: Nat, +x: Nat) -> {Nat.is_lt(r, 1n+Nat.add(r, x)) == True{} : Bool}:
  match r:
    case 0n: {==}
    case 1n+rp: fw_lt_succ_add_r(rp, x)

def fw_wf_drain_advances(r, x, cp, tp):
  +w = {1n+Nat.add(r, x) : Nat}
  +hle_f = fw_succ_add_le_false(r, x)
  +es = fw_add_sub_r_step(r, x)
  +h_old = fw_min_sub_ge_r(r, x, cp)
  %Equal.sym(Bool, Nat.is_le(w, r), False{}, hle_f) : {Nat.is_gt(fw_wf_drain_pick(_, w, r, 1n+cp, 1n+tp), r) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(w, r), 1n+x, es) : {Nat.is_gt(Nat.min(Nat.add(Nat.sub(w, Nat.min(_, 1n+cp)), 1n+tp), w), r) == True{} : Bool}
  +h_gt1 = L.nat_le_lt_trans(r, Nat.sub(w, Nat.min(1n+x, 1n+cp)), Nat.add(Nat.sub(w, Nat.min(1n+x, 1n+cp)), 1n+tp), h_old, fw_lt_add_succ(Nat.sub(w, Nat.min(1n+x, 1n+cp)), tp))
  +h_gt2 = fw_lt_succ_add_r(r, x)
  fw_gt_of_lt(r, Nat.min(Nat.add(Nat.sub(w, Nat.min(1n+x, 1n+cp)), 1n+tp), w), fw_lt_min(r, Nat.add(Nat.sub(w, Nat.min(1n+x, 1n+cp)), 1n+tp), w, h_gt1, h_gt2))

# promise: when read_seq <= write_seq, draining taken frames advances no further than (write_seq - pending) + taken.
# harm: jumping past oldest + taken skips unconsumed waterfall frames before the consumer processes them.
# catches: fw_wf_drain_next returns write_seq directly ignoring taken
law fw_wf_drain_respects_taken:
  for +r: Nat
  for +x: Nat
  for +cap: Nat
  for +taken: Nat
  {Nat.is_le(fw_wf_drain_next(Nat.add(r, x), r, cap, taken), Nat.add(Nat.sub(Nat.add(r, x), fw_wf_pending(Nat.add(r, x), r, cap)), taken)) == True{} : Bool}

def fw_sub_zero_self(+r: Nat, +x: Nat) -> {Nat.sub(Nat.add(r, x), r) == x : Nat}:
  match r:
    case 0n: L.nat_sub_zero_r(x)
    case 1n+rp: fw_sub_zero_self(rp, x)

def fw_wf_drain_respects_taken.by_beh(
  +r: Nat, +x: Nat, +cap: Nat, +taken: Nat,
  beh: Bool,
  eb: {beh == Nat.is_le(Nat.add(r, x), r) : Bool}
) -> {Nat.is_le(fw_wf_drain_pick(Nat.is_le(Nat.add(r, x), r), Nat.add(r, x), r, cap, taken), Nat.add(Nat.sub(Nat.add(r, x), fw_wf_pending(Nat.add(r, x), r, cap)), taken)) == True{} : Bool}:
  match beh:
    case True{}:
      %eb : {Nat.is_le(fw_wf_drain_pick(_, Nat.add(r, x), r, cap, taken), Nat.add(Nat.sub(Nat.add(r, x), fw_wf_pending(Nat.add(r, x), r, cap)), taken)) == True{} : Bool}
      +ez = fw_sub_zero_self(r, x)
      +hmin = fw_min_sub_ge_r.step_r(r, x, Nat.min(x, cap), L.nat_min_le_l(x, cap))
      %Equal.sym(Nat, Nat.sub(Nat.add(r, x), r), x, ez) : {Nat.is_le(r, Nat.add(Nat.sub(Nat.add(r, x), Nat.min(_, cap)), taken)) == True{} : Bool}
      L.nat_le_trans(r, Nat.sub(Nat.add(r, x), Nat.min(x, cap)), Nat.add(Nat.sub(Nat.add(r, x), Nat.min(x, cap)), taken), hmin, L.nat_add_le_r(Nat.sub(Nat.add(r, x), Nat.min(x, cap)), taken))
    case False{}:
      %eb : {Nat.is_le(fw_wf_drain_pick(_, Nat.add(r, x), r, cap, taken), Nat.add(Nat.sub(Nat.add(r, x), fw_wf_pending(Nat.add(r, x), r, cap)), taken)) == True{} : Bool}
      +avail = fw_wf_pending(Nat.add(r, x), r, cap)
      +oldest = Nat.sub(Nat.add(r, x), avail)
      L.nat_min_le_l(Nat.add(oldest, taken), Nat.add(r, x))

def fw_wf_drain_respects_taken(r, x, cap, taken):
  fw_wf_drain_respects_taken.by_beh(r, x, cap, taken, Nat.is_le(Nat.add(r, x), r), {==})

# promise: advancing the waterfall reader cursor never moves read_seq backwards for any write_seq, cap, or taken.
# harm: decrementing read_seq when write_seq lags or wraps causes infinite replay of stale ring slots.
# catches: fw_wf_drain_next returns write_seq unconditionally when write_seq < read_seq
law fw_wf_drain_never_rewinds:
  for +w: Nat
  for +r: Nat
  for +cap: Nat
  for +taken: Nat
  {Nat.is_le(r, fw_wf_drain_next(w, r, cap, taken)) == True{} : Bool}

def fw_le_min(+a: Nat, +b: Nat, +c: Nat, hb: {Nat.is_le(a, b) == True{} : Bool}, hc: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.is_le(a, Nat.min(b, c)) == True{} : Bool}:
  match a b c:
    case 0n 0n _: {==}
    case 0n 1n+_ 0n: {==}
    case 0n 1n+_ 1n+_: {==}
    case 1n+ap 0n _c: L.bool_absurd({Nat.is_le(1n+ap, Nat.min(0n, _c)) == True{} : Bool}, hb)
    case 1n+ap 1n+bp 0n: L.bool_absurd({Nat.is_le(1n+ap, Nat.min(1n+bp, 0n)) == True{} : Bool}, hc)
    case 1n+ap 1n+bp 1n+cp: fw_le_min(ap, bp, cp, hb, hc)

def fw_le_of_not_le(+w: Nat, +r: Nat, hf: {Nat.is_le(w, r) == False{} : Bool}) -> {Nat.is_le(r, w) == True{} : Bool}:
  match w r:
    case 0n 0n: L.bool_absurd({Nat.is_le(0n, 0n) == True{} : Bool}, Equal.sym(Bool, True{}, False{}, hf))
    case 0n 1n+rp: L.bool_absurd({Nat.is_le(1n+rp, 0n) == True{} : Bool}, Equal.sym(Bool, True{}, False{}, hf))
    case 1n+wp 0n: L.nat_le_zero(1n+wp)
    case 1n+wp 1n+rp: fw_le_of_not_le(wp, rp, hf)

def fw_sub_succ_l(+a: Nat, +b: Nat, hb: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.sub(1n+a, b) == 1n+Nat.sub(a, b) : Nat}:
  match a b:
    case ap 0n:
      +e1 = L.nat_sub_zero_r(1n+ap)
      +e2 = L.nat_sub_zero_r(ap)
      %Equal.sym(Nat, Nat.sub(1n+ap, 0n), 1n+ap, e1) : {_ == 1n+Nat.sub(ap, 0n) : Nat}
      %Equal.sym(Nat, Nat.sub(ap, 0n), ap, e2) : {1n+ap == 1n+_ : Nat}
      {==}
    case 0n 1n+bp: L.bool_absurd({Nat.sub(1n, 1n+bp) == 1n+Nat.sub(0n, 1n+bp) : Nat}, hb)
    case 1n+ap 1n+bp: fw_sub_succ_l(ap, bp, hb)

def fw_sub_min_ge_l(+r: Nat, +w: Nat, +cap: Nat, hw: {Nat.is_le(r, w) == True{} : Bool}) -> {Nat.is_le(r, Nat.sub(w, Nat.min(Nat.sub(w, r), cap))) == True{} : Bool}:
  match r w:
    case 0n w2: L.nat_le_zero(Nat.sub(w2, Nat.min(Nat.sub(w2, 0n), cap)))
    case 1n+rp 0n: L.bool_absurd({Nat.is_le(1n+rp, Nat.sub(0n, Nat.min(Nat.sub(0n, 1n+rp), cap))) == True{} : Bool}, hw)
    case 1n+rp 1n+wp:
      +h = fw_sub_min_ge_l(rp, wp, cap, hw)
      +hle = L.nat_le_trans(Nat.min(Nat.sub(wp, rp), cap), Nat.sub(wp, rp), wp, L.nat_min_le_l(Nat.sub(wp, rp), cap), fw_sub_le_self(wp, rp))
      +es = fw_sub_succ_l(wp, Nat.min(Nat.sub(wp, rp), cap), hle)
      %Equal.sym(Nat, Nat.sub(1n+wp, Nat.min(Nat.sub(wp, rp), cap)), 1n+Nat.sub(wp, Nat.min(Nat.sub(wp, rp), cap)), es) : {Nat.is_le(1n+rp, _) == True{} : Bool}
      h

def fw_wf_drain_never_rewinds.by_beh(
  +w: Nat, +r: Nat, +cap: Nat, +taken: Nat,
  beh: Bool,
  +eb: {beh == Nat.is_le(w, r) : Bool}
) -> {Nat.is_le(r, fw_wf_drain_pick(Nat.is_le(w, r), w, r, cap, taken)) == True{} : Bool}:
  match beh:
    case True{}:
      %eb : {Nat.is_le(r, fw_wf_drain_pick(_, w, r, cap, taken)) == True{} : Bool}
      L.nat_le_refl(r)
    case False{}:
      %eb : {Nat.is_le(r, fw_wf_drain_pick(_, w, r, cap, taken)) == True{} : Bool}
      +hw = fw_le_of_not_le(w, r, Equal.sym(Bool, False{}, Nat.is_le(w, r), eb))
      +avail = fw_wf_pending(w, r, cap)
      +oldest = Nat.sub(w, avail)
      +ho = L.nat_le_trans(r, oldest, Nat.add(oldest, taken), fw_sub_min_ge_l(r, w, cap, hw), L.nat_add_le_r(oldest, taken))
      fw_le_min(r, Nat.add(oldest, taken), w, ho, hw)

def fw_wf_drain_never_rewinds(w, r, cap, taken):
  fw_wf_drain_never_rewinds.by_beh(w, r, cap, taken, Nat.is_le(w, r), {==})

# promise: fw_wf_pending covers at least min(write_seq - read_seq, cap) so available unread frames are never silently dropped.
# harm: under-reporting pending frames leaves unread ring entries stranded or dropped on drain.
# catches: fw_wf_pending caps at Nat.min(cap, 1n) instead of cap
law fw_wf_pending_covers_min:
  for +w: Nat
  for +r: Nat
  for +cap: Nat
  {Nat.is_le(Nat.min(Nat.sub(w, r), cap), fw_wf_pending(w, r, cap)) == True{} : Bool}

def fw_wf_pending_covers_min(w, r, cap):
  L.nat_le_refl(Nat.min(Nat.sub(w, r), cap))

# promise: when read_seq <= write_seq and taken covers at least fw_wf_pending frames, fw_wf_drain_next reaches write_seq.
# harm: advancing relative to a saturated read_seq after ring overflow leaves the cursor behind write_seq and re-streams duplicate frames.
# catches: fw_wf_drain_pick computes min(read_seq + taken, write_seq) instead of starting from oldest
law fw_wf_drain_catches_up:
  for +r: Nat
  for +x: Nat
  for +cap: Nat
  for +extra: Nat
  {Nat.is_le(Nat.add(r, x), fw_wf_drain_next(Nat.add(r, x), r, cap, Nat.add(fw_wf_pending(Nat.add(r, x), r, cap), extra))) == True{} : Bool}

def fw_sub_add_cancel_ge(+w: Nat, +a: Nat) -> {Nat.is_le(w, Nat.add(Nat.sub(w, a), a)) == True{} : Bool}:
  match w a:
    case 0n a2: L.nat_le_zero(Nat.add(Nat.sub(0n, a2), a2))
    case 1n+wp 0n:
      +e1 = L.nat_sub_zero_r(1n+wp)
      +e2 = L.nat_add_zero_r(Nat.sub(1n+wp, 0n))
      %Equal.sym(Nat, Nat.add(Nat.sub(1n+wp, 0n), 0n), Nat.sub(1n+wp, 0n), e2) : {Nat.is_le(1n+wp, _) == True{} : Bool}
      %Equal.sym(Nat, Nat.sub(1n+wp, 0n), 1n+wp, e1) : {Nat.is_le(1n+wp, _) == True{} : Bool}
      L.nat_le_refl(1n+wp)
    case 1n+wp 1n+ap:
      +e = L.nat_add_succ_r(Nat.sub(wp, ap), ap)
      %Equal.sym(Nat, Nat.add(Nat.sub(wp, ap), 1n+ap), 1n+Nat.add(Nat.sub(wp, ap), ap), e) : {Nat.is_le(1n+wp, _) == True{} : Bool}
      fw_sub_add_cancel_ge(wp, ap)

def fw_wf_drain_catches_up.by_beh(
  +r: Nat, +x: Nat, +cap: Nat, +extra: Nat,
  beh: Bool,
  +eb: {beh == Nat.is_le(Nat.add(r, x), r) : Bool}
) -> {Nat.is_le(Nat.add(r, x), fw_wf_drain_pick(Nat.is_le(Nat.add(r, x), r), Nat.add(r, x), r, cap, Nat.add(fw_wf_pending(Nat.add(r, x), r, cap), extra))) == True{} : Bool}:
  match beh:
    case True{}:
      +hw = Equal.sym(Bool, True{}, Nat.is_le(Nat.add(r, x), r), eb)
      %eb : {Nat.is_le(Nat.add(r, x), fw_wf_drain_pick(_, Nat.add(r, x), r, cap, Nat.add(fw_wf_pending(Nat.add(r, x), r, cap), extra))) == True{} : Bool}
      hw
    case False{}:
      %eb : {Nat.is_le(Nat.add(r, x), fw_wf_drain_pick(_, Nat.add(r, x), r, cap, Nat.add(fw_wf_pending(Nat.add(r, x), r, cap), extra))) == True{} : Bool}
      +w = Nat.add(r, x)
      +avail = fw_wf_pending(w, r, cap)
      +oldest = fw_wf_oldest(w, r, cap)
      +h1 = fw_sub_add_cancel_ge(w, avail)
      +e_assoc = L.nat_add_assoc(oldest, avail, extra)
      +h2 = L.nat_le_trans(w, Nat.add(oldest, avail), Nat.add(Nat.add(oldest, avail), extra), h1, L.nat_add_le_r(Nat.add(oldest, avail), extra))
      %e_assoc : {Nat.is_le(w, Nat.min(_, w)) == True{} : Bool}
      fw_le_min(w, Nat.add(Nat.add(oldest, avail), extra), w, h2, L.nat_le_refl(w))

def fw_wf_drain_catches_up(r, x, cap, extra):
  fw_wf_drain_catches_up.by_beh(r, x, cap, extra, Nat.is_le(Nat.add(r, x), r), {==})