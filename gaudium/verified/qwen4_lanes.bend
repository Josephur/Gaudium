# Gaudium Verified Core — Qwen4-MoE parallel lanes admission, PLE batch layout,
# MTP-gate slot sizing, queue-ahead safety, parity stepping, and lane HBM accounting.
#
# Everything here is verified with `bend --check-only` and Lean `--verdict` before Rust
# codegen erases all proof terms. Rust wrappers live in `gaudium/src/core/qwen4.rs`.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import qwen4.bend as Q4
import lanes.bend as LN
import tensor_bounds.bend as TB

# ============================================================================
# 1. Lane eligibility (`q4_lanes_ok`) and observation-dependency queue-ahead
# ============================================================================

# Whether a Qwen4-MoE load may run batched parallel lanes: lanes were requested,
# experts are either uncached or in a batch-capable cache (`ln_experts_batch`),
# calibration does not share state across lanes (`shared_calib_state == False{}`),
# and either no drafter is attached (`has_drafter == False{}`) or the attached drafter
# has batched Qwen4 step recipes (`drafter_batched == True{}`).
def q4_lanes_ok(
  lanes_asked: Bool,
  cached: Bool,
  cache_batches: Bool,
  has_drafter: Bool,
  drafter_batched: Bool,
  shared_calib_state: Bool
) -> Bool:
  Bool.and(
    lanes_asked,
    Bool.and(
      LN.ln_experts_batch(cached, cache_batches),
      Bool.and(
        Bool.or(Bool.not(has_drafter), drafter_batched),
        Bool.not(shared_calib_state)
      )
    )
  )

# How Qwen4-MoE lanes see a classified drafter (`lane_drafter`): whether one is attached, and
# whether it has batched Qwen4 step recipes. Only drafters classified `LdBatched` have them;
# DSpine has no Qwen4 step at all, and `LdOther` names drafters without batched steps.
def q4_drafter_has(d: LN.LaneDrafter) -> Bool:
  match d:
    case LN.LdNone{}:
      False{}
    case LN.LdDSpine{}:
      True{}
    case LN.LdBatched{}:
      True{}
    case LN.LdOther{}:
      True{}

def q4_drafter_batched(d: LN.LaneDrafter) -> Bool:
  match d:
    case LN.LdNone{}:
      False{}
    case LN.LdDSpine{}:
      False{}
    case LN.LdBatched{}:
      True{}
    case LN.LdOther{}:
      False{}

# Whether a Qwen4-MoE load may run parallel lanes, from its classified drafter: the decision the
# engine and the server make (`q4_lanes_ok` over the drafter's capabilities).
def q4_lanes_policy_ok(
  lanes_asked: Bool,
  cached: Bool,
  cache_batches: Bool,
  +d: LN.LaneDrafter,
  shared_calib_state: Bool
) -> Bool:
  q4_lanes_ok(lanes_asked, cached, cache_batches, q4_drafter_has(d), q4_drafter_batched(d), shared_calib_state)

# Whether queue-ahead pipelining without observing step outputs (`a_out`, `next_ids`, and
# any live MTP gate decision) is allowed: forbidden whenever the model has host-gathered PLE
# n-gram tables or an unpinned MTP gate decides the next step's width.
def q4_queue_ahead_ok(has_ple: Bool, has_live_gate: Bool) -> Bool:
  Bool.and(Bool.not(has_ple), Bool.not(has_live_gate))

# ============================================================================
# 2. Batched PLE staging layout and host `PleContext` advance bounds
# ============================================================================

# Accumulates packed PLE row counts across batched slots; refused (`None` in Rust) on `u64` overflow.
# rusty-bends: total
def q4_ple_prefix_add(+prefix: Nat, +rows: Nat) -> Nat:
  Nat.add(prefix, rows)

# Byte size of a concatenated BF16 `ple_emb` tensor `{ple_dim, rows}`.
# rusty-bends: total
def q4_ple_batch_bytes(rows: Nat, ple_dim: Nat) -> Nat:
  Nat.mul(rows, Nat.mul(ple_dim, 2n))

# Byte offset of a slot whose preceding slots packed `prefix_rows` rows in `{ple_dim, rows}` BF16.
# rusty-bends: total
def q4_ple_slot_off(prefix_rows: Nat, ple_dim: Nat) -> Nat:
  Nat.mul(prefix_rows, Nat.mul(ple_dim, 2n))

# Number of verified tokens the host `PleContext` advances for a slot with `slot_rows`
# verify tokens when device acceptance index `a_out` (`0`-based) is observed.
# rusty-bends: total
def q4_ple_advance(a_out: Nat, slot_rows: Nat) -> Nat:
  Nat.min(slot_rows, Nat.add(1n, a_out))

# ============================================================================
# 3. DFlash2 + MTP-gate per-slot step width & parity transitions
# ============================================================================

# Whether a candidate speculative row width `w` is present in the planner-supplied compiled step
# width list `planned`.
def q4_width_in_planned(+w: Nat, +planned: List<&2, Nat>) -> Bool:
  match planned:
    case Nil{}:
      False{}
    case Con{head, tail}:
      Bool.or(Nat.is_eq(w, head), q4_width_in_planned(w, tail))

# Verify row count (`T`) for one Qwen4 slot in a batched speculative step, composing
# `q4_mtp_gate_width` and `ln_lane_step_rows`, checked against the planner-supplied `planned`
# recipe width list, `max_slots`, and remaining context `lmax - cursor`, falling back to `1`
# near context end (or `0` when no context/slot remains).
def q4_gate_slot_rows(
  +agree: Bool,
  +narrow_k: Nat,
  +wide_k: Nat,
  +planned: List<&2, Nat>,
  +max_slots: Nat,
  +cursor: Nat,
  +lmax: Nat
) -> Nat:
  +chosen_k = Q4.q4_mtp_gate_width(agree, narrow_k, wide_k)
  +narrow_rows = Nat.add(1n, narrow_k)
  +cand = LN.ln_lane_step_rows(agree, narrow_rows, Nat.add(1n, chosen_k), max_slots, cursor, lmax)
  +rem = Nat.sub(lmax, cursor)
  +fits = Bool.and(q4_width_in_planned(cand, planned), Bool.and(Nat.is_le(cand, max_slots), Nat.is_le(cand, rem)))
  Bool.pick(Nat, fits, cand, Nat.min(1n, Nat.min(max_slots, rem)))

# Whether a pinned draft count `pin_k` (`pin_k + 1` verify rows) is admitted by the loaded
# multi-lane batch width plan `batch_widths`, walking `batch_widths` directly without delegating
# to `q4_width_in_planned`.
def q4_pin_k_admitted(+pin_k: Nat, +batch_widths: List<&2, Nat>) -> Bool:
  match batch_widths:
    case Nil{}:
      False{}
    case Con{head, tail}:
      Bool.or(Bool.and(Nat.is_gt(head, 0n), Nat.is_eq(pin_k, Nat.sub(head, 1n))), q4_pin_k_admitted(pin_k, tail))

# Recurrent-state parity (`0` <-> `1`) of a lane after a batched step: flips when the
# lane participated, stays unchanged when idle or draining.
def q4_lane_parity_step(participated: Bool, parity: Nat) -> Nat:
  match participated:
    case True{}:
      LN.ln_lane_parity_next(parity)
    case False{}:
      parity

# Sticky engine/lane drain poison transition: once a stream drain fails after an
# error, `poisoned` stays `True{}` until the device is destroyed.
def q4_drain_poison_next(poisoned: Bool, drain_ok: Bool) -> Bool:
  Bool.or(poisoned, Bool.not(drain_ok))

# ============================================================================
# 4. Qwen4 multi-lane HBM budget accounting
# ============================================================================

# Total per-lane HBM bytes replicated for each lane (`kv + state + drafter_kv`).
# rusty-bends: total
def q4_lane_per_lane_bytes(kv_bytes: Nat, state_bytes: Nat, drafter_kv_bytes: Nat) -> Nat:
  Nat.add(kv_bytes, Nat.add(state_bytes, drafter_kv_bytes))

# Total HBM bytes for the KV arena (`n_lanes * (target_kv + drafter_kv) + df_nofix_extra`).
# rusty-bends: total
def q4_lane_kv_arena(+n_lanes: Nat, +target_kv: Nat, +drafter_kv: Nat, +df_nofix_extra: Nat) -> Nat:
  Nat.add(Nat.mul(n_lanes, Nat.add(target_kv, drafter_kv)), df_nofix_extra)

# Total HBM bytes for the recurrent-state checkpoint arena (`n_lanes * per_lane_state`).
# rusty-bends: total
def q4_lane_state_arena(+n_lanes: Nat, +per_lane_state: Nat) -> Nat:
  Nat.mul(n_lanes, per_lane_state)

# Total shared HBM bytes across weights, scratch/activations, DFlash2 `df_nofix` extra, and
# lane/workspace overhead (`weights + scratch + df_nofix_extra + other`).
# rusty-bends: total
def q4_lane_shared_bytes(+weights: Nat, +scratch: Nat, +df_nofix_extra: Nat, +other: Nat) -> Nat:
  Nat.add(weights, Nat.add(scratch, Nat.add(df_nofix_extra, other)))

# Total HBM bytes required for `n_lanes` Qwen4 lanes and shared allocations.
# rusty-bends: total
def q4_lane_plan_total(+n_lanes: Nat, +per_lane_bytes: Nat, +shared_bytes: Nat) -> Nat:
  Nat.add(shared_bytes, Nat.mul(n_lanes, per_lane_bytes))

# Whether `n_lanes` fits within `usable` HBM bytes, evaluated without growth ops so large inputs
# cannot overflow.
def q4_lane_plan_fits(+n_lanes: Nat, +per_lane_bytes: Nat, +shared_bytes: Nat, +usable: Nat) -> Bool:
  Bool.and(
    Nat.is_le(shared_bytes, usable),
    Bool.or(
      Nat.is_eq(per_lane_bytes, 0n),
      Nat.is_le(n_lanes, Nat.div(Nat.sub(usable, shared_bytes), per_lane_bytes))
    )
  )

# Missing HBM bytes (`0n` when fitting) for `n_lanes`.
# rusty-bends: total
def q4_lane_plan_shortfall(+n_lanes: Nat, +per_lane_bytes: Nat, +shared_bytes: Nat, +usable: Nat) -> Nat:
  Nat.sub(Nat.add(shared_bytes, Nat.mul(n_lanes, per_lane_bytes)), usable)

# Whether a server may start with this model: the smallest device-memory plan a load of the
# configuration can come to fits `card_usable`, the most a load can ever be given (the card's
# whole user HBM, read without opening the card). `shared_min_bytes` holds only what every load
# plans (no lane buffers, the smallest workspace), so a refusal here is one every load would
# repeat; a start that passes can still be refused at load, with the exact figures.
def q4_launch_plan_fits(+n_lanes: Nat, +per_lane_bytes: Nat, +shared_min_bytes: Nat, +card_usable: Nat) -> Bool:
  q4_lane_plan_fits(n_lanes, per_lane_bytes, shared_min_bytes, card_usable)

# Total shared fixed batched IO bytes across `n_lanes`: `shared_bytes + n_lanes * per_lane_bytes`,
# where `shared_bytes` and `per_lane_bytes` sum the planner's aligned IO buffer specs.
# rusty-bends: total
def q4_lane_fixed_io_bytes(+n_lanes: Nat, +shared_bytes: Nat, +per_lane_bytes: Nat) -> Nat:
  Nat.add(shared_bytes, Nat.mul(n_lanes, per_lane_bytes))

# Total speculative step IO bytes across `n_lanes` lanes (`n_lanes * per_lane_bytes` when a
# drafter is active, or `0` when no drafter is attached).
# rusty-bends: total
def q4_lane_spec_io_bytes(+n_lanes: Nat, has_draft: Bool, +per_lane_bytes: Nat) -> Nat:
  match has_draft:
    case False{}:
      0n
    case True{}:
      Nat.mul(n_lanes, per_lane_bytes)

# ============================================================================
# 5. Proofs & Laws
# ============================================================================

def q4l_bool_and_true_r(a: Bool, ea: {a == True{} : Bool}) -> {Bool.and(a, True{}) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}:
      L.bool_absurd({Bool.and(False{}, True{}) == True{} : Bool}, ea)

def q4l_sub_zero_eq_zero(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.sub(a, b) == 0n : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.sub(1n+ap, 0n) == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      q4l_sub_zero_eq_zero(ap, bp, h)

def q4l_not_le_imp_add(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == False{} : Bool}) -> {Nat.is_le(a, Nat.add(b, Nat.sub(a, b))) == True{} : Bool}:
  +hlt = G.g_nat_not_le_imp_lt(a, b, h)
  +hle = L.nat_lt_imp_le(b, a, hlt)
  +eq = Equal.trans(Nat, Nat.add(b, Nat.sub(a, b)), Nat.add(Nat.sub(a, b), b), a, L.nat_add_comm(b, Nat.sub(a, b)), L.nat_sub_add_cancel(a, b, hle))
  L.nat_le_subst_r(a, a, Nat.add(b, Nat.sub(a, b)), Equal.sym(Nat, Nat.add(b, Nat.sub(a, b)), a, eq), L.nat_le_refl(a))

def q4l_pick_le(+b: Bool, +x: Nat, +y: Nat, +m: Nat, hx: {Nat.is_le(x, m) == True{} : Bool}, hy: {Nat.is_le(y, m) == True{} : Bool}) -> {Nat.is_le(Bool.pick(Nat, b, x, y), m) == True{} : Bool}:
  match b:
    case True{}:
      hx
    case False{}:
      hy

def q4l_pick_true_eq(T: Type, cond: Bool, ec: {cond == True{} : Bool}, x: T, y: T) -> {Bool.pick(T, cond, x, y) == x : T}:
  match cond:
    case True{}:
      {==}
    case False{}:
      L.bool_absurd({y == x : T}, ec)

def q4l_and_first(+a: Bool, +b: Bool, ha: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}:
      {==}
    case False{}:
      ha

def q4l_and_second(+a: Bool, +b: Bool, ha: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      ha
    case False{}:
      L.bool_absurd({b == True{} : Bool}, ha)

def q4l_gate_le_ms_aux(+cand: Nat, +ms: Nat, +rem: Nat, b1: Bool, b2: Bool, eb1: {b1 == Nat.is_le(cand, ms) : Bool}) -> {Nat.is_le(Bool.pick(Nat, Bool.and(b1, b2), cand, Nat.min(1n, Nat.min(ms, rem))), ms) == True{} : Bool}:
  match b1 b2:
    case True{} True{}:
      Equal.sym(Bool, True{}, Nat.is_le(cand, ms), eb1)
    case True{} False{}:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), ms, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_l(ms, rem))
    case False{} _:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), ms, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_l(ms, rem))

def q4l_gate_le_rem_aux(+cand: Nat, +ms: Nat, +rem: Nat, b1: Bool, b2: Bool, eb2: {b2 == Nat.is_le(cand, rem) : Bool}) -> {Nat.is_le(Bool.pick(Nat, Bool.and(b1, b2), cand, Nat.min(1n, Nat.min(ms, rem))), rem) == True{} : Bool}:
  match b1 b2:
    case True{} True{}:
      Equal.sym(Bool, True{}, Nat.is_le(cand, rem), eb2)
    case True{} False{}:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), rem, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_r(ms, rem))
    case False{} _:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), rem, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_r(ms, rem))

def q4l_sub_succ_cancel(+c: Nat) -> {Nat.sub(Nat.add(c, 1n), c) == 1n : Nat}:
  match c:
    case 0n: {==}
    case 1n+cp:
      q4l_sub_succ_cancel(cp)

def q4l_sub_add_cancel_r(+c: Nat, +x: Nat) -> {Nat.sub(Nat.add(c, x), c) == x : Nat}:
  match c:
    case 0n:
      L.nat_sub_zero_r(x)
    case 1n+cp:
      q4l_sub_add_cancel_r(cp, x)

def q4l_pick_same(b: Bool, +x: Nat) -> {Bool.pick(Nat, b, x, x) == x : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

def q4l_pick_cond_true(b1: Bool, b2: Bool, eb1: {b1 == True{} : Bool}, eb2: {b2 == True{} : Bool}, +x: Nat, +y: Nat) -> {Bool.pick(Nat, Bool.and(b1, b2), x, y) == x : Nat}:
  match b1 b2:
    case True{} True{}:
      {==}
    case True{} False{}:
      L.bool_absurd({Bool.pick(Nat, False{}, x, y) == x : Nat}, eb2)
    case False{} _:
      L.bool_absurd({Bool.pick(Nat, False{}, x, y) == x : Nat}, eb1)

def q4l_pick_cond_false_r(b1: Bool, b2: Bool, eb2: {b2 == False{} : Bool}, +x: Nat, +y: Nat) -> {Bool.pick(Nat, Bool.and(b1, b2), x, y) == y : Nat}:
  match b1 b2:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      L.bool_absurd_tf({Bool.pick(Nat, True{}, x, y) == y : Nat}, eb2)

def q4l_gate_near_end_aux(+cand: Nat, +msp: Nat, hge: {Nat.is_le(1n, cand) == True{} : Bool}) -> {Bool.pick(Nat, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n)), cand, 1n) == 1n : Nat}:
  match cand:
    case 0n:
      L.bool_absurd({Bool.pick(Nat, Bool.and(Nat.is_le(0n, 1n+msp), True{}), 0n, 1n) == 1n : Nat}, hge)
    case 1n:
      q4l_pick_same(Bool.and(Nat.is_le(1n, 1n+msp), True{}), 1n)
    case 1n+1n+cp:
      q4l_pick_cond_false_r(Nat.is_le(1n+1n+cp, 1n+msp), Nat.is_le(1n+1n+cp, 1n), {==}, 1n+1n+cp, 1n)

def q4l_gate_rem_pos_aux(+cand: Nat, +msp: Nat, +ep: Nat, b: Bool, eb: {b == Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep)) : Bool}, hge: {Nat.is_le(1n, cand) == True{} : Bool}) -> {Nat.is_le(1n, Bool.pick(Nat, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep)), cand, 1n)) == True{} : Bool}:
  match b:
    case True{}:
      %eb : {Nat.is_le(1n, Bool.pick(Nat, _, cand, 1n)) == True{} : Bool}
      hge
    case False{}:
      %eb : {Nat.is_le(1n, Bool.pick(Nat, _, cand, 1n)) == True{} : Bool}
      {==}

def q4l_step_rows_ge_one(go: Bool, in_ring: Bool, in_ctx: Bool, +nk: Nat, +wk: Nat) -> {Nat.is_le(1n, LN.ln_step_rows_of(go, in_ring, in_ctx, 1n+nk, 1n+wk)) == True{} : Bool}:
  match go in_ring in_ctx:
    case False{} _ _:
      L.nat_le_zero(nk)
    case True{} False{} _:
      L.nat_le_zero(nk)
    case True{} True{} False{}:
      L.nat_le_zero(nk)
    case True{} True{} True{}:
      L.nat_le_zero(wk)

def q4l_shortfall_covers_dec(+tot: Nat, +u: Nat, b: Bool, eb: {b == Nat.is_le(tot, u) : Bool}) -> {Nat.is_le(tot, Nat.add(u, Nat.sub(tot, u))) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_le_trans(tot, u, Nat.add(u, Nat.sub(tot, u)), Equal.sym(Bool, True{}, Nat.is_le(tot, u), eb), L.nat_add_le_r(u, Nat.sub(tot, u)))
    case False{}:
      q4l_not_le_imp_add(tot, u, Equal.sym(Bool, False{}, Nat.is_le(tot, u), eb))

def q4l_step_rows_le_max(go: Bool, in_ring: Bool, in_ctx: Bool, +nk: Nat, +wk: Nat) -> {Nat.is_le(LN.ln_step_rows_of(go, in_ring, in_ctx, 1n+nk, 1n+wk), Nat.max(1n+nk, 1n+wk)) == True{} : Bool}:
  match go in_ring in_ctx:
    case False{} _ _:
      L.nat_max_ge_l(1n+nk, 1n+wk)
    case True{} False{} _:
      L.nat_max_ge_l(1n+nk, 1n+wk)
    case True{} True{} False{}:
      L.nat_max_ge_l(1n+nk, 1n+wk)
    case True{} True{} True{}:
      L.nat_max_ge_r(1n+nk, 1n+wk)

def q4l_gate_cand_le_max(agree: Bool, +nk: Nat, +wk: Nat, +ms: Nat, +c: Nat, +lm: Nat) -> {Nat.is_le(LN.ln_lane_step_rows(agree, 1n+nk, 1n+Q4.q4_mtp_gate_width(agree, nk, wk), ms, c, lm), Nat.max(1n+nk, 1n+wk)) == True{} : Bool}:
  match agree:
    case True{}:
      q4l_step_rows_le_max(True{}, Nat.is_le(1n+wk, ms), Nat.is_le(Nat.add(c, 1n+wk), lm), nk, wk)
    case False{}:
      L.nat_max_ge_l(1n+nk, 1n+wk)

def q4l_le_add_cancel_l(+k: Nat, +a: Nat, +b: Nat) -> {Nat.is_le(Nat.add(k, a), Nat.add(k, b)) == Nat.is_le(a, b) : Bool}:
  match k:
    case 0n:
      {==}
    case 1n+kp:
      q4l_le_add_cancel_l(kp, a, b)

def q4l_le_div_dec(+q: Nat, +rem: Nat, +bp: Nat, b: Bool, eb: {Nat.is_le(q, Nat.div(rem, 1n+bp)) == b : Bool}) -> {b == Nat.is_le(Nat.mul(q, 1n+bp), rem) : Bool}:
  match b:
    case True{}:
      +hle = L.nat_le_trans(
        Nat.mul(q, 1n+bp),
        Nat.mul(Nat.div(rem, 1n+bp), 1n+bp),
        rem,
        L.nat_mul_le_mono_r(q, Nat.div(rem, 1n+bp), 1n+bp, eb),
        L.nat_align_down_le(rem, bp)
      )
      Equal.sym(Bool, Nat.is_le(Nat.mul(q, 1n+bp), rem), True{}, hle)
    case False{}:
      +hlt_q = G.g_nat_not_le_imp_lt(q, Nat.div(rem, 1n+bp), eb)
      +hle_succ = G.g_nat_lt_succ_le(Nat.div(rem, 1n+bp), q, hlt_q)
      +hle_mul = L.nat_mul_le_mono_r(1n+Nat.div(rem, 1n+bp), q, 1n+bp, hle_succ)
      +hlt_split = L.nat_split_lt(
        Nat.div(rem, 1n+bp),
        Nat.mod(rem, 1n+bp),
        1n+Nat.div(rem, 1n+bp),
        bp,
        L.nat_lt_succ_self(Nat.div(rem, 1n+bp)),
        L.nat_mod_lt(rem, bp)
      )
      +hlt_rem_succ = L.nat_lt_subst_l(
        Nat.add(Nat.mul(Nat.div(rem, 1n+bp), 1n+bp), Nat.mod(rem, 1n+bp)),
        rem,
        Nat.mul(1n+Nat.div(rem, 1n+bp), 1n+bp),
        L.nat_div_mod_r(rem, bp),
        hlt_split
      )
      +hlt_rem = L.nat_lt_le_trans(rem, Nat.mul(1n+Nat.div(rem, 1n+bp), 1n+bp), Nat.mul(q, 1n+bp), hlt_rem_succ, hle_mul)
      +hle_false = L.nat_lt_le_false(rem, Nat.mul(q, 1n+bp), hlt_rem)
      Equal.sym(Bool, Nat.is_le(Nat.mul(q, 1n+bp), rem), False{}, hle_false)

def q4l_le_div_eq(+q: Nat, +rem: Nat, +bp: Nat) -> {Nat.is_le(q, Nat.div(rem, 1n+bp)) == Nat.is_le(Nat.mul(q, 1n+bp), rem) : Bool}:
  q4l_le_div_dec(q, rem, bp, Nat.is_le(q, Nat.div(rem, 1n+bp)), {==})

def q4l_fit_true(+n: Nat, +lb: Nat, +sh: Nat, +u: Nat, esh: {Nat.is_le(sh, u) == True{} : Bool}) -> {Bool.or(Nat.is_eq(lb, 0n), Nat.is_le(n, Nat.div(Nat.sub(u, sh), lb))) == Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u) : Bool}:
  match lb:
    case 0n:
      %Equal.sym(Nat, Nat.mul(n, 0n), 0n, L.nat_mul_zero_r(n)) : {True{} == Nat.is_le(Nat.add(sh, _), u) : Bool}
      %Equal.sym(Nat, Nat.add(sh, 0n), sh, L.nat_add_zero_r(sh)) : {True{} == Nat.is_le(_, u) : Bool}
      Equal.sym(Bool, Nat.is_le(sh, u), True{}, esh)
    case 1n+bp:
      +rem = Nat.sub(u, sh)
      +eu1 = L.nat_sub_add_cancel(u, sh, esh)
      +eu2 = Equal.trans(Nat, Nat.add(sh, rem), Nat.add(rem, sh), u, L.nat_add_comm(sh, rem), eu1)
      %eu2 : {Nat.is_le(n, Nat.div(rem, 1n+bp)) == Nat.is_le(Nat.add(sh, Nat.mul(n, 1n+bp)), _) : Bool}
      %Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(n, 1n+bp)), Nat.add(sh, rem)), Nat.is_le(Nat.mul(n, 1n+bp), rem), q4l_le_add_cancel_l(sh, Nat.mul(n, 1n+bp), rem)) : {Nat.is_le(n, Nat.div(rem, 1n+bp)) == _ : Bool}
      q4l_le_div_eq(n, rem, bp)

def q4l_fit_dec(+n: Nat, +lb: Nat, +sh: Nat, +u: Nat, bsh: Bool, esh: {Nat.is_le(sh, u) == bsh : Bool}) -> {Bool.and(bsh, Bool.or(Nat.is_eq(lb, 0n), Nat.is_le(n, Nat.div(Nat.sub(u, sh), lb)))) == Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u) : Bool}:
  match bsh:
    case False{}:
      +hlt_sh = G.g_nat_not_le_imp_lt(sh, u, esh)
      +hlt_tot = L.nat_lt_le_trans(u, sh, Nat.add(sh, Nat.mul(n, lb)), hlt_sh, L.nat_add_le_r(sh, Nat.mul(n, lb)))
      +hle_false = L.nat_lt_le_false(u, Nat.add(sh, Nat.mul(n, lb)), hlt_tot)
      Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u), False{}, hle_false)
    case True{}:
      q4l_fit_true(n, lb, sh, u, esh)

def q4l_add_comm3_mid(+a: Nat, +b: Nat, +c: Nat) -> {Nat.add(a, Nat.add(b, c)) == Nat.add(b, Nat.add(a, c)) : Nat}:
  %L.nat_add_assoc(a, b, c) : {_ == Nat.add(b, Nat.add(a, c)) : Nat}
  %L.nat_add_comm(b, a) : {Nat.add(_, c) == Nat.add(b, Nat.add(a, c)) : Nat}
  L.nat_add_assoc(b, a, c)

def q4l_add4_inner(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))), L.nat_add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)), q4l_add_comm3_mid(b, c, d)) : {Nat.add(a, _) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))), L.nat_add_assoc(a, c, Nat.add(b, d)))

def q4l_mul_per_lane(+n: Nat, +tkv: Nat, +st: Nat, +dkv: Nat) -> {Nat.add(Nat.mul(n, Nat.add(tkv, dkv)), Nat.mul(n, st)) == Nat.mul(n, Nat.add(tkv, Nat.add(st, dkv))) : Nat}:
  %L.nat_mul_add_dist_l(n, Nat.add(tkv, dkv), st) : {_ == Nat.mul(n, Nat.add(tkv, Nat.add(st, dkv))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(tkv, dkv), st), Nat.add(tkv, Nat.add(dkv, st)), L.nat_add_assoc(tkv, dkv, st)) : {Nat.mul(n, _) == Nat.mul(n, Nat.add(tkv, Nat.add(st, dkv))) : Nat}
  %L.nat_add_comm(st, dkv) : {Nat.mul(n, Nat.add(tkv, _)) == Nat.mul(n, Nat.add(tkv, Nat.add(st, dkv))) : Nat}
  {==}

# --- Laws for `q4_lanes_ok` ---

# promise: Qwen4-MoE refuses lanes whenever experts sit behind an unbatched expert cache.
# harm: batched execution with an unbatched or host-spilled expert cache corrupts single-stream expert slot residency.
# catches: replacing LN.ln_experts_batch(cached, cache_batches) with True{} in q4_lanes_ok
law q4_lanes_refuses_unbatched_cache:
  for asked: Bool
  for hd: Bool
  for db: Bool
  for cal: Bool
  {q4_lanes_ok(asked, True{}, False{}, hd, db, cal) == False{} : Bool}

def q4_lanes_refuses_unbatched_cache(asked, hd, db, cal):
  match asked:
    case False{}: {==}
    case True{}: {==}

# promise: Qwen4-MoE refuses lanes whenever calibration shares state across lanes.
# harm: running batched steps with shared calibration state mixes multiple streams into per-tensor activation statistics.
# catches: omitting Bool.not(shared_calib_state) in q4_lanes_ok
law q4_lanes_refuses_shared_calib:
  for asked: Bool
  for c: Bool
  for b: Bool
  for hd: Bool
  for db: Bool
  {q4_lanes_ok(asked, c, b, hd, db, True{}) == False{} : Bool}

def q4_lanes_refuses_shared_calib(asked, c, b, hd, db):
  +eb = LN.ln_experts_batch(c, b)
  +dk = Bool.or(Bool.not(hd), db)
  +h1 = Equal.sym(Bool, Bool.and(dk, False{}), False{}, G.g_bool_and_false_r(dk))
  +h2 = Equal.sym(Bool, Bool.and(eb, False{}), False{}, G.g_bool_and_false_r(eb))
  %h1 : {Bool.and(asked, Bool.and(eb, _)) == False{} : Bool}
  %h2 : {Bool.and(asked, _) == False{} : Bool}
  G.g_bool_and_false_r(asked)

# promise: Qwen4-MoE refuses lanes whenever an attached drafter lacks batched Qwen4 step recipes.
# harm: dispatching batched steps for a drafter without batched recipes fails at recipe lookup or breaks token identity.
# catches: omitting the drafter_batched guard when has_drafter is True in q4_lanes_ok
law q4_lanes_refuses_unbatched_drafter:
  for asked: Bool
  for c: Bool
  for b: Bool
  for cal: Bool
  {q4_lanes_ok(asked, c, b, True{}, False{}, cal) == False{} : Bool}

def q4_lanes_refuses_unbatched_drafter(asked, c, b, cal):
  match asked:
    case False{}:
      {==}
    case True{}:
      +eb = LN.ln_experts_batch(c, b)
      G.g_bool_and_false_r(eb)

# promise: Qwen4-MoE allows requested plain K=0 parallel lanes when experts are uncached and calibration state is not shared.
# harm: spuriously refusing valid plain multi-lane loads disables parallel batching.
# catches: returning False unconditionally in q4_lanes_ok
law q4_lanes_allows_plain_uncached:
  for b: Bool
  for db: Bool
  {q4_lanes_ok(True{}, False{}, b, False{}, db, False{}) == True{} : Bool}

def q4_lanes_allows_plain_uncached(b, db):
  {==}

# promise: Qwen4-MoE allows requested parallel lanes with a batch-capable drafter when experts are uncached and calibration state is not shared.
# harm: spuriously refusing batched speculative lanes disables speculative multi-lane decoding.
# catches: replacing Bool.or(Bool.not(has_drafter), drafter_batched) with Bool.not(has_drafter) in q4_lanes_ok
law q4_lanes_allows_batched_uncached:
  for b: Bool
  {q4_lanes_ok(True{}, False{}, b, True{}, True{}, False{}) == True{} : Bool}

def q4_lanes_allows_batched_uncached(b):
  {==}

# promise: Qwen4-MoE refuses lanes when parallel lanes were not requested (`lanes_asked == False`).
# harm: enabling batched steps on a single-lane load wastes activation HBM and recipe compile time.
# catches: ignoring lanes_asked in q4_lanes_ok
law q4_lanes_refuses_unasked:
  for c: Bool
  for b: Bool
  for hd: Bool
  for db: Bool
  for cal: Bool
  {q4_lanes_ok(False{}, c, b, hd, db, cal) == False{} : Bool}

def q4_lanes_refuses_unasked(c, b, hd, db, cal):
  {==}

# --- Laws for `q4_lanes_policy_ok` (lane admission from the classified drafter) ---

# promise: Qwen4-MoE never runs parallel lanes with a drafter classified as having no batched steps (`LdOther`).
# harm: batched steps dispatched for a drafter without batched recipes fail at recipe lookup or break token identity.
# catches: q4_drafter_batched returns True{} for LdOther
law q4_policy_refuses_other_drafter:
  for asked: Bool
  for c: Bool
  for b: Bool
  for cal: Bool
  {q4_lanes_policy_ok(asked, c, b, LN.LdOther{}, cal) == False{} : Bool}

def q4_policy_refuses_other_drafter(asked, c, b, cal):
  match asked:
    case True{}:
      match c:
        case True{}:
          match b:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match b:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
    case False{}:
      match c:
        case True{}:
          match b:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
        case False{}:
          match b:
            case True{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}
            case False{}:
              match cal:
                case True{}:
                  {==}
                case False{}:
                  {==}

# promise: the drafter only ever narrows Qwen4 lane admission: a load the drafter-free checks refuse (lanes not asked, an expert cache without batched steps, shared calibration state) is never admitted, whatever drafter is attached.
# harm: lanes over a host-slot expert cache or shared calibration state corrupt other lanes' outputs.
# catches: q4_lanes_policy_ok returns True{} for LdBatched without consulting q4_lanes_ok
law q4_policy_within_base:
  for d: LN.LaneDrafter
  for +asked: Bool
  for +c: Bool
  for +b: Bool
  for +cal: Bool
  {Bool.and(q4_lanes_policy_ok(asked, c, b, d, cal), Bool.not(q4_lanes_ok(asked, c, b, False{}, False{}, cal))) == False{} : Bool}

def q4_policy_within_base(d, asked, c, b, cal):
  match d:
    case LN.LdNone{}:
      match asked:
        case True{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case LN.LdDSpine{}:
      match asked:
        case True{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case LN.LdBatched{}:
      match asked:
        case True{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
    case LN.LdOther{}:
      match asked:
        case True{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
        case False{}:
          match c:
            case True{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
            case False{}:
              match b:
                case True{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}
                case False{}:
                  match cal:
                    case True{}:
                      {==}
                    case False{}:
                      {==}

# promise: some Qwen4-MoE load asking for lanes with no drafter is admitted.
# harm: refusing every drafter-free lane load silently serves one stream.
# catches: q4_drafter_has returns True{} for LdNone
law q4_policy_runs_plain:
  {q4_lanes_policy_ok(True{}, False{}, False{}, LN.LdNone{}, False{}) == True{} : Bool}

def q4_policy_runs_plain():
  {==}

# promise: some Qwen4-MoE load asking for lanes with a batched drafter is admitted.
# harm: refusing every batched drafter disables speculative multi-lane decoding.
# catches: q4_drafter_batched returns False{} for LdBatched
law q4_policy_runs_batched_drafter:
  {q4_lanes_policy_ok(True{}, False{}, False{}, LN.LdBatched{}, False{}) == True{} : Bool}

def q4_policy_runs_batched_drafter():
  {==}

# --- Laws for `q4_queue_ahead_ok` ---

# promise: queue-ahead pipelining without observing step outputs is refused whenever host-gathered PLE is active.
# harm: launching the next step before host `PleContext` observes accepted tokens feeds wrong n-gram rows and breaks exactness.
# catches: ignoring has_ple in q4_queue_ahead_ok
law q4_queue_ahead_refuses_ple:
  for g: Bool
  {q4_queue_ahead_ok(True{}, g) == False{} : Bool}

def q4_queue_ahead_refuses_ple(g):
  {==}

# promise: queue-ahead pipelining without observing step outputs is refused whenever an unpinned MTP gate selects the next width.
# harm: launching the next step before spec_collect reads the in-flight MTP gate output selects the wrong step width from stale agreement state.
# catches: ignoring has_live_gate in q4_queue_ahead_ok
law q4_queue_ahead_refuses_live_gate:
  for p: Bool
  {q4_queue_ahead_ok(p, True{}) == False{} : Bool}

def q4_queue_ahead_refuses_live_gate(p):
  match p:
    case True{}: {==}
    case False{}: {==}

# promise: Qwen4's observation-dependency gate allows queue-ahead when neither host PLE nor a live unpinned MTP gate depends on the in-flight step.
# harm: refusing queue-ahead when neither host PLE nor a live MTP gate is active serializes independent async launches and degrades throughput.
# catches: returning False unconditionally in q4_queue_ahead_ok
law q4_queue_ahead_allows_when_self_contained:
  {q4_queue_ahead_ok(False{}, False{}) == True{} : Bool}

def q4_queue_ahead_allows_when_self_contained():
  {==}

# --- Laws for `q4_ple_batch_bytes` and `q4_ple_slot_off` ---

# promise: the packed `ple_emb` batch buffer holds at least `2 * rows * ple_dim` bytes for BF16 rows.
# harm: under-sizing the concatenated BF16 PLE staging buffer truncates rows or overflows staging memory.
# catches: omitting the 2-byte BF16 element factor in q4_ple_batch_bytes
law q4_ple_batch_bytes_covers_bf16:
  for +r: Nat
  for +d: Nat
  {Nat.is_le(Nat.mul(r, Nat.mul(d, 2n)), q4_ple_batch_bytes(r, d)) == True{} : Bool}

def q4_ple_batch_bytes_covers_bf16(r, d):
  L.nat_le_refl(Nat.mul(r, Nat.mul(d, 2n)))

# promise: the packed `ple_emb` batch buffer adds no phantom bytes beyond `2 * rows * ple_dim` for BF16 elements.
# harm: charging extra padding or 3-byte elements diverges from graph destination sizing and causes overflow or false batch refusal.
# catches: adding an extra byte or multiplying ple_dim by 3 instead of 2 in q4_ple_batch_bytes
law q4_ple_batch_bytes_within_bf16:
  for +r: Nat
  for +d: Nat
  {Nat.is_le(q4_ple_batch_bytes(r, d), Nat.mul(r, Nat.mul(d, 2n))) == True{} : Bool}

def q4_ple_batch_bytes_within_bf16(r, d):
  L.nat_le_refl(Nat.mul(r, Nat.mul(d, 2n)))

# promise: every slot's BF16 `ple_emb` slice starts after at least `2 * prefix_rows * ple_dim` bytes.
# harm: computing row offsets without the 2-byte BF16 width overwrites preceding slots' PLE embeddings.
# catches: omitting the 2-byte BF16 element factor in q4_ple_slot_off
law q4_ple_slot_off_covers_prefix:
  for +p: Nat
  for +d: Nat
  {Nat.is_le(Nat.mul(p, Nat.mul(d, 2n)), q4_ple_slot_off(p, d)) == True{} : Bool}

def q4_ple_slot_off_covers_prefix(p, d):
  L.nat_le_refl(Nat.mul(p, Nat.mul(d, 2n)))

# promise: every slot's BF16 `ple_emb` slice offset stays within `2 * prefix_rows * ple_dim` bytes.
# harm: adding extra bytes or 3-byte elements shifts every slot offset past its graph slice boundary.
# catches: adding an extra byte or multiplying ple_dim by 3 instead of 2 in q4_ple_slot_off
law q4_ple_slot_off_within_bf16:
  for +p: Nat
  for +d: Nat
  {Nat.is_le(q4_ple_slot_off(p, d), Nat.mul(p, Nat.mul(d, 2n))) == True{} : Bool}

def q4_ple_slot_off_within_bf16(p, d):
  L.nat_le_refl(Nat.mul(p, Nat.mul(d, 2n)))

# promise: any slot's slice `[slot_off(p), slot_off(p) + ts * 2 * ple_dim)` stays inside the packed `q4_ple_batch_bytes(q4_ple_prefix_add(p, ts), ple_dim)` BF16 batch buffer.
# harm: under-accumulating prefix rows or under-sizing the concatenated BF16 buffer lets later slots overwrite adjacent IO slices or overflow the graph tensor.
# catches: replacing Nat.add with Nat.max in q4_ple_prefix_add
law q4_ple_slot_within_batch:
  for +p: Nat
  for +ts: Nat
  for +d: Nat
  {Nat.is_le(Nat.add(q4_ple_slot_off(p, d), q4_ple_batch_bytes(ts, d)), q4_ple_batch_bytes(q4_ple_prefix_add(p, ts), d)) == True{} : Bool}

def q4_ple_slot_within_batch(p, ts, d):
  +rb = Nat.mul(d, 2n)
  +sum = Nat.add(Nat.mul(p, rb), Nat.mul(ts, rb))
  L.nat_le_subst_r(sum, sum, Nat.mul(Nat.add(p, ts), rb), Equal.sym(Nat, Nat.mul(Nat.add(p, ts), rb), sum, L.nat_mul_add_dist_r(p, ts, rb)), L.nat_le_refl(sum))

# promise: consecutive slots in the packed `ple_emb` buffer are byte-disjoint when placed at `q4_ple_slot_off(q4_ple_prefix_add(p, ts), ple_dim)`.
# harm: stalling prefix accumulation or ignoring prefix_rows causes later slots to overwrite an earlier slot's n-gram embeddings and corrupt token identity.
# catches: returning prefix unchanged in q4_ple_prefix_add or ignoring prefix_rows in q4_ple_slot_off
law q4_ple_slots_disjoint:
  for +p: Nat
  for +ts: Nat
  for +d: Nat
  {Nat.is_le(Nat.add(q4_ple_slot_off(p, d), q4_ple_batch_bytes(ts, d)), q4_ple_slot_off(q4_ple_prefix_add(p, ts), d)) == True{} : Bool}

def q4_ple_slots_disjoint(p, ts, d):
  +rb = Nat.mul(d, 2n)
  +sum = Nat.add(Nat.mul(p, rb), Nat.mul(ts, rb))
  L.nat_le_subst_r(sum, sum, Nat.mul(Nat.add(p, ts), rb), Equal.sym(Nat, Nat.mul(Nat.add(p, ts), rb), sum, L.nat_mul_add_dist_r(p, ts, rb)), L.nat_le_refl(sum))

# --- Laws for `q4_ple_advance` ---

# promise: host `PleContext` advance never exceeds the verified slot's token count (`slot_rows`).
# harm: advancing past `slot_rows` reads unverified draft tokens or panics on slice indexing.
# catches: returning 1 + a_out without clamping to slot_rows in q4_ple_advance
law q4_ple_advance_le_slot_rows:
  for +a: Nat
  for +sr: Nat
  {Nat.is_le(q4_ple_advance(a, sr), sr) == True{} : Bool}

def q4_ple_advance_le_slot_rows(a, sr):
  L.nat_min_le_l(sr, Nat.add(1n, a))

# promise: host `PleContext` advances by at least one token whenever `slot_rows > 0`.
# harm: failing to advance on a zero acceptance index (`a_out == 0`) leaves PLE history out of sync with KV slots.
# catches: returning a_out instead of 1 + a_out in q4_ple_advance
law q4_ple_advance_ge_one:
  for +a: Nat
  for +srp: Nat
  {Nat.is_le(1n, q4_ple_advance(a, 1n+srp)) == True{} : Bool}

def q4_ple_advance_ge_one(a, srp):
  G.g_nat_le_min(1n+srp, Nat.add(1n, a), 1n, L.nat_le_zero(srp), L.nat_add_le_r(1n, a))

# promise: when `1 + a_out <= slot_rows`, host `PleContext` advances by exactly `1 + a_out` accepted tokens.
# harm: clamping lower than `1 + a_out` drops accepted draft tokens from PLE n-gram history and breaks K=0 exactness.
# catches: returning constant 1 instead of 1 + a_out in q4_ple_advance
law q4_ple_advance_accepts_a_plus_one:
  for +a: Nat
  for +e: Nat
  {q4_ple_advance(a, Nat.add(1n+a, e)) == 1n+a : Nat}

def q4l_min_add_l(+x: Nat, +e: Nat) -> {Nat.min(Nat.add(x, e), x) == x : Nat}:
  match x:
    case 0n:
      match e:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+xp:
      %q4l_min_add_l(xp, e) : {1n+Nat.min(Nat.add(xp, e), xp) == 1n+_ : Nat}
      {==}

def q4_ple_advance_accepts_a_plus_one(a, e):
  q4l_min_add_l(1n+a, e)

# --- Laws for `q4_gate_slot_rows` ---

def q4l_gate_le_ms_3(
  +cand: Nat, +ms: Nat, +rem: Nat,
  b0: Bool, b1: Bool, b2: Bool,
  eb1: {b1 == Nat.is_le(cand, ms) : Bool}
) -> {Nat.is_le(Bool.pick(Nat, Bool.and(b0, Bool.and(b1, b2)), cand, Nat.min(1n, Nat.min(ms, rem))), ms) == True{} : Bool}:
  match b0:
    case True{}:
      q4l_gate_le_ms_aux(cand, ms, rem, b1, b2, eb1)
    case False{}:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), ms, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_l(ms, rem))

def q4l_gate_le_rem_3(
  +cand: Nat, +ms: Nat, +rem: Nat,
  b0: Bool, b1: Bool, b2: Bool,
  eb2: {b2 == Nat.is_le(cand, rem) : Bool}
) -> {Nat.is_le(Bool.pick(Nat, Bool.and(b0, Bool.and(b1, b2)), cand, Nat.min(1n, Nat.min(ms, rem))), rem) == True{} : Bool}:
  match b0:
    case True{}:
      q4l_gate_le_rem_aux(cand, ms, rem, b1, b2, eb2)
    case False{}:
      L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), Nat.min(ms, rem), rem, L.nat_min_le_r(1n, Nat.min(ms, rem)), L.nat_min_le_r(ms, rem))

def q4l_min_one_succ(+p: Nat) -> {Nat.min(1n, Nat.min(1n+p, 1n)) == 1n : Nat}:
  match p:
    case 0n: {==}
    case 1n+_: {==}

def q4l_gate_near_end_3(
  +cand: Nat, +msp: Nat, b0: Bool,
  hge: {Nat.is_le(1n, cand) == True{} : Bool}
) -> {Bool.pick(Nat, Bool.and(b0, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n))), cand, Nat.min(1n, Nat.min(1n+msp, 1n))) == 1n : Nat}:
  match b0:
    case True{}:
      %Equal.sym(Nat, Nat.min(1n, Nat.min(1n+msp, 1n)), 1n, q4l_min_one_succ(msp)) : {Bool.pick(Nat, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n)), cand, _) == 1n : Nat}
      q4l_gate_near_end_aux(cand, msp, hge)
    case False{}:
      q4l_min_one_succ(msp)

def q4l_min_one_2(+msp: Nat, +ep: Nat) -> {Nat.min(1n, Nat.min(1n+msp, 1n+ep)) == 1n : Nat}:
  match msp ep:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+_ 1n+_: {==}

def q4l_gate_rem_pos_3(
  +cand: Nat, +msp: Nat, +ep: Nat, b0: Bool, b: Bool,
  eb: {b == Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep)) : Bool},
  hge: {Nat.is_le(1n, cand) == True{} : Bool}
) -> {Nat.is_le(1n, Bool.pick(Nat, Bool.and(b0, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep))), cand, Nat.min(1n, Nat.min(1n+msp, 1n+ep)))) == True{} : Bool}:
  match b0:
    case True{}:
      %Equal.sym(Nat, Nat.min(1n, Nat.min(1n+msp, 1n+ep)), 1n, q4l_min_one_2(msp, ep)) : {Nat.is_le(1n, Bool.pick(Nat, Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep)), cand, _)) == True{} : Bool}
      q4l_gate_rem_pos_aux(cand, msp, ep, b, eb, hge)
    case False{}:
      %Equal.sym(Nat, Nat.min(1n, Nat.min(1n+msp, 1n+ep)), 1n, q4l_min_one_2(msp, ep)) : {Nat.is_le(1n, _) == True{} : Bool}
      {==}

# promise: `q4_gate_slot_rows` never exceeds `max_slots`.
# harm: verifying more rows than the slot's buffers and replay/checkpoint rings hold overflows state storage.
# catches: returning cand without checking cand <= max_slots in q4_gate_slot_rows
law q4_gate_slot_rows_within_max_slots:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +ms: Nat
  for +c: Nat
  for +lm: Nat
  {Nat.is_le(q4_gate_slot_rows(agree, nk, wk, planned, ms, c, lm), ms) == True{} : Bool}

def q4_gate_slot_rows_within_max_slots(agree, nk, wk, planned, ms, c, lm):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +cand = LN.ln_lane_step_rows(agree, Nat.add(1n, nk), Nat.add(1n, ck), ms, c, lm)
  q4l_gate_le_ms_3(cand, ms, Nat.sub(lm, c), q4_width_in_planned(cand, planned), Nat.is_le(cand, ms), Nat.is_le(cand, Nat.sub(lm, c)), {==})

# promise: `q4_gate_slot_rows` never exceeds remaining context `lmax - cursor`.
# harm: stepping past `lmax` writes KV, indexer, and RoPE slots out of bounds.
# catches: ignoring remaining context lmax - cursor in q4_gate_slot_rows
law q4_gate_slot_rows_within_remaining_ctx:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +ms: Nat
  for +c: Nat
  for +lm: Nat
  {Nat.is_le(q4_gate_slot_rows(agree, nk, wk, planned, ms, c, lm), Nat.sub(lm, c)) == True{} : Bool}

def q4_gate_slot_rows_within_remaining_ctx(agree, nk, wk, planned, ms, c, lm):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +cand = LN.ln_lane_step_rows(agree, Nat.add(1n, nk), Nat.add(1n, ck), ms, c, lm)
  q4l_gate_le_rem_3(cand, ms, Nat.sub(lm, c), q4_width_in_planned(cand, planned), Nat.is_le(cand, ms), Nat.is_le(cand, Nat.sub(lm, c)), {==})

# promise: with one context slot remaining (`lmax = cursor + 1`) and `max_slots >= 1`, `q4_gate_slot_rows` falls back to `1`.
# harm: refusing or keeping narrow width `> 1` at the last context position stalls or overflows near `lmax`.
# catches: omitting the 1-row fallback when narrow_rows exceeds lmax - cursor in q4_gate_slot_rows
law q4_gate_slot_rows_falls_back_to_one_near_end:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +msp: Nat
  for +c: Nat
  {q4_gate_slot_rows(agree, nk, wk, planned, 1n+msp, c, Nat.add(c, 1n)) == 1n : Nat}

def q4_gate_slot_rows_falls_back_to_one_near_end(agree, nk, wk, planned, msp, c):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +lm = Nat.add(c, 1n)
  +nr = Nat.add(1n, nk)
  +wr = Nat.add(1n, ck)
  +cand = LN.ln_lane_step_rows(agree, nr, wr, 1n+msp, c, lm)
  %Equal.sym(Nat, Nat.sub(lm, c), 1n, q4l_sub_succ_cancel(c)) : {Bool.pick(Nat, Bool.and(q4_width_in_planned(cand, planned), Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, _))), cand, Nat.min(1n, Nat.min(1n+msp, _))) == 1n : Nat}
  +hge = q4l_step_rows_ge_one(agree, Nat.is_le(wr, 1n+msp), Nat.is_le(Nat.add(c, wr), lm), nk, ck)
  q4l_gate_near_end_3(cand, msp, q4_width_in_planned(cand, planned), hge)

# promise: whenever `max_slots >= 1` and at least one context slot remains (`lmax > cursor`), `q4_gate_slot_rows` advances by at least `1` row.
# harm: returning zero rows while context remains stalls batched decode indefinitely.
# catches: returning 0 instead of falling back to 1 when cand exceeds remaining context in q4_gate_slot_rows
law q4_gate_slot_rows_ge_one_when_rem_positive:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +msp: Nat
  for +c: Nat
  for +ep: Nat
  {Nat.is_le(1n, q4_gate_slot_rows(agree, nk, wk, planned, 1n+msp, c, Nat.add(c, 1n+ep))) == True{} : Bool}

def q4_gate_slot_rows_ge_one_when_rem_positive(agree, nk, wk, planned, msp, c, ep):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +lm = Nat.add(c, 1n+ep)
  +nr = Nat.add(1n, nk)
  +wr = Nat.add(1n, ck)
  +cand = LN.ln_lane_step_rows(agree, nr, wr, 1n+msp, c, lm)
  %Equal.sym(Nat, Nat.sub(lm, c), 1n+ep, q4l_sub_add_cancel_r(c, 1n+ep)) : {Nat.is_le(1n, Bool.pick(Nat, Bool.and(q4_width_in_planned(cand, planned), Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, _))), cand, Nat.min(1n, Nat.min(1n+msp, _)))) == True{} : Bool}
  +hge = q4l_step_rows_ge_one(agree, Nat.is_le(wr, 1n+msp), Nat.is_le(Nat.add(c, wr), lm), nk, ck)
  q4l_gate_rem_pos_3(cand, msp, ep, q4_width_in_planned(cand, planned), Bool.and(Nat.is_le(cand, 1n+msp), Nat.is_le(cand, 1n+ep)), {==}, hge)

def q4l_or_not_self(b: Bool) -> {Bool.or(Bool.not(b), b) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def q4l_or_l(a: Bool, -b: Bool, ha: {a == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}:
      L.bool_absurd({Bool.or(False{}, b) == True{} : Bool}, ha)

def q4l_or_r(a: Bool, b: Bool, hb: {b == True{} : Bool}) -> {Bool.or(a, b) == True{} : Bool}:
  %Equal.sym(Bool, b, True{}, hb) : {Bool.or(a, _) == True{} : Bool}
  G.g_bool_or_true_r(a)

# promise: when the planned recipe width list is empty, `q4_gate_slot_rows` never returns a speculative width (`<= 1`).
# harm: ignoring an empty `planned` list selects an uncompiled speculative width at runtime.
# catches: q4_width_in_planned returns True{} unconditionally (ignoring empty planned list)
law q4_gate_slot_rows_empty_planned_falls_back:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +ms: Nat
  for +c: Nat
  for +lm: Nat
  {Nat.is_le(q4_gate_slot_rows(agree, nk, wk, Nil{}, ms, c, lm), 1n) == True{} : Bool}

def q4_gate_slot_rows_empty_planned_falls_back(agree, nk, wk, ms, c, lm):
  L.nat_min_le_l(1n, Nat.min(ms, Nat.sub(lm, c)))

def q4l_or_false_l(a: Bool, b: Bool, ea: {False{} == a : Bool}, eab: {Bool.or(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      L.bool_absurd({b == True{} : Bool}, ea)
    case False{}:
      eab

def q4l_or_not_apply(a: Bool, b: Bool, ha: {a == True{} : Bool}, hor: {Bool.or(Bool.not(a), b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      hor
    case False{}:
      L.bool_absurd({b == True{} : Bool}, ha)

def q4l_nat_eq_succ(+a: Nat, +b: Nat) -> {Nat.is_eq(1n+a, 1n+b) == Nat.is_eq(a, b) : Bool}:
  {==}

def q4l_pin_head_eq_wip(+k: Nat, +h: Nat) -> {Bool.and(Nat.is_gt(h, 0n), Nat.is_eq(k, Nat.sub(h, 1n))) == Nat.is_eq(1n+k, h) : Bool}:
  match h:
    case 0n:
      {==}
    case 1n+hp:
      %Equal.sym(Nat, Nat.sub(hp, 0n), hp, L.nat_sub_zero_r(hp)) : {Nat.is_eq(k, _) == Nat.is_eq(1n+k, 1n+hp) : Bool}
      Equal.sym(Bool, Nat.is_eq(1n+k, 1n+hp), Nat.is_eq(k, hp), q4l_nat_eq_succ(k, hp))

def q4l_pin_eq_wip(+k: Nat, +xs: List<&2, Nat>) -> {q4_pin_k_admitted(k, xs) == q4_width_in_planned(1n+k, xs) : Bool}:
  match xs:
    case Nil{}:
      {==}
    case Con{h, t}:
      %Equal.sym(Bool, Bool.and(Nat.is_gt(h, 0n), Nat.is_eq(k, Nat.sub(h, 1n))), Nat.is_eq(1n+k, h), q4l_pin_head_eq_wip(k, h)) : {Bool.or(_, q4_pin_k_admitted(k, t)) == Bool.or(Nat.is_eq(1n+k, h), q4_width_in_planned(1n+k, t)) : Bool}
      %Equal.sym(Bool, q4_pin_k_admitted(k, t), q4_width_in_planned(1n+k, t), q4l_pin_eq_wip(k, t)) : {Bool.or(Nat.is_eq(1n+k, h), _) == Bool.or(Nat.is_eq(1n+k, h), q4_width_in_planned(1n+k, t)) : Bool}
      {==}

def q4l_spec_in_planned_gt1(
  +cp: Nat,
  +planned: List<&2, Nat>,
  e_le1: {False{} == Nat.is_le(1n+cp, 1n) : Bool},
  e_mem: {True{} == q4_width_in_planned(1n+cp, planned) : Bool}
) -> {Bool.or(Nat.is_le(1n+cp, 1n), q4_pin_k_admitted(Nat.sub(1n+cp, 1n), planned)) == True{} : Bool}:
  match cp:
    case 0n:
      L.bool_absurd({Bool.or(Nat.is_le(1n, 1n), q4_pin_k_admitted(0n, planned)) == True{} : Bool}, e_le1)
    case 1n+wp:
      %Equal.sym(Nat, Nat.sub(1n+wp, 0n), 1n+wp, L.nat_sub_zero_r(1n+wp)) : {Bool.or(False{}, q4_pin_k_admitted(_, planned)) == True{} : Bool}
      +hpin = Equal.trans(Bool, q4_pin_k_admitted(1n+wp, planned), q4_width_in_planned(1n+1n+wp, planned), True{}, q4l_pin_eq_wip(1n+wp, planned), Equal.sym(Bool, True{}, q4_width_in_planned(1n+1n+wp, planned), e_mem))
      q4l_or_r(Nat.is_le(1n+1n+wp, 1n), q4_pin_k_admitted(1n+wp, planned), hpin)

def q4l_spec_in_planned_tt_cand(
  +cand: Nat,
  +planned: List<&2, Nat>,
  b_le1: Bool,
  e_le1: {b_le1 == Nat.is_le(cand, 1n) : Bool},
  e_mem: {True{} == q4_width_in_planned(cand, planned) : Bool}
) -> {Bool.or(Nat.is_le(cand, 1n), q4_pin_k_admitted(Nat.sub(cand, 1n), planned)) == True{} : Bool}:
  match cand b_le1:
    case _ True{}:
      %e_le1 : {Bool.or(_, q4_pin_k_admitted(Nat.sub(cand, 1n), planned)) == True{} : Bool}
      {==}
    case 0n False{}:
      L.bool_absurd({Bool.or(Nat.is_le(0n, 1n), q4_pin_k_admitted(0n, planned)) == True{} : Bool}, e_le1)
    case 1n+cp False{}:
      q4l_spec_in_planned_gt1(cp, planned, e_le1, e_mem)

def q4l_spec_in_planned_aux(
  +cand: Nat,
  +planned: List<&2, Nat>,
  +fb: Nat,
  hfb: {Nat.is_le(fb, 1n) == True{} : Bool},
  b_mem: Bool,
  +e_mem: {b_mem == q4_width_in_planned(cand, planned) : Bool},
  b_caps: Bool,
  b_le1: Bool,
  +e_le1: {b_le1 == Nat.is_le(cand, 1n) : Bool}
) -> {Bool.or(
  Nat.is_le(Bool.pick(Nat, Bool.and(q4_width_in_planned(cand, planned), b_caps), cand, fb), 1n),
  q4_pin_k_admitted(Nat.sub(Bool.pick(Nat, Bool.and(q4_width_in_planned(cand, planned), b_caps), cand, fb), 1n), planned)
) == True{} : Bool}:
  match b_mem b_caps:
    case True{} True{}:
      %e_mem : {Bool.or(Nat.is_le(Bool.pick(Nat, Bool.and(_, True{}), cand, fb), 1n), q4_pin_k_admitted(Nat.sub(Bool.pick(Nat, Bool.and(_, True{}), cand, fb), 1n), planned)) == True{} : Bool}
      q4l_spec_in_planned_tt_cand(cand, planned, b_le1, e_le1, e_mem)
    case True{} False{}:
      %e_mem : {Bool.or(Nat.is_le(Bool.pick(Nat, Bool.and(_, False{}), cand, fb), 1n), q4_pin_k_admitted(Nat.sub(Bool.pick(Nat, Bool.and(_, False{}), cand, fb), 1n), planned)) == True{} : Bool}
      %Equal.sym(Bool, Bool.and(True{}, False{}), False{}, {==}) : {Bool.or(Nat.is_le(Bool.pick(Nat, _, cand, fb), 1n), q4_pin_k_admitted(Nat.sub(Bool.pick(Nat, _, cand, fb), 1n), planned)) == True{} : Bool}
      q4l_or_l(Nat.is_le(fb, 1n), q4_pin_k_admitted(Nat.sub(fb, 1n), planned), hfb)
    case False{} _:
      %e_mem : {Bool.or(Nat.is_le(Bool.pick(Nat, Bool.and(_, b_caps), cand, fb), 1n), q4_pin_k_admitted(Nat.sub(Bool.pick(Nat, Bool.and(_, b_caps), cand, fb), 1n), planned)) == True{} : Bool}
      q4l_or_l(Nat.is_le(fb, 1n), q4_pin_k_admitted(Nat.sub(fb, 1n), planned), hfb)

# promise: whenever `q4_gate_slot_rows` returns a speculative width (`>= 2`), that width belongs to `planned` (checked independently via `q4_pin_k_admitted`).
# harm: selecting an uncompiled step width fails batched recipe lookup at runtime.
# catches: q4_width_in_planned returns True{} on Con{_, _} without checking Nat.is_eq(w, head)
law q4_gate_slot_rows_spec_in_planned:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +ms: Nat
  for +c: Nat
  for +lm: Nat
  {Bool.or(
    Nat.is_le(q4_gate_slot_rows(agree, nk, wk, planned, ms, c, lm), 1n),
    q4_pin_k_admitted(Nat.sub(q4_gate_slot_rows(agree, nk, wk, planned, ms, c, lm), 1n), planned)
  ) == True{} : Bool}

def q4_gate_slot_rows_spec_in_planned(agree, nk, wk, planned, ms, c, lm):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +cand = LN.ln_lane_step_rows(agree, Nat.add(1n, nk), Nat.add(1n, ck), ms, c, lm)
  +rem = Nat.sub(lm, c)
  +fb = Nat.min(1n, Nat.min(ms, rem))
  q4l_spec_in_planned_aux(
    cand,
    planned,
    fb,
    L.nat_min_le_l(1n, Nat.min(ms, rem)),
    q4_width_in_planned(cand, planned),
    {==},
    Bool.and(Nat.is_le(cand, ms), Nat.is_le(cand, rem)),
    Nat.is_le(cand, 1n),
    {==}
  )

# promise: an empty `batch_widths` plan refuses every pinned draft count.
# harm: admitting a pin against an empty compiled width plan dispatches a missing batched recipe.
# catches: q4_pin_k_admitted returns True{} on Nil{}
law q4_pin_k_admitted_empty_refuses:
  for +k: Nat
  {q4_pin_k_admitted(k, Nil{}) == False{} : Bool}

def q4_pin_k_admitted_empty_refuses(k):
  {==}

# promise: prepending the matching compiled width `1 + k` to `batch_widths` admits pinned draft count `k`.
# harm: refusing an admitted width breaks user-pinned `--draft-k` requests.
# catches: q4_pin_k_admitted drops the matching head case or compares `k` to `head` without `1 +`
law q4_pin_k_admitted_head_allows:
  for +k: Nat
  for +tail: List<&2, Nat>
  {q4_pin_k_admitted(k, Con{Nat.add(1n, k), tail}) == True{} : Bool}

def q4_pin_k_admitted_head_allows(k, tail):
  %Equal.sym(Bool, Bool.and(Nat.is_gt(1n+k, 0n), Nat.is_eq(k, Nat.sub(1n+k, 1n))), Nat.is_eq(1n+k, 1n+k), q4l_pin_head_eq_wip(k, 1n+k)) : {Bool.or(_, q4_pin_k_admitted(k, tail)) == True{} : Bool}
  q4l_or_l(Nat.is_eq(1n+k, 1n+k), q4_pin_k_admitted(k, tail), G.g_nat_eq_refl(1n+k))

# promise: prepending `h` to `batch_widths` admits `pin_k` iff either `h > 0 && pin_k == h - 1` or `tail` admits `pin_k`.
# harm: admitting uncompiled pinned counts or stopping before scanning `tail` misroutes pinned draft requests.
# catches: q4_pin_k_admitted returns True{} on Con{_, _} without checking Nat.is_eq or drops the recursive tail call
law q4_pin_k_admitted_cons_exact:
  for +k: Nat
  for +h: Nat
  for +tail: List<&2, Nat>
  {q4_pin_k_admitted(k, Con{h, tail}) == Bool.or(Bool.and(Nat.is_gt(h, 0n), Nat.is_eq(k, Nat.sub(h, 1n))), q4_pin_k_admitted(k, tail)) : Bool}

def q4_pin_k_admitted_cons_exact(k, h, tail):
  {==}

def q4l_mtp_gate_same(agree: Bool, +pin: Nat) -> {Q4.q4_mtp_gate_width(agree, pin, pin) == pin : Nat}:
  match agree:
    case True{}: {==}
    case False{}: {==}

def q4l_step_rows_same(go: Bool, in_ring: Bool, in_ctx: Bool, +w: Nat) -> {LN.ln_step_rows_of(go, in_ring, in_ctx, w, w) == w : Nat}:
  match go in_ring in_ctx:
    case False{} _ _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: {==}

def q4l_honors_pin_aux(
  +pin: Nat,
  +planned: List<&2, Nat>,
  +ms: Nat,
  +rem: Nat,
  +fb: Nat,
  b_pin: Bool,
  +epin: {b_pin == q4_pin_k_admitted(pin, planned) : Bool},
  +ewip: {q4_pin_k_admitted(pin, planned) == q4_width_in_planned(1n+pin, planned) : Bool},
  hms: {Nat.is_le(1n+pin, ms) == True{} : Bool},
  hrem: {Nat.is_le(1n+pin, rem) == True{} : Bool}
) -> {Bool.or(
  Bool.not(q4_pin_k_admitted(pin, planned)),
  Nat.is_eq(Bool.pick(Nat, Bool.and(q4_width_in_planned(1n+pin, planned), Bool.and(Nat.is_le(1n+pin, ms), Nat.is_le(1n+pin, rem))), 1n+pin, fb), 1n+pin)
) == True{} : Bool}:
  match b_pin:
    case False{}:
      %epin : {Bool.or(Bool.not(_), Nat.is_eq(Bool.pick(Nat, Bool.and(q4_width_in_planned(1n+pin, planned), Bool.and(Nat.is_le(1n+pin, ms), Nat.is_le(1n+pin, rem))), 1n+pin, fb), 1n+pin)) == True{} : Bool}
      {==}
    case True{}:
      %epin : {Bool.or(Bool.not(_), Nat.is_eq(Bool.pick(Nat, Bool.and(q4_width_in_planned(1n+pin, planned), Bool.and(Nat.is_le(1n+pin, ms), Nat.is_le(1n+pin, rem))), 1n+pin, fb), 1n+pin)) == True{} : Bool}
      +hwip = Equal.trans(Bool, True{}, q4_pin_k_admitted(pin, planned), q4_width_in_planned(1n+pin, planned), epin, ewip)
      %hwip : {Nat.is_eq(Bool.pick(Nat, Bool.and(_, Bool.and(Nat.is_le(1n+pin, ms), Nat.is_le(1n+pin, rem))), 1n+pin, fb), 1n+pin) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(1n+pin, ms), True{}, hms) : {Nat.is_eq(Bool.pick(Nat, Bool.and(True{}, Bool.and(_, Nat.is_le(1n+pin, rem))), 1n+pin, fb), 1n+pin) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(1n+pin, rem), True{}, hrem) : {Nat.is_eq(Bool.pick(Nat, Bool.and(True{}, Bool.and(True{}, _)), 1n+pin, fb), 1n+pin) == True{} : Bool}
      G.g_nat_eq_refl(1n+pin)

# promise: whenever a pinned draft count `pin` is admitted by `planned` (`q4_pin_k_admitted(pin, planned)` is True) and `1 + pin` fits `max_slots` and remaining context `lmax - cursor`, `q4_gate_slot_rows` with both bounds pinned to `pin` returns `1 + pin` (leaving adaptive `narrow_k != wide_k` selection unconstrained).
# harm: ignoring an admitted pinned draft width or collapsing pinned steps to `1` breaks user-pinned `--draft-k` execution.
# catches: q4_gate_slot_rows always falls back to Nat.min(1n, Nat.min(max_slots, rem))
law q4_gate_slot_rows_honors_admitted_pin:
  for +agree: Bool
  for +pin: Nat
  for +planned: List<&2, Nat>
  for +extra_ms: Nat
  for +c: Nat
  for +extra_rem: Nat
  {Bool.or(
    Bool.not(q4_pin_k_admitted(pin, planned)),
    Nat.is_eq(
      q4_gate_slot_rows(
        agree, pin, pin, planned,
        Nat.add(1n+pin, extra_ms),
        c,
        Nat.add(Nat.add(c, 1n+pin), extra_rem)
      ),
      1n+pin
    )
  ) == True{} : Bool}

def q4_gate_slot_rows_honors_admitted_pin(agree, pin, planned, extra_ms, c, extra_rem):
  +w = {1n+pin : Nat}
  +ms = Nat.add(w, extra_ms)
  +crem = Nat.add(w, extra_rem)
  +lm = Nat.add(c, crem)
  +rem = Nat.sub(lm, c)
  +hrem_eq = q4l_sub_add_cancel_r(c, crem)
  +fb = Nat.min(1n, Nat.min(ms, rem))
  +hms = L.nat_add_le_r(w, extra_ms)
  +hrem_raw = L.nat_add_le_r(w, extra_rem)
  +hrem = L.nat_le_subst_r(w, crem, rem, Equal.sym(Nat, rem, crem, hrem_eq), hrem_raw)
  %Equal.sym(Nat, Nat.add(Nat.add(c, w), extra_rem), lm, L.nat_add_assoc(c, w, extra_rem)) : {Bool.or(Bool.not(q4_pin_k_admitted(pin, planned)), Nat.is_eq(q4_gate_slot_rows(agree, pin, pin, planned, ms, c, _), w)) == True{} : Bool}
  %Equal.sym(Nat, Q4.q4_mtp_gate_width(agree, pin, pin), pin, q4l_mtp_gate_same(agree, pin)) : {Bool.or(Bool.not(q4_pin_k_admitted(pin, planned)), Nat.is_eq(Bool.pick(Nat, Bool.and(q4_width_in_planned(LN.ln_lane_step_rows(agree, w, 1n+_, ms, c, lm), planned), Bool.and(Nat.is_le(LN.ln_lane_step_rows(agree, w, 1n+_, ms, c, lm), ms), Nat.is_le(LN.ln_lane_step_rows(agree, w, 1n+_, ms, c, lm), rem))), LN.ln_lane_step_rows(agree, w, 1n+_, ms, c, lm), fb), w)) == True{} : Bool}
  %Equal.sym(Nat, LN.ln_lane_step_rows(agree, w, w, ms, c, lm), w, q4l_step_rows_same(agree, Nat.is_le(w, ms), Nat.is_le(Nat.add(c, w), lm), w)) : {Bool.or(Bool.not(q4_pin_k_admitted(pin, planned)), Nat.is_eq(Bool.pick(Nat, Bool.and(q4_width_in_planned(_, planned), Bool.and(Nat.is_le(_, ms), Nat.is_le(_, rem))), _, fb), w)) == True{} : Bool}
  q4l_honors_pin_aux(pin, planned, ms, rem, fb, q4_pin_k_admitted(pin, planned), {==}, q4l_pin_eq_wip(pin, planned), hms, hrem)

def q4l_within_cfg_aux(
  b0: Bool, +cand: Nat, +ms: Nat, +rem: Nat, +m: Nat,
  hc: {Nat.is_le(cand, m) == True{} : Bool},
  hfb: {Nat.is_le(Nat.min(1n, Nat.min(ms, rem)), m) == True{} : Bool}
) -> {Nat.is_le(Bool.pick(Nat, Bool.and(b0, Bool.and(Nat.is_le(cand, ms), Nat.is_le(cand, rem))), cand, Nat.min(1n, Nat.min(ms, rem))), m) == True{} : Bool}:
  match b0:
    case True{}:
      q4l_pick_le(Bool.and(Nat.is_le(cand, ms), Nat.is_le(cand, rem)), cand, Nat.min(1n, Nat.min(ms, rem)), m, hc, hfb)
    case False{}:
      hfb

# promise: `q4_gate_slot_rows` never exceeds `max(1 + narrow_k, 1 + wide_k)`, permitting narrower or middle widths without overrunning the wide buffer.
# harm: drafting past the widest configured step width overflows per-step buffers and compiled graphs.
# catches: returning a width above max(1 + narrow_k, 1 + wide_k) in q4_gate_slot_rows
law q4_gate_slot_rows_within_configured_max:
  for +agree: Bool
  for +nk: Nat
  for +wk: Nat
  for +planned: List<&2, Nat>
  for +ms: Nat
  for +c: Nat
  for +lm: Nat
  {Nat.is_le(q4_gate_slot_rows(agree, nk, wk, planned, ms, c, lm), Nat.max(1n+nk, 1n+wk)) == True{} : Bool}

def q4_gate_slot_rows_within_configured_max(agree, nk, wk, planned, ms, c, lm):
  +ck = Q4.q4_mtp_gate_width(agree, nk, wk)
  +cand = LN.ln_lane_step_rows(agree, Nat.add(1n, nk), Nat.add(1n, ck), ms, c, lm)
  +rem = Nat.sub(lm, c)
  +m = Nat.max(1n+nk, 1n+wk)
  +hc = q4l_gate_cand_le_max(agree, nk, wk, ms, c, lm)
  +hfb1 = L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), 1n, 1n+nk, L.nat_min_le_l(1n, Nat.min(ms, rem)), L.nat_le_zero(nk))
  +hfb = L.nat_le_trans(Nat.min(1n, Nat.min(ms, rem)), 1n+nk, m, hfb1, L.nat_max_ge_l(1n+nk, 1n+wk))
  q4l_within_cfg_aux(q4_width_in_planned(cand, planned), cand, ms, rem, m, hc, hfb)

# --- Laws for `q4_lane_parity_step` ---

# promise: participating in a step flips binary recurrent-state parity (`0 <-> 1`).
# harm: reusing the same buffer parity for input and output clobbers state in place.
# catches: returning parity unchanged when participated == True in q4_lane_parity_step
law q4_lane_parity_flips_active:
  for p: Bool
  {q4_lane_parity_step(True{}, Bool.pick(Nat, p, 1n, 0n)) == Bool.pick(Nat, p, 0n, 1n) : Nat}

def q4_lane_parity_flips_active(p):
  match p:
    case True{}: {==}
    case False{}: {==}

# promise: idle or draining lanes that did not participate keep their recurrent-state parity untouched.
# harm: flipping parity on an idle lane causes the next step or eviction to read stale/zero state buffers.
# catches: flipping parity unconditionally regardless of participated in q4_lane_parity_step
law q4_lane_parity_stays_when_idle:
  for +p: Nat
  {q4_lane_parity_step(False{}, p) == p : Nat}

def q4_lane_parity_stays_when_idle(p):
  {==}

# --- Laws for Qwen4 HBM accounting ---

# promise: per-lane HBM bytes include KV caches, state rings, and per-lane drafter caches together.
# harm: omitting or taking max over per-lane buffers underplans multi-lane HBM and fails device allocation.
# catches: replacing sum with max in q4_lane_per_lane_bytes
law q4_lane_per_lane_counts_all:
  for +kv: Nat
  for +st: Nat
  for +dkv: Nat
  {Nat.is_le(Nat.add(kv, Nat.add(st, dkv)), q4_lane_per_lane_bytes(kv, st, dkv)) == True{} : Bool}

def q4_lane_per_lane_counts_all(kv, st, dkv):
  L.nat_le_refl(Nat.add(kv, Nat.add(st, dkv)))

# promise: per-lane HBM bytes add no extra padding beyond KV caches, state rings, and per-lane drafter caches.
# harm: over-charging per-lane HBM refuses valid multi-lane contexts and diverges from MemReport.
# catches: adding an extra byte or double-counting kv_bytes in q4_lane_per_lane_bytes
law q4_lane_per_lane_within_sum:
  for +kv: Nat
  for +st: Nat
  for +dkv: Nat
  {Nat.is_le(q4_lane_per_lane_bytes(kv, st, dkv), Nat.add(kv, Nat.add(st, dkv))) == True{} : Bool}

def q4_lane_per_lane_within_sum(kv, st, dkv):
  L.nat_le_refl(Nat.add(kv, Nat.add(st, dkv)))

# promise: the Qwen4 KV arena covers n_lanes * (target_kv + drafter_kv) plus df_nofix_extra.
# harm: omitting target_kv, drafter_kv, df_nofix_extra, or using n_lanes - 1 under-allocates the KV arena and overflows on bind.
# catches: multiplying n_lanes - 1 or dropping df_nofix_extra in q4_lane_kv_arena
law q4_lane_kv_arena_covers_all:
  for +n: Nat
  for +tkv: Nat
  for +dkv: Nat
  for +nofix: Nat
  {Nat.is_le(Nat.add(Nat.mul(n, Nat.add(tkv, dkv)), nofix), q4_lane_kv_arena(n, tkv, dkv, nofix)) == True{} : Bool}

def q4_lane_kv_arena_covers_all(n, tkv, dkv, nofix):
  L.nat_le_refl(Nat.add(Nat.mul(n, Nat.add(tkv, dkv)), nofix))

# promise: the Qwen4 KV arena adds no extra bytes beyond n_lanes * (target_kv + drafter_kv) + df_nofix_extra.
# harm: over-charging KV arena bytes disagrees with total planned HBM and falsely refuses fitting configurations.
# catches: multiplying df_nofix_extra by n_lanes in q4_lane_kv_arena
law q4_lane_kv_arena_within_sum:
  for +n: Nat
  for +tkv: Nat
  for +dkv: Nat
  for +nofix: Nat
  {Nat.is_le(q4_lane_kv_arena(n, tkv, dkv, nofix), Nat.add(Nat.mul(n, Nat.add(tkv, dkv)), nofix)) == True{} : Bool}

def q4_lane_kv_arena_within_sum(n, tkv, dkv, nofix):
  L.nat_le_refl(Nat.add(Nat.mul(n, Nat.add(tkv, dkv)), nofix))

# promise: the Qwen4 recurrent-state checkpoint arena covers n_lanes * per_lane_state.
# harm: under-allocating state checkpoints causes neighbor lanes to overwrite each other's recurrent state.
# catches: multiplying n_lanes - 1 or dropping n_lanes in q4_lane_state_arena
law q4_lane_state_arena_covers_all:
  for +n: Nat
  for +st: Nat
  {Nat.is_le(Nat.mul(n, st), q4_lane_state_arena(n, st)) == True{} : Bool}

def q4_lane_state_arena_covers_all(n, st):
  L.nat_le_refl(Nat.mul(n, st))

# promise: the Qwen4 recurrent-state checkpoint arena adds no extra bytes beyond n_lanes * per_lane_state.
# harm: over-charging state arena bytes diverges from MemReport and refuses fitting loads.
# catches: adding an extra state copy in q4_lane_state_arena
law q4_lane_state_arena_within_sum:
  for +n: Nat
  for +st: Nat
  {Nat.is_le(q4_lane_state_arena(n, st), Nat.mul(n, st)) == True{} : Bool}

def q4_lane_state_arena_within_sum(n, st):
  L.nat_le_refl(Nat.mul(n, st))

# promise: the Qwen4 shared HBM total covers weights, scratch, df_nofix_extra, and other overhead together.
# harm: omitting or taking max over shared buffers under-budgets HBM and fails device allocation.
# catches: omitting df_nofix_extra or replacing sum with max in q4_lane_shared_bytes
law q4_lane_shared_bytes_covers_all:
  for +w: Nat
  for +sc: Nat
  for +nf: Nat
  for +ot: Nat
  {Nat.is_le(Nat.add(w, Nat.add(sc, Nat.add(nf, ot))), q4_lane_shared_bytes(w, sc, nf, ot)) == True{} : Bool}

def q4_lane_shared_bytes_covers_all(w, sc, nf, ot):
  L.nat_le_refl(Nat.add(w, Nat.add(sc, Nat.add(nf, ot))))

# promise: the Qwen4 shared HBM total adds nothing beyond weights, scratch, df_nofix_extra, and other overhead.
# harm: over-charging shared bytes disagrees with arena breakdown totals.
# catches: double-counting df_nofix_extra in q4_lane_shared_bytes
law q4_lane_shared_bytes_within_sum:
  for +w: Nat
  for +sc: Nat
  for +nf: Nat
  for +ot: Nat
  {Nat.is_le(q4_lane_shared_bytes(w, sc, nf, ot), Nat.add(w, Nat.add(sc, Nat.add(nf, ot)))) == True{} : Bool}

def q4_lane_shared_bytes_within_sum(w, sc, nf, ot):
  L.nat_le_refl(Nat.add(w, Nat.add(sc, Nat.add(nf, ot))))

# promise: the Qwen4 multi-lane HBM total counts shared buffers and every lane's per-lane bytes.
# harm: charging per-lane allocations once instead of n_lanes times causes OOM when sealing HBM.
# catches: dropping the n_lanes multiplier in q4_lane_plan_total
law q4_lane_plan_counts_all_lanes:
  for +np: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(1n+np, lb)), q4_lane_plan_total(1n+np, lb, sh)) == True{} : Bool}

def q4_lane_plan_counts_all_lanes(np, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(1n+np, lb)))

# promise: the Qwen4 multi-lane HBM total adds no phantom bytes beyond shared_bytes + n_lanes * per_lane_bytes.
# harm: over-charging the plan total breaks arena reconciliation and falsely refuses valid loads.
# catches: adding an extra byte or multiplying shared_bytes by n_lanes in q4_lane_plan_total
law q4_lane_plan_within_sum:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(q4_lane_plan_total(n, lb, sh), Nat.add(sh, Nat.mul(n, lb))) == True{} : Bool}

def q4_lane_plan_within_sum(n, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, lb)))

# promise: the Qwen4 per-arena HBM breakdown (weights, KV arena, state checkpoint arena, scratch/activations, lane/workspace other) conserves exact total planned bytes.
# harm: arena allocation sizes could drift from the multi-lane fit check and panic during HBM allocation or misreport capacity.
# catches: q4_lane_kv_arena multiplies n_lanes - 1 or drops df_nofix_extra while q4_lane_plan_total keeps n_lanes and df_nofix_extra
law q4_lane_arenas_conserve_total:
  for +n: Nat
  for +tkv: Nat
  for +dkv: Nat
  for +st: Nat
  for +nofix: Nat
  for +w: Nat
  for +scratch: Nat
  for +other: Nat
  {Nat.add(
    w,
    Nat.add(
      scratch,
      Nat.add(
        Nat.add(q4_lane_kv_arena(n, tkv, dkv, nofix), q4_lane_state_arena(n, st)),
        other
      )
    )
  ) == q4_lane_plan_total(
    n,
    q4_lane_per_lane_bytes(tkv, st, dkv),
    q4_lane_shared_bytes(w, scratch, nofix, other)
  ) : Nat}

def q4_lane_arenas_conserve_total(n, tkv, dkv, st, nofix, w, scratch, other):
  +n_kv = Nat.mul(n, Nat.add(tkv, dkv))
  +n_st = Nat.mul(n, st)
  +n_all = Nat.mul(n, Nat.add(tkv, Nat.add(st, dkv)))
  +sh_nf_ot = Nat.add(nofix, other)
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.add(n_kv, nofix), n_st), other), Nat.add(Nat.add(n_kv, nofix), Nat.add(n_st, other)), L.nat_add_assoc(Nat.add(n_kv, nofix), n_st, other)) : {Nat.add(w, Nat.add(scratch, _)) == Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all) : Nat}
  %q4l_add4_inner(n_kv, n_st, nofix, other) : {Nat.add(w, Nat.add(scratch, _)) == Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all) : Nat}
  %Equal.sym(Nat, Nat.add(n_kv, n_st), n_all, q4l_mul_per_lane(n, tkv, st, dkv)) : {Nat.add(w, Nat.add(scratch, Nat.add(_, sh_nf_ot))) == Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all) : Nat}
  %L.nat_add_comm(sh_nf_ot, n_all) : {Nat.add(w, Nat.add(scratch, _)) == Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all) : Nat}
  %L.nat_add_assoc(scratch, sh_nf_ot, n_all) : {Nat.add(w, _) == Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all) : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(w, Nat.add(scratch, sh_nf_ot)), n_all), Nat.add(w, Nat.add(Nat.add(scratch, sh_nf_ot), n_all)), L.nat_add_assoc(w, Nat.add(scratch, sh_nf_ot), n_all))

# promise: the HBM plan fits usable HBM if and only if shared_bytes + n_lanes * per_lane_bytes <= usable.
# harm: mismatched or overflow-prone fit checks admit out-of-memory loads or refuse fitting configurations.
# catches: dropping the shared_bytes <= usable check or reversing the comparison in q4_lane_plan_fits
law q4_lane_plan_fits_iff_within_usable:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {q4_lane_plan_fits(n, lb, sh, u) == Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u) : Bool}

def q4_lane_plan_fits_iff_within_usable(n, lb, sh, u):
  q4l_fit_dec(n, lb, sh, u, Nat.is_le(sh, u), {==})

# promise: adding the computed shortfall to `usable` HBM always covers shared_bytes + n_lanes * per_lane_bytes.
# harm: an undercounted shortfall misleads operators or hides positive HBM deficits.
# catches: returning 0 or omitting shared_bytes in q4_lane_plan_shortfall even together with q4_lane_plan_total
law q4_lane_plan_shortfall_covers_deficit:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), Nat.add(u, q4_lane_plan_shortfall(n, lb, sh, u))) == True{} : Bool}

def q4_lane_plan_shortfall_covers_deficit(n, lb, sh, u):
  +tot = Nat.add(sh, Nat.mul(n, lb))
  q4l_shortfall_covers_dec(tot, u, Nat.is_le(tot, u), {==})

# promise: the computed shortfall never exceeds the exact deficit `(shared_bytes + n_lanes * per_lane_bytes) - usable`.
# harm: an overstated shortfall exaggerates required HBM headroom and reports spurious deficits on fitting plans.
# catches: adding 1 to positive deficits or to every result in q4_lane_plan_shortfall
law q4_lane_plan_shortfall_within_deficit:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {Nat.is_le(q4_lane_plan_shortfall(n, lb, sh, u), Nat.sub(Nat.add(sh, Nat.mul(n, lb)), u)) == True{} : Bool}

def q4_lane_plan_shortfall_within_deficit(n, lb, sh, u):
  L.nat_le_refl(Nat.sub(Nat.add(sh, Nat.mul(n, lb)), u))

# promise: a server start is never refused for memory when a load of the same lanes fits: a card that holds the minimum plan, whatever else the load adds to the shared bytes and whatever stays free, passes the start check.
# harm: a configuration that loads and serves is refused at start, so the user cannot run a context the card holds.
# catches: the minimum workspace counted twice (shared_min_bytes added a second time) in q4_launch_plan_fits
law q4_launch_plan_fits_passes_a_fitting_load:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +x: Nat
  for +c: Nat
  {q4_launch_plan_fits(n, lb, sh, Nat.add(Nat.add(Nat.add(sh, Nat.mul(n, lb)), x), c)) == True{} : Bool}

def q4_launch_plan_fits_passes_a_fitting_load(n, lb, sh, x, c):
  +card = Nat.add(Nat.add(Nat.add(sh, Nat.mul(n, lb)), x), c)
  %Equal.sym(Bool, q4_lane_plan_fits(n, lb, sh, card), Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), card), q4_lane_plan_fits_iff_within_usable(n, lb, sh, card)) : {_ == True{} : Bool}
  L.nat_le_add_add(Nat.add(sh, Nat.mul(n, lb)), x, c)

# promise: a server start is refused when even the minimum plan of all its lanes is larger than the card's whole usable HBM.
# harm: the server starts with a context that can never load, and the first request for the model gets the refusal instead of the launch.
# catches: the per-lane bytes counted for one lane only in q4_launch_plan_fits
law q4_launch_plan_fits_refuses_past_the_card:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +c: Nat
  {Bool.and(q4_launch_plan_fits(n, lb, sh, c), Nat.is_lt(c, Nat.add(sh, Nat.mul(n, lb)))) == False{} : Bool}

def q4_launch_plan_fits_refuses_past_the_card(n, lb, sh, c):
  %Equal.sym(Bool, q4_lane_plan_fits(n, lb, sh, c), Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), c), q4_lane_plan_fits_iff_within_usable(n, lb, sh, c)) : {Bool.and(_, Nat.is_lt(c, Nat.add(sh, Nat.mul(n, lb)))) == False{} : Bool}
  G.g_le_lt_excl(Nat.add(sh, Nat.mul(n, lb)), c)

# ============================================================================
# 5. Verified df_nofix arena delta and PLE batch staging bounds
# ============================================================================

# Extra `df_nofix` KV-arena bytes reserved across lanes `1..n` when DFlash2 is active
# (lane 0 reuses the base `df_nofix` slot). Refused (`None` in Rust) on `u64` overflow.
# rusty-bends: total
def q4_df_nofix_extra_bytes(has_df2: Bool, +n_lanes: Nat, +unit: Nat) -> Nat:
  match has_df2:
    case False{}:
      0n
    case True{}:
      Nat.mul(Nat.sub(n_lanes, 1n), unit)

# promise: loads without DFlash2 charge zero extra `df_nofix` arena bytes beyond the base engine
# harm: charging `df_nofix` extra bytes for plain or MTP loads wastes HBM across lanes
# catches: has_df2 flag ignored in q4_df_nofix_extra_bytes (multiplies regardless of drafter)
law q4_df_nofix_extra_zero_without_df2:
  for +n: Nat
  for +u: Nat
  {q4_df_nofix_extra_bytes(False{}, n, u) == 0n : Nat}

def q4_df_nofix_extra_zero_without_df2(n, u):
  {==}

# promise: when DFlash2 is active, extra `df_nofix` bytes cover `unit` bytes for every extra lane `1..n`
# harm: under-sizing `df_nofix_extra` leaves extra lanes short of their private `df_nofix` buffer
# catches: unit factor or `(n - 1)` dropped in q4_df_nofix_extra_bytes
law q4_df_nofix_extra_covers_extra_lanes:
  for +n: Nat
  for +u: Nat
  {Nat.is_le(Nat.mul(Nat.sub(n, 1n), u), q4_df_nofix_extra_bytes(True{}, n, u)) == True{} : Bool}

def q4_df_nofix_extra_covers_extra_lanes(n, u):
  L.nat_le_refl(Nat.mul(Nat.sub(n, 1n), u))

# promise: when DFlash2 is active, extra `df_nofix` bytes never exceed `unit` bytes for each extra lane `1..n`
# harm: over-charging `df_nofix_extra` (for example `n * unit` instead of `(n - 1) * unit`) wastes HBM
# catches: q4_df_nofix_extra_bytes multiplies by n instead of Nat.sub(n, 1n)
law q4_df_nofix_extra_within_extra_lanes:
  for +n: Nat
  for +u: Nat
  {Nat.is_le(q4_df_nofix_extra_bytes(True{}, n, u), Nat.mul(Nat.sub(n, 1n), u)) == True{} : Bool}

def q4_df_nofix_extra_within_extra_lanes(n, u):
  L.nat_le_refl(Nat.mul(Nat.sub(n, 1n), u))

# --- PLE staging prefix accumulation ---

# promise: accumulated PLE prefix row count covers `prefix + rows` without silent wrap
# harm: short prefix accumulation causes batched PLE slots to alias earlier slots' embeddings
# catches: q4_ple_prefix_add takes Nat.max instead of Nat.add
law q4_ple_prefix_add_covers:
  for +p: Nat
  for +r: Nat
  {Nat.is_le(Nat.add(p, r), q4_ple_prefix_add(p, r)) == True{} : Bool}

def q4_ple_prefix_add_covers(p, r):
  L.nat_le_refl(Nat.add(p, r))

# promise: accumulated PLE prefix row count adds no padding rows beyond `prefix + rows`
# harm: over-advancing prefix rows indexes past the packed PLE staging buffer
# catches: extra row added inside q4_ple_prefix_add
law q4_ple_prefix_add_within:
  for +p: Nat
  for +r: Nat
  {Nat.is_le(q4_ple_prefix_add(p, r), Nat.add(p, r)) == True{} : Bool}

def q4_ple_prefix_add_within(p, r):
  L.nat_le_refl(Nat.add(p, r))

# Next aligned pinned-staging offset after writing a packed PLE layer slice of `total_bytes` at `off`.
# Refused (`None` in Rust) on `u64` overflow.
# rusty-bends: total
def q4_ple_stage_next_off(+off: Nat, +total_bytes: Nat, +align: Nat) -> Nat:
  TB.align_up(Nat.add(off, total_bytes), align)

# promise: next PLE staging offset never overlaps `[off, off + total_bytes)`
# harm: overlapping pinned staging offsets corrupt queued PLE H2D transfers
# catches: total_bytes omitted in q4_ple_stage_next_off (returns off)
law q4_ple_stage_next_covers_span:
  for +o: Nat
  for +b: Nat
  for +a: Nat
  {Nat.is_le(Nat.add(o, b), q4_ple_stage_next_off(o, b, a)) == True{} : Bool}

def q4_ple_stage_next_covers_span(o, b, a):
  TB.align_up_never_shrinks(Nat.add(o, b), a)

# promise: next PLE staging offset is always aligned to positive `align`
# harm: unaligned H2D transfer offset fails Synapse alignment requirements
# catches: alignment rounding omitted in q4_ple_stage_next_off (returns Nat.add(o, b))
law q4_ple_stage_next_aligned:
  for +o: Nat
  for +b: Nat
  for +ap: Nat
  {Nat.mod(q4_ple_stage_next_off(o, b, 1n+ap), 1n+ap) == 0n : Nat}

def q4_ple_stage_next_aligned(o, b, ap):
  TB.align_up_is_multiple(Nat.add(o, b), ap)

# promise: alignment padding in `q4_ple_stage_next_off` never reaches `align` bytes (`next_off <= off + total_bytes + (align - 1)`).
# harm: over-padding pinned staging beyond `align - 1` bytes wastes staging capacity and falsely rejects valid allocations.
# catches: align_up rounds up by an extra align stride in q4_ple_stage_next_off
law q4_ple_stage_next_padding_bounded:
  for +o: Nat
  for +b: Nat
  for +a: Nat
  {Nat.is_le(q4_ple_stage_next_off(o, b, a), Nat.add(Nat.add(o, b), Nat.sub(a, 1n))) == True{} : Bool}

def q4_ple_stage_next_padding_bounded(o, b, a):
  match a:
    case 0n:
      %Equal.sym(Nat, Nat.add(Nat.add(o, b), 0n), Nat.add(o, b), L.nat_add_zero_r(Nat.add(o, b))) : {Nat.is_le(Nat.add(o, b), _) == True{} : Bool}
      L.nat_le_refl(Nat.add(o, b))
    case 1n+ap:
      +x = Nat.add(o, b)
      +hlt = TB.align_up_tight(x, ap)
      +hlt_succ = L.nat_lt_subst_r(TB.align_up(x, 1n+ap), Nat.add(x, 1n+ap), 1n+Nat.add(x, ap), L.nat_add_succ_r(x, ap), hlt)
      %Equal.sym(Nat, Nat.sub(ap, 0n), ap, L.nat_sub_zero_r(ap)) : {Nat.is_le(TB.align_up(x, 1n+ap), Nat.add(x, _)) == True{} : Bool}
      %L.nat_lt_succ_eq_le(TB.align_up(x, 1n+ap), Nat.add(x, ap)) : {_ == True{} : Bool}
      hlt_succ

# Whether advancing the pinned PLE staging cursor past `[off, off + total_bytes)` with alignment
# `align` fits within the staging buffer capacity `cap`. Refused (`None` in Rust) on `u64` overflow.
# rusty-bends: total
def q4_ple_stage_fits(+off: Nat, +total_bytes: Nat, +align: Nat, +cap: Nat) -> Bool:
  Nat.is_le(q4_ple_stage_next_off(off, total_bytes, align), cap)

# promise: when `q4_ple_stage_fits` succeeds, the aligned next offset stays at or below staging capacity `cap`.
# harm: advancing the staging cursor past `cap` corrupts out-of-bounds staging offsets on subsequent transfers.
# catches: q4_ple_stage_fits checks Nat.is_le(Nat.add(off, total_bytes), cap) ignoring alignment padding or returns True{} ignoring cap
law q4_ple_stage_fits_within_cap:
  for +o: Nat
  for +b: Nat
  for +a: Nat
  for +cap: Nat
  {Bool.or(Bool.not(q4_ple_stage_fits(o, b, a, cap)), Nat.is_le(q4_ple_stage_next_off(o, b, a), cap)) == True{} : Bool}

def q4_ple_stage_fits_within_cap(o, b, a, cap):
  q4l_or_not_self(Nat.is_le(q4_ple_stage_next_off(o, b, a), cap))

def q4l_ple_fits_span_aux(+o: Nat, +b: Nat, +a: Nat, +cap: Nat, bb: Bool, ebb: {bb == Nat.is_le(q4_ple_stage_next_off(o, b, a), cap) : Bool}) -> {Bool.or(Bool.not(q4_ple_stage_fits(o, b, a, cap)), Nat.is_le(Nat.add(o, b), cap)) == True{} : Bool}:
  match bb:
    case False{}:
      %ebb : {Bool.or(Bool.not(_), Nat.is_le(Nat.add(o, b), cap)) == True{} : Bool}
      {==}
    case True{}:
      +hspan = L.nat_le_trans(Nat.add(o, b), q4_ple_stage_next_off(o, b, a), cap, TB.align_up_never_shrinks(Nat.add(o, b), a), Equal.sym(Bool, True{}, Nat.is_le(q4_ple_stage_next_off(o, b, a), cap), ebb))
      q4l_or_r(Bool.not(q4_ple_stage_fits(o, b, a, cap)), Nat.is_le(Nat.add(o, b), cap), hspan)

# promise: when `q4_ple_stage_fits` succeeds, `[off, off + total_bytes)` lies wholly inside `[0, cap)`.
# harm: ignoring `total_bytes` inside `q4_ple_stage_fits` lets a PLE H2D write read/write past the staging buffer end.
# catches: q4_ple_stage_fits checks Nat.is_le(off, cap) and ignores total_bytes
law q4_ple_stage_fits_covers_span:
  for +o: Nat
  for +b: Nat
  for +a: Nat
  for +cap: Nat
  {Bool.or(Bool.not(q4_ple_stage_fits(o, b, a, cap)), Nat.is_le(Nat.add(o, b), cap)) == True{} : Bool}

def q4_ple_stage_fits_covers_span(o, b, a, cap):
  q4l_ple_fits_span_aux(o, b, a, cap, Nat.is_le(q4_ple_stage_next_off(o, b, a), cap), {==})

# promise: when `cap` is at least `q4_ple_stage_next_off(off, total_bytes, align)` (`cap = next_off + extra`), `q4_ple_stage_fits` admits the staging write.
# harm: rejecting capacities above exact fit (`==` instead of `<=`) breaks valid PLE staging budgets with headroom.
# catches: q4_ple_stage_fits uses Nat.is_eq(..., cap) instead of Nat.is_le(..., cap) or returns False{}
law q4_ple_stage_fits_allows_exact:
  for +o: Nat
  for +b: Nat
  for +a: Nat
  for +extra: Nat
  {q4_ple_stage_fits(o, b, a, Nat.add(q4_ple_stage_next_off(o, b, a), extra)) == True{} : Bool}

def q4_ple_stage_fits_allows_exact(o, b, a, extra):
  L.nat_add_le_r(q4_ple_stage_next_off(o, b, a), extra)

# --- Laws for sticky drain poison (`q4_drain_poison_next`) ---

# promise: once stream drain poison is set, subsequent operations keep the engine poisoned.
# harm: clearing poison on an unrelated step lets later requests overwrite pinned staging or reuse corrupted device state.
# catches: q4_drain_poison_next clears poisoned when drain_ok == True{}
law q4_drain_poison_sticky:
  for d: Bool
  {q4_drain_poison_next(True{}, d) == True{} : Bool}

def q4_drain_poison_sticky(d):
  {==}

# promise: any failed stream drain transitions the engine into the poisoned state.
# harm: ignoring a failed stream drain allows subsequent lanes to overwrite in-flight `stage_io` DMA transfers.
# catches: q4_drain_poison_next ignores drain_ok == False{} and returns poisoned unchanged
law q4_drain_poison_on_fail:
  for p: Bool
  {q4_drain_poison_next(p, False{}) == True{} : Bool}

def q4_drain_poison_on_fail(p):
  G.g_bool_or_true_r(p)

# promise: an unpoisoned engine whose stream drain succeeds stays unpoisoned.
# harm: false poison permanently locks the lane session after recoverable request errors.
# catches: q4_drain_poison_next unconditionally returns True{}
law q4_drain_poison_healthy:
  {q4_drain_poison_next(False{}, True{}) == False{} : Bool}

def q4_drain_poison_healthy():
  {==}

# --- Laws for batched fixed and per-lane speculative IO layout ---

# promise: fixed batched IO bytes cover `shared_bytes + n_lanes * per_lane_bytes` from the planned IO layout.
# harm: under-charging shared or per-lane fixed IO overflows the `CatOther` HBM arena during suballocation.
# catches: q4_lane_fixed_io_bytes drops n_lanes multiplier on per_lane_bytes or drops shared_bytes
law q4_lane_fixed_io_covers_layout:
  for +n: Nat
  for +sh: Nat
  for +pl: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(n, pl)), q4_lane_fixed_io_bytes(n, sh, pl)) == True{} : Bool}

def q4_lane_fixed_io_covers_layout(n, sh, pl):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, pl)))

# promise: fixed batched IO bytes add no phantom padding beyond `shared_bytes + n_lanes * per_lane_bytes`.
# harm: over-charging fixed batched IO diverges from shared suballocation and falsely rejects fitting loads.
# catches: q4_lane_fixed_io_bytes multiplies shared_bytes by n_lanes or adds an extra byte
law q4_lane_fixed_io_within_layout:
  for +n: Nat
  for +sh: Nat
  for +pl: Nat
  {Nat.is_le(q4_lane_fixed_io_bytes(n, sh, pl), Nat.add(sh, Nat.mul(n, pl))) == True{} : Bool}

def q4_lane_fixed_io_within_layout(n, sh, pl):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, pl)))

# promise: without an attached speculative drafter, speculative step IO reserves zero bytes across all lanes.
# harm: allocating speculative step IO buffers on K=0 loads wastes shared HBM.
# catches: q4_lane_spec_io_bytes ignores has_draft == False{}
law q4_lane_spec_io_zero_without_draft:
  for +n: Nat
  for +pl: Nat
  {q4_lane_spec_io_bytes(n, False{}, pl) == 0n : Nat}

def q4_lane_spec_io_zero_without_draft(n, pl):
  {==}

# promise: when a speculative drafter is attached, speculative step IO covers `n_lanes * per_lane_bytes` from the planned per-lane IO specs.
# harm: under-charging speculative step IO overflows the `CatOther` HBM arena when suballocating per-lane buffers.
# catches: q4_lane_spec_io_bytes drops n_lanes multiplier or returns 0n when has_draft == True{}
law q4_lane_spec_io_covers_layout:
  for +n: Nat
  for +pl: Nat
  {Nat.is_le(Nat.mul(n, pl), q4_lane_spec_io_bytes(n, True{}, pl)) == True{} : Bool}

def q4_lane_spec_io_covers_layout(n, pl):
  L.nat_le_refl(Nat.mul(n, pl))

# promise: when a speculative drafter is attached, speculative step IO adds no phantom padding beyond `n_lanes * per_lane_bytes`.
# harm: over-charging speculative step IO diverges from suballocation and falsely refuses large-context loads.
# catches: q4_lane_spec_io_bytes adds extra bytes beyond n_lanes * per_lane_bytes
law q4_lane_spec_io_within_layout:
  for +n: Nat
  for +pl: Nat
  {Nat.is_le(q4_lane_spec_io_bytes(n, True{}, pl), Nat.mul(n, pl)) == True{} : Bool}

def q4_lane_spec_io_within_layout(n, pl):
  L.nat_le_refl(Nat.mul(n, pl))

# ============================================================================
# 6. Verified active QSA context row extent
# ============================================================================

# Active context rows exposed to QSA recipes: `max(1, nch * chunk)` when `nch <= lmax / chunk`,
# clamped to `max(1, lmax)` otherwise so `nch * chunk` never overflows `u64`.
def q4_active_ctx_pick(fits: Bool, nch: Nat, chunk: Nat, lmax: Nat) -> Nat:
  match fits:
    case True{}:
      Nat.max(1n, Nat.mul(nch, chunk))
    case False{}:
      Nat.max(1n, lmax)

def q4_active_ctx_rows(+nch: Nat, +chunk: Nat, +lmax: Nat) -> Nat:
  match chunk:
    case 0n:
      1n
    case 1n+cp:
      q4_active_ctx_pick(Nat.is_le(nch, Nat.div(lmax, 1n+cp)), nch, 1n+cp, lmax)

def q4l_max_le_both.go(
  +a: Nat,
  +b: Nat,
  +c: Nat,
  ha: {Nat.is_le(a, c) == True{} : Bool},
  hb: {Nat.is_le(b, c) == True{} : Bool}
) -> {Nat.is_le(Nat.max(a, b), c) == True{} : Bool}:
  match a b:
    case 0n _:
      hb
    case 1n+ap 0n:
      ha
    case 1n+ap 1n+bp:
      match c:
        case 0n:
          L.bool_absurd({Nat.is_le(1n+Nat.max(ap, bp), 0n) == True{} : Bool}, ha)
        case 1n+cp:
          q4l_max_le_both.go(ap, bp, cp, ha, hb)

def q4l_max_le_both(
  a: Nat,
  b: Nat,
  c: Nat,
  ha: {Nat.is_le(a, c) == True{} : Bool},
  hb: {Nat.is_le(b, c) == True{} : Bool}
) -> {Nat.is_le(Nat.max(a, b), c) == True{} : Bool}:
  +a2 = {a : Nat}
  +b2 = {b : Nat}
  +c2 = {c : Nat}
  q4l_max_le_both.go(a2, b2, c2, ha, hb)

def q4l_act_pos_dec(
  b: Bool,
  +nch: Nat,
  +chunk: Nat,
  +lmax: Nat
) -> {Nat.is_le(1n, q4_active_ctx_pick(b, nch, chunk, lmax)) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_max_ge_l(1n, Nat.mul(nch, chunk))
    case False{}:
      L.nat_max_ge_l(1n, lmax)

# promise: active QSA context row extent is always at least 1 row
# harm: passing a zero row extent into QSA buffers and rotary kernels produces empty/invalid shapes
# catches: dropping the max(1n, ...) floor in q4_active_ctx_rows
law q4_active_ctx_rows_pos:
  for +nch: Nat
  for +chunk: Nat
  for +lmax: Nat
  {Nat.is_le(1n, q4_active_ctx_rows(nch, chunk, lmax)) == True{} : Bool}

def q4_active_ctx_rows_pos(nch, chunk, lmax):
  match chunk:
    case 0n:
      {==}
    case 1n+cp:
      q4l_act_pos_dec(Nat.is_le(nch, Nat.div(lmax, 1n+cp)), nch, 1n+cp, lmax)

def q4l_act_within_lmax_dec(
  +nch: Nat,
  +cp: Nat,
  +lm: Nat,
  b: Bool,
  eb: {b == Nat.is_le(nch, Nat.div(1n+lm, 1n+cp)) : Bool}
) -> {Nat.is_le(q4_active_ctx_pick(b, nch, 1n+cp, 1n+lm), 1n+lm) == True{} : Bool}:
  match b:
    case True{}:
      +hle_div = Equal.sym(Bool, True{}, Nat.is_le(nch, Nat.div(1n+lm, 1n+cp)), eb)
      +hmul = L.nat_mul_le_mono_r(nch, Nat.div(1n+lm, 1n+cp), 1n+cp, hle_div)
      +halign = L.nat_align_down_le(1n+lm, cp)
      +hmul_le = L.nat_le_trans(Nat.mul(nch, 1n+cp), Nat.mul(Nat.div(1n+lm, 1n+cp), 1n+cp), 1n+lm, hmul, halign)
      q4l_max_le_both(1n, Nat.mul(nch, 1n+cp), 1n+lm, L.nat_le_zero(lm), hmul_le)
    case False{}:
      q4l_max_le_both(1n, 1n+lm, 1n+lm, L.nat_le_zero(lm), L.nat_le_refl(1n+lm))

# promise: active QSA context row extent never exceeds positive capacity `lmax`
# harm: exceeding `lmax` over-allocates QSA step KV caches past planned HBM capacity and out-of-bounds rotary tables
# catches: dropping the lmax cap in q4_active_ctx_rows
law q4_active_ctx_rows_within_lmax:
  for +nch: Nat
  for +chunk: Nat
  for +lm: Nat
  {Nat.is_le(q4_active_ctx_rows(nch, chunk, 1n+lm), 1n+lm) == True{} : Bool}

def q4_active_ctx_rows_within_lmax(nch, chunk, lm):
  match chunk:
    case 0n:
      L.nat_le_zero(lm)
    case 1n+cp:
      q4l_act_within_lmax_dec(nch, cp, lm, Nat.is_le(nch, Nat.div(1n+lm, 1n+cp)), {==})

def q4l_act_covers_dec(
  b: Bool,
  +nch: Nat,
  +chunk: Nat,
  +lmax: Nat
) -> {Nat.is_le(Nat.min(Nat.mul(nch, chunk), lmax), q4_active_ctx_pick(b, nch, chunk, lmax)) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_le_trans(
        Nat.min(Nat.mul(nch, chunk), lmax),
        Nat.mul(nch, chunk),
        Nat.max(1n, Nat.mul(nch, chunk)),
        L.nat_min_le_l(Nat.mul(nch, chunk), lmax),
        L.nat_max_ge_r(1n, Nat.mul(nch, chunk))
      )
    case False{}:
      L.nat_le_trans(
        Nat.min(Nat.mul(nch, chunk), lmax),
        lmax,
        Nat.max(1n, lmax),
        L.nat_min_le_r(Nat.mul(nch, chunk), lmax),
        L.nat_max_ge_r(1n, lmax)
      )

# promise: active QSA context row extent covers `min(nch * chunk, lmax)` active cache rows
# harm: scanning fewer rows than `min(nch * chunk, lmax)` drops tail KV blocks and breaks token identity
# catches: returning a constant 1n or dropping nch * chunk in q4_active_ctx_rows
law q4_active_ctx_rows_covers_active:
  for +nch: Nat
  for +chunk: Nat
  for +lmax: Nat
  {Nat.is_le(Nat.min(Nat.mul(nch, chunk), lmax), q4_active_ctx_rows(nch, chunk, lmax)) == True{} : Bool}

def q4_active_ctx_rows_covers_active(nch, chunk, lmax):
  match chunk:
    case 0n:
      %Equal.sym(Nat, Nat.mul(nch, 0n), 0n, L.nat_mul_zero_r(nch)) : {Nat.is_le(Nat.min(_, lmax), 1n) == True{} : Bool}
      {==}
    case 1n+cp:
      q4l_act_covers_dec(Nat.is_le(nch, Nat.div(lmax, 1n+cp)), nch, 1n+cp, lmax)

def q4l_act_within_chunks_dec(
  +np: Nat,
  +cp: Nat,
  +lmax: Nat,
  b: Bool,
  eb: {b == Nat.is_le(1n+np, Nat.div(lmax, 1n+cp)) : Bool}
) -> {Nat.is_le(q4_active_ctx_pick(b, 1n+np, 1n+cp, lmax), Nat.mul(1n+np, 1n+cp)) == True{} : Bool}:
  match b:
    case True{}:
      +h1 = L.nat_mul_le_mono(1n, 1n+np, 1n, 1n+cp, L.nat_le_zero(np), L.nat_le_zero(cp))
      q4l_max_le_both(1n, Nat.mul(1n+np, 1n+cp), Nat.mul(1n+np, 1n+cp), h1, L.nat_le_refl(Nat.mul(1n+np, 1n+cp)))
    case False{}:
      +h1 = L.nat_mul_le_mono(1n, 1n+np, 1n, 1n+cp, L.nat_le_zero(np), L.nat_le_zero(cp))
      +hnot = Equal.sym(Bool, False{}, Nat.is_le(1n+np, Nat.div(lmax, 1n+cp)), eb)
      +hlt_div = G.g_nat_not_le_imp_lt(1n+np, Nat.div(lmax, 1n+cp), hnot)
      +hlt_sum = L.nat_split_lt(Nat.div(lmax, 1n+cp), Nat.mod(lmax, 1n+cp), 1n+np, cp, hlt_div, L.nat_mod_lt(lmax, cp))
      +hlt_lmax = L.nat_lt_subst_l(Nat.add(Nat.mul(Nat.div(lmax, 1n+cp), 1n+cp), Nat.mod(lmax, 1n+cp)), lmax, Nat.mul(1n+np, 1n+cp), L.nat_div_mod_r(lmax, cp), hlt_sum)
      +hle_lmax = L.nat_lt_imp_le(lmax, Nat.mul(1n+np, 1n+cp), hlt_lmax)
      q4l_max_le_both(1n, lmax, Nat.mul(1n+np, 1n+cp), h1, hle_lmax)

# promise: active QSA context row extent for positive `nch` and `chunk` never exceeds `nch * chunk`
# harm: over-sizing active QSA rows to `lmax` defeats active-chunk shrinking and degrades step throughput
# catches: returning lmax unconditionally and ignoring nch * chunk in q4_active_ctx_rows
law q4_active_ctx_rows_within_chunks:
  for +np: Nat
  for +cp: Nat
  for +lmax: Nat
  {Nat.is_le(q4_active_ctx_rows(1n+np, 1n+cp, lmax), Nat.mul(1n+np, 1n+cp)) == True{} : Bool}

def q4_active_ctx_rows_within_chunks(np, cp, lmax):
  q4l_act_within_chunks_dec(np, cp, lmax, Nat.is_le(1n+np, Nat.div(lmax, 1n+cp)), {==})
