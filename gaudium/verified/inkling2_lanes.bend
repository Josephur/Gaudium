# Inkling 2 parallel lanes (`--parallel N`): per-lane HBM accounting, multi-lane fit and
# shortfall, snapshot-gated prefix resume, routed MoE dispatch bounds, and lane admission.
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import lanes.bend as LN
import inkling2_reuse.bend as R
import inkling2_routed.bend as RO

# ============================================================================
# 1. Per-lane HBM arena accounting, multi-lane fit, and shortfall
# ============================================================================

# Per-lane KV arena bytes (`trunk_kv + drafter_kv`, where `drafter_kv` is `0` when no MTP
# drafter is attached). Refused (`None` in Rust) on u64 overflow.
# rusty-bends: total
def ikl_lane_kv_arena(+trunk_kv: Nat, +drafter_kv: Nat) -> Nat:
  Nat.add(trunk_kv, drafter_kv)

# Per-lane ring arena bytes: live trunk sliding/conv rings (`trunk_rings`) plus `snap_bytes`
# when prefix snapshot reuse is enabled (`snap_on == True{}`). Refused (`None` in Rust) on u64
# overflow.
# rusty-bends: total
def ikl_lane_ring_arena(+trunk_rings: Nat, snap_on: Bool, +snap_bytes: Nat) -> Nat:
  Nat.add(trunk_rings, Bool.pick(Nat, snap_on, snap_bytes, 0n))

# Per-lane I/O and drafter-scratch arena bytes (`mtp_scratch + io_bytes`). Refused (`None` in
# Rust) on u64 overflow.
# rusty-bends: total
def ikl_lane_io_arena(+mtp_scratch: Nat, +io_bytes: Nat) -> Nat:
  Nat.add(mtp_scratch, io_bytes)

# Total HBM bytes owned by one Inkling 2 lane across its KV arena (`trunk_kv + drafter_kv`), its
# ring arena (`trunk_rings + pick(snap_on, snap_bytes, 0)`), and its I/O arena (`mtp_scratch +
# io_bytes`). Refused (`None` in Rust) on u64 overflow.
# rusty-bends: total
def ikl_lane_bytes(
  +trunk_kv: Nat,
  +drafter_kv: Nat,
  +trunk_rings: Nat,
  snap_on: Bool,
  +snap_bytes: Nat,
  +mtp_scratch: Nat,
  +io_bytes: Nat
) -> Nat:
  Nat.add(
    Nat.add(trunk_kv, drafter_kv),
    Nat.add(
      Nat.add(trunk_rings, Bool.pick(Nat, snap_on, snap_bytes, 0n)),
      Nat.add(mtp_scratch, io_bytes)
    )
  )

# Total HBM bytes for `lanes` lanes of `lane_bytes` each beside `shared` shared bytes.
# Refused (`None` in Rust) on u64 overflow.
# rusty-bends: total
def ikl_lanes_total(+lanes: Nat, +lane_bytes: Nat, +shared: Nat) -> Nat:
  Nat.add(shared, Nat.mul(lanes, lane_bytes))

# Whether `lanes` lanes of `lane_bytes` each beside `shared` bytes fit within `usable` HBM bytes,
# evaluated without growth ops so large inputs cannot overflow.
def ikl_lanes_fit(+lanes: Nat, +lane_bytes: Nat, +shared: Nat, +usable: Nat) -> Bool:
  Bool.and(
    Nat.is_le(shared, usable),
    Bool.or(Nat.is_eq(lane_bytes, 0n), Nat.is_le(lanes, Nat.div(Nat.sub(usable, shared), lane_bytes)))
  )

# HBM shortfall beyond `usable` for `lanes` lanes (`0n` when the plan fits).
# Refused (`None` in Rust) on u64 overflow of the total bytes.
# rusty-bends: total
def ikl_lanes_shortfall(+lanes: Nat, +lane_bytes: Nat, +shared: Nat, +usable: Nat) -> Nat:
  Nat.sub(Nat.add(shared, Nat.mul(lanes, lane_bytes)), usable)

# ============================================================================
# 2. Per-lane prefix resume gating, routed plan capacity, and admission
# ============================================================================

# Picks how a lane resumes its prefill (`IrFresh`, `IrLive`, `IrSnap`). Requires at least
# `min_rows` shared prefix rows before taking over live or snapshot state, and when `snap_on` is
# False (per-lane snapshot copies are disabled), forces `r_snap` to zero so `IrSnap` can never be
# selected while live-ring resume (`IrLive`) remains active.
def ikl_pick_resume(
  snap_on: Bool,
  +min_rows: Nat,
  +r_live: Nat,
  hi_live: Nat,
  +r_snap: Nat,
  hi_snap: Nat,
  +slack: Nat
) -> R.IkResume:
  +live_rows = Bool.pick(Nat, Nat.is_le(min_rows, r_live), r_live, 0n)
  +snap_rows = Bool.pick(Nat, Bool.and(snap_on, Nat.is_le(min_rows, Nat.min(r_snap, r_live))), r_snap, 0n)
  R.ikr_pick(live_rows, hi_live, snap_rows, hi_snap, slack)

# Whether `k` experts per token over `total_rows` batched decode rows fit inside a routed expert
# dispatch plan buffer of `cap` i32 entries (`1 + 5 * k * total_rows <= cap`), evaluated without
# multiplication so large inputs cannot overflow.
def ikl_batch_routed_rows_ok(+k: Nat, +total_rows: Nat, +cap: Nat) -> Bool:
  +pair_cap = Nat.div(Nat.sub(cap, 1n), 5n)
  Bool.and(
    Nat.is_le(1n, cap),
    Bool.or(Nat.is_eq(k, 0n), Nat.is_le(total_rows, Nat.div(pair_cap, k)))
  )

# Whether an Inkling 2 load may serve multiple parallel lanes: requires lane admission enabled
# (`asked == True`), no active single-stream-only mode (`single_stream_only == False`), and
# either plain K=0 decode (`has_drafter == False`) or a lane-safe drafter
# (`drafter_lane_safe == True`).
def ikl_lanes_ok(
  asked: Bool,
  single_stream_only: Bool,
  has_drafter: Bool,
  drafter_lane_safe: Bool
) -> Bool:
  Bool.and(asked, Bool.and(Bool.not(single_stream_only), Bool.or(Bool.not(has_drafter), drafter_lane_safe)))

# Whether any single-stream-only Inkling 2 calibration, debug, or tensor-dump mode is active.
def ikl_single_stream_only(
  +fp8_calibrate: Bool,
  +draft_fp8_calibrate: Bool,
  +step_prefill: Bool,
  +verify_check: Nat,
  +dump_on: Bool,
  +mtp_dump_on: Bool
) -> Bool:
  Bool.or(
    fp8_calibrate,
    Bool.or(
      draft_fp8_calibrate,
      Bool.or(
        step_prefill,
        Bool.or(Bool.not(Nat.is_eq(verify_check, 0n)), Bool.or(dump_on, mtp_dump_on))
      )
    )
  )

# Whether an Inkling 2 load has any drafter attached (`has_kind` or a non-`LdNone` `LaneDrafter`).
def ikl_has_drafter(+has_kind: Bool, +d: LN.LaneDrafter) -> Bool:
  Bool.or(has_kind, Bool.not(LN.ln_ld_is_none(d)))

# Whether an Inkling 2 drafter configuration has lane-safe batched graphs (checkpoint MTP with batched steps).
def ikl_drafter_lane_safe(+has_kind: Bool, +draft_kind: LN.DraftKind, +d: LN.LaneDrafter) -> Bool:
  match has_kind draft_kind d:
    case True{} LN.DkMtp{} LN.LdBatched{}:
      True{}
    case _ _ _:
      False{}

# Full Inkling 2 parallel-lane admission gate: checks `--moe-lanes` (`asked`), single-stream-only
# calibration/debug modes, and drafter classification (`DraftKind` + `LaneDrafter`).
def ikl_lanes_admit(
  +asked: Bool,
  +fp8_calibrate: Bool,
  +draft_fp8_calibrate: Bool,
  +step_prefill: Bool,
  +verify_check: Nat,
  +dump_on: Bool,
  +mtp_dump_on: Bool,
  +has_kind: Bool,
  +draft_kind: LN.DraftKind,
  +d: LN.LaneDrafter
) -> Bool:
  ikl_lanes_ok(
    asked,
    ikl_single_stream_only(fp8_calibrate, draft_fp8_calibrate, step_prefill, verify_check, dump_on, mtp_dump_on),
    ikl_has_drafter(has_kind, d),
    ikl_drafter_lane_safe(has_kind, draft_kind, d)
  )

# Whether the engine is poisoned after a post-error stream drain attempt (`drain_ok == False`
# permanently poisons an engine instance until it is dropped).
def ikl_poison_next(was_poisoned: Bool, drain_ok: Bool) -> Bool:
  Bool.or(was_poisoned, Bool.not(drain_ok))

# Whether `HpuDevice::drop` may free HBM allocations and destroy stream handles before releasing
# and destroying the Synapse device context: only when every stream drained cleanly, no upper
# layer flagged undrained state, and no EDMA transfer may still be active.
def ikl_device_may_free(drained: Bool, undrained: Bool, edma_active: Bool) -> Bool:
  Bool.and(
    drained,
    Bool.and(Bool.not(undrained), Bool.not(edma_active))
  )

# Whether device teardown completed cleanly enough to hand back the card for reuse without
# operator intervention: memory/streams were safe to free, NIC cores quiesced cleanly, and both
# `synDeviceRelease` and `synDestroy` succeeded.
def ikl_card_handoff_ok(
  drained: Bool,
  undrained: Bool,
  cores_quiet: Bool,
  edma_active: Bool,
  release_ok: Bool,
  destroy_ok: Bool
) -> Bool:
  Bool.and(
    ikl_device_may_free(drained, undrained, edma_active),
    Bool.and(cores_quiet, Bool.and(release_ok, destroy_ok))
  )

# Effective device-free gate for card-queue unlock and stuck recheck: a recorded teardown failure
# refuses automatic unlock even when the device probe reports free.
def ikl_queue_unlock_ok(dev_free: Bool, teardown_failed: Bool) -> Bool:
  Bool.and(dev_free, Bool.not(teardown_failed))

# ============================================================================
# 3. Proof helpers (erased before Rust codegen)
# ============================================================================

def iklp_le_add_cancel_l(+k: Nat, +a: Nat, +b: Nat) -> {Nat.is_le(Nat.add(k, a), Nat.add(k, b)) == Nat.is_le(a, b) : Bool}:
  match k:
    case 0n:
      {==}
    case 1n+kp:
      iklp_le_add_cancel_l(kp, a, b)

def iklp_le_iff_sub_zero(+a: Nat, +b: Nat) -> {Nat.is_le(a, b) == Nat.is_eq(Nat.sub(a, b), 0n) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+bp: {==}
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp:
      iklp_le_iff_sub_zero(ap, bp)

def iklp_lt_imp_le_false(+a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(b, a) == False{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd({Nat.is_le(0n, 0n) == False{} : Bool}, h)
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.is_le(0n, 1n+ap) == False{} : Bool}, h)
    case 1n+ap 1n+bp:
      iklp_lt_imp_le_false(ap, bp, h)

def iklp_le_div_dec(+q: Nat, +rem: Nat, +bp: Nat, b: Bool, eb: {Nat.is_le(q, Nat.div(rem, 1n+bp)) == b : Bool}) -> {b == Nat.is_le(Nat.mul(q, 1n+bp), rem) : Bool}:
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
      +hle_false = iklp_lt_imp_le_false(rem, Nat.mul(q, 1n+bp), hlt_rem)
      Equal.sym(Bool, Nat.is_le(Nat.mul(q, 1n+bp), rem), False{}, hle_false)

def iklp_le_div_eq(+q: Nat, +rem: Nat, +bp: Nat) -> {Nat.is_le(q, Nat.div(rem, 1n+bp)) == Nat.is_le(Nat.mul(q, 1n+bp), rem) : Bool}:
  iklp_le_div_dec(q, rem, bp, Nat.is_le(q, Nat.div(rem, 1n+bp)), {==})

def iklp_mul_pos_le_eq(+a: Nat, +k: Nat, +cap: Nat) -> {Bool.or(Nat.is_eq(k, 0n), Nat.is_le(a, Nat.div(cap, k))) == Nat.is_le(Nat.mul(k, a), cap) : Bool}:
  match k:
    case 0n:
      Equal.sym(Bool, Nat.is_le(0n, cap), True{}, L.nat_le_zero(cap))
    case 1n+kp:
      %L.nat_mul_comm(a, 1n+kp) : {Nat.is_le(a, Nat.div(cap, 1n+kp)) == Nat.is_le(_, cap) : Bool}
      iklp_le_div_eq(a, cap, kp)

def iklp_fit_true(+n: Nat, +lb: Nat, +sh: Nat, +u: Nat, esh: {Nat.is_le(sh, u) == True{} : Bool}) -> {Bool.or(Nat.is_eq(lb, 0n), Nat.is_le(n, Nat.div(Nat.sub(u, sh), lb))) == Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u) : Bool}:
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
      %Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(n, 1n+bp)), Nat.add(sh, rem)), Nat.is_le(Nat.mul(n, 1n+bp), rem), iklp_le_add_cancel_l(sh, Nat.mul(n, 1n+bp), rem)) : {Nat.is_le(n, Nat.div(rem, 1n+bp)) == _ : Bool}
      iklp_le_div_eq(n, rem, bp)

def iklp_fit_dec(+n: Nat, +lb: Nat, +sh: Nat, +u: Nat, bsh: Bool, esh: {Nat.is_le(sh, u) == bsh : Bool}) -> {Bool.and(bsh, Bool.or(Nat.is_eq(lb, 0n), Nat.is_le(n, Nat.div(Nat.sub(u, sh), lb)))) == Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u) : Bool}:
  match bsh:
    case False{}:
      +hlt_sh = G.g_nat_not_le_imp_lt(sh, u, esh)
      +hlt_tot = L.nat_lt_le_trans(u, sh, Nat.add(sh, Nat.mul(n, lb)), hlt_sh, L.nat_add_le_r(sh, Nat.mul(n, lb)))
      +hle_false = iklp_lt_imp_le_false(u, Nat.add(sh, Nat.mul(n, lb)), hlt_tot)
      Equal.sym(Bool, Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u), False{}, hle_false)
    case True{}:
      iklp_fit_true(n, lb, sh, u, esh)

def iklp_fit_mono_dec(+n: Nat, +lb: Nat, +sh: Nat, +u: Nat, dec: Bool, edec: {Nat.is_le(Nat.add(sh, Nat.mul(1n+n, lb)), u) == dec : Bool}) -> {Bool.or(Bool.not(dec), Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u)) == True{} : Bool}:
  match dec:
    case False{}: {==}
    case True{}:
      +hstep = L.nat_add_le_mono(
        sh,
        sh,
        Nat.mul(n, lb),
        Nat.mul(1n+n, lb),
        L.nat_le_refl(sh),
        L.nat_mul_le_mono_r(n, 1n+n, lb, L.nat_lt_imp_le(n, 1n+n, L.nat_lt_succ_self(n)))
      )
      L.nat_le_trans(Nat.add(sh, Nat.mul(n, lb)), Nat.add(sh, Nat.mul(1n+n, lb)), u, hstep, edec)

def iklp_add_sub_eq_max(+a: Nat, +u: Nat) -> {Nat.add(u, Nat.sub(a, u)) == Nat.max(u, a) : Nat}:
  match a u:
    case 0n 0n: {==}
    case 0n 1n+up:
      L.nat_add_zero_r(1n+up)
    case 1n+ap 0n: {==}
    case 1n+ap 1n+up:
      +ih = iklp_add_sub_eq_max(ap, up)
      %ih : {1n+Nat.add(up, Nat.sub(ap, up)) == 1n+_ : Nat}
      {==}

def iklp_pick_live_safe_go(
  +rl: Nat,
  +hl: Nat,
  +sl: Nat,
  gt0: Bool,
  egt: {gt0 == Nat.is_gt(rl, 0n) : Bool},
  holds: Bool,
  eholds: {holds == R.ikr_holds(hl, rl, sl) : Bool},
  snap_usable: Bool,
  hw: {Bool.or(Bool.not(R.ikr_holds(hl, rl, sl)), Nat.is_le(hl, Nat.add(rl, sl))) == True{} : Bool}
) -> {Bool.or(Bool.not(R.ikr_is_live(R.ikr_pick_if(Bool.and(gt0, holds), snap_usable))), Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl)))) == True{} : Bool}:
  match gt0 holds snap_usable:
    case False{} _ False{}:
      {==}
    case False{} _ True{}:
      {==}
    case True{} False{} False{}:
      {==}
    case True{} False{} True{}:
      {==}
    case True{} True{} _:
      %egt : {Bool.and(_, Nat.is_le(hl, Nat.add(rl, sl))) == True{} : Bool}
      %Equal.sym(Bool, True{}, R.ikr_holds(hl, rl, sl), eholds) : {Bool.or(Bool.not(_), Nat.is_le(hl, Nat.add(rl, sl))) == True{} : Bool}
      hw

def iklp_pick_never_snap(+live: Bool) -> {Bool.and(R.ikr_is_snap(R.IrSnap{}), Bool.not(R.ikr_is_snap(R.ikr_pick_if(live, False{})))) == True{} : Bool}:
  match live:
    case True{}: {==}
    case False{}: {==}

def iklp_pick_snap_safe_go(
  +sr: Nat,
  +hs: Nat,
  +sl: Nat,
  live: Bool,
  gt0: Bool,
  egt: {gt0 == Nat.is_gt(sr, 0n) : Bool},
  holds: Bool,
  eholds: {holds == R.ikr_holds(hs, sr, sl) : Bool},
  hw: {Bool.or(Bool.not(R.ikr_holds(hs, sr, sl)), Nat.is_le(hs, Nat.add(sr, sl))) == True{} : Bool}
) -> {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick_if(live, Bool.and(gt0, holds)))), Bool.and(Nat.is_gt(sr, 0n), Nat.is_le(hs, Nat.add(sr, sl)))) == True{} : Bool}:
  match live gt0 holds:
    case True{} _ _:
      {==}
    case False{} False{} _:
      {==}
    case False{} True{} False{}:
      {==}
    case False{} True{} True{}:
      %egt : {Bool.and(_, Nat.is_le(hs, Nat.add(sr, sl))) == True{} : Bool}
      %Equal.sym(Bool, True{}, R.ikr_holds(hs, sr, sl), eholds) : {Bool.or(Bool.not(_), Nat.is_le(hs, Nat.add(sr, sl))) == True{} : Bool}
      hw

def iklp_plan_len_false(+k: Nat, +r: Nat, +cap: Nat, ecap: {Nat.is_le(1n, cap) == False{} : Bool}) -> {False{} == Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), cap) : Bool}:
  match cap:
    case 0n: {==}
    case 1n+cp:
      L.bool_absurd_tf({False{} == Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), 1n+cp) : Bool}, Equal.trans(Bool, True{}, Nat.is_le(0n, cp), False{}, Equal.sym(Bool, Nat.is_le(0n, cp), True{}, L.nat_le_zero(cp)), ecap))

def iklp_plan_len_true(+k: Nat, +r: Nat, +cap: Nat, ecap: {Nat.is_le(1n, cap) == True{} : Bool}) -> {Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(Nat.div(Nat.sub(cap, 1n), 5n), k))) == Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), cap) : Bool}:
  match cap:
    case 0n:
      L.bool_absurd({Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(0n, k))) == Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), 0n) : Bool}, ecap)
    case 1n+cp:
      %Equal.sym(Nat, Nat.sub(cp, 0n), cp, L.nat_sub_zero_r(cp)) : {Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(Nat.div(_, 5n), k))) == Nat.is_le(Nat.mul(5n, Nat.mul(k, r)), cp) : Bool}
      %L.nat_mul_comm(Nat.mul(k, r), 5n) : {Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(Nat.div(cp, 5n), k))) == Nat.is_le(_, cp) : Bool}
      Equal.trans(
        Bool,
        Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(Nat.div(cp, 5n), k))),
        Nat.is_le(Nat.mul(k, r), Nat.div(cp, 5n)),
        Nat.is_le(Nat.mul(Nat.mul(k, r), 5n), cp),
        iklp_mul_pos_le_eq(r, k, Nat.div(cp, 5n)),
        iklp_le_div_eq(Nat.mul(k, r), cp, 4n)
      )

def iklp_plan_len_dec(+k: Nat, +r: Nat, +cap: Nat, bcap: Bool, ecap: {Nat.is_le(1n, cap) == bcap : Bool}) -> {Bool.and(bcap, Bool.or(Nat.is_eq(k, 0n), Nat.is_le(r, Nat.div(Nat.div(Nat.sub(cap, 1n), 5n), k)))) == Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), cap) : Bool}:
  match bcap:
    case False{}:
      iklp_plan_len_false(k, r, cap, ecap)
    case True{}:
      iklp_plan_len_true(k, r, cap, ecap)

def iklp_or_not_self(b: Bool) -> {Bool.or(Bool.not(b), b) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

# ============================================================================
# 4. Laws
# ============================================================================

# promise: per-lane KV arena covers both trunk global KV and drafter state allocations.
# harm: omitting trunk or drafter KV bytes overflows the per-lane KV arenas during device open.
# catches: drafter_kv dropped from ikl_lane_kv_arena
law ikl_lane_kv_arena_covers:
  for +tkv: Nat
  for +dkv: Nat
  {Nat.is_le(Nat.add(tkv, dkv), ikl_lane_kv_arena(tkv, dkv)) == True{} : Bool}

def ikl_lane_kv_arena_covers(tkv, dkv):
  L.nat_le_refl(Nat.add(tkv, dkv))

# promise: per-lane KV arena charges no phantom bytes beyond trunk_kv + drafter_kv.
# harm: over-charging per-lane KV bytes rejects multi-lane configurations that fit HBM.
# catches: adding an extra byte or doubling trunk_kv in ikl_lane_kv_arena
law ikl_lane_kv_arena_within:
  for +tkv: Nat
  for +dkv: Nat
  {Nat.is_le(ikl_lane_kv_arena(tkv, dkv), Nat.add(tkv, dkv)) == True{} : Bool}

def ikl_lane_kv_arena_within(tkv, dkv):
  L.nat_le_refl(Nat.add(tkv, dkv))

# promise: per-lane ring arena without snapshots covers the live trunk sliding/conv rings.
# harm: dropping trunk_rings overflows `ik_ring_l*` arena suballocations.
# catches: ikl_lane_ring_arena returns 0n or drops trunk_rings when snap_on == False{}
law ikl_lane_ring_arena_nosnap_covers:
  for +tr: Nat
  for +sb: Nat
  {Nat.is_le(tr, ikl_lane_ring_arena(tr, False{}, sb)) == True{} : Bool}

def ikl_lane_ring_arena_nosnap_covers(tr, sb):
  %Equal.sym(Nat, Nat.add(tr, 0n), tr, L.nat_add_zero_r(tr)) : {Nat.is_le(tr, _) == True{} : Bool}
  L.nat_le_refl(tr)

# promise: per-lane ring arena with snapshots disabled adds zero snapshot bytes beyond trunk_rings.
# harm: charging snapshot bytes when snap_on is False{} wastes HBM and drifts from `ik_ring_l*` suballocation.
# catches: snap_bytes added even when snap_on == False{} in ikl_lane_ring_arena
law ikl_lane_ring_arena_nosnap_within:
  for +tr: Nat
  for +sb: Nat
  {Nat.is_le(ikl_lane_ring_arena(tr, False{}, sb), tr) == True{} : Bool}

def ikl_lane_ring_arena_nosnap_within(tr, sb):
  %Equal.sym(Nat, Nat.add(tr, 0n), tr, L.nat_add_zero_r(tr)) : {Nat.is_le(_, tr) == True{} : Bool}
  L.nat_le_refl(tr)

# promise: per-lane ring arena with snapshots enabled covers live trunk rings plus planned snapshot bytes.
# harm: omitting snap_bytes overflows `ik_ring_l*` when suballocating snapshot ring copies.
# catches: snap_bytes ignored when snap_on == True{} in ikl_lane_ring_arena
law ikl_lane_ring_arena_snap_covers:
  for +tr: Nat
  for +sb: Nat
  {Nat.is_le(Nat.add(tr, sb), ikl_lane_ring_arena(tr, True{}, sb)) == True{} : Bool}

def ikl_lane_ring_arena_snap_covers(tr, sb):
  L.nat_le_refl(Nat.add(tr, sb))

# promise: per-lane ring arena with snapshots enabled adds no phantom bytes beyond trunk_rings + snap_bytes.
# harm: over-charging snapshot ring capacity wastes HBM and falsely disables prefix snapshots or refuses lanes.
# catches: doubling snap_bytes or adding an extra byte in ikl_lane_ring_arena when snap_on == True{}
law ikl_lane_ring_arena_snap_within:
  for +tr: Nat
  for +sb: Nat
  {Nat.is_le(ikl_lane_ring_arena(tr, True{}, sb), Nat.add(tr, sb)) == True{} : Bool}

def ikl_lane_ring_arena_snap_within(tr, sb):
  L.nat_le_refl(Nat.add(tr, sb))

# promise: per-lane I/O arena covers both drafter per-lane scratch and per-slot decode I/O buffers.
# harm: omitting mtp_scratch or io_bytes overflows `ik_lane_io_l*` suballocations.
# catches: mtp_scratch or io_bytes dropped in ikl_lane_io_arena
law ikl_lane_io_arena_covers:
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(ms, io), ikl_lane_io_arena(ms, io)) == True{} : Bool}

def ikl_lane_io_arena_covers(ms, io):
  L.nat_le_refl(Nat.add(ms, io))

# promise: per-lane I/O arena adds no phantom bytes beyond mtp_scratch + io_bytes.
# harm: over-charging per-lane I/O bytes drifts from `ik_lane_io_l*` allocation.
# catches: adding an extra byte or doubling io_bytes in ikl_lane_io_arena
law ikl_lane_io_arena_within:
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(ikl_lane_io_arena(ms, io), Nat.add(ms, io)) == True{} : Bool}

def ikl_lane_io_arena_within(ms, io):
  L.nat_le_refl(Nat.add(ms, io))

# promise: a lane without prefix snapshot adds zero snapshot bytes beyond its KV, live trunk ring, and I/O buffers.
# harm: charging snapshot bytes when prefix snapshot is disabled wastes HBM and falsely refuses multi-lane configurations that fit.
# catches: snap_bytes added even when snap_on is False{} in ikl_lane_bytes
law ikl_lane_bytes_nosnap_within:
  for +tkv: Nat
  for +dkv: Nat
  for +tr: Nat
  for +sb: Nat
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(ikl_lane_bytes(tkv, dkv, tr, False{}, sb, ms, io), Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io)))) == True{} : Bool}

def ikl_lane_bytes_nosnap_within(tkv, dkv, tr, sb, ms, io):
  %Equal.sym(Nat, Nat.add(tr, 0n), tr, L.nat_add_zero_r(tr)) : {Nat.is_le(Nat.add(Nat.add(tkv, dkv), Nat.add(_, Nat.add(ms, io))), Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io)))) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io))))

# promise: a lane without prefix snapshot reserves at least its KV, live trunk ring, and I/O buffers.
# harm: dropping any per-lane buffer lets lanes alias or overflow HBM.
# catches: mtp_scratch dropped when snap_on is False{} in ikl_lane_bytes
law ikl_lane_bytes_nosnap_holds:
  for +tkv: Nat
  for +dkv: Nat
  for +tr: Nat
  for +sb: Nat
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io))), ikl_lane_bytes(tkv, dkv, tr, False{}, sb, ms, io)) == True{} : Bool}

def ikl_lane_bytes_nosnap_holds(tkv, dkv, tr, sb, ms, io):
  %Equal.sym(Nat, Nat.add(tr, 0n), tr, L.nat_add_zero_r(tr)) : {Nat.is_le(Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io))), Nat.add(Nat.add(tkv, dkv), Nat.add(_, Nat.add(ms, io)))) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(tkv, dkv), Nat.add(tr, Nat.add(ms, io))))

# promise: a lane with prefix snapshot reserves at least its base KV/ring/I/O buffers plus the planned snapshot bytes.
# harm: omitting snap_bytes lets prefix restore overwrite live state or overflow HBM.
# catches: snap_bytes omitted when snap_on is True{} in ikl_lane_bytes
law ikl_lane_bytes_snap_holds:
  for +tkv: Nat
  for +dkv: Nat
  for +tr: Nat
  for +sb: Nat
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(Nat.add(tkv, dkv), Nat.add(Nat.add(tr, sb), Nat.add(ms, io))), ikl_lane_bytes(tkv, dkv, tr, True{}, sb, ms, io)) == True{} : Bool}

def ikl_lane_bytes_snap_holds(tkv, dkv, tr, sb, ms, io):
  L.nat_le_refl(Nat.add(Nat.add(tkv, dkv), Nat.add(Nat.add(tr, sb), Nat.add(ms, io))))

# promise: a lane with prefix snapshot charges at most its base KV/ring/I/O buffers plus the planned snapshot bytes.
# harm: charging phantom bytes beyond snap_bytes wastes HBM and falsely refuses multi-lane configurations that fit.
# catches: snap_bytes counted twice when snap_on is True{} in ikl_lane_bytes
law ikl_lane_bytes_snap_within:
  for +tkv: Nat
  for +dkv: Nat
  for +tr: Nat
  for +sb: Nat
  for +ms: Nat
  for +io: Nat
  {Nat.is_le(ikl_lane_bytes(tkv, dkv, tr, True{}, sb, ms, io), Nat.add(Nat.add(tkv, dkv), Nat.add(Nat.add(tr, sb), Nat.add(ms, io)))) == True{} : Bool}

def ikl_lane_bytes_snap_within(tkv, dkv, tr, sb, ms, io):
  L.nat_le_refl(Nat.add(Nat.add(tkv, dkv), Nat.add(Nat.add(tr, sb), Nat.add(ms, io))))

# promise: the verified per-lane KV, ring, and I/O arena sizes reconcile identically with `ikl_lane_bytes`.
# harm: diverging arena sizes from `ikl_lane_bytes` causes HBM over-subscription or unexpected arena exhaustion at load.
# catches: ikl_lane_ring_arena omits snap_bytes while ikl_lane_bytes includes it (or vice versa)
law ikl_lane_arenas_conserve_total:
  for +tkv: Nat
  for +dkv: Nat
  for +tr: Nat
  for so: Bool
  for +sb: Nat
  for +ms: Nat
  for +io: Nat
  {Nat.add(
    ikl_lane_kv_arena(tkv, dkv),
    Nat.add(
      ikl_lane_ring_arena(tr, so, sb),
      ikl_lane_io_arena(ms, io)
    )
  ) == ikl_lane_bytes(tkv, dkv, tr, so, sb, ms, io) : Nat}

def ikl_lane_arenas_conserve_total(tkv, dkv, tr, so, sb, ms, io):
  match so:
    case True{}: {==}
    case False{}: {==}

# promise: the multi-lane HBM total covers both shared buffers and every lane's footprint.
# harm: undercounting shared buffers or lanes lets an over-subscribed load run out of HBM.
# catches: shared bytes omitted from ikl_lanes_total
law ikl_lanes_total_holds:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), ikl_lanes_total(n, lb, sh)) == True{} : Bool}

def ikl_lanes_total_holds(n, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, lb)))

# promise: the multi-lane HBM total charges no more than the shared buffers plus lanes times per-lane bytes.
# harm: overcounting multi-lane bytes falsely refuses lane counts that fit HBM.
# catches: lane_bytes added unconditionally even when lanes == 0
law ikl_lanes_total_within:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(ikl_lanes_total(n, lb, sh), Nat.add(sh, Nat.mul(n, lb))) == True{} : Bool}

def ikl_lanes_total_within(n, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(n, lb)))

# promise: ikl_lanes_fit agrees over Nat with whether ikl_lanes_total(n, lane_bytes, shared) fits within usable HBM.
# harm: mismatching the division check and total footprint either admits an HBM-overflowing lane count or rejects one that fits.
# catches: shared <= usable guard omitted before subtracting shared from usable
law ikl_lanes_fit_matches_total:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {ikl_lanes_fit(n, lb, sh, u) == Nat.is_le(ikl_lanes_total(n, lb, sh), u) : Bool}

def ikl_lanes_fit_matches_total(n, lb, sh, u):
  iklp_fit_dec(n, lb, sh, u, Nat.is_le(sh, u), {==})

# promise: adding another lane never turns a non-fitting plan into a fitting one.
# harm: non-monotone fit checks can admit a larger lane count after rejecting a smaller one.
# catches: positive-lane check added to fit, rejecting 0 lanes when 1 lane fits
law ikl_lanes_fit_monotone:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {Bool.or(Bool.not(ikl_lanes_fit(1n+n, lb, sh, u)), ikl_lanes_fit(n, lb, sh, u)) == True{} : Bool}

def ikl_lanes_fit_monotone(n, lb, sh, u):
  %Equal.sym(Bool, ikl_lanes_fit(1n+n, lb, sh, u), Nat.is_le(Nat.add(sh, Nat.mul(1n+n, lb)), u), iklp_fit_dec(1n+n, lb, sh, u, Nat.is_le(sh, u), {==})) : {Bool.or(Bool.not(_), ikl_lanes_fit(n, lb, sh, u)) == True{} : Bool}
  %Equal.sym(Bool, ikl_lanes_fit(n, lb, sh, u), Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u), iklp_fit_dec(n, lb, sh, u, Nat.is_le(sh, u), {==})) : {Bool.or(Bool.not(Nat.is_le(Nat.add(sh, Nat.mul(1n+n, lb)), u)), _) == True{} : Bool}
  iklp_fit_mono_dec(n, lb, sh, u, Nat.is_le(Nat.add(sh, Nat.mul(1n+n, lb)), u), {==})

# promise: a lane plan fits if and only if its reported shortfall is zero.
# harm: refusing a plan with zero shortfall or accepting one with a positive deficit hides HBM exhaustion.
# catches: strict less-than used in ikl_lanes_fit instead of <= usable
law ikl_lanes_fit_iff_no_shortfall:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {ikl_lanes_fit(n, lb, sh, u) == Nat.is_eq(ikl_lanes_shortfall(n, lb, sh, u), 0n) : Bool}

def ikl_lanes_fit_iff_no_shortfall(n, lb, sh, u):
  Equal.trans(
    Bool,
    ikl_lanes_fit(n, lb, sh, u),
    Nat.is_le(Nat.add(sh, Nat.mul(n, lb)), u),
    Nat.is_eq(ikl_lanes_shortfall(n, lb, sh, u), 0n),
    iklp_fit_dec(n, lb, sh, u, Nat.is_le(sh, u), {==}),
    iklp_le_iff_sub_zero(Nat.add(sh, Nat.mul(n, lb)), u)
  )

# promise: adding the reported shortfall to usable HBM recovers the maximum of usable HBM and total required HBM.
# harm: miscomputing shortfall leaves operators without the exact byte deficit needed to resize context or lanes.
# catches: subtraction operands reversed (usable - total instead of total - usable)
law ikl_lanes_shortfall_conserved:
  for +n: Nat
  for +lb: Nat
  for +sh: Nat
  for +u: Nat
  {Nat.add(u, ikl_lanes_shortfall(n, lb, sh, u)) == Nat.max(u, ikl_lanes_total(n, lb, sh)) : Nat}

def ikl_lanes_shortfall_conserved(n, lb, sh, u):
  iklp_add_sub_eq_max(Nat.add(sh, Nat.mul(n, lb)), u)

# promise: when per-lane prefix snapshot is disabled, resume selection never chooses IrSnap (and ikr_is_snap classifies IrSnap truthfully).
# harm: choosing IrSnap without a snapshot buffer would restore from missing or dangling device memory.
# catches: snap_on flag ignored when gating r_snap, or ikr_is_snap returning False unconditionally
law ikl_pick_resume_never_snap_when_off:
  for +m: Nat
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_snap(R.IrSnap{}), Bool.not(R.ikr_is_snap(ikl_pick_resume(False{}, m, rl, hl, rs, hs, sl)))) == True{} : Bool}

def ikl_pick_resume_never_snap_when_off(m, rl, hl, rs, hs, sl):
  +lr = Bool.pick(Nat, Nat.is_le(m, rl), rl, 0n)
  iklp_pick_never_snap(R.ikr_usable(lr, hl, sl))

def iklp_pick_zero(b: Bool) -> {Bool.pick(Nat, b, 0n, 0n) == 0n : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

def iklp_pick_none_fresh_sr(+sr: Nat, +hl: Nat, +hs: Nat, +sl: Nat) -> {R.ikr_pick(0n, hl, sr, hs, sl) == R.IrFresh{} : R.IkResume}:
  match sr:
    case 0n: {==}
    case 1n+_: {==}

# promise: a prompt sharing zero prefix rows with the card's held rows always resumes fresh at position 0.
# harm: resuming live or snapshot rings with zero shared rows skips or corrupts uncached prefix state.
# catches: ikr_usable or r_live == 0 check bypassed in ikl_pick_resume
law ikl_pick_resume_none_fresh:
  for so: Bool
  for +m: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {ikl_pick_resume(so, m, 0n, hl, rs, hs, sl) == R.IrFresh{} : R.IkResume}

def ikl_pick_resume_none_fresh(so, m, hl, rs, hs, sl):
  %Equal.sym(Nat, Bool.pick(Nat, Nat.is_le(m, 0n), 0n, 0n), 0n, iklp_pick_zero(Nat.is_le(m, 0n))) : {R.ikr_pick(_, hl, Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, 0n))), rs, 0n), hs, sl) == R.IrFresh{} : R.IkResume}
  +sr = Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, 0n))), rs, 0n)
  iklp_pick_none_fresh_sr(sr, hl, hs, sl)

def iklp_pick_not_live(+snap_flag: Bool) -> {R.ikr_is_live(R.ikr_pick_if(False{}, snap_flag)) == False{} : Bool}:
  match snap_flag:
    case True{}: {==}
    case False{}: {==}

def iklp_live_safe_dec(
  so: Bool,
  +m: Nat,
  +rl: Nat,
  +hl: Nat,
  +rs: Nat,
  +hs: Nat,
  +sl: Nat,
  b: Bool,
  eb: {Nat.is_le(m, rl) == b : Bool}
) -> {Bool.and(R.ikr_is_live(R.IrLive{}), Bool.or(Bool.not(R.ikr_is_live(ikl_pick_resume(so, m, rl, hl, rs, hs, sl))), Bool.and(Nat.is_le(m, rl), Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl)))))) == True{} : Bool}:
  match b:
    case False{}:
      %Equal.sym(Bool, Nat.is_le(m, rl), False{}, eb) : {Bool.or(Bool.not(R.ikr_is_live(R.ikr_pick(Bool.pick(Nat, _, rl, 0n), hl, Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, rl))), rs, 0n), hs, sl))), Bool.and(_, Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl))))) == True{} : Bool}
      +sr = Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, rl))), rs, 0n)
      %Equal.sym(Bool, R.ikr_is_live(R.ikr_pick_if(False{}, R.ikr_usable(R.ikr_snap_rows(sr, 0n), hs, sl))), False{}, iklp_pick_not_live(R.ikr_usable(R.ikr_snap_rows(sr, 0n), hs, sl))) : {Bool.or(Bool.not(_), False{}) == True{} : Bool}
      {==}
    case True{}:
      +hm = eb
      +sr = Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, rl))), rs, 0n)
      +su = R.ikr_usable(R.ikr_snap_rows(sr, rl), hs, sl)
      %Equal.sym(Bool, Nat.is_le(m, rl), True{}, hm) : {Bool.or(Bool.not(R.ikr_is_live(R.ikr_pick(Bool.pick(Nat, _, rl, 0n), hl, sr, hs, sl))), Bool.and(_, Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl))))) == True{} : Bool}
      iklp_pick_live_safe_go(rl, hl, sl, Nat.is_gt(rl, 0n), {==}, R.ikr_holds(hl, rl, sl), {==}, su, R.ikr_holds_within(hl, rl, sl))

# promise: choosing live-ring resume requires meeting min_rows, positive resumed rows, and rings still holding every window/conv row within slack (hi_live <= r_live + slack).
# harm: resuming below min_rows or from overwritten live rings corrupts sliding/conv state and diverges from a fresh prefill.
# catches: min_rows check, slack bound hi_live - r_live <= slack, or r_live > 0 dropped from ikl_pick_resume
law ikl_pick_resume_live_safe:
  for so: Bool
  for +m: Nat
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_live(R.IrLive{}), Bool.or(Bool.not(R.ikr_is_live(ikl_pick_resume(so, m, rl, hl, rs, hs, sl))), Bool.and(Nat.is_le(m, rl), Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl)))))) == True{} : Bool}

def ikl_pick_resume_live_safe(so, m, rl, hl, rs, hs, sl):
  iklp_live_safe_dec(so, m, rl, hl, rs, hs, sl, Nat.is_le(m, rl), {==})

def iklp_pick_snap_off(+live: Bool) -> {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick_if(live, False{}))), False{}) == True{} : Bool}:
  match live:
    case True{}: {==}
    case False{}: {==}

def iklp_snap_safe_dec(
  +m: Nat,
  +rl: Nat,
  +hl: Nat,
  +rs: Nat,
  +hs: Nat,
  +sl: Nat,
  bsm: Bool,
  +ebsm: {Nat.is_le(m, Nat.min(rs, rl)) == bsm : Bool}
) -> {Bool.or(Bool.not(R.ikr_is_snap(ikl_pick_resume(True{}, m, rl, hl, rs, hs, sl))), Bool.and(Nat.is_le(m, Nat.min(rs, rl)), Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl))))) == True{} : Bool}:
  match bsm:
    case False{}:
      %Equal.sym(Bool, Nat.is_le(m, Nat.min(rs, rl)), False{}, ebsm) : {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick(Bool.pick(Nat, Nat.is_le(m, rl), rl, 0n), hl, Bool.pick(Nat, _, rs, 0n), hs, sl))), Bool.and(_, Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl))))) == True{} : Bool}
      +lr = Bool.pick(Nat, Nat.is_le(m, rl), rl, 0n)
      iklp_pick_snap_off(R.ikr_usable(lr, hl, sl))
    case True{}:
      +hlm = L.nat_le_trans(m, Nat.min(rs, rl), rl, ebsm, L.nat_min_le_r(rs, rl))
      %Equal.sym(Bool, Nat.is_le(m, Nat.min(rs, rl)), True{}, ebsm) : {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick(Bool.pick(Nat, Nat.is_le(m, rl), rl, 0n), hl, Bool.pick(Nat, _, rs, 0n), hs, sl))), Bool.and(_, Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(m, rl), True{}, hlm) : {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick(Bool.pick(Nat, _, rl, 0n), hl, rs, hs, sl))), Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl)))) == True{} : Bool}
      +sr = {Nat.min(rs, rl) : Nat}
      iklp_pick_snap_safe_go(sr, hs, sl, R.ikr_usable(rl, hl, sl), Nat.is_gt(sr, 0n), {==}, R.ikr_holds(hs, sr, sl), {==}, R.ikr_holds_within(hs, sr, sl))

# promise: choosing snapshot resume requires snapshot copies enabled, bounded overlap meeting min_rows and above zero, and an intact snapshot within slack (hi_snap <= min(r_snap, r_live) + slack).
# harm: restoring a below-min or overwritten snapshot corrupts prefix state or reads dangling device memory.
# catches: snap_on guard, min_rows check, or ikr_snap_rows / slack check omitted in ikl_pick_resume
law ikl_pick_resume_snap_safe:
  for so: Bool
  for +m: Nat
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_snap(R.IrSnap{}), Bool.or(Bool.not(R.ikr_is_snap(ikl_pick_resume(so, m, rl, hl, rs, hs, sl))), Bool.and(so, Bool.and(Nat.is_le(m, Nat.min(rs, rl)), Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl))))))) == True{} : Bool}

def ikl_pick_resume_snap_safe(so, m, rl, hl, rs, hs, sl):
  match so:
    case False{}:
      iklp_pick_snap_off(R.ikr_usable(Bool.pick(Nat, Nat.is_le(m, rl), rl, 0n), hl, sl))
    case True{}:
      iklp_snap_safe_dec(m, rl, hl, rs, hs, sl, Nat.is_le(m, Nat.min(rs, rl)), {==})

def iklp_min_self(+n: Nat) -> {Nat.min(n, n) == n : Nat}:
  match n:
    case 0n:
      {==}
    case 1n+np:
      %Equal.sym(Nat, Nat.min(np, np), np, iklp_min_self(np)) : {1n+_ == 1n+np : Nat}
      {==}

def iklp_ge1_imp_gt0(+x: Nat, h: {Nat.is_le(1n, x) == True{} : Bool}) -> {Nat.is_gt(x, 0n) == True{} : Bool}:
  match x:
    case 0n:
      L.bool_absurd({Nat.is_gt(0n, 0n) == True{} : Bool}, h)
    case 1n+_:
      {==}

def iklp_holds_over_slack(+r: Nat, +sl: Nat) -> {R.ikr_holds(Nat.add(r, 1n+sl), r, sl) == False{} : Bool}:
  %Equal.sym(Nat, Nat.sub(Nat.add(r, 1n+sl), r), 1n+sl, L.nat_add_sub_cancel_l(r, 1n+sl)) : {Nat.is_le(_, sl) == False{} : Bool}
  iklp_lt_imp_le_false(sl, 1n+sl, L.nat_lt_succ_self(sl))

def iklp_le_min_add_succ_false.go(+rl: Nat, +gap: Nat, +rs: Nat, b: Bool, eb: {Nat.is_le(Nat.add(rl, 1n+gap), Nat.min(rs, rl)) == b : Bool}) -> {Nat.is_le(Nat.add(rl, 1n+gap), Nat.min(rs, rl)) == False{} : Bool}:
  match b:
    case False{}:
      eb
    case True{}:
      +hle_rl = L.nat_le_trans(Nat.add(rl, 1n+gap), Nat.min(rs, rl), rl, eb, L.nat_min_le_r(rs, rl))
      L.bool_absurd_tf({Nat.is_le(Nat.add(rl, 1n+gap), Nat.min(rs, rl)) == False{} : Bool}, Equal.trans(Bool, True{}, Nat.is_le(Nat.add(rl, 1n+gap), rl), False{}, Equal.sym(Bool, Nat.is_le(Nat.add(rl, 1n+gap), rl), True{}, hle_rl), G.g_nat_le_add_succ_false(rl, gap)))

def iklp_le_min_add_succ_false(+rl: Nat, +gap: Nat, +rs: Nat) -> {Nat.is_le(Nat.add(rl, 1n+gap), Nat.min(rs, rl)) == False{} : Bool}:
  iklp_le_min_add_succ_false.go(rl, gap, rs, Nat.is_le(Nat.add(rl, 1n+gap), Nat.min(rs, rl)), {==})

def iklp_sub_self(+n: Nat) -> {Nat.sub(n, n) == 0n : Nat}:
  match n:
    case 0n: {==}
    case 1n+np:
      iklp_sub_self(np)

def iklp_resume_admits_pos(
  so: Bool,
  +m: Nat,
  +r: Nat,
  +rs: Nat,
  +hs: Nat,
  +slp: Nat,
  hm: {Nat.is_le(m, r) == True{} : Bool},
  hgt: {Nat.is_gt(r, 0n) == True{} : Bool}
) -> {Bool.or(
  R.ikr_is_live(ikl_pick_resume(so, m, r, r, rs, hs, 1n+slp)),
  R.ikr_is_snap(ikl_pick_resume(so, m, r, r, rs, hs, 1n+slp))
) == True{} : Bool}:
  %Equal.sym(Bool, Nat.is_le(m, r), True{}, hm) : {Bool.or(R.ikr_is_live(R.ikr_pick(Bool.pick(Nat, _, r, 0n), r, Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), hs, 1n+slp)), R.ikr_is_snap(R.ikr_pick(Bool.pick(Nat, _, r, 0n), r, Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), hs, 1n+slp))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_gt(r, 0n), True{}, hgt) : {Bool.or(R.ikr_is_live(R.ikr_pick_if(Bool.and(_, Nat.is_le(Nat.sub(r, r), 1n+slp)), R.ikr_usable(R.ikr_snap_rows(Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), r), hs, 1n+slp))), R.ikr_is_snap(R.ikr_pick_if(Bool.and(_, Nat.is_le(Nat.sub(r, r), 1n+slp)), R.ikr_usable(R.ikr_snap_rows(Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), r), hs, 1n+slp)))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(r, r), 0n, iklp_sub_self(r)) : {Bool.or(R.ikr_is_live(R.ikr_pick_if(Nat.is_le(_, 1n+slp), R.ikr_usable(R.ikr_snap_rows(Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), r), hs, 1n+slp))), R.ikr_is_snap(R.ikr_pick_if(Nat.is_le(_, 1n+slp), R.ikr_usable(R.ikr_snap_rows(Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, r))), rs, 0n), r), hs, 1n+slp)))) == True{} : Bool}
  {==}

# promise: an eligible prompt with positive live rows (`r_live > 0`) matching at least `min_rows` live held rows (`r_live >= min_rows`), zero overwrite past the match point, and positive ring slack resumes (`IrLive` or `IrSnap`) for any snapshot row/held counts (including `r_snap == 0`), rather than forcing `IrFresh`.
# harm: a degenerate resume rule that refuses the `r_live == min_rows` boundary or returns `IrFresh` (including when `r_snap == 0` in live-only mode) silently disables prefix caching across lanes.
# catches: ikl_pick_resume uses Nat.is_lt(min_rows, r_live) instead of Nat.is_le, or returns IrFresh{} when r_snap == 0
law ikl_pick_resume_admits_eligible:
  for so: Bool
  for +m: Nat
  for +extra: Nat
  for +rs: Nat
  for +hs: Nat
  for +slp: Nat
  {Bool.or(
    Nat.is_eq(Nat.add(m, extra), 0n),
    Bool.or(
      R.ikr_is_live(ikl_pick_resume(so, m, Nat.add(m, extra), Nat.add(m, extra), rs, hs, 1n+slp)),
      R.ikr_is_snap(ikl_pick_resume(so, m, Nat.add(m, extra), Nat.add(m, extra), rs, hs, 1n+slp))
    )
  ) == True{} : Bool}

def ikl_pick_resume_admits_eligible(so, m, extra, rs, hs, slp):
  match m:
    case 0n:
      match extra:
        case 0n:
          {==}
        case 1n+ep:
          iklp_resume_admits_pos(so, 0n, 1n+ep, rs, hs, slp, {==}, {==})
    case 1n+mp:
      +r = {1n+Nat.add(mp, extra) : Nat}
      iklp_resume_admits_pos(so, 1n+mp, r, rs, hs, slp, L.nat_add_le_r(1n+mp, extra), {==})

# promise: when shared prefix overlap is strictly below min_rows, resume selection always chooses fresh prefill from position 0 regardless of snap_on or ring slack.
# harm: a min_rows policy threshold is ignored or bypassed so tiny overlaps falsely resume card state instead of prefilling fresh.
# catches: min_rows threshold ignored in ikl_pick_resume
law ikl_pick_resume_below_min_fresh:
  for so: Bool
  for +rl: Nat
  for +gap: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {ikl_pick_resume(so, Nat.add(rl, 1n+gap), rl, hl, rs, hs, sl) == R.IrFresh{} : R.IkResume}

def ikl_pick_resume_below_min_fresh(so, rl, gap, hl, rs, hs, sl):
  +m = Nat.add(rl, 1n+gap)
  %Equal.sym(Bool, Nat.is_le(m, rl), False{}, G.g_nat_le_add_succ_false(rl, gap)) : {R.ikr_pick(Bool.pick(Nat, _, rl, 0n), hl, Bool.pick(Nat, Bool.and(so, Nat.is_le(m, Nat.min(rs, rl))), rs, 0n), hs, sl) == R.IrFresh{} : R.IkResume}
  %Equal.sym(Bool, Nat.is_le(m, Nat.min(rs, rl)), False{}, iklp_le_min_add_succ_false(rl, gap, rs)) : {R.ikr_pick(0n, hl, Bool.pick(Nat, Bool.and(so, _), rs, 0n), hs, sl) == R.IrFresh{} : R.IkResume}
  %Equal.sym(Bool, Bool.and(so, False{}), False{}, G.g_bool_and_false_r(so)) : {R.ikr_pick(0n, hl, Bool.pick(Nat, _, rs, 0n), hs, sl) == R.IrFresh{} : R.IkResume}
  {==}

# promise: an admitted batched routed step never requires a dispatch plan longer than the buffer capacity cap.
# harm: gaudium_ik_w4_plan would write past the end of the routed plan buffer when batch rows grow.
# catches: factor of 5 in ikr_plan_len omitted when bounding cap
law ikl_batch_routed_rows_within:
  for +k: Nat
  for +r: Nat
  for +cap: Nat
  {Bool.or(Bool.not(ikl_batch_routed_rows_ok(k, r, cap)), Nat.is_le(RO.ikr_plan_len(k, r), cap)) == True{} : Bool}

def ikl_batch_routed_rows_within(k, r, cap):
  %Equal.sym(Bool, ikl_batch_routed_rows_ok(k, r, cap), Nat.is_le(RO.ikr_plan_len(k, r), cap), iklp_plan_len_dec(k, r, cap, Nat.is_le(1n, cap), {==})) : {Bool.or(Bool.not(_), Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), cap)) == True{} : Bool}
  iklp_or_not_self(Nat.is_le(1n+Nat.mul(5n, Nat.mul(k, r)), cap))

# promise: ikl_batch_routed_rows_ok agrees over Nat with whether the routed plan length ikr_plan_len(k, total_rows) = 1 + 5 * k * total_rows fits within cap.
# harm: mismatching ikr_plan_len either risks plan buffer overflow or falsely rejects valid routed batch sizes.
# catches: total_rows compared directly to cap instead of 1 + 5 * k * total_rows
law ikl_batch_routed_rows_exact:
  for +k: Nat
  for +r: Nat
  for +cap: Nat
  {ikl_batch_routed_rows_ok(k, r, cap) == Nat.is_le(RO.ikr_plan_len(k, r), cap) : Bool}

def ikl_batch_routed_rows_exact(k, r, cap):
  iklp_plan_len_dec(k, r, cap, Nat.is_le(1n, cap), {==})

# promise: non-calibrating plain K=0 Inkling 2 loads without single-stream-only modes or --moe-lanes opt-out allow multiple parallel lanes regardless of drafter_lane_safe.
# harm: plain K=0 Inkling 2 decode is needlessly blocked from parallel lanes.
# catches: ikl_lanes_ok returns False{} unconditionally or requires drafter_lane_safe when has_drafter is False{}
law ikl_lanes_allows_plain_k0:
  for dls: Bool
  {ikl_lanes_ok(True{}, False{}, False{}, dls) == True{} : Bool}

def ikl_lanes_allows_plain_k0(dls):
  {==}

# promise: non-calibrating Inkling 2 loads with a lane-safe drafter and without single-stream-only modes allow multiple parallel lanes.
# harm: batched lane-safe speculative Inkling 2 decode is needlessly blocked from parallel lanes.
# catches: ikl_lanes_ok requires Bool.not(has_drafter) unconditionally and blocks lane-safe drafters
law ikl_lanes_allows_lane_safe_drafter:
  {ikl_lanes_ok(True{}, False{}, True{}, True{}) == True{} : Bool}

def ikl_lanes_allows_lane_safe_drafter():
  {==}

# promise: loads opting out via --moe-lanes off refuse multiple parallel lanes regardless of single-stream flags or drafter safety.
# harm: bypassing asked allows multi-lane HBM allocation and serving when single-lane execution was explicitly configured.
# catches: asked check omitted in ikl_lanes_ok (returns True{} when asked is False{})
law ikl_lanes_refuses_unasked:
  for sso: Bool
  for hd: Bool
  for dls: Bool
  {ikl_lanes_ok(False{}, sso, hd, dls) == False{} : Bool}

def ikl_lanes_refuses_unasked(sso, hd, dls):
  {==}

# promise: loads with an active single-stream-only mode refuse multiple parallel lanes.
# harm: multi-lane execution runs past single-stream calibration/debug/dump modes that lack lane isolation.
# catches: single_stream_only guard omitted in ikl_lanes_ok
law ikl_lanes_refuses_single_stream_mode:
  for asked: Bool
  for hd: Bool
  for dls: Bool
  {ikl_lanes_ok(asked, True{}, hd, dls) == False{} : Bool}

def ikl_lanes_refuses_single_stream_mode(asked, hd, dls):
  match asked:
    case True{}: {==}
    case False{}: {==}

# promise: loads configured with a drafter whose lane safety flag is False refuse multiple parallel lanes.
# harm: admitting parallel lanes without a lane-safe drafter dispatches single-stream drafter paths across active lanes.
# catches: drafter_lane_safe guard omitted in ikl_lanes_ok
law ikl_lanes_refuses_unsafe_drafter:
  for asked: Bool
  for sso: Bool
  {ikl_lanes_ok(asked, sso, True{}, False{}) == False{} : Bool}

def ikl_lanes_refuses_unsafe_drafter(asked, sso):
  match asked sso:
    case True{} False{}: {==}
    case True{} True{}: {==}
    case False{} _: {==}

# promise: an engine that was already poisoned stays poisoned even if a later check passes drain_ok=True.
# harm: clearing prior drain failure permits reuse of a device context with unknown in-flight launches.
# catches: ikl_poison_next ignores was_poisoned and returns Bool.not(drain_ok)
law ikl_poison_next_sticky:
  for drain_ok: Bool
  {ikl_poison_next(True{}, drain_ok) == True{} : Bool}

def ikl_poison_next_sticky(drain_ok):
  {==}

# promise: any failed stream drain (drain_ok == False) marks the engine poisoned.
# harm: failing to poison on drain failure allows subsequent lane admission on an undrained engine.
# catches: ikl_poison_next returns False{} when drain_ok is False{}
law ikl_poison_next_on_fail:
  for prev: Bool
  {ikl_poison_next(prev, False{}) == True{} : Bool}

def ikl_poison_next_on_fail(prev):
  match prev:
    case True{}: {==}
    case False{}: {==}

# promise: a healthy engine whose recovery drain succeeds remains unpoisoned.
# harm: unconditionally poisoning healthy engines aborts valid lane sessions on benign recoverable errors.
# catches: ikl_poison_next returns True{} unconditionally
law ikl_poison_next_healthy:
  {ikl_poison_next(False{}, True{}) == False{} : Bool}

def ikl_poison_next_healthy():
  {==}

# promise: device memory and streams may never be freed before teardown when stream drain fails.
# harm: calling synDeviceFree or synStreamDestroy with undrained streams unmaps active DMA/compute buffers.
# catches: ikl_device_may_free omits drained check
law ikl_device_may_free_requires_drained:
  for undrained: Bool
  for edma: Bool
  {ikl_device_may_free(False{}, undrained, edma) == False{} : Bool}

def ikl_device_may_free_requires_drained(undrained, edma):
  {==}

# promise: device memory and streams may never be freed when upper layers flagged the device undrained.
# harm: freeing HBM or streams despite an upper-layer undrained marker corrupts teardown state.
# catches: ikl_device_may_free omits Bool.not(undrained) check
law ikl_device_may_free_refuses_undrained:
  for drained: Bool
  for edma: Bool
  {ikl_device_may_free(drained, True{}, edma) == False{} : Bool}

def ikl_device_may_free_refuses_undrained(drained, edma):
  match drained:
    case True{}: {==}
    case False{}: {==}

# promise: device memory and streams may never be freed while EDMA transport may still have an active command.
# harm: unmapping device buffers during active EDMA transfer causes bus errors or silent memory corruption.
# catches: ikl_device_may_free omits Bool.not(edma_active) check
law ikl_device_may_free_refuses_edma:
  for drained: Bool
  for undrained: Bool
  {ikl_device_may_free(drained, undrained, True{}) == False{} : Bool}

def ikl_device_may_free_refuses_edma(drained, undrained):
  match drained undrained:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: when all streams drained cleanly, no undrained flag is set, and no EDMA transfer is active, freeing device memory is permitted.
# harm: refusing memory release on clean teardown leaks HBM allocations until device destruction.
# catches: ikl_device_may_free returns False{} unconditionally
law ikl_device_may_free_allows_clean:
  {ikl_device_may_free(True{}, False{}, False{}) == True{} : Bool}

def ikl_device_may_free_allows_clean():
  {==}

def iklp_handoff_implies_dec(mf: Bool, cq: Bool, rel: Bool, dst: Bool) -> {Bool.or(Bool.not(Bool.and(mf, Bool.and(cq, Bool.and(rel, dst)))), mf) == True{} : Bool}:
  match mf:
    case True{}:
      G.g_bool_or_true_r(Bool.not(Bool.and(True{}, Bool.and(cq, Bool.and(rel, dst)))))
    case False{}:
      {==}

def iklp_handoff_false(mf: Bool) -> {Bool.and(mf, False{}) == False{} : Bool}:
  G.g_bool_and_false_r(mf)

# promise: card handoff for reuse never succeeds unless device memory and streams were safe to free.
# harm: handing back the card after an undrained teardown lets the next loader open a wedged device.
# catches: ikl_card_handoff_ok omits ikl_device_may_free check
law ikl_card_handoff_implies_may_free:
  for d: Bool
  for u: Bool
  for cq: Bool
  for ed: Bool
  for rel: Bool
  for dst: Bool
  {Bool.or(Bool.not(ikl_card_handoff_ok(d, u, cq, ed, rel, dst)), ikl_device_may_free(d, u, ed)) == True{} : Bool}

def ikl_card_handoff_implies_may_free(d, u, cq, ed, rel, dst):
  iklp_handoff_implies_dec(ikl_device_may_free(d, u, ed), cq, rel, dst)

# promise: card handoff never succeeds when NIC firmware cores did not quiesce cleanly.
# harm: handing back the card with active NIC cores risks use-after-release against pinned buffers.
# catches: ikl_card_handoff_ok omits cores_quiet check
law ikl_card_handoff_requires_cores_quiet:
  for d: Bool
  for u: Bool
  for ed: Bool
  for rel: Bool
  for dst: Bool
  {ikl_card_handoff_ok(d, u, False{}, ed, rel, dst) == False{} : Bool}

def ikl_card_handoff_requires_cores_quiet(d, u, ed, rel, dst):
  iklp_handoff_false(ikl_device_may_free(d, u, ed))

# promise: card handoff never succeeds when synDeviceRelease fails.
# harm: ignoring synDeviceRelease errors causes subsequent opens to collide with an unreleased device handle.
# catches: ikl_card_handoff_ok omits release_ok check
law ikl_card_handoff_requires_release:
  for d: Bool
  for u: Bool
  for cq: Bool
  for ed: Bool
  for dst: Bool
  {ikl_card_handoff_ok(d, u, cq, ed, False{}, dst) == False{} : Bool}

def ikl_card_handoff_requires_release(d, u, cq, ed, dst):
  %Equal.sym(Bool, Bool.and(cq, False{}), False{}, G.g_bool_and_false_r(cq)) : {Bool.and(ikl_device_may_free(d, u, ed), _) == False{} : Bool}
  iklp_handoff_false(ikl_device_may_free(d, u, ed))

# promise: card handoff never succeeds when synDestroy fails.
# harm: ignoring synDestroy errors leaves the process Synapse runtime in an unconfirmed state across reloads.
# catches: ikl_card_handoff_ok omits destroy_ok check
law ikl_card_handoff_requires_destroy:
  for d: Bool
  for u: Bool
  for cq: Bool
  for ed: Bool
  for rel: Bool
  {ikl_card_handoff_ok(d, u, cq, ed, rel, False{}) == False{} : Bool}

def ikl_card_handoff_requires_destroy(d, u, cq, ed, rel):
  %Equal.sym(Bool, Bool.and(rel, False{}), False{}, G.g_bool_and_false_r(rel)) : {Bool.and(ikl_device_may_free(d, u, ed), Bool.and(cq, _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(cq, False{}), False{}, G.g_bool_and_false_r(cq)) : {Bool.and(ikl_device_may_free(d, u, ed), _) == False{} : Bool}
  iklp_handoff_false(ikl_device_may_free(d, u, ed))

# promise: card handoff succeeds when drain, memory-free, core-quiesce, release, and destroy checks all pass.
# harm: refusing handoff even on confirmed clean teardown permanently jams multi-model card sharing.
# catches: ikl_card_handoff_ok returns False{} unconditionally
law ikl_card_handoff_allows_confirmed:
  {ikl_card_handoff_ok(True{}, False{}, True{}, False{}, True{}, True{}) == True{} : Bool}

def ikl_card_handoff_allows_confirmed():
  {==}

# promise: a recorded teardown failure keeps the card queue from unlocking the device even when device probes report free.
# harm: unlocking the queue after a failed teardown lets another process open a wedged card.
# catches: teardown_failed ignored in ikl_queue_unlock_ok
law ikl_queue_unlock_refuses_teardown_failure:
  for dev_free: Bool
  {ikl_queue_unlock_ok(dev_free, True{}) == False{} : Bool}

def ikl_queue_unlock_refuses_teardown_failure(dev_free):
  match dev_free:
    case True{}: {==}
    case False{}: {==}

# promise: the card queue never unlocks while the device probe still shows a live or releasing compute context.
# harm: unlocking while a compute context exists lets another process open the card prematurely.
# catches: dev_free ignored in ikl_queue_unlock_ok
law ikl_queue_unlock_requires_device_free:
  for tf: Bool
  {ikl_queue_unlock_ok(False{}, tf) == False{} : Bool}

def ikl_queue_unlock_requires_device_free(tf):
  {==}

# promise: when the device probe reports free and no teardown failure was recorded, unlocking the queue is allowed.
# harm: refusing unlock unconditionally deadlocks card sharing after clean engine drops.
# catches: ikl_queue_unlock_ok returns False{} unconditionally
law ikl_queue_unlock_allows_clean_free:
  {ikl_queue_unlock_ok(True{}, False{}) == True{} : Bool}

def ikl_queue_unlock_allows_clean_free():
  {==}

def iklp_unsafe_drafter_leaf(+asked: Bool, +sso: Bool) -> {ikl_lanes_ok(asked, sso, True{}, False{}) == False{} : Bool}:
  match asked sso:
    case True{} False{}: {==}
    case True{} True{}: {==}
    case False{} _: {==}

def iklp_unsafe_drafter_false(
  +asked: Bool,
  +sso: Bool,
  +hd: Bool,
  +dls: Bool,
  hhd: {True{} == hd : Bool},
  hdls: {False{} == dls : Bool}
) -> {ikl_lanes_ok(asked, sso, hd, dls) == False{} : Bool}:
  %hhd : {ikl_lanes_ok(asked, sso, _, dls) == False{} : Bool}
  %hdls : {ikl_lanes_ok(asked, sso, True{}, _) == False{} : Bool}
  iklp_unsafe_drafter_leaf(asked, sso)

def iklp_and_not_sso_false(+asked: Bool, +sso: Bool, +x: Bool) -> {Bool.and(Bool.and(asked, Bool.and(Bool.not(sso), x)), sso) == False{} : Bool}:
  match asked sso:
    case False{} _:
      {==}
    case True{} True{}:
      {==}
    case True{} False{}:
      G.g_bool_and_false_r(x)

def iklp_dls_ld_none_false(+dk: LN.DraftKind) -> {False{} == ikl_drafter_lane_safe(True{}, dk, LN.LdNone{}) : Bool}:
  match dk:
    case LN.DkDSpine{}: {==}
    case LN.DkDFlash2{}: {==}
    case LN.DkMtp{}: {==}
    case LN.DkOther{}: {==}

def iklp_dls_ld_other_false(+hk: Bool, +dk: LN.DraftKind) -> {False{} == ikl_drafter_lane_safe(hk, dk, LN.LdOther{}) : Bool}:
  match hk:
    case False{}: {==}
    case True{}:
      match dk:
        case LN.DkDSpine{}: {==}
        case LN.DkDFlash2{}: {==}
        case LN.DkMtp{}: {==}
        case LN.DkOther{}: {==}

def iklp_or_not_true(+sso: Bool) -> {Bool.or(sso, Bool.and(Bool.not(sso), True{})) == True{} : Bool}:
  match sso:
    case True{}: {==}
    case False{}: {==}

# promise: Inkling 2 loads opting out via --moe-lanes off refuse parallel lanes regardless of debug flags or drafter configuration.
# harm: ignoring asked allocates and runs multiple lanes after the operator explicitly opted out.
# catches: passing True{} instead of asked into ikl_lanes_ok in ikl_lanes_admit
law ikl_lanes_admit_refuses_unasked:
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +hk: Bool
  for +dk: LN.DraftKind
  for +d: LN.LaneDrafter
  {ikl_lanes_admit(False{}, fp8, dfp8, sp, vc, dp, mdp, hk, dk, d) == False{} : Bool}

def ikl_lanes_admit_refuses_unasked(fp8, dfp8, sp, vc, dp, mdp, hk, dk, d):
  {==}

# promise: no Inkling 2 load is admitted to parallel lanes while ikl_single_stream_only holds.
# harm: admitting parallel lanes alongside active single-stream-only modes mixes shared calibration state or bypasses single-stream diagnostics.
# catches: passing False{} instead of ikl_single_stream_only(...) into ikl_lanes_ok in ikl_lanes_admit
law ikl_lanes_admit_refuses_single_stream_only:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +hk: Bool
  for +dk: LN.DraftKind
  for +d: LN.LaneDrafter
  {Bool.and(ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk, d), ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp)) == False{} : Bool}

def ikl_lanes_admit_refuses_single_stream_only(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk, d):
  +sso = ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp)
  +x = Bool.or(Bool.not(ikl_has_drafter(hk, d)), ikl_drafter_lane_safe(hk, dk, d))
  iklp_and_not_sso_false(asked, sso, x)

# promise: Inkling 2 loads whose LaneDrafter classifies as LdOther (no batched step support) refuse parallel lanes.
# harm: admitting LdOther violates batched Inkling 2 lane isolation.
# catches: returning True{} for LN.LdOther{} in ikl_drafter_lane_safe
law ikl_lanes_admit_refuses_ld_other:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +hk: Bool
  for +dk: LN.DraftKind
  {ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk, LN.LdOther{}) == False{} : Bool}

def ikl_lanes_admit_refuses_ld_other(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk):
  +hhd = Equal.sym(Bool, ikl_has_drafter(hk, LN.LdOther{}), True{}, G.g_bool_or_true_r(hk))
  iklp_unsafe_drafter_false(
    asked,
    ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp),
    ikl_has_drafter(hk, LN.LdOther{}),
    ikl_drafter_lane_safe(hk, dk, LN.LdOther{}),
    hhd,
    iklp_dls_ld_other_false(hk, dk)
  )

# promise: Inkling 2 loads with a known drafter (has_kind == True) whose verify-form LaneDrafter class is LdNone refuse parallel lanes.
# harm: admitting a drafter classified as LdNone on parallel lanes crashes or skips batched verification.
# catches: admitting LN.DkMtp{} with LN.LdNone{} (omitting d == LN.LdBatched{}) in ikl_drafter_lane_safe
law ikl_lanes_admit_refuses_drafter_without_batched_class:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +dk: LN.DraftKind
  {ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, True{}, dk, LN.LdNone{}) == False{} : Bool}

def ikl_lanes_admit_refuses_drafter_without_batched_class(asked, fp8, dfp8, sp, vc, dp, mdp, dk):
  iklp_unsafe_drafter_false(
    asked,
    ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp),
    ikl_has_drafter(True{}, LN.LdNone{}),
    ikl_drafter_lane_safe(True{}, dk, LN.LdNone{}),
    {==},
    iklp_dls_ld_none_false(dk)
  )

# promise: Inkling 2 loads classifying LaneDrafter as LdBatched without an explicit admitted draft_kind (has_kind == False) refuse parallel lanes.
# harm: admitting LdBatched when no concrete DraftKind is known would admit an unclassified batched drafter on Inkling 2.
# catches: omitting has_kind check when d == LN.LdBatched{} in ikl_drafter_lane_safe or ikl_has_drafter
law ikl_lanes_admit_refuses_unknown_batched_drafter:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +dk: LN.DraftKind
  {ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, False{}, dk, LN.LdBatched{}) == False{} : Bool}

def ikl_lanes_admit_refuses_unknown_batched_drafter(asked, fp8, dfp8, sp, vc, dp, mdp, dk):
  iklp_unsafe_drafter_false(
    asked,
    ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp),
    ikl_has_drafter(False{}, LN.LdBatched{}),
    ikl_drafter_lane_safe(False{}, dk, LN.LdBatched{}),
    {==},
    {==}
  )

# promise: when parallel lanes are requested, no single-stream-only mode applies (`ikl_single_stream_only == False`), and no drafter is attached (`has_kind == False`, `LdNone`), `ikl_lanes_admit` admits parallel lanes.
# harm: treating plain K=0 as having an unbatched drafter or returning False{} unconditionally disables plain K=0 parallel Inkling 2 serving.
# catches: replacing Bool.not(LN.ln_ld_is_none(d)) with True{} in ikl_has_drafter
law ikl_lanes_admit_allows_when_plain_lane_safe:
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +dk: LN.DraftKind
  {Bool.or(ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp), ikl_lanes_admit(True{}, fp8, dfp8, sp, vc, dp, mdp, False{}, dk, LN.LdNone{})) == True{} : Bool}

def ikl_lanes_admit_allows_when_plain_lane_safe(fp8, dfp8, sp, vc, dp, mdp, dk):
  iklp_or_not_true(ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp))

def iklp_sso_true_false(+asked: Bool, +hd: Bool, +dls: Bool) -> {ikl_lanes_ok(asked, True{}, hd, dls) == False{} : Bool}:
  match asked:
    case True{}: {==}
    case False{}: {==}

def iklp_dls_other_false(+d: LN.LaneDrafter) -> {False{} == ikl_drafter_lane_safe(True{}, LN.DkOther{}, d) : Bool}:
  match d:
    case LN.LdNone{}: {==}
    case LN.LdDSpine{}: {==}
    case LN.LdBatched{}: {==}
    case LN.LdOther{}: {==}

# promise: Inkling 2 loads with target or drafter FP8 calibration active (fp8_calibrate or draft_fp8_calibrate) refuse parallel lanes for every other input.
# harm: admitting parallel lanes during FP8 calibration mixes activation statistics across concurrent streams.
# catches: replacing fp8_calibrate with False{} in ikl_single_stream_only
law ikl_lanes_admit_refuses_calibration:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +hk: Bool
  for +dk: LN.DraftKind
  for +d: LN.LaneDrafter
  {Bool.and(Bool.or(fp8, dfp8), ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk, d)) == False{} : Bool}

def ikl_lanes_admit_refuses_calibration(asked, fp8, dfp8, sp, vc, dp, mdp, hk, dk, d):
  match fp8 dfp8:
    case False{} False{}: {==}
    case True{} _:
      iklp_sso_true_false(asked, ikl_has_drafter(hk, d), ikl_drafter_lane_safe(hk, dk, d))
    case False{} True{}:
      iklp_sso_true_false(asked, ikl_has_drafter(hk, d), ikl_drafter_lane_safe(hk, dk, d))

# promise: Inkling 2 loads attaching an unknown or other drafter kind (has_kind == True, LN.DkOther) refuse parallel lanes for every LaneDrafter class and every other input.
# harm: ignoring DraftKind when LaneDrafter is LdBatched admits an unsupported drafter onto batched Inkling 2 lanes.
# catches: ignoring draft_kind when d == LN.LdBatched{} in ikl_drafter_lane_safe
law ikl_lanes_admit_refuses_dk_other:
  for +asked: Bool
  for +fp8: Bool
  for +dfp8: Bool
  for +sp: Bool
  for +vc: Nat
  for +dp: Bool
  for +mdp: Bool
  for +d: LN.LaneDrafter
  {ikl_lanes_admit(asked, fp8, dfp8, sp, vc, dp, mdp, True{}, LN.DkOther{}, d) == False{} : Bool}

def ikl_lanes_admit_refuses_dk_other(asked, fp8, dfp8, sp, vc, dp, mdp, d):
  iklp_unsafe_drafter_false(
    asked,
    ikl_single_stream_only(fp8, dfp8, sp, vc, dp, mdp),
    ikl_has_drafter(True{}, d),
    ikl_drafter_lane_safe(True{}, LN.DkOther{}, d),
    {==},
    iklp_dls_other_false(d)
  )
