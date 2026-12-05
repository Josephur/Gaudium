# Inkling 2 parallel lanes (`--parallel N`): per-lane HBM accounting, multi-lane fit and
# shortfall, snapshot-gated prefix resume, routed MoE dispatch bounds, and lane admission.
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import inkling2_reuse.bend as R
import inkling2_routed.bend as RO

# ============================================================================
# 1. Per-lane HBM accounting, multi-lane fit, and shortfall
# ============================================================================

# Total HBM bytes owned by one Inkling 2 lane: its global attention caches (`global_kv`), its
# live sliding and conv history rings (`rings`, including drafter context rings when MTP is
# active), a second copy of those rings when prefix snapshot reuse is enabled (`snap_on`),
# non-ring per-lane drafter state (`mtp_state`), and per-slot decode I/O buffers (`io_bytes`).
# Refused (`None` in Rust) on u64 overflow.
# rusty-bends: total
def ikl_lane_bytes(+global_kv: Nat, +rings: Nat, snap_on: Bool, +mtp_state: Nat, +io_bytes: Nat) -> Nat:
  match snap_on:
    case True{}:
      Nat.add(Nat.add(Nat.add(Nat.add(global_kv, rings), mtp_state), io_bytes), rings)
    case False{}:
      Nat.add(Nat.add(Nat.add(global_kv, rings), mtp_state), io_bytes)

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

# Picks how a lane resumes its prefill (`IrFresh`, `IrLive`, `IrSnap`). When `snap_on` is False
# (per-lane snapshot copies are disabled), `r_snap` is forced to zero so `IrSnap` can never be
# selected while live-ring resume (`IrLive`) remains active.
def ikl_pick_resume(snap_on: Bool, +r_live: Nat, hi_live: Nat, r_snap: Nat, hi_snap: Nat, +slack: Nat) -> R.IkResume:
  match snap_on:
    case True{}:
      R.ikr_pick(r_live, hi_live, r_snap, hi_snap, slack)
    case False{}:
      R.ikr_pick(r_live, hi_live, 0n, hi_snap, slack)

# Whether `k` experts per token over `total_rows` batched decode rows fit inside a routed expert
# dispatch plan buffer of `cap` i32 entries (`1 + 5 * k * total_rows <= cap`), evaluated without
# multiplication so large inputs cannot overflow.
def ikl_batch_routed_rows_ok(+k: Nat, +total_rows: Nat, +cap: Nat) -> Bool:
  +pair_cap = Nat.div(Nat.sub(cap, 1n), 5n)
  Bool.and(
    Nat.is_le(1n, cap),
    Bool.or(Nat.is_eq(k, 0n), Nat.is_le(total_rows, Nat.div(pair_cap, k)))
  )

# Whether an Inkling 2 load may serve multiple parallel lanes: never during calibration, always
# for plain K=0 decode (`has_mtp == False`), and for speculative decode only when the batched
# MTP graphs are active (`mtp_batches == True`).
def ikl_lanes_ok(calibrating: Bool, has_mtp: Bool, mtp_batches: Bool) -> Bool:
  Bool.and(
    Bool.not(calibrating),
    Bool.or(Bool.not(has_mtp), mtp_batches)
  )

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

# promise: a lane without prefix snapshot adds zero snapshot bytes beyond its global caches, live rings, drafter state, and I/O buffers.
# harm: charging snapshot bytes when prefix snapshot is disabled wastes HBM and falsely refuses multi-lane configurations that fit.
# catches: snapshot rings added even when snap_on is False
law ikl_lane_bytes_nosnap_within:
  for +g: Nat
  for +r: Nat
  for +m: Nat
  for +io: Nat
  {Nat.is_le(ikl_lane_bytes(g, r, False{}, m, io), Nat.add(Nat.add(Nat.add(g, r), m), io)) == True{} : Bool}

def ikl_lane_bytes_nosnap_within(g, r, m, io):
  L.nat_le_refl(Nat.add(Nat.add(Nat.add(g, r), m), io))

# promise: a lane without prefix snapshot reserves at least its global caches, live rings, drafter state, and I/O buffers.
# harm: dropping any per-lane buffer lets lanes alias or overflow HBM.
# catches: mtp_state dropped when snap_on is False
law ikl_lane_bytes_nosnap_holds:
  for +g: Nat
  for +r: Nat
  for +m: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(Nat.add(Nat.add(g, r), m), io), ikl_lane_bytes(g, r, False{}, m, io)) == True{} : Bool}

def ikl_lane_bytes_nosnap_holds(g, r, m, io):
  L.nat_le_refl(Nat.add(Nat.add(Nat.add(g, r), m), io))

# promise: a lane with prefix snapshot reserves at least its base lane state plus a second copy of its sliding and conv rings.
# harm: omitting the snapshot ring copy lets prefix restore overwrite live decode state or overflow HBM.
# catches: snapshot ring copy omitted when snap_on is True
law ikl_lane_bytes_snap_holds:
  for +g: Nat
  for +r: Nat
  for +m: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(Nat.add(Nat.add(Nat.add(g, r), m), io), r), ikl_lane_bytes(g, r, True{}, m, io)) == True{} : Bool}

def ikl_lane_bytes_snap_holds(g, r, m, io):
  L.nat_le_refl(Nat.add(Nat.add(Nat.add(Nat.add(g, r), m), io), r))

# promise: a lane with prefix snapshot charges at most its base lane state plus one snapshot ring copy.
# harm: charging extra ring copies wastes HBM and falsely refuses multi-lane configurations that fit.
# catches: snapshot rings counted twice when snap_on is True
law ikl_lane_bytes_snap_within:
  for +g: Nat
  for +r: Nat
  for +m: Nat
  for +io: Nat
  {Nat.is_le(ikl_lane_bytes(g, r, True{}, m, io), Nat.add(Nat.add(Nat.add(Nat.add(g, r), m), io), r)) == True{} : Bool}

def ikl_lane_bytes_snap_within(g, r, m, io):
  L.nat_le_refl(Nat.add(Nat.add(Nat.add(Nat.add(g, r), m), io), r))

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

# promise: the overflow-free lane fit check agrees exactly with the total HBM footprint fitting inside usable HBM.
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
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_snap(R.IrSnap{}), Bool.not(R.ikr_is_snap(ikl_pick_resume(False{}, rl, hl, rs, hs, sl)))) == True{} : Bool}

def ikl_pick_resume_never_snap_when_off(rl, hl, rs, hs, sl):
  iklp_pick_never_snap(R.ikr_usable(rl, hl, sl))

# promise: a prompt sharing zero prefix rows with the card's held rows always resumes fresh at position 0.
# harm: resuming live or snapshot rings with zero shared rows skips or corrupts uncached prefix state.
# catches: ikr_usable or r_live == 0 check bypassed in ikl_pick_resume
law ikl_pick_resume_none_fresh:
  for so: Bool
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {ikl_pick_resume(so, 0n, hl, rs, hs, sl) == R.IrFresh{} : R.IkResume}

def ikl_pick_resume_none_fresh(so, hl, rs, hs, sl):
  match so:
    case False{}:
      {==}
    case True{}:
      match rs:
        case 0n: {==}
        case 1n+_: {==}

# promise: choosing live-ring resume guarantees positive resumed rows and rings still holding every window/conv row within slack (hi_live <= r_live + slack).
# harm: resuming overwritten live rings corrupts sliding/conv state and diverges from a fresh prefill.
# catches: slack bound hi_live - r_live <= slack or r_live > 0 dropped from ikl_pick_resume
law ikl_pick_resume_live_safe:
  for so: Bool
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_live(R.IrLive{}), Bool.or(Bool.not(R.ikr_is_live(ikl_pick_resume(so, rl, hl, rs, hs, sl))), Bool.and(Nat.is_gt(rl, 0n), Nat.is_le(hl, Nat.add(rl, sl))))) == True{} : Bool}

def ikl_pick_resume_live_safe(so, rl, hl, rs, hs, sl):
  match so:
    case False{}:
      +rl2 = {rl : Nat}
      +hl2 = {hl : Nat}
      +sl2 = {sl : Nat}
      iklp_pick_live_safe_go(rl2, hl2, sl2, Nat.is_gt(rl2, 0n), {==}, R.ikr_holds(hl2, rl2, sl2), {==}, False{}, R.ikr_holds_within(hl2, rl2, sl2))
    case True{}:
      +rl2 = {rl : Nat}
      +hl2 = {hl : Nat}
      +sl2 = {sl : Nat}
      +sr = {R.ikr_snap_rows(rs, rl2) : Nat}
      iklp_pick_live_safe_go(rl2, hl2, sl2, Nat.is_gt(rl2, 0n), {==}, R.ikr_holds(hl2, rl2, sl2), {==}, R.ikr_usable(sr, hs, sl2), R.ikr_holds_within(hl2, rl2, sl2))

# promise: choosing snapshot resume requires snapshot copies enabled, positive bounded rows min(r_snap, r_live), and an intact snapshot within slack (hi_snap <= min(r_snap, r_live) + slack).
# harm: restoring an overwritten or absent snapshot corrupts prefix state or reads dangling device memory.
# catches: snap_on guard or ikr_snap_rows / slack check omitted in ikl_pick_resume
law ikl_pick_resume_snap_safe:
  for so: Bool
  for +rl: Nat
  for +hl: Nat
  for +rs: Nat
  for +hs: Nat
  for +sl: Nat
  {Bool.and(R.ikr_is_snap(R.IrSnap{}), Bool.or(Bool.not(R.ikr_is_snap(ikl_pick_resume(so, rl, hl, rs, hs, sl))), Bool.and(so, Bool.and(Nat.is_gt(Nat.min(rs, rl), 0n), Nat.is_le(hs, Nat.add(Nat.min(rs, rl), sl)))))) == True{} : Bool}

def iklp_pick_snap_off(+live: Bool) -> {Bool.or(Bool.not(R.ikr_is_snap(R.ikr_pick_if(live, False{}))), False{}) == True{} : Bool}:
  match live:
    case True{}: {==}
    case False{}: {==}

def ikl_pick_resume_snap_safe(so, rl, hl, rs, hs, sl):
  match so:
    case False{}:
      iklp_pick_snap_off(R.ikr_usable(rl, hl, sl))
    case True{}:
      +rl2 = {rl : Nat}
      +rs2 = {rs : Nat}
      +hs2 = {hs : Nat}
      +sl2 = {sl : Nat}
      +sr = {Nat.min(rs2, rl2) : Nat}
      iklp_pick_snap_safe_go(sr, hs2, sl2, R.ikr_usable(rl2, hl, sl2), Nat.is_gt(sr, 0n), {==}, R.ikr_holds(hs2, sr, sl2), {==}, R.ikr_holds_within(hs2, sr, sl2))

def iklp_usable_over_slack(+rp: Nat, +sl: Nat) -> {R.ikr_usable(1n+rp, Nat.add(1n+rp, 1n+sl), sl) == False{} : Bool}:
  %Equal.sym(Nat, Nat.sub(Nat.add(rp, 1n+sl), rp), 1n+sl, L.nat_add_sub_cancel_l(rp, 1n+sl)) : {Nat.is_le(_, sl) == False{} : Bool}
  iklp_lt_imp_le_false(sl, 1n+sl, L.nat_lt_succ_self(sl))

def iklp_min_self(+n: Nat) -> {Nat.min(n, n) == n : Nat}:
  match n:
    case 0n:
      {==}
    case 1n+np:
      %Equal.sym(Nat, Nat.min(np, np), np, iklp_min_self(np)) : {1n+_ == 1n+np : Nat}
      {==}

# promise: positive live overlap matching written rows selects live-ring resume regardless of snapshot settings.
# harm: live-ring resume becomes unreachable or disabled when snapshots are off.
# catches: ikl_pick_resume returns IrFresh{} unconditionally or blocks live resume when snap_on is False{}
law ikl_pick_resume_live_witness:
  for so: Bool
  for +rp: Nat
  for +sl: Nat
  {ikl_pick_resume(so, 1n+rp, 1n+rp, 0n, 0n, sl) == R.IrLive{} : R.IkResume}

def ikl_pick_resume_live_witness(so, rp, sl):
  match so:
    case True{}:
      %Equal.sym(Bool, R.ikr_holds(1n+rp, 1n+rp, sl), True{}, R.ikr_holds_at(1n+rp, sl)) : {R.ikr_pick_if(_, R.ikr_usable(R.ikr_snap_rows(0n, 1n+rp), 0n, sl)) == R.IrLive{} : R.IkResume}
      {==}
    case False{}:
      %Equal.sym(Bool, R.ikr_holds(1n+rp, 1n+rp, sl), True{}, R.ikr_holds_at(1n+rp, sl)) : {R.ikr_pick_if(_, R.ikr_usable(R.ikr_snap_rows(0n, 1n+rp), 0n, sl)) == R.IrLive{} : R.IkResume}
      {==}

# promise: when snapshots are enabled and live rings passed slack while snapshot matches its positive rows, snapshot resume is chosen.
# harm: snapshot resume becomes dead code and prompts re-prefill from position 0 instead of restoring snapshots.
# catches: ikl_pick_resume disables snapshot fallback or returns IrFresh{} when live rings exceed slack
law ikl_pick_resume_snap_witness:
  for +rsp: Nat
  for +sl: Nat
  {ikl_pick_resume(True{}, 1n+rsp, Nat.add(1n+rsp, 1n+sl), 1n+rsp, 1n+rsp, sl) == R.IrSnap{} : R.IkResume}

def ikl_pick_resume_snap_witness(rsp, sl):
  %Equal.sym(Bool, R.ikr_usable(1n+rsp, Nat.add(1n+rsp, 1n+sl), sl), False{}, iklp_usable_over_slack(rsp, sl)) : {R.ikr_pick_if(_, R.ikr_usable(R.ikr_snap_rows(1n+rsp, 1n+rsp), 1n+rsp, sl)) == R.IrSnap{} : R.IkResume}
  %Equal.sym(Nat, Nat.min(1n+rsp, 1n+rsp), 1n+rsp, iklp_min_self(1n+rsp)) : {R.ikr_pick_if(False{}, R.ikr_usable(_, 1n+rsp, sl)) == R.IrSnap{} : R.IkResume}
  %Equal.sym(Bool, R.ikr_holds(1n+rsp, 1n+rsp, sl), True{}, R.ikr_holds_at(1n+rsp, sl)) : {R.ikr_pick_if(False{}, _) == R.IrSnap{} : R.IkResume}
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

# promise: the overflow-free routed row check is exact for the routed plan length 1 + 5 * k * total_rows against cap.
# harm: mismatching ikr_plan_len either risks plan buffer overflow or falsely rejects valid routed batch sizes.
# catches: total_rows compared directly to cap instead of 1 + 5 * k * total_rows
law ikl_batch_routed_rows_exact:
  for +k: Nat
  for +r: Nat
  for +cap: Nat
  {ikl_batch_routed_rows_ok(k, r, cap) == Nat.is_le(RO.ikr_plan_len(k, r), cap) : Bool}

def ikl_batch_routed_rows_exact(k, r, cap):
  iklp_plan_len_dec(k, r, cap, Nat.is_le(1n, cap), {==})

# promise: non-calibrating plain K=0 Inkling 2 loads allow multiple parallel lanes.
# harm: plain K=0 Inkling 2 decode is needlessly blocked from parallel lanes.
# catches: ikl_lanes_ok returns False{} unconditionally or refuses K=0 when mtp_batches is False{}
law ikl_lanes_allows_plain_k0:
  for +b: Bool
  {ikl_lanes_ok(False{}, False{}, b) == True{} : Bool}

def ikl_lanes_allows_plain_k0(b):
  {==}

# promise: non-calibrating Inkling 2 loads with batched MTP graphs allow multiple parallel lanes.
# harm: batched MTP Inkling 2 decode is needlessly blocked from parallel lanes.
# catches: ikl_lanes_ok requires Bool.not(has_mtp) unconditionally and blocks batched MTP
law ikl_lanes_allows_batched_mtp:
  {ikl_lanes_ok(False{}, True{}, True{}) == True{} : Bool}

def ikl_lanes_allows_batched_mtp():
  {==}

# promise: calibrating Inkling 2 loads refuse multiple parallel lanes.
# harm: allowing parallel lanes during calibration corrupts single-request activation or KV calibration state.
# catches: calibrating guard omitted in ikl_lanes_ok (returns True{} when calibrating is True{})
law ikl_lanes_refuses_calibrating:
  for has_mtp: Bool
  for mtp_batches: Bool
  {ikl_lanes_ok(True{}, has_mtp, mtp_batches) == False{} : Bool}

def ikl_lanes_refuses_calibrating(has_mtp, mtp_batches):
  {==}

# promise: Inkling 2 loads with an unbatched drafter refuse multiple parallel lanes.
# harm: admitting parallel lanes with an unbatched drafter dispatches single-stream recipes across active lanes.
# catches: mtp_batches check dropped in ikl_lanes_ok (allows unbatched drafter when has_mtp is True{})
law ikl_lanes_refuses_unbatched_mtp:
  for cal: Bool
  {ikl_lanes_ok(cal, True{}, False{}) == False{} : Bool}

def ikl_lanes_refuses_unbatched_mtp(cal):
  match cal:
    case True{}: {==}
    case False{}: {==}
