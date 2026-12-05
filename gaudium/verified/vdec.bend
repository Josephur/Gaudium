# Gaudi 2 Hardware Media Decoder (VDEC) — Verified Core
# Formally specifies and proves:
#   - Split HBM / Host-RAM media buffer pool planning (byte conservation, alignment,
#     KV/context-first HBM margin ceiling, zero-HBM default and positive-HBM opt-in)
#   - Codec & hardware routing (CPU opt-out, zero decoder mask, backend availability,
#     HW vs fallback codec matrix, dimension & alignment bounds)
#   - Frame / DPB slot pool accounting (conservation, OOM / double-free no-op safety)

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import tensor_bounds.bend as TB

# ============================================================================
# 1. Helper Nat & Bool Lemmas (erased before Rust codegen)
# ============================================================================

def vd_min_refl(a: Nat) -> {Nat.min(a, a) == a : Nat}:
  match a:
    case 0n: {==}
    case 1n+ap:
      %vd_min_refl(ap) : {1n+Nat.min(ap, ap) == 1n+_ : Nat}
      {==}

def vd_le_one_imp_gt_zero(x: Nat, h: {Nat.is_le(1n, x) == True{} : Bool}) -> {Nat.is_gt(x, 0n) == True{} : Bool}:
  match x:
    case 0n: h
    case 1n+_: {==}

def vd_one_le_succ(ap: Nat) -> {Nat.is_le(1n, 1n+ap) == True{} : Bool}:
  match ap:
    case 0n: {==}
    case 1n+_: {==}

def vd_div_one_self(+ap: Nat) -> {Nat.div(1n+ap, 1n+ap) == 1n : Nat}:
  %L.nat_add_zero_r(1n+ap) : {Nat.div(_, 1n+ap) == 1n : Nat}
  L.nat_div_mul(1n, ap)

def vd_div_le_mono_dec(
  +a: Nat,
  +b: Nat,
  +dp: Nat,
  hab: {Nat.is_le(a, b) == True{} : Bool},
  dec: Bool,
  edec: {dec == Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) : Bool}
) -> {Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) == True{} : Bool}:
  match dec:
    case True{}:
      Equal.sym(Bool, True{}, Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)), edec)
    case False{}:
      +qa = Nat.div(a, 1n+dp)
      +qb = Nat.div(b, 1n+dp)
      +hlt = G.g_nat_not_le_imp_lt(qa, qb, Equal.sym(Bool, False{}, Nat.is_le(qa, qb), edec))
      +hle1 = G.g_nat_lt_succ_le(qb, qa, hlt)
      +hmul = L.nat_mul_le_mono_r(1n+qb, qa, 1n+dp, hle1)
      +ha = L.nat_le_trans(Nat.mul(1n+qb, 1n+dp), Nat.mul(qa, 1n+dp), a, hmul, L.nat_align_down_le(a, dp))
      +hb = L.nat_le_trans(Nat.mul(1n+qb, 1n+dp), a, b, ha, hab)
      +hlt_b1 = L.nat_add_lt_l(Nat.mul(qb, 1n+dp), Nat.mod(b, 1n+dp), 1n+dp, L.nat_mod_lt(b, dp))
      +hlt_b2 = L.nat_lt_subst_l(Nat.add(Nat.mul(qb, 1n+dp), Nat.mod(b, 1n+dp)), b, Nat.add(Nat.mul(qb, 1n+dp), 1n+dp), L.nat_div_mod_r(b, dp), hlt_b1)
      +hlt_b3 = L.nat_lt_subst_r(b, Nat.add(Nat.mul(qb, 1n+dp), 1n+dp), Nat.add(1n+dp, Nat.mul(qb, 1n+dp)), L.nat_add_comm(Nat.mul(qb, 1n+dp), 1n+dp), hlt_b2)
      Empty.absurd({Nat.is_le(qa, qb) == True{} : Bool}, L.nat_lt_not_le(b, Nat.mul(1n+qb, 1n+dp), hlt_b3, hb))

def vd_div_le_mono(+a: Nat, +b: Nat, +dp: Nat, hab: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) == True{} : Bool}:
  vd_div_le_mono_dec(a, b, dp, hab, Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)), {==})

def vd_aligned_div_mul(+x: Nat, +ap: Nat, hmod: {Nat.mod(x, 1n+ap) == 0n : Nat}) -> {Nat.mul(Nat.div(x, 1n+ap), 1n+ap) == x : Nat}:
  %L.nat_add_zero_r(Nat.mul(Nat.div(x, 1n+ap), 1n+ap)) : {_ == x : Nat}
  %hmod : {Nat.add(Nat.mul(Nat.div(x, 1n+ap), 1n+ap), _) == x : Nat}
  L.nat_div_mod_r(x, ap)

def vd_or_false_both(a: Bool, b: Bool, ha: {a == False{} : Bool}, hb: {b == False{} : Bool}) -> {Bool.or(a, b) == False{} : Bool}:
  %Equal.sym(Bool, a, False{}, ha) : {Bool.or(_, b) == False{} : Bool}
  %Equal.sym(Bool, b, False{}, hb) : {Bool.or(False{}, _) == False{} : Bool}
  {==}

def vd_bool_and_or_excl(
  a: Bool, b: Bool, c: Bool, d: Bool,
  hac: {Bool.and(a, c) == False{} : Bool},
  hbd: {Bool.and(b, d) == False{} : Bool}
) -> {Bool.and(Bool.and(a, b), Bool.or(c, d)) == False{} : Bool}:
  match a b c d:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} True{} _:
      L.bool_absurd_tf({Bool.or(True{}, d) == False{} : Bool}, hac)
    case True{} True{} False{} True{}:
      hbd
    case True{} True{} False{} False{}:
      {==}

def vd_and_mid_excl(a: Bool, b: Bool, c: Bool, y: Bool, hby: {Bool.and(b, y) == False{} : Bool}) -> {Bool.and(Bool.and(a, Bool.and(b, c)), y) == False{} : Bool}:
  match a b c y:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} True{}: hby
    case True{} True{} True{} False{}: {==}

def vd_and_tail2_excl(a: Bool, b: Bool, c: Bool, y: Bool, hcy: {Bool.and(c, y) == False{} : Bool}) -> {Bool.and(Bool.and(a, Bool.and(b, c)), y) == False{} : Bool}:
  match a b c y:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} True{}: hcy
    case True{} True{} True{} False{}: {==}

def vd_and_excl_3(
  a: Bool, b: Bool, c: Bool, d: Bool, y: Bool,
  hdy: {Bool.and(d, y) == False{} : Bool}
) -> {Bool.and(Bool.and(a, Bool.and(b, Bool.and(c, d))), y) == False{} : Bool}:
  match a b c:
    case False{} _ _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}: hdy

def vd_and_tt_3(
  a: Bool, b: Bool, c: Bool,
  ha: {a == True{} : Bool},
  hb: {b == True{} : Bool},
  hc: {c == True{} : Bool}
) -> {Bool.and(a, Bool.and(b, c)) == True{} : Bool}:
  G.g_bool_and_tt(a, Bool.and(b, c), ha, G.g_bool_and_tt(b, c, hb, hc))

def vd_and_tt_4(
  a: Bool, b: Bool, c: Bool, d: Bool,
  ha: {a == True{} : Bool},
  hb: {b == True{} : Bool},
  hc: {c == True{} : Bool},
  hd: {d == True{} : Bool}
) -> {Bool.and(a, Bool.and(b, Bool.and(c, d))) == True{} : Bool}:
  G.g_bool_and_tt(a, Bool.and(b, Bool.and(c, d)), ha, G.g_bool_and_tt(b, Bool.and(c, d), hb, G.g_bool_and_tt(c, d, hc, hd)))

def vd_and_tt_2(a: Bool, b: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  G.g_bool_and_tt(a, b, ha, hb)

def vd_not_eq_and_eq_false(b: Bool) -> {Bool.and(b, Bool.not(b)) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def vd_div_one_le(+at: Nat, +ap: Nat, h: {Nat.is_le(1n+ap, at) == True{} : Bool}) -> {Nat.is_le(1n, Nat.div(at, 1n+ap)) == True{} : Bool}:
  %vd_div_one_self(ap) : {Nat.is_le(_, Nat.div(at, 1n+ap)) == True{} : Bool}
  vd_div_le_mono(1n+ap, at, ap, h)

def vd_mul_swap_mid(+a: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.mul(a, b), c) == Nat.mul(Nat.mul(a, c), b) : Nat}:
  %Equal.sym(Nat, Nat.mul(Nat.mul(a, b), c), Nat.mul(a, Nat.mul(b, c)), L.nat_mul_assoc(a, b, c)) : {_ == Nat.mul(Nat.mul(a, c), b) : Nat}
  %Equal.sym(Nat, Nat.mul(b, c), Nat.mul(c, b), L.nat_mul_comm(b, c)) : {Nat.mul(a, _) == Nat.mul(Nat.mul(a, c), b) : Nat}
  Equal.sym(Nat, Nat.mul(Nat.mul(a, c), b), Nat.mul(a, Nat.mul(c, b)), L.nat_mul_assoc(a, c, b))

def vd_min_of_le(+a: Nat, +b: Nat, hab: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n _: {==}
    case 1n+ap 0n:
      L.bool_absurd({0n == 1n+ap : Nat}, hab)
    case 1n+ap 1n+bp:
      %vd_min_of_le(ap, bp, hab) : {1n+Nat.min(ap, bp) == 1n+_ : Nat}
      {==}

# ============================================================================
# 2. Split HBM / Host-RAM Media Buffer Pool Planner
# ============================================================================

type VdecPoolPlan is Data:
  VdecPoolPlan{hbm_bytes: Nat, host_bytes: Nat}

def vdec_plan_hbm(p: VdecPoolPlan) -> Nat:
  match p:
    case VdecPoolPlan{hbm, _}:
      hbm

def vdec_plan_host(p: VdecPoolPlan) -> Nat:
  match p:
    case VdecPoolPlan{_, host}:
      host

def vdec_plan_total(p: VdecPoolPlan) -> Nat:
  match p:
    case VdecPoolPlan{hbm, host}:
      Nat.add(hbm, host)

# Overflow-safe rational share `floor(units * min(ratio_num, ratio_den) / ratio_den)`.
# Returns 0 when `ratio_den == 0n`. Rust passes `(hbm_bps, 10000)`.
def vdec_ratio_share(+units: Nat, +ratio_num: Nat, +ratio_den: Nat) -> Nat:
  match ratio_den:
    case 0n:
      0n
    case 1n+dp:
      +clamped = Nat.min(ratio_num, 1n+dp)
      +q = Nat.div(units, 1n+dp)
      +r = Nat.mod(units, 1n+dp)
      Nat.add(Nat.mul(q, clamped), Nat.div(Nat.mul(r, clamped), 1n+dp))

def vd_ratio_share_le(+u: Nat, +num: Nat, +den: Nat) -> {Nat.is_le(vdec_ratio_share(u, num, den), u) == True{} : Bool}:
  match den:
    case 0n:
      L.nat_le_zero(u)
    case 1n+dp:
      +clamped = Nat.min(num, 1n+dp)
      +q = Nat.div(u, 1n+dp)
      +r = Nat.mod(u, 1n+dp)
      +hc = L.nat_min_le_r(num, 1n+dp)
      +hq = L.nat_mul_le_mono_l(q, clamped, 1n+dp, hc)
      +hrc = L.nat_mul_le_mono_l(r, clamped, 1n+dp, hc)
      +hrd = vd_div_le_mono(Nat.mul(r, clamped), Nat.mul(r, 1n+dp), dp, hrc)
      +hr = L.nat_le_subst_r(Nat.div(Nat.mul(r, clamped), 1n+dp), Nat.div(Nat.mul(r, 1n+dp), 1n+dp), r, L.nat_div_mul(r, dp), hrd)
      +hsum = L.nat_add_le_mono(Nat.mul(q, clamped), Nat.mul(q, 1n+dp), Nat.div(Nat.mul(r, clamped), 1n+dp), r, hq, hr)
      L.nat_le_subst_r(vdec_ratio_share(u, num, 1n+dp), Nat.add(Nat.mul(q, 1n+dp), r), u, L.nat_div_mod_r(u, dp), hsum)

def vd_ratio_share_zero(+u: Nat, +den: Nat) -> {vdec_ratio_share(u, 0n, den) == 0n : Nat}:
  match den:
    case 0n:
      {==}
    case 1n+dp:
      +q = Nat.div(u, 1n+dp)
      +r = Nat.mod(u, 1n+dp)
      %Equal.sym(Nat, Nat.mul(q, 0n), 0n, L.nat_mul_zero_r(q)) : {Nat.add(_, Nat.div(Nat.mul(r, 0n), 1n+dp)) == 0n : Nat}
      %Equal.sym(Nat, Nat.mul(r, 0n), 0n, L.nat_mul_zero_r(r)) : {Nat.div(_, 1n+dp) == 0n : Nat}
      {==}

def vd_ratio_share_full(+u: Nat, +dp: Nat) -> {vdec_ratio_share(u, 1n+dp, 1n+dp) == u : Nat}:
  +q = Nat.div(u, 1n+dp)
  +r = Nat.mod(u, 1n+dp)
  %Equal.sym(Nat, Nat.min(1n+dp, 1n+dp), 1n+dp, vd_min_refl(1n+dp)) : {Nat.add(Nat.mul(q, _), Nat.div(Nat.mul(r, _), 1n+dp)) == u : Nat}
  %Equal.sym(Nat, Nat.div(Nat.mul(r, 1n+dp), 1n+dp), r, L.nat_div_mul(r, dp)) : {Nat.add(Nat.mul(q, 1n+dp), _) == u : Nat}
  L.nat_div_mod_r(u, dp)

def vd_ratio_share_mul_clamped(+u: Nat, +num: Nat, +dp: Nat) -> {Nat.is_le(Nat.mul(vdec_ratio_share(u, num, 1n+dp), 1n+dp), Nat.mul(u, Nat.min(num, 1n+dp))) == True{} : Bool}:
  +clamped = Nat.min(num, 1n+dp)
  +q = Nat.div(u, 1n+dp)
  +r = Nat.mod(u, 1n+dp)
  +p1 = Nat.mul(Nat.mul(q, clamped), 1n+dp)
  +p2 = Nat.mul(Nat.div(Nat.mul(r, clamped), 1n+dp), 1n+dp)
  +h1_le = L.nat_le_subst_r(p1, p1, Nat.mul(Nat.mul(q, 1n+dp), clamped), vd_mul_swap_mid(q, clamped, 1n+dp), L.nat_le_refl(p1))
  +h2_le = L.nat_align_down_le(Nat.mul(r, clamped), dp)
  +h_sum_le = L.nat_add_le_mono(p1, Nat.mul(Nat.mul(q, 1n+dp), clamped), p2, Nat.mul(r, clamped), h1_le, h2_le)
  %Equal.sym(Nat, Nat.mul(Nat.add(Nat.mul(q, clamped), Nat.div(Nat.mul(r, clamped), 1n+dp)), 1n+dp), Nat.add(p1, p2), L.nat_mul_add_dist_r(Nat.mul(q, clamped), Nat.div(Nat.mul(r, clamped), 1n+dp), 1n+dp)) : {Nat.is_le(_, Nat.mul(u, clamped)) == True{} : Bool}
  +h_rhs1 = L.nat_le_subst_r(Nat.add(p1, p2), Nat.add(Nat.mul(Nat.mul(q, 1n+dp), clamped), Nat.mul(r, clamped)), Nat.mul(Nat.add(Nat.mul(q, 1n+dp), r), clamped), Equal.sym(Nat, Nat.mul(Nat.add(Nat.mul(q, 1n+dp), r), clamped), Nat.add(Nat.mul(Nat.mul(q, 1n+dp), clamped), Nat.mul(r, clamped)), L.nat_mul_add_dist_r(Nat.mul(q, 1n+dp), r, clamped)), h_sum_le)
  %L.nat_div_mod_r(u, dp) : {Nat.is_le(Nat.add(p1, p2), Nat.mul(_, clamped)) == True{} : Bool}
  h_rhs1

def vd_ratio_share_mul_le(+u: Nat, +num: Nat, +dp: Nat) -> {Nat.is_le(Nat.mul(vdec_ratio_share(u, num, 1n+dp), 1n+dp), Nat.mul(u, num)) == True{} : Bool}:
  L.nat_le_trans(
    Nat.mul(vdec_ratio_share(u, num, 1n+dp), 1n+dp),
    Nat.mul(u, Nat.min(num, 1n+dp)),
    Nat.mul(u, num),
    vd_ratio_share_mul_clamped(u, num, dp),
    L.nat_mul_le_mono_l(u, Nat.min(num, 1n+dp), num, L.nat_min_le_l(num, 1n+dp))
  )

def vdec_plan_pool_units(+total_units: Nat, +ratio_num: Nat, +ratio_den: Nat, +margin_units: Nat, +align: Nat) -> VdecPoolPlan:
  +req = vdec_ratio_share(total_units, ratio_num, ratio_den)
  +hbm_u = Nat.min(req, margin_units)
  +host_u = Nat.sub(total_units, hbm_u)
  VdecPoolPlan{Nat.mul(hbm_u, align), Nat.mul(host_u, align)}

# Plans split HBM + Host-RAM buffer pool bytes.
# Context/KV always wins: HBM allocation never exceeds usable_hbm_margin (aligned down when align > 0),
# and all remaining aligned pool capacity is placed in host RAM.
# rusty-bends: total
def vdec_plan_pool(+total_bytes: Nat, +ratio_num: Nat, +ratio_den: Nat, +usable_hbm_margin: Nat, +align: Nat) -> VdecPoolPlan:
  match align:
    case 0n:
      +hbm = Nat.min(vdec_ratio_share(total_bytes, ratio_num, ratio_den), usable_hbm_margin)
      VdecPoolPlan{hbm, Nat.sub(total_bytes, hbm)}
    case 1n+ap:
      +aligned_total = TB.align_up(total_bytes, 1n+ap)
      +total_units = Nat.div(aligned_total, 1n+ap)
      +margin_units = Nat.div(usable_hbm_margin, 1n+ap)
      vdec_plan_pool_units(total_units, ratio_num, ratio_den, margin_units, 1n+ap)

def vd_plan_units_total(+tu: Nat, +num: Nat, +den: Nat, +mu: Nat, +align: Nat) -> {vdec_plan_total(vdec_plan_pool_units(tu, num, den, mu, align)) == Nat.mul(tu, align) : Nat}:
  +req = vdec_ratio_share(tu, num, den)
  +hbm_u = Nat.min(req, mu)
  +hle = L.nat_le_trans(hbm_u, req, tu, L.nat_min_le_l(req, mu), vd_ratio_share_le(tu, num, den))
  %L.nat_mul_add_dist_r(hbm_u, Nat.sub(tu, hbm_u), align) : {_ == Nat.mul(tu, align) : Nat}
  %L.nat_add_comm(Nat.sub(tu, hbm_u), hbm_u) : {Nat.mul(_, align) == Nat.mul(tu, align) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.sub(tu, hbm_u), hbm_u), tu, L.nat_sub_add_cancel(tu, hbm_u, hle)) : {Nat.mul(_, align) == Nat.mul(tu, align) : Nat}
  {==}

# LAW VD.0: vdec_plan_hbm and vdec_plan_host reconstruct vdec_plan_total for every plan.
# promise: vdec_plan_hbm(p) + vdec_plan_host(p) always equals vdec_plan_total(p)
# catches: vdec_plan_host returns 0n instead of the host field
law vdec_plan_parts_sum_total:
  for +p: VdecPoolPlan
  {Nat.add(vdec_plan_hbm(p), vdec_plan_host(p)) == vdec_plan_total(p) : Nat}

def vdec_plan_parts_sum_total(p):
  match p:
    case VdecPoolPlan{hbm, host}:
      {==}

# LAW VD.1: Split pool bytes always sum to align_up(total_bytes, align).
# promise: vdec_plan_pool conserves total bytes so hbm_bytes + host_bytes equals align_up(total_bytes, align)
# catches: vdec_plan_pool_units computes host_u as total_units instead of Nat.sub(total_units, hbm_u)
law vdec_plan_pool_conserved:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +align: Nat
  {vdec_plan_total(vdec_plan_pool(total, num, den, margin, align)) == TB.align_up(total, align) : Nat}

def vdec_plan_pool_conserved(total, num, den, margin, align):
  match align:
    case 0n:
      +hbm = Nat.min(vdec_ratio_share(total, num, den), margin)
      +hle = L.nat_le_trans(hbm, vdec_ratio_share(total, num, den), total, L.nat_min_le_l(vdec_ratio_share(total, num, den), margin), vd_ratio_share_le(total, num, den))
      %L.nat_add_comm(Nat.sub(total, hbm), hbm) : {_ == total : Nat}
      L.nat_sub_add_cancel(total, hbm, hle)
    case 1n+ap:
      +at = TB.align_up(total, 1n+ap)
      +tu = Nat.div(at, 1n+ap)
      +mu = Nat.div(margin, 1n+ap)
      %Equal.sym(Nat, vdec_plan_total(vdec_plan_pool_units(tu, num, den, mu, 1n+ap)), Nat.mul(tu, 1n+ap), vd_plan_units_total(tu, num, den, mu, 1n+ap)) : {_ == at : Nat}
      vd_aligned_div_mul(at, ap, TB.align_up_is_multiple(total, ap))

# LAW VD.2: Planned pool total bytes always cover the requested total_bytes.
# promise: vdec_plan_pool total planned bytes are always at least the requested total_bytes
# catches: vdec_plan_pool rounds total_bytes down by dividing total_bytes directly without align_up
law vdec_plan_pool_covers_requested:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +align: Nat
  {Nat.is_le(total, vdec_plan_total(vdec_plan_pool(total, num, den, margin, align))) == True{} : Bool}

def vdec_plan_pool_covers_requested(total, num, den, margin, align):
  %Equal.sym(Nat, vdec_plan_total(vdec_plan_pool(total, num, den, margin, align)), TB.align_up(total, align), vdec_plan_pool_conserved(total, num, den, margin, align)) : {Nat.is_le(total, _) == True{} : Bool}
  TB.align_up_never_shrinks(total, align)

# LAW VD.3: Alignment padding added by vdec_plan_pool is strictly less than align.
# promise: vdec_plan_pool total planned bytes stay strictly below total_bytes + align for positive align
# catches: vdec_plan_pool adds a full extra align block beyond align_up
law vdec_plan_pool_tight_overhead:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +ap: Nat
  {Nat.is_lt(vdec_plan_total(vdec_plan_pool(total, num, den, margin, 1n+ap)), Nat.add(total, 1n+ap)) == True{} : Bool}

def vdec_plan_pool_tight_overhead(total, num, den, margin, ap):
  %Equal.sym(Nat, vdec_plan_total(vdec_plan_pool(total, num, den, margin, 1n+ap)), TB.align_up(total, 1n+ap), vdec_plan_pool_conserved(total, num, den, margin, 1n+ap)) : {Nat.is_lt(_, Nat.add(total, 1n+ap)) == True{} : Bool}
  TB.align_up_tight(total, ap)

# LAW VD.4: Planned HBM bytes NEVER exceed usable_hbm_margin (KV/context always wins).
# promise: vdec_plan_pool never allocates more HBM bytes than usable_hbm_margin
# catches: vdec_plan_pool_units returns req without clamping by Nat.min(req, margin_units)
law vdec_plan_pool_hbm_within_margin:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +align: Nat
  {Nat.is_le(vdec_plan_hbm(vdec_plan_pool(total, num, den, margin, align)), margin) == True{} : Bool}

def vdec_plan_pool_hbm_within_margin(total, num, den, margin, align):
  match align:
    case 0n:
      L.nat_min_le_r(vdec_ratio_share(total, num, den), margin)
    case 1n+ap:
      +tu = Nat.div(TB.align_up(total, 1n+ap), 1n+ap)
      +mu = Nat.div(margin, 1n+ap)
      +req = vdec_ratio_share(tu, num, den)
      +hm = L.nat_mul_le_mono_r(Nat.min(req, mu), mu, 1n+ap, L.nat_min_le_r(req, mu))
      L.nat_le_trans(Nat.mul(Nat.min(req, mu), 1n+ap), Nat.mul(mu, 1n+ap), margin, hm, L.nat_align_down_le(margin, ap))

# LAW VD.5: Planned HBM bytes are always an exact multiple of any positive align.
# promise: vdec_plan_pool HBM allocation is always an exact multiple of a positive alignment
# catches: vdec_plan_pool sets hbm_bytes directly to unaligned usable_hbm_margin without dividing by align
law vdec_plan_pool_hbm_aligned:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +ap: Nat
  {Nat.mod(vdec_plan_hbm(vdec_plan_pool(total, num, den, margin, 1n+ap)), 1n+ap) == 0n : Nat}

def vdec_plan_pool_hbm_aligned(total, num, den, margin, ap):
  +tu = Nat.div(TB.align_up(total, 1n+ap), 1n+ap)
  +mu = Nat.div(margin, 1n+ap)
  L.nat_mod_mul(Nat.min(vdec_ratio_share(tu, num, den), mu), ap)

# LAW VD.6: Planned Host-RAM bytes are always an exact multiple of any positive align.
# promise: vdec_plan_pool host-RAM allocation is always an exact multiple of a positive alignment
# catches: vdec_plan_pool computes host_bytes as unaligned Nat.sub(total_bytes, hbm_bytes)
law vdec_plan_pool_host_aligned:
  for +total: Nat
  for +num: Nat
  for +den: Nat
  for +margin: Nat
  for +ap: Nat
  {Nat.mod(vdec_plan_host(vdec_plan_pool(total, num, den, margin, 1n+ap)), 1n+ap) == 0n : Nat}

def vdec_plan_pool_host_aligned(total, num, den, margin, ap):
  +tu = Nat.div(TB.align_up(total, 1n+ap), 1n+ap)
  +mu = Nat.div(margin, 1n+ap)
  L.nat_mod_mul(Nat.sub(tu, Nat.min(vdec_ratio_share(tu, num, den), mu)), ap)

# LAW VD.7: Requesting 0 ratio_num (host-only split) always plans 0 HBM bytes.
# promise: requesting zero ratio numerator always plans 0 HBM bytes
# catches: vdec_ratio_share ignores ratio_num and returns units unconditionally
law vdec_plan_pool_zero_ratio_zero_hbm:
  for +total: Nat
  for +den: Nat
  for +margin: Nat
  for +align: Nat
  {vdec_plan_hbm(vdec_plan_pool(total, 0n, den, margin, align)) == 0n : Nat}

def vdec_plan_pool_zero_ratio_zero_hbm(total, den, margin, align):
  match align:
    case 0n:
      %Equal.sym(Nat, vdec_ratio_share(total, 0n, den), 0n, vd_ratio_share_zero(total, den)) : {Nat.min(_, margin) == 0n : Nat}
      {==}
    case 1n+ap:
      +tu = Nat.div(TB.align_up(total, 1n+ap), 1n+ap)
      %Equal.sym(Nat, vdec_ratio_share(tu, 0n, den), 0n, vd_ratio_share_zero(tu, den)) : {Nat.mul(Nat.min(_, Nat.div(margin, 1n+ap)), 1n+ap) == 0n : Nat}
      {==}

# LAW VD.8: Zero ratio denominator safely plans 0 HBM bytes without dividing by zero.
# promise: a zero ratio denominator always plans 0 HBM bytes
# catches: vdec_ratio_share ignores ratio_den == 0n and returns a positive share
law vdec_plan_pool_zero_den_zero_hbm:
  for +total: Nat
  for +num: Nat
  for +margin: Nat
  for +align: Nat
  {vdec_plan_hbm(vdec_plan_pool(total, num, 0n, margin, align)) == 0n : Nat}

def vdec_plan_pool_zero_den_zero_hbm(total, num, margin, align):
  match align:
    case 0n:
      {==}
    case 1n+ap:
      {==}

# LAW VD.9: Planned HBM bytes never exceed the requested HBM share ratio of align_up(total_bytes, align).
# promise: planned HBM bytes times positive ratio_den never exceeds align_up(total_bytes, align) times ratio_num
# catches: vdec_plan_pool_units allocates all margin_units regardless of ratio_num whenever ratio_num > 0
law vdec_plan_pool_hbm_within_ratio:
  for +total: Nat
  for +num: Nat
  for +dp: Nat
  for +margin: Nat
  for +align: Nat
  {Nat.is_le(Nat.mul(vdec_plan_hbm(vdec_plan_pool(total, num, 1n+dp, margin, align)), 1n+dp), Nat.mul(TB.align_up(total, align), num)) == True{} : Bool}

def vdec_plan_pool_hbm_within_ratio(total, num, dp, margin, align):
  match align:
    case 0n:
      +req = vdec_ratio_share(total, num, 1n+dp)
      +hbm = Nat.min(req, margin)
      +h1 = L.nat_mul_le_mono_r(hbm, req, 1n+dp, L.nat_min_le_l(req, margin))
      L.nat_le_trans(Nat.mul(hbm, 1n+dp), Nat.mul(req, 1n+dp), Nat.mul(total, num), h1, vd_ratio_share_mul_le(total, num, dp))
    case 1n+ap:
      +at = TB.align_up(total, 1n+ap)
      +tu = Nat.div(at, 1n+ap)
      +mu = Nat.div(margin, 1n+ap)
      +req = vdec_ratio_share(tu, num, 1n+dp)
      +hbm_u = Nat.min(req, mu)
      +h_le_req = L.nat_mul_le_mono_r(hbm_u, req, 1n+dp, L.nat_min_le_l(req, mu))
      +h_le_tu = L.nat_le_trans(Nat.mul(hbm_u, 1n+dp), Nat.mul(req, 1n+dp), Nat.mul(tu, num), h_le_req, vd_ratio_share_mul_le(tu, num, dp))
      +h_mul_ap = L.nat_mul_le_mono_r(Nat.mul(hbm_u, 1n+dp), Nat.mul(tu, num), 1n+ap, h_le_tu)
      +h_lhs_eq = vd_mul_swap_mid(hbm_u, 1n+ap, 1n+dp)
      +h_rhs_eq0 = vd_mul_swap_mid(tu, num, 1n+ap)
      +h_div_eq = vd_aligned_div_mul(at, ap, TB.align_up_is_multiple(total, ap))
      %Equal.sym(Nat, Nat.mul(Nat.mul(hbm_u, 1n+ap), 1n+dp), Nat.mul(Nat.mul(hbm_u, 1n+dp), 1n+ap), h_lhs_eq) : {Nat.is_le(_, Nat.mul(at, num)) == True{} : Bool}
      %h_div_eq : {Nat.is_le(Nat.mul(Nat.mul(hbm_u, 1n+dp), 1n+ap), Nat.mul(_, num)) == True{} : Bool}
      %h_rhs_eq0 : {Nat.is_le(Nat.mul(Nat.mul(hbm_u, 1n+dp), 1n+ap), _) == True{} : Bool}
      h_mul_ap

# LAW VD.10: Companion liveness bound — full 1:1 ratio with >= 1 aligned block of total and margin yields > 0 HBM.
# promise: requesting a 1:1 HBM ratio (ratio_den > 0) with at least one alignment unit of total and margin allocates positive HBM bytes
# catches: vdec_plan_pool_units hardcodes hbm_u to 0n (host-only stub)
law vdec_plan_pool_full_ratio_uses_hbm:
  for +dp: Nat
  for +extra_t: Nat
  for +extra_m: Nat
  for +ap: Nat
  {Nat.is_gt(vdec_plan_hbm(vdec_plan_pool(Nat.add(1n+ap, extra_t), 1n+dp, 1n+dp, Nat.add(1n+ap, extra_m), 1n+ap)), 0n) == True{} : Bool}

def vdec_plan_pool_full_ratio_uses_hbm(dp, extra_t, extra_m, ap):
  +t = Nat.add(1n+ap, extra_t)
  +m = Nat.add(1n+ap, extra_m)
  +at = TB.align_up(t, 1n+ap)
  +tu = Nat.div(at, 1n+ap)
  +mu = Nat.div(m, 1n+ap)
  +h_1_le_at = L.nat_le_trans(1n+ap, t, at, L.nat_add_le_r(1n+ap, extra_t), TB.align_up_never_shrinks(t, 1n+ap))
  +h_1_le_tu = vd_div_one_le(at, ap, h_1_le_at)
  +h_1_le_mu = G.g_div_holds_one(ap, extra_m)
  +h_share_eq = vd_ratio_share_full(tu, dp)
  +h_1_le_min = G.g_nat_le_min(vdec_ratio_share(tu, 1n+dp, 1n+dp), mu, 1n, L.nat_le_subst_r(1n, tu, vdec_ratio_share(tu, 1n+dp, 1n+dp), Equal.sym(Nat, vdec_ratio_share(tu, 1n+dp, 1n+dp), tu, h_share_eq), h_1_le_tu), h_1_le_mu)
  +h_1_le_prod = L.nat_mul_le_mono(1n, Nat.min(vdec_ratio_share(tu, 1n+dp, 1n+dp), mu), 1n, 1n+ap, h_1_le_min, vd_one_le_succ(ap))
  vd_le_one_imp_gt_zero(Nat.mul(Nat.min(vdec_ratio_share(tu, 1n+dp, 1n+dp), mu), 1n+ap), h_1_le_prod)

# LAW VD.10b: Full 1:1 HBM ratio with sufficient margin allocates the entire aligned pool to HBM.
# promise: requesting a 1:1 HBM ratio (ratio_den > 0) when margin covers the aligned pool allocates all aligned bytes to HBM
# catches: vdec_ratio_share replaces Nat.add with Nat.max, dropping remainder units on a 1:1 split
law vdec_plan_pool_full_ratio_fills_hbm:
  for +total: Nat
  for +dp: Nat
  for +extra_m: Nat
  for +ap: Nat
  {vdec_plan_hbm(vdec_plan_pool(total, 1n+dp, 1n+dp, Nat.add(TB.align_up(total, 1n+ap), extra_m), 1n+ap)) == TB.align_up(total, 1n+ap) : Nat}

def vdec_plan_pool_full_ratio_fills_hbm(total, dp, extra_m, ap):
  +at = TB.align_up(total, 1n+ap)
  +tu = Nat.div(at, 1n+ap)
  +mu = Nat.div(Nat.add(at, extra_m), 1n+ap)
  +h_tu_le_mu = vd_div_le_mono(at, Nat.add(at, extra_m), ap, L.nat_add_le_r(at, extra_m))
  %Equal.sym(Nat, vdec_ratio_share(tu, 1n+dp, 1n+dp), tu, vd_ratio_share_full(tu, dp)) : {Nat.mul(Nat.min(_, mu), 1n+ap) == at : Nat}
  %Equal.sym(Nat, Nat.min(tu, mu), tu, vd_min_of_le(tu, mu, h_tu_le_mu)) : {Nat.mul(_, 1n+ap) == at : Nat}
  vd_aligned_div_mul(at, ap, TB.align_up_is_multiple(total, ap))

# ============================================================================
# 3. Codec & Hardware Routing
# ============================================================================

type VdecMode is Data:
  VdecModeCpu{}
  VdecModeGaudi2{}
  VdecModeAuto{}

type VdecCodec is Data:
  VdecCodecH264{}
  VdecCodecHevc{}
  VdecCodecVp9{}
  VdecCodecJpegBaseline{}
  VdecCodecPng{}
  VdecCodecWebp{}
  VdecCodecGif{}
  VdecCodecBmp{}
  VdecCodecJpegOther{}

type VdecRoute is Data:
  VdecHw{}
  VdecCpuFallback{}

def vdec_is_hw(r: VdecRoute) -> Bool:
  match r:
    case VdecHw{}:
      True{}
    case VdecCpuFallback{}:
      False{}

def vdec_mode_allows_hw(mode: VdecMode) -> Bool:
  match mode:
    case VdecModeCpu{}:
      False{}
    case VdecModeGaudi2{}:
      True{}
    case VdecModeAuto{}:
      True{}

def vdec_codec_hw_supported(codec: VdecCodec) -> Bool:
  match codec:
    case VdecCodecH264{}:
      True{}
    case VdecCodecHevc{}:
      True{}
    case VdecCodecVp9{}:
      True{}
    case VdecCodecJpegBaseline{}:
      True{}
    case VdecCodecPng{}:
      False{}
    case VdecCodecWebp{}:
      False{}
    case VdecCodecGif{}:
      False{}
    case VdecCodecBmp{}:
      False{}
    case VdecCodecJpegOther{}:
      False{}

def vdec_auto_codec_hw_supported(codec: VdecCodec) -> Bool:
  match codec:
    case VdecCodecH264{}:
      True{}
    case VdecCodecHevc{}:
      True{}
    case VdecCodecVp9{}:
      True{}
    case VdecCodecJpegBaseline{}:
      False{}
    case VdecCodecPng{}:
      False{}
    case VdecCodecWebp{}:
      False{}
    case VdecCodecGif{}:
      False{}
    case VdecCodecBmp{}:
      False{}
    case VdecCodecJpegOther{}:
      False{}

def vdec_mode_codec_allowed(mode: VdecMode, codec: VdecCodec) -> Bool:
  match mode:
    case VdecModeCpu{}:
      False{}
    case VdecModeGaudi2{}:
      vdec_codec_hw_supported(codec)
    case VdecModeAuto{}:
      vdec_auto_codec_hw_supported(codec)

def vdec_dim_aligned(+w: Nat, +h: Nat, +dim_align: Nat) -> Bool:
  match dim_align:
    case 0n:
      True{}
    case 1n+ap:
      Bool.and(Nat.is_eq(Nat.mod(w, 1n+ap), 0n), Nat.is_eq(Nat.mod(h, 1n+ap), 0n))

def vdec_dims_ok(+w: Nat, +h: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +dim_align: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(
      Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
      Bool.and(
        Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)),
        vdec_dim_aligned(w, h, dim_align)
      )
    )
  )

def vdec_route_if(allow: Bool) -> VdecRoute:
  match allow:
    case True{}:
      VdecHw{}
    case False{}:
      VdecCpuFallback{}

def vdec_route(
  mode: VdecMode,
  +decoder_mask: Nat,
  hw_available: Bool,
  codec: VdecCodec,
  +width: Nat,
  +height: Nat,
  +min_w: Nat,
  +min_h: Nat,
  +max_w: Nat,
  +max_h: Nat,
  +dim_align: Nat
) -> VdecRoute:
  vdec_route_if(
    Bool.and(
      vdec_mode_codec_allowed(mode, codec),
      Bool.and(
        Nat.is_gt(decoder_mask, 0n),
        Bool.and(
          hw_available,
          vdec_dims_ok(width, height, min_w, min_h, max_w, max_h, dim_align)
        )
      )
    )
  )

# LAW VD.9: Explicit CPU mode always selects CPU fallback regardless of hardware state.
# promise: VdecModeCpu always routes to VdecCpuFallback regardless of hardware mask or codec
# catches: vdec_mode_allows_hw returns True{} for VdecModeCpu{}
law vdec_route_cpu_mode_always_fallback:
  for +mask: Nat
  for avail: Bool
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {vdec_route(VdecModeCpu{}, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align) == VdecCpuFallback{} : VdecRoute}

def vdec_route_cpu_mode_always_fallback(mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align):
  {==}

# LAW VD.10: Zero decoder_enabled_mask always falls back to CPU.
# promise: a zero decoder_enabled_mask always routes to VdecCpuFallback
# catches: vdec_route drops the Nat.is_gt(decoder_mask, 0n) check
law vdec_route_zero_mask_always_fallback:
  for mode: VdecMode
  for avail: Bool
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {vdec_route(mode, 0n, avail, codec, w, h, min_w, min_h, max_w, max_h, align) == VdecCpuFallback{} : VdecRoute}

def vdec_route_zero_mask_always_fallback(mode, avail, codec, w, h, min_w, min_h, max_w, max_h, align):
  +mc = vdec_mode_codec_allowed(mode, codec)
  %Equal.sym(Bool, Bool.and(mc, False{}), False{}, G.g_bool_and_false_r(mc)) : {vdec_route_if(_) == VdecCpuFallback{} : VdecRoute}
  {==}

# LAW VD.11: Unavailable hardware backend always falls back to CPU.
# promise: when hw_available is False, vdec_route always returns VdecCpuFallback
# catches: vdec_route ignores hw_available and hardcodes True{}
law vdec_route_unavailable_hw_always_fallback:
  for mode: VdecMode
  for +mask: Nat
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {vdec_route(mode, mask, False{}, codec, w, h, min_w, min_h, max_w, max_h, align) == VdecCpuFallback{} : VdecRoute}

def vdec_route_unavailable_hw_always_fallback(mode, mask, codec, w, h, min_w, min_h, max_w, max_h, align):
  +mc = vdec_mode_codec_allowed(mode, codec)
  +mk = Nat.is_gt(mask, 0n)
  %Equal.sym(Bool, Bool.and(mk, False{}), False{}, G.g_bool_and_false_r(mk)) : {vdec_route_if(Bool.and(mc, _)) == VdecCpuFallback{} : VdecRoute}
  %Equal.sym(Bool, Bool.and(mc, False{}), False{}, G.g_bool_and_false_r(mc)) : {vdec_route_if(_) == VdecCpuFallback{} : VdecRoute}
  {==}

def vd_unsup_auto_codec(codec: VdecCodec, hc: {vdec_codec_hw_supported(codec) == False{} : Bool}) -> {vdec_auto_codec_hw_supported(codec) == False{} : Bool}:
  match codec:
    case VdecCodecH264{}: hc
    case VdecCodecHevc{}: hc
    case VdecCodecVp9{}: hc
    case VdecCodecJpegBaseline{}: {==}
    case VdecCodecPng{}: {==}
    case VdecCodecWebp{}: {==}
    case VdecCodecGif{}: {==}
    case VdecCodecBmp{}: {==}
    case VdecCodecJpegOther{}: {==}

def vd_unsup_mode_codec(mode: VdecMode, codec: VdecCodec, hc: {vdec_codec_hw_supported(codec) == False{} : Bool}) -> {vdec_mode_codec_allowed(mode, codec) == False{} : Bool}:
  match mode:
    case VdecModeCpu{}: {==}
    case VdecModeGaudi2{}: hc
    case VdecModeAuto{}: vd_unsup_auto_codec(codec, hc)

def vd_unsup_codec_aux(
  mode: VdecMode,
  +mask: Nat,
  avail: Bool,
  +codec: VdecCodec,
  +w: Nat, +h: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +align: Nat,
  hc: {vdec_codec_hw_supported(codec) == False{} : Bool}
) -> {vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align)) == False{} : Bool}:
  +hmc = vd_unsup_mode_codec(mode, codec, hc)
  %Equal.sym(Bool, vdec_mode_codec_allowed(mode, codec), False{}, hmc) : {vdec_is_hw(vdec_route_if(Bool.and(_, Bool.and(Nat.is_gt(mask, 0n), Bool.and(avail, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, align)))))) == False{} : Bool}
  {==}

# LAW VD.12: Non-VDEC codecs (PNG, WebP, GIF, BMP, non-baseline JPEG) never route to hardware VDEC.
# promise: PNG, WebP, GIF, BMP, and non-baseline JPEG always route to CPU fallback
# catches: vdec_codec_hw_supported returns True{} for VdecCodecJpegOther{} (or Png/Webp/Gif/Bmp)
law vdec_route_unsupported_codecs_never_hw:
  for +mode: VdecMode
  for +mask: Nat
  for +avail: Bool
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {Bool.or(
    vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecPng{}, w, h, min_w, min_h, max_w, max_h, align)),
    Bool.or(
      vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecWebp{}, w, h, min_w, min_h, max_w, max_h, align)),
      Bool.or(
        vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecGif{}, w, h, min_w, min_h, max_w, max_h, align)),
        Bool.or(
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align)),
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align))
        )
      )
    )
  ) == False{} : Bool}

def vdec_route_unsupported_codecs_never_hw(mode, mask, avail, w, h, min_w, min_h, max_w, max_h, align):
  +p1 = vd_unsup_codec_aux(mode, mask, avail, VdecCodecPng{}, w, h, min_w, min_h, max_w, max_h, align, {==})
  +p2 = vd_unsup_codec_aux(mode, mask, avail, VdecCodecWebp{}, w, h, min_w, min_h, max_w, max_h, align, {==})
  +p3 = vd_unsup_codec_aux(mode, mask, avail, VdecCodecGif{}, w, h, min_w, min_h, max_w, max_h, align, {==})
  +p4 = vd_unsup_codec_aux(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align, {==})
  +p5 = vd_unsup_codec_aux(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align, {==})
  vd_or_false_both(
    vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecPng{}, w, h, min_w, min_h, max_w, max_h, align)),
    Bool.or(
      vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecWebp{}, w, h, min_w, min_h, max_w, max_h, align)),
      Bool.or(
        vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecGif{}, w, h, min_w, min_h, max_w, max_h, align)),
        Bool.or(
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align)),
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align))
        )
      )
    ),
    p1,
    vd_or_false_both(
      vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecWebp{}, w, h, min_w, min_h, max_w, max_h, align)),
      Bool.or(
        vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecGif{}, w, h, min_w, min_h, max_w, max_h, align)),
        Bool.or(
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align)),
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align))
        )
      ),
      p2,
      vd_or_false_both(
        vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecGif{}, w, h, min_w, min_h, max_w, max_h, align)),
        Bool.or(
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align)),
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align))
        ),
        p3,
        vd_or_false_both(
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecBmp{}, w, h, min_w, min_h, max_w, max_h, align)),
          vdec_is_hw(vdec_route(mode, mask, avail, VdecCodecJpegOther{}, w, h, min_w, min_h, max_w, max_h, align)),
          p4,
          p5
        )
      )
    )
  )

def vd_dims_zero_w(+h: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +align: Nat) -> {vdec_dims_ok(0n, h, min_w, min_h, max_w, max_h, align) == False{} : Bool}:
  {==}

def vd_dims_zero_h(+w: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +align: Nat) -> {vdec_dims_ok(w, 0n, min_w, min_h, max_w, max_h, align) == False{} : Bool}:
  match w:
    case 0n: {==}
    case 1n+_: {==}

def vd_route_dims_false(
  mode: VdecMode, +mask: Nat, avail: Bool, +codec: VdecCodec,
  +w: Nat, +h: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +align: Nat,
  hd: {vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, align) == False{} : Bool}
) -> {vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align)) == False{} : Bool}:
  +mc = vdec_mode_codec_allowed(mode, codec)
  +mk = Nat.is_gt(mask, 0n)
  %Equal.sym(Bool, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, align), False{}, hd) : {vdec_is_hw(vdec_route_if(Bool.and(mc, Bool.and(mk, Bool.and(avail, _))))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(avail, False{}), False{}, G.g_bool_and_false_r(avail)) : {vdec_is_hw(vdec_route_if(Bool.and(mc, Bool.and(mk, _)))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(mk, False{}), False{}, G.g_bool_and_false_r(mk)) : {vdec_is_hw(vdec_route_if(Bool.and(mc, _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(mc, False{}), False{}, G.g_bool_and_false_r(mc)) : {vdec_is_hw(vdec_route_if(_)) == False{} : Bool}
  {==}

# LAW VD.13: Zero width or zero height never routes to hardware VDEC.
# promise: zero width or zero height always routes to CPU fallback
# catches: vdec_dims_ok drops Nat.is_gt(w, 0n) or Nat.is_gt(h, 0n)
law vdec_route_zero_dim_fallback:
  for +mode: VdecMode
  for +mask: Nat
  for +avail: Bool
  for +codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {Bool.or(
    vdec_is_hw(vdec_route(mode, mask, avail, codec, 0n, h, min_w, min_h, max_w, max_h, align)),
    vdec_is_hw(vdec_route(mode, mask, avail, codec, w, 0n, min_w, min_h, max_w, max_h, align))
  ) == False{} : Bool}

def vdec_route_zero_dim_fallback(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align):
  vd_or_false_both(
    vdec_is_hw(vdec_route(mode, mask, avail, codec, 0n, h, min_w, min_h, max_w, max_h, align)),
    vdec_is_hw(vdec_route(mode, mask, avail, codec, w, 0n, min_w, min_h, max_w, max_h, align)),
    vd_route_dims_false(mode, mask, avail, codec, 0n, h, min_w, min_h, max_w, max_h, align, vd_dims_zero_w(h, min_w, min_h, max_w, max_h, align)),
    vd_route_dims_false(mode, mask, avail, codec, w, 0n, min_w, min_h, max_w, max_h, align, vd_dims_zero_h(w, min_w, min_h, max_w, max_h, align))
  )

def vd_is_hw_route_if(b: Bool) -> {vdec_is_hw(vdec_route_if(b)) == b : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def vd_route_imp_dims(
  +mode: VdecMode, +mask: Nat, +avail: Bool, +codec: VdecCodec,
  +w: Nat, +h: Nat, +min_w: Nat, +min_h: Nat, +max_w: Nat, +max_h: Nat, +align: Nat,
  +y: Bool,
  hy: {Bool.and(vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, align), y) == False{} : Bool}
) -> {Bool.and(vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align)), y) == False{} : Bool}:
  +dok = vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, align)
  +cond = Bool.and(vdec_mode_codec_allowed(mode, codec), Bool.and(Nat.is_gt(mask, 0n), Bool.and(avail, dok)))
  %Equal.sym(Bool, vdec_is_hw(vdec_route_if(cond)), cond, vd_is_hw_route_if(cond)) : {Bool.and(_, y) == False{} : Bool}
  vd_and_excl_3(vdec_mode_codec_allowed(mode, codec), Nat.is_gt(mask, 0n), avail, dok, y, hy)

# LAW VD.14: Dimensions below (min_w, min_h) never route to hardware VDEC.
# promise: dimensions below min_w or min_h always route to CPU fallback
# catches: vdec_dims_ok omits Nat.is_le(min_w, w) or Nat.is_le(min_h, h)
law vdec_route_below_min_dim_fallback:
  for mode: VdecMode
  for +mask: Nat
  for avail: Bool
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {Bool.and(vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align)), Bool.or(Nat.is_lt(w, min_w), Nat.is_lt(h, min_h))) == False{} : Bool}

def vdec_route_below_min_dim_fallback(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align):
  +h_min = vd_bool_and_or_excl(
    Nat.is_le(min_w, w),
    Nat.is_le(min_h, h),
    Nat.is_lt(w, min_w),
    Nat.is_lt(h, min_h),
    G.g_le_lt_excl(min_w, w),
    G.g_le_lt_excl(min_h, h)
  )
  +h_dims = vd_and_mid_excl(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
    Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), vdec_dim_aligned(w, h, align)),
    Bool.or(Nat.is_lt(w, min_w), Nat.is_lt(h, min_h)),
    h_min
  )
  vd_route_imp_dims(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align, Bool.or(Nat.is_lt(w, min_w), Nat.is_lt(h, min_h)), h_dims)

# LAW VD.15: Dimensions above (max_w, max_h) never route to hardware VDEC.
# promise: dimensions above max_w or max_h always route to CPU fallback
# catches: vdec_dims_ok omits Nat.is_le(w, max_w) or Nat.is_le(h, max_h)
law vdec_route_above_max_dim_fallback:
  for mode: VdecMode
  for +mask: Nat
  for avail: Bool
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {Bool.and(vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align)), Bool.or(Nat.is_gt(w, max_w), Nat.is_gt(h, max_h))) == False{} : Bool}

def vd_gt_eq_lt_swap(+a: Nat, +b: Nat) -> {Nat.is_gt(a, b) == Nat.is_lt(b, a) : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+ap 1n+bp: vd_gt_eq_lt_swap(ap, bp)

def vd_le_gt_excl(+a: Nat, +b: Nat) -> {Bool.and(Nat.is_le(a, b), Nat.is_gt(a, b)) == False{} : Bool}:
  %Equal.sym(Bool, Nat.is_gt(a, b), Nat.is_lt(b, a), vd_gt_eq_lt_swap(a, b)) : {Bool.and(Nat.is_le(a, b), _) == False{} : Bool}
  G.g_le_lt_excl(a, b)

def vdec_route_above_max_dim_fallback(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align):
  +h_max = vd_bool_and_or_excl(
    Nat.is_le(w, max_w),
    Nat.is_le(h, max_h),
    Nat.is_gt(w, max_w),
    Nat.is_gt(h, max_h),
    vd_le_gt_excl(w, max_w),
    vd_le_gt_excl(h, max_h)
  )
  +h_tail = G.g_and_guard(
    Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)),
    vdec_dim_aligned(w, h, align),
    Bool.or(Nat.is_gt(w, max_w), Nat.is_gt(h, max_h)),
    h_max
  )
  +h_dims = vd_and_tail2_excl(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
    Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), vdec_dim_aligned(w, h, align)),
    Bool.or(Nat.is_gt(w, max_w), Nat.is_gt(h, max_h)),
    h_tail
  )
  vd_route_imp_dims(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, align, Bool.or(Nat.is_gt(w, max_w), Nat.is_gt(h, max_h)), h_dims)

# LAW VD.16: Unaligned dimensions under positive dim_align never route to hardware VDEC.
# promise: dimensions not aligned to a positive dim_align always route to CPU fallback
# catches: vdec_dims_ok omits vdec_dim_aligned(w, h, dim_align)
law vdec_route_unaligned_dim_fallback:
  for mode: VdecMode
  for +mask: Nat
  for avail: Bool
  for codec: VdecCodec
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +ap: Nat
  {Bool.and(
    vdec_is_hw(vdec_route(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, 1n+ap)),
    Bool.or(Bool.not(Nat.is_eq(Nat.mod(w, 1n+ap), 0n)), Bool.not(Nat.is_eq(Nat.mod(h, 1n+ap), 0n)))
  ) == False{} : Bool}

def vdec_route_unaligned_dim_fallback(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, ap):
  +ew = Nat.is_eq(Nat.mod(w, 1n+ap), 0n)
  +eh = Nat.is_eq(Nat.mod(h, 1n+ap), 0n)
  +h_aln = vd_bool_and_or_excl(ew, eh, Bool.not(ew), Bool.not(eh), vd_not_eq_and_eq_false(ew), vd_not_eq_and_eq_false(eh))
  +h_tail = G.g_and_tail(
    Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)),
    Bool.and(ew, eh),
    Bool.or(Bool.not(ew), Bool.not(eh)),
    h_aln
  )
  +h_dims = vd_and_tail2_excl(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
    Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), Bool.and(ew, eh)),
    Bool.or(Bool.not(ew), Bool.not(eh)),
    h_tail
  )
  vd_route_imp_dims(mode, mask, avail, codec, w, h, min_w, min_h, max_w, max_h, 1n+ap, Bool.or(Bool.not(ew), Bool.not(eh)), h_dims)

def vd_bool_or_t_r(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def vd_and_r_true_imp_false(a: Bool, b: Bool, hb: {b == True{} : Bool}, hab: {Bool.and(a, b) == False{} : Bool}) -> {a == False{} : Bool}:
  match a:
    case False{}: {==}
    case True{}:
      %hb : {Bool.and(True{}, _) == False{} : Bool}
      hab

def vd_one_lt_two_plus(+ap: Nat) -> {Nat.is_lt(1n, 2n+ap) == True{} : Bool}:
  {==}

def vd_mod_plus1_not_zero(+q: Nat, +ap: Nat) -> {Nat.is_eq(Nat.mod(Nat.add(Nat.mul(q, 2n+ap), 1n), 2n+ap), 0n) == False{} : Bool}:
  +hm = L.nat_mod_split(q, 1n, 1n+ap, vd_one_lt_two_plus(ap))
  %Equal.sym(Nat, Nat.mod(Nat.add(Nat.mul(q, 2n+ap), 1n), 2n+ap), 1n, hm) : {Nat.is_eq(_, 0n) == False{} : Bool}
  {==}

# LAW VD.16a: Unaligned width witness (width == 1 mod align under Gaudi2 H.264 with aligned height) routes to CPU fallback.
# promise: Gaudi2 H.264 with width congruent to 1 mod align (align >= 2) and aligned height routes to CPU fallback
# catches: vdec_dim_aligned drops the width alignment check (left operand of Bool.and)
law vdec_route_unaligned_width_fallback:
  for +qw: Nat
  for +qh: Nat
  for +ap: Nat
  {vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, Nat.add(Nat.mul(qw, 2n+ap), 1n), Nat.mul(1n+qh, 2n+ap), 1n, 1n, Nat.add(Nat.mul(qw, 2n+ap), 1n), Nat.mul(1n+qh, 2n+ap), 2n+ap)) == False{} : Bool}

def vdec_route_unaligned_width_fallback(qw, qh, ap):
  +w = Nat.add(Nat.mul(qw, 2n+ap), 1n)
  +h = Nat.mul(1n+qh, 2n+ap)
  +hw = vd_mod_plus1_not_zero(qw, ap)
  +h_or = Equal.sym(Bool, True{}, Bool.or(Bool.not(Nat.is_eq(Nat.mod(w, 2n+ap), 0n)), Bool.not(Nat.is_eq(Nat.mod(h, 2n+ap), 0n))), %Equal.sym(Bool, Nat.is_eq(Nat.mod(w, 2n+ap), 0n), False{}, hw) : {True{} == Bool.or(Bool.not(_), Bool.not(Nat.is_eq(Nat.mod(h, 2n+ap), 0n))) : Bool} {==})
  +h_all = vdec_route_unaligned_dim_fallback(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, w, h, 1n, 1n, w, h, 1n+ap)
  vd_and_r_true_imp_false(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, w, h, 1n, 1n, w, h, 2n+ap)),
    Bool.or(Bool.not(Nat.is_eq(Nat.mod(w, 2n+ap), 0n)), Bool.not(Nat.is_eq(Nat.mod(h, 2n+ap), 0n))),
    h_or,
    h_all
  )

# LAW VD.16b: Unaligned height witness (height == 1 mod align under Gaudi2 H.264 with aligned width) routes to CPU fallback.
# promise: Gaudi2 H.264 with height congruent to 1 mod align (align >= 2) and aligned width routes to CPU fallback
# catches: vdec_dim_aligned drops the height alignment check (right operand of Bool.and)
law vdec_route_unaligned_height_fallback:
  for +qw: Nat
  for +qh: Nat
  for +ap: Nat
  {vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, Nat.mul(1n+qw, 2n+ap), Nat.add(Nat.mul(qh, 2n+ap), 1n), 1n, 1n, Nat.mul(1n+qw, 2n+ap), Nat.add(Nat.mul(qh, 2n+ap), 1n), 2n+ap)) == False{} : Bool}

def vd_or_not_false_r(x: Bool, y: Bool, hy: {y == False{} : Bool}) -> {Bool.or(x, Bool.not(y)) == True{} : Bool}:
  %Equal.sym(Bool, y, False{}, hy) : {Bool.or(x, Bool.not(_)) == True{} : Bool}
  vd_bool_or_t_r(x)

def vdec_route_unaligned_height_fallback(qw, qh, ap):
  +w = Nat.mul(1n+qw, 2n+ap)
  +h = Nat.add(Nat.mul(qh, 2n+ap), 1n)
  +hh = vd_mod_plus1_not_zero(qh, ap)
  +h_or = vd_or_not_false_r(Bool.not(Nat.is_eq(Nat.mod(w, 2n+ap), 0n)), Nat.is_eq(Nat.mod(h, 2n+ap), 0n), hh)
  +h_all = vdec_route_unaligned_dim_fallback(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, w, h, 1n, 1n, w, h, 1n+ap)
  vd_and_r_true_imp_false(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n, True{}, VdecCodecH264{}, w, h, 1n, 1n, w, h, 2n+ap)),
    Bool.or(Bool.not(Nat.is_eq(Nat.mod(w, 2n+ap), 0n)), Bool.not(Nat.is_eq(Nat.mod(h, 2n+ap), 0n))),
    h_or,
    h_all
  )

def vd_mul_one_r(+x: Nat) -> {Nat.mul(x, 1n) == x : Nat}:
  match x:
    case 0n: {==}
    case 1n+p:
      %Equal.sym(Nat, Nat.mul(p, 1n), p, vd_mul_one_r(p)) : {1n+_ == 1n+p : Nat}
      {==}

def vd_le_mul_pos(+x: Nat, +ap: Nat) -> {Nat.is_le(x, Nat.mul(x, 1n+ap)) == True{} : Bool}:
  +h1 = L.nat_mul_le_mono(x, x, 1n, 1n+ap, L.nat_le_refl(x), vd_one_le_succ(ap))
  %vd_mul_one_r(x) : {Nat.is_le(_, Nat.mul(x, 1n+ap)) == True{} : Bool}
  h1

def vd_valid_hw_mode_codec_ok(
  +mode: VdecMode,
  +mp: Nat,
  +codec: VdecCodec,
  +mw_p: Nat, +mh_p: Nat,
  +qw: Nat, +qh: Nat, +dw: Nat, +dh: Nat, +ap: Nat,
  hc: {vdec_mode_codec_allowed(mode, codec) == True{} : Bool}
) -> {vdec_is_hw(vdec_route(mode, 1n+mp, True{}, codec, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)) == True{} : Bool}:
  +min_w = Nat.add(1n, mw_p)
  +min_h = Nat.add(1n, mh_p)
  +bw = Nat.add(min_w, qw)
  +bh = Nat.add(min_h, qh)
  +w = Nat.mul(bw, 1n+ap)
  +h = Nat.mul(bh, 1n+ap)
  +max_w = Nat.add(w, dw)
  +max_h = Nat.add(h, dh)
  +h_min_w = L.nat_le_trans(min_w, bw, w, L.nat_add_le_r(min_w, qw), vd_le_mul_pos(bw, ap))
  +h_min_h = L.nat_le_trans(min_h, bh, h, L.nat_add_le_r(min_h, qh), vd_le_mul_pos(bh, ap))
  +h_pos_w = L.nat_le_trans(1n, min_w, w, vd_one_le_succ(mw_p), h_min_w)
  +h_pos_h = L.nat_le_trans(1n, min_h, h, vd_one_le_succ(mh_p), h_min_h)
  +h_gt_w = vd_le_one_imp_gt_zero(w, h_pos_w)
  +h_gt_h = vd_le_one_imp_gt_zero(h, h_pos_h)
  +h_mw = L.nat_mod_mul(bw, ap)
  +h_mh = L.nat_mod_mul(bh, ap)
  +h_eq_w = Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(w, 1n+ap), 0n), %Equal.sym(Nat, Nat.mod(w, 1n+ap), 0n, h_mw) : {True{} == Nat.is_eq(_, 0n) : Bool} {==})
  +h_eq_h = Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(h, 1n+ap), 0n), %Equal.sym(Nat, Nat.mod(h, 1n+ap), 0n, h_mh) : {True{} == Nat.is_eq(_, 0n) : Bool} {==})
  +h_dok = G.g_bool_and_tt(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)), Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), Bool.and(Nat.is_eq(Nat.mod(w, 1n+ap), 0n), Nat.is_eq(Nat.mod(h, 1n+ap), 0n)))),
    vd_and_tt_2(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n), h_gt_w, h_gt_h),
    G.g_bool_and_tt(
      Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
      Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), Bool.and(Nat.is_eq(Nat.mod(w, 1n+ap), 0n), Nat.is_eq(Nat.mod(h, 1n+ap), 0n))),
      vd_and_tt_2(Nat.is_le(min_w, w), Nat.is_le(min_h, h), h_min_w, h_min_h),
      G.g_bool_and_tt(
        Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)),
        Bool.and(Nat.is_eq(Nat.mod(w, 1n+ap), 0n), Nat.is_eq(Nat.mod(h, 1n+ap), 0n)),
        vd_and_tt_2(Nat.is_le(w, max_w), Nat.is_le(h, max_h), L.nat_add_le_r(w, dw), L.nat_add_le_r(h, dh)),
        vd_and_tt_2(Nat.is_eq(Nat.mod(w, 1n+ap), 0n), Nat.is_eq(Nat.mod(h, 1n+ap), 0n), h_eq_w, h_eq_h)
      )
    )
  )
  +h_allow = vd_and_tt_4(vdec_mode_codec_allowed(mode, codec), Nat.is_gt(1n+mp, 0n), True{}, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, 1n+ap), hc, {==}, {==}, h_dok)
  +cond = Bool.and(vdec_mode_codec_allowed(mode, codec), Bool.and(Nat.is_gt(1n+mp, 0n), Bool.and(True{}, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, 1n+ap))))
  %Equal.sym(Bool, cond, True{}, h_allow) : {vdec_is_hw(vdec_route_if(_)) == True{} : Bool}
  {==}

# LAW VD.17: Companion liveness bound — explicit Gaudi2 mode routes all 4 HW codecs (H264, HEVC, VP9, Baseline JPEG) to VdecHw for arbitrary positive minima when mask != 0, hw_available, and aligned dims fit.
# promise: explicit Gaudi2 mode routes all four VDEC codecs to VdecHw for arbitrary positive minima when hardware is available, mask is nonzero, and dimensions fit aligned bounds
# catches: vdec_route adds a min_w == 1n restriction or returns VdecCpuFallback{} for VdecCodecVp9{}
law vdec_route_valid_hw_selected:
  for +mp: Nat
  for +mw_p: Nat
  for +mh_p: Nat
  for +qw: Nat
  for +qh: Nat
  for +dw: Nat
  for +dh: Nat
  for +ap: Nat
  {Bool.and(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecH264{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    Bool.and(
      vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
      Bool.and(
        vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
        vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecJpegBaseline{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap))
      )
    )
  ) == True{} : Bool}

def vdec_route_valid_hw_selected(mp, mw_p, mh_p, qw, qh, dw, dh, ap):
  vd_and_tt_4(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecH264{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecJpegBaseline{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vd_valid_hw_mode_codec_ok(VdecModeGaudi2{}, mp, VdecCodecH264{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==}),
    vd_valid_hw_mode_codec_ok(VdecModeGaudi2{}, mp, VdecCodecHevc{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==}),
    vd_valid_hw_mode_codec_ok(VdecModeGaudi2{}, mp, VdecCodecVp9{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==}),
    vd_valid_hw_mode_codec_ok(VdecModeGaudi2{}, mp, VdecCodecJpegBaseline{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==})
  )

def vd_zero_align_codec_ok(
  +mp: Nat,
  +codec: VdecCodec,
  +mw_p: Nat, +mh_p: Nat,
  +qw: Nat, +qh: Nat, +dw: Nat, +dh: Nat,
  hc: {vdec_codec_hw_supported(codec) == True{} : Bool}
) -> {vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, codec, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)) == True{} : Bool}:
  +min_w = Nat.add(1n, mw_p)
  +min_h = Nat.add(1n, mh_p)
  +w = Nat.add(min_w, qw)
  +h = Nat.add(min_h, qh)
  +max_w = Nat.add(w, dw)
  +max_h = Nat.add(h, dh)
  +h_min_w = L.nat_add_le_r(min_w, qw)
  +h_min_h = L.nat_add_le_r(min_h, qh)
  +h_pos_w = L.nat_le_trans(1n, min_w, w, vd_one_le_succ(mw_p), h_min_w)
  +h_pos_h = L.nat_le_trans(1n, min_h, h, vd_one_le_succ(mh_p), h_min_h)
  +h_gt_w = vd_le_one_imp_gt_zero(w, h_pos_w)
  +h_gt_h = vd_le_one_imp_gt_zero(h, h_pos_h)
  +h_dok = G.g_bool_and_tt(
    Bool.and(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n)),
    Bool.and(Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)), Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), True{})),
    vd_and_tt_2(Nat.is_gt(w, 0n), Nat.is_gt(h, 0n), h_gt_w, h_gt_h),
    G.g_bool_and_tt(
      Bool.and(Nat.is_le(min_w, w), Nat.is_le(min_h, h)),
      Bool.and(Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)), True{}),
      vd_and_tt_2(Nat.is_le(min_w, w), Nat.is_le(min_h, h), h_min_w, h_min_h),
      G.g_bool_and_tt(
        Bool.and(Nat.is_le(w, max_w), Nat.is_le(h, max_h)),
        True{},
        vd_and_tt_2(Nat.is_le(w, max_w), Nat.is_le(h, max_h), L.nat_add_le_r(w, dw), L.nat_add_le_r(h, dh)),
        {==}
      )
    )
  )
  +h_allow = vd_and_tt_4(vdec_codec_hw_supported(codec), Nat.is_gt(1n+mp, 0n), True{}, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, 0n), hc, {==}, {==}, h_dok)
  +cond = Bool.and(vdec_codec_hw_supported(codec), Bool.and(Nat.is_gt(1n+mp, 0n), Bool.and(True{}, vdec_dims_ok(w, h, min_w, min_h, max_w, max_h, 0n))))
  %Equal.sym(Bool, cond, True{}, h_allow) : {vdec_is_hw(vdec_route_if(_)) == True{} : Bool}
  {==}

# LAW VD.18: Zero dim_align disables alignment restriction and accepts arbitrary positive in-bounds dimensions for all 4 VDEC codecs under explicit Gaudi2 mode.
# promise: zero dim_align disables alignment checks so arbitrary positive in-bounds dimensions under Gaudi2 mode route all four VDEC codecs to VdecHw
# catches: vdec_dim_aligned returns False{} on 0n (or vdec_route adds a min_w == 1n restriction)
law vdec_route_zero_align_allows_hw:
  for +mp: Nat
  for +mw_p: Nat
  for +mh_p: Nat
  for +qw: Nat
  for +qh: Nat
  for +dw: Nat
  for +dh: Nat
  {Bool.and(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecH264{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
    Bool.and(
      vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
      Bool.and(
        vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
        vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecJpegBaseline{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n))
      )
    )
  ) == True{} : Bool}

def vdec_route_zero_align_allows_hw(mp, mw_p, mh_p, qw, qh, dw, dh):
  vd_and_tt_4(
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecH264{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
    vdec_is_hw(vdec_route(VdecModeGaudi2{}, 1n+mp, True{}, VdecCodecJpegBaseline{}, Nat.add(1n+mw_p, qw), Nat.add(1n+mh_p, qh), 1n+mw_p, 1n+mh_p, Nat.add(Nat.add(1n+mw_p, qw), dw), Nat.add(Nat.add(1n+mh_p, qh), dh), 0n)),
    vd_zero_align_codec_ok(mp, VdecCodecH264{}, mw_p, mh_p, qw, qh, dw, dh, {==}),
    vd_zero_align_codec_ok(mp, VdecCodecHevc{}, mw_p, mh_p, qw, qh, dw, dh, {==}),
    vd_zero_align_codec_ok(mp, VdecCodecVp9{}, mw_p, mh_p, qw, qh, dw, dh, {==}),
    vd_zero_align_codec_ok(mp, VdecCodecJpegBaseline{}, mw_p, mh_p, qw, qh, dw, dh, {==})
  )

# LAW VD.18a: Auto mode routes baseline JPEG to CPU fallback to preserve Section 7 token-identity exactness.
# promise: default auto mode always routes baseline JPEG to CPU fallback to preserve bit-exact image decoding
# catches: vdec_auto_codec_hw_supported returns True{} for VdecCodecJpegBaseline{}
law vdec_route_auto_jpeg_always_fallback:
  for +mask: Nat
  for avail: Bool
  for +w: Nat
  for +h: Nat
  for +min_w: Nat
  for +min_h: Nat
  for +max_w: Nat
  for +max_h: Nat
  for +align: Nat
  {vdec_route(VdecModeAuto{}, mask, avail, VdecCodecJpegBaseline{}, w, h, min_w, min_h, max_w, max_h, align) == VdecCpuFallback{} : VdecRoute}

def vdec_route_auto_jpeg_always_fallback(mask, avail, w, h, min_w, min_h, max_w, max_h, align):
  {==}

# LAW VD.18b: Companion liveness bound — auto mode routes H.264, HEVC, and VP9 to VdecHw when hardware is available and aligned bounds hold.
# promise: auto mode routes H.264, HEVC, and VP9 to VdecHw for arbitrary positive minima when hardware is available, mask is nonzero, and dimensions fit aligned bounds
# catches: vdec_auto_codec_hw_supported returns False{} for VdecCodecH264{}
law vdec_route_auto_video_hw_selected:
  for +mp: Nat
  for +mw_p: Nat
  for +mh_p: Nat
  for +qw: Nat
  for +qh: Nat
  for +dw: Nat
  for +dh: Nat
  for +ap: Nat
  {Bool.and(
    vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecH264{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    Bool.and(
      vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
      vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap))
    )
  ) == True{} : Bool}

def vdec_route_auto_video_hw_selected(mp, mw_p, mh_p, qw, qh, dw, dh, ap):
  vd_and_tt_3(
    vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecH264{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecHevc{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vdec_is_hw(vdec_route(VdecModeAuto{}, 1n+mp, True{}, VdecCodecVp9{}, Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), 1n+mw_p, 1n+mh_p, Nat.add(Nat.mul(Nat.add(1n+mw_p, qw), 1n+ap), dw), Nat.add(Nat.mul(Nat.add(1n+mh_p, qh), 1n+ap), dh), 1n+ap)),
    vd_valid_hw_mode_codec_ok(VdecModeAuto{}, mp, VdecCodecH264{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==}),
    vd_valid_hw_mode_codec_ok(VdecModeAuto{}, mp, VdecCodecHevc{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==}),
    vd_valid_hw_mode_codec_ok(VdecModeAuto{}, mp, VdecCodecVp9{}, mw_p, mh_p, qw, qh, dw, dh, ap, {==})
  )

# ============================================================================
# 4. Frame / DPB Slot Pool Accounting
# ============================================================================

type VdecSlotPool is Data:
  VdecSlotPool{allocated: Nat, free: Nat}

def vdec_slot_init(cap: Nat) -> VdecSlotPool:
  VdecSlotPool{0n, cap}

def vdec_slot_allocated(p: VdecSlotPool) -> Nat:
  match p:
    case VdecSlotPool{a, _}:
      a

def vdec_slot_free(p: VdecSlotPool) -> Nat:
  match p:
    case VdecSlotPool{_, f}:
      f

def vdec_slot_total(p: VdecSlotPool) -> Nat:
  match p:
    case VdecSlotPool{a, f}:
      Nat.add(a, f)

def vdec_slot_can_acquire(p: VdecSlotPool, req: Nat) -> Bool:
  Nat.is_le(req, vdec_slot_free(p))

def vdec_slot_can_release(p: VdecSlotPool, rel: Nat) -> Bool:
  Nat.is_le(rel, vdec_slot_allocated(p))

def vdec_slot_acquire_if(a: Nat, f: Nat, +req: Nat, ok: Bool) -> VdecSlotPool:
  match ok:
    case True{}:
      VdecSlotPool{Nat.add(a, req), Nat.sub(f, req)}
    case False{}:
      VdecSlotPool{a, f}

def vdec_slot_acquire(p: VdecSlotPool, +req: Nat) -> VdecSlotPool:
  match p:
    case VdecSlotPool{a, +f}:
      vdec_slot_acquire_if(a, f, req, Nat.is_le(req, f))

def vdec_slot_release_if(a: Nat, f: Nat, +rel: Nat, ok: Bool) -> VdecSlotPool:
  match ok:
    case True{}:
      VdecSlotPool{Nat.sub(a, rel), Nat.add(f, rel)}
    case False{}:
      VdecSlotPool{a, f}

def vdec_slot_release(p: VdecSlotPool, +rel: Nat) -> VdecSlotPool:
  match p:
    case VdecSlotPool{+a, f}:
      vdec_slot_release_if(a, f, rel, Nat.is_le(rel, a))

def vd_slot_acq_step_eq(+a: Nat, +fp: Nat, +rp: Nat, ok: Bool) -> {vdec_slot_total(vdec_slot_acquire_if(a, 1n+fp, 1n+rp, ok)) == vdec_slot_total(vdec_slot_acquire_if(1n+a, fp, rp, ok)) : Nat}:
  match ok:
    case True{}:
      %L.nat_add_succ_r(a, rp) : {Nat.add(Nat.add(a, 1n+rp), Nat.sub(fp, rp)) == Nat.add(_, Nat.sub(fp, rp)) : Nat}
      {==}
    case False{}:
      L.nat_add_succ_r(a, fp)

def vd_slot_acq_conserved_aux(+f: Nat, +req: Nat, +a: Nat) -> {vdec_slot_total(vdec_slot_acquire_if(a, f, req, Nat.is_le(req, f))) == Nat.add(a, f) : Nat}:
  match f req:
    case 0n 0n:
      L.nat_add_zero_r(Nat.add(a, 0n))
    case 0n 1n+rp:
      {==}
    case 1n+fp 0n:
      %L.nat_add_zero_r(a) : {Nat.add(Nat.add(a, 0n), 1n+fp) == Nat.add(_, 1n+fp) : Nat}
      {==}
    case 1n+fp 1n+rp:
      Equal.trans(
        Nat,
        vdec_slot_total(vdec_slot_acquire_if(a, 1n+fp, 1n+rp, Nat.is_le(rp, fp))),
        vdec_slot_total(vdec_slot_acquire_if(1n+a, fp, rp, Nat.is_le(rp, fp))),
        Nat.add(a, 1n+fp),
        vd_slot_acq_step_eq(a, fp, rp, Nat.is_le(rp, fp)),
        Equal.trans(
          Nat,
          vdec_slot_total(vdec_slot_acquire_if(1n+a, fp, rp, Nat.is_le(rp, fp))),
          1n+Nat.add(a, fp),
          Nat.add(a, 1n+fp),
          vd_slot_acq_conserved_aux(fp, rp, 1n+a),
          Equal.sym(Nat, Nat.add(a, 1n+fp), 1n+Nat.add(a, fp), L.nat_add_succ_r(a, fp))
        )
      )

def vd_slot_rel_step_eq(+ap: Nat, +f: Nat, +rp: Nat, ok: Bool) -> {vdec_slot_total(vdec_slot_release_if(1n+ap, f, 1n+rp, ok)) == vdec_slot_total(vdec_slot_release_if(ap, 1n+f, rp, ok)) : Nat}:
  match ok:
    case True{}:
      %L.nat_add_succ_r(f, rp) : {Nat.add(Nat.sub(ap, rp), Nat.add(f, 1n+rp)) == Nat.add(Nat.sub(ap, rp), _) : Nat}
      {==}
    case False{}:
      Equal.sym(Nat, Nat.add(ap, 1n+f), 1n+Nat.add(ap, f), L.nat_add_succ_r(ap, f))

def vd_slot_rel_conserved_aux(+a: Nat, +f: Nat, +rel: Nat) -> {vdec_slot_total(vdec_slot_release_if(a, f, rel, Nat.is_le(rel, a))) == Nat.add(a, f) : Nat}:
  match a rel:
    case 0n 0n:
      L.nat_add_zero_r(f)
    case 0n 1n+rp:
      {==}
    case 1n+ap 0n:
      %L.nat_add_zero_r(f) : {1n+Nat.add(ap, Nat.add(f, 0n)) == 1n+Nat.add(ap, _) : Nat}
      {==}
    case 1n+ap 1n+rp:
      Equal.trans(
        Nat,
        vdec_slot_total(vdec_slot_release_if(1n+ap, f, 1n+rp, Nat.is_le(rp, ap))),
        vdec_slot_total(vdec_slot_release_if(ap, 1n+f, rp, Nat.is_le(rp, ap))),
        1n+Nat.add(ap, f),
        vd_slot_rel_step_eq(ap, f, rp, Nat.is_le(rp, ap)),
        Equal.trans(
          Nat,
          vdec_slot_total(vdec_slot_release_if(ap, 1n+f, rp, Nat.is_le(rp, ap))),
          Nat.add(ap, 1n+f),
          1n+Nat.add(ap, f),
          vd_slot_rel_conserved_aux(ap, 1n+f, rp),
          L.nat_add_succ_r(ap, f)
        )
      )

def vd_slot_alloc_le_total(p: VdecSlotPool) -> {True{} == Nat.is_le(vdec_slot_allocated(p), vdec_slot_total(p)) : Bool}:
  match p:
    case VdecSlotPool{a, f}:
      Equal.sym(Bool, Nat.is_le(a, Nat.add(a, f)), True{}, L.nat_add_le_r(a, f))

# LAW VD.19: Initializing a VDEC slot pool sets total slots == cap.
# promise: vdec_slot_init initializes total slots equal to capacity
# catches: vdec_slot_init returns VdecSlotPool{0n, 0n} ignoring cap
law vdec_slot_init_conserved:
  for cap: Nat
  {vdec_slot_total(vdec_slot_init(cap)) == cap : Nat}

def vdec_slot_init_conserved(cap):
  {==}

# LAW VD.20: Initializing a VDEC slot pool sets allocated == 0 and free == cap.
# promise: vdec_slot_init puts all cap slots into free and zero into allocated
# catches: vdec_slot_init returns VdecSlotPool{1n, cap} or swaps fields to VdecSlotPool{cap, 0n}
law vdec_slot_init_all_free:
  for cap: Nat
  {vdec_slot_init(cap) == VdecSlotPool{0n, cap} : VdecSlotPool}

def vdec_slot_init_all_free(cap):
  {==}

# LAW VD.21: Acquiring slots preserves allocated + free == capacity.
# promise: vdec_slot_acquire always conserves allocated + free == capacity
# catches: vdec_slot_acquire_if decrements free without incrementing allocated
law vdec_slot_acquire_conserved:
  for +a: Nat
  for +f: Nat
  for +req: Nat
  {vdec_slot_total(vdec_slot_acquire(VdecSlotPool{a, f}, req)) == Nat.add(a, f) : Nat}

def vdec_slot_acquire_conserved(a, f, req):
  vd_slot_acq_conserved_aux(f, req, a)

# LAW VD.22: Releasing slots preserves allocated + free == capacity.
# promise: vdec_slot_release always conserves allocated + free == capacity
# catches: vdec_slot_release_if increments free without decrementing allocated
law vdec_slot_release_conserved:
  for +a: Nat
  for +f: Nat
  for +rel: Nat
  {vdec_slot_total(vdec_slot_release(VdecSlotPool{a, f}, rel)) == Nat.add(a, f) : Nat}

def vdec_slot_release_conserved(a, f, rel):
  vd_slot_rel_conserved_aux(a, f, rel)

# LAW VD.23: Releasing more slots than allocated (double-free / underflow) is a strict no-op.
# promise: attempting to release more VDEC slots than allocated leaves the pool unchanged
# catches: vdec_slot_release passes True{} instead of Nat.is_le(rel, a)
law vdec_slot_double_free_noop:
  for +a: Nat
  for +f: Nat
  for +extra: Nat
  {vdec_slot_release(VdecSlotPool{a, f}, Nat.add(a, 1n+extra)) == VdecSlotPool{a, f} : VdecSlotPool}

def vdec_slot_double_free_noop(a, f, extra):
  %Equal.sym(Bool, Nat.is_le(Nat.add(a, 1n+extra), a), False{}, G.g_nat_le_add_succ_false(a, extra)) : {vdec_slot_release_if(a, f, Nat.add(a, 1n+extra), _) == VdecSlotPool{a, f} : VdecSlotPool}
  {==}

# LAW VD.24: Acquiring more slots than free (exhausted DPB/pool) is a strict no-op.
# promise: attempting to acquire more VDEC slots than free leaves the pool unchanged
# catches: vdec_slot_acquire passes True{} instead of Nat.is_le(req, f)
law vdec_slot_exhausted_noop:
  for +a: Nat
  for +f: Nat
  for +extra: Nat
  {vdec_slot_acquire(VdecSlotPool{a, f}, Nat.add(f, 1n+extra)) == VdecSlotPool{a, f} : VdecSlotPool}

def vdec_slot_exhausted_noop(a, f, extra):
  %Equal.sym(Bool, Nat.is_le(Nat.add(f, 1n+extra), f), False{}, G.g_nat_le_add_succ_false(f, extra)) : {vdec_slot_acquire_if(a, f, Nat.add(f, 1n+extra), _) == VdecSlotPool{a, f} : VdecSlotPool}
  {==}

# LAW VD.25: Allocated slots never exceed total pool capacity.
# promise: vdec_slot_acquire never allows allocated slots to exceed capacity
# catches: vdec_slot_acquire skips capacity check and increases allocated beyond capacity
law vdec_slot_allocated_bounded:
  for +a: Nat
  for +f: Nat
  for +req: Nat
  {Nat.is_le(vdec_slot_allocated(vdec_slot_acquire(VdecSlotPool{a, f}, req)), Nat.add(a, f)) == True{} : Bool}

def vdec_slot_allocated_bounded(a, f, req):
  %vdec_slot_acquire_conserved(a, f, req) : {Nat.is_le(vdec_slot_allocated(vdec_slot_acquire(VdecSlotPool{a, f}, req)), _) == True{} : Bool}
  Equal.sym(Bool, True{}, Nat.is_le(vdec_slot_allocated(vdec_slot_acquire(VdecSlotPool{a, f}, req)), vdec_slot_total(vdec_slot_acquire(VdecSlotPool{a, f}, req))), vd_slot_alloc_le_total(vdec_slot_acquire(VdecSlotPool{a, f}, req)))

# LAW VD.26: Companion liveness — acquiring when enough slots are free increases allocated by req.
# promise: acquiring req VDEC slots when at least req are free increases allocated by req
# catches: vdec_slot_acquire always leaves VdecSlotPool unchanged
law vdec_slot_acquire_grants_when_free:
  for +a: Nat
  for +req: Nat
  for +rem: Nat
  {vdec_slot_allocated(vdec_slot_acquire(VdecSlotPool{a, Nat.add(req, rem)}, req)) == Nat.add(a, req) : Nat}

def vdec_slot_acquire_grants_when_free(a, req, rem):
  %Equal.sym(Bool, Nat.is_le(req, Nat.add(req, rem)), True{}, L.nat_add_le_r(req, rem)) : {vdec_slot_allocated(vdec_slot_acquire_if(a, Nat.add(req, rem), req, _)) == Nat.add(a, req) : Nat}
  {==}

# LAW VD.27: Companion liveness — releasing rel of (a + rel) allocated slots leaves a allocated.
# promise: releasing rel VDEC slots when at least rel are allocated restores allocated to a
# catches: vdec_slot_release always leaves VdecSlotPool unchanged
law vdec_slot_release_reclaims_allocated:
  for +a: Nat
  for +rel: Nat
  for +f: Nat
  {vdec_slot_allocated(vdec_slot_release(VdecSlotPool{Nat.add(a, rel), f}, rel)) == a : Nat}

def vdec_slot_release_reclaims_allocated(a, rel, f):
  %Equal.sym(Bool, Nat.is_le(rel, Nat.add(a, rel)), True{}, L.nat_add_le_l(a, rel)) : {vdec_slot_allocated(vdec_slot_release_if(Nat.add(a, rel), f, rel, _)) == a : Nat}
  L.nat_add_sub_cancel_r(a, rel)

# LAW VD.28: vdec_slot_can_acquire returns True when free >= req.
# promise: vdec_slot_can_acquire returns True when free slots are at least requested slots
# catches: vdec_slot_can_acquire always returns False{}
law vdec_slot_can_acquire_when_free:
  for +a: Nat
  for +req: Nat
  for +rem: Nat
  {vdec_slot_can_acquire(VdecSlotPool{a, Nat.add(req, rem)}, req) == True{} : Bool}

def vdec_slot_can_acquire_when_free(a, req, rem):
  L.nat_add_le_r(req, rem)

# LAW VD.29: vdec_slot_can_acquire returns False when req > free.
# promise: vdec_slot_can_acquire returns False when requested slots exceed free slots
# catches: vdec_slot_can_acquire always returns True{}
law vdec_slot_cannot_acquire_when_short:
  for +a: Nat
  for +f: Nat
  for +extra: Nat
  {vdec_slot_can_acquire(VdecSlotPool{a, f}, Nat.add(f, 1n+extra)) == False{} : Bool}

def vdec_slot_cannot_acquire_when_short(a, f, extra):
  G.g_nat_le_add_succ_false(f, extra)

# LAW VD.30: vdec_slot_can_release returns True when allocated >= rel.
# promise: vdec_slot_can_release returns True when allocated slots are at least release count
# catches: vdec_slot_can_release always returns False{}
law vdec_slot_can_release_when_allocated:
  for +a: Nat
  for +rel: Nat
  for +f: Nat
  {vdec_slot_can_release(VdecSlotPool{Nat.add(a, rel), f}, rel) == True{} : Bool}

def vdec_slot_can_release_when_allocated(a, rel, f):
  L.nat_add_le_l(a, rel)

# LAW VD.31: vdec_slot_can_release returns False when rel > allocated.
# promise: vdec_slot_can_release returns False when release count exceeds allocated slots
# catches: vdec_slot_can_release always returns True{}
law vdec_slot_cannot_release_when_short:
  for +a: Nat
  for +f: Nat
  for +extra: Nat
  {vdec_slot_can_release(VdecSlotPool{a, f}, Nat.add(a, 1n+extra)) == False{} : Bool}

def vdec_slot_cannot_release_when_short(a, f, extra):
  G.g_nat_le_add_succ_false(a, extra)
