# Slice 2B — Verified HBM Pre-Allocation Planning & 5-Category Ledger Accounting
# Formally specifies and proves:
#   - Usable HBM capacity clamping, exact fit/shortfall partitioning, context-first prefix-slot priority
#   - 5-category byte-exact HBM allocation ledger conservation

import Base
import nat_lemmas.bend as L

# ============================================================================
# 1. Helper Nat arithmetic lemmas (erased before Rust codegen)
# ============================================================================

def hb_add_zero(a: Nat) -> {Nat.add(a, 0n) == a : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %hb_add_zero(p) : {1n+Nat.add(p, 0n) == 1n+_ : Nat}
      {==}

def hb_add_succ_r(a: Nat, b: Nat) -> {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %hb_add_succ_r(p, b) : {1n+Nat.add(p, 1n+b) == 1n+_ : Nat}
      {==}

def hb_add_assoc(a: Nat, b: Nat, c: Nat) -> {Nat.add(Nat.add(a, b), c) == Nat.add(a, Nat.add(b, c)) : Nat}:
  match a:
    case 0n: {==}
    case 1n+p:
      %hb_add_assoc(p, b, c) : {1n+Nat.add(Nat.add(p, b), c) == 1n+_ : Nat}
      {==}

def hb_add_comm(+a: Nat, +b: Nat) -> {Nat.add(a, b) == Nat.add(b, a) : Nat}:
  match a:
    case 0n:
      Equal.sym(Nat, Nat.add(b, 0n), b, hb_add_zero(b))
    case 1n+p:
      %Equal.sym(Nat, Nat.add(b, 1n+p), 1n+Nat.add(b, p), hb_add_succ_r(b, p)) : {1n+Nat.add(p, b) == _ : Nat}
      %hb_add_comm(p, b) : {1n+Nat.add(p, b) == 1n+_ : Nat}
      {==}

def hb_sub_zero(a: Nat) -> {Nat.sub(a, 0n) == a : Nat}:
  match a:
    case 0n: {==}
    case 1n+_: {==}

def hb_sub_ge_zero(t: Nat, extra: Nat) -> {Nat.sub(t, Nat.add(t, extra)) == 0n : Nat}:
  match t:
    case 0n: {==}
    case 1n+p:
      hb_sub_ge_zero(p, extra)

def hb_le_refl(n: Nat) -> {True{} == Nat.is_le(n, n) : Bool}:
  match n:
    case 0n: {==}
    case 1n+p:
      hb_le_refl(p)

def hb_le_step_r_zero(xp: Nat, h: {False{} == True{} : Bool}) -> {Nat.is_le(xp, 0n) == True{} : Bool}:
  match xp:
    case 0n: {==}
    case 1n+_: h

def hb_le_step_r(x: Nat, y: Nat, h: {Nat.is_le(x, y) == True{} : Bool}) -> {Nat.is_le(x, 1n+y) == True{} : Bool}:
  match x y:
    case 0n _:
      {==}
    case 1n+xp 0n:
      hb_le_step_r_zero(xp, h)
    case 1n+xp 1n+yp:
      hb_le_step_r(xp, yp, h)

def hb_sub_le_self(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.sub(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      Equal.sym(Bool, True{}, Nat.is_le(ap, ap), hb_le_refl(ap))
    case 1n+ap 1n+bp:
      hb_le_step_r(Nat.sub(ap, bp), ap, hb_sub_le_self(ap, bp))

def hb_min_le_l(+a: Nat, +b: Nat) -> {Nat.is_le(Nat.min(a, b), a) == True{} : Bool}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      {==}
    case 1n+ap 1n+bp:
      hb_min_le_l(ap, bp)

def hb_gt_add_succ_true(u: Nat, extra: Nat) -> {True{} == Nat.is_gt(Nat.add(u, 1n+extra), u) : Bool}:
  match u:
    case 0n: {==}
    case 1n+p:
      hb_gt_add_succ_true(p, extra)

# ============================================================================
# 2. HBM Capacity, Fit / Shortfall & 5-Category Ledger
# ============================================================================

type HbmCat is Data:
  CatWeights{}
  CatKv{}
  CatCheckpoints{}
  CatScratch{}
  CatOther{}

type HbmLedger is Data:
  HbmLedger{weights: Nat, kv: Nat, checkpoints: Nat, scratch: Nat, other: Nat}

type HbmFit is Data:
  HbmFits{margin: Nat}
  HbmShort{shortfall: Nat}

# Usable HBM: total - (driver_base + spare), saturating safely at 0 (no underflow).
def hbm_usable(total: Nat, driver_base: Nat, spare: Nat) -> Nat:
  Nat.sub(total, Nat.add(driver_base, spare))

def hbm_check_fit_if(+planned: Nat, +usable: Nat, fits: Bool) -> HbmFit:
  match fits:
    case True{}:
      HbmFits{Nat.sub(usable, planned)}
    case False{}:
      HbmShort{Nat.sub(planned, usable)}

def hbm_check_fit(+planned: Nat, +usable: Nat) -> HbmFit:
  hbm_check_fit_if(planned, usable, Nat.is_le(planned, usable))

def hbm_fit_ok(f: HbmFit) -> Bool:
  match f:
    case HbmFits{_}:
      True{}
    case HbmShort{_}:
      False{}

# Reconstruct exact conservation across fit/shortfall:
#   HbmFits{m}  => planned + m == usable
#   HbmShort{s} => usable + s == planned
def hbm_fit_reconstruct_lhs(f: HbmFit, planned: Nat, usable: Nat) -> Nat:
  match f:
    case HbmFits{m}:
      Nat.add(planned, m)
    case HbmShort{s}:
      Nat.add(usable, s)

def hbm_fit_reconstruct_rhs(f: HbmFit, planned: Nat, usable: Nat) -> Nat:
  match f:
    case HbmFits{_}:
      usable
    case HbmShort{_}:
      planned

def hbm_ledger_empty() -> HbmLedger:
  HbmLedger{0n, 0n, 0n, 0n, 0n}

def hbm_ledger_add(l: HbmLedger, cat: HbmCat, bytes: Nat) -> HbmLedger:
  match l:
    case HbmLedger{w, kv, ck, sc, ot}:
      match cat:
        case CatWeights{}:
          HbmLedger{Nat.add(w, bytes), kv, ck, sc, ot}
        case CatKv{}:
          HbmLedger{w, Nat.add(kv, bytes), ck, sc, ot}
        case CatCheckpoints{}:
          HbmLedger{w, kv, Nat.add(ck, bytes), sc, ot}
        case CatScratch{}:
          HbmLedger{w, kv, ck, Nat.add(sc, bytes), ot}
        case CatOther{}:
          HbmLedger{w, kv, ck, sc, Nat.add(ot, bytes)}

def hbm_ledger_total(l: HbmLedger) -> Nat:
  match l:
    case HbmLedger{w, kv, ck, sc, ot}:
      Nat.add(w, Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))))

def hbm_ledger_matches(l: HbmLedger, w: Nat, kv: Nat, ck: Nat, sc: Nat, ot: Nat) -> Bool:
  match l:
    case HbmLedger{lw, lkv, lck, lsc, lot}:
      Bool.and(
        Nat.is_eq(lw, w),
        Bool.and(
          Nat.is_eq(lkv, kv),
          Bool.and(
            Nat.is_eq(lck, ck),
            Bool.and(Nat.is_eq(lsc, sc), Nat.is_eq(lot, ot))
          )
        )
      )

# Context ALWAYS comes before prefix-reuse snapshot slots.
def hbm_grant_prefix_if(+req_slots: Nat, slot_bytes: Nat, base_planned: Nat, usable: Nat, refuse: Bool) -> Nat:
  match refuse:
    case True{}:
      0n
    case False{}:
      Nat.min(req_slots, Nat.div(Nat.sub(usable, base_planned), slot_bytes))

def hbm_grant_prefix_slots(+req_slots: Nat, +slot_bytes: Nat, +base_planned: Nat, +usable: Nat) -> Nat:
  hbm_grant_prefix_if(
    req_slots,
    slot_bytes,
    base_planned,
    usable,
    Bool.or(Nat.is_gt(base_planned, usable), Nat.is_eq(slot_bytes, 0n))
  )

# ============================================================================
# 3. Verified HBM Budget & Ledger Laws
# ============================================================================

# LAW HB.1: When driver overhead alone >= total HBM, usable HBM is 0 (no underflow).
law hbm_usable_zero_when_exceeded:
  for +t: Nat
  for +extra: Nat
  for +spare: Nat
  {hbm_usable(t, Nat.add(t, extra), spare) == 0n : Nat}

def hbm_usable_zero_when_exceeded(t, extra, spare):
  %Equal.sym(Nat, Nat.add(Nat.add(t, extra), spare), Nat.add(t, Nat.add(extra, spare)), hb_add_assoc(t, extra, spare)) : {Nat.sub(t, _) == 0n : Nat}
  hb_sub_ge_zero(t, Nat.add(extra, spare))

# LAW HB.2: Usable HBM NEVER exceeds total HBM.
law hbm_usable_le_total:
  for +t: Nat
  for +b: Nat
  for +s: Nat
  {Nat.is_le(hbm_usable(t, b, s), t) == True{} : Bool}

def hbm_usable_le_total(t, b, s):
  hb_sub_le_self(t, Nat.add(b, s))

# Helper proof for fit/shortfall exact partition:
def hb_fit_step_eq(
  +pp: Nat,
  +up: Nat,
  fits: Bool,
  ih: {hbm_fit_reconstruct_lhs(hbm_check_fit_if(pp, up, fits), pp, up) == hbm_fit_reconstruct_rhs(hbm_check_fit_if(pp, up, fits), pp, up) : Nat}
) -> {hbm_fit_reconstruct_lhs(hbm_check_fit_if(1n+pp, 1n+up, fits), 1n+pp, 1n+up) == hbm_fit_reconstruct_rhs(hbm_check_fit_if(1n+pp, 1n+up, fits), 1n+pp, 1n+up) : Nat}:
  match fits:
    case True{}:
      %ih : {1n+Nat.add(pp, Nat.sub(up, pp)) == 1n+_ : Nat}
      {==}
    case False{}:
      %ih : {1n+Nat.add(up, Nat.sub(pp, up)) == 1n+_ : Nat}
      {==}

def hb_fit_partition_aux(+p: Nat, +u: Nat) -> {hbm_fit_reconstruct_lhs(hbm_check_fit_if(p, u, Nat.is_le(p, u)), p, u) == hbm_fit_reconstruct_rhs(hbm_check_fit_if(p, u, Nat.is_le(p, u)), p, u) : Nat}:
  match p u:
    case 0n 0n:
      {==}
    case 0n 1n+up:
      {==}
    case 1n+pp 0n:
      {==}
    case 1n+pp 1n+up:
      hb_fit_step_eq(pp, up, Nat.is_le(pp, up), hb_fit_partition_aux(pp, up))

# LAW HB.3: Fit/shortfall strictly partitions planned vs usable bytes with zero rounding loss.
law hbm_fit_partition_exact:
  for +p: Nat
  for +u: Nat
  {hbm_fit_reconstruct_lhs(hbm_check_fit(p, u), p, u) == hbm_fit_reconstruct_rhs(hbm_check_fit(p, u), p, u) : Nat}

def hbm_fit_partition_exact(p, u):
  hb_fit_partition_aux(p, u)

# Helper: pull +b from inside any nested Nat.add to the right
def hb_pull_r(+x: Nat, +y: Nat, +b: Nat) -> {Nat.add(Nat.add(x, b), y) == Nat.add(Nat.add(x, y), b) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(x, b), y), Nat.add(x, Nat.add(b, y)), hb_add_assoc(x, b, y)) : {_ == Nat.add(Nat.add(x, y), b) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(x, y), b), Nat.add(x, Nat.add(y, b)), hb_add_assoc(x, y, b)) : {Nat.add(x, Nat.add(b, y)) == _ : Nat}
  %hb_add_comm(b, y) : {Nat.add(x, Nat.add(b, y)) == Nat.add(x, _) : Nat}
  {==}

def hb_lift_add_r(+k: Nat, +s: Nat, +t: Nat, +b: Nat, e: {s == Nat.add(t, b) : Nat}) -> {Nat.add(k, s) == Nat.add(Nat.add(k, t), b) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(k, t), b), Nat.add(k, Nat.add(t, b)), hb_add_assoc(k, t, b)) : {Nat.add(k, s) == _ : Nat}
  %e : {Nat.add(k, s) == Nat.add(k, _) : Nat}
  {==}

# LAW HB.4: Adding `bytes` to ANY of the 5 HBM ledger categories increases total by EXACTLY `bytes`.
law hbm_ledger_add_conserved:
  for +w: Nat
  for +kv: Nat
  for +ck: Nat
  for +sc: Nat
  for +ot: Nat
  for cat: HbmCat
  for +b: Nat
  {hbm_ledger_total(hbm_ledger_add(HbmLedger{w, kv, ck, sc, ot}, cat, b)) == Nat.add(hbm_ledger_total(HbmLedger{w, kv, ck, sc, ot}), b) : Nat}

def hbm_ledger_add_conserved(w, kv, ck, sc, ot, cat, b):
  match cat:
    case CatWeights{}:
      hb_pull_r(w, Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))), b)
    case CatKv{}:
      hb_lift_add_r(
        w,
        Nat.add(Nat.add(kv, b), Nat.add(ck, Nat.add(sc, ot))),
        Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))),
        b,
        hb_pull_r(kv, Nat.add(ck, Nat.add(sc, ot)), b)
      )
    case CatCheckpoints{}:
      hb_lift_add_r(
        w,
        Nat.add(kv, Nat.add(Nat.add(ck, b), Nat.add(sc, ot))),
        Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))),
        b,
        hb_lift_add_r(
          kv,
          Nat.add(Nat.add(ck, b), Nat.add(sc, ot)),
          Nat.add(ck, Nat.add(sc, ot)),
          b,
          hb_pull_r(ck, Nat.add(sc, ot), b)
        )
      )
    case CatScratch{}:
      hb_lift_add_r(
        w,
        Nat.add(kv, Nat.add(ck, Nat.add(Nat.add(sc, b), ot))),
        Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))),
        b,
        hb_lift_add_r(
          kv,
          Nat.add(ck, Nat.add(Nat.add(sc, b), ot)),
          Nat.add(ck, Nat.add(sc, ot)),
          b,
          hb_lift_add_r(
            ck,
            Nat.add(Nat.add(sc, b), ot),
            Nat.add(sc, ot),
            b,
            hb_pull_r(sc, ot, b)
          )
        )
      )
    case CatOther{}:
      hb_lift_add_r(
        w,
        Nat.add(kv, Nat.add(ck, Nat.add(sc, Nat.add(ot, b)))),
        Nat.add(kv, Nat.add(ck, Nat.add(sc, ot))),
        b,
        hb_lift_add_r(
          kv,
          Nat.add(ck, Nat.add(sc, Nat.add(ot, b))),
          Nat.add(ck, Nat.add(sc, ot)),
          b,
          hb_lift_add_r(
            ck,
            Nat.add(sc, Nat.add(ot, b)),
            Nat.add(sc, ot),
            b,
            Equal.sym(Nat, Nat.add(Nat.add(sc, ot), b), Nat.add(sc, Nat.add(ot, b)), hb_add_assoc(sc, ot, b))
          )
        )
      )

def hb_zero_le(n: Nat) -> {Nat.is_le(0n, n) == True{} : Bool}:
  match n:
    case 0n: {==}
    case 1n+_: {==}

# Helper for hbm_grant_prefix_if <= req_slots
def hb_grant_le_req_if(+req: Nat, sb: Nat, bp: Nat, u: Nat, refuse: Bool) -> {Nat.is_le(hbm_grant_prefix_if(req, sb, bp, u, refuse), req) == True{} : Bool}:
  match refuse:
    case True{}:
      hb_zero_le(req)
    case False{}:
      hb_min_le_l(req, Nat.div(Nat.sub(u, bp), sb))

# LAW HB.5: Granted prefix-reuse slots NEVER exceed requested slots.
law hbm_prefix_slots_bounded_by_req:
  for +req: Nat
  for +sb: Nat
  for +bp: Nat
  for +u: Nat
  {Nat.is_le(hbm_grant_prefix_slots(req, sb, bp, u), req) == True{} : Bool}

def hbm_prefix_slots_bounded_by_req(req, sb, bp, u):
  hb_grant_le_req_if(req, sb, bp, u, Bool.or(Nat.is_gt(bp, u), Nat.is_eq(sb, 0n)))

# LAW HB.6: If base context exceeds usable HBM, prefix-reuse slots granted == 0 (context always wins).
law hbm_prefix_slots_zero_when_context_over:
  for +req: Nat
  for +sb: Nat
  for +u: Nat
  for +extra: Nat
  {hbm_grant_prefix_slots(req, sb, Nat.add(u, 1n+extra), u) == 0n : Nat}

def hbm_prefix_slots_zero_when_context_over(req, sb, u, extra):
  %hb_gt_add_succ_true(u, extra) : {hbm_grant_prefix_if(req, sb, Nat.add(u, 1n+extra), u, Bool.or(_, Nat.is_eq(sb, 0n))) == 0n : Nat}
  {==}

def hb_or_true_r_zero(+req: Nat, bp: Nat, u: Nat, b: Bool) -> {hbm_grant_prefix_if(req, 0n, bp, u, Bool.or(b, True{})) == 0n : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

# LAW HB.7: Zero slot_bytes never divides by zero (grants 0 slots safely).
law hbm_prefix_slots_zero_bytes_safe:
  for +req: Nat
  for +bp: Nat
  for +u: Nat
  {hbm_grant_prefix_slots(req, 0n, bp, u) == 0n : Nat}

def hbm_prefix_slots_zero_bytes_safe(req, bp, u):
  hb_or_true_r_zero(req, bp, u, Nat.is_gt(bp, u))

# LAW HB.8: When total HBM covers base + spare, usable HBM never exceeds remaining headroom.
# promise: hbm_usable never exceeds total - (base + spare) when total >= base + spare
# catches: hbm_usable ignores spare and returns Nat.sub(total, base)
law hbm_usable_within_remaining:
  for +b: Nat
  for +s: Nat
  for +rem: Nat
  {Nat.is_le(hbm_usable(Nat.add(Nat.add(b, s), rem), b, s), rem) == True{} : Bool}

def hbm_usable_within_remaining(b, s, rem):
  %Equal.sym(Nat, Nat.sub(Nat.add(Nat.add(b, s), rem), Nat.add(b, s)), rem, L.nat_add_sub_cancel_l(Nat.add(b, s), rem)) : {Nat.is_le(_, rem) == True{} : Bool}
  L.nat_le_refl(rem)

def hb_not_gt_add(+bp: Nat, +rem: Nat) -> {Nat.is_gt(bp, Nat.add(bp, rem)) == False{} : Bool}:
  match bp rem:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+bpp _:
      hb_not_gt_add(bpp, rem)

def hb_grant_fit_aux(+req: Nat, +sb: Nat, +bp: Nat, +rem: Nat) -> {Nat.is_le(Nat.add(bp, Nat.mul(hbm_grant_prefix_if(req, sb, bp, Nat.add(bp, rem), Nat.is_eq(sb, 0n)), sb)), Nat.add(bp, rem)) == True{} : Bool}:
  match sb:
    case 0n:
      %Equal.sym(Nat, Nat.add(bp, 0n), bp, L.nat_add_zero_r(bp)) : {Nat.is_le(_, Nat.add(bp, rem)) == True{} : Bool}
      L.nat_add_le_r(bp, rem)
    case 1n+sbp:
      %Equal.sym(Nat, Nat.sub(Nat.add(bp, rem), bp), rem, L.nat_add_sub_cancel_l(bp, rem)) : {Nat.is_le(Nat.add(bp, Nat.mul(Nat.min(req, Nat.div(_, 1n+sbp)), 1n+sbp)), Nat.add(bp, rem)) == True{} : Bool}
      +g_le = L.nat_min_le_r(req, Nat.div(rem, 1n+sbp))
      +mul_le = L.nat_mul_le_mono_r(Nat.min(req, Nat.div(rem, 1n+sbp)), Nat.div(rem, 1n+sbp), 1n+sbp, g_le)
      +bytes_le = L.nat_le_trans(Nat.mul(Nat.min(req, Nat.div(rem, 1n+sbp)), 1n+sbp), Nat.mul(Nat.div(rem, 1n+sbp), 1n+sbp), rem, mul_le, L.nat_align_down_le(rem, sbp))
      L.nat_add_le_mono(bp, bp, Nat.mul(Nat.min(req, Nat.div(rem, 1n+sbp)), 1n+sbp), rem, L.nat_le_refl(bp), bytes_le)

# LAW HB.9: Granted prefix-reuse slots never push base_planned + granted * slot_bytes past usable HBM.
# promise: granted prefix-reuse slots keep base_planned + granted * slot_bytes within usable HBM
# catches: hbm_grant_prefix_slots returns req_slots without clamping to remaining usable bytes
law hbm_prefix_slots_fit_usable:
  for +req: Nat
  for +sb: Nat
  for +bp: Nat
  for +rem: Nat
  {Nat.is_le(Nat.add(bp, Nat.mul(hbm_grant_prefix_slots(req, sb, bp, Nat.add(bp, rem)), sb)), Nat.add(bp, rem)) == True{} : Bool}

def hbm_prefix_slots_fit_usable(req, sb, bp, rem):
  %Equal.sym(Bool, Nat.is_gt(bp, Nat.add(bp, rem)), False{}, hb_not_gt_add(bp, rem)) : {Nat.is_le(Nat.add(bp, Nat.mul(hbm_grant_prefix_if(req, sb, bp, Nat.add(bp, rem), Bool.or(_, Nat.is_eq(sb, 0n))), sb)), Nat.add(bp, rem)) == True{} : Bool}
  hb_grant_fit_aux(req, sb, bp, rem)

# ============================================================================
# 4. Asymmetric KV Page Sizing & Concurrent Lane Capacity Bounds
# ============================================================================

# Total bytes of one asymmetric KV page (K cache page + V code page + V scale page).
def hbm_kv_page_bytes(+k_page: Nat, +v_code_page: Nat, +v_scale_page: Nat) -> Nat:
  Nat.add(k_page, Nat.add(v_code_page, v_scale_page))

def hbm_kv_lanes_fit_if(+fixed: Nat, +per_lane: Nat, +usable: Nat, refuse: Bool) -> Nat:
  match refuse:
    case True{}:
      0n
    case False{}:
      Nat.div(Nat.sub(usable, fixed), per_lane)

# Maximum concurrent lanes fitting inside `usable` HBM given `fixed` shared bytes and per-lane
# `per_lane_non_kv + per_lane_kv` bytes (returns 0 safely when fixed > usable or per-lane == 0).
def hbm_kv_lanes_fit(+fixed: Nat, +per_lane_non_kv: Nat, +per_lane_kv: Nat, +usable: Nat) -> Nat:
  hbm_kv_lanes_fit_if(
    fixed,
    Nat.add(per_lane_non_kv, per_lane_kv),
    usable,
    Bool.or(Nat.is_gt(fixed, usable), Nat.is_eq(Nat.add(per_lane_non_kv, per_lane_kv), 0n))
  )

# promise: an asymmetric KV page's byte size equals the exact sum of its K, V-code, and V-scale parts
# catches: hbm_kv_page_bytes replaces Nat.add with Nat.max or omits v_scale_page
law hbm_kv_page_exact_sum:
  for +k: Nat
  for +vc: Nat
  for +vs: Nat
  {hbm_kv_page_bytes(k, vc, vs) == Nat.add(k, Nat.add(vc, vs)) : Nat}

def hbm_kv_page_exact_sum(k, vc, vs):
  {==}

def hb_kv_lanes_fit_aux(+fixed: Nat, +pl: Nat, +rem: Nat) -> {Nat.is_le(Nat.add(fixed, Nat.mul(hbm_kv_lanes_fit_if(fixed, pl, Nat.add(fixed, rem), Nat.is_eq(pl, 0n)), pl)), Nat.add(fixed, rem)) == True{} : Bool}:
  match pl:
    case 0n:
      %Equal.sym(Nat, Nat.add(fixed, 0n), fixed, L.nat_add_zero_r(fixed)) : {Nat.is_le(_, Nat.add(fixed, rem)) == True{} : Bool}
      L.nat_add_le_r(fixed, rem)
    case 1n+plp:
      %Equal.sym(Nat, Nat.sub(Nat.add(fixed, rem), fixed), rem, L.nat_add_sub_cancel_l(fixed, rem)) : {Nat.is_le(Nat.add(fixed, Nat.mul(Nat.div(_, 1n+plp), 1n+plp)), Nat.add(fixed, rem)) == True{} : Bool}
      L.nat_add_le_mono(fixed, fixed, Nat.mul(Nat.div(rem, 1n+plp), 1n+plp), rem, L.nat_le_refl(fixed), L.nat_align_down_le(rem, plp))

# promise: fitted concurrent lanes never push fixed + lanes * (per_lane_non_kv + per_lane_kv) past usable HBM
# catches: hbm_kv_lanes_fit adds 1 to the quotient or omits per_lane_kv
law hbm_kv_lanes_fit_within_usable:
  for +fixed: Nat
  for +nk: Nat
  for +kv: Nat
  for +rem: Nat
  {Nat.is_le(Nat.add(fixed, Nat.mul(hbm_kv_lanes_fit(fixed, nk, kv, Nat.add(fixed, rem)), Nat.add(nk, kv))), Nat.add(fixed, rem)) == True{} : Bool}

def hbm_kv_lanes_fit_within_usable(fixed, nk, kv, rem):
  %Equal.sym(Bool, Nat.is_gt(fixed, Nat.add(fixed, rem)), False{}, hb_not_gt_add(fixed, rem)) : {Nat.is_le(Nat.add(fixed, Nat.mul(hbm_kv_lanes_fit_if(fixed, Nat.add(nk, kv), Nat.add(fixed, rem), Bool.or(_, Nat.is_eq(Nat.add(nk, kv), 0n))), Nat.add(nk, kv))), Nat.add(fixed, rem)) == True{} : Bool}
  hb_kv_lanes_fit_aux(fixed, Nat.add(nk, kv), rem)

# promise: when fixed HBM allocations exceed usable HBM, zero concurrent lanes fit
# catches: hbm_kv_lanes_fit_if returns 1n instead of 0n on refusal
law hbm_kv_lanes_fit_zero_when_fixed_over:
  for +nk: Nat
  for +kv: Nat
  for +u: Nat
  for +extra: Nat
  {hbm_kv_lanes_fit(Nat.add(u, 1n+extra), nk, kv, u) == 0n : Nat}

def hbm_kv_lanes_fit_zero_when_fixed_over(nk, kv, u, extra):
  %hb_gt_add_succ_true(u, extra) : {hbm_kv_lanes_fit_if(Nat.add(u, 1n+extra), Nat.add(nk, kv), u, Bool.or(_, Nat.is_eq(Nat.add(nk, kv), 0n))) == 0n : Nat}
  {==}

def hb_kv_zero_pl_aux(+fixed: Nat, +u: Nat, b: Bool) -> {hbm_kv_lanes_fit_if(fixed, 0n, u, Bool.or(b, True{})) == 0n : Nat}:
  match b:
    case True{}: {==}
    case False{}: {==}

# promise: zero per-lane HBM bytes never divide by zero and report zero fitted lanes safely
# catches: hbm_kv_lanes_fit_if returns 1n instead of 0n on refusal
law hbm_kv_lanes_fit_zero_lane_safe:
  for +fixed: Nat
  for +u: Nat
  {hbm_kv_lanes_fit(fixed, 0n, 0n, u) == 0n : Nat}

def hbm_kv_lanes_fit_zero_lane_safe(fixed, u):
  hb_kv_zero_pl_aux(fixed, u, Nat.is_gt(fixed, u))

def hb_mod_subst0(+d: Nat, +extra: Nat, eq0: {0n == Nat.div(Nat.add(1n+d, extra), 1n+d) : Nat}, h: {Nat.add(Nat.mul(Nat.div(Nat.add(1n+d, extra), 1n+d), 1n+d), Nat.mod(Nat.add(1n+d, extra), 1n+d)) == Nat.add(1n+d, extra) : Nat}) -> {Nat.mod(Nat.add(1n+d, extra), 1n+d) == Nat.add(1n+d, extra) : Nat}:
  %Equal.sym(Nat, 0n, Nat.div(Nat.add(1n+d, extra), 1n+d), eq0) : {Nat.add(Nat.mul(_, 1n+d), Nat.mod(Nat.add(1n+d, extra), 1n+d)) == Nat.add(1n+d, extra) : Nat}
  h

def hb_div_ge_one_aux(+d: Nat, +extra: Nat, +q: Nat, eqq: {q == Nat.div(Nat.add(1n+d, extra), 1n+d) : Nat}, h: {Nat.add(Nat.mul(Nat.div(Nat.add(1n+d, extra), 1n+d), 1n+d), Nat.mod(Nat.add(1n+d, extra), 1n+d)) == Nat.add(1n+d, extra) : Nat}) -> {Nat.is_le(1n, q) == True{} : Bool}:
  match q:
    case 0n:
      +hr = L.nat_mod_lt(Nat.add(1n+d, extra), d)
      +hmod = hb_mod_subst0(d, extra, eqq, h)
      +hlt = L.nat_lt_subst_l(Nat.mod(Nat.add(1n+d, extra), 1n+d), Nat.add(1n+d, extra), 1n+d, hmod, hr)
      Empty.absurd({Nat.is_le(1n, 0n) == True{} : Bool}, L.nat_lt_not_le(Nat.add(1n+d, extra), 1n+d, hlt, L.nat_add_le_r(1n+d, extra)))
    case 1n+qp:
      L.nat_le_zero(qp)

def hb_div_ge_one(+d: Nat, +extra: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+d, extra), 1n+d)) == True{} : Bool}:
  +q = Nat.div(Nat.add(1n+d, extra), 1n+d)
  +h = L.nat_div_mod_r(Nat.add(1n+d, extra), d)
  hb_div_ge_one_aux(d, extra, q, {==}, h)

def hb_add_succ_pos(+a: Nat, +b: Nat) -> {Nat.is_eq(Nat.add(a, 1n+b), 0n) == False{} : Bool}:
  match a:
    case 0n: {==}
    case 1n+_: {==}

def hb_add_succ_eq(+a: Nat, +b: Nat) -> {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}:
  hb_add_succ_r(a, b)

# promise: whenever usable HBM covers fixed bytes plus at least one positive-size lane, at least one lane fits
# catches: hbm_kv_lanes_fit always returns 0
law hbm_kv_lanes_fit_admits_one:
  for +fixed: Nat
  for +nk: Nat
  for +kv: Nat
  for +extra: Nat
  {Nat.is_le(1n, hbm_kv_lanes_fit(fixed, nk, 1n+kv, Nat.add(fixed, Nat.add(Nat.add(nk, 1n+kv), extra)))) == True{} : Bool}

def hbm_kv_lanes_fit_admits_one(fixed, nk, kv, extra):
  +pl = Nat.add(nk, 1n+kv)
  +rem = Nat.add(pl, extra)
  %Equal.sym(Bool, Nat.is_gt(fixed, Nat.add(fixed, rem)), False{}, hb_not_gt_add(fixed, rem)) : {Nat.is_le(1n, hbm_kv_lanes_fit_if(fixed, pl, Nat.add(fixed, rem), Bool.or(_, Nat.is_eq(pl, 0n)))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(pl, 0n), False{}, hb_add_succ_pos(nk, kv)) : {Nat.is_le(1n, hbm_kv_lanes_fit_if(fixed, pl, Nat.add(fixed, rem), _)) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(fixed, rem), fixed), rem, L.nat_add_sub_cancel_l(fixed, rem)) : {Nat.is_le(1n, Nat.div(_, pl)) == True{} : Bool}
  %Equal.sym(Nat, pl, 1n+Nat.add(nk, kv), hb_add_succ_eq(nk, kv)) : {Nat.is_le(1n, Nat.div(Nat.add(_, extra), _)) == True{} : Bool}
  hb_div_ge_one(Nat.add(nk, kv), extra)
