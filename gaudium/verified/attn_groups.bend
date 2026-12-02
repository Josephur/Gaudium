import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Verified chunk-group partitioning for chunked attention cores (`qwen3.rs`, `prefill.rs`).
# Splits `nch` KV chunks into contiguous groups of at most `per` chunks, capped at `max_groups`,
# so MME (`qk` / `pv`) on one group overlaps with TPC (`softmax`) on another.

def attn_ceil_div(+n: Nat, +d: Nat) -> Nat:
  match d:
    case 0n:
      0n
    case 1n+dp:
      Nat.div(Nat.add(n, dp), 1n+dp)

# Chunks per full group when splitting `nch` chunks into at most `max_groups` (0 -> 1 group).
def attn_group_per(+nch: Nat, +max_groups: Nat) -> Nat:
  match nch:
    case 0n:
      0n
    case 1n+np:
      ng = Nat.min(Nat.max(1n, max_groups), 1n+np)
      attn_ceil_div(1n+np, ng)

# Number of non-empty chunk groups for `nch` chunks capped at `max_groups`.
def attn_group_count(+nch: Nat, +max_groups: Nat) -> Nat:
  match nch:
    case 0n:
      0n
    case 1n+np:
      attn_ceil_div(1n+np, attn_group_per(1n+np, max_groups))

# Starting chunk index of group `g` (0-based; clamped to `nch` for `g >= count`).
def attn_group_base(+nch: Nat, +max_groups: Nat, +g: Nat) -> Nat:
  Nat.min(Nat.mul(g, attn_group_per(nch, max_groups)), nch)

# Number of chunks in group `g` (0 for `g >= count`).
def attn_group_len(+nch: Nat, +max_groups: Nat, +g: Nat) -> Nat:
  Nat.min(attn_group_per(nch, max_groups), Nat.sub(nch, attn_group_base(nch, max_groups, g)))

# Starting token offset of group `g` for chunks of `chunk_len` tokens.
def attn_group_token_base(+nch: Nat, +max_groups: Nat, +g: Nat, +chunk_len: Nat) -> Nat:
  Nat.mul(attn_group_base(nch, max_groups, g), chunk_len)

# ============================================================================
# Helper lemmas
# ============================================================================

def ag_ceil_ge_one(+np: Nat, +dp: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+np, dp), 1n+dp)) == True{} : Bool}:
  h_ge = G.g_div_mul_add_ge(1n, dp, np)
  %L.nat_add_comm(dp, np) : {Nat.is_le(1n, Nat.div(1n+_, 1n+dp)) == True{} : Bool}
  %L.nat_add_zero_r(dp) : {Nat.is_le(1n, Nat.div(1n+Nat.add(_, np), 1n+dp)) == True{} : Bool}
  h_ge

def ag_le_mul(+np: Nat, +dp: Nat) -> {Nat.is_le(Nat.add(1n+np, dp), Nat.mul(1n+np, 1n+dp)) == True{} : Bool}:
  match dp:
    case 0n:
      %Equal.sym(Nat, Nat.mul(np, 1n), np, L.nat_mul_one_r(np)) : {Nat.is_le(Nat.add(np, 0n), _) == True{} : Bool}
      %Equal.sym(Nat, Nat.add(np, 0n), np, L.nat_add_zero_r(np)) : {Nat.is_le(_, np) == True{} : Bool}
      L.nat_le_refl(np)
    case 1n+dpp:
      h1 = L.nat_mul_le_mono_r(1n, 1n+np, 1n+dpp, L.nat_le_zero(np))
      h2 = L.nat_add_le_mono(1n+np, 1n+np, Nat.mul(1n, 1n+dpp), Nat.mul(1n+np, 1n+dpp), L.nat_le_refl(1n+np), h1)
      %L.nat_add_zero_r(dpp) : {Nat.is_le(Nat.add(1n+np, 1n+_), Nat.mul(1n+np, 1n+(1n+dpp))) == True{} : Bool}
      %Equal.sym(Nat, Nat.mul(1n+np, 1n+(1n+dpp)), Nat.add(1n+np, Nat.mul(1n+np, 1n+dpp)), L.nat_mul_succ_r(1n+np, 1n+dpp)) : {Nat.is_le(Nat.add(1n+np, Nat.mul(1n, 1n+dpp)), _) == True{} : Bool}
      h2

def ag_ceil_le_n(+n: Nat, +dp: Nat) -> {Nat.is_le(Nat.div(Nat.add(n, dp), 1n+dp), n) == True{} : Bool}:
  match n:
    case 0n:
      %Equal.sym(Nat, Nat.div(dp, 1n+dp), 0n, L.nat_div_small(dp, dp, L.nat_lt_succ_self(dp))) : {Nat.is_le(_, 0n) == True{} : Bool}
      {==}
    case 1n+np:
      h_le_mul = ag_le_mul(np, dp)
      h_lt0 = L.nat_add_lt_l(Nat.mul(1n+np, 1n+dp), 0n, 1n+dp, {==})
      h_lt1 = L.nat_lt_subst_l(Nat.add(Nat.mul(1n+np, 1n+dp), 0n), Nat.mul(1n+np, 1n+dp), Nat.add(Nat.mul(1n+np, 1n+dp), 1n+dp), L.nat_add_zero_r(Nat.mul(1n+np, 1n+dp)), h_lt0)
      h_lt2 = L.nat_lt_subst_r(Nat.mul(1n+np, 1n+dp), Nat.add(Nat.mul(1n+np, 1n+dp), 1n+dp), Nat.mul(1n+(1n+np), 1n+dp), L.nat_add_comm(Nat.mul(1n+np, 1n+dp), 1n+dp), h_lt1)
      h_lt: {Nat.is_lt(Nat.add(1n+np, dp), Nat.mul(1n+(1n+np), 1n+dp)) == True{} : Bool} =
        L.nat_le_lt_trans(
          Nat.add(1n+np, dp),
          Nat.mul(1n+np, 1n+dp),
          Nat.mul(1n+(1n+np), 1n+dp),
          h_le_mul,
          h_lt2
        )
      h_div_lt = L.nat_div_lt_of_lt_mul(Nat.add(1n+np, dp), 1n+(1n+np), dp, h_lt)
      %L.nat_lt_succ_eq_le(Nat.div(Nat.add(1n+np, dp), 1n+dp), 1n+np) : {_ == True{} : Bool}
      h_div_lt

def ag_add_sub_cancel(+a: Nat, +c: Nat, h: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.add(a, Nat.sub(c, a)) == c : Nat}:
  %L.nat_add_comm(Nat.sub(c, a), a) : {_ == c : Nat}
  L.nat_sub_add_cancel(c, a, h)

def ag_min_l.go(+a: Nat, +c: Nat, b: Bool, eb: {Nat.is_le(a, c) == b : Bool}, h: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.min(a, c) == a : Nat}:
  match a c:
    case 0n 0n: {==}
    case 0n 1n+cp: {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.min(1n+ap, 0n) == 1n+ap : Nat}, h)
    case 1n+ap 1n+cp:
      %Equal.sym(Nat, Nat.min(ap, cp), ap, ag_min_l.go(ap, cp, Nat.is_le(ap, cp), {==}, h)) : {1n+_ == 1n+ap : Nat}
      {==}

def ag_min_l(+a: Nat, +c: Nat, h: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.min(a, c) == a : Nat}:
  ag_min_l.go(a, c, Nat.is_le(a, c), {==}, h)

def ag_min_r(+a: Nat, +c: Nat, h: {Nat.is_le(a, c) == False{} : Bool}) -> {Nat.min(a, c) == c : Nat}:
  match a c:
    case 0n 0n:
      L.bool_absurd_tf({Nat.min(0n, 0n) == 0n : Nat}, h)
    case 0n 1n+cp:
      L.bool_absurd_tf({Nat.min(0n, 1n+cp) == 1n+cp : Nat}, h)
    case 1n+ap 0n: {==}
    case 1n+ap 1n+cp:
      %Equal.sym(Nat, Nat.min(ap, cp), cp, ag_min_r(ap, cp, h)) : {1n+_ == 1n+cp : Nat}
      {==}

def ag_min_r_lt(+a: Nat, +c: Nat, h: {Nat.is_lt(c, a) == True{} : Bool}) -> {Nat.min(a, c) == c : Nat}:
  match a c:
    case 0n 0n:
      L.bool_absurd({Nat.min(0n, 0n) == 0n : Nat}, h)
    case 0n 1n+cp:
      L.bool_absurd({Nat.min(0n, 1n+cp) == 1n+cp : Nat}, h)
    case 1n+ap 0n: {==}
    case 1n+ap 1n+cp:
      %Equal.sym(Nat, Nat.min(ap, cp), cp, ag_min_r_lt(ap, cp, h)) : {1n+_ == 1n+cp : Nat}
      {==}

def ag_min_add.go2(+a: Nat, +b: Nat, +c: Nat, +h: {Nat.is_le(a, c) == True{} : Bool}, b2: Bool, +eb2: {Nat.is_le(b, Nat.sub(c, a)) == b2 : Bool}) -> {Nat.add(Nat.min(a, c), Nat.min(b, Nat.sub(c, Nat.min(a, c)))) == Nat.min(Nat.add(a, b), c) : Nat}:
  match b2:
    case True{}:
      h_ab_le: {Nat.is_le(Nat.add(a, b), c) == True{} : Bool} =
        L.nat_le_subst_r(Nat.add(a, b), Nat.add(a, Nat.sub(c, a)), c, ag_add_sub_cancel(a, c, h),
          L.nat_add_le_mono(a, a, b, Nat.sub(c, a), L.nat_le_refl(a), eb2))
      %Equal.sym(Nat, Nat.min(a, c), a, ag_min_l(a, c, h)) : {Nat.add(_, Nat.min(b, Nat.sub(c, _))) == Nat.min(Nat.add(a, b), c) : Nat}
      %Equal.sym(Nat, Nat.min(b, Nat.sub(c, a)), b, ag_min_l(b, Nat.sub(c, a), eb2)) : {Nat.add(a, _) == Nat.min(Nat.add(a, b), c) : Nat}
      %Equal.sym(Nat, Nat.min(Nat.add(a, b), c), Nat.add(a, b), ag_min_l(Nat.add(a, b), c, h_ab_le)) : {Nat.add(a, b) == _ : Nat}
      {==}
    case False{}:
      h_lt = G.g_nat_not_le_imp_lt(b, Nat.sub(c, a), eb2)
      h_sum_lt = L.nat_add_lt_le_mono(Nat.sub(c, a), b, a, a, h_lt, L.nat_le_refl(a))
      h_c_lt0 = L.nat_lt_subst_l(Nat.add(Nat.sub(c, a), a), Nat.add(a, Nat.sub(c, a)), Nat.add(b, a),
        L.nat_add_comm(Nat.sub(c, a), a), h_sum_lt)
      h_c_lt = L.nat_lt_subst_l(Nat.add(a, Nat.sub(c, a)), c, Nat.add(b, a),
        ag_add_sub_cancel(a, c, h), h_c_lt0)
      h_c_lt2 = L.nat_lt_subst_r(c, Nat.add(b, a), Nat.add(a, b), L.nat_add_comm(b, a), h_c_lt)
      %Equal.sym(Nat, Nat.min(a, c), a, ag_min_l(a, c, h)) : {Nat.add(_, Nat.min(b, Nat.sub(c, _))) == Nat.min(Nat.add(a, b), c) : Nat}
      %Equal.sym(Nat, Nat.min(b, Nat.sub(c, a)), Nat.sub(c, a), ag_min_r(b, Nat.sub(c, a), eb2)) : {Nat.add(a, _) == Nat.min(Nat.add(a, b), c) : Nat}
      %Equal.sym(Nat, Nat.min(Nat.add(a, b), c), c, ag_min_r_lt(Nat.add(a, b), c, h_c_lt2)) : {Nat.add(a, Nat.sub(c, a)) == _ : Nat}
      ag_add_sub_cancel(a, c, h)

def ag_min_add.go(+a: Nat, +b: Nat, +c: Nat, b1: Bool, +eb1: {Nat.is_le(a, c) == b1 : Bool}) -> {Nat.add(Nat.min(a, c), Nat.min(b, Nat.sub(c, Nat.min(a, c)))) == Nat.min(Nat.add(a, b), c) : Nat}:
  match b1:
    case True{}:
      ag_min_add.go2(a, b, c, eb1, Nat.is_le(b, Nat.sub(c, a)), {==})
    case False{}:
      h_lt = G.g_nat_not_le_imp_lt(a, c, eb1)
      h_ab_gt = L.nat_lt_le_trans(c, a, Nat.add(a, b), h_lt, L.nat_add_le_r(a, b))
      %Equal.sym(Nat, Nat.min(a, c), c, ag_min_r(a, c, eb1)) : {Nat.add(_, Nat.min(b, Nat.sub(c, _))) == Nat.min(Nat.add(a, b), c) : Nat}
      %Equal.sym(Nat, Nat.min(Nat.add(a, b), c), c, ag_min_r_lt(Nat.add(a, b), c, h_ab_gt)) : {Nat.add(c, Nat.min(b, Nat.sub(c, c))) == _ : Nat}
      %Equal.sym(Nat, Nat.sub(c, c), 0n, L.nat_sub_self(c)) : {Nat.add(c, Nat.min(b, _)) == c : Nat}
      %Equal.sym(Nat, Nat.min(b, 0n), Nat.min(0n, b), L.nat_min_comm(b, 0n)) : {Nat.add(c, _) == c : Nat}
      L.nat_add_zero_r(c)

def ag_min_add(+a: Nat, +b: Nat, +c: Nat) -> {Nat.add(Nat.min(a, c), Nat.min(b, Nat.sub(c, Nat.min(a, c)))) == Nat.min(Nat.add(a, b), c) : Nat}:
  ag_min_add.go(a, b, c, Nat.is_le(a, c), {==})

# ============================================================================
# Laws
# ============================================================================

# promise: every non-empty chunk count produces at least one group and at most as many groups as chunks
# catches: group count returned 0 or exceeded nch
law attn_group_count_bounds:
  for +np: Nat
  for +max_groups: Nat
  {Bool.and(Nat.is_le(1n, attn_group_count(1n+np, max_groups)), Nat.is_le(attn_group_count(1n+np, max_groups), 1n+np)) == True{} : Bool}

def attn_group_count_bounds.per(+np: Nat, +ngp: Nat, +per: Nat, eper: {per == Nat.div(Nat.add(1n+np, ngp), 1n+ngp) : Nat}, h_per_ge: {Nat.is_le(1n, per) == True{} : Bool}) -> {Bool.and(Nat.is_le(1n, attn_ceil_div(1n+np, per)), Nat.is_le(attn_ceil_div(1n+np, per), 1n+np)) == True{} : Bool}:
  match per:
    case 0n:
      L.bool_absurd({Bool.and(Nat.is_le(1n, attn_ceil_div(1n+np, 0n)), Nat.is_le(attn_ceil_div(1n+np, 0n), 1n+np)) == True{} : Bool}, h_per_ge)
    case 1n+perp:
      h_lo = ag_ceil_ge_one(np, perp)
      h_hi = ag_ceil_le_n(1n+np, perp)
      G.g_bool_and_tt(Nat.is_le(1n, Nat.div(Nat.add(1n+np, perp), 1n+perp)), Nat.is_le(Nat.div(Nat.add(1n+np, perp), 1n+perp), 1n+np), h_lo, h_hi)

def attn_group_count_bounds.ng(+np: Nat, +max_groups: Nat, +ng: Nat, eng: {ng == Nat.min(Nat.max(1n, max_groups), 1n+np) : Nat}, h_ng_ge: {Nat.is_le(1n, ng) == True{} : Bool}) -> {Bool.and(Nat.is_le(1n, attn_group_count(1n+np, max_groups)), Nat.is_le(attn_group_count(1n+np, max_groups), 1n+np)) == True{} : Bool}:
  match ng:
    case 0n:
      L.bool_absurd({Bool.and(Nat.is_le(1n, attn_group_count(1n+np, max_groups)), Nat.is_le(attn_group_count(1n+np, max_groups), 1n+np)) == True{} : Bool}, h_ng_ge)
    case 1n+ngp:
      %eng : {Bool.and(Nat.is_le(1n, attn_ceil_div(1n+np, attn_ceil_div(1n+np, _))), Nat.is_le(attn_ceil_div(1n+np, attn_ceil_div(1n+np, _)), 1n+np)) == True{} : Bool}
      per = Nat.div(Nat.add(1n+np, ngp), 1n+ngp)
      attn_group_count_bounds.per(np, ngp, per, {==}, ag_ceil_ge_one(np, ngp))

def attn_group_count_bounds(np, max_groups):
  ng = Nat.min(Nat.max(1n, max_groups), 1n+np)
  h_ng_ge = G.g_nat_le_min(Nat.max(1n, max_groups), 1n+np, 1n, L.nat_max_ge_l(1n, max_groups), L.nat_le_zero(np))
  attn_group_count_bounds.ng(np, max_groups, ng, {==}, h_ng_ge)

# promise: when max_groups is positive, the number of groups never exceeds max_groups
# catches: group count ignored max_groups cap
law attn_group_count_respects_cap:
  for +np: Nat
  for +mgp: Nat
  {Nat.is_le(attn_group_count(1n+np, 1n+mgp), 1n+mgp) == True{} : Bool}

def ag_lt_succ_imp_le(+a: Nat, +b: Nat, h: {Nat.is_lt(a, 1n+b) == True{} : Bool}) -> {Nat.is_le(a, b) == True{} : Bool}:
  %L.nat_lt_succ_eq_le(a, b) : {_ == True{} : Bool}
  h

def ag_cov_subst(+np: Nat, +ngp: Nat, +q: Nat, +perp: Nat, eq: {1n+perp == q : Nat}, h: {Nat.is_le(1n+np, Nat.mul(q, 1n+ngp)) == True{} : Bool}) -> {Nat.is_le(1n+np, Nat.mul(1n+perp, 1n+ngp)) == True{} : Bool}:
  %Equal.sym(Nat, 1n+perp, q, eq) : {Nat.is_le(1n+np, Nat.mul(_, 1n+ngp)) == True{} : Bool}
  h

def attn_group_count_respects_cap.per(+np: Nat, +mgp: Nat, +ngp: Nat, h_ng_le_mg: {Nat.is_le(1n+ngp, 1n+mgp) == True{} : Bool}, +per: Nat, eper: {per == Nat.div(Nat.add(1n+np, ngp), 1n+ngp) : Nat}, h_per_ge: {Nat.is_le(1n, per) == True{} : Bool}) -> {Nat.is_le(attn_ceil_div(1n+np, per), 1n+mgp) == True{} : Bool}:
  match per:
    case 0n:
      L.bool_absurd({Nat.is_le(attn_ceil_div(1n+np, 0n), 1n+mgp) == True{} : Bool}, h_per_ge)
    case 1n+perp:
      h_cov0 = G.g_nat_ceil_div_covers(1n+np, ngp)
      h_cov1 = ag_cov_subst(np, ngp, Nat.div(Nat.add(1n+np, ngp), 1n+ngp), perp, eper, h_cov0)
      h_cov = L.nat_le_subst_r(1n+np, Nat.mul(1n+perp, 1n+ngp), Nat.mul(1n+ngp, 1n+perp), L.nat_mul_comm(1n+perp, 1n+ngp), h_cov1)
      h_add = L.nat_add_le_mono(1n+np, Nat.mul(1n+ngp, 1n+perp), perp, perp, h_cov, L.nat_le_refl(perp))
      h_lt0 = L.nat_add_lt_l(Nat.mul(1n+ngp, 1n+perp), perp, 1n+perp, L.nat_lt_succ_self(perp))
      h_lt1 = L.nat_lt_subst_r(Nat.add(Nat.mul(1n+ngp, 1n+perp), perp), Nat.add(Nat.mul(1n+ngp, 1n+perp), 1n+perp), Nat.mul(1n+(1n+ngp), 1n+perp), L.nat_add_comm(Nat.mul(1n+ngp, 1n+perp), 1n+perp), h_lt0)
      h_lt = L.nat_le_lt_trans(
        Nat.add(1n+np, perp),
        Nat.add(Nat.mul(1n+ngp, 1n+perp), perp),
        Nat.mul(1n+(1n+ngp), 1n+perp),
        h_add,
        h_lt1
      )
      h_cnt_le_ng0 = L.nat_div_lt_of_lt_mul(Nat.add(1n+np, perp), 1n+(1n+ngp), perp, h_lt)
      h_cnt_le_ng = ag_lt_succ_imp_le(Nat.div(Nat.add(1n+np, perp), 1n+perp), 1n+ngp, h_cnt_le_ng0)
      L.nat_le_trans(Nat.div(Nat.add(1n+np, perp), 1n+perp), 1n+ngp, 1n+mgp, h_cnt_le_ng, h_ng_le_mg)

def attn_group_count_respects_cap.ng(+np: Nat, +mgp: Nat, +ng: Nat, eng: {ng == Nat.min(1n+mgp, 1n+np) : Nat}, h_ng_ge: {Nat.is_le(1n, ng) == True{} : Bool}, h_ng_le_mg: {Nat.is_le(ng, 1n+mgp) == True{} : Bool}) -> {Nat.is_le(attn_group_count(1n+np, 1n+mgp), 1n+mgp) == True{} : Bool}:
  match ng:
    case 0n:
      L.bool_absurd({Nat.is_le(attn_group_count(1n+np, 1n+mgp), 1n+mgp) == True{} : Bool}, h_ng_ge)
    case 1n+ngp:
      %eng : {Nat.is_le(attn_ceil_div(1n+np, attn_ceil_div(1n+np, _)), 1n+mgp) == True{} : Bool}
      per = Nat.div(Nat.add(1n+np, ngp), 1n+ngp)
      attn_group_count_respects_cap.per(np, mgp, ngp, h_ng_le_mg, per, {==}, ag_ceil_ge_one(np, ngp))

def attn_group_count_respects_cap(np, mgp):
  ng = Nat.min(1n+mgp, 1n+np)
  h_ng_le_mg = L.nat_min_le_l(1n+mgp, 1n+np)
  h_ng_ge = G.g_nat_le_min(1n+mgp, 1n+np, 1n, L.nat_le_zero(mgp), L.nat_le_zero(np))
  attn_group_count_respects_cap.ng(np, mgp, ng, {==}, h_ng_ge, h_ng_le_mg)

# promise: each group's base plus its length equals the next group's base
# catches: group_len exceeded remaining chunks or left a gap before the next group
law attn_group_step:
  for +nch: Nat
  for +max_groups: Nat
  for +g: Nat
  {Nat.add(attn_group_base(nch, max_groups, g), attn_group_len(nch, max_groups, g)) == attn_group_base(nch, max_groups, 1n+g) : Nat}

def attn_group_step(nch, max_groups, g):
  +per = attn_group_per(nch, max_groups)
  h_min = ag_min_add(Nat.mul(g, per), per, nch)
  %L.nat_add_comm(Nat.mul(g, per), per) : {Nat.add(Nat.min(Nat.mul(g, per), nch), Nat.min(per, Nat.sub(nch, Nat.min(Nat.mul(g, per), nch)))) == Nat.min(_, nch) : Nat}
  h_min

# promise: groups start at chunk 0 and the final group boundary equals nch so every chunk is covered
# catches: last group ended before nch or group 0 started past chunk 0
law attn_group_covers_all:
  for +nch: Nat
  for +max_groups: Nat
  {Bool.and(Nat.is_eq(attn_group_base(nch, max_groups, 0n), 0n), Nat.is_eq(attn_group_base(nch, max_groups, attn_group_count(nch, max_groups)), nch)) == True{} : Bool}

def ag_min_r_eq(+a: Nat, +b: Nat, h_cov: {Nat.is_le(b, a) == True{} : Bool}, bl: Bool, +ebl: {Nat.is_le(a, b) == bl : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match bl:
    case True{}:
      %Equal.sym(Nat, Nat.min(a, b), a, ag_min_l(a, b, ebl)) : {_ == b : Nat}
      L.nat_le_antisym(a, b, ebl, h_cov)
    case False{}:
      ag_min_r(a, b, ebl)

def attn_group_covers_all.per(+np: Nat, +per: Nat, h_per_ge: {Nat.is_le(1n, per) == True{} : Bool}) -> {Nat.min(Nat.mul(attn_ceil_div(1n+np, per), per), 1n+np) == 1n+np : Nat}:
  match per:
    case 0n:
      L.bool_absurd({Nat.min(Nat.mul(attn_ceil_div(1n+np, 0n), 0n), 1n+np) == 1n+np : Nat}, h_per_ge)
    case 1n+perp:
      h_cov = G.g_nat_ceil_div_covers(1n+np, perp)
      ag_min_r_eq(Nat.mul(Nat.div(Nat.add(1n+np, perp), 1n+perp), 1n+perp), 1n+np, h_cov, Nat.is_le(Nat.mul(Nat.div(Nat.add(1n+np, perp), 1n+perp), 1n+perp), 1n+np), {==})

def attn_group_covers_all.ng(+np: Nat, +max_groups: Nat, +ng: Nat, eng: {ng == Nat.min(Nat.max(1n, max_groups), 1n+np) : Nat}, h_ng_ge: {Nat.is_le(1n, ng) == True{} : Bool}) -> {attn_group_base(1n+np, max_groups, attn_group_count(1n+np, max_groups)) == 1n+np : Nat}:
  match ng:
    case 0n:
      L.bool_absurd({attn_group_base(1n+np, max_groups, attn_group_count(1n+np, max_groups)) == 1n+np : Nat}, h_ng_ge)
    case 1n+ngp:
      %eng : {Nat.min(Nat.mul(attn_ceil_div(1n+np, attn_ceil_div(1n+np, _)), attn_ceil_div(1n+np, _)), 1n+np) == 1n+np : Nat}
      per = Nat.div(Nat.add(1n+np, ngp), 1n+ngp)
      attn_group_covers_all.per(np, per, ag_ceil_ge_one(np, ngp))

def attn_group_covers_all(nch, max_groups):
  match nch:
    case 0n:
      {==}
    case 1n+np:
      h0 = G.g_nat_eq_refl(0n)
      ng = Nat.min(Nat.max(1n, max_groups), 1n+np)
      h_ng_ge = G.g_nat_le_min(Nat.max(1n, max_groups), 1n+np, 1n, L.nat_max_ge_l(1n, max_groups), L.nat_le_zero(np))
      h_end = attn_group_covers_all.ng(np, max_groups, ng, {==}, h_ng_ge)
      %Equal.sym(Nat, attn_group_base(1n+np, max_groups, attn_group_count(1n+np, max_groups)), 1n+np, h_end) : {Bool.and(Nat.is_eq(0n, 0n), Nat.is_eq(_, 1n+np)) == True{} : Bool}
      G.g_bool_and_tt(Nat.is_eq(0n, 0n), Nat.is_eq(1n+np, 1n+np), h0, G.g_nat_eq_refl(1n+np))

def ag_base_lt.go(+np: Nat, +perp: Nat, +g: Nat, h_lt_cnt: {Nat.is_lt(g, Nat.div(Nat.add(1n+np, perp), 1n+perp)) == True{} : Bool}, hb: Bool, ehb: {Nat.is_lt(Nat.mul(g, 1n+perp), 1n+np) == hb : Bool}) -> {Nat.is_lt(Nat.mul(g, 1n+perp), 1n+np) == True{} : Bool}:
  match hb:
    case True{}:
      ehb
    case False{}:
      h_le_mul = L.nat_not_lt_imp_le(Nat.mul(g, 1n+perp), 1n+np, ehb)
      h_add = L.nat_add_le_mono(1n+np, Nat.mul(g, 1n+perp), perp, perp, h_le_mul, L.nat_le_refl(perp))
      h_lt2a = L.nat_add_lt_l(Nat.mul(g, 1n+perp), perp, 1n+perp, L.nat_lt_succ_self(perp))
      h_lt2b = L.nat_lt_subst_r(Nat.add(Nat.mul(g, 1n+perp), perp), Nat.add(Nat.mul(g, 1n+perp), 1n+perp), Nat.mul(1n+g, 1n+perp), L.nat_add_comm(Nat.mul(g, 1n+perp), 1n+perp), h_lt2a)
      h_lt2 = L.nat_le_lt_trans(
        Nat.add(1n+np, perp),
        Nat.add(Nat.mul(g, 1n+perp), perp),
        Nat.mul(1n+g, 1n+perp),
        h_add,
        h_lt2b
      )
      h_cnt_le_g0 = L.nat_div_lt_of_lt_mul(Nat.add(1n+np, perp), 1n+g, perp, h_lt2)
      h_cnt_le_g = ag_lt_succ_imp_le(Nat.div(Nat.add(1n+np, perp), 1n+perp), g, h_cnt_le_g0)
      h_false = L.nat_lt_le_false(g, Nat.div(Nat.add(1n+np, perp), 1n+perp), h_lt_cnt)
      h_tf = Equal.trans(Bool, True{}, Nat.is_le(Nat.div(Nat.add(1n+np, perp), 1n+perp), g), False{},
        Equal.sym(Bool, Nat.is_le(Nat.div(Nat.add(1n+np, perp), 1n+perp), g), True{}, h_cnt_le_g), h_false)
      L.bool_absurd_tf({Nat.is_lt(Nat.mul(g, 1n+perp), 1n+np) == True{} : Bool}, h_tf)

def ag_base_lt(+np: Nat, +perp: Nat, +g: Nat, h_lt_cnt: {Nat.is_lt(g, Nat.div(Nat.add(1n+np, perp), 1n+perp)) == True{} : Bool}) -> {Nat.is_lt(Nat.mul(g, 1n+perp), 1n+np) == True{} : Bool}:
  ag_base_lt.go(np, perp, g, h_lt_cnt, Nat.is_lt(Nat.mul(g, 1n+perp), 1n+np), {==})

# promise: every group index below the group count has at least one chunk
# catches: group_count allowed an empty trailing group
law attn_group_len_nonempty:
  for +nch: Nat
  for +max_groups: Nat
  for +g: Nat
  {Bool.or(Nat.is_le(attn_group_count(nch, max_groups), g), Nat.is_le(1n, attn_group_len(nch, max_groups, g))) == True{} : Bool}

def ag_sub_ge_one(+a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_le(1n, Nat.sub(b, a)) == True{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd({Nat.is_le(1n, 0n) == True{} : Bool}, h)
    case 0n 1n+bp:
      L.nat_le_zero(bp)
    case 1n+ap 0n:
      L.bool_absurd({Nat.is_le(1n, 0n) == True{} : Bool}, h)
    case 1n+ap 1n+bp:
      ag_sub_ge_one(ap, bp, h)

def attn_group_len_nonempty.per(+np: Nat, +g: Nat, +per: Nat, h_per_ge: {Nat.is_le(1n, per) == True{} : Bool}, h_lt_cnt: {Nat.is_lt(g, attn_ceil_div(1n+np, per)) == True{} : Bool}) -> {Nat.is_le(1n, Nat.min(per, Nat.sub(1n+np, Nat.min(Nat.mul(g, per), 1n+np)))) == True{} : Bool}:
  match per:
    case 0n:
      L.bool_absurd({Nat.is_le(1n, Nat.min(0n, Nat.sub(1n+np, Nat.min(Nat.mul(g, 0n), 1n+np)))) == True{} : Bool}, h_per_ge)
    case 1n+perp:
      +h_base_lt = ag_base_lt(np, perp, g, h_lt_cnt)
      h_rem_ge = ag_sub_ge_one(Nat.mul(g, 1n+perp), 1n+np, h_base_lt)
      h_min_eq = L.nat_lt_imp_le(Nat.mul(g, 1n+perp), 1n+np, h_base_lt)
      %Equal.sym(Nat, Nat.min(Nat.mul(g, 1n+perp), 1n+np), Nat.mul(g, 1n+perp), ag_min_l(Nat.mul(g, 1n+perp), 1n+np, h_min_eq)) : {Nat.is_le(1n, Nat.min(1n+perp, Nat.sub(1n+np, _))) == True{} : Bool}
      G.g_nat_le_min(1n+perp, Nat.sub(1n+np, Nat.mul(g, 1n+perp)), 1n, L.nat_le_zero(perp), h_rem_ge)

def ag_lt_cnt_subst(+np: Nat, +max_groups: Nat, +g: Nat, +ngp: Nat, eng: {1n+ngp == Nat.min(Nat.max(1n, max_groups), 1n+np) : Nat}, h: {Nat.is_lt(g, attn_ceil_div(1n+np, attn_ceil_div(1n+np, Nat.min(Nat.max(1n, max_groups), 1n+np)))) == True{} : Bool}) -> {Nat.is_lt(g, attn_ceil_div(1n+np, Nat.div(Nat.add(1n+np, ngp), 1n+ngp))) == True{} : Bool}:
  %Equal.sym(Nat, 1n+ngp, Nat.min(Nat.max(1n, max_groups), 1n+np), eng) : {Nat.is_lt(g, attn_ceil_div(1n+np, attn_ceil_div(1n+np, _))) == True{} : Bool}
  h

def attn_group_len_nonempty.ng(+np: Nat, +max_groups: Nat, +g: Nat, +ng: Nat, +eng: {ng == Nat.min(Nat.max(1n, max_groups), 1n+np) : Nat}, h_ng_ge: {Nat.is_le(1n, ng) == True{} : Bool}, h_lt_cnt: {Nat.is_lt(g, attn_group_count(1n+np, max_groups)) == True{} : Bool}) -> {Nat.is_le(1n, attn_group_len(1n+np, max_groups, g)) == True{} : Bool}:
  match ng:
    case 0n:
      L.bool_absurd({Nat.is_le(1n, attn_group_len(1n+np, max_groups, g)) == True{} : Bool}, h_ng_ge)
    case 1n+ngp:
      %eng : {Nat.is_le(1n, Nat.min(attn_ceil_div(1n+np, _), Nat.sub(1n+np, Nat.min(Nat.mul(g, attn_ceil_div(1n+np, _)), 1n+np)))) == True{} : Bool}
      per = Nat.div(Nat.add(1n+np, ngp), 1n+ngp)
      h_lt2 = ag_lt_cnt_subst(np, max_groups, g, ngp, eng, h_lt_cnt)
      attn_group_len_nonempty.per(np, g, per, ag_ceil_ge_one(np, ngp), h_lt2)

def attn_group_len_nonempty.go(+np: Nat, +max_groups: Nat, +g: Nat, h_ge: Bool, +eh_ge: {Nat.is_le(attn_group_count(1n+np, max_groups), g) == h_ge : Bool}) -> {Bool.or(Nat.is_le(attn_group_count(1n+np, max_groups), g), Nat.is_le(1n, attn_group_len(1n+np, max_groups, g))) == True{} : Bool}:
  match h_ge:
    case True{}:
      %Equal.sym(Bool, Nat.is_le(attn_group_count(1n+np, max_groups), g), True{}, eh_ge) : {Bool.or(_, Nat.is_le(1n, attn_group_len(1n+np, max_groups, g))) == True{} : Bool}
      {==}
    case False{}:
      +cnt = attn_group_count(1n+np, max_groups)
      h_lt_cnt = G.g_nat_not_le_imp_lt(cnt, g, eh_ge)
      ng = Nat.min(Nat.max(1n, max_groups), 1n+np)
      h_ng_ge = G.g_nat_le_min(Nat.max(1n, max_groups), 1n+np, 1n, L.nat_max_ge_l(1n, max_groups), L.nat_le_zero(np))
      h_len_ge = attn_group_len_nonempty.ng(np, max_groups, g, ng, {==}, h_ng_ge, h_lt_cnt)
      %Equal.sym(Bool, Nat.is_le(1n, attn_group_len(1n+np, max_groups, g)), True{}, h_len_ge) : {Bool.or(Nat.is_le(cnt, g), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_le(cnt, g))

def attn_group_len_nonempty(nch, max_groups, g):
  match nch:
    case 0n:
      %Equal.sym(Bool, Nat.is_le(0n, g), True{}, L.nat_le_zero(g)) : {Bool.or(_, False{}) == True{} : Bool}
      {==}
    case 1n+np:
      attn_group_len_nonempty.go(np, max_groups, g, Nat.is_le(attn_group_count(1n+np, max_groups), g), {==})

# promise: every group's starting token offset stays within the total token span `nch * chunk_len`
# catches: chunk_len added instead of multiplied in attn_group_token_base
law attn_group_token_base_bounds:
  for +nch: Nat
  for +max_groups: Nat
  for +g: Nat
  for +chunk_len: Nat
  {Nat.is_le(attn_group_token_base(nch, max_groups, g, chunk_len), Nat.mul(nch, chunk_len)) == True{} : Bool}

def attn_group_token_base_bounds(nch, max_groups, g, chunk_len):
  h_base = L.nat_min_le_r(Nat.mul(g, attn_group_per(nch, max_groups)), nch)
  L.nat_mul_le_mono_r(attn_group_base(nch, max_groups, g), nch, chunk_len, h_base)

# promise: consecutive groups advance by `attn_group_len * chunk_len` tokens
# catches: chunk_len scaling omitted from attn_group_token_base
law attn_group_token_base_step:
  for +nch: Nat
  for +max_groups: Nat
  for +g: Nat
  for +chunk_len: Nat
  {attn_group_token_base(nch, max_groups, 1n+g, chunk_len) == Nat.add(attn_group_token_base(nch, max_groups, g, chunk_len), Nat.mul(attn_group_len(nch, max_groups, g), chunk_len)) : Nat}

def attn_group_token_base_step(nch, max_groups, g, chunk_len):
  h_step = attn_group_step(nch, max_groups, g)
  %h_step : {Nat.mul(_, chunk_len) == Nat.add(Nat.mul(attn_group_base(nch, max_groups, g), chunk_len), Nat.mul(attn_group_len(nch, max_groups, g), chunk_len)) : Nat}
  L.nat_mul_add_dist_r(attn_group_base(nch, max_groups, g), attn_group_len(nch, max_groups, g), chunk_len)

# Route the actual group outputs of a prefill attention tile. Joined parts may use
# the joined buffer directly or have their own launch buffers; only the former
# omits storage. An empty input has no output to bind or feed to combine.
type AttnGroupOutputPlan is Data:
  NoGroupOutputs{}
  DirectGroupOutput{}
  JoinGroupOutputs{omit_part_buffers: Bool}

def attn_group_output_plan(groups: Nat) -> AttnGroupOutputPlan:
  match groups:
    case 0n: NoGroupOutputs{}
    case 1n+more:
      match more:
        case 0n: DirectGroupOutput{}
        case 1n+_: JoinGroupOutputs{True{}}

def attn_group_omit_part_buffers(plan: AttnGroupOutputPlan) -> Bool:
  match plan:
    case NoGroupOutputs{}: False{}
    case DirectGroupOutput{}: False{}
    case JoinGroupOutputs{omit}: omit

# Each route must accept the number of groups the graph actually produced.
def attn_group_route_covers(plan: AttnGroupOutputPlan, groups: Nat) -> Bool:
  match plan:
    case NoGroupOutputs{}: Nat.is_eq(groups, 0n)
    case DirectGroupOutput{}: Nat.is_eq(groups, 1n)
    case JoinGroupOutputs{_}: Nat.is_gt(groups, 0n)

# promise: Empty input has no consumer, a direct read consumes the sole group, and a join consumes every group of a nonempty input.
# catches: Return DirectGroupOutput for multiple groups, silently discarding all but the first.
law attn_group_output_covers_groups:
  for +groups: Nat
  {attn_group_route_covers(attn_group_output_plan(groups), groups) == True{} : Bool}

def attn_group_output_covers_groups(groups):
  match groups:
    case 0n: {==}
    case 1n+more:
      match more:
        case 0n: {==}
        case 1n+_: {==}

# Only a nonempty concat can provide storage to its inputs.
def attn_group_has_join_destination(plan: AttnGroupOutputPlan, groups: Nat) -> Bool:
  match plan:
    case NoGroupOutputs{}: False{}
    case DirectGroupOutput{}: False{}
    case JoinGroupOutputs{_}: Nat.is_gt(groups, 0n)

# promise: A group output may omit its launch buffer only when there is a nonempty joined output to hold it.
# catches: Return True for DirectGroupOutput in attn_group_omit_part_buffers, leaving the direct consumer without its launch buffer.
law attn_group_unbound_parts_need_join:
  for +groups: Nat
  {Bool.or(Bool.not(attn_group_omit_part_buffers(attn_group_output_plan(groups))), attn_group_has_join_destination(attn_group_output_plan(groups), groups)) == True{} : Bool}

def attn_group_unbound_parts_need_join(groups):
  match groups:
    case 0n: {==}
    case 1n+more:
      match more:
        case 0n: {==}
        case 1n+_: {==}
