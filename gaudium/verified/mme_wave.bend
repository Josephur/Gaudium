import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# Verified core for Gaudi 2 Wave MME routed-MoE execution (`G2CF_MME_INDIRECT_V1`):
#   1. Deterministic slot capacity, worst-case slot count (packing capacity), wave grid, and total slots.
#   2. Multi-layer indirection table layout (`0` = passthrough, `[1 + 2*l*NE ..)` = W12,
#      `[1 + (2*l + 1)*NE ..)` = W3) with unit expert stride, bounds, disjointness, and skip-sentinel exclusion.
#   3. Router u16-to-i32 buffer sizing (`2 * i32_len >= total_acts`, tight within 1 u16).
#   4. Exact BF16 Wave MME eligibility gate (`1 <= T <= max_t` + all nine preconditions).
#   5. Runtime arm/disarm state machine guaranteeing invalidated cache and mandatory hardware passthrough
#      restore after any partial or failed H2D/firmware mutation.

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

def mw_le_add_r(+a: Nat, b: Nat) -> {Nat.is_le(a, Nat.add(a, b)) == True{} : Bool}:
  match a:
    case 0n:
      L.nat_le_zero(b)
    case 1n+ap:
      mw_le_add_r(ap, b)

def mw_lt_add_l(+c: Nat, +a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_lt(Nat.add(c, a), Nat.add(c, b)) == True{} : Bool}:
  match c:
    case 0n:
      h
    case 1n+cp:
      mw_lt_add_l(cp, a, b, h)

def mw_le_subst_l(-a: Nat, -b: Nat, -c: Nat, eq_ab: {a == b : Nat}, h: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.is_le(b, c) == True{} : Bool}:
  %eq_ab : {Nat.is_le(_, c) == True{} : Bool}
  h

def mw_cong_succ(-x: Nat, -y: Nat, e: {x == y : Nat}) -> {1n+x == 1n+y : Nat}:
  %Equal.sym(Nat, x, y, e) : {1n+_ == 1n+y : Nat}
  {==}

def mw_cong_add_l(-c: Nat, -x: Nat, -y: Nat, e: {x == y : Nat}) -> {Nat.add(c, x) == Nat.add(c, y) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.add(c, _) == Nat.add(c, y) : Nat}
  {==}

def mw_cong_add_r(-x: Nat, -y: Nat, -c: Nat, e: {x == y : Nat}) -> {Nat.add(x, c) == Nat.add(y, c) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.add(_, c) == Nat.add(y, c) : Nat}
  {==}

def mw_cong_mul_l(-c: Nat, -x: Nat, -y: Nat, e: {x == y : Nat}) -> {Nat.mul(c, x) == Nat.mul(c, y) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.mul(c, _) == Nat.mul(c, y) : Nat}
  {==}

def mw_cong_mul_r(-x: Nat, -y: Nat, -c: Nat, e: {x == y : Nat}) -> {Nat.mul(x, c) == Nat.mul(y, c) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.mul(_, c) == Nat.mul(y, c) : Nat}
  {==}

def mw_cong_div2(-x: Nat, -y: Nat, e: {x == y : Nat}) -> {Nat.div(x, 2n) == Nat.div(y, 2n) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.div(_, 2n) == Nat.div(y, 2n) : Nat}
  {==}

def mw_cong_div_l(-x: Nat, -y: Nat, -dp: Nat, e: {x == y : Nat}) -> {Nat.div(x, 1n+dp) == Nat.div(y, 1n+dp) : Nat}:
  %Equal.sym(Nat, x, y, e) : {Nat.div(_, 1n+dp) == Nat.div(y, 1n+dp) : Nat}
  {==}

def mw_mul_2_eq_add(+n: Nat) -> {Nat.mul(2n, n) == Nat.add(n, n) : Nat}:
  match n:
    case 0n:
      {==}
    case 1n+np:
      mw_cong_add_l(1n+np, Nat.add(1n+np, 0n), 1n+np, L.nat_add_zero_r(1n+np))

def mw_mul_2_succ(+n: Nat) -> {Nat.mul(2n, 1n+n) == 1n+1n+Nat.mul(2n, n) : Nat}:
  Equal.trans(
    Nat,
    Nat.mul(2n, 1n+n),
    Nat.add(1n+n, 1n+n),
    1n+1n+Nat.mul(2n, n),
    mw_mul_2_eq_add(1n+n),
    Equal.trans(
      Nat,
      Nat.add(1n+n, 1n+n),
      1n+1n+Nat.add(n, n),
      1n+1n+Nat.mul(2n, n),
      mw_cong_succ(Nat.add(n, 1n+n), 1n+Nat.add(n, n), L.nat_add_succ_r(n, n)),
      mw_cong_succ(1n+Nat.add(n, n), 1n+Nat.mul(2n, n), mw_cong_succ(Nat.add(n, n), Nat.mul(2n, n), Equal.sym(Nat, Nat.mul(2n, n), Nat.add(n, n), mw_mul_2_eq_add(n))))
    )
  )

def mw_mul_add_r(+a: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.add(a, b), c) == Nat.add(Nat.mul(a, c), Nat.mul(b, c)) : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+ap:
      +ih = mw_mul_add_r(ap, b, c)
      Equal.trans(
        Nat,
        Nat.add(c, Nat.mul(Nat.add(ap, b), c)),
        Nat.add(c, Nat.add(Nat.mul(ap, c), Nat.mul(b, c))),
        Nat.add(Nat.add(c, Nat.mul(ap, c)), Nat.mul(b, c)),
        mw_cong_add_l(c, Nat.mul(Nat.add(ap, b), c), Nat.add(Nat.mul(ap, c), Nat.mul(b, c)), ih),
        Equal.sym(Nat, Nat.add(Nat.add(c, Nat.mul(ap, c)), Nat.mul(b, c)), Nat.add(c, Nat.add(Nat.mul(ap, c), Nat.mul(b, c))), L.nat_add_assoc(c, Nat.mul(ap, c), Nat.mul(b, c)))
      )

def mw_add_lt_mul_step(+k: Nat, +ne: Nat, +e: Nat, he: {Nat.is_lt(e, ne) == True{} : Bool}) -> {Nat.is_lt(Nat.add(Nat.mul(k, ne), e), Nat.mul(1n+k, ne)) == True{} : Bool}:
  L.nat_lt_subst_r(
    Nat.add(Nat.mul(k, ne), e),
    Nat.add(Nat.mul(k, ne), ne),
    Nat.mul(1n+k, ne),
    L.nat_add_comm(Nat.mul(k, ne), ne),
    mw_lt_add_l(Nat.mul(k, ne), e, ne, he)
  )

def mw_min_eq_l(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(a, b) == a : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+_:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.min(1n+ap, 0n) == 1n+ap : Nat}, h)
    case 1n+ap 1n+bp:
      mw_cong_succ(Nat.min(ap, bp), ap, mw_min_eq_l(ap, bp, h))

def mw_min_eq_r(+a: Nat, +b: Nat, h: {Nat.is_le(b, a) == True{} : Bool}) -> {Nat.min(a, b) == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd({Nat.min(0n, 1n+bp) == 1n+bp : Nat}, h)
    case 1n+_ 0n:
      {==}
    case 1n+ap 1n+bp:
      mw_cong_succ(Nat.min(ap, bp), bp, mw_min_eq_r(ap, bp, h))

def mw_div_one(+n: Nat) -> {Nat.div(n, 1n) == n : Nat}:
  Equal.trans(
    Nat,
    Nat.div(n, 1n),
    Nat.div(Nat.mul(n, 1n), 1n),
    n,
    mw_cong_div_l(n, Nat.mul(n, 1n), 0n, Equal.sym(Nat, Nat.mul(n, 1n), n, L.nat_mul_one_r(n))),
    L.nat_div_mul(n, 0n)
  )

def mw_div_le_self(+n: Nat, +cp: Nat) -> {Nat.is_le(Nat.div(n, 1n+cp), n) == True{} : Bool}:
  +q = Nat.div(n, 1n+cp)
  +h1 = L.nat_mul_le_mono_l(q, 1n, 1n+cp, L.nat_le_zero(cp))
  +h2 = L.nat_align_down_le(n, cp)
  +h_q1 = L.nat_mul_one_r(q)
  mw_le_subst_l(Nat.mul(q, 1n), q, n, h_q1, L.nat_le_trans(Nat.mul(q, 1n), Nat.mul(q, 1n+cp), n, h1, h2))

def mw_div_ge_1(+dp: Nat, +extra: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+dp, extra), 1n+dp)) == True{} : Bool}:
  +q = Nat.div(extra, 1n+dp)
  +r = Nat.mod(extra, 1n+dp)
  +ediv = L.nat_div_split(1n+q, r, dp, L.nat_mod_lt(extra, dp))
  +esum = Equal.trans(
    Nat,
    Nat.add(Nat.mul(1n+q, 1n+dp), r),
    Nat.add(1n+dp, Nat.add(Nat.mul(q, 1n+dp), r)),
    Nat.add(1n+dp, extra),
    L.nat_add_assoc(1n+dp, Nat.mul(q, 1n+dp), r),
    mw_cong_add_l(1n+dp, Nat.add(Nat.mul(q, 1n+dp), r), extra, L.nat_div_mod_r(extra, dp))
  )
  +eq = Equal.trans(
    Nat,
    Nat.div(Nat.add(1n+dp, extra), 1n+dp),
    Nat.div(Nat.add(Nat.mul(1n+q, 1n+dp), r), 1n+dp),
    1n+q,
    mw_cong_div_l(Nat.add(1n+dp, extra), Nat.add(Nat.mul(1n+q, 1n+dp), r), dp, Equal.sym(Nat, Nat.add(Nat.mul(1n+q, 1n+dp), r), Nat.add(1n+dp, extra), esum)),
    ediv
  )
  +eq_s = Equal.sym(Nat, Nat.div(Nat.add(1n+dp, extra), 1n+dp), 1n+q, eq)
  %eq_s : {Nat.is_le(1n, _) == True{} : Bool}
  L.nat_le_zero(q)

def mw_one_le_ceil(+rp: Nat, +bp: Nat) -> {Nat.is_le(1n, Nat.div(Nat.add(1n+rp, bp), 1n+bp)) == True{} : Bool}:
  +eq_sum = Equal.trans(
    Nat,
    Nat.add(1n+rp, bp),
    1n+Nat.add(bp, rp),
    Nat.add(1n+bp, rp),
    mw_cong_succ(Nat.add(rp, bp), Nat.add(bp, rp), L.nat_add_comm(rp, bp)),
    {==}
  )
  +eq_s = Equal.sym(Nat, Nat.add(1n+rp, bp), Nat.add(1n+bp, rp), eq_sum)
  %eq_s : {Nat.is_le(1n, Nat.div(_, 1n+bp)) == True{} : Bool}
  mw_div_ge_1(bp, rp)

def mw_div2_step(+n: Nat) -> {Nat.div(Nat.add(n, 2n), 2n) == 1n+Nat.div(n, 2n) : Nat}:
  +q = Nat.div(n, 2n)
  +r = Nat.mod(n, 2n)
  +ediv = L.nat_div_split(1n+q, r, 1n, L.nat_mod_lt(n, 1n))
  +e1 = Equal.trans(
    Nat,
    Nat.add(Nat.mul(1n+q, 2n), r),
    Nat.add(2n, Nat.add(Nat.mul(q, 2n), r)),
    Nat.add(n, 2n),
    L.nat_add_assoc(2n, Nat.mul(q, 2n), r),
    Equal.trans(
      Nat,
      Nat.add(2n, Nat.add(Nat.mul(q, 2n), r)),
      Nat.add(2n, n),
      Nat.add(n, 2n),
      mw_cong_add_l(2n, Nat.add(Nat.mul(q, 2n), r), n, L.nat_div_mod_r(n, 1n)),
      L.nat_add_comm(2n, n)
    )
  )
  Equal.trans(
    Nat,
    Nat.div(Nat.add(n, 2n), 2n),
    Nat.div(Nat.add(Nat.mul(1n+q, 2n), r), 2n),
    1n+q,
    mw_cong_div2(Nat.add(n, 2n), Nat.add(Nat.mul(1n+q, 2n), r), Equal.sym(Nat, Nat.add(Nat.mul(1n+q, 2n), r), Nat.add(n, 2n), e1)),
    ediv
  )

def mw_add_succ2_comm(+np: Nat) -> {Nat.add(1n+1n+np, 1n) == Nat.add(Nat.add(np, 1n), 2n) : Nat}:
  Equal.trans(
    Nat,
    Nat.add(1n+1n+np, 1n),
    1n+1n+1n+np,
    Nat.add(Nat.add(np, 1n), 2n),
    L.nat_add_comm(1n+1n+np, 1n),
    Equal.sym(
      Nat,
      Nat.add(Nat.add(np, 1n), 2n),
      1n+1n+1n+np,
      Equal.trans(
        Nat,
        Nat.add(Nat.add(np, 1n), 2n),
        Nat.add(2n, Nat.add(np, 1n)),
        1n+1n+1n+np,
        L.nat_add_comm(Nat.add(np, 1n), 2n),
        mw_cong_succ(1n+Nat.add(np, 1n), 1n+1n+np, mw_cong_succ(Nat.add(np, 1n), 1n+np, L.nat_add_comm(np, 1n)))
      )
    )
  )

def mw_mul2_div2_ceil_bounds(+n: Nat) -> {Bool.and(Nat.is_le(n, Nat.mul(2n, Nat.div(Nat.add(n, 1n), 2n))), Nat.is_le(Nat.mul(2n, Nat.div(Nat.add(n, 1n), 2n)), Nat.add(n, 1n))) == True{} : Bool}:
  match n:
    case 0n:
      {==}
    case 1n:
      {==}
    case 1n+1n+np:
      +ih = mw_mul2_div2_ceil_bounds(np)
      +eq_q = Equal.trans(
        Nat,
        Nat.div(Nat.add(1n+1n+np, 1n), 2n),
        Nat.div(Nat.add(Nat.add(np, 1n), 2n), 2n),
        1n+Nat.div(Nat.add(np, 1n), 2n),
        mw_cong_div2(Nat.add(1n+1n+np, 1n), Nat.add(Nat.add(np, 1n), 2n), mw_add_succ2_comm(np)),
        mw_div2_step(Nat.add(np, 1n))
      )
      +eq_m = Equal.trans(
        Nat,
        Nat.mul(2n, Nat.div(Nat.add(1n+1n+np, 1n), 2n)),
        Nat.mul(2n, 1n+Nat.div(Nat.add(np, 1n), 2n)),
        1n+1n+Nat.mul(2n, Nat.div(Nat.add(np, 1n), 2n)),
        mw_cong_mul_l(2n, Nat.div(Nat.add(1n+1n+np, 1n), 2n), 1n+Nat.div(Nat.add(np, 1n), 2n), eq_q),
        mw_mul_2_succ(Nat.div(Nat.add(np, 1n), 2n))
      )
      +eq_m_s = Equal.sym(Nat, Nat.mul(2n, Nat.div(Nat.add(1n+1n+np, 1n), 2n)), 1n+1n+Nat.mul(2n, Nat.div(Nat.add(np, 1n), 2n)), eq_m)
      %eq_m_s : {Bool.and(Nat.is_le(1n+1n+np, _), Nat.is_le(_, Nat.add(1n+1n+np, 1n))) == True{} : Bool}
      ih

# For positive `u = 1 + up` and positive `c = 1 + cp`, `u + cp <= u * (1 + cp)`.
def mw_pos_add_le_mul(+up: Nat, +cp: Nat) -> {Nat.is_le(Nat.add(1n+up, cp), Nat.mul(1n+up, 1n+cp)) == True{} : Bool}:
  # (1 + up) * (1 + cp) = (1 + cp) + up * (1 + cp) = 1 + (cp + up * (1 + cp))
  # 1 + up + cp = 1 + (cp + up)
  +h_up = L.nat_mul_le_mono_l(up, 1n, 1n+cp, L.nat_le_zero(cp))
  +h_up2 = mw_le_subst_l(Nat.mul(up, 1n), up, Nat.mul(up, 1n+cp), L.nat_mul_one_r(up), h_up)
  +h_inner = L.nat_add_le_mono(cp, cp, up, Nat.mul(up, 1n+cp), L.nat_le_refl(cp), h_up2)
  +eq_lhs = mw_cong_succ(Nat.add(up, cp), Nat.add(cp, up), L.nat_add_comm(up, cp))
  mw_le_subst_l(
    1n+Nat.add(cp, up),
    Nat.add(1n+up, cp),
    1n+Nat.add(cp, Nat.mul(up, 1n+cp)),
    Equal.sym(Nat, Nat.add(1n+up, cp), 1n+Nat.add(cp, up), eq_lhs),
    h_inner
  )

# ============================================================================
# 2. Wave MME slot & wave geometry
# ============================================================================

# Per-slot row capacity `C`: `min(t, max_c)`.
def mw_slot_cap(t: Nat, max_c: Nat) -> Nat:
  Nat.min(t, max_c)

# Worst-case slot count needed to pack `k * t` expert assignments across `ne` experts when each
# slot holds at most `c` rows of one expert:
#   `u = min(ne, k * t)` active experts can each open 1 partial slot, plus `(k * t - u) / c`
#   additional overflow slots. Total = `u + (k * t - u) / c` (for `c >= 1`; `0` if `c == 0`).
def mw_min_slots(+k: Nat, +t: Nat, +ne: Nat, c: Nat) -> Nat:
  match c:
    case 0n:
      0n
    case 1n+cp:
      +kt = Nat.mul(k, t)
      +u = Nat.min(ne, kt)
      Nat.add(u, Nat.div(Nat.sub(kt, u), 1n+cp))

# Slots per wave `B`: `min(max_b, req)` (at most `max_b`, the Synapse split(axis=2) limit = 64).
def mw_wave_width(req: Nat, max_b: Nat) -> Nat:
  Nat.min(max_b, req)

# Number of waves `W`: `ceil(req / max_b)` when `max_b >= 1` (`0` if `max_b == 0`).
def mw_waves(req: Nat, +max_b: Nat) -> Nat:
  match max_b:
    case 0n:
      0n
    case 1n+bp:
      Nat.div(Nat.add(req, bp), 1n+bp)

# Total provisioned slots `S = W * B` (`mw_waves * mw_wave_width`).
def mw_total_slots(+req: Nat, +max_b: Nat) -> Nat:
  Nat.mul(mw_waves(req, max_b), mw_wave_width(req, max_b))

# Whether the planned slot count is non-empty and fits inside the on-card planner's slot table.
def mw_slots_fit(+req: Nat, +max_b: Nat, max_s: Nat) -> Bool:
  +w = mw_waves(req, max_b)
  +b = mw_wave_width(req, max_b)
  +s = Nat.mul(w, b)
  Bool.and(
    Nat.is_lt(0n, req),
    Bool.and(
      Nat.is_lt(0n, max_b),
      Bool.and(
        Nat.is_le(req, s),
        Nat.is_le(s, max_s)
      )
    )
  )

# ============================================================================
# 3. Multi-layer indirection table indexing & router buffer sizing
# ============================================================================

# Total entries in the multi-layer indirection table:
#   entry `0`                     = ENTRY_PASSTHROUGH (dense GEMMs)
#   entries `1 + (2*l)*ne + e`    = layer `l` expert `e` W12
#   entries `1 + (2*l+1)*ne + e`  = layer `l` expert `e` W3
def mw_table_len(n_layers: Nat, ne: Nat) -> Nat:
  Nat.add(1n, Nat.mul(Nat.mul(2n, n_layers), ne))

def mw_w12_entry(layer: Nat, ne: Nat, expert: Nat) -> Nat:
  Nat.add(1n, Nat.add(Nat.mul(Nat.mul(2n, layer), ne), expert))

def mw_w3_entry(layer: Nat, ne: Nat, expert: Nat) -> Nat:
  Nat.add(1n, Nat.add(Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne), expert))

# Whether the multi-layer indirection table is non-empty, fits the firmware ABI cap, and stays
# strictly below the router skip sentinel (`0xFFFF`) so no valid expert index can alias NULL_DESC.
def mw_table_fits(+n_layers: Nat, +ne: Nat, max_entries: Nat, skip_sentinel: Nat) -> Bool:
  +len = mw_table_len(n_layers, ne)
  Bool.and(
    Nat.is_lt(0n, n_layers),
    Bool.and(
      Nat.is_lt(0n, ne),
      Bool.and(
        Nat.is_le(len, max_entries),
        Nat.is_le(len, skip_sentinel)
      )
    )
  )

# i32 length of the HBM router buffer holding `total_acts` u16 entries (`ceil(total_acts / 2)`).
def mw_rtr_i32_len(total_acts: Nat) -> Nat:
  Nat.div(Nat.add(total_acts, 1n), 2n)

# Contiguous control-window offsets: `[0, table_b) | [table_b, table_b+rtr_b) | [meta_off, span)`.
def mw_ctrl_meta_off(table_bytes: Nat, rtr_bytes: Nat) -> Nat:
  Nat.add(table_bytes, rtr_bytes)

def mw_ctrl_span(table_bytes: Nat, rtr_bytes: Nat, meta_bytes: Nat) -> Nat:
  Nat.add(Nat.add(table_bytes, rtr_bytes), meta_bytes)

# ============================================================================
# 4. Exact BF16 Wave MME eligibility gate
# ============================================================================

def mw_bf16_t_eligible(+t: Nat, max_t: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, t), Nat.is_le(t, max_t))

def mw_bf16_eligible(
  has_mme_fw: Bool,
  is_routed: Bool,
  is_fp8: Bool,
  is_cal: Bool,
  is_spilled: Bool,
  is_packed: Bool,
  is_ar: Bool,
  slots_ok: Bool,
  table_ok: Bool
) -> Bool:
  Bool.and(has_mme_fw,
    Bool.and(is_routed,
      Bool.and(Bool.not(is_fp8),
        Bool.and(Bool.not(is_cal),
          Bool.and(Bool.not(is_spilled),
            Bool.and(Bool.not(is_packed),
              Bool.and(Bool.not(is_ar),
                Bool.and(slots_ok, table_ok)
              )
            )
          )
        )
      )
    )
  )

# ============================================================================
# 5. Runtime arm/disarm state machine (fail-closed across partial/failed H2D & FW ops)
# ============================================================================

type MwArmState is Data:
  MwDisarmed{}
  MwArmed{}
  MwUncertain{}

# Entering an arming mutation invalidates any cached armed state before the first H2D/FW write.
def mw_arm_begin(s: MwArmState) -> MwArmState:
  match s:
    case MwDisarmed{}:
      MwUncertain{}
    case MwArmed{}:
      MwUncertain{}
    case MwUncertain{}:
      MwUncertain{}

# Completing an arming sequence admits cached fast-paths only on confirmed firmware success.
def mw_arm_finish(s: MwArmState, ok: Bool) -> MwArmState:
  match s ok:
    case MwUncertain{} True{}:
      MwArmed{}
    case _ _:
      MwUncertain{}

# Completing a disarm sequence clears hardware passthrough requirements only on confirmed success.
def mw_disarm_finish(s: MwArmState, ok: Bool) -> MwArmState:
  match s ok:
    case _ True{}:
      MwDisarmed{}
    case _ False{}:
      MwUncertain{}

# Cached arm fast-path is permitted iff the runtime is confirmed `MwArmed` and the recipe key matches.
def mw_fast_path_ok(s: MwArmState, key_matches: Bool) -> Bool:
  match s:
    case MwArmed{}:
      key_matches
    case MwDisarmed{}:
      False{}
    case MwUncertain{}:
      False{}

# Hardware passthrough restore (`set_passthrough`) is required whenever state is not confirmed `MwDisarmed`.
def mw_disarm_needs_hw(s: MwArmState) -> Bool:
  match s:
    case MwDisarmed{}:
      False{}
    case MwArmed{}:
      True{}
    case MwUncertain{}:
      True{}

# ============================================================================
# 6. Laws (machine-checked by Bend + Lean 4 and executed by rusty-bends)
# ============================================================================

# promise: mw_slot_cap for positive `t` and positive `max_c` is positive and bounded by both `t` and `max_c`
# catches: mw_slot_cap returning 0 on valid inputs or exceeding `t` or `max_c`
law mw_slot_cap_pos_bounded:
  for +tp: Nat
  for +cp: Nat
  {Bool.and(Nat.is_le(1n, mw_slot_cap(1n+tp, 1n+cp)), Bool.and(Nat.is_le(mw_slot_cap(1n+tp, 1n+cp), 1n+tp), Nat.is_le(mw_slot_cap(1n+tp, 1n+cp), 1n+cp))) == True{} : Bool}

def mw_slot_cap_pos_bounded(tp, cp):
  G.g_bool_and_tt(
    Nat.is_le(1n, 1n+Nat.min(tp, cp)),
    Bool.and(Nat.is_le(1n+Nat.min(tp, cp), 1n+tp), Nat.is_le(1n+Nat.min(tp, cp), 1n+cp)),
    L.nat_le_zero(Nat.min(tp, cp)),
    G.g_bool_and_tt(
      Nat.is_le(Nat.min(tp, cp), tp),
      Nat.is_le(Nat.min(tp, cp), cp),
      L.nat_min_le_l(tp, cp),
      L.nat_min_le_r(tp, cp)
    )
  )

# promise: mw_slot_cap returns 0 whenever batch rows `t == 0` or capacity ceiling `max_c == 0`
# catches: mw_slot_cap returning nonzero capacity for an empty batch or zero ceiling
law mw_slot_cap_zero:
  for +n: Nat
  {Bool.and(Nat.is_le(mw_slot_cap(0n, n), 0n), Nat.is_le(mw_slot_cap(n, 0n), 0n)) == True{} : Bool}

def mw_slot_cap_zero(n):
  match n:
    case 0n:
      {==}
    case 1n+_:
      {==}

# promise: mw_bf16_t_eligible accepts iff `0 < t <= max_t`
# catches: accepting empty `t == 0` batches or wide prefill tiles past `max_t`
law mw_bf16_t_eligible_iff:
  for +t: Nat
  for +max_t: Nat
  {mw_bf16_t_eligible(t, max_t) == Bool.and(Nat.is_lt(0n, t), Nat.is_le(t, max_t)) : Bool}

def mw_bf16_t_eligible_iff(t, max_t):
  {==}

def mw_add_sub_cancel_l(+a: Nat, +b: Nat) -> {Nat.sub(Nat.add(a, b), a) == b : Nat}:
  match a:
    case 0n:
      match b:
        case 0n:
          {==}
        case 1n+_:
          {==}
    case 1n+ap:
      mw_add_sub_cancel_l(ap, b)

def mw_add_lt_l(
  +a: Nat,
  +r: Nat,
  +c: Nat,
  h: {Nat.is_lt(r, c) == True{} : Bool}
) -> {Nat.is_lt(Nat.add(a, r), Nat.add(a, c)) == True{} : Bool}:
  match a:
    case 0n:
      h
    case 1n+ap:
      mw_add_lt_l(ap, r, c, h)

def mw_lt_subst_l(
  -x: Nat,
  -y: Nat,
  -z: Nat,
  eq: {x == y : Nat},
  h: {Nat.is_lt(x, z) == True{} : Bool}
) -> {Nat.is_lt(y, z) == True{} : Bool}:
  %eq : {Nat.is_lt(_, z) == True{} : Bool}
  h

def mw_lt_subst_r(
  -x: Nat,
  -y: Nat,
  -z: Nat,
  eq: {y == z : Nat},
  h: {Nat.is_lt(x, y) == True{} : Bool}
) -> {Nat.is_lt(x, z) == True{} : Bool}:
  %eq : {Nat.is_lt(x, _) == True{} : Bool}
  h

def mw_mul_one_l(+x: Nat) -> {Nat.mul(1n, x) == x : Nat}:
  L.nat_add_zero_r(x)

# promise: for positive expert count `ne = 1+nep` and capacity `c = 1+cp`, mw_min_slots lies in `[u, k*t]` (where `u = min(ne, k*t)`) and its overflow slots `extra = res - u` satisfy exact worst-case per-expert packing `extra * c <= k*t - u < (extra + 1) * c` (covering `u - 1` singleton experts plus one concentrated expert of size `1 + (k*t - u)` with zero wasted slots)
# catches: mw_min_slots under-allocating skewed per-expert distributions like `[5,1,1,1]` with `c=2`, swapping div for mod, or over-allocating beyond worst-case per-expert packing
law mw_min_slots_packs_all:
  for +k: Nat
  for +t: Nat
  for +nep: Nat
  for +cp: Nat
  {Bool.and(Nat.is_le(Nat.min(1n+nep, Nat.mul(k, t)), mw_min_slots(k, t, 1n+nep, 1n+cp)), Bool.and(Nat.is_le(mw_min_slots(k, t, 1n+nep, 1n+cp), Nat.mul(k, t)), Bool.and(Nat.is_le(Nat.mul(Nat.sub(mw_min_slots(k, t, 1n+nep, 1n+cp), Nat.min(1n+nep, Nat.mul(k, t))), 1n+cp), Nat.sub(Nat.mul(k, t), Nat.min(1n+nep, Nat.mul(k, t)))), Nat.is_lt(Nat.sub(Nat.mul(k, t), Nat.min(1n+nep, Nat.mul(k, t))), Nat.mul(Nat.add(Nat.sub(mw_min_slots(k, t, 1n+nep, 1n+cp), Nat.min(1n+nep, Nat.mul(k, t))), 1n), 1n+cp))))) == True{} : Bool}

def mw_min_slots_packs_all(k, t, nep, cp):
  +kt = Nat.mul(k, t)
  +u = Nat.min(1n+nep, kt)
  +rem = Nat.sub(kt, u)
  +d = Nat.div(rem, 1n+cp)
  +r = Nat.mod(rem, 1n+cp)
  +h_lo = mw_le_add_r(u, d)
  +h_dle = mw_div_le_self(rem, cp)
  +h_ule = L.nat_min_le_r(1n+nep, kt)
  +h_sum = Equal.trans(Nat, Nat.add(u, rem), Nat.add(rem, u), kt, L.nat_add_comm(u, rem), L.nat_sub_add_cancel(kt, u, h_ule))
  +h_hi = L.nat_le_subst_r(
    Nat.add(u, d),
    Nat.add(u, rem),
    kt,
    h_sum,
    L.nat_add_le_mono(u, u, d, rem, L.nat_le_refl(u), h_dle)
  )
  +eq_extra = mw_add_sub_cancel_l(u, d)
  +eq_dm = L.nat_div_mod_r(rem, cp)
  +h_d_le_rem = L.nat_le_subst_r(
    Nat.mul(d, 1n+cp),
    Nat.add(Nat.mul(d, 1n+cp), r),
    rem,
    eq_dm,
    mw_le_add_r(Nat.mul(d, 1n+cp), r)
  )
  +h_extra_lo = mw_le_subst_l(
    Nat.mul(d, 1n+cp),
    Nat.mul(Nat.sub(Nat.add(u, d), u), 1n+cp),
    rem,
    Equal.sym(Nat, Nat.mul(Nat.sub(Nat.add(u, d), u), 1n+cp), Nat.mul(d, 1n+cp), mw_cong_mul_r(Nat.sub(Nat.add(u, d), u), d, 1n+cp, eq_extra)),
    h_d_le_rem
  )
  +h_r_lt_c = L.nat_mod_lt(rem, cp)
  +h_dm_lt = mw_add_lt_l(Nat.mul(d, 1n+cp), r, 1n+cp, h_r_lt_c)
  +h_rem_lt_add = mw_lt_subst_l(Nat.add(Nat.mul(d, 1n+cp), r), rem, Nat.add(Nat.mul(d, 1n+cp), 1n+cp), eq_dm, h_dm_lt)
  +eq_rhs_mul = Equal.trans(
    Nat,
    Nat.add(Nat.mul(d, 1n+cp), 1n+cp),
    Nat.add(Nat.mul(d, 1n+cp), Nat.mul(1n, 1n+cp)),
    Nat.mul(Nat.add(d, 1n), 1n+cp),
    mw_cong_add_l(Nat.mul(d, 1n+cp), 1n+cp, Nat.mul(1n, 1n+cp), Equal.sym(Nat, Nat.mul(1n, 1n+cp), 1n+cp, mw_mul_one_l(1n+cp))),
    Equal.sym(Nat, Nat.mul(Nat.add(d, 1n), 1n+cp), Nat.add(Nat.mul(d, 1n+cp), Nat.mul(1n, 1n+cp)), mw_mul_add_r(d, 1n, 1n+cp))
  )
  +h_rem_lt_d1 = mw_lt_subst_r(rem, Nat.add(Nat.mul(d, 1n+cp), 1n+cp), Nat.mul(Nat.add(d, 1n), 1n+cp), eq_rhs_mul, h_rem_lt_add)
  +eq_ex1 = mw_cong_mul_r(
    Nat.add(Nat.sub(Nat.add(u, d), u), 1n),
    Nat.add(d, 1n),
    1n+cp,
    mw_cong_add_r(Nat.sub(Nat.add(u, d), u), d, 1n, eq_extra)
  )
  +h_extra_hi = mw_lt_subst_r(
    rem,
    Nat.mul(Nat.add(d, 1n), 1n+cp),
    Nat.mul(Nat.add(Nat.sub(Nat.add(u, d), u), 1n), 1n+cp),
    Equal.sym(Nat, Nat.mul(Nat.add(Nat.sub(Nat.add(u, d), u), 1n), 1n+cp), Nat.mul(Nat.add(d, 1n), 1n+cp), eq_ex1),
    h_rem_lt_d1
  )
  G.g_bool_and_tt(
    Nat.is_le(u, Nat.add(u, d)),
    Bool.and(Nat.is_le(Nat.add(u, d), kt), Bool.and(Nat.is_le(Nat.mul(Nat.sub(Nat.add(u, d), u), 1n+cp), rem), Nat.is_lt(rem, Nat.mul(Nat.add(Nat.sub(Nat.add(u, d), u), 1n), 1n+cp)))),
    h_lo,
    G.g_bool_and_tt(
      Nat.is_le(Nat.add(u, d), kt),
      Bool.and(Nat.is_le(Nat.mul(Nat.sub(Nat.add(u, d), u), 1n+cp), rem), Nat.is_lt(rem, Nat.mul(Nat.add(Nat.sub(Nat.add(u, d), u), 1n), 1n+cp))),
      h_hi,
      G.g_bool_and_tt(
        Nat.is_le(Nat.mul(Nat.sub(Nat.add(u, d), u), 1n+cp), rem),
        Nat.is_lt(rem, Nat.mul(Nat.add(Nat.sub(Nat.add(u, d), u), 1n), 1n+cp)),
        h_extra_lo,
        h_extra_hi
      )
    )
  )

# promise: when slot capacity is 1, mw_min_slots equals `k * t` exactly
# catches: mw_min_slots dropping overflow slots or distorting capacity-1 decode sizing
law mw_min_slots_c1_exact:
  for +k: Nat
  for +t: Nat
  for +ne: Nat
  {mw_min_slots(k, t, ne, 1n) == Nat.mul(k, t) : Nat}

def mw_min_slots_c1_exact(k, t, ne):
  +kt = Nat.mul(k, t)
  +u = Nat.min(ne, kt)
  +h_ule = L.nat_min_le_r(ne, kt)
  Equal.trans(
    Nat,
    Nat.add(u, Nat.div(Nat.sub(kt, u), 1n)),
    Nat.add(u, Nat.sub(kt, u)),
    kt,
    mw_cong_add_l(u, Nat.div(Nat.sub(kt, u), 1n), Nat.sub(kt, u), mw_div_one(Nat.sub(kt, u))),
    Equal.trans(Nat, Nat.add(u, Nat.sub(kt, u)), Nat.add(Nat.sub(kt, u), u), kt, L.nat_add_comm(u, Nat.sub(kt, u)), L.nat_sub_add_cancel(kt, u, h_ule))
  )

# promise: mw_min_slots returns 0 when capacity `c == 0`
# catches: mw_min_slots returning nonzero slots on an invalid zero-capacity request
law mw_min_slots_zero_cap:
  for k: Nat
  for t: Nat
  for ne: Nat
  {mw_min_slots(k, t, ne, 0n) == 0n : Nat}

def mw_min_slots_zero_cap(k, t, ne):
  {==}

# promise: mw_wave_width for positive `req` and positive `max_b` is positive and bounded by both `max_b` and `req`
# catches: mw_wave_width returning 0 on valid requests or exceeding Synapse's `max_b` split limit
law mw_wave_width_pos_bounded:
  for +rp: Nat
  for +bp: Nat
  {Bool.and(Nat.is_le(1n, mw_wave_width(1n+rp, 1n+bp)), Bool.and(Nat.is_le(mw_wave_width(1n+rp, 1n+bp), 1n+bp), Nat.is_le(mw_wave_width(1n+rp, 1n+bp), 1n+rp))) == True{} : Bool}

def mw_wave_width_pos_bounded(rp, bp):
  G.g_bool_and_tt(
    Nat.is_le(1n, 1n+Nat.min(bp, rp)),
    Bool.and(Nat.is_le(1n+Nat.min(bp, rp), 1n+bp), Nat.is_le(1n+Nat.min(bp, rp), 1n+rp)),
    L.nat_le_zero(Nat.min(bp, rp)),
    G.g_bool_and_tt(
      Nat.is_le(Nat.min(bp, rp), bp),
      Nat.is_le(Nat.min(bp, rp), rp),
      L.nat_min_le_l(bp, rp),
      L.nat_min_le_r(bp, rp)
    )
  )

# promise: mw_wave_width returns 0 whenever `req == 0` or `max_b == 0`
# catches: mw_wave_width returning nonzero wave width on zero request or zero split cap
law mw_wave_width_zero:
  for +n: Nat
  {Bool.and(Nat.is_le(mw_wave_width(0n, n), 0n), Nat.is_le(mw_wave_width(n, 0n), 0n)) == True{} : Bool}

def mw_wave_width_zero(n):
  match n:
    case 0n:
      {==}
    case 1n+_:
      {==}

# promise: mw_waves returns 0 when `max_b == 0`
# catches: mw_waves returning nonzero waves for an invalid zero wave width
law mw_waves_zero_max_b:
  for req: Nat
  {mw_waves(req, 0n) == 0n : Nat}

def mw_waves_zero_max_b(req):
  {==}

# promise: mw_waves returns at least 1 for any positive `req` and positive `max_b`
# catches: mw_waves flooring down to 0 when `req < max_b`
law mw_waves_positive:
  for +rp: Nat
  for +bp: Nat
  {Nat.is_le(1n, mw_waves(1n+rp, 1n+bp)) == True{} : Bool}

def mw_waves_positive(rp, bp):
  mw_one_le_ceil(rp, bp)

# promise: mw_total_slots equals `mw_waves(req, max_b) * mw_wave_width(req, max_b)` exactly
# catches: graph reshape `[H, C, B, W]` and planner `S_total` disagreeing on `W * B`
law mw_total_slots_product:
  for +req: Nat
  for +max_b: Nat
  {mw_total_slots(req, max_b) == Nat.mul(mw_waves(req, max_b), mw_wave_width(req, max_b)) : Nat}

def mw_total_slots_product(req, max_b):
  {==}

def mw_total_slots_covers_split(
  +rp: Nat,
  +bp: Nat,
  +le_case: Bool,
  h: {Nat.is_le(1n+rp, 1n+bp) == le_case : Bool}
) -> {Nat.is_le(1n+rp, mw_total_slots(1n+rp, 1n+bp)) == True{} : Bool}:
  match le_case:
    case True{}:
      +h_min = mw_min_eq_r(1n+bp, 1n+rp, h)
      +h_w1 = mw_one_le_ceil(rp, bp)
      +h_mul = L.nat_mul_le_mono_r(1n, Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+rp, h_w1)
      +h_lhs = L.nat_add_zero_r(1n+rp)
      L.nat_le_subst_r(
        1n+rp,
        Nat.mul(Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+rp),
        Nat.mul(Nat.div(Nat.add(1n+rp, bp), 1n+bp), Nat.min(1n+bp, 1n+rp)),
        mw_cong_mul_l(Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+rp, Nat.min(1n+bp, 1n+rp), Equal.sym(Nat, Nat.min(1n+bp, 1n+rp), 1n+rp, h_min)),
        mw_le_subst_l(Nat.mul(1n, 1n+rp), 1n+rp, Nat.mul(Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+rp), h_lhs, h_mul)
      )
    case False{}:
      +h_lt = G.g_nat_not_le_imp_lt(1n+rp, 1n+bp, h)
      +h_le = L.nat_lt_imp_le(1n+bp, 1n+rp, h_lt)
      +h_min = mw_min_eq_l(1n+bp, 1n+rp, h_le)
      +h_cov = G.g_nat_ceil_div_covers(1n+rp, bp)
      L.nat_le_subst_r(
        1n+rp,
        Nat.mul(Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+bp),
        Nat.mul(Nat.div(Nat.add(1n+rp, bp), 1n+bp), Nat.min(1n+bp, 1n+rp)),
        mw_cong_mul_l(Nat.div(Nat.add(1n+rp, bp), 1n+bp), 1n+bp, Nat.min(1n+bp, 1n+rp), Equal.sym(Nat, Nat.min(1n+bp, 1n+rp), 1n+bp, h_min)),
        h_cov
      )

# promise: mw_total_slots always provisions at least `req` slots for any positive `max_b`
# catches: mw_waves rounding down instead of up or mw_wave_width dropping slots
law mw_total_slots_covers_req:
  for +req: Nat
  for +bp: Nat
  {Nat.is_le(req, mw_total_slots(req, 1n+bp)) == True{} : Bool}

def mw_total_slots_covers_req(req, bp):
  match req:
    case 0n:
      L.nat_le_zero(mw_total_slots(0n, 1n+bp))
    case 1n+rp:
      mw_total_slots_covers_split(rp, bp, Nat.is_le(1n+rp, 1n+bp), {==})

# promise: mw_slots_fit holds iff `req > 0`, `max_b > 0`, and `mw_total_slots <= max_s`
# catches: mw_slots_fit accepting zero slots/width or totals past the planner VLM limit
law mw_slots_fit_iff:
  for +req: Nat
  for +max_b: Nat
  for +max_s: Nat
  {mw_slots_fit(req, max_b, max_s) == Bool.and(Nat.is_lt(0n, req), Bool.and(Nat.is_lt(0n, max_b), Nat.is_le(mw_total_slots(req, max_b), max_s))) : Bool}

def mw_slots_fit_iff(req, max_b, max_s):
  match req max_b:
    case 0n _:
      {==}
    case 1n+_ 0n:
      {==}
    case 1n+rp 1n+bp:
      +h_cov = mw_total_slots_covers_req(1n+rp, bp)
      +h_cov_s = Equal.sym(Bool, Nat.is_le(1n+rp, mw_total_slots(1n+rp, 1n+bp)), True{}, h_cov)
      %h_cov_s : {Bool.and(_, Nat.is_le(mw_total_slots(1n+rp, 1n+bp), max_s)) == Nat.is_le(mw_total_slots(1n+rp, 1n+bp), max_s) : Bool}
      {==}

# promise: every W12 entry is strictly positive and never aliases passthrough slot 0
# catches: mw_w12_entry dropping the +1 offset past ENTRY_PASSTHROUGH
law mw_w12_nonzero:
  for layer: Nat
  for ne: Nat
  for expert: Nat
  {Nat.is_lt(0n, mw_w12_entry(layer, ne, expert)) == True{} : Bool}

def mw_w12_nonzero(layer, ne, expert):
  {==}

# promise: every W3 entry is strictly positive and never aliases passthrough slot 0
# catches: mw_w3_entry dropping the +1 offset past ENTRY_PASSTHROUGH
law mw_w3_nonzero:
  for layer: Nat
  for ne: Nat
  for expert: Nat
  {Nat.is_lt(0n, mw_w3_entry(layer, ne, expert)) == True{} : Bool}

def mw_w3_nonzero(layer, ne, expert):
  {==}

# promise: W12 entries advance by exact unit stride from expert 0 (`tbl_w12_base + expert`), matching the TPC planner ABI
# catches: host table layout using a non-unit expert stride that disagrees with `tbl_w12_base + e` on TPC
law mw_w12_unit_stride:
  for +layer: Nat
  for +ne: Nat
  for +e: Nat
  {mw_w12_entry(layer, ne, e) == Nat.add(mw_w12_entry(layer, ne, 0n), e) : Nat}

def mw_w12_unit_stride(layer, ne, e):
  +base = Nat.mul(Nat.mul(2n, layer), ne)
  mw_cong_succ(
    Nat.add(base, e),
    Nat.add(Nat.add(base, 0n), e),
    mw_cong_add_r(base, Nat.add(base, 0n), e, Equal.sym(Nat, Nat.add(base, 0n), base, L.nat_add_zero_r(base)))
  )

# promise: W3 entries advance by exact unit stride from expert 0 (`tbl_w3_base + expert`), matching the TPC planner ABI
# catches: host table layout using a non-unit expert stride that disagrees with `tbl_w3_base + e` on TPC
law mw_w3_unit_stride:
  for +layer: Nat
  for +ne: Nat
  for +e: Nat
  {mw_w3_entry(layer, ne, e) == Nat.add(mw_w3_entry(layer, ne, 0n), e) : Nat}

def mw_w3_unit_stride(layer, ne, e):
  +base = Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne)
  mw_cong_succ(
    Nat.add(base, e),
    Nat.add(Nat.add(base, 0n), e),
    mw_cong_add_r(base, Nat.add(base, 0n), e, Equal.sym(Nat, Nat.add(base, 0n), base, L.nat_add_zero_r(base)))
  )

def mw_w12_in_bounds_proof(
  +layer: Nat,
  +n_layers: Nat,
  +ne: Nat,
  +expert: Nat,
  hl: {Nat.is_lt(layer, n_layers) == True{} : Bool},
  he: {Nat.is_lt(expert, ne) == True{} : Bool}
) -> {Nat.is_lt(mw_w12_entry(layer, ne, expert), mw_table_len(n_layers, ne)) == True{} : Bool}:
  +h1 = mw_add_lt_mul_step(Nat.mul(2n, layer), ne, expert, he)
  +h_l1 = mw_le_subst_l(Nat.add(layer, 1n), 1n+layer, n_layers, L.nat_add_comm(layer, 1n), G.g_nat_lt_imp_succ_le(layer, n_layers, hl))
  +h_2l = L.nat_mul_le_mono_l(2n, 1n+layer, n_layers, h_l1)
  +eq_2s = mw_mul_2_succ(layer)
  +h_step = L.nat_le_trans(
    1n+Nat.mul(2n, layer),
    Nat.mul(2n, 1n+layer),
    Nat.mul(2n, n_layers),
    L.nat_le_subst_r(1n+Nat.mul(2n, layer), 1n+1n+Nat.mul(2n, layer), Nat.mul(2n, 1n+layer), Equal.sym(Nat, Nat.mul(2n, 1n+layer), 1n+1n+Nat.mul(2n, layer), eq_2s), L.nat_le_succ_r(1n+Nat.mul(2n, layer), 1n+Nat.mul(2n, layer), L.nat_le_refl(1n+Nat.mul(2n, layer)))),
    h_2l
  )
  L.nat_lt_le_trans(
    Nat.add(Nat.mul(Nat.mul(2n, layer), ne), expert),
    Nat.mul(1n+Nat.mul(2n, layer), ne),
    Nat.mul(Nat.mul(2n, n_layers), ne),
    h1,
    L.nat_mul_le_mono_r(1n+Nat.mul(2n, layer), Nat.mul(2n, n_layers), ne, h_step)
  )

def mw_w3_in_bounds_proof(
  +layer: Nat,
  +n_layers: Nat,
  +ne: Nat,
  +expert: Nat,
  hl: {Nat.is_lt(layer, n_layers) == True{} : Bool},
  he: {Nat.is_lt(expert, ne) == True{} : Bool}
) -> {Nat.is_lt(mw_w3_entry(layer, ne, expert), mw_table_len(n_layers, ne)) == True{} : Bool}:
  +k = Nat.add(Nat.mul(2n, layer), 1n)
  +h1 = mw_add_lt_mul_step(k, ne, expert, he)
  +h_l1 = mw_le_subst_l(Nat.add(layer, 1n), 1n+layer, n_layers, L.nat_add_comm(layer, 1n), G.g_nat_lt_imp_succ_le(layer, n_layers, hl))
  +h_2l = L.nat_mul_le_mono_l(2n, 1n+layer, n_layers, h_l1)
  +eq_k1 = Equal.trans(
    Nat,
    1n+k,
    1n+1n+Nat.mul(2n, layer),
    Nat.mul(2n, 1n+layer),
    mw_cong_succ(k, 1n+Nat.mul(2n, layer), L.nat_add_comm(Nat.mul(2n, layer), 1n)),
    Equal.sym(Nat, Nat.mul(2n, 1n+layer), 1n+1n+Nat.mul(2n, layer), mw_mul_2_succ(layer))
  )
  +h_le = mw_le_subst_l(Nat.mul(2n, 1n+layer), 1n+k, Nat.mul(2n, n_layers), Equal.sym(Nat, 1n+k, Nat.mul(2n, 1n+layer), eq_k1), h_2l)
  L.nat_lt_le_trans(
    Nat.add(Nat.mul(k, ne), expert),
    Nat.mul(1n+k, ne),
    Nat.mul(Nat.mul(2n, n_layers), ne),
    h1,
    L.nat_mul_le_mono_r(1n+k, Nat.mul(2n, n_layers), ne, h_le)
  )

# promise: every valid `(layer < n_layers, expert < ne)` W12 entry lies strictly below mw_table_len
# catches: mw_table_len under-sizing the table or mw_w12_entry indexing out of bounds
law mw_w12_in_bounds:
  for +layer: Nat
  for +dl: Nat
  for +expert: Nat
  for +de: Nat
  {Nat.is_lt(mw_w12_entry(layer, Nat.add(expert, 1n+de), expert), mw_table_len(Nat.add(layer, 1n+dl), Nat.add(expert, 1n+de))) == True{} : Bool}

def mw_w12_in_bounds(layer, dl, expert, de):
  mw_w12_in_bounds_proof(layer, Nat.add(layer, 1n+dl), Nat.add(expert, 1n+de), expert, G.g_nat_lt_add_succ(layer, dl), G.g_nat_lt_add_succ(expert, de))

# promise: every valid `(layer < n_layers, expert < ne)` W3 entry lies strictly below mw_table_len
# catches: mw_table_len under-sizing the table or mw_w3_entry indexing past the table end
law mw_w3_in_bounds:
  for +layer: Nat
  for +dl: Nat
  for +expert: Nat
  for +de: Nat
  {Nat.is_lt(mw_w3_entry(layer, Nat.add(expert, 1n+de), expert), mw_table_len(Nat.add(layer, 1n+dl), Nat.add(expert, 1n+de))) == True{} : Bool}

def mw_w3_in_bounds(layer, dl, expert, de):
  mw_w3_in_bounds_proof(layer, Nat.add(layer, 1n+dl), Nat.add(expert, 1n+de), expert, G.g_nat_lt_add_succ(layer, dl), G.g_nat_lt_add_succ(expert, de))

# promise: within any layer, every W12 entry is strictly less than every W3 entry (disjoint)
# catches: W12 and W3 blocks overlapping inside a layer's indirection table slice
law mw_w12_lt_w3:
  for +layer: Nat
  for +e1: Nat
  for +de: Nat
  for +e2: Nat
  {Nat.is_lt(mw_w12_entry(layer, Nat.add(e1, 1n+de), e1), mw_w3_entry(layer, Nat.add(e1, 1n+de), e2)) == True{} : Bool}

def mw_w12_lt_w3(layer, e1, de, e2):
  +ne = Nat.add(e1, 1n+de)
  +h1 = mw_add_lt_mul_step(Nat.mul(2n, layer), ne, e1, G.g_nat_lt_add_succ(e1, de))
  +eq_k = mw_cong_mul_r(1n+Nat.mul(2n, layer), Nat.add(Nat.mul(2n, layer), 1n), ne, L.nat_add_comm(1n, Nat.mul(2n, layer)))
  +h2 = L.nat_lt_subst_r(
    Nat.add(Nat.mul(Nat.mul(2n, layer), ne), e1),
    Nat.mul(1n+Nat.mul(2n, layer), ne),
    Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne),
    eq_k,
    h1
  )
  L.nat_lt_le_trans(
    Nat.add(Nat.mul(Nat.mul(2n, layer), ne), e1),
    Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne),
    Nat.add(Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne), e2),
    h2,
    mw_le_add_r(Nat.mul(Nat.add(Nat.mul(2n, layer), 1n), ne), e2)
  )

# promise: every entry of an earlier layer `l1` (even W3) is strictly below every entry of a later layer `l1 + 1 + dl` (even W12)
# catches: adjacent layers overlapping in the shared multi-layer indirection table
law mw_layer_ranges_disjoint:
  for +l1: Nat
  for +dl: Nat
  for +e1: Nat
  for +de: Nat
  for +e2: Nat
  {Nat.is_lt(mw_w3_entry(l1, Nat.add(e1, 1n+de), e1), mw_w12_entry(Nat.add(l1, 1n+dl), Nat.add(e1, 1n+de), e2)) == True{} : Bool}

def mw_layer_ranges_disjoint(l1, dl, e1, de, e2):
  +l2 = Nat.add(l1, 1n+dl)
  +ne = Nat.add(e1, 1n+de)
  +h1 = mw_w3_in_bounds_proof(l1, l2, ne, e1, G.g_nat_lt_add_succ(l1, dl), G.g_nat_lt_add_succ(e1, de))
  L.nat_lt_le_trans(
    mw_w3_entry(l1, ne, e1),
    mw_table_len(l2, ne),
    mw_w12_entry(l2, ne, e2),
    h1,
    mw_le_add_r(Nat.mul(Nat.mul(2n, l2), ne), e2)
  )

# promise: mw_table_fits holds iff `n_layers > 0`, `ne > 0`, `mw_table_len <= max_entries`, and `mw_table_len <= skip_sentinel`
# catches: admitting empty tables, tables past the ABI cap, or tables whose last index collides with skip sentinel 0xFFFF
law mw_table_fits_iff:
  for +n_layers: Nat
  for +ne: Nat
  for +max_entries: Nat
  for +skip_sentinel: Nat
  {mw_table_fits(n_layers, ne, max_entries, skip_sentinel) == Bool.and(Nat.is_lt(0n, n_layers), Bool.and(Nat.is_lt(0n, ne), Bool.and(Nat.is_le(mw_table_len(n_layers, ne), max_entries), Nat.is_le(mw_table_len(n_layers, ne), skip_sentinel)))) : Bool}

def mw_table_fits_iff(n_layers, ne, max_entries, skip_sentinel):
  {==}

def mw_add_succ_pos(+a: Nat, +b: Nat) -> {Nat.is_lt(0n, Nat.add(a, 1n+b)) == True{} : Bool}:
  match a:
    case 0n:
      {==}
    case 1n+_:
      {==}

def mw_entries_skip_case(
  +layer: Nat,
  +nl: Nat,
  +ne: Nat,
  +expert: Nat,
  +max_entries: Nat,
  +skip_sentinel: Nat,
  +hl: {Nat.is_lt(layer, nl) == True{} : Bool},
  +he: {Nat.is_lt(expert, ne) == True{} : Bool},
  +le_max: Bool,
  h_max: {Nat.is_le(mw_table_len(nl, ne), max_entries) == le_max : Bool},
  +le_skip: Bool,
  +h_skip: {Nat.is_le(mw_table_len(nl, ne), skip_sentinel) == le_skip : Bool},
  h_nl: {Nat.is_lt(0n, nl) == True{} : Bool},
  h_ne: {Nat.is_lt(0n, ne) == True{} : Bool}
) -> {Bool.or(Bool.not(mw_table_fits(nl, ne, max_entries, skip_sentinel)), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}:
  match le_max le_skip:
    case False{} _:
      +s_nl = Equal.sym(Bool, Nat.is_lt(0n, nl), True{}, h_nl)
      +s_ne = Equal.sym(Bool, Nat.is_lt(0n, ne), True{}, h_ne)
      +s_max = Equal.sym(Bool, Nat.is_le(mw_table_len(nl, ne), max_entries), False{}, h_max)
      %s_nl : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_lt(0n, ne), Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel))))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_ne : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel)))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_max : {Bool.or(Bool.not(Bool.and(_, Nat.is_le(mw_table_len(nl, ne), skip_sentinel))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      {==}
    case True{} False{}:
      +s_nl = Equal.sym(Bool, Nat.is_lt(0n, nl), True{}, h_nl)
      +s_ne = Equal.sym(Bool, Nat.is_lt(0n, ne), True{}, h_ne)
      +s_max = Equal.sym(Bool, Nat.is_le(mw_table_len(nl, ne), max_entries), True{}, h_max)
      +s_skip = Equal.sym(Bool, Nat.is_le(mw_table_len(nl, ne), skip_sentinel), False{}, h_skip)
      %s_nl : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_lt(0n, ne), Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel))))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_ne : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel)))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_max : {Bool.or(Bool.not(Bool.and(_, Nat.is_le(mw_table_len(nl, ne), skip_sentinel))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_skip : {Bool.or(Bool.not(_), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      {==}
    case True{} True{}:
      +s_nl = Equal.sym(Bool, Nat.is_lt(0n, nl), True{}, h_nl)
      +s_ne = Equal.sym(Bool, Nat.is_lt(0n, ne), True{}, h_ne)
      +s_max = Equal.sym(Bool, Nat.is_le(mw_table_len(nl, ne), max_entries), True{}, h_max)
      +s_skip = Equal.sym(Bool, Nat.is_le(mw_table_len(nl, ne), skip_sentinel), True{}, h_skip)
      %s_nl : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_lt(0n, ne), Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel))))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_ne : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_le(mw_table_len(nl, ne), max_entries), Nat.is_le(mw_table_len(nl, ne), skip_sentinel)))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_max : {Bool.or(Bool.not(Bool.and(_, Nat.is_le(mw_table_len(nl, ne), skip_sentinel))), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      %s_skip : {Bool.or(Bool.not(_), Bool.and(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel))) == True{} : Bool}
      +h12 = L.nat_lt_le_trans(mw_w12_entry(layer, ne, expert), mw_table_len(nl, ne), skip_sentinel, mw_w12_in_bounds_proof(layer, nl, ne, expert, hl, he), h_skip)
      +h3 = L.nat_lt_le_trans(mw_w3_entry(layer, ne, expert), mw_table_len(nl, ne), skip_sentinel, mw_w3_in_bounds_proof(layer, nl, ne, expert, hl, he), h_skip)
      G.g_bool_and_tt(Nat.is_lt(mw_w12_entry(layer, ne, expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, ne, expert), skip_sentinel), h12, h3)

# promise: whenever mw_table_fits holds, every valid W12 and W3 expert index is strictly below `skip_sentinel` (never collides with NULL_DESC 0xFFFF)
# catches: admitting a 65536-entry table whose last W3 index equals skip sentinel 0xFFFF
law mw_entries_never_collide_skip:
  for +layer: Nat
  for +dl: Nat
  for +expert: Nat
  for +de: Nat
  for +max_entries: Nat
  for +skip_sentinel: Nat
  {Bool.or(Bool.not(mw_table_fits(Nat.add(layer, 1n+dl), Nat.add(expert, 1n+de), max_entries, skip_sentinel)), Bool.and(Nat.is_lt(mw_w12_entry(layer, Nat.add(expert, 1n+de), expert), skip_sentinel), Nat.is_lt(mw_w3_entry(layer, Nat.add(expert, 1n+de), expert), skip_sentinel))) == True{} : Bool}

def mw_entries_never_collide_skip(layer, dl, expert, de, max_entries, skip_sentinel):
  +nl = Nat.add(layer, 1n+dl)
  +ne = Nat.add(expert, 1n+de)
  +h_nl_pos = mw_add_succ_pos(layer, dl)
  +h_ne_pos = mw_add_succ_pos(expert, de)
  mw_entries_skip_case(layer, nl, ne, expert, max_entries, skip_sentinel, G.g_nat_lt_add_succ(layer, dl), G.g_nat_lt_add_succ(expert, de), Nat.is_le(mw_table_len(nl, ne), max_entries), {==}, Nat.is_le(mw_table_len(nl, ne), skip_sentinel), {==}, h_nl_pos, h_ne_pos)

# promise: mw_rtr_i32_len(n) covers all `n` u16 entries (`2 * len >= n`) and wastes at most 1 u16 (`2 * len <= n + 1`)
# catches: router buffer truncation on odd activation counts or over-allocation
law mw_rtr_i32_len_tight:
  for +n: Nat
  {Bool.and(Nat.is_le(n, Nat.mul(2n, mw_rtr_i32_len(n))), Nat.is_le(Nat.mul(2n, mw_rtr_i32_len(n)), Nat.add(n, 1n))) == True{} : Bool}

def mw_rtr_i32_len_tight(n):
  mw_mul2_div2_ceil_bounds(n)

# promise: control-window regions `[0, table_b)`, `[table_b, meta_off)`, and `[meta_off, span)` partition `[0, span)` contiguously without overlap
# catches: table, router, and metadata control regions overlapping or extending past the planned span
law mw_ctrl_layout_exact:
  for +tb: Nat
  for +rb: Nat
  for +mb: Nat
  {Bool.and(Nat.is_le(tb, mw_ctrl_meta_off(tb, rb)), Bool.and(Nat.is_le(Nat.add(tb, rb), mw_ctrl_meta_off(tb, rb)), Bool.and(Nat.is_le(Nat.add(mw_ctrl_meta_off(tb, rb), mb), mw_ctrl_span(tb, rb, mb)), Nat.is_le(mw_ctrl_span(tb, rb, mb), Nat.add(Nat.add(tb, rb), mb))))) == True{} : Bool}

def mw_ctrl_layout_exact(tb, rb, mb):
  G.g_bool_and_tt(
    Nat.is_le(tb, Nat.add(tb, rb)),
    Bool.and(Nat.is_le(Nat.add(tb, rb), Nat.add(tb, rb)), Bool.and(Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb)), Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb)))),
    mw_le_add_r(tb, rb),
    G.g_bool_and_tt(
      Nat.is_le(Nat.add(tb, rb), Nat.add(tb, rb)),
      Bool.and(Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb)), Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb))),
      L.nat_le_refl(Nat.add(tb, rb)),
      G.g_bool_and_tt(
        Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb)),
        Nat.is_le(Nat.add(Nat.add(tb, rb), mb), Nat.add(Nat.add(tb, rb), mb)),
        L.nat_le_refl(Nat.add(Nat.add(tb, rb), mb)),
        L.nat_le_refl(Nat.add(Nat.add(tb, rb), mb))
      )
    )
  )

# promise: mw_bf16_eligible accepts iff firmware, routed mode, slots, and table all hold while FP8, calibration, spilled slots, packed codes, and AutoRound are all off
# catches: any dropped, inverted, or bypassed precondition in the BF16 Wave MME eligibility gate
law mw_bf16_eligible_iff:
  for has_mme_fw: Bool
  for is_routed: Bool
  for is_fp8: Bool
  for is_cal: Bool
  for is_spilled: Bool
  for is_packed: Bool
  for is_ar: Bool
  for slots_ok: Bool
  for table_ok: Bool
  {mw_bf16_eligible(has_mme_fw, is_routed, is_fp8, is_cal, is_spilled, is_packed, is_ar, slots_ok, table_ok) == Bool.and(Bool.and(has_mme_fw, is_routed), Bool.and(Bool.and(Bool.not(is_fp8), Bool.not(is_cal)), Bool.and(Bool.and(Bool.not(is_spilled), Bool.not(is_packed)), Bool.and(Bool.not(is_ar), Bool.and(slots_ok, table_ok))))) : Bool}

def mw_bf16_eligible_iff(has_mme_fw, is_routed, is_fp8, is_cal, is_spilled, is_packed, is_ar, slots_ok, table_ok):
  match has_mme_fw is_routed is_fp8 is_cal is_spilled is_packed is_ar slots_ok table_ok:
    case True{} True{} False{} False{} False{} False{} False{} True{} True{}: {==}
    case True{} True{} False{} False{} False{} False{} False{} True{} False{}: {==}
    case True{} True{} False{} False{} False{} False{} False{} False{} _: {==}
    case True{} True{} False{} False{} False{} False{} True{} _ _: {==}
    case True{} True{} False{} False{} False{} True{} _ _ _: {==}
    case True{} True{} False{} False{} True{} _ _ _ _: {==}
    case True{} True{} False{} True{} _ _ _ _ _: {==}
    case True{} True{} True{} _ _ _ _ _ _: {==}
    case True{} False{} _ _ _ _ _ _ _: {==}
    case False{} _ _ _ _ _ _ _ _: {==}

# promise: starting an arm mutation immediately disables any cached fast-path and requires a hardware disarm
# catches: retaining a stale Armed cache entry or Disarmed state across a mid-arm H2D or firmware error
law mw_arm_begin_invalidates:
  for s: MwArmState
  for km: Bool
  {Bool.and(Bool.not(mw_fast_path_ok(mw_arm_begin(s), km)), mw_disarm_needs_hw(mw_arm_begin(s))) == True{} : Bool}

def mw_arm_begin_invalidates(s, km):
  match s:
    case MwDisarmed{}: {==}
    case MwArmed{}: {==}
    case MwUncertain{}: {==}

# promise: a failed arm leaves fast-paths disabled and forces subsequent disarms to restore hardware passthrough
# catches: treating a failed arm/rollback as Disarmed or keeping the prior recipe's fast-path active
law mw_arm_failed_stays_uncertain:
  for s: MwArmState
  for km: Bool
  {Bool.and(Bool.not(mw_fast_path_ok(mw_arm_finish(s, False{}), km)), mw_disarm_needs_hw(mw_arm_finish(s, False{}))) == True{} : Bool}

def mw_arm_failed_stays_uncertain(s, km):
  match s:
    case MwDisarmed{}: {==}
    case MwArmed{}: {==}
    case MwUncertain{}: {==}

# promise: a confirmed arm after mw_arm_begin enables cached fast-path iff the recipe key matches
# catches: confirmed arm denying matching fast-paths or admitting mismatched recipe keys
law mw_arm_confirmed_admits_matching_key:
  for s: MwArmState
  for km: Bool
  {mw_fast_path_ok(mw_arm_finish(mw_arm_begin(s), True{}), km) == km : Bool}

def mw_arm_confirmed_admits_matching_key(s, km):
  match s km:
    case MwDisarmed{} True{}: {==}
    case MwDisarmed{} False{}: {==}
    case MwArmed{} True{}: {==}
    case MwArmed{} False{}: {==}
    case MwUncertain{} True{}: {==}
    case MwUncertain{} False{}: {==}

# promise: a confirmed arm after mw_arm_begin requires hardware passthrough restore on disarm
# catches: confirmed arm allowing disarm to skip set_passthrough
law mw_arm_confirmed_needs_disarm:
  for s: MwArmState
  {mw_disarm_needs_hw(mw_arm_finish(mw_arm_begin(s), True{})) == True{} : Bool}

def mw_arm_confirmed_needs_disarm(s):
  match s:
    case MwDisarmed{}: {==}
    case MwArmed{}: {==}
    case MwUncertain{}: {==}

# promise: a confirmed disarm clears hardware restore need and blocks cached armed fast-paths
# catches: leaving armed fast-path active or hardware disarm flag set after confirmed passthrough restore
law mw_disarm_confirmed_clears_all:
  for s: MwArmState
  for km: Bool
  {Bool.and(Bool.not(mw_disarm_needs_hw(mw_disarm_finish(s, True{}))), Bool.not(mw_fast_path_ok(mw_disarm_finish(s, True{}), km))) == True{} : Bool}

def mw_disarm_confirmed_clears_all(s, km):
  match s:
    case MwDisarmed{}: {==}
    case MwArmed{}: {==}
    case MwUncertain{}: {==}

# promise: a failed disarm keeps hardware restore required and blocks cached armed fast-paths
# catches: clearing hardware disarm requirement after a failed set_passthrough call
law mw_disarm_failed_requires_retry:
  for s: MwArmState
  for km: Bool
  {Bool.and(mw_disarm_needs_hw(mw_disarm_finish(s, False{})), Bool.not(mw_fast_path_ok(mw_disarm_finish(s, False{}), km))) == True{} : Bool}

def mw_disarm_failed_requires_retry(s, km):
  match s:
    case MwDisarmed{}: {==}
    case MwArmed{}: {==}
    case MwUncertain{}: {==}

# ── FP8 Wave MME shape/eligibility & element-stride sizing (PR 3) ──────────

# Element width in bytes for Wave MME expert weights & inputs (`1` for FP8, `2` for BF16).
def mw_elem_bytes(is_fp8: Bool) -> Nat:
  match is_fp8:
    case True{}: 1n
    case False{}: 2n

# Byte stride of one expert matrix or per-slot activation slab `{d0, d1}` in HBM for the chosen precision.
def mw_expert_bytes(d0: Nat, d1: Nat, is_fp8: Bool) -> Nat:
  Nat.mul(mw_elem_bytes(is_fp8), Nat.mul(d0, d1))

# Byte stride of one wave of FP8 F32 activation scales `{1, c, wave_slots}` (4 bytes per F32 scale).
def mw_scale_wave_bytes(wave_slots: Nat, c: Nat) -> Nat:
  Nat.mul(4n, Nat.mul(wave_slots, c))

# Total per-layer F32 scale bytes for FP8 routed experts:
#   EW12_scale (2*ef*ne) + EW3_scale (h*ne) + optional EW_int_sa (ne when include_int_sa is True), x 4 bytes.
# rusty-bends: total
def mw_fp8_expert_scale_bytes(+h: Nat, +ef: Nat, +ne: Nat, include_int_sa: Bool) -> Nat:
  match include_int_sa:
    case True{}:
      Nat.mul(4n, Nat.mul(Nat.add(Nat.add(Nat.mul(2n, ef), h), 1n), ne))
    case False{}:
      Nat.mul(4n, Nat.mul(Nat.add(Nat.mul(2n, ef), h), ne))

# Whether `(h, ef, k)` satisfies the FP8 Wave MME TPC kernel VLM/SLM capacity and vector alignment
# bounds: `align > 0`, `0 < h <= h_cap`, `h % align == 0`, `0 < ef <= ef_cap`, `ef % align == 0`,
# and `0 < k <= k_cap`.
def mw_fp8_shape_ok(+h: Nat, +ef: Nat, +k: Nat, +h_cap: Nat, +ef_cap: Nat, +align: Nat, +k_cap: Nat) -> Bool:
  match align:
    case 0n:
      False{}
    case 1n+ap:
      Bool.and(
        Nat.is_lt(0n, h),
        Bool.and(
          Nat.is_le(h, h_cap),
          Bool.and(
            Nat.is_eq(Nat.mod(h, 1n+ap), 0n),
            Bool.and(
              Nat.is_lt(0n, ef),
              Bool.and(
                Nat.is_le(ef, ef_cap),
                Bool.and(
                  Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
                  Bool.and(Nat.is_lt(0n, k), Nat.is_le(k, k_cap))
                )
              )
            )
          )
        )
      )

# Safety eligibility predicate for FP8 Wave MME routed-MoE lowering.
# `cal_pass` is True only during `--fp8-calibrate` BF16 activation-scale collection (never during FP8 inference).
def mw_fp8_eligible(
  has_mme_fw: Bool,
  is_routed: Bool,
  is_fp8: Bool,
  cal_pass: Bool,
  is_spilled: Bool,
  is_packed: Bool,
  is_ar: Bool,
  shape_ok: Bool,
  slots_ok: Bool,
  table_ok: Bool
) -> Bool:
  Bool.and(
    has_mme_fw,
    Bool.and(
      is_routed,
      Bool.and(
        is_fp8,
        Bool.and(
          Bool.not(cal_pass),
          Bool.and(
            Bool.not(is_spilled),
            Bool.and(
              Bool.not(is_packed),
              Bool.and(
                Bool.not(is_ar),
                Bool.and(shape_ok, Bool.and(slots_ok, table_ok))
              )
            )
          )
        )
      )
    )
  )

# promise: an FP8 expert matrix occupies exactly d0 * d1 bytes in HBM
# catches: indexing FP8 expert HBM offsets with BF16 2-byte stride or wrong product
law mw_expert_bytes_fp8_exact:
  for d0: Nat
  for d1: Nat
  {mw_expert_bytes(d0, d1, True{}) == Nat.mul(d0, d1) : Nat}

def mw_expert_bytes_fp8_exact(d0, d1):
  L.nat_add_zero_r(Nat.mul(d0, d1))

# promise: a BF16 expert matrix occupies exactly twice the bytes of the same FP8 expert matrix
# catches: mis-scaling BF16 vs FP8 expert table strides in MmeWaveRuntime
law mw_expert_bytes_bf16_double_fp8:
  for d0: Nat
  for d1: Nat
  {mw_expert_bytes(d0, d1, False{}) == Nat.mul(2n, mw_expert_bytes(d0, d1, True{})) : Nat}

def mw_expert_bytes_bf16_double_fp8(d0, d1):
  +p = Nat.mul(d0, d1)
  e1 = Equal.sym(Nat, Nat.add(p, 0n), p, L.nat_add_zero_r(p))
  %e1 : {Nat.mul(2n, p) == Nat.mul(2n, _) : Nat}
  {==}

# promise: one FP8 F32 activation-scale wave occupies exactly twice the bytes of a BF16 slab of the same shape (4 bytes per scale)
# catches: wrong scale element width or dropped wave_slots/c factor in FP8 scale wave stride
law mw_scale_wave_bytes_exact:
  for ws: Nat
  for c: Nat
  {mw_scale_wave_bytes(ws, c) == Nat.mul(2n, mw_expert_bytes(ws, c, False{})) : Nat}

def mw_scale_wave_bytes_exact(ws, c):
  L.nat_mul_assoc(2n, 2n, Nat.mul(ws, c))

# promise: without EW_int_sa, FP8 routed expert scales occupy exactly 4 * (2*ef*ne) + 4 * (h*ne) bytes
# catches: mis-sizing EW12_scale + EW3_scale or retaining EW_int_sa bytes when Wave MME omits EW_int_sa
law mw_fp8_scale_bytes_wave_exact:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {mw_fp8_expert_scale_bytes(h, ef, ne, False{}) == Nat.add(Nat.mul(4n, Nat.mul(Nat.mul(2n, ef), ne)), Nat.mul(4n, Nat.mul(h, ne))) : Nat}

def mw_fp8_scale_bytes_wave_exact(h, ef, ne):
  +e1 = L.nat_mul_add_dist_r(Nat.mul(2n, ef), h, ne)
  +e2 = L.nat_mul_add_dist_l(4n, Nat.mul(Nat.mul(2n, ef), ne), Nat.mul(h, ne))
  Equal.trans(
    Nat,
    Nat.mul(4n, Nat.mul(Nat.add(Nat.mul(2n, ef), h), ne)),
    Nat.mul(4n, Nat.add(Nat.mul(Nat.mul(2n, ef), ne), Nat.mul(h, ne))),
    Nat.add(Nat.mul(4n, Nat.mul(Nat.mul(2n, ef), ne)), Nat.mul(4n, Nat.mul(h, ne))),
    mw_cong_mul_l(4n, Nat.mul(Nat.add(Nat.mul(2n, ef), h), ne), Nat.add(Nat.mul(Nat.mul(2n, ef), ne), Nat.mul(h, ne)), e1),
    e2
  )

# promise: including EW_int_sa adds exactly 4 * ne bytes to the FP8 routed expert scale extent
# catches: wrong EW_int_sa per-expert scale count or byte width in the FP8 scale extent check
law mw_fp8_scale_bytes_int_sa_delta:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {mw_fp8_expert_scale_bytes(h, ef, ne, True{}) == Nat.add(mw_fp8_expert_scale_bytes(h, ef, ne, False{}), Nat.mul(4n, ne)) : Nat}

def mw_fp8_scale_bytes_int_sa_delta(h, ef, ne):
  +s = Nat.add(Nat.mul(2n, ef), h)
  +e1 = L.nat_mul_add_dist_r(s, 1n, ne)
  +e2 = mw_cong_add_l(Nat.mul(s, ne), Nat.mul(1n, ne), ne, L.nat_add_zero_r(ne))
  +e12 = Equal.trans(Nat, Nat.mul(Nat.add(s, 1n), ne), Nat.add(Nat.mul(s, ne), Nat.mul(1n, ne)), Nat.add(Nat.mul(s, ne), ne), e1, e2)
  Equal.trans(
    Nat,
    Nat.mul(4n, Nat.mul(Nat.add(s, 1n), ne)),
    Nat.mul(4n, Nat.add(Nat.mul(s, ne), ne)),
    Nat.add(Nat.mul(4n, Nat.mul(s, ne)), Nat.mul(4n, ne)),
    mw_cong_mul_l(4n, Nat.mul(Nat.add(s, 1n), ne), Nat.add(Nat.mul(s, ne), ne), e12),
    L.nat_mul_add_dist_l(4n, Nat.mul(s, ne), ne)
  )

# promise: whenever mw_fp8_shape_ok accepts, h, ef, and k are strictly positive and within their kernel VLM/SLM caps
# catches: admitting zero dimensions or rows wider than XV/S12G/HV/PK local memory in FP8 Wave kernels
law mw_fp8_shape_bounds:
  for +h: Nat
  for +ef: Nat
  for +k: Nat
  for +hc: Nat
  for +ec: Nat
  for +al: Nat
  for +kc: Nat
  {Bool.or(Bool.not(mw_fp8_shape_ok(h, ef, k, hc, ec, al, kc)), Bool.and(Nat.is_lt(0n, h), Bool.and(Nat.is_le(h, hc), Bool.and(Nat.is_lt(0n, ef), Bool.and(Nat.is_le(ef, ec), Bool.and(Nat.is_lt(0n, k), Nat.is_le(k, kc))))))) == True{} : Bool}

def mw_fp8_shape_bounds(h, ef, k, hc, ec, al, kc):
  match al:
    case 0n:
      {==}
    case 1n+ap:
      +t0 = Bool.and(Nat.is_lt(0n, k), Nat.is_le(k, kc))
      +t1 = Bool.and(Nat.is_eq(Nat.mod(ef, 1n+ap), 0n), t0)
      +t2 = Bool.and(Nat.is_le(ef, ec), t1)
      +t3 = Bool.and(Nat.is_lt(0n, ef), t2)
      +t4 = Bool.and(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3)
      +t5 = Bool.and(Nat.is_le(h, hc), t4)
      +body = Bool.and(Nat.is_lt(0n, h), t5)
      +h_hp = G.g_and_imp_l(Nat.is_lt(0n, h), t5)
      +h_hc = G.g_and_imp_r(Nat.is_lt(0n, h), t5, Nat.is_le(h, hc), G.g_and_imp_l(Nat.is_le(h, hc), t4))
      +h_ep = G.g_and_imp_r(Nat.is_lt(0n, h), t5, Nat.is_lt(0n, ef),
              G.g_and_imp_r(Nat.is_le(h, hc), t4, Nat.is_lt(0n, ef),
              G.g_and_imp_r(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3, Nat.is_lt(0n, ef),
              G.g_and_imp_l(Nat.is_lt(0n, ef), t2))))
      +h_ec = G.g_and_imp_r(Nat.is_lt(0n, h), t5, Nat.is_le(ef, ec),
              G.g_and_imp_r(Nat.is_le(h, hc), t4, Nat.is_le(ef, ec),
              G.g_and_imp_r(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3, Nat.is_le(ef, ec),
              G.g_and_imp_r(Nat.is_lt(0n, ef), t2, Nat.is_le(ef, ec),
              G.g_and_imp_l(Nat.is_le(ef, ec), t1)))))
      +h_k = G.g_and_imp_r(Nat.is_lt(0n, h), t5, t0,
              G.g_and_imp_r(Nat.is_le(h, hc), t4, t0,
              G.g_and_imp_r(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3, t0,
              G.g_and_imp_r(Nat.is_lt(0n, ef), t2, t0,
              G.g_and_imp_r(Nat.is_le(ef, ec), t1, t0,
              G.g_and_imp_r(Nat.is_eq(Nat.mod(ef, 1n+ap), 0n), t0, t0, G.g_imp_refl(t0)))))))
      +g1 = G.g_imp_both(body, Nat.is_le(ef, ec), t0, h_ec, h_k)
      +g2 = G.g_imp_both(body, Nat.is_lt(0n, ef), Bool.and(Nat.is_le(ef, ec), t0), h_ep, g1)
      +g3 = G.g_imp_both(body, Nat.is_le(h, hc), Bool.and(Nat.is_lt(0n, ef), Bool.and(Nat.is_le(ef, ec), t0)), h_hc, g2)
      G.g_imp_both(body, Nat.is_lt(0n, h), Bool.and(Nat.is_le(h, hc), Bool.and(Nat.is_lt(0n, ef), Bool.and(Nat.is_le(ef, ec), t0))), h_hp, g3)

# promise: whenever mw_fp8_shape_ok accepts, align is positive and divides both h and ef evenly
# catches: admitting align == 0 or unaligned h/ef dimensions that break 256-element FP8 vector stores
law mw_fp8_shape_aligned:
  for +h: Nat
  for +ef: Nat
  for +k: Nat
  for +hc: Nat
  for +ec: Nat
  for +al: Nat
  for +kc: Nat
  {Bool.or(Bool.not(mw_fp8_shape_ok(h, ef, k, hc, ec, al, kc)), Bool.and(Nat.is_lt(0n, al), Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), Nat.is_eq(Nat.mod(ef, al), 0n)))) == True{} : Bool}

def mw_fp8_shape_aligned(h, ef, k, hc, ec, al, kc):
  match al:
    case 0n:
      {==}
    case 1n+ap:
      +t0 = Bool.and(Nat.is_lt(0n, k), Nat.is_le(k, kc))
      +t1 = Bool.and(Nat.is_eq(Nat.mod(ef, 1n+ap), 0n), t0)
      +t2 = Bool.and(Nat.is_le(ef, ec), t1)
      +t3 = Bool.and(Nat.is_lt(0n, ef), t2)
      +t4 = Bool.and(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3)
      +t5 = Bool.and(Nat.is_le(h, hc), t4)
      +body = Bool.and(Nat.is_lt(0n, h), t5)
      +h_mh = G.g_and_imp_r(Nat.is_lt(0n, h), t5, Nat.is_eq(Nat.mod(h, 1n+ap), 0n),
              G.g_and_imp_r(Nat.is_le(h, hc), t4, Nat.is_eq(Nat.mod(h, 1n+ap), 0n),
              G.g_and_imp_l(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3)))
      +h_me = G.g_and_imp_r(Nat.is_lt(0n, h), t5, Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
              G.g_and_imp_r(Nat.is_le(h, hc), t4, Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
              G.g_and_imp_r(Nat.is_eq(Nat.mod(h, 1n+ap), 0n), t3, Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
              G.g_and_imp_r(Nat.is_lt(0n, ef), t2, Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
              G.g_and_imp_r(Nat.is_le(ef, ec), t1, Nat.is_eq(Nat.mod(ef, 1n+ap), 0n),
              G.g_and_imp_l(Nat.is_eq(Nat.mod(ef, 1n+ap), 0n), t0))))))
      G.g_imp_both(body, Nat.is_eq(Nat.mod(h, 1n+ap), 0n), Nat.is_eq(Nat.mod(ef, 1n+ap), 0n), h_mh, h_me)

# promise: mw_fp8_shape_ok accepts any positive aligned shape (1+ap, 1+ap, 1) within caps (1+ap, 1+ap, 1+kp)
# catches: overly strict or constant-False shape admission in mw_fp8_shape_ok
law mw_fp8_shape_accepts_aligned:
  for +ap: Nat
  for +kp: Nat
  {mw_fp8_shape_ok(1n+ap, 1n+ap, 1n, 1n+ap, 1n+ap, 1n+ap, 1n+kp) == True{} : Bool}

def mw_fp8_shape_accepts_aligned(ap, kp):
  %Equal.sym(Bool, Nat.is_le(1n+ap, 1n+ap), True{}, L.nat_le_refl(1n+ap)) : {Bool.and(_, Bool.and(Nat.is_eq(Nat.mod(1n+ap, 1n+ap), 0n), Bool.and(_, Bool.and(Nat.is_eq(Nat.mod(1n+ap, 1n+ap), 0n), Nat.is_le(0n, kp))))) == True{} : Bool}
  %Equal.sym(Nat, Nat.mod(1n+ap, 1n+ap), 0n, G.g_mod_self(ap)) : {Bool.and(Nat.is_eq(_, 0n), Bool.and(Nat.is_eq(_, 0n), Nat.is_le(0n, kp))) == True{} : Bool}
  L.nat_le_zero(kp)

# promise: whenever FP8 Wave MME activates, MME firmware is present, experts are routed, and weights are FP8
# catches: enabling FP8 Wave MME without MME firmware, on dense MoE, or on BF16 weights
law mw_fp8_requires_fw_routed_fp8:
  for +fw: Bool
  for +rt: Bool
  for +fp8: Bool
  for +cal: Bool
  for +sp: Bool
  for +pk: Bool
  for +ar: Bool
  for +sh: Bool
  for +sl: Bool
  for +tb: Bool
  {Bool.or(Bool.not(mw_fp8_eligible(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb)), Bool.and(fw, Bool.and(rt, fp8))) == True{} : Bool}

def mw_fp8_requires_fw_routed_fp8(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb):
  match fw rt fp8:
    case True{} True{} True{}:
      G.g_bool_or_true_r(Bool.not(mw_fp8_eligible(True{}, True{}, True{}, cal, sp, pk, ar, sh, sl, tb)))
    case True{} True{} False{}: {==}
    case True{} False{} _: {==}
    case False{} _ _: {==}

# promise: FP8 Wave MME never activates on spilled, packed, or AutoRound expert layouts
# catches: running FP8 Wave MME on non-resident or non-FP8-E4M3 expert weight layouts
law mw_fp8_refuses_incompatible_layout:
  for +fw: Bool
  for +rt: Bool
  for +fp8: Bool
  for +cal: Bool
  for +sp: Bool
  for +pk: Bool
  for +ar: Bool
  for +sh: Bool
  for +sl: Bool
  for +tb: Bool
  {Bool.or(Bool.not(mw_fp8_eligible(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb)), Bool.and(Bool.not(sp), Bool.and(Bool.not(pk), Bool.not(ar)))) == True{} : Bool}

def mw_fp8_refuses_incompatible_layout(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb):
  match fw rt fp8 cal sp pk ar:
    case True{} True{} True{} False{} False{} False{} False{}:
      G.g_bool_or_true_r(Bool.not(Bool.and(sh, Bool.and(sl, tb))))
    case True{} True{} True{} False{} False{} False{} True{}: {==}
    case True{} True{} True{} False{} False{} True{} _: {==}
    case True{} True{} True{} False{} True{} _ _: {==}
    case True{} True{} True{} True{} _ _ _: {==}
    case True{} True{} False{} _ _ _ _: {==}
    case True{} False{} _ _ _ _ _: {==}
    case False{} _ _ _ _ _ _: {==}

# promise: whenever FP8 Wave MME activates, kernel shape, wave slot capacity, and indirection table bounds all hold
# catches: bypassing shape, slot-packing, or indirection-table checks in FP8 Wave MME eligibility
law mw_fp8_requires_shape_slots_table:
  for +fw: Bool
  for +rt: Bool
  for +fp8: Bool
  for +cal: Bool
  for +sp: Bool
  for +pk: Bool
  for +ar: Bool
  for +sh: Bool
  for +sl: Bool
  for +tb: Bool
  {Bool.or(Bool.not(mw_fp8_eligible(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb)), Bool.and(sh, Bool.and(sl, tb))) == True{} : Bool}

def mw_fp8_requires_shape_slots_table(fw, rt, fp8, cal, sp, pk, ar, sh, sl, tb):
  match fw rt fp8 cal sp pk ar sh sl tb:
    case True{} True{} True{} False{} False{} False{} False{} True{} True{} True{}: {==}
    case True{} True{} True{} False{} False{} False{} False{} True{} True{} False{}: {==}
    case True{} True{} True{} False{} False{} False{} False{} True{} False{} _: {==}
    case True{} True{} True{} False{} False{} False{} False{} False{} _ _: {==}
    case True{} True{} True{} False{} False{} False{} True{} _ _ _: {==}
    case True{} True{} True{} False{} False{} True{} _ _ _ _: {==}
    case True{} True{} True{} False{} True{} _ _ _ _ _: {==}
    case True{} True{} True{} True{} _ _ _ _ _ _: {==}
    case True{} True{} False{} _ _ _ _ _ _ _: {==}
    case True{} False{} _ _ _ _ _ _ _ _: {==}
    case False{} _ _ _ _ _ _ _ _ _: {==}

# promise: a `--fp8-calibrate` BF16 activation-scale collection pass never activates FP8 Wave MME
# catches: running FP8 Wave MME during BF16 activation calibration instead of collecting BF16 amax
law mw_fp8_refuses_cal_pass:
  for fw: Bool
  for rt: Bool
  for fp8: Bool
  for sp: Bool
  for pk: Bool
  for ar: Bool
  for sh: Bool
  for sl: Bool
  for tb: Bool
  {mw_fp8_eligible(fw, rt, fp8, True{}, sp, pk, ar, sh, sl, tb) == False{} : Bool}

def mw_fp8_refuses_cal_pass(fw, rt, fp8, sp, pk, ar, sh, sl, tb):
  match fw rt fp8:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} _: {==}
    case False{} _ _: {==}

# promise: a resident non-calibrating FP8 routed model with MME firmware and valid shape/slots/table is accepted
# catches: constant-False or over-constrained refusal in mw_fp8_eligible
law mw_fp8_accepts_valid:
  {mw_fp8_eligible(True{}, True{}, True{}, False{}, False{}, False{}, False{}, True{}, True{}, True{}) == True{} : Bool}

def mw_fp8_accepts_valid():
  {==}
