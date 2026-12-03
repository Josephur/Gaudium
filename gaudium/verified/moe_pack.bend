# The packed expert tier of a mixture-of-experts model (`engine::moe_pack`): which trunk layers hold their
# routed experts as the checkpoint's FP8 codes and block scales instead of BF16 matrices when the operator
# caps the HBM of the routed expert tensors. A packed layer keeps every expert on the card; a pass expands
# the experts it routes to into BF16 scratch matrices before it runs them.
#
# A plan is MpPlain (no layer packed), MpPacked{layers} (the last `layers` trunk layers) or MpRefused (not
# even every layer packed fits the cap). Sizes come from the checkpoint and the operator's flags, so the
# functions that multiply them are `# rusty-bends: total` (None on u64 overflow).
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

type MpPlan is Data:
  MpPlain{}
  MpPacked{layers: Nat}
  MpRefused{}

# ============================================================================
# 1. Sizes of a plan
# ============================================================================

def mp_layers(+p: MpPlan) -> Nat:
  match p:
    case MpPlain{}:
      0n
    case MpPacked{+lp}:
      lp
    case MpRefused{}:
      0n

def mp_is_refused(+p: MpPlan) -> Bool:
  match p:
    case MpPlain{}:
      False{}
    case MpPacked{+lp}:
      False{}
    case MpRefused{}:
      True{}

# Experts the staging tensors hold (BF16): one layer's, for the prefill of packed layers.
def mp_stage_count(+lp: Nat, +ne: Nat) -> Nat:
  match lp:
    case 0n:
      0n
    case 1n+lq:
      ne

# Bytes of the routed expert tensors on the card with the experts of `lp` of `n` layers packed: `ne` experts
# per layer of `eb` bytes in BF16 and `pb` bytes packed, staging included.
# rusty-bends: total
def mp_bytes(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +lp: Nat) -> Nat:
  Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, lp), ne), eb), Nat.mul(Nat.mul(lp, ne), pb)), Nat.mul(mp_stage_count(lp, ne), eb))

# rusty-bends: total
def mp_fits(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, +lp: Nat) -> Bool:
  Nat.is_le(mp_bytes(n, ne, eb, pb, lp), budget)

# Whether trunk layer `l` of `n` is packed: the packed layers are the last ones.
def mp_layer_packed(+p: MpPlan, +l: Nat, +n: Nat) -> Bool:
  match p:
    case MpPlain{}:
      False{}
    case MpPacked{+lp}:
      Nat.is_le(Nat.sub(n, lp), l)
    case MpRefused{}:
      False{}

# ============================================================================
# 2. The plan
# ============================================================================

def mp_step(fits: Bool, +below: Nat, +here: Nat) -> Nat:
  match fits:
    case True{}:
      below
    case False{}:
      here

# Packed layers of the layout: going down from `lp` (which fits) while one layer fewer still fits.
# rusty-bends: total
def mp_down(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, +lp: Nat) -> Nat:
  match lp:
    case 0n:
      0n
    case 1n+lq:
      mp_step(mp_fits(n, ne, eb, pb, budget, lq), mp_down(n, ne, eb, pb, budget, lq), 1n+lq)

def mp_make(+lp: Nat) -> MpPlan:
  match lp:
    case 0n:
      MpPlain{}
    case 1n+lq:
      MpPacked{1n+lq}

def mp_pick(+plain: Bool, +packed: Bool, +lp: Nat) -> MpPlan:
  match plain:
    case True{}:
      MpPlain{}
    case False{}:
      match packed:
        case True{}:
          mp_make(lp)
        case False{}:
          MpRefused{}

# The plan for `n` trunk layers of `ne` experts of `eb` bytes in BF16 and `pb` bytes packed under an HBM cap
# of `budget` bytes.
# rusty-bends: total
def mp_plan(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat) -> MpPlan:
  mp_pick(mp_fits(n, ne, eb, pb, budget, 0n), mp_fits(n, ne, eb, pb, budget, n), mp_down(n, ne, eb, pb, budget, n))

# ============================================================================
# 3. One pass over a packed layer
# ============================================================================

# Entries of the expanded matrices of a pass of `t` rows that route to `k` experts each: one per assignment
# (an expert named twice leaves the later entry unused).
# rusty-bends: total
def mp_entries(+k: Nat, +t: Nat) -> Nat:
  Nat.mul(k, t)

# A pass is admitted when its assignments fit the numbering kernel's table of `cap` entries.
# rusty-bends: total
def mp_pass_ok(+k: Nat, +t: Nat, +cap: Nat) -> Bool:
  Nat.is_le(mp_entries(k, t), cap)

# Scale blocks of 128 weights along a matrix side, and whether the side is whole blocks.
def mp_blocks(+d: Nat) -> Nat:
  Nat.div(d, 128n)

def mp_whole(+d: Nat) -> Bool:
  Nat.is_eq(Nat.mul(mp_blocks(d), 128n), d)

# The matrix widths the expansion kernel takes: whole blocks, `few` of them or a multiple of `step` (the block
# counts its loops are unrolled for), and at most the kernel's `cap` (it keeps one scale vector per block of a row).
def mp_cols_ok(+d: Nat, +cap: Nat, +few: Nat, +step: Nat) -> Bool:
  Bool.and(Bool.and(mp_whole(d), Nat.is_le(mp_blocks(d), cap)), Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n)))

# The packed slots (a cap below the all-packed layout: every layer packed, some with only a share of their
# experts' codes on the card): what they keep beside the codes, one layer's experts in BF16 for the prefill and
# the scales of every expert (`sc` bytes each), whether the cap holds it, and the cap the codes then have.
# rusty-bends: total
def mp_reserve(+n: Nat, +ne: Nat, +eb: Nat, +sc: Nat) -> Nat:
  Nat.add(Nat.mul(ne, eb), Nat.mul(Nat.mul(n, ne), sc))

def mp_reserve_ok(+budget: Nat, +reserve: Nat) -> Bool:
  Nat.is_le(reserve, budget)

def mp_code_budget(+budget: Nat, +reserve: Nat) -> Nat:
  Nat.sub(budget, reserve)

# Bytes of one expert's matrix `{d0, d1}`: in BF16, and packed as one code per weight and one BF16 scale per
# block of 128 x 128 (the tensors the graphs declare, per expert).
# rusty-bends: total
def mp_mat_bf16(+d0: Nat, +d1: Nat) -> Nat:
  Nat.mul(2n, Nat.mul(d0, d1))

# rusty-bends: total
def mp_mat_codes(+d0: Nat, +d1: Nat) -> Nat:
  Nat.mul(d0, d1)

# rusty-bends: total
def mp_mat_scales(+d0: Nat, +d1: Nat) -> Nat:
  Nat.mul(2n, Nat.mul(mp_blocks(d0), mp_blocks(d1)))

# An expert of `h` model channels and `f` expert channels is two matrices: the gate and up rows `{h, 2 f}` and
# the down rows `{f, h}`.
# rusty-bends: total
def mp_expert_bf16(+h: Nat, +f: Nat) -> Nat:
  Nat.add(mp_mat_bf16(h, Nat.mul(2n, f)), mp_mat_bf16(f, h))

# rusty-bends: total
def mp_expert_codes(+h: Nat, +f: Nat) -> Nat:
  Nat.add(mp_mat_codes(h, Nat.mul(2n, f)), mp_mat_codes(f, h))

# rusty-bends: total
def mp_expert_scales(+h: Nat, +f: Nat) -> Nat:
  Nat.add(mp_mat_scales(h, Nat.mul(2n, f)), mp_mat_scales(f, h))

# rusty-bends: total
def mp_expert_packed(+h: Nat, +f: Nat) -> Nat:
  Nat.add(mp_expert_codes(h, f), mp_expert_scales(h, f))

# ============================================================================
# 4. Proof helpers
# ============================================================================

def mp_bit(b: Bool) -> Nat:
  match b:
    case True{}:
      1n
    case False{}:
      0n

# Packed layers among the first `k`, counted layer by layer (what the load's layers add up to).
def mp_counted(+p: MpPlan, +n: Nat, +k: Nat) -> Nat:
  match k:
    case 0n:
      0n
    case 1n+kq:
      Nat.add(mp_bit(mp_layer_packed(p, kq, n)), mp_counted(p, n, kq))

def mp_sub_zero_l(m: Nat) -> {Nat.sub(0n, m) == 0n : Nat}:
  match m:
    case 0n:
      {==}
    case 1n+_:
      {==}

def mp_bit_sub(m: Nat, k: Nat) -> {Nat.add(mp_bit(Nat.is_le(m, k)), Nat.sub(k, m)) == Nat.sub(1n+k, m) : Nat}:
  match m k:
    case 0n 0n:
      {==}
    case 0n 1n+kp:
      {==}
    case 1n+mp 0n:
      Equal.sym(Nat, Nat.sub(0n, mp), 0n, mp_sub_zero_l(mp))
    case 1n+mp 1n+kp:
      mp_bit_sub(mp, kp)

def mp_counted_plain(+n: Nat, k: Nat) -> {mp_counted(MpPlain{}, n, k) == 0n : Nat}:
  match k:
    case 0n:
      {==}
    case 1n+kq:
      mp_counted_plain(n, kq)

def mp_counted_packed(+lp: Nat, +n: Nat, k: Nat) -> {mp_counted(MpPacked{lp}, n, k) == Nat.sub(k, Nat.sub(n, lp)) : Nat}:
  match k:
    case 0n:
      Equal.sym(Nat, Nat.sub(0n, Nat.sub(n, lp)), 0n, mp_sub_zero_l(Nat.sub(n, lp)))
    case 1n+kp:
      +kq = {kp : Nat}
      %Equal.sym(Nat, mp_counted(MpPacked{lp}, n, kq), Nat.sub(kq, Nat.sub(n, lp)), mp_counted_packed(lp, n, kq)) : {Nat.add(mp_bit(Nat.is_le(Nat.sub(n, lp), kq)), _) == Nat.sub(1n+kq, Nat.sub(n, lp)) : Nat}
      mp_bit_sub(Nat.sub(n, lp), kq)

def mp_sub_sub(+n: Nat, +lp: Nat, h: {Nat.is_le(lp, n) == True{} : Bool}) -> {Nat.sub(n, Nat.sub(n, lp)) == lp : Nat}:
  %L.nat_sub_add_cancel(n, lp, h) : {Nat.sub(_, Nat.sub(n, lp)) == lp : Nat}
  L.nat_add_sub_cancel_l(Nat.sub(n, lp), lp)

# Layout of `c` packed layers out of `n` (staging of a plan of `lp`).
def mp_lay(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +c: Nat, +st: Nat) -> Nat:
  Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, c), ne), eb), Nat.mul(Nat.mul(c, ne), pb)), Nat.mul(st, eb))

def mp_not_false(b: Bool, h: {Bool.not(b) == False{} : Bool}) -> {b == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      L.bool_absurd_tf({False{} == True{} : Bool}, h)

# The search keeps "fits": a step down is taken only onto a layout that fits.
def mp_down_go(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, +below: Nat, +here: Nat, f: Bool, hb: {Bool.and(f, Bool.not(mp_fits(n, ne, eb, pb, budget, below))) == False{} : Bool}, hh: {mp_fits(n, ne, eb, pb, budget, here) == True{} : Bool}) -> {mp_fits(n, ne, eb, pb, budget, mp_step(f, below, here)) == True{} : Bool}:
  match f:
    case True{}:
      mp_not_false(mp_fits(n, ne, eb, pb, budget, below), hb)
    case False{}:
      hh

def mp_step_le(f: Bool, +below: Nat, +lq: Nat, h: {Nat.is_le(below, lq) == True{} : Bool}) -> {Nat.is_le(mp_step(f, below, 1n+lq), 1n+lq) == True{} : Bool}:
  match f:
    case True{}:
      L.nat_le_succ_r(below, lq, h)
    case False{}:
      L.nat_le_refl(1n+lq)

def mp_down_le(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, lp: Nat) -> {Nat.is_le(mp_down(n, ne, eb, pb, budget, lp), lp) == True{} : Bool}:
  match lp:
    case 0n:
      {==}
    case 1n+lq:
      +q = {lq : Nat}
      mp_step_le(mp_fits(n, ne, eb, pb, budget, q), mp_down(n, ne, eb, pb, budget, q), q, mp_down_le(n, ne, eb, pb, budget, q))

# One step of the search, given what holds below.
def mp_down_step(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, +d: Nat, +q: Nat, f: Bool, ih: {Bool.and(f, Bool.not(mp_fits(n, ne, eb, pb, budget, d))) == False{} : Bool}, g: Bool, eg: {g == mp_fits(n, ne, eb, pb, budget, 1n+q) : Bool}) -> {Bool.and(g, Bool.not(mp_fits(n, ne, eb, pb, budget, mp_step(f, d, 1n+q)))) == False{} : Bool}:
  match g:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Bool, mp_fits(n, ne, eb, pb, budget, mp_step(f, d, 1n+q)), True{}, mp_down_go(n, ne, eb, pb, budget, d, 1n+q, f, ih, Equal.sym(Bool, True{}, mp_fits(n, ne, eb, pb, budget, 1n+q), eg))) : {Bool.not(_) == False{} : Bool}
      {==}

# "If `lp` fits, the layout the search ends on fits."
def mp_down_fits(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, lp: Nat) -> {Bool.and(mp_fits(n, ne, eb, pb, budget, lp), Bool.not(mp_fits(n, ne, eb, pb, budget, mp_down(n, ne, eb, pb, budget, lp)))) == False{} : Bool}:
  match lp:
    case 0n:
      G.g_and_not(mp_fits(n, ne, eb, pb, budget, 0n))
    case 1n+lq:
      +q = {lq : Nat}
      mp_down_step(n, ne, eb, pb, budget, mp_down(n, ne, eb, pb, budget, q), q, mp_fits(n, ne, eb, pb, budget, q), mp_down_fits(n, ne, eb, pb, budget, q), mp_fits(n, ne, eb, pb, budget, 1n+q), {==})

def mp_le_not_lt(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_lt(b, a) == False{} : Bool}:
  L.nat_le_lt_false(b, a, h)

# The bytes of a made plan, its packed layers counted layer by layer, stay within the cap.
def mp_made_fits(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, lp: Nat, hle: {Nat.is_le(lp, n) == True{} : Bool}, hf: {mp_fits(n, ne, eb, pb, budget, lp) == True{} : Bool}) -> {Nat.is_lt(budget, mp_lay(n, ne, eb, pb, mp_counted(mp_make(lp), n, n), mp_stage_count(mp_layers(mp_make(lp)), ne))) == False{} : Bool}:
  match lp:
    case 0n:
      %Equal.sym(Nat, mp_counted(MpPlain{}, n, n), 0n, mp_counted_plain(n, n)) : {Nat.is_lt(budget, mp_lay(n, ne, eb, pb, _, 0n)) == False{} : Bool}
      mp_le_not_lt(mp_lay(n, ne, eb, pb, 0n, 0n), budget, hf)
    case 1n+lq:
      +q = {lq : Nat}
      %Equal.sym(Nat, mp_counted(MpPacked{1n+q}, n, n), Nat.sub(n, Nat.sub(n, 1n+q)), mp_counted_packed(1n+q, n, n)) : {Nat.is_lt(budget, mp_lay(n, ne, eb, pb, _, ne)) == False{} : Bool}
      %Equal.sym(Nat, Nat.sub(n, Nat.sub(n, 1n+q)), 1n+q, mp_sub_sub(n, 1n+q, hle)) : {Nat.is_lt(budget, mp_lay(n, ne, eb, pb, _, ne)) == False{} : Bool}
      mp_le_not_lt(mp_lay(n, ne, eb, pb, 1n+q, ne), budget, hf)

def mp_and_made(a: Bool, +b: Bool, h: {b == False{} : Bool}) -> {Bool.and(a, b) == False{} : Bool}:
  match a:
    case True{}:
      h
    case False{}:
      {==}

def mp_pick_fits(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat, +budget: Nat, plain: Bool, ep: {plain == mp_fits(n, ne, eb, pb, budget, 0n) : Bool}, packed: Bool, ek: {packed == mp_fits(n, ne, eb, pb, budget, n) : Bool}, +lp: Nat, hle: {Nat.is_le(lp, n) == True{} : Bool}, hd: {Bool.and(packed, Bool.not(mp_fits(n, ne, eb, pb, budget, lp))) == False{} : Bool}) -> {Bool.and(Bool.not(mp_is_refused(mp_pick(plain, packed, lp))), Nat.is_lt(budget, mp_lay(n, ne, eb, pb, mp_counted(mp_pick(plain, packed, lp), n, n), mp_stage_count(mp_layers(mp_pick(plain, packed, lp)), ne)))) == False{} : Bool}:
  match plain packed:
    case True{} _:
      mp_made_fits(n, ne, eb, pb, budget, 0n, L.nat_le_zero(n), Equal.sym(Bool, True{}, mp_fits(n, ne, eb, pb, budget, 0n), ep))
    case False{} True{}:
      mp_and_made(Bool.not(mp_is_refused(mp_make(lp))), Nat.is_lt(budget, mp_lay(n, ne, eb, pb, mp_counted(mp_make(lp), n, n), mp_stage_count(mp_layers(mp_make(lp)), ne))), mp_made_fits(n, ne, eb, pb, budget, lp, hle, mp_not_false(mp_fits(n, ne, eb, pb, budget, lp), hd)))
    case False{} False{}:
      {==}

def mp_pick_whole(plain: Bool, +packed: Bool, +lp: Nat) -> {Bool.and(plain, mp_is_refused(mp_pick(plain, packed, lp))) == False{} : Bool}:
  match plain:
    case True{}:
      {==}
    case False{}:
      {==}

def mp_make_kept(lp: Nat) -> {mp_is_refused(mp_make(lp)) == False{} : Bool}:
  match lp:
    case 0n:
      {==}
    case 1n+_:
      {==}

def mp_pick_kept(plain: Bool, packed: Bool, +lp: Nat) -> {Bool.and(packed, mp_is_refused(mp_pick(plain, packed, lp))) == False{} : Bool}:
  match plain packed:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      mp_make_kept(lp)
    case False{} False{}:
      {==}

def mp_bytes_zero(+n: Nat, +ne: Nat, +eb: Nat, +pb: Nat) -> {Nat.mul(Nat.mul(n, ne), eb) == mp_bytes(n, ne, eb, pb, 0n) : Nat}:
  %Equal.sym(Nat, Nat.sub(n, 0n), n, L.nat_sub_zero_r(n)) : {Nat.mul(Nat.mul(n, ne), eb) == Nat.add(Nat.add(Nat.mul(Nat.mul(_, ne), eb), 0n), 0n) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), 0n), Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), L.nat_add_zero_r(Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n))) : {Nat.mul(Nat.mul(n, ne), eb) == _ : Nat}
  %Equal.sym(Nat, Nat.add(Nat.mul(Nat.mul(n, ne), eb), 0n), Nat.mul(Nat.mul(n, ne), eb), L.nat_add_zero_r(Nat.mul(Nat.mul(n, ne), eb))) : {Nat.mul(Nat.mul(n, ne), eb) == _ : Nat}
  {==}

def mp_head_excl(a: Bool, b: Bool) -> {Bool.and(Bool.and(a, b), Bool.not(a)) == False{} : Bool}:
  match a b:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} _:
      {==}

def mp_code_fits(+b: Nat, +r: Nat, +u: Nat, f: Bool, ef: {f == Nat.is_le(r, b) : Bool}, g: Bool, eg: {g == Nat.is_le(u, Nat.sub(b, r)) : Bool}) -> {Bool.and(Bool.and(f, g), Nat.is_lt(b, Nat.add(u, r))) == False{} : Bool}:
  match f g:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      L.nat_le_lt_false(b, Nat.add(u, r), L.nat_le_subst_r(Nat.add(u, r), Nat.add(Nat.sub(b, r), r), b, L.nat_sub_add_cancel(b, r, Equal.sym(Bool, True{}, Nat.is_le(r, b), ef)), L.nat_add_le_mono(u, Nat.sub(b, r), r, r, Equal.sym(Bool, True{}, Nat.is_le(u, Nat.sub(b, r)), eg), L.nat_le_refl(r))))

def mp_two(+x: Nat) -> {Nat.mul(2n, x) == Nat.add(x, x) : Nat}:
  %Equal.sym(Nat, Nat.add(x, 0n), x, L.nat_add_zero_r(x)) : {Nat.add(x, _) == Nat.add(x, x) : Nat}
  {==}

# the scales of a matrix never take more than its codes
def mp_scales_le(+d0: Nat, +d1: Nat) -> {Nat.is_le(mp_mat_scales(d0, d1), mp_mat_codes(d0, d1)) == True{} : Bool}:
  %L.nat_mul_comm(Nat.mul(mp_blocks(d0), mp_blocks(d1)), 2n) : {Nat.is_le(_, Nat.mul(d0, d1)) == True{} : Bool}
  %Equal.sym(Nat, Nat.mul(Nat.mul(mp_blocks(d0), mp_blocks(d1)), 2n), Nat.mul(mp_blocks(d0), Nat.mul(mp_blocks(d1), 2n)), L.nat_mul_assoc(mp_blocks(d0), mp_blocks(d1), 2n)) : {Nat.is_le(_, Nat.mul(d0, d1)) == True{} : Bool}
  L.nat_mul_le_mono(mp_blocks(d0), d0, Nat.mul(mp_blocks(d1), 2n), d1, G.g_nat_div_le(d0, 127n), L.nat_le_trans(Nat.mul(mp_blocks(d1), 2n), Nat.mul(mp_blocks(d1), 128n), d1, L.nat_mul_le_mono_l(mp_blocks(d1), 2n, 128n, {==}), L.nat_align_down_le(d1, 127n)))

def mp_four(+a: Nat, +b: Nat, +c: Nat, +d: Nat, hc: {Nat.is_le(c, a) == True{} : Bool}, hd: {Nat.is_le(d, b) == True{} : Bool}) -> {Nat.is_le(Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(Nat.add(a, b), Nat.add(a, b))) == True{} : Bool}:
  L.nat_add_le_mono(Nat.add(a, b), Nat.add(a, b), Nat.add(c, d), Nat.add(a, b), L.nat_le_refl(Nat.add(a, b)), L.nat_add_le_mono(c, a, d, b, hc, hd))

def mp_cols_both(a: Bool, b: Bool, ha: {a == True{} : Bool}, hb: {b == True{} : Bool}) -> {Bool.and(a, b) == True{} : Bool}:
  %Equal.sym(Bool, a, True{}, ha) : {Bool.and(_, b) == True{} : Bool}
  hb

def mp_cols_blocks(+b: Nat) -> {mp_blocks(Nat.mul(b, 128n)) == b : Nat}:
  L.nat_div_mul(b, 127n)

def mp_cols_whole(+b: Nat, +x: Nat) -> {Bool.and(mp_whole(Nat.mul(b, 128n)), Nat.is_le(mp_blocks(Nat.mul(b, 128n)), Nat.add(b, x))) == True{} : Bool}:
  %Equal.sym(Nat, mp_blocks(Nat.mul(b, 128n)), b, mp_cols_blocks(b)) : {Bool.and(Nat.is_eq(Nat.mul(_, 128n), Nat.mul(b, 128n)), Nat.is_le(_, Nat.add(b, x))) == True{} : Bool}
  mp_cols_both(Nat.is_eq(Nat.mul(b, 128n), Nat.mul(b, 128n)), Nat.is_le(b, Nat.add(b, x)), G.g_nat_eq_refl(Nat.mul(b, 128n)), L.nat_add_le_r(b, x))

def mp_cols_few_or(+few: Nat, +sq: Nat) -> {Bool.or(Nat.is_eq(mp_blocks(Nat.mul(few, 128n)), few), Nat.is_eq(Nat.mod(mp_blocks(Nat.mul(few, 128n)), 1n+sq), 0n)) == True{} : Bool}:
  %Equal.sym(Nat, mp_blocks(Nat.mul(few, 128n)), few, mp_cols_blocks(few)) : {Bool.or(Nat.is_eq(_, few), Nat.is_eq(Nat.mod(_, 1n+sq), 0n)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(few, few), True{}, G.g_nat_eq_refl(few)) : {Bool.or(_, Nat.is_eq(Nat.mod(few, 1n+sq), 0n)) == True{} : Bool}
  {==}

def mp_cols_few(+few: Nat, +sq: Nat, +x: Nat) -> {mp_cols_ok(Nat.mul(few, 128n), Nat.add(few, x), few, 1n+sq) == True{} : Bool}:
  mp_cols_both(Bool.and(mp_whole(Nat.mul(few, 128n)), Nat.is_le(mp_blocks(Nat.mul(few, 128n)), Nat.add(few, x))), Bool.or(Nat.is_eq(mp_blocks(Nat.mul(few, 128n)), few), Nat.is_eq(Nat.mod(mp_blocks(Nat.mul(few, 128n)), 1n+sq), 0n)), mp_cols_whole(few, x), mp_cols_few_or(few, sq))

def mp_or_true(b: Bool) -> {Bool.or(b, True{}) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      {==}

def mp_cols_step_or(+few: Nat, +b: Nat, +sq: Nat, h: {Nat.mod(b, 1n+sq) == 0n : Nat}) -> {Bool.or(Nat.is_eq(mp_blocks(Nat.mul(b, 128n)), few), Nat.is_eq(Nat.mod(mp_blocks(Nat.mul(b, 128n)), 1n+sq), 0n)) == True{} : Bool}:
  %Equal.sym(Nat, mp_blocks(Nat.mul(b, 128n)), b, mp_cols_blocks(b)) : {Bool.or(Nat.is_eq(_, few), Nat.is_eq(Nat.mod(_, 1n+sq), 0n)) == True{} : Bool}
  %Equal.sym(Nat, Nat.mod(b, 1n+sq), 0n, h) : {Bool.or(Nat.is_eq(b, few), Nat.is_eq(_, 0n)) == True{} : Bool}
  mp_or_true(Nat.is_eq(b, few))

def mp_cols_step(+few: Nat, +q: Nat, +sq: Nat, +x: Nat) -> {mp_cols_ok(Nat.mul(Nat.mul(q, 1n+sq), 128n), Nat.add(Nat.mul(q, 1n+sq), x), few, 1n+sq) == True{} : Bool}:
  mp_cols_both(Bool.and(mp_whole(Nat.mul(Nat.mul(q, 1n+sq), 128n)), Nat.is_le(mp_blocks(Nat.mul(Nat.mul(q, 1n+sq), 128n)), Nat.add(Nat.mul(q, 1n+sq), x))), Bool.or(Nat.is_eq(mp_blocks(Nat.mul(Nat.mul(q, 1n+sq), 128n)), few), Nat.is_eq(Nat.mod(mp_blocks(Nat.mul(Nat.mul(q, 1n+sq), 128n)), 1n+sq), 0n)), mp_cols_whole(Nat.mul(q, 1n+sq), x), mp_cols_step_or(few, Nat.mul(q, 1n+sq), sq, L.nat_mod_mul(q, sq)))

def mp_two_false(a: Bool, b: Bool) -> {Bool.and(a, Bool.and(b, False{})) == False{} : Bool}:
  match a b:
    case True{} True{}:
      {==}
    case True{} False{}:
      {==}
    case False{} _:
      {==}

def mp_lt_not_le(+l: Nat, +n: Nat, +c: Bool, b: Bool, e: {b == Nat.is_lt(l, n) : Bool}) -> {Bool.and(b, Bool.and(Nat.is_le(n, l), c)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      %Equal.sym(Bool, Nat.is_le(n, l), False{}, L.nat_lt_le_false(l, n, Equal.sym(Bool, True{}, Nat.is_lt(l, n), e))) : {Bool.and(_, c) == False{} : Bool}
      {==}

def mp_stage_covers.lp(+ne: Nat, +l: Nat, +n: Nat, +lp: Nat) -> {Bool.and(Nat.is_lt(l, n), Bool.and(Nat.is_le(Nat.sub(n, lp), l), Nat.is_lt(mp_stage_count(lp, ne), ne))) == False{} : Bool}:
  match lp:
    case 0n:
      %Equal.sym(Nat, Nat.sub(n, 0n), n, L.nat_sub_zero_r(n)) : {Bool.and(Nat.is_lt(l, n), Bool.and(Nat.is_le(_, l), Nat.is_lt(0n, ne))) == False{} : Bool}
      mp_lt_not_le(l, n, Nat.is_lt(0n, ne), Nat.is_lt(l, n), {==})
    case 1n+lq:
      %Equal.sym(Bool, Nat.is_lt(ne, ne), False{}, G.g_nat_lt_irrefl(ne)) : {Bool.and(Nat.is_lt(l, n), Bool.and(Nat.is_le(Nat.sub(n, 1n+lq), l), _)) == False{} : Bool}
      mp_two_false(Nat.is_lt(l, n), Nat.is_le(Nat.sub(n, 1n+lq), l))

def mp_stage_covers.go(+ne: Nat, +l: Nat, +n: Nat, p: MpPlan) -> {Bool.and(Nat.is_lt(l, n), Bool.and(mp_layer_packed(p, l, n), Nat.is_lt(mp_stage_count(mp_layers(p), ne), ne))) == False{} : Bool}:
  match p:
    case MpPlain{}:
      G.g_bool_and_false_r(Nat.is_lt(l, n))
    case MpPacked{+lp}:
      mp_stage_covers.lp(ne, l, n, lp)
    case MpRefused{}:
      G.g_bool_and_false_r(Nat.is_lt(l, n))

def mp_stage_most.lp(+ne: Nat, +lp: Nat) -> {Nat.is_lt(Nat.mul(lp, ne), mp_stage_count(lp, ne)) == False{} : Bool}:
  match lp:
    case 0n:
      {==}
    case 1n+lq:
      L.nat_le_lt_false(Nat.add(ne, Nat.mul(lq, ne)), ne, L.nat_add_le_r(ne, Nat.mul(lq, ne)))

def mp_stage_most.go(+ne: Nat, p: MpPlan) -> {Nat.is_lt(Nat.mul(mp_layers(p), ne), mp_stage_count(mp_layers(p), ne)) == False{} : Bool}:
  match p:
    case MpPlain{}:
      {==}
    case MpPacked{+lp}:
      mp_stage_most.lp(ne, lp)
    case MpRefused{}:
      {==}

# ============================================================================
# 5. Laws
# ============================================================================

# promise: the routed experts a plan lays out (the layers it packs, counted one by one, the others in BF16, and the prefill's staging) never take more HBM than the cap.
# harm: the load would allocate past the operator's cap and take the HBM it was meant to leave for context.
# catches: the staging tensors left out of the counted bytes (mp_bytes drops its last term)
law mp_plan_fits_budget:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +pb: Nat
  for +budget: Nat
  {Bool.and(Bool.not(mp_is_refused(mp_plan(n, ne, eb, pb, budget))), Nat.is_lt(budget, Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, mp_counted(mp_plan(n, ne, eb, pb, budget), n, n)), ne), eb), Nat.mul(Nat.mul(mp_counted(mp_plan(n, ne, eb, pb, budget), n, n), ne), pb)), Nat.mul(mp_stage_count(mp_layers(mp_plan(n, ne, eb, pb, budget)), ne), eb)))) == False{} : Bool}

def mp_plan_fits_budget(n, ne, eb, pb, budget):
  mp_pick_fits(n, ne, eb, pb, budget, mp_fits(n, ne, eb, pb, budget, 0n), {==}, mp_fits(n, ne, eb, pb, budget, n), {==}, mp_down(n, ne, eb, pb, budget, n), mp_down_le(n, ne, eb, pb, budget, n), mp_down_fits(n, ne, eb, pb, budget, n))

# promise: a cap that holds every routed expert in BF16 is never refused.
# harm: a model that fits would not load.
# catches: the plain layout taken only when it is below the cap (mp_fits tests Nat.is_lt)
law mp_plan_keeps_whole:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +pb: Nat
  for +budget: Nat
  {Bool.and(Nat.is_le(Nat.mul(Nat.mul(n, ne), eb), budget), mp_is_refused(mp_plan(n, ne, eb, pb, budget))) == False{} : Bool}

def mp_plan_keeps_whole(n, ne, eb, pb, budget):
  %Equal.sym(Nat, Nat.mul(Nat.mul(n, ne), eb), mp_bytes(n, ne, eb, pb, 0n), mp_bytes_zero(n, ne, eb, pb)) : {Bool.and(Nat.is_le(_, budget), mp_is_refused(mp_plan(n, ne, eb, pb, budget))) == False{} : Bool}
  mp_pick_whole(mp_fits(n, ne, eb, pb, budget, 0n), mp_fits(n, ne, eb, pb, budget, n), mp_down(n, ne, eb, pb, budget, n))

# promise: a cap that holds every layer packed and the prefill's staging is never refused.
# harm: a model the card can hold would be refused.
# catches: the search's layout checked instead of the all-packed one, one layer short (mp_plan tests mp_fits of Nat.pred(n))
law mp_plan_keeps_all_packed:
  for +n: Nat
  for +ne: Nat
  for +eb: Nat
  for +pb: Nat
  for +budget: Nat
  {Bool.and(Nat.is_le(Nat.add(Nat.add(Nat.mul(Nat.mul(Nat.sub(n, n), ne), eb), Nat.mul(Nat.mul(n, ne), pb)), Nat.mul(mp_stage_count(n, ne), eb)), budget), mp_is_refused(mp_plan(n, ne, eb, pb, budget))) == False{} : Bool}

def mp_plan_keeps_all_packed(n, ne, eb, pb, budget):
  mp_pick_kept(mp_fits(n, ne, eb, pb, budget, 0n), mp_fits(n, ne, eb, pb, budget, n), mp_down(n, ne, eb, pb, budget, n))

# promise: a plan that packs a layer of the model stages at least a whole layer's experts for the prefill.
# harm: the prefill of a packed layer would expand experts past the staging tensors' end.
# catches: the packed layers counted as none (mp_layers returns 0n)
law mp_stage_covers_layer:
  for +ne: Nat
  for +l: Nat
  for +n: Nat
  for +p: MpPlan
  {Bool.and(Nat.is_lt(l, n), Bool.and(mp_layer_packed(p, l, n), Nat.is_lt(mp_stage_count(mp_layers(p), ne), ne))) == False{} : Bool}

def mp_stage_covers_layer(ne, l, n, p):
  mp_stage_covers.go(ne, l, n, p)

# promise: the staging never holds more than the experts of the packed layers, so a plan that packs none stages none.
# harm: the staging tensors would take HBM no prefill reads.
# catches: the staging kept for a plan that packs nothing (mp_stage_count gives ne at lp = 0)
law mp_stage_at_most:
  for +ne: Nat
  for +p: MpPlan
  {Nat.is_lt(Nat.mul(mp_layers(p), ne), mp_stage_count(mp_layers(p), ne)) == False{} : Bool}

def mp_stage_at_most(ne, p):
  mp_stage_most.go(ne, p)

# promise: an admitted pass numbers no more assignments than the numbering kernel's table holds.
# harm: the kernel would write past its table and expand the wrong experts.
# catches: the experts per row left out of the check (mp_pass_ok compares the rows alone)
law mp_pass_within_table:
  for +k: Nat
  for +t: Nat
  for +cap: Nat
  {Bool.and(mp_pass_ok(k, t, cap), Nat.is_lt(cap, Nat.mul(k, t))) == False{} : Bool}

def mp_pass_within_table(k, t, cap):
  G.g_le_lt_excl(Nat.mul(k, t), cap)

# promise: a pass of one row whose experts fit the table is admitted.
# harm: every model would be refused the packed tier.
# catches: the last table entry left unused by the check (mp_pass_ok with Nat.is_lt)
law mp_pass_row_admitted:
  for +k: Nat
  for +x: Nat
  {mp_pass_ok(k, 1n, Nat.add(k, x)) == True{} : Bool}

def mp_pass_row_admitted(k, x):
  %Equal.sym(Nat, Nat.mul(k, 1n), k, L.nat_mul_one_r(k)) : {Nat.is_le(_, Nat.add(k, x)) == True{} : Bool}
  L.nat_add_le_r(k, x)

# promise: the expanded matrices of a pass have an entry for every assignment of its rows.
# harm: two experts of a pass would share an entry and one row would be computed with the other's weights.
# catches: the rows dropped from the entries (mp_entries returns k)
law mp_entries_cover_pass:
  for +k: Nat
  for +t: Nat
  {Nat.is_lt(mp_entries(k, t), Nat.mul(k, t)) == False{} : Bool}

def mp_entries_cover_pass(k, t):
  G.g_nat_lt_irrefl(Nat.mul(k, t))

# promise: an admitted matrix width is covered exactly by its scale blocks, and they fit the kernel's table of scale vectors.
# harm: the last weights of every row would be expanded with no scale, or with one read past the table.
# catches: the whole-block check dropped from mp_cols_ok
law mp_cols_covered:
  for +d: Nat
  for +cap: Nat
  for +few: Nat
  for +step: Nat
  {Bool.and(mp_cols_ok(d, cap, few, step), Bool.not(Bool.and(Nat.is_eq(Nat.mul(mp_blocks(d), 128n), d), Nat.is_le(mp_blocks(d), cap)))) == False{} : Bool}

def mp_cols_covered(d, cap, few, step):
  mp_head_excl(Bool.and(mp_whole(d), Nat.is_le(mp_blocks(d), cap)), Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n)))

# promise: the codes of packed slots that keep to their share of the cap, the prefill's BF16 staging and every expert's scales together stay within the cap.
# harm: the load would allocate past the operator's cap and take the HBM it was meant to leave for context.
# catches: the codes given the whole cap (mp_code_budget returns budget)
law mp_code_budget_leaves_reserve:
  for +nq: Nat
  for +ne: Nat
  for +eb: Nat
  for +sc: Nat
  for +budget: Nat
  for +used: Nat
  {Bool.and(Bool.and(mp_reserve_ok(budget, mp_reserve(1n+nq, ne, eb, sc)), Nat.is_le(used, mp_code_budget(budget, mp_reserve(1n+nq, ne, eb, sc)))), Nat.is_lt(budget, Nat.add(used, Nat.add(Nat.mul(mp_stage_count(1n+nq, ne), eb), Nat.mul(Nat.mul(1n+nq, ne), sc))))) == False{} : Bool}

def mp_code_budget_leaves_reserve(nq, ne, eb, sc, budget, used):
  mp_code_fits(budget, mp_reserve(1n+nq, ne, eb, sc), used, Nat.is_le(mp_reserve(1n+nq, ne, eb, sc), budget), {==}, Nat.is_le(used, Nat.sub(budget, mp_reserve(1n+nq, ne, eb, sc))), {==})

def mp_rest_go(+r: Nat, +x: Nat) -> {Bool.and(mp_reserve_ok(Nat.add(r, x), r), Bool.not(Nat.is_lt(mp_code_budget(Nat.add(r, x), r), x))) == True{} : Bool}:
  %Equal.sym(Nat, Nat.sub(Nat.add(r, x), r), x, L.nat_add_sub_cancel_l(r, x)) : {Bool.and(Nat.is_le(r, Nat.add(r, x)), Bool.not(Nat.is_lt(_, x))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(r, Nat.add(r, x)), True{}, L.nat_add_le_r(r, x)) : {Bool.and(_, Bool.not(Nat.is_lt(x, x))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(x, x), False{}, G.g_nat_lt_irrefl(x)) : {Bool.not(_) == True{} : Bool}
  {==}

# promise: a cap that holds the prefill's BF16 staging and every expert's scales is taken, and the codes get everything the cap has beyond them.
# harm: a cap that can be served would be refused, or HBM the operator granted would stay unused and the passes would copy more experts.
# catches: the packed slots refused at every cap (mp_reserve_ok always false)
law mp_code_budget_gives_rest:
  for +nq: Nat
  for +ne: Nat
  for +eb: Nat
  for +sc: Nat
  for +x: Nat
  {Bool.and(mp_reserve_ok(Nat.add(Nat.add(Nat.mul(mp_stage_count(1n+nq, ne), eb), Nat.mul(Nat.mul(1n+nq, ne), sc)), x), mp_reserve(1n+nq, ne, eb, sc)), Bool.not(Nat.is_lt(mp_code_budget(Nat.add(Nat.add(Nat.mul(mp_stage_count(1n+nq, ne), eb), Nat.mul(Nat.mul(1n+nq, ne), sc)), x), mp_reserve(1n+nq, ne, eb, sc)), x))) == True{} : Bool}

def mp_code_budget_gives_rest(nq, ne, eb, sc, x):
  mp_rest_go(Nat.add(Nat.mul(mp_stage_count(1n+nq, ne), eb), Nat.mul(Nat.mul(1n+nq, ne), sc)), x)

# promise: an admitted matrix width has one of the block counts the expansion kernel's loops are unrolled for.
# harm: the kernel would read scale vectors it never loaded and write rows past the matrix.
# catches: the count check dropped from mp_cols_ok
law mp_cols_unrolled:
  for +d: Nat
  for +cap: Nat
  for +few: Nat
  for +step: Nat
  {Bool.and(mp_cols_ok(d, cap, few, step), Bool.not(Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n)))) == False{} : Bool}

def mp_cols_unrolled(d, cap, few, step):
  G.g_and_tail(Bool.and(mp_whole(d), Nat.is_le(mp_blocks(d), cap)), Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n)), Bool.not(Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n))), G.g_and_not(Bool.or(Nat.is_eq(mp_blocks(d), few), Nat.is_eq(Nat.mod(mp_blocks(d), step), 0n))))

# promise: a width of whole blocks in a count the kernel takes, within its table, is admitted.
# harm: a model the kernels can serve would be refused the packed tier.
# catches: only the small count admitted (mp_cols_ok without the multiple of step)
law mp_cols_admitted:
  for +few: Nat
  for +q: Nat
  for +sq: Nat
  for +x: Nat
  {Bool.and(mp_cols_ok(Nat.mul(few, 128n), Nat.add(few, x), few, 1n+sq), mp_cols_ok(Nat.mul(Nat.mul(q, 1n+sq), 128n), Nat.add(Nat.mul(q, 1n+sq), x), few, 1n+sq)) == True{} : Bool}

def mp_cols_admitted(few, q, sq, x):
  mp_cols_both(mp_cols_ok(Nat.mul(few, 128n), Nat.add(few, x), few, 1n+sq), mp_cols_ok(Nat.mul(Nat.mul(q, 1n+sq), 128n), Nat.add(Nat.mul(q, 1n+sq), x), few, 1n+sq), mp_cols_few(few, sq, x), mp_cols_step(few, q, sq, x))

# promise: the bytes a plan counts for a packed expert cover its codes and the scales of every block of both matrices.
# harm: the packed layers would take more HBM than the plan counted, past the operator's cap.
# catches: the scales of the down matrix left out (mp_expert_scales gives the first matrix's alone)
law mp_expert_covers_tensors:
  for +h: Nat
  for +f: Nat
  {Nat.is_lt(mp_expert_packed(h, f), Nat.add(Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h)), Nat.add(Nat.mul(2n, Nat.mul(Nat.div(h, 128n), Nat.div(Nat.mul(2n, f), 128n))), Nat.mul(2n, Nat.mul(Nat.div(f, 128n), Nat.div(h, 128n)))))) == False{} : Bool}

def mp_expert_covers_tensors(h, f):
  G.g_nat_lt_irrefl(mp_expert_packed(h, f))

# promise: a packed expert never counts for more than the same weights in BF16, two bytes each.
# harm: packing layers would take HBM instead of making room, and a cap that fits would be refused.
# catches: the scales counted for every weight (mp_mat_scales without the division into blocks)
law mp_expert_packed_smaller:
  for +h: Nat
  for +f: Nat
  {Nat.is_lt(Nat.mul(2n, Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h))), mp_expert_packed(h, f)) == False{} : Bool}

def mp_expert_packed_smaller(h, f):
  %Equal.sym(Nat, Nat.mul(2n, mp_expert_codes(h, f)), Nat.add(mp_expert_codes(h, f), mp_expert_codes(h, f)), mp_two(mp_expert_codes(h, f))) : {Nat.is_lt(_, mp_expert_packed(h, f)) == False{} : Bool}
  L.nat_le_lt_false(Nat.add(mp_expert_codes(h, f), mp_expert_codes(h, f)), mp_expert_packed(h, f), mp_four(mp_mat_codes(h, Nat.mul(2n, f)), mp_mat_codes(f, h), mp_mat_scales(h, Nat.mul(2n, f)), mp_mat_scales(f, h), mp_scales_le(h, Nat.mul(2n, f)), mp_scales_le(f, h)))

# promise: the bytes a plan counts for an expert in BF16 cover two bytes per weight of both matrices.
# harm: the BF16 layers would take more HBM than the plan counted, past the operator's cap.
# catches: the down matrix left out (mp_expert_bf16 gives the gate and up rows alone)
law mp_expert_bf16_covers:
  for +h: Nat
  for +f: Nat
  {Nat.is_lt(mp_expert_bf16(h, f), Nat.mul(2n, Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h)))) == False{} : Bool}

def mp_expert_bf16_covers(h, f):
  %L.nat_mul_add_dist_l(2n, mp_mat_codes(h, Nat.mul(2n, f)), mp_mat_codes(f, h)) : {Nat.is_lt(_, Nat.mul(2n, Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h)))) == False{} : Bool}
  G.g_nat_lt_irrefl(Nat.mul(2n, mp_expert_codes(h, f)))

# promise: the bytes a plan counts for an expert in BF16 are no more than two per weight of both matrices.
# harm: a cap that holds the experts would be refused, or layers packed for nothing.
# catches: three bytes counted per weight (mp_mat_bf16 with Nat.mul(3n, ..))
law mp_expert_bf16_no_more:
  for +h: Nat
  for +f: Nat
  {Nat.is_lt(Nat.mul(2n, Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h))), mp_expert_bf16(h, f)) == False{} : Bool}

def mp_expert_bf16_no_more(h, f):
  %L.nat_mul_add_dist_l(2n, mp_mat_codes(h, Nat.mul(2n, f)), mp_mat_codes(f, h)) : {Nat.is_lt(Nat.mul(2n, Nat.add(Nat.mul(h, Nat.mul(2n, f)), Nat.mul(f, h))), _) == False{} : Bool}
  G.g_nat_lt_irrefl(Nat.mul(2n, mp_expert_codes(h, f)))
