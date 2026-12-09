# Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed MoE expert packing and HBM planning
# (`engine::moe_autoround`): validates bitwidth, group size, matrix alignment, GPTQ checkpoint
# shapes, per-layer mixed-bit HBM sizes, and hot BF16 slot allocation within a cap.
#
# Every size-multiplying function is `# rusty-bends: total` (emits `Option<T>`, returning `None`
# on `u64` overflow instead of panicking on checkpoint- or flag-controlled dimensions).
# Every law is proved in Bend 2 + Lean (`--verdict`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. Bitwidth and group-size admission
# ============================================================================

# Admitted sub-4-bit / 4-bit expert bitwidths: 2, 3, or 4 bits per weight.
def ar_bits_ok(+bits: Nat) -> Bool:
  Bool.or(Nat.is_eq(bits, 2n), Bool.or(Nat.is_eq(bits, 3n), Nat.is_eq(bits, 4n)))

# Admitted quantization group sizes along the reduction axis: 32, 64, or 128 weights per group
# (every admitted group size divides the Gaudi 2 128-lane BF16 vector width evenly).
def ar_group_ok(+g: Nat) -> Bool:
  Bool.or(Nat.is_eq(g, 32n), Bool.or(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n)))

# When two tensors (e.g. gate_proj and up_proj fused into EW12) or experts in one stacked tensor
# have different bitwidths, promote to the wider bitwidth so no weight loses precision.
def ar_promote_bits(+b1: Nat, +b2: Nat) -> Nat:
  Nat.max(b1, b2)

# When two tensors or experts fused into one stacked tensor have different group sizes, promote
# to the finer (smaller) group size so every coarser group subdivides cleanly into exact repeats.
def ar_promote_group(+g1: Nat, +g2: Nat) -> Nat:
  Nat.min(g1, g2)

# Whether a source tensor `(src_b, src_g)` can be losslessly promoted into a stacked destination
# tensor `(dst_b, dst_g)`: both endpoints are admitted, bitwidth never narrows, and the finer
# destination group size divides the source group size evenly.
def ar_promote_ok(+src_b: Nat, +src_g: Nat, +dst_b: Nat, +dst_g: Nat) -> Bool:
  Bool.and(
    Bool.and(ar_bits_ok(src_b), ar_bits_ok(dst_b)),
    Bool.and(
      Bool.and(ar_group_ok(src_g), ar_group_ok(dst_g)),
      Bool.and(Nat.is_le(src_b, dst_b), Nat.is_eq(Nat.mod(src_g, dst_g), 0n))
    )
  )

# Per-layer storage form for routed experts: packed mixed-bit AutoRound, unquantized BF16,
# or an invalid/unsupported mix.
type ArLayerKind is Data:
  ArLayerBf16{}
  ArLayerPacked{}
  ArLayerInvalid{}

def ar_layer_kind_pick(is_packed: Bool, is_bf16: Bool) -> ArLayerKind:
  match is_packed is_bf16:
    case True{} _:
      ArLayerPacked{}
    case False{} True{}:
      ArLayerBf16{}
    case False{} False{}:
      ArLayerInvalid{}

def ar_layer_kind(+b12: Nat, +b3: Nat) -> ArLayerKind:
  +is_packed = Bool.and(ar_bits_ok(b12), ar_bits_ok(b3))
  +is_bf16 = Bool.and(Nat.is_le(8n, b12), Nat.is_le(8n, b3))
  ar_layer_kind_pick(is_packed, is_bf16)

def ar_layer_kind_is_packed(k: ArLayerKind) -> Bool:
  match k:
    case ArLayerPacked{}: True{}
    case ArLayerBf16{}: False{}
    case ArLayerInvalid{}: False{}

def ar_layer_kind_is_bf16(k: ArLayerKind) -> Bool:
  match k:
    case ArLayerBf16{}: True{}
    case ArLayerPacked{}: False{}
    case ArLayerInvalid{}: False{}

# ============================================================================
# 2. Geometry, alignment, and GPTQ/AutoRound packing dimensions
# ============================================================================

# Matrix column count (reduction axis D0) admitted by the TPC mixed-bit expand kernel:
# nonzero, within the kernel's row-scale vector cap, a multiple of 512 (the 2/3/4-bit packed
# vector superblock), and an exact multiple of the admitted group size `g`.
def ar_cols_ok(+d0: Nat, +g: Nat, +cap: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_gt(d0, 0n), Nat.is_le(d0, cap)),
    Bool.and(
      Nat.is_eq(Nat.mod(d0, 512n), 0n),
      Bool.and(ar_group_ok(g), Nat.is_eq(Nat.mod(d0, g), 0n))
    )
  )

# Matrix row count (output axis D1) admitted by the TPC expand kernel (index space {D1 / 8}).
def ar_rows_ok(+d1: Nat) -> Bool:
  Bool.and(Nat.is_gt(d1, 0n), Nat.is_eq(Nat.mod(d1, 8n), 0n))

# GPTQ/AutoRound checkpoint matrix dimensions `(in_f, out_f)` that pack cleanly into int32
# `qweight` (32-aligned `in_f`) and `qzeros` (32-aligned `out_f`) without trailing partial words.
def ar_gptq_shape_ok(+in_f: Nat, +out_f: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_gt(in_f, 0n), Nat.is_eq(Nat.mod(in_f, 32n), 0n)),
    Bool.and(Nat.is_gt(out_f, 0n), Nat.is_eq(Nat.mod(out_f, 32n), 0n))
  )

# Packed byte width of one row of `d0` weights at `bits` bits per weight.
# rusty-bends: total
def ar_packed_row_bytes(+d0: Nat, +bits: Nat) -> Nat:
  Nat.div(Nat.mul(d0, bits), 8n)

# Number of quantization groups along one row of `d0` weights at group size `g`.
def ar_groups_per_row(+d0: Nat, +g: Nat) -> Nat:
  Nat.div(d0, g)

# Number of int32 rows in a GPTQ/AutoRound `qweight` tensor for `in_f` input features at `bits`.
# rusty-bends: total
def ar_gptq_qweight_rows(+in_f: Nat, +bits: Nat) -> Nat:
  Nat.div(Nat.mul(in_f, bits), 32n)

# Number of int32 columns in a GPTQ/AutoRound `qzeros` tensor for `out_f` output features at `bits`.
# rusty-bends: total
def ar_gptq_qzeros_cols(+out_f: Nat, +bits: Nat) -> Nat:
  Nat.div(Nat.mul(out_f, bits), 32n)

# ============================================================================
# 3. Per-matrix, per-layer, and mixed-precision HBM plan accounting
# ============================================================================

# Packed code bytes of one expert matrix `{d0, d1}` at `bits` bits per weight.
# rusty-bends: total
def ar_mat_codes_bytes(+d0: Nat, +d1: Nat, +bits: Nat) -> Nat:
  Nat.mul(ar_packed_row_bytes(d0, bits), d1)

# BF16 scale bytes of one expert matrix `{d0, d1}` at group size `g` (2 bytes per group per row).
# rusty-bends: total
def ar_mat_scales_bytes(+d0: Nat, +d1: Nat, +g: Nat) -> Nat:
  Nat.mul(2n, Nat.mul(ar_groups_per_row(d0, g), d1))

# U8 zero-point bytes of one expert matrix `{d0, d1}` at group size `g` (1 byte per group per row).
# rusty-bends: total
def ar_mat_zeros_bytes(+d0: Nat, +d1: Nat, +g: Nat) -> Nat:
  Nat.mul(ar_groups_per_row(d0, g), d1)

# Total device bytes of one expert matrix `{d0, d1}` (codes + BF16 scales + U8 zeros).
# rusty-bends: total
def ar_mat_bytes(+d0: Nat, +d1: Nat, +bits: Nat, +g: Nat) -> Nat:
  Nat.add(
    ar_mat_codes_bytes(d0, d1, bits),
    Nat.add(ar_mat_scales_bytes(d0, d1, g), ar_mat_zeros_bytes(d0, d1, g))
  )

# Total device bytes of one mixed-bit AutoRound MoE layer with `ne` experts, model width `h`,
# expert width `f`, gate+up `(b12, g12)` and down `(b3, g3)`.
# rusty-bends: total
def ar_layer_bytes(+ne: Nat, +h: Nat, +f: Nat, +b12: Nat, +g12: Nat, +b3: Nat, +g3: Nat) -> Nat:
  Nat.mul(
    ne,
    Nat.add(
      ar_mat_bytes(h, Nat.mul(2n, f), b12, g12),
      ar_mat_bytes(f, h, b3, g3)
    )
  )

# Total HBM bytes of one BF16 expert layer (or one-layer BF16 prefill staging tensor) of `ne`
# experts at `eb` BF16 bytes per expert.
# rusty-bends: total
def ar_bf16_layer_bytes(+ne: Nat, +eb: Nat) -> Nat:
  Nat.mul(ne, eb)

# Accumulates one layer's expert bytes into the running model-wide expert byte total.
# rusty-bends: total
def ar_acc_layer(+acc: Nat, +layer_bytes: Nat) -> Nat:
  Nat.add(acc, layer_bytes)

# Total HBM bytes of a mixed-precision AutoRound MoE expert plan: packed/resident layers,
# one-layer BF16 prefill staging, and hot BF16 expert slots.
# rusty-bends: total
def ar_plan_total(+packed_bytes: Nat, +stage_bytes: Nat, +hot_bytes: Nat) -> Nat:
  Nat.add(packed_bytes, Nat.add(stage_bytes, hot_bytes))

# Whether a mixed-precision AutoRound MoE plan fits within `budget` bytes.
# rusty-bends: total
def ar_plan_fits(+packed_bytes: Nat, +stage_bytes: Nat, +hot_bytes: Nat, +budget: Nat) -> Bool:
  Nat.is_le(ar_plan_total(packed_bytes, stage_bytes, hot_bytes), budget)

# Hot BF16 expert slots per AutoRound layer that fit inside `budget` beyond `base_bytes`
# (packed weights + staging + non-AR layers), given `ar_layers` AutoRound layers, `ne` experts
# per layer of `eb` BF16 bytes each, at least `need` slots for one pass, and at most `cap` slots.
def ar_hot_pick(ok: Bool, +s: Nat) -> Nat:
  match ok:
    case True{}:
      s
    case False{}:
      0n

# rusty-bends: total
def ar_hot_room(+ar_layers: Nat, +ne: Nat, +eb: Nat, +base_bytes: Nat, +budget: Nat, +cap: Nat) -> Nat:
  Nat.min(
    Nat.div(Nat.sub(budget, base_bytes), Nat.mul(ar_layers, eb)),
    Nat.min(ne, cap)
  )

# rusty-bends: total
def ar_hot_ok(+ar_layers: Nat, +ne: Nat, +eb: Nat, +base_bytes: Nat, +budget: Nat, +need: Nat, +cap: Nat, +s: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_gt(ar_layers, 0n), Nat.is_gt(eb, 0n)),
    Bool.and(
      Bool.and(Nat.is_le(ne, cap), Nat.is_le(need, s)),
      Bool.and(
        Nat.is_gt(s, 0n),
        Nat.is_le(Nat.add(base_bytes, Nat.mul(Nat.mul(ar_layers, s), eb)), budget)
      )
    )
  )

# rusty-bends: total
def ar_hot_slots(+ar_layers: Nat, +ne: Nat, +eb: Nat, +base_bytes: Nat, +budget: Nat, +need: Nat, +cap: Nat) -> Nat:
  +s = ar_hot_room(ar_layers, ne, eb, base_bytes, budget, cap)
  ar_hot_pick(ar_hot_ok(ar_layers, ne, eb, base_bytes, budget, need, cap, s), s)

# ============================================================================
# 4. Helper lemmas (erased before Rust emission; ordered bottom-up)
# ============================================================================

def ar_and_false_r(a: Bool) -> {Bool.and(a, False{}) == False{} : Bool}:
  G.g_bool_and_false_r(a)

def ar_bool_and_elim_l(a: Bool, b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: L.bool_absurd({False{} == True{} : Bool}, h)

def ar_bool_and_elim_r(a: Bool, b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}: h
    case False{}: L.bool_absurd({b == True{} : Bool}, h)

def ar_or_skip(a: Bool, b: Bool, ha: {a == False{} : Bool}, hor: {Bool.or(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case False{}: hor
    case True{}: L.bool_absurd_tf({b == True{} : Bool}, ha)

def ar_or_false_r(a: Bool, b: Bool, h: {Bool.or(a, b) == False{} : Bool}) -> {b == False{} : Bool}:
  match a:
    case False{}: h
    case True{}: L.bool_absurd_tf({b == False{} : Bool}, h)

def ar_le_subst_l(-a: Nat, -b: Nat, -c: Nat, eq_ab: {a == b : Nat}, h: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.is_le(b, c) == True{} : Bool}:
  %eq_ab : {Nat.is_le(_, c) == True{} : Bool}
  h

def ar_is_eq_true(+a: Nat, +b: Nat, h: {Nat.is_eq(a, b) == True{} : Bool}) -> {a == b : Nat}:
  match a b:
    case 0n 0n:
      {==}
    case 0n 1n+bp:
      L.bool_absurd({0n == 1n+bp : Nat}, h)
    case 1n+ap 0n:
      L.bool_absurd({1n+ap == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      +ih = ar_is_eq_true(ap, bp, h)
      %ih : {1n+ap == 1n+_ : Nat}
      {==}

def ar_is_ne_self(+a: Nat) -> {Nat.is_ne(a, a) == False{} : Bool}:
  match a:
    case 0n: {==}
    case 1n+ap: ar_is_ne_self(ap)

def ar_gt0_not_eq0(+n: Nat, h: {Nat.is_gt(n, 0n) == True{} : Bool}) -> {Nat.is_eq(n, 0n) == False{} : Bool}:
  match n:
    case 0n:
      L.bool_absurd({True{} == False{} : Bool}, h)
    case 1n+np:
      {==}

def ar_mul_add1_r(+q: Nat, +d: Nat) -> {Nat.mul(Nat.add(q, 1n), d) == Nat.add(Nat.mul(q, d), d) : Nat}:
  %Equal.sym(Nat, Nat.mul(Nat.add(q, 1n), d), Nat.add(Nat.mul(q, d), Nat.mul(1n, d)), L.nat_mul_add_dist_r(q, 1n, d)) : {_ == Nat.add(Nat.mul(q, d), d) : Nat}
  %Equal.sym(Nat, Nat.add(d, 0n), d, L.nat_add_zero_r(d)) : {Nat.add(Nat.mul(q, d), _) == Nat.add(Nat.mul(q, d), d) : Nat}
  {==}

def ar_nat_div_mono_aux(
  +a: Nat,
  +b: Nat,
  +dp: Nat,
  h: {Nat.is_le(a, b) == True{} : Bool},
  c: Bool,
  ec: {c == Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) : Bool}
) -> {Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) == True{} : Bool}:
  match c:
    case True{}:
      Equal.sym(Bool, True{}, Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)), ec)
    case False{}:
      +d = {1n+dp : Nat}
      +qa = Nat.div(a, d)
      +qb = Nat.div(b, d)
      +hlt = G.g_nat_not_le_imp_lt(qa, qb, Equal.sym(Bool, False{}, Nat.is_le(qa, qb), ec))
      +hsle = G.g_nat_lt_imp_succ_le(qb, qa, hlt)
      +h1 = L.nat_mul_le_mono_r(Nat.add(qb, 1n), qa, d, hsle)
      +h2 = L.nat_le_trans(Nat.mul(Nat.add(qb, 1n), d), Nat.mul(qa, d), a, h1, L.nat_align_down_le(a, dp))
      +h3 = L.nat_le_trans(Nat.mul(Nat.add(qb, 1n), d), a, b, h2, h)
      +hdist = ar_mul_add1_r(qb, d)
      +h4 = ar_le_subst_l(Nat.mul(Nat.add(qb, 1n), d), Nat.add(Nat.mul(qb, d), d), b, hdist, h3)
      +h5 = L.nat_le_subst_r(Nat.add(Nat.mul(qb, d), d), b, Nat.add(Nat.mul(qb, d), Nat.mod(b, d)), Equal.sym(Nat, Nat.add(Nat.mul(qb, d), Nat.mod(b, d)), b, L.nat_div_mod_r(b, dp)), h4)
      +hlt_b = L.nat_add_lt_l(Nat.mul(qb, d), Nat.mod(b, d), d, L.nat_mod_lt(b, dp))
      Empty.absurd({Nat.is_le(qa, qb) == True{} : Bool}, L.nat_lt_not_le(Nat.add(Nat.mul(qb, d), Nat.mod(b, d)), Nat.add(Nat.mul(qb, d), d), hlt_b, h5))

def ar_nat_div_mono(+a: Nat, +b: Nat, +dp: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)) == True{} : Bool}:
  ar_nat_div_mono_aux(a, b, dp, h, Nat.is_le(Nat.div(a, 1n+dp), Nat.div(b, 1n+dp)), {==})

def ar_assoc_swap(+q: Nat, +b: Nat, +c: Nat) -> {Nat.mul(Nat.mul(q, b), c) == Nat.mul(Nat.mul(q, c), b) : Nat}:
  %Equal.sym(Nat, Nat.mul(Nat.mul(q, b), c), Nat.mul(q, Nat.mul(b, c)), L.nat_mul_assoc(q, b, c)) : {_ == Nat.mul(Nat.mul(q, c), b) : Nat}
  %Equal.sym(Nat, Nat.mul(b, c), Nat.mul(c, b), L.nat_mul_comm(b, c)) : {Nat.mul(q, _) == Nat.mul(Nat.mul(q, c), b) : Nat}
  %L.nat_mul_assoc(q, c, b) : {_ == Nat.mul(Nat.mul(q, c), b) : Nat}
  {==}

def ar_mul_comm_div(+q: Nat, +bp: Nat, +bits: Nat) -> {Nat.mul(Nat.div(Nat.mul(Nat.mul(q, 1n+bp), bits), 1n+bp), 1n+bp) == Nat.mul(Nat.mul(q, 1n+bp), bits) : Nat}:
  +b = {1n+bp : Nat}
  +e1 = ar_assoc_swap(q, b, bits)
  %Equal.sym(Nat, Nat.mul(Nat.mul(q, b), bits), Nat.mul(Nat.mul(q, bits), b), e1) : {Nat.mul(Nat.div(_, b), b) == _ : Nat}
  %Equal.sym(Nat, Nat.div(Nat.mul(Nat.mul(q, bits), b), b), Nat.mul(q, bits), L.nat_div_mul(Nat.mul(q, bits), bp)) : {Nat.mul(_, b) == Nat.mul(Nat.mul(q, bits), b) : Nat}
  {==}

def ar_mod_zero_mul_div(+n: Nat, +dp: Nat, h: {Nat.is_eq(Nat.mod(n, 1n+dp), 0n) == True{} : Bool}) -> {Nat.mul(Nat.div(n, 1n+dp), 1n+dp) == n : Nat}:
  +d = {1n+dp : Nat}
  +hm = ar_is_eq_true(Nat.mod(n, d), 0n, h)
  %L.nat_add_zero_r(Nat.mul(Nat.div(n, d), d)) : {_ == n : Nat}
  %hm : {Nat.add(Nat.mul(Nat.div(n, d), d), _) == n : Nat}
  L.nat_div_mod_r(n, dp)

def ar_group_case64(+g: Nat, b: Bool, eb: {b == Nat.is_eq(g, 64n) : Bool}, h: {Bool.or(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n)) == True{} : Bool}) -> {Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))) == True{} : Bool}:
  match b:
    case True{}:
      +eg = ar_is_eq_true(g, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g, 64n), eb))
      %Equal.sym(Nat, g, 64n, eg) : {Bool.and(Nat.is_le(32n, _), Bool.and(Nat.is_le(_, 128n), Nat.is_eq(Nat.mod(128n, _), 0n))) == True{} : Bool}
      {==}
    case False{}:
      +h128 = ar_or_skip(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g, 64n), eb), h)
      +eg = ar_is_eq_true(g, 128n, h128)
      %Equal.sym(Nat, g, 128n, eg) : {Bool.and(Nat.is_le(32n, _), Bool.and(Nat.is_le(_, 128n), Nat.is_eq(Nat.mod(128n, _), 0n))) == True{} : Bool}
      {==}

def ar_group_case32(+g: Nat, b: Bool, eb: {b == Nat.is_eq(g, 32n) : Bool}, h: {ar_group_ok(g) == True{} : Bool}) -> {Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))) == True{} : Bool}:
  match b:
    case True{}:
      +eg = ar_is_eq_true(g, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g, 32n), eb))
      %Equal.sym(Nat, g, 32n, eg) : {Bool.and(Nat.is_le(32n, _), Bool.and(Nat.is_le(_, 128n), Nat.is_eq(Nat.mod(128n, _), 0n))) == True{} : Bool}
      {==}
    case False{}:
      ar_group_case64(g, Nat.is_eq(g, 64n), {==}, ar_or_skip(Nat.is_eq(g, 32n), Bool.or(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g, 32n), eb), h))

def ar_group_pos_div(+g: Nat, h: {ar_group_ok(g) == True{} : Bool}) -> {Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))) == True{} : Bool}:
  ar_group_case32(g, Nat.is_eq(g, 32n), {==}, h)

def ar_le32_gt0(+g: Nat, h: {Nat.is_le(32n, g) == True{} : Bool}) -> {Nat.is_gt(g, 0n) == True{} : Bool}:
  match g:
    case 0n:
      L.bool_absurd({False{} == True{} : Bool}, h)
    case 1n+gp:
      {==}

def ar_bits_range_34(+bits: Nat, b3: Bool, e3: {b3 == Nat.is_eq(bits, 3n) : Bool}, h: {Bool.or(Nat.is_eq(bits, 3n), Nat.is_eq(bits, 4n)) == True{} : Bool}) -> {Bool.or(Nat.is_lt(bits, 2n), Nat.is_lt(4n, bits)) == False{} : Bool}:
  match b3:
    case True{}:
      +eq = ar_is_eq_true(bits, 3n, Equal.sym(Bool, True{}, Nat.is_eq(bits, 3n), e3))
      %Equal.sym(Nat, bits, 3n, eq) : {Bool.or(Nat.is_lt(_, 2n), Nat.is_lt(4n, _)) == False{} : Bool}
      {==}
    case False{}:
      +h4 = ar_or_skip(Nat.is_eq(bits, 3n), Nat.is_eq(bits, 4n), Equal.sym(Bool, False{}, Nat.is_eq(bits, 3n), e3), h)
      +eq = ar_is_eq_true(bits, 4n, h4)
      %Equal.sym(Nat, bits, 4n, eq) : {Bool.or(Nat.is_lt(_, 2n), Nat.is_lt(4n, _)) == False{} : Bool}
      {==}

def ar_bits_range_aux(+bits: Nat, b2: Bool, e2: {b2 == Nat.is_eq(bits, 2n) : Bool}, h: {ar_bits_ok(bits) == True{} : Bool}) -> {Bool.or(Nat.is_lt(bits, 2n), Nat.is_lt(4n, bits)) == False{} : Bool}:
  match b2:
    case True{}:
      +eq = ar_is_eq_true(bits, 2n, Equal.sym(Bool, True{}, Nat.is_eq(bits, 2n), e2))
      %Equal.sym(Nat, bits, 2n, eq) : {Bool.or(Nat.is_lt(_, 2n), Nat.is_lt(4n, _)) == False{} : Bool}
      {==}
    case False{}:
      +h34 = ar_or_skip(Nat.is_eq(bits, 2n), Bool.or(Nat.is_eq(bits, 3n), Nat.is_eq(bits, 4n)), Equal.sym(Bool, False{}, Nat.is_eq(bits, 2n), e2), h)
      ar_bits_range_34(bits, Nat.is_eq(bits, 3n), {==}, h34)

def ar_bits_in_sub4_range_go(+bits: Nat, ok: Bool, eok: {ok == ar_bits_ok(bits) : Bool}) -> {Bool.and(ok, Bool.or(Nat.is_lt(bits, 2n), Nat.is_lt(4n, bits))) == False{} : Bool}:
  match ok:
    case False{}:
      {==}
    case True{}:
      ar_bits_range_aux(bits, Nat.is_eq(bits, 2n), {==}, Equal.sym(Bool, True{}, ar_bits_ok(bits), eok))

def ar_group_divides_vec_go(+g: Nat, ok: Bool, eok: {ok == ar_group_ok(g) : Bool}) -> {Bool.and(ok, Bool.not(Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))))) == False{} : Bool}:
  match ok:
    case False{}:
      {==}
    case True{}:
      +h = ar_group_pos_div(g, Equal.sym(Bool, True{}, ar_group_ok(g), eok))
      %Equal.sym(Bool, Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))), True{}, h) : {Bool.not(_) == False{} : Bool}
      {==}

def ar_cols_over_cap_finish(+d0: Nat, +g: Nat, +cap: Nat, hf: {Nat.is_le(d0, cap) == False{} : Bool}) -> {ar_cols_ok(d0, g, cap) == False{} : Bool}:
  %Equal.sym(Bool, Nat.is_le(d0, cap), False{}, hf) : {Bool.and(Bool.and(Nat.is_gt(d0, 0n), _), Bool.and(Nat.is_eq(Nat.mod(d0, 512n), 0n), Bool.and(ar_group_ok(g), Nat.is_eq(Nat.mod(d0, g), 0n)))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_gt(d0, 0n), False{}), False{}, ar_and_false_r(Nat.is_gt(d0, 0n))) : {Bool.and(_, Bool.and(Nat.is_eq(Nat.mod(d0, 512n), 0n), Bool.and(ar_group_ok(g), Nat.is_eq(Nat.mod(d0, g), 0n)))) == False{} : Bool}
  {==}

def ar_cols_over_cap_go(+d0: Nat, +g: Nat, +cap: Nat, lt: Bool, elt: {lt == Nat.is_lt(cap, d0) : Bool}) -> {Bool.and(lt, ar_cols_ok(d0, g, cap)) == False{} : Bool}:
  match lt:
    case False{}:
      {==}
    case True{}:
      +hf = L.nat_lt_le_false(cap, d0, Equal.sym(Bool, True{}, Nat.is_lt(cap, d0), elt))
      ar_cols_over_cap_finish(d0, g, cap, hf)

def ar_mul_pos_512(+q: Nat) -> {Nat.is_gt(Nat.mul(1n+q, 512n), 0n) == True{} : Bool}:
  {==}

def ar_mod_64_of_512(+k: Nat) -> {Nat.mod(Nat.mul(k, 512n), 64n) == 0n : Nat}:
  %L.nat_mul_assoc(k, 8n, 64n) : {Nat.mod(_, 64n) == 0n : Nat}
  L.nat_mod_mul(Nat.mul(k, 8n), 63n)

def ar_rows_aligned_go(+d1: Nat, b1: Bool, e1: {b1 == Nat.is_gt(d1, 0n) : Bool}, b2: Bool, e2: {b2 == Nat.is_eq(Nat.mod(d1, 8n), 0n) : Bool}) -> {Bool.and(Bool.and(b1, b2), Bool.or(Nat.is_eq(d1, 0n), Nat.is_ne(Nat.mul(Nat.div(d1, 8n), 8n), d1))) == False{} : Bool}:
  match b1 b2:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      +hzero = ar_gt0_not_eq0(d1, Equal.sym(Bool, True{}, Nat.is_gt(d1, 0n), e1))
      +hdiv = ar_mod_zero_mul_div(d1, 7n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(d1, 8n), 0n), e2))
      %Equal.sym(Bool, Nat.is_eq(d1, 0n), False{}, hzero) : {Bool.or(_, Nat.is_ne(Nat.mul(Nat.div(d1, 8n), 8n), d1)) == False{} : Bool}
      %Equal.sym(Nat, Nat.mul(Nat.div(d1, 8n), 8n), d1, hdiv) : {Nat.is_ne(_, d1) == False{} : Bool}
      ar_is_ne_self(d1)

def ar_packed_row_mono_go(+d0: Nat, +b1: Nat, +b2: Nat, le: Bool, ele: {le == Nat.is_le(b1, b2) : Bool}) -> {Bool.and(le, Nat.is_lt(ar_packed_row_bytes(d0, b2), ar_packed_row_bytes(d0, b1))) == False{} : Bool}:
  match le:
    case False{}:
      {==}
    case True{}:
      +hle = L.nat_mul_le_mono_l(d0, b1, b2, Equal.sym(Bool, True{}, Nat.is_le(b1, b2), ele))
      +hd = ar_nat_div_mono(Nat.mul(d0, b1), Nat.mul(d0, b2), 7n, hle)
      L.nat_le_lt_false(ar_packed_row_bytes(d0, b2), ar_packed_row_bytes(d0, b1), hd)

def ar_groups_cover_pos(+d0: Nat, +g: Nat, hpos: {Nat.is_gt(g, 0n) == True{} : Bool}, hmod: {Nat.is_eq(Nat.mod(d0, g), 0n) == True{} : Bool}) -> {Nat.is_ne(Nat.mul(Nat.div(d0, g), g), d0) == False{} : Bool}:
  match g:
    case 0n:
      L.bool_absurd({Nat.is_ne(Nat.mul(Nat.div(d0, 0n), 0n), d0) == False{} : Bool}, hpos)
    case 1n+gp:
      +heq = ar_mod_zero_mul_div(d0, gp, hmod)
      %Equal.sym(Nat, Nat.mul(Nat.div(d0, 1n+gp), 1n+gp), d0, heq) : {Nat.is_ne(_, d0) == False{} : Bool}
      ar_is_ne_self(d0)

def ar_groups_cover_go(+d0: Nat, +g: Nat, c1: Bool, c2: Bool, cg: Bool, ecg: {cg == ar_group_ok(g) : Bool}, cm: Bool, ecm: {cm == Nat.is_eq(Nat.mod(d0, g), 0n) : Bool}) -> {Bool.and(Bool.and(c1, Bool.and(c2, Bool.and(cg, cm))), Nat.is_ne(Nat.mul(ar_groups_per_row(d0, g), g), d0)) == False{} : Bool}:
  match c1 c2 cg cm:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}:
      +hg_info = ar_group_pos_div(g, Equal.sym(Bool, True{}, ar_group_ok(g), ecg))
      +hg_32 = ar_bool_and_elim_l(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n)), hg_info)
      ar_groups_cover_pos(d0, g, ar_le32_gt0(g, hg_32), Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(d0, g), 0n), ecm))

def ar_bits_le4(+bits: Nat, h: {ar_bits_ok(bits) == True{} : Bool}) -> {Nat.is_le(bits, 4n) == True{} : Bool}:
  +hr = ar_bits_range_aux(bits, Nat.is_eq(bits, 2n), {==}, h)
  L.nat_not_lt_imp_le(4n, bits, ar_or_false_r(Nat.is_lt(bits, 2n), Nat.is_lt(4n, bits), hr))

def ar_k512_4(+k: Nat) -> {Nat.mul(Nat.mul(k, 512n), 4n) == Nat.mul(Nat.mul(k, 256n), 8n) : Nat}:
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 512n), 4n), Nat.mul(k, Nat.mul(512n, 4n)), L.nat_mul_assoc(k, 512n, 4n)) : {_ == Nat.mul(Nat.mul(k, 256n), 8n) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 256n), 8n), Nat.mul(k, Nat.mul(256n, 8n)), L.nat_mul_assoc(k, 256n, 8n)) : {Nat.mul(k, 2048n) == _ : Nat}
  {==}

def ar_packed_512_4(+k: Nat) -> {ar_packed_row_bytes(Nat.mul(k, 512n), 4n) == Nat.mul(k, 256n) : Nat}:
  +e1 = ar_k512_4(k)
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 512n), 4n), Nat.mul(Nat.mul(k, 256n), 8n), e1) : {Nat.div(_, 8n) == Nat.mul(k, 256n) : Nat}
  L.nat_div_mul(Nat.mul(k, 256n), 7n)

def ar_groups_le16_c64(+k: Nat, +g: Nat, b: Bool, eb: {b == Nat.is_eq(g, 64n) : Bool}, h: {Bool.or(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n)) == True{} : Bool}) -> {Nat.is_le(Nat.div(Nat.mul(k, 512n), g), Nat.mul(k, 16n)) == True{} : Bool}:
  match b:
    case True{}:
      +eg = ar_is_eq_true(g, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g, 64n), eb))
      %Equal.sym(Nat, g, 64n, eg) : {Nat.is_le(Nat.div(Nat.mul(k, 512n), _), Nat.mul(k, 16n)) == True{} : Bool}
      %L.nat_mul_assoc(k, 8n, 64n) : {Nat.is_le(Nat.div(_, 64n), Nat.mul(k, 16n)) == True{} : Bool}
      %Equal.sym(Nat, Nat.div(Nat.mul(Nat.mul(k, 8n), 64n), 64n), Nat.mul(k, 8n), L.nat_div_mul(Nat.mul(k, 8n), 63n)) : {Nat.is_le(_, Nat.mul(k, 16n)) == True{} : Bool}
      L.nat_mul_le_mono_l(k, 8n, 16n, {==})
    case False{}:
      +h128 = ar_or_skip(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g, 64n), eb), h)
      +eg = ar_is_eq_true(g, 128n, h128)
      %Equal.sym(Nat, g, 128n, eg) : {Nat.is_le(Nat.div(Nat.mul(k, 512n), _), Nat.mul(k, 16n)) == True{} : Bool}
      %L.nat_mul_assoc(k, 4n, 128n) : {Nat.is_le(Nat.div(_, 128n), Nat.mul(k, 16n)) == True{} : Bool}
      %Equal.sym(Nat, Nat.div(Nat.mul(Nat.mul(k, 4n), 128n), 128n), Nat.mul(k, 4n), L.nat_div_mul(Nat.mul(k, 4n), 127n)) : {Nat.is_le(_, Nat.mul(k, 16n)) == True{} : Bool}
      L.nat_mul_le_mono_l(k, 4n, 16n, {==})

def ar_groups_le16_c32(+k: Nat, +g: Nat, b: Bool, eb: {b == Nat.is_eq(g, 32n) : Bool}, h: {ar_group_ok(g) == True{} : Bool}) -> {Nat.is_le(Nat.div(Nat.mul(k, 512n), g), Nat.mul(k, 16n)) == True{} : Bool}:
  match b:
    case True{}:
      +eg = ar_is_eq_true(g, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g, 32n), eb))
      %Equal.sym(Nat, g, 32n, eg) : {Nat.is_le(Nat.div(Nat.mul(k, 512n), _), Nat.mul(k, 16n)) == True{} : Bool}
      %L.nat_mul_assoc(k, 16n, 32n) : {Nat.is_le(Nat.div(_, 32n), Nat.mul(k, 16n)) == True{} : Bool}
      %Equal.sym(Nat, Nat.div(Nat.mul(Nat.mul(k, 16n), 32n), 32n), Nat.mul(k, 16n), L.nat_div_mul(Nat.mul(k, 16n), 31n)) : {Nat.is_le(_, Nat.mul(k, 16n)) == True{} : Bool}
      L.nat_le_refl(Nat.mul(k, 16n))
    case False{}:
      ar_groups_le16_c64(k, g, Nat.is_eq(g, 64n), {==}, ar_or_skip(Nat.is_eq(g, 32n), Bool.or(Nat.is_eq(g, 64n), Nat.is_eq(g, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g, 32n), eb), h))

def ar_groups_le_16(+k: Nat, +g: Nat, h: {ar_group_ok(g) == True{} : Bool}) -> {Nat.is_le(ar_groups_per_row(Nat.mul(k, 512n), g), Nat.mul(k, 16n)) == True{} : Bool}:
  ar_groups_le16_c32(k, g, Nat.is_eq(g, 32n), {==}, h)

def ar_lhs_304(+k: Nat, +d1: Nat) -> {Nat.add(Nat.mul(Nat.mul(k, 256n), d1), Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(k, 16n), d1)), Nat.mul(Nat.mul(k, 16n), d1))) == Nat.mul(Nat.mul(k, d1), 304n) : Nat}:
  +p = Nat.mul(k, d1)
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 256n), d1), Nat.mul(p, 256n), ar_assoc_swap(k, 256n, d1)) : {Nat.add(_, Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(k, 16n), d1)), Nat.mul(Nat.mul(k, 16n), d1))) == Nat.mul(p, 304n) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 16n), d1), Nat.mul(p, 16n), ar_assoc_swap(k, 16n, d1)) : {Nat.add(Nat.mul(p, 256n), Nat.add(Nat.mul(2n, _), _)) == Nat.mul(p, 304n) : Nat}
  %Equal.sym(Nat, Nat.mul(2n, Nat.mul(p, 16n)), Nat.mul(Nat.mul(p, 16n), 2n), L.nat_mul_comm(2n, Nat.mul(p, 16n))) : {Nat.add(Nat.mul(p, 256n), Nat.add(_, Nat.mul(p, 16n))) == Nat.mul(p, 304n) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(p, 16n), 2n), Nat.mul(p, 32n), L.nat_mul_assoc(p, 16n, 2n)) : {Nat.add(Nat.mul(p, 256n), Nat.add(_, Nat.mul(p, 16n))) == Nat.mul(p, 304n) : Nat}
  %L.nat_mul_add_dist_l(p, 32n, 16n) : {Nat.add(Nat.mul(p, 256n), _) == Nat.mul(p, 304n) : Nat}
  %L.nat_mul_add_dist_l(p, 256n, 48n) : {_ == Nat.mul(p, 304n) : Nat}
  {==}

def ar_rhs_1024(+k: Nat, +d1: Nat) -> {Nat.mul(2n, Nat.mul(Nat.mul(k, 512n), d1)) == Nat.mul(Nat.mul(k, d1), 1024n) : Nat}:
  +p = Nat.mul(k, d1)
  %Equal.sym(Nat, Nat.mul(Nat.mul(k, 512n), d1), Nat.mul(p, 512n), ar_assoc_swap(k, 512n, d1)) : {Nat.mul(2n, _) == Nat.mul(p, 1024n) : Nat}
  %Equal.sym(Nat, Nat.mul(2n, Nat.mul(p, 512n)), Nat.mul(Nat.mul(p, 512n), 2n), L.nat_mul_comm(2n, Nat.mul(p, 512n))) : {_ == Nat.mul(p, 1024n) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(p, 512n), 2n), Nat.mul(p, 1024n), L.nat_mul_assoc(p, 512n, 2n)) : {_ == Nat.mul(p, 1024n) : Nat}
  {==}

def ar_mul_succ_pos(+kp: Nat, +rp: Nat) -> {Nat.is_gt(Nat.mul(1n+kp, 1n+rp), 0n) == True{} : Bool}:
  {==}

def ar_mul_lt_succ(+p: Nat, +a: Nat, +b: Nat, hp: {Nat.is_gt(p, 0n) == True{} : Bool}, hab: {Nat.is_lt(a, b) == True{} : Bool}, hle_ab: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_lt(Nat.mul(p, a), Nat.mul(p, b)) == True{} : Bool}:
  match p:
    case 0n:
      L.bool_absurd({Nat.is_lt(0n, 0n) == True{} : Bool}, hp)
    case 1n+pp:
      +hle = L.nat_mul_le_mono_l(pp, a, b, hle_ab)
      L.nat_add_lt_le_mono(a, b, Nat.mul(pp, a), Nat.mul(pp, b), hab, hle)

def ar_304_lt_1024(+q: Nat, +r: Nat) -> {Nat.is_lt(Nat.add(Nat.mul(Nat.mul(1n+q, 256n), 1n+r), Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 16n), 1n+r)), Nat.mul(Nat.mul(1n+q, 16n), 1n+r))), Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 512n), 1n+r))) == True{} : Bool}:
  +k = {1n+q : Nat}
  +d1 = {1n+r : Nat}
  +el = ar_lhs_304(k, d1)
  +er = ar_rhs_1024(k, d1)
  %Equal.sym(Nat, Nat.add(Nat.mul(Nat.mul(k, 256n), d1), Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(k, 16n), d1)), Nat.mul(Nat.mul(k, 16n), d1))), Nat.mul(Nat.mul(k, d1), 304n), el) : {Nat.is_lt(_, Nat.mul(2n, Nat.mul(Nat.mul(k, 512n), d1))) == True{} : Bool}
  %Equal.sym(Nat, Nat.mul(2n, Nat.mul(Nat.mul(k, 512n), d1)), Nat.mul(Nat.mul(k, d1), 1024n), er) : {Nat.is_lt(Nat.mul(Nat.mul(k, d1), 304n), _) == True{} : Bool}
  ar_mul_lt_succ(Nat.mul(k, d1), 304n, 1024n, ar_mul_succ_pos(q, r), {==}, {==})

def ar_two_plus_one(+a: Nat) -> {Nat.add(Nat.mul(2n, a), a) == Nat.mul(3n, a) : Nat}:
  %Equal.sym(Nat, Nat.add(a, 0n), a, L.nat_add_zero_r(a)) : {Nat.add(Nat.add(a, _), a) == Nat.add(a, Nat.add(a, _)) : Nat}
  L.nat_add_assoc(a, a, a)

def ar_meta_le(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.is_le(Nat.add(Nat.mul(2n, a), a), Nat.add(Nat.mul(2n, b), b)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.mul(2n, a), a), Nat.mul(3n, a), ar_two_plus_one(a)) : {Nat.is_le(_, Nat.add(Nat.mul(2n, b), b)) == True{} : Bool}
  %Equal.sym(Nat, Nat.add(Nat.mul(2n, b), b), Nat.mul(3n, b), ar_two_plus_one(b)) : {Nat.is_le(Nat.mul(3n, a), _) == True{} : Bool}
  L.nat_mul_le_mono_l(3n, a, b, h)

def ar_mat_below_go(
  +q: Nat,
  +r: Nat,
  +bits: Nat,
  +g: Nat,
  hb: Bool,
  ehb: {hb == ar_bits_ok(bits) : Bool},
  hg: Bool,
  ehg: {hg == ar_group_ok(g) : Bool}
) -> {Bool.and(Bool.and(hb, hg), Nat.is_le(Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 512n), 1n+r)), ar_mat_bytes(Nat.mul(1n+q, 512n), 1n+r, bits, g))) == False{} : Bool}:
  match hb hg:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      +d0 = Nat.mul(1n+q, 512n)
      +d1 = {1n+r : Nat}
      +hb4 = ar_bits_le4(bits, Equal.sym(Bool, True{}, ar_bits_ok(bits), ehb))
      +hcode_row = L.nat_le_subst_r(
        ar_packed_row_bytes(d0, bits),
        ar_packed_row_bytes(d0, 4n),
        Nat.mul(1n+q, 256n),
        ar_packed_512_4(1n+q),
        ar_nat_div_mono(Nat.mul(d0, bits), Nat.mul(d0, 4n), 7n, L.nat_mul_le_mono_l(d0, bits, 4n, hb4))
      )
      +hgrp_row = ar_groups_le_16(1n+q, g, Equal.sym(Bool, True{}, ar_group_ok(g), ehg))
      +hcode = L.nat_mul_le_mono_r(ar_packed_row_bytes(d0, bits), Nat.mul(1n+q, 256n), d1, hcode_row)
      +hzero = L.nat_mul_le_mono_r(ar_groups_per_row(d0, g), Nat.mul(1n+q, 16n), d1, hgrp_row)
      +hmeta = ar_meta_le(Nat.mul(ar_groups_per_row(d0, g), d1), Nat.mul(Nat.mul(1n+q, 16n), d1), hzero)
      +htot = L.nat_add_le_mono(
        ar_mat_codes_bytes(d0, d1, bits),
        Nat.mul(Nat.mul(1n+q, 256n), d1),
        Nat.add(ar_mat_scales_bytes(d0, d1, g), ar_mat_zeros_bytes(d0, d1, g)),
        Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 16n), d1)), Nat.mul(Nat.mul(1n+q, 16n), d1)),
        hcode,
        hmeta
      )
      +hlt = L.nat_le_lt_trans(
        ar_mat_bytes(d0, d1, bits, g),
        Nat.add(Nat.mul(Nat.mul(1n+q, 256n), d1), Nat.add(Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 16n), d1)), Nat.mul(Nat.mul(1n+q, 16n), d1))),
        Nat.mul(2n, Nat.mul(d0, d1)),
        htot,
        ar_304_lt_1024(q, r)
      )
      L.nat_lt_le_false(ar_mat_bytes(d0, d1, bits, g), Nat.mul(2n, Nat.mul(d0, d1)), hlt)

def ar_mat_le_of_bits(+d0: Nat, +d1: Nat, +b1: Nat, +b2: Nat, +g: Nat, h: {Nat.is_le(b1, b2) == True{} : Bool}) -> {Nat.is_le(ar_mat_bytes(d0, d1, b1, g), ar_mat_bytes(d0, d1, b2, g)) == True{} : Bool}:
  +hrow = ar_nat_div_mono(Nat.mul(d0, b1), Nat.mul(d0, b2), 7n, L.nat_mul_le_mono_l(d0, b1, b2, h))
  +hc = L.nat_mul_le_mono_r(ar_packed_row_bytes(d0, b1), ar_packed_row_bytes(d0, b2), d1, hrow)
  +meta = Nat.add(ar_mat_scales_bytes(d0, d1, g), ar_mat_zeros_bytes(d0, d1, g))
  L.nat_add_le_mono(ar_mat_codes_bytes(d0, d1, b1), ar_mat_codes_bytes(d0, d1, b2), meta, meta, hc, L.nat_le_refl(meta))

def ar_mat_mono_go(+d0: Nat, +d1: Nat, +b1: Nat, +b2: Nat, +g: Nat, le: Bool, ele: {le == Nat.is_le(b1, b2) : Bool}) -> {Bool.and(le, Nat.is_lt(ar_mat_bytes(d0, d1, b2, g), ar_mat_bytes(d0, d1, b1, g))) == False{} : Bool}:
  match le:
    case False{}:
      {==}
    case True{}:
      +hm = ar_mat_le_of_bits(d0, d1, b1, b2, g, Equal.sym(Bool, True{}, Nat.is_le(b1, b2), ele))
      L.nat_le_lt_false(ar_mat_bytes(d0, d1, b2, g), ar_mat_bytes(d0, d1, b1, g), hm)

def ar_layer_mono_go(
  +ne: Nat, +h: Nat, +f: Nat, +b12a: Nat, +b12b: Nat, +g12: Nat, +b3a: Nat, +b3b: Nat, +g3: Nat,
  c1: Bool, ec1: {c1 == Nat.is_le(b12a, b12b) : Bool},
  c2: Bool, ec2: {c2 == Nat.is_le(b3a, b3b) : Bool}
) -> {Bool.and(Bool.and(c1, c2), Nat.is_lt(ar_layer_bytes(ne, h, f, b12b, g12, b3b, g3), ar_layer_bytes(ne, h, f, b12a, g12, b3a, g3))) == False{} : Bool}:
  match c1 c2:
    case False{} _:
      {==}
    case True{} False{}:
      {==}
    case True{} True{}:
      +h12 = ar_mat_le_of_bits(h, Nat.mul(2n, f), b12a, b12b, g12, Equal.sym(Bool, True{}, Nat.is_le(b12a, b12b), ec1))
      +h3 = ar_mat_le_of_bits(f, h, b3a, b3b, g3, Equal.sym(Bool, True{}, Nat.is_le(b3a, b3b), ec2))
      +hsum = L.nat_add_le_mono(
        ar_mat_bytes(h, Nat.mul(2n, f), b12a, g12),
        ar_mat_bytes(h, Nat.mul(2n, f), b12b, g12),
        ar_mat_bytes(f, h, b3a, g3),
        ar_mat_bytes(f, h, b3b, g3),
        h12,
        h3
      )
      +hlay = L.nat_mul_le_mono_l(ne, Nat.add(ar_mat_bytes(h, Nat.mul(2n, f), b12a, g12), ar_mat_bytes(f, h, b3a, g3)), Nat.add(ar_mat_bytes(h, Nat.mul(2n, f), b12b, g12), ar_mat_bytes(f, h, b3b, g3)), hsum)
      L.nat_le_lt_false(ar_layer_bytes(ne, h, f, b12b, g12, b3b, g3), ar_layer_bytes(ne, h, f, b12a, g12, b3a, g3), hlay)

def ar_hot_budget_go(
  +l: Nat, +ne: Nat, +eb: Nat, +base: Nat, +budget: Nat, +s: Nat,
  c1: Bool, c2: Bool, c3: Bool, cf: Bool,
  ecf: {cf == Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget) : Bool}
) -> {Bool.and(Nat.is_gt(ar_hot_pick(Bool.and(c1, Bool.and(c2, Bool.and(c3, cf))), s), 0n), Bool.not(ar_plan_fits(base, 0n, Nat.mul(Nat.mul(l, ar_hot_pick(Bool.and(c1, Bool.and(c2, Bool.and(c3, cf))), s)), eb), budget))) == False{} : Bool}:
  match c1 c2 c3 cf:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}:
      +hf = Equal.sym(Bool, True{}, Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget), ecf)
      %Equal.sym(Bool, Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget), True{}, hf) : {Bool.and(Nat.is_gt(s, 0n), Bool.not(_)) == False{} : Bool}
      ar_and_false_r(Nat.is_gt(s, 0n))

def ar_hot_pass_go(
  +need: Nat, +s: Nat,
  c1: Bool, c2: Bool, cn: Bool, ecn: {cn == Nat.is_le(need, s) : Bool}, c3: Bool
) -> {Bool.and(Nat.is_gt(ar_hot_pick(Bool.and(c1, Bool.and(Bool.and(c2, cn), c3)), s), 0n), Nat.is_lt(ar_hot_pick(Bool.and(c1, Bool.and(Bool.and(c2, cn), c3)), s), need)) == False{} : Bool}:
  match c1 c2 cn c3:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}:
      +hl = L.nat_le_lt_false(s, need, Equal.sym(Bool, True{}, Nat.is_le(need, s), ecn))
      %Equal.sym(Bool, Nat.is_lt(s, need), False{}, hl) : {Bool.and(Nat.is_gt(s, 0n), _) == False{} : Bool}
      ar_and_false_r(Nat.is_gt(s, 0n))

def ar_hot_cap_go(
  +l: Nat, +ne: Nat, +eb: Nat, +base: Nat, +budget: Nat, +cap: Nat,
  +s: Nat, ok: Bool, es: {s == ar_hot_room(l, ne, eb, base, budget, cap) : Nat}
) -> {Bool.and(Nat.is_le(ar_hot_pick(ok, s), ne), Nat.is_le(ar_hot_pick(ok, s), cap)) == True{} : Bool}:
  match ok:
    case False{}:
      %Equal.sym(Bool, Nat.is_le(0n, ne), True{}, L.nat_le_zero(ne)) : {Bool.and(_, Nat.is_le(0n, cap)) == True{} : Bool}
      L.nat_le_zero(cap)
    case True{}:
      +q = Nat.div(Nat.sub(budget, base), Nat.mul(l, eb))
      +hne = L.nat_le_trans(Nat.min(q, Nat.min(ne, cap)), Nat.min(ne, cap), ne, L.nat_min_le_r(q, Nat.min(ne, cap)), L.nat_min_le_l(ne, cap))
      +hcap = L.nat_le_trans(Nat.min(q, Nat.min(ne, cap)), Nat.min(ne, cap), cap, L.nat_min_le_r(q, Nat.min(ne, cap)), L.nat_min_le_r(ne, cap))
      %Equal.sym(Nat, s, ar_hot_room(l, ne, eb, base, budget, cap), es) : {Bool.and(Nat.is_le(_, ne), Nat.is_le(_, cap)) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(Nat.min(q, Nat.min(ne, cap)), ne), True{}, hne) : {Bool.and(_, Nat.is_le(Nat.min(q, Nat.min(ne, cap)), cap)) == True{} : Bool}
      hcap

def ar_mul_pos_succ(+lp: Nat, +ebp: Nat) -> {Nat.is_gt(Nat.mul(1n+lp, 1n+ebp), 0n) == True{} : Bool}:
  {==}

def ar_swap_l_need_eb(+l: Nat, +need: Nat, +eb: Nat) -> {Nat.mul(Nat.mul(l, need), eb) == Nat.mul(need, Nat.mul(l, eb)) : Nat}:
  %Equal.sym(Nat, Nat.mul(l, need), Nat.mul(need, l), L.nat_mul_comm(l, need)) : {Nat.mul(_, eb) == Nat.mul(need, Nat.mul(l, eb)) : Nat}
  L.nat_mul_assoc(need, l, eb)

def ar_div_mul_pos(+q: Nat, +d: Nat, h: {Nat.is_gt(d, 0n) == True{} : Bool}) -> {Nat.div(Nat.mul(q, d), d) == q : Nat}:
  match d:
    case 0n:
      L.bool_absurd({Nat.div(Nat.mul(q, 0n), 0n) == q : Nat}, h)
    case 1n+dp:
      L.nat_div_mul(q, dp)

def ar_div_extra(+l: Nat, +need: Nat, +eb: Nat, hpos: {Nat.is_gt(Nat.mul(l, eb), 0n) == True{} : Bool}) -> {Nat.div(Nat.mul(Nat.mul(l, need), eb), Nat.mul(l, eb)) == need : Nat}:
  +es = ar_swap_l_need_eb(l, need, eb)
  %Equal.sym(Nat, Nat.mul(Nat.mul(l, need), eb), Nat.mul(need, Nat.mul(l, eb)), es) : {Nat.div(_, Nat.mul(l, eb)) == need : Nat}
  ar_div_mul_pos(need, Nat.mul(l, eb), hpos)

def ar_min_add_l(+a: Nat, +b: Nat) -> {Nat.min(a, Nat.add(a, b)) == a : Nat}:
  match a:
    case 0n: {==}
    case 1n+ap:
      %ar_min_add_l(ap, b) : {1n+Nat.min(ap, Nat.add(ap, b)) == 1n+_ : Nat}
      {==}

def ar_room_eq_need(
  +l: Nat, +ne: Nat, +eb: Nat, +base: Nat, +budget: Nat, +cap: Nat, +need: Nat,
  hsub: {Nat.sub(budget, base) == Nat.mul(Nat.mul(l, need), eb) : Nat},
  hdiv: {Nat.div(Nat.mul(Nat.mul(l, need), eb), Nat.mul(l, eb)) == need : Nat},
  hmin_nc: {Nat.min(ne, cap) == ne : Nat},
  hmin_need: {Nat.min(need, ne) == need : Nat}
) -> {ar_hot_room(l, ne, eb, base, budget, cap) == need : Nat}:
  %Equal.sym(Nat, Nat.sub(budget, base), Nat.mul(Nat.mul(l, need), eb), hsub) : {Nat.min(Nat.div(_, Nat.mul(l, eb)), Nat.min(ne, cap)) == need : Nat}
  %Equal.sym(Nat, Nat.div(Nat.mul(Nat.mul(l, need), eb), Nat.mul(l, eb)), need, hdiv) : {Nat.min(_, Nat.min(ne, cap)) == need : Nat}
  %Equal.sym(Nat, Nat.min(ne, cap), ne, hmin_nc) : {Nat.min(need, _) == need : Nat}
  hmin_need

def ar_max_eq_r(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.max(a, b) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+bp: {==}
    case 1n+ap 0n:
      L.bool_absurd({1n+ap == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      +ih = ar_max_eq_r(ap, bp, h)
      %ih : {1n+Nat.max(ap, bp) == 1n+_ : Nat}
      {==}

def ar_max_eq_l(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == False{} : Bool}) -> {Nat.max(a, b) == a : Nat}:
  match a b:
    case 0n 0n:
      L.bool_absurd_tf({0n == 0n : Nat}, h)
    case 0n 1n+bp:
      L.bool_absurd_tf({1n+bp == 0n : Nat}, h)
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp:
      +ih = ar_max_eq_l(ap, bp, h)
      %ih : {1n+Nat.max(ap, bp) == 1n+_ : Nat}
      {==}

def ar_promote_closed_le(
  +b1: Nat, +b2: Nat,
  h1: {ar_bits_ok(b1) == True{} : Bool},
  h2: {ar_bits_ok(b2) == True{} : Bool},
  le: Bool, ele: {le == Nat.is_le(b1, b2) : Bool}
) -> {Bool.not(ar_bits_ok(Nat.max(b1, b2))) == False{} : Bool}:
  match le:
    case True{}:
      +em = ar_max_eq_r(b1, b2, Equal.sym(Bool, True{}, Nat.is_le(b1, b2), ele))
      %Equal.sym(Nat, Nat.max(b1, b2), b2, em) : {Bool.not(ar_bits_ok(_)) == False{} : Bool}
      %Equal.sym(Bool, ar_bits_ok(b2), True{}, h2) : {Bool.not(_) == False{} : Bool}
      {==}
    case False{}:
      +em = ar_max_eq_l(b1, b2, Equal.sym(Bool, False{}, Nat.is_le(b1, b2), ele))
      %Equal.sym(Nat, Nat.max(b1, b2), b1, em) : {Bool.not(ar_bits_ok(_)) == False{} : Bool}
      %Equal.sym(Bool, ar_bits_ok(b1), True{}, h1) : {Bool.not(_) == False{} : Bool}
      {==}

def ar_promote_closed_go(
  +b1: Nat, +b2: Nat,
  ok1: Bool, e1: {ok1 == ar_bits_ok(b1) : Bool},
  ok2: Bool, e2: {ok2 == ar_bits_ok(b2) : Bool}
) -> {Bool.and(Bool.and(ok1, ok2), Bool.not(ar_bits_ok(ar_promote_bits(b1, b2)))) == False{} : Bool}:
  match ok1 ok2:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      ar_promote_closed_le(b1, b2, Equal.sym(Bool, True{}, ar_bits_ok(b1), e1), Equal.sym(Bool, True{}, ar_bits_ok(b2), e2), Nat.is_le(b1, b2), {==})

def ar_pg_inner64(+g1: Nat, +g2: Nat, h1: {ar_group_ok(g1) == True{} : Bool}, b: Bool, eb: {b == Nat.is_eq(g2, 64n) : Bool}, h2: {Bool.or(Nat.is_eq(g2, 64n), Nat.is_eq(g2, 128n)) == True{} : Bool}, b1: Bool, eb1: {b1 == Nat.is_eq(g1, 32n) : Bool}, b1b: Bool, eb1b: {b1b == Nat.is_eq(g1, 64n) : Bool}) -> {Bool.not(Bool.and(ar_group_ok(ar_promote_group(g1, g2)), Bool.and(Nat.is_eq(Nat.mod(g1, ar_promote_group(g1, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(g1, g2)), 0n)))) == False{} : Bool}:
  match b b1 b1b:
    case True{} True{} _:
      +eg2 = ar_is_eq_true(g2, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 64n), eb))
      +eg1 = ar_is_eq_true(g1, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 32n), eb1))
      %Equal.sym(Nat, g1, 32n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 64n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(32n, _)), Bool.and(Nat.is_eq(Nat.mod(32n, ar_promote_group(32n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(32n, _)), 0n)))) == False{} : Bool}
      {==}
    case True{} False{} True{}:
      +eg2 = ar_is_eq_true(g2, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 64n), eb))
      +eg1 = ar_is_eq_true(g1, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 64n), eb1b))
      %Equal.sym(Nat, g1, 64n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 64n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(64n, _)), Bool.and(Nat.is_eq(Nat.mod(64n, ar_promote_group(64n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(64n, _)), 0n)))) == False{} : Bool}
      {==}
    case True{} False{} False{}:
      +eg2 = ar_is_eq_true(g2, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 64n), eb))
      +h1r = ar_or_skip(Nat.is_eq(g1, 32n), Bool.or(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g1, 32n), eb1), h1)
      +h1_128 = ar_or_skip(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g1, 64n), eb1b), h1r)
      +eg1 = ar_is_eq_true(g1, 128n, h1_128)
      %Equal.sym(Nat, g1, 128n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 64n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(128n, _)), Bool.and(Nat.is_eq(Nat.mod(128n, ar_promote_group(128n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(128n, _)), 0n)))) == False{} : Bool}
      {==}
    case False{} True{} _:
      +h2_128 = ar_or_skip(Nat.is_eq(g2, 64n), Nat.is_eq(g2, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g2, 64n), eb), h2)
      +eg2 = ar_is_eq_true(g2, 128n, h2_128)
      +eg1 = ar_is_eq_true(g1, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 32n), eb1))
      %Equal.sym(Nat, g1, 32n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 128n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(32n, _)), Bool.and(Nat.is_eq(Nat.mod(32n, ar_promote_group(32n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(32n, _)), 0n)))) == False{} : Bool}
      {==}
    case False{} False{} True{}:
      +h2_128 = ar_or_skip(Nat.is_eq(g2, 64n), Nat.is_eq(g2, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g2, 64n), eb), h2)
      +eg2 = ar_is_eq_true(g2, 128n, h2_128)
      +eg1 = ar_is_eq_true(g1, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 64n), eb1b))
      %Equal.sym(Nat, g1, 64n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 128n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(64n, _)), Bool.and(Nat.is_eq(Nat.mod(64n, ar_promote_group(64n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(64n, _)), 0n)))) == False{} : Bool}
      {==}
    case False{} False{} False{}:
      +h2_128 = ar_or_skip(Nat.is_eq(g2, 64n), Nat.is_eq(g2, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g2, 64n), eb), h2)
      +eg2 = ar_is_eq_true(g2, 128n, h2_128)
      +h1r = ar_or_skip(Nat.is_eq(g1, 32n), Bool.or(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g1, 32n), eb1), h1)
      +h1_128 = ar_or_skip(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g1, 64n), eb1b), h1r)
      +eg1 = ar_is_eq_true(g1, 128n, h1_128)
      %Equal.sym(Nat, g1, 128n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 128n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(128n, _)), Bool.and(Nat.is_eq(Nat.mod(128n, ar_promote_group(128n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(128n, _)), 0n)))) == False{} : Bool}
      {==}

def ar_pg_inner32(+g1: Nat, +g2: Nat, h1: {ar_group_ok(g1) == True{} : Bool}, b: Bool, eb: {b == Nat.is_eq(g2, 32n) : Bool}, h2: {ar_group_ok(g2) == True{} : Bool}, b1: Bool, eb1: {b1 == Nat.is_eq(g1, 32n) : Bool}, b1b: Bool, eb1b: {b1b == Nat.is_eq(g1, 64n) : Bool}) -> {Bool.not(Bool.and(ar_group_ok(ar_promote_group(g1, g2)), Bool.and(Nat.is_eq(Nat.mod(g1, ar_promote_group(g1, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(g1, g2)), 0n)))) == False{} : Bool}:
  match b b1 b1b:
    case True{} True{} _:
      +eg2 = ar_is_eq_true(g2, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 32n), eb))
      +eg1 = ar_is_eq_true(g1, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 32n), eb1))
      %Equal.sym(Nat, g1, 32n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 32n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(32n, _)), Bool.and(Nat.is_eq(Nat.mod(32n, ar_promote_group(32n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(32n, _)), 0n)))) == False{} : Bool}
      {==}
    case True{} False{} True{}:
      +eg2 = ar_is_eq_true(g2, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 32n), eb))
      +eg1 = ar_is_eq_true(g1, 64n, Equal.sym(Bool, True{}, Nat.is_eq(g1, 64n), eb1b))
      %Equal.sym(Nat, g1, 64n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 32n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(64n, _)), Bool.and(Nat.is_eq(Nat.mod(64n, ar_promote_group(64n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(64n, _)), 0n)))) == False{} : Bool}
      {==}
    case True{} False{} False{}:
      +eg2 = ar_is_eq_true(g2, 32n, Equal.sym(Bool, True{}, Nat.is_eq(g2, 32n), eb))
      +h1r = ar_or_skip(Nat.is_eq(g1, 32n), Bool.or(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g1, 32n), eb1), h1)
      +h1_128 = ar_or_skip(Nat.is_eq(g1, 64n), Nat.is_eq(g1, 128n), Equal.sym(Bool, False{}, Nat.is_eq(g1, 64n), eb1b), h1r)
      +eg1 = ar_is_eq_true(g1, 128n, h1_128)
      %Equal.sym(Nat, g1, 128n, eg1) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(_, g2)), Bool.and(Nat.is_eq(Nat.mod(_, ar_promote_group(_, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(_, g2)), 0n)))) == False{} : Bool}
      %Equal.sym(Nat, g2, 32n, eg2) : {Bool.not(Bool.and(ar_group_ok(ar_promote_group(128n, _)), Bool.and(Nat.is_eq(Nat.mod(128n, ar_promote_group(128n, _)), 0n), Nat.is_eq(Nat.mod(_, ar_promote_group(128n, _)), 0n)))) == False{} : Bool}
      {==}
    case False{} _ _:
      +h2r = ar_or_skip(Nat.is_eq(g2, 32n), Bool.or(Nat.is_eq(g2, 64n), Nat.is_eq(g2, 128n)), Equal.sym(Bool, False{}, Nat.is_eq(g2, 32n), eb), h2)
      ar_pg_inner64(g1, g2, h1, Nat.is_eq(g2, 64n), {==}, h2r, Nat.is_eq(g1, 32n), {==}, Nat.is_eq(g1, 64n), {==})

def ar_promote_group_go(+g1: Nat, +g2: Nat, ok1: Bool, e1: {ok1 == ar_group_ok(g1) : Bool}, ok2: Bool, e2: {ok2 == ar_group_ok(g2) : Bool}) -> {Bool.and(Bool.and(ok1, ok2), Bool.not(Bool.and(ar_group_ok(ar_promote_group(g1, g2)), Bool.and(Nat.is_eq(Nat.mod(g1, ar_promote_group(g1, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(g1, g2)), 0n))))) == False{} : Bool}:
  match ok1 ok2:
    case False{} _: {==}
    case True{} False{}: {==}
    case True{} True{}:
      ar_pg_inner32(g1, g2, Equal.sym(Bool, True{}, ar_group_ok(g1), e1), Nat.is_eq(g2, 32n), {==}, Equal.sym(Bool, True{}, ar_group_ok(g2), e2), Nat.is_eq(g1, 32n), {==}, Nat.is_eq(g1, 64n), {==})

def ar_promote_ok_go(
  +sb: Nat, +sg: Nat, +db: Nat, +dg: Nat,
  cb: Bool, cg1: Bool, cg2: Bool, ecg2: {cg2 == ar_group_ok(dg) : Bool},
  cle: Bool, ecle: {cle == Nat.is_le(sb, db) : Bool},
  cmod: Bool, ecmod: {cmod == Nat.is_eq(Nat.mod(sg, dg), 0n) : Bool}
) -> {Bool.and(Bool.and(cb, Bool.and(Bool.and(cg1, cg2), Bool.and(cle, cmod))), Bool.or(Nat.is_lt(db, sb), Nat.is_ne(Nat.mul(Nat.div(sg, dg), dg), sg))) == False{} : Bool}:
  match cb cg1 cg2 cle cmod:
    case False{} _ _ _ _: {==}
    case True{} False{} _ _ _: {==}
    case True{} True{} False{} _ _: {==}
    case True{} True{} True{} False{} _: {==}
    case True{} True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{} True{}:
      +hlt = L.nat_le_lt_false(db, sb, Equal.sym(Bool, True{}, Nat.is_le(sb, db), ecle))
      +hg_info = ar_group_pos_div(dg, Equal.sym(Bool, True{}, ar_group_ok(dg), ecg2))
      +hg_32 = ar_bool_and_elim_l(Nat.is_le(32n, dg), Bool.and(Nat.is_le(dg, 128n), Nat.is_eq(Nat.mod(128n, dg), 0n)), hg_info)
      +hdiv = ar_groups_cover_pos(sg, dg, ar_le32_gt0(dg, hg_32), Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(sg, dg), 0n), ecmod))
      %Equal.sym(Bool, Nat.is_lt(db, sb), False{}, hlt) : {Bool.or(_, Nat.is_ne(Nat.mul(Nat.div(sg, dg), dg), sg)) == False{} : Bool}
      hdiv

def ar_lk_packed_go(is_p: Bool, is_b: Bool) -> {Bool.and(ar_layer_kind_is_packed(ar_layer_kind_pick(is_p, is_b)), Bool.not(is_p)) == False{} : Bool}:
  match is_p is_b:
    case True{} _: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

def ar_bits_ok_lt8(+b: Nat, h: {ar_bits_ok(b) == True{} : Bool}) -> {Nat.is_le(8n, b) == False{} : Bool}:
  +hle4 = ar_bits_le4(b, h)
  L.nat_lt_le_false(b, 8n, L.nat_le_lt_trans(b, 4n, 8n, hle4, {==}))

def ar_lk_bf16_go(
  +b12: Nat, +b3: Nat,
  p12: Bool, ep12: {p12 == ar_bits_ok(b12) : Bool},
  p3: Bool, ep3: {p3 == ar_bits_ok(b3) : Bool}
) -> {Bool.and(ar_layer_kind_is_bf16(ar_layer_kind_pick(Bool.and(p12, p3), Bool.and(Nat.is_le(8n, b12), Nat.is_le(8n, b3)))), Bool.or(p12, p3)) == False{} : Bool}:
  match p12 p3:
    case False{} False{}:
      ar_and_false_r(ar_layer_kind_is_bf16(ar_layer_kind_pick(False{}, Bool.and(Nat.is_le(8n, b12), Nat.is_le(8n, b3)))))
    case True{} True{}:
      {==}
    case True{} False{}:
      +hf = ar_bits_ok_lt8(b12, Equal.sym(Bool, True{}, ar_bits_ok(b12), ep12))
      %Equal.sym(Bool, Nat.is_le(8n, b12), False{}, hf) : {Bool.and(ar_layer_kind_is_bf16(ar_layer_kind_pick(False{}, Bool.and(_, Nat.is_le(8n, b3)))), True{}) == False{} : Bool}
      {==}
    case False{} True{}:
      +hf = ar_bits_ok_lt8(b3, Equal.sym(Bool, True{}, ar_bits_ok(b3), ep3))
      %Equal.sym(Bool, Nat.is_le(8n, b3), False{}, hf) : {Bool.and(ar_layer_kind_is_bf16(ar_layer_kind_pick(False{}, Bool.and(Nat.is_le(8n, b12), _))), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Nat.is_le(8n, b12), False{}), False{}, ar_and_false_r(Nat.is_le(8n, b12))) : {Bool.and(ar_layer_kind_is_bf16(ar_layer_kind_pick(False{}, _)), True{}) == False{} : Bool}
      {==}

def ar_gptq_shape_go(
  +in_f: Nat, +out_f: Nat,
  pi: Bool, epi: {pi == Nat.is_gt(in_f, 0n) : Bool},
  mi: Bool, emi: {mi == Nat.is_eq(Nat.mod(in_f, 32n), 0n) : Bool},
  po: Bool, epo: {po == Nat.is_gt(out_f, 0n) : Bool},
  mo: Bool, emo: {mo == Nat.is_eq(Nat.mod(out_f, 32n), 0n) : Bool}
) -> {Bool.and(Bool.and(Bool.and(pi, mi), Bool.and(po, mo)), Bool.or(Bool.or(Nat.is_eq(in_f, 0n), Nat.is_ne(Nat.mul(Nat.div(in_f, 32n), 32n), in_f)), Bool.or(Nat.is_eq(out_f, 0n), Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f)))) == False{} : Bool}:
  match pi mi po mo:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}:
      +hzi = ar_gt0_not_eq0(in_f, Equal.sym(Bool, True{}, Nat.is_gt(in_f, 0n), epi))
      +hdi = ar_mod_zero_mul_div(in_f, 31n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(in_f, 32n), 0n), emi))
      +hzo = ar_gt0_not_eq0(out_f, Equal.sym(Bool, True{}, Nat.is_gt(out_f, 0n), epo))
      +hdo = ar_mod_zero_mul_div(out_f, 31n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(out_f, 32n), 0n), emo))
      %Equal.sym(Bool, Nat.is_eq(in_f, 0n), False{}, hzi) : {Bool.or(Bool.or(_, Nat.is_ne(Nat.mul(Nat.div(in_f, 32n), 32n), in_f)), Bool.or(Nat.is_eq(out_f, 0n), Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f))) == False{} : Bool}
      %Equal.sym(Nat, Nat.mul(Nat.div(in_f, 32n), 32n), in_f, hdi) : {Bool.or(Nat.is_ne(_, in_f), Bool.or(Nat.is_eq(out_f, 0n), Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f))) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_ne(in_f, in_f), False{}, ar_is_ne_self(in_f)) : {Bool.or(_, Bool.or(Nat.is_eq(out_f, 0n), Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f))) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(out_f, 0n), False{}, hzo) : {Bool.or(_, Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f)) == False{} : Bool}
      %Equal.sym(Nat, Nat.mul(Nat.div(out_f, 32n), 32n), out_f, hdo) : {Nat.is_ne(_, out_f) == False{} : Bool}
      ar_is_ne_self(out_f)

def ar_hot_table_go(
  +ne: Nat, +cap: Nat, +s: Nat,
  c1: Bool, cne: Bool, ecne: {cne == Nat.is_le(ne, cap) : Bool}, c2: Bool, c3: Bool
) -> {Bool.and(Nat.is_gt(ar_hot_pick(Bool.and(c1, Bool.and(Bool.and(cne, c2), c3)), s), 0n), Nat.is_lt(cap, ne)) == False{} : Bool}:
  match c1 cne c2 c3:
    case False{} _ _ _: {==}
    case True{} False{} _ _: {==}
    case True{} True{} False{} _: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} True{} True{}:
      +hl = L.nat_le_lt_false(cap, ne, Equal.sym(Bool, True{}, Nat.is_le(ne, cap), ecne))
      %Equal.sym(Bool, Nat.is_lt(cap, ne), False{}, hl) : {Bool.and(Nat.is_gt(s, 0n), _) == False{} : Bool}
      ar_and_false_r(Nat.is_gt(s, 0n))

def ar_cols_512_go(+d0: Nat, c1: Bool, c512: Bool, e512: {c512 == Nat.is_eq(Nat.mod(d0, 512n), 0n) : Bool}, c3: Bool) -> {Bool.and(Bool.and(c1, Bool.and(c512, c3)), Nat.is_ne(Nat.mul(Nat.div(d0, 512n), 512n), d0)) == False{} : Bool}:
  match c1 c512 c3:
    case False{} _ _: {==}
    case True{} False{} _: {==}
    case True{} True{} False{}: {==}
    case True{} True{} True{}:
      +heq = ar_mod_zero_mul_div(d0, 511n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(d0, 512n), 0n), e512))
      %Equal.sym(Nat, Nat.mul(Nat.div(d0, 512n), 512n), d0, heq) : {Nat.is_ne(_, d0) == False{} : Bool}
      ar_is_ne_self(d0)

# ============================================================================
# 5. Laws and proofs (erased before Rust emission)
# ============================================================================

# promise: every admitted AutoRound expert bitwidth is between 2 and 4 inclusive
# catches: ar_bits_ok accepting 0, 1, or 5+ bits
law ar_bits_in_sub4_range:
  for +bits: Nat
  {Bool.and(ar_bits_ok(bits), Bool.or(Nat.is_lt(bits, 2n), Nat.is_lt(4n, bits))) == False{} : Bool}

def ar_bits_in_sub4_range(bits):
  ar_bits_in_sub4_range_go(bits, ar_bits_ok(bits), {==})

# promise: 4-bit AutoRound expert quantization is admitted
# catches: ar_bits_ok returning constant False or refusing 4-bit experts
law ar_bits_admits_4bit:
  {ar_bits_ok(4n) == True{} : Bool}

def ar_bits_admits_4bit():
  {==}

# promise: every admitted quantization group size is in [32, 128] and divides the 128-lane vector evenly
# catches: ar_group_ok accepting 0, 16, >128, or a group size that does not divide 128
law ar_group_divides_vec:
  for +g: Nat
  {Bool.and(ar_group_ok(g), Bool.not(Bool.and(Nat.is_le(32n, g), Bool.and(Nat.is_le(g, 128n), Nat.is_eq(Nat.mod(128n, g), 0n))))) == False{} : Bool}

def ar_group_divides_vec(g):
  ar_group_divides_vec_go(g, ar_group_ok(g), {==})

# promise: group size 128 is admitted by ar_group_ok
# catches: ar_group_ok returning constant False or refusing group_size 128
law ar_group_admits_128:
  {ar_group_ok(128n) == True{} : Bool}

def ar_group_admits_128():
  {==}

# promise: promoting two bitwidths into a shared stacked tensor never lowers either operand's precision
# catches: ar_promote_bits using Nat.min instead of Nat.max
law ar_promote_bits_covers_both:
  for +b1: Nat
  for +b2: Nat
  {Bool.and(Nat.is_le(b1, ar_promote_bits(b1, b2)), Nat.is_le(b2, ar_promote_bits(b1, b2))) == True{} : Bool}

def ar_promote_bits_covers_both(b1, b2):
  %Equal.sym(Bool, Nat.is_le(b1, Nat.max(b1, b2)), True{}, L.nat_max_ge_l(b1, b2)) : {Bool.and(_, Nat.is_le(b2, Nat.max(b1, b2))) == True{} : Bool}
  L.nat_max_ge_r(b1, b2)

# promise: promoting two admitted bitwidths always yields an admitted bitwidth
# catches: ar_promote_bits using Nat.add instead of Nat.max or adding 1 past 4 bits
law ar_promote_bits_closed:
  for +b1: Nat
  for +b2: Nat
  {Bool.and(Bool.and(ar_bits_ok(b1), ar_bits_ok(b2)), Bool.not(ar_bits_ok(ar_promote_bits(b1, b2)))) == False{} : Bool}

def ar_promote_bits_closed(b1, b2):
  ar_promote_closed_go(b1, b2, ar_bits_ok(b1), {==}, ar_bits_ok(b2), {==})

# promise: promoting two admitted group sizes yields an admitted group size that evenly divides both inputs
# catches: ar_promote_group using Nat.max instead of Nat.min
law ar_promote_group_divides_both:
  for +g1: Nat
  for +g2: Nat
  {Bool.and(Bool.and(ar_group_ok(g1), ar_group_ok(g2)), Bool.not(Bool.and(ar_group_ok(ar_promote_group(g1, g2)), Bool.and(Nat.is_eq(Nat.mod(g1, ar_promote_group(g1, g2)), 0n), Nat.is_eq(Nat.mod(g2, ar_promote_group(g1, g2)), 0n))))) == False{} : Bool}

def ar_promote_group_divides_both(g1, g2):
  ar_promote_group_go(g1, g2, ar_group_ok(g1), {==}, ar_group_ok(g2), {==})

# promise: every admitted source-to-destination promotion preserves bitwidth and subdivides groups exactly
# catches: dropping the src_b <= dst_b or mod(src_g, dst_g) == 0 check in ar_promote_ok
law ar_promote_ok_preserves_precision:
  for +sb: Nat
  for +sg: Nat
  for +db: Nat
  for +dg: Nat
  {Bool.and(ar_promote_ok(sb, sg, db, dg), Bool.or(Nat.is_lt(db, sb), Nat.is_ne(Nat.mul(Nat.div(sg, dg), dg), sg))) == False{} : Bool}

def ar_promote_ok_preserves_precision(sb, sg, db, dg):
  ar_promote_ok_go(
    sb, sg, db, dg,
    Bool.and(ar_bits_ok(sb), ar_bits_ok(db)),
    ar_group_ok(sg),
    ar_group_ok(dg), {==},
    Nat.is_le(sb, db), {==},
    Nat.is_eq(Nat.mod(sg, dg), 0n), {==}
  )

# promise: a layer is classified as packed AutoRound only when both EW12 and EW3 have admitted bitwidths
# catches: ar_layer_kind using Bool.or instead of Bool.and on ar_bits_ok(b12) and ar_bits_ok(b3)
law ar_layer_kind_packed_valid_bits:
  for +b12: Nat
  for +b3: Nat
  {Bool.and(ar_layer_kind_is_packed(ar_layer_kind(b12, b3)), Bool.not(Bool.and(ar_bits_ok(b12), ar_bits_ok(b3)))) == False{} : Bool}

def ar_layer_kind_packed_valid_bits(b12, b3):
  ar_lk_packed_go(Bool.and(ar_bits_ok(b12), ar_bits_ok(b3)), Bool.and(Nat.is_le(8n, b12), Nat.is_le(8n, b3)))

# promise: a layer classified as BF16 fallback never has either matrix at an admitted packed bitwidth
# catches: ar_layer_kind using Bool.or instead of Bool.and for BF16 fallback
law ar_layer_kind_bf16_no_packed_bits:
  for +b12: Nat
  for +b3: Nat
  {Bool.and(ar_layer_kind_is_bf16(ar_layer_kind(b12, b3)), Bool.or(ar_bits_ok(b12), ar_bits_ok(b3))) == False{} : Bool}

def ar_layer_kind_bf16_no_packed_bits(b12, b3):
  ar_lk_bf16_go(b12, b3, ar_bits_ok(b12), {==}, ar_bits_ok(b3), {==})

# promise: a 16-bit unquantized layer is classified as BF16 fallback
# catches: ar_layer_kind_pick returning ArLayerInvalid for all non-packed layers
law ar_layer_kind_bf16_admitted:
  {ar_layer_kind(16n, 16n) == ArLayerBf16{} : ArLayerKind}

def ar_layer_kind_bf16_admitted():
  {==}

# promise: a zero-column expert matrix is never admitted by ar_cols_ok
# catches: dropping the d0 > 0 guard in ar_cols_ok
law ar_cols_zero_refused:
  for +g: Nat
  for +cap: Nat
  {ar_cols_ok(0n, g, cap) == False{} : Bool}

def ar_cols_zero_refused(g, cap):
  {==}

# promise: an expert matrix wider than the kernel column cap is never admitted by ar_cols_ok
# catches: dropping the d0 <= cap guard in ar_cols_ok
law ar_cols_over_cap_refused:
  for +d0: Nat
  for +g: Nat
  for +cap: Nat
  {Bool.and(Nat.is_lt(cap, d0), ar_cols_ok(d0, g, cap)) == False{} : Bool}

def ar_cols_over_cap_refused(d0, g, cap):
  ar_cols_over_cap_go(d0, g, cap, Nat.is_lt(cap, d0), {==})

# promise: every column width admitted by ar_cols_ok is an exact multiple of the 512-weight superblock
# catches: dropping the 512-alignment check in ar_cols_ok
law ar_cols_aligned_512:
  for +d0: Nat
  for +g: Nat
  for +cap: Nat
  {Bool.and(ar_cols_ok(d0, g, cap), Nat.is_ne(Nat.mul(Nat.div(d0, 512n), 512n), d0)) == False{} : Bool}

def ar_cols_aligned_512(d0, g, cap):
  ar_cols_512_go(d0, Bool.and(Nat.is_gt(d0, 0n), Nat.is_le(d0, cap)), Nat.is_eq(Nat.mod(d0, 512n), 0n), {==}, Bool.and(ar_group_ok(g), Nat.is_eq(Nat.mod(d0, g), 0n)))

# promise: a 2048-column matrix at group size 64 within cap 4096 is admitted by ar_cols_ok
# catches: ar_cols_ok returning constant False
law ar_cols_admits_2048_g64:
  {ar_cols_ok(2048n, 64n, 4096n) == True{} : Bool}

def ar_cols_admits_2048_g64():
  {==}

# promise: every admitted row count is nonzero and an exact multiple of the 8-row kernel tile
# catches: dropping the 8-row divisibility or nonzero check in ar_rows_ok
law ar_rows_aligned:
  for +d1: Nat
  {Bool.and(ar_rows_ok(d1), Bool.or(Nat.is_eq(d1, 0n), Nat.is_ne(Nat.mul(Nat.div(d1, 8n), 8n), d1))) == False{} : Bool}

def ar_rows_aligned(d1):
  ar_rows_aligned_go(d1, Nat.is_gt(d1, 0n), {==}, Nat.is_eq(Nat.mod(d1, 8n), 0n), {==})

# promise: every GPTQ matrix shape admitted by ar_gptq_shape_ok has nonzero 32-aligned input and output widths
# catches: dropping the 32-alignment check on out_f or in_f in ar_gptq_shape_ok
law ar_gptq_shape_aligned_32:
  for +in_f: Nat
  for +out_f: Nat
  {Bool.and(ar_gptq_shape_ok(in_f, out_f), Bool.or(Bool.or(Nat.is_eq(in_f, 0n), Nat.is_ne(Nat.mul(Nat.div(in_f, 32n), 32n), in_f)), Bool.or(Nat.is_eq(out_f, 0n), Nat.is_ne(Nat.mul(Nat.div(out_f, 32n), 32n), out_f)))) == False{} : Bool}

def ar_gptq_shape_aligned_32(in_f, out_f):
  ar_gptq_shape_go(in_f, out_f, Nat.is_gt(in_f, 0n), {==}, Nat.is_eq(Nat.mod(in_f, 32n), 0n), {==}, Nat.is_gt(out_f, 0n), {==}, Nat.is_eq(Nat.mod(out_f, 32n), 0n), {==})

# promise: packed row byte width holds every bit of an 8-aligned row with zero truncation
# catches: ar_packed_row_bytes using a wrong divisor or dropping the bits factor
law ar_packed_row_exact_bits:
  for +q: Nat
  for +bits: Nat
  {Nat.mul(ar_packed_row_bytes(Nat.mul(q, 8n), bits), 8n) == Nat.mul(Nat.mul(q, 8n), bits) : Nat}

def ar_packed_row_exact_bits(q, bits):
  ar_mul_comm_div(q, 7n, bits)

# promise: lowering a matrix's bitwidth never increases its packed row byte width
# catches: ar_packed_row_bytes ignoring or inverting bitwidth ordering
law ar_packed_row_monotone_bits:
  for +d0: Nat
  for +b1: Nat
  for +b2: Nat
  {Bool.and(Nat.is_le(b1, b2), Nat.is_lt(ar_packed_row_bytes(d0, b2), ar_packed_row_bytes(d0, b1))) == False{} : Bool}

def ar_packed_row_monotone_bits(d0, b1, b2):
  ar_packed_row_mono_go(d0, b1, b2, Nat.is_le(b1, b2), {==})

# promise: every admitted column width partitions into an exact integer number of complete groups
# catches: ar_groups_per_row dividing by the wrong group size or ar_cols_ok admitting partial groups
law ar_groups_cover_row:
  for +d0: Nat
  for +g: Nat
  for +cap: Nat
  {Bool.and(ar_cols_ok(d0, g, cap), Nat.is_ne(Nat.mul(ar_groups_per_row(d0, g), g), d0)) == False{} : Bool}

def ar_groups_cover_row(d0, g, cap):
  ar_groups_cover_go(d0, g, Bool.and(Nat.is_gt(d0, 0n), Nat.is_le(d0, cap)), Nat.is_eq(Nat.mod(d0, 512n), 0n), ar_group_ok(g), {==}, Nat.is_eq(Nat.mod(d0, g), 0n), {==})

# promise: GPTQ/AutoRound qweight int32 row count holds every bit of a 32-aligned input width
# catches: ar_gptq_qweight_rows using wrong bit-packing divisor
law ar_gptq_qweight_exact:
  for +q: Nat
  for +bits: Nat
  {Nat.mul(ar_gptq_qweight_rows(Nat.mul(q, 32n), bits), 32n) == Nat.mul(Nat.mul(q, 32n), bits) : Nat}

def ar_gptq_qweight_exact(q, bits):
  ar_mul_comm_div(q, 31n, bits)

# promise: GPTQ/AutoRound qzeros int32 column count holds every bit of a 32-aligned output width
# catches: ar_gptq_qzeros_cols using wrong bit-packing divisor
law ar_gptq_qzeros_exact:
  for +q: Nat
  for +bits: Nat
  {Nat.mul(ar_gptq_qzeros_cols(Nat.mul(q, 32n), bits), 32n) == Nat.mul(Nat.mul(q, 32n), bits) : Nat}

def ar_gptq_qzeros_exact(q, bits):
  ar_mul_comm_div(q, 31n, bits)

# promise: packed matrix code bytes equal packed row byte width times output rows (U8 tensor shape)
# catches: ar_mat_codes_bytes returning 0 or replacing Nat.mul with Nat.add
law ar_mat_codes_exact:
  for +d0: Nat
  for +d1: Nat
  for +bits: Nat
  {ar_mat_codes_bytes(d0, d1, bits) == Nat.mul(d1, ar_packed_row_bytes(d0, bits)) : Nat}

def ar_mat_codes_exact(d0, d1, bits):
  L.nat_mul_comm(ar_packed_row_bytes(d0, bits), d1)

# promise: matrix BF16 scale bytes equal 2 bytes per group times groups per row times output rows
# catches: ar_mat_scales_bytes using 1 byte instead of 2 bytes per BF16 scale or returning 0
law ar_mat_scales_exact:
  for +d0: Nat
  for +d1: Nat
  for +g: Nat
  {ar_mat_scales_bytes(d0, d1, g) == Nat.mul(Nat.mul(ar_groups_per_row(d0, g), d1), 2n) : Nat}

def ar_mat_scales_exact(d0, d1, g):
  L.nat_mul_comm(2n, Nat.mul(ar_groups_per_row(d0, g), d1))

# promise: matrix U8 zero-point bytes equal groups per row times output rows
# catches: ar_mat_zeros_bytes returning 0 or replacing Nat.mul with Nat.add
law ar_mat_zeros_exact:
  for +d0: Nat
  for +d1: Nat
  for +g: Nat
  {ar_mat_zeros_bytes(d0, d1, g) == Nat.mul(d1, ar_groups_per_row(d0, g)) : Nat}

def ar_mat_zeros_exact(d0, d1, g):
  L.nat_mul_comm(ar_groups_per_row(d0, g), d1)

# promise: planned matrix bytes conserve the exact sum of packed codes, BF16 scales, and U8 zero-points
# catches: ar_mat_bytes replacing Nat.add with Nat.max, dropping a part, or overcounting by 1
law ar_mat_bytes_conserved:
  for +d0: Nat
  for +d1: Nat
  for +bits: Nat
  for +g: Nat
  {ar_mat_bytes(d0, d1, bits, g) == Nat.add(Nat.add(ar_mat_codes_bytes(d0, d1, bits), ar_mat_scales_bytes(d0, d1, g)), ar_mat_zeros_bytes(d0, d1, g)) : Nat}

def ar_mat_bytes_conserved(d0, d1, bits, g):
  Equal.sym(Nat, Nat.add(Nat.add(ar_mat_codes_bytes(d0, d1, bits), ar_mat_scales_bytes(d0, d1, g)), ar_mat_zeros_bytes(d0, d1, g)), ar_mat_bytes(d0, d1, bits, g), L.nat_add_assoc(ar_mat_codes_bytes(d0, d1, bits), ar_mat_scales_bytes(d0, d1, g), ar_mat_zeros_bytes(d0, d1, g)))

# promise: a valid sub-4-bit or 4-bit AutoRound matrix is strictly smaller than its BF16 form
# catches: ar_mat_bytes overcounting scales, zeros, or codes past BF16 size
law ar_mat_bytes_below_bf16:
  for +q: Nat
  for +r: Nat
  for +bits: Nat
  for +g: Nat
  {Bool.and(Bool.and(ar_bits_ok(bits), ar_group_ok(g)), Nat.is_le(Nat.mul(2n, Nat.mul(Nat.mul(1n+q, 512n), 1n+r)), ar_mat_bytes(Nat.mul(1n+q, 512n), 1n+r, bits, g))) == False{} : Bool}

def ar_mat_bytes_below_bf16(q, r, bits, g):
  ar_mat_below_go(q, r, bits, g, ar_bits_ok(bits), {==}, ar_group_ok(g), {==})

# promise: lowering a matrix's bitwidth never increases its total planned HBM bytes
# catches: ar_mat_bytes reversing or miscomputing bitwidth scaling
law ar_mat_bytes_monotone_bits:
  for +d0: Nat
  for +d1: Nat
  for +b1: Nat
  for +b2: Nat
  for +g: Nat
  {Bool.and(Nat.is_le(b1, b2), Nat.is_lt(ar_mat_bytes(d0, d1, b2, g), ar_mat_bytes(d0, d1, b1, g))) == False{} : Bool}

def ar_mat_bytes_monotone_bits(d0, d1, b1, b2, g):
  ar_mat_mono_go(d0, d1, b1, b2, g, Nat.is_le(b1, b2), {==})

# promise: one mixed-bit layer's HBM budget equals the exact sum of all experts' gate+up and down matrices
# catches: ar_layer_bytes dropping EW12 or EW3, miscounting 2*f as 3*f, or replacing Nat.add with Nat.max
law ar_layer_bytes_conserved:
  for +ne: Nat
  for +h: Nat
  for +f: Nat
  for +b12: Nat
  for +g12: Nat
  for +b3: Nat
  for +g3: Nat
  {ar_layer_bytes(ne, h, f, b12, g12, b3, g3) == Nat.add(Nat.mul(ne, ar_mat_bytes(h, Nat.mul(2n, f), b12, g12)), Nat.mul(ne, ar_mat_bytes(f, h, b3, g3))) : Nat}

def ar_layer_bytes_conserved(ne, h, f, b12, g12, b3, g3):
  L.nat_mul_add_dist_l(ne, ar_mat_bytes(h, Nat.mul(2n, f), b12, g12), ar_mat_bytes(f, h, b3, g3))

# promise: lowering either gate+up or down bitwidth in a mixed-bit layer never increases its HBM bytes
# catches: ar_layer_bytes misapplying mixed bitwidths across EW12 and EW3
law ar_layer_bytes_monotone:
  for +ne: Nat
  for +h: Nat
  for +f: Nat
  for +b12a: Nat
  for +b12b: Nat
  for +g12: Nat
  for +b3a: Nat
  for +b3b: Nat
  for +g3: Nat
  {Bool.and(Bool.and(Nat.is_le(b12a, b12b), Nat.is_le(b3a, b3b)), Nat.is_lt(ar_layer_bytes(ne, h, f, b12b, g12, b3b, g3), ar_layer_bytes(ne, h, f, b12a, g12, b3a, g3))) == False{} : Bool}

def ar_layer_bytes_monotone(ne, h, f, b12a, b12b, g12, b3a, b3b, g3):
  ar_layer_mono_go(ne, h, f, b12a, b12b, g12, b3a, b3b, g3, Nat.is_le(b12a, b12b), {==}, Nat.is_le(b3a, b3b), {==})

# promise: one BF16 expert layer or staging tensor equals expert count times per-expert BF16 bytes
# catches: ar_bf16_layer_bytes returning 0 or replacing Nat.mul with Nat.add
law ar_bf16_layer_exact:
  for +ne: Nat
  for +eb: Nat
  {ar_bf16_layer_bytes(ne, eb) == Nat.mul(eb, ne) : Nat}

def ar_bf16_layer_exact(ne, eb):
  L.nat_mul_comm(ne, eb)

# promise: accumulating a layer's expert bytes conserves the exact running sum
# catches: ar_acc_layer replacing Nat.add with Nat.max or dropping the new layer
law ar_acc_layer_conserved:
  for +acc: Nat
  for +lb: Nat
  {ar_acc_layer(acc, lb) == Nat.add(lb, acc) : Nat}

def ar_acc_layer_conserved(acc, lb):
  L.nat_add_comm(acc, lb)

# promise: total AutoRound HBM plan conserves the sum of packed experts, prefill staging, and hot slots
# catches: ar_plan_total replacing Nat.add with Nat.max or dropping staging or hot-slot bytes
law ar_plan_total_conserved:
  for +p: Nat
  for +s: Nat
  for +h: Nat
  {ar_plan_total(p, s, h) == Nat.add(Nat.add(p, s), h) : Nat}

def ar_plan_total_conserved(p, s, h):
  Equal.sym(Nat, Nat.add(Nat.add(p, s), h), Nat.add(p, Nat.add(s, h)), L.nat_add_assoc(p, s, h))

# promise: ar_plan_fits admits a plan if and only if packed experts plus staging plus hot slots stay within budget
# catches: ar_plan_fits flipping <= to < or ignoring staging or hot-slot bytes
law ar_plan_fits_within_budget:
  for +p: Nat
  for +s: Nat
  for +h: Nat
  for +budget: Nat
  {ar_plan_fits(p, s, h, budget) == Nat.is_le(Nat.add(Nat.add(p, s), h), budget) : Bool}

def ar_plan_fits_within_budget(p, s, h, budget):
  %Equal.sym(Nat, ar_plan_total(p, s, h), Nat.add(Nat.add(p, s), h), ar_plan_total_conserved(p, s, h)) : {Nat.is_le(_, budget) == Nat.is_le(Nat.add(Nat.add(p, s), h), budget) : Bool}
  {==}

# promise: when ar_hot_slots grants nonzero hot BF16 slots, base bytes plus hot slots stay within budget
# catches: ar_hot_slots returning Nat.min(ne, cap) and ignoring budget
law ar_hot_slots_within_budget:
  for +l: Nat
  for +ne: Nat
  for +eb: Nat
  for +base: Nat
  for +budget: Nat
  for +need: Nat
  for +cap: Nat
  {Bool.and(Nat.is_gt(ar_hot_slots(l, ne, eb, base, budget, need, cap), 0n), Bool.not(ar_plan_fits(base, 0n, Nat.mul(Nat.mul(l, ar_hot_slots(l, ne, eb, base, budget, need, cap)), eb), budget))) == False{} : Bool}

def ar_hot_slots_within_budget(l, ne, eb, base, budget, need, cap):
  +s = ar_hot_room(l, ne, eb, base, budget, cap)
  ar_hot_budget_go(
    l, ne, eb, base, budget, s,
    Bool.and(Nat.is_gt(l, 0n), Nat.is_gt(eb, 0n)),
    Bool.and(Nat.is_le(ne, cap), Nat.is_le(need, s)),
    Nat.is_gt(s, 0n),
    Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget),
    {==}
  )

# promise: when ar_hot_slots grants nonzero hot BF16 slots, every expert id fits within the kernel's table capacity
# catches: dropping the ne <= cap table-size check in ar_hot_ok
law ar_hot_slots_experts_in_table:
  for +l: Nat
  for +ne: Nat
  for +eb: Nat
  for +base: Nat
  for +budget: Nat
  for +need: Nat
  for +cap: Nat
  {Bool.and(Nat.is_gt(ar_hot_slots(l, ne, eb, base, budget, need, cap), 0n), Nat.is_lt(cap, ne)) == False{} : Bool}

def ar_hot_slots_experts_in_table(l, ne, eb, base, budget, need, cap):
  +s = ar_hot_room(l, ne, eb, base, budget, cap)
  ar_hot_table_go(
    ne, cap, s,
    Bool.and(Nat.is_gt(l, 0n), Nat.is_gt(eb, 0n)),
    Nat.is_le(ne, cap), {==},
    Nat.is_le(need, s),
    Bool.and(Nat.is_gt(s, 0n), Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget))
  )

# promise: when ar_hot_slots grants nonzero hot BF16 slots, they hold at least one full pass's experts
# catches: dropping the need <= s guard in ar_hot_ok
law ar_hot_slots_holds_pass:
  for +l: Nat
  for +ne: Nat
  for +eb: Nat
  for +base: Nat
  for +budget: Nat
  for +need: Nat
  for +cap: Nat
  {Bool.and(Nat.is_gt(ar_hot_slots(l, ne, eb, base, budget, need, cap), 0n), Nat.is_lt(ar_hot_slots(l, ne, eb, base, budget, need, cap), need)) == False{} : Bool}

def ar_hot_slots_holds_pass(l, ne, eb, base, budget, need, cap):
  +s = ar_hot_room(l, ne, eb, base, budget, cap)
  ar_hot_pass_go(
    need, s,
    Bool.and(Nat.is_gt(l, 0n), Nat.is_gt(eb, 0n)),
    Nat.is_le(ne, cap),
    Nat.is_le(need, s),
    {==},
    Bool.and(Nat.is_gt(s, 0n), Nat.is_le(Nat.add(base, Nat.mul(Nat.mul(l, s), eb)), budget))
  )

# promise: granted hot BF16 slots never exceed either the expert count or the kernel table capacity
# catches: dropping the Nat.min(ne, cap) bound in ar_hot_room
law ar_hot_slots_within_cap:
  for +l: Nat
  for +ne: Nat
  for +eb: Nat
  for +base: Nat
  for +budget: Nat
  for +need: Nat
  for +cap: Nat
  {Bool.and(Nat.is_le(ar_hot_slots(l, ne, eb, base, budget, need, cap), ne), Nat.is_le(ar_hot_slots(l, ne, eb, base, budget, need, cap), cap)) == True{} : Bool}

def ar_hot_slots_within_cap(l, ne, eb, base, budget, need, cap):
  +s = ar_hot_room(l, ne, eb, base, budget, cap)
  +ok = ar_hot_ok(l, ne, eb, base, budget, need, cap, s)
  ar_hot_cap_go(l, ne, eb, base, budget, cap, s, ok, {==})

# promise: when budget leaves room for at least one pass of hot BF16 slots within cap, ar_hot_slots grants at least that many
# catches: ar_hot_slots returning constant 0 even when budget has ample headroom
law ar_hot_slots_admits_room:
  for +lp: Nat
  for +ebp: Nat
  for +base: Nat
  for +np: Nat
  for +ex_e: Nat
  for +ex_c: Nat
  {Nat.is_le(1n+np, ar_hot_slots(1n+lp, Nat.add(1n+np, ex_e), 1n+ebp, base, Nat.add(base, Nat.mul(Nat.mul(1n+lp, 1n+np), 1n+ebp)), 1n+np, Nat.add(Nat.add(1n+np, ex_e), ex_c))) == True{} : Bool}

def ar_hot_slots_admits_room(lp, ebp, base, np, ex_e, ex_c):
  +l = {1n+lp : Nat}
  +eb = {1n+ebp : Nat}
  +need = {1n+np : Nat}
  +ne = Nat.add(need, ex_e)
  +cap = Nat.add(ne, ex_c)
  +extra = Nat.mul(Nat.mul(l, need), eb)
  +budget = Nat.add(base, extra)
  +hsub = L.nat_add_sub_cancel_l(base, extra)
  +hdiv = ar_div_extra(l, need, eb, ar_mul_pos_succ(lp, ebp))
  +hmin_nc = ar_min_add_l(ne, ex_c)
  +hmin_need = ar_min_add_l(need, ex_e)
  +hs = ar_room_eq_need(l, ne, eb, base, budget, cap, need, hsub, hdiv, hmin_nc, hmin_need)
  %Equal.sym(Nat, ar_hot_room(l, ne, eb, base, budget, cap), need, hs) : {Nat.is_le(need, ar_hot_pick(ar_hot_ok(l, ne, eb, base, budget, need, cap, _), _)) == True{} : Bool}
  +hne_cap = L.nat_add_le_r(ne, ex_c)
  +hneed_le = L.nat_le_refl(need)
  +hbud_le = L.nat_le_refl(budget)
  %Equal.sym(Bool, Nat.is_le(ne, cap), True{}, hne_cap) : {Nat.is_le(need, ar_hot_pick(Bool.and(True{}, Bool.and(Bool.and(_, Nat.is_le(need, need)), Bool.and(True{}, Nat.is_le(budget, budget)))), need)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(need, need), True{}, hneed_le) : {Nat.is_le(need, ar_hot_pick(Bool.and(_, Nat.is_le(budget, budget)), need)) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(budget, budget), True{}, hbud_le) : {Nat.is_le(need, ar_hot_pick(_, need)) == True{} : Bool}
  L.nat_le_refl(need)
