# Inkling 2 FP8 weights, FP8 KV-cache layout/packing, and drafter FP8 layer/head
# selection rules.
# Every public function is called from `engine::inkling2`, `engine::inkling2::packer`,
# `engine::inkling2::mtp`, or `engine::inkling2::fp8`.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G
import tensor_bounds.bend as T
import kv_cache.bend as K

# ============================================================================
# 1. Weight & drafter-head precision policy
# ============================================================================

# Requested precision mode for Inkling 2 non-expert weights.
type IkPrecReq is Data:
  IkPrecAuto{}
  IkPrecBf16{}
  IkPrecFp8{}

# Requested precision mode for the Inkling 2 MTP drafter vocabulary head (`W_head`).
type IkMtpHeadPrec is Data:
  IkMtpHeadAuto{}
  IkMtpHeadBf16{}
  IkMtpHeadFp8{}

# Verified decision for Inkling 2 FP8 weight or drafter-layer execution.
type IkFp8Decision is Data:
  IkRunBf16{}
  IkRunFp8{}
  IkRefuseNoTable{}

# Verified decision for Inkling 2 MTP drafter vocabulary head precision.
type IkHeadDecision is Data:
  IkHeadBf16{}
  IkHeadFp8{}
  IkHeadRefuseNoLayers{}

def ikf_is_fp8_run(d: IkFp8Decision) -> Bool:
  match d:
    case IkRunBf16{}:
      False{}
    case IkRunFp8{}:
      True{}
    case IkRefuseNoTable{}:
      False{}

def ikf_is_head_fp8(d: IkHeadDecision) -> Bool:
  match d:
    case IkHeadBf16{}:
      False{}
    case IkHeadFp8{}:
      True{}
    case IkHeadRefuseNoLayers{}:
      False{}

# Decides whether Inkling 2 non-expert attention projections run in FP8 (`fp8_143`).
# Calibration runs always execute BF16 graphs; explicit FP8 without a table refuses load.
def ikf_decide_weights(req: IkPrecReq, cal: Bool, has_table: Bool) -> IkFp8Decision:
  match req:
    case IkPrecAuto{}:
      IkRunBf16{}
    case IkPrecBf16{}:
      IkRunBf16{}
    case IkPrecFp8{}:
      match cal:
        case True{}:
          IkRunBf16{}
        case False{}:
          Bool.pick(IkFp8Decision, has_table, IkRunFp8{}, IkRefuseNoTable{})

# Decides whether the MTP drafter's transformer layers run in FP8.
# Calibration always measures BF16 graphs; explicit `--draft-fp8 1` refuses without a table.
def ikf_decide_mtp_layers(req_set: Bool, req_on: Bool, cal: Bool, has_table: Bool) -> IkFp8Decision:
  match req_set:
    case True{}:
      match req_on:
        case False{}:
          IkRunBf16{}
        case True{}:
          match cal:
            case True{}:
              IkRunBf16{}
            case False{}:
              Bool.pick(IkFp8Decision, has_table, IkRunFp8{}, IkRefuseNoTable{})
    case False{}:
      match cal:
        case True{}:
          IkRunBf16{}
        case False{}:
          Bool.pick(IkFp8Decision, has_table, IkRunFp8{}, IkRunBf16{})

# Decides whether the MTP drafter's vocabulary readout head runs in FP8 (`mtw_W_head`)
# instead of sharing the trunk's 16-bit BF16 `W_head`.
def ikf_decide_mtp_head(layers_fp8: Bool, cal: Bool, head_req: IkMtpHeadPrec) -> IkHeadDecision:
  match layers_fp8:
    case True{}:
      match cal:
        case True{}:
          IkHeadBf16{}
        case False{}:
          match head_req:
            case IkMtpHeadAuto{}:
              IkHeadBf16{}
            case IkMtpHeadBf16{}:
              IkHeadBf16{}
            case IkMtpHeadFp8{}:
              IkHeadFp8{}
    case False{}:
      match cal:
        case True{}:
          IkHeadBf16{}
        case False{}:
          match head_req:
            case IkMtpHeadAuto{}:
              IkHeadBf16{}
            case IkMtpHeadBf16{}:
              IkHeadBf16{}
            case IkMtpHeadFp8{}:
              IkHeadRefuseNoLayers{}

# ============================================================================
# 2. KV8 geometry & V-cache channel/row permutation
# ============================================================================

# Minimum power-of-two ring slot count for sliding-window attention: 0 stays 0;
# positive rings are raised to at least 256 slots under FP8 KV (one FP8 softmax chunk).
def ikf_kv_ring_min(+base_ring: Nat, kv_fp8: Bool) -> Nat:
  match base_ring:
    case 0n:
      0n
    case 1n+p:
      Bool.pick(Nat, kv_fp8, Nat.max(1n+p, 256n), 1n+p)

def ikf_kv_shape_ok_blk(+head_dim: Nat, +ring: Nat, +chunk: Nat, +blk: Nat) -> Bool:
  Bool.and(
    Nat.is_eq(head_dim, 128n),
    Bool.and(
      Bool.and(Nat.is_le(blk, ring), Bool.and(Nat.is_le(ring, 4096n), Nat.is_eq(Nat.mod(ring, blk), 0n))),
      Bool.and(Nat.is_le(blk, chunk), Bool.and(Nat.is_le(chunk, 4096n), Nat.is_eq(Nat.mod(chunk, blk), 0n)))
    )
  )

# Validates head dimension, ring slots, and chunk size for BF16 or FP8 KV attention
# (matches `gaudium_ik_softmax` / `gaudium_ik_kvprep` bounds <= 4096 and multiple of 128/256).
def ikf_kv_shape_ok(+head_dim: Nat, +ring: Nat, +chunk: Nat, kv_fp8: Bool) -> Bool:
  ikf_kv_shape_ok_blk(head_dim, ring, chunk, Bool.pick(Nat, kv_fp8, 256n, 128n))

# Packing row for logical channel `c` of a V projection (per 128-channel head block):
# under BF16 KV it matches `lane128`; under FP8 KV it composes `kv8_vpos128(lane128(c))`
# so `PACK8_128` + `v_convert_f32_to_f8_all_b` places channels in split byte order `lane128`.
def ikf_kv_v_row(+c: Nat, kv_fp8: Bool) -> Nat:
  +base = Nat.mul(Nat.div(c, 128n), 128n)
  +l = T.lane128(c)
  Nat.add(base, Bool.pick(Nat, kv_fp8, T.kv8_vpos128(l), l))

# Split f32 convolution tap index for natural channel `c` of the V projection (`L<l>_vcw`):
# channel `c` moves to `ikf_kv_v_row(c, kv_fp8)`, so its split f32 lane is `lane128` of that row.
def ikf_kv_vcw_lane(+c: Nat, kv_fp8: Bool) -> Nat:
  +base = Nat.mul(Nat.div(c, 128n), 128n)
  +l = T.lane128(c)
  +vr = Bool.pick(Nat, kv_fp8, T.kv8_vpos128(l), l)
  Nat.add(base, T.lane128(vr))

# Reference byte index produced by `PACK8_128(v1, v2)` + `v_convert_f32_to_f8_all_b`
# on a single 128-channel row (`row < 128`): even channels (`row < 64`) go to `v1, v3`
# (bytes `4 * (row / 2) + (row % 2)`), odd channels (`row >= 64`) to `v2, v4`
# (bytes `4 * ((row - 64) / 2) + 2 + ((row - 64) % 2)`).
def ikf_st8_dst_if(+row: Nat, low: Bool) -> Nat:
  match low:
    case True{}:
      Nat.add(Nat.mul(4n, Nat.div(row, 2n)), Nat.mod(row, 2n))
    case False{}:
      +r2 = Nat.sub(row, 64n)
      Nat.add(Nat.mul(4n, Nat.div(r2, 2n)), Nat.add(2n, Nat.mod(r2, 2n)))

def ikf_st8_dst(+row: Nat) -> Nat:
  ikf_st8_dst_if(row, Nat.is_lt(row, 64n))

# ============================================================================
# 3. Proof helpers (erased at compile time)
# ============================================================================

def ikf_and_l(+a: Bool, +b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {a == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: L.bool_absurd({False{} == True{} : Bool}, h)

def ikf_and_r(+a: Bool, +b: Bool, h: {Bool.and(a, b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}: h
    case False{}: L.bool_absurd({b == True{} : Bool}, h)

def ikf_max_ge_r(+a: Nat, +b: Nat) -> {Nat.is_le(b, Nat.max(a, b)) == True{} : Bool}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+bp: L.nat_le_refl(1n+bp)
    case 1n+ap 0n: {==}
    case 1n+ap 1n+bp: ikf_max_ge_r(ap, bp)

def ikf_max_ge_l(+a: Nat, +b: Nat) -> {Nat.is_le(a, Nat.max(a, b)) == True{} : Bool}:
  %L.nat_max_comm(b, a) : {Nat.is_le(a, _) == True{} : Bool}
  ikf_max_ge_r(b, a)

def ikf_add_not_lt_false(+b: Nat, +x: Nat) -> {Nat.is_lt(Nat.add(b, x), b) == False{} : Bool}:
  match b:
    case 0n:
      match x:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+bp: ikf_add_not_lt_false(bp, x)

def ikf_shape_mod_4096(kv: Bool) -> {Nat.is_eq(Nat.mod(4096n, Bool.pick(Nat, kv, 256n, 128n)), 0n) == True{} : Bool}:
  match kv:
    case True{}:
      %L.nat_mod_mul(16n, 255n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}
    case False{}:
      %L.nat_mod_mul(32n, 127n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}

def ikf_shape_mod_2048(kv: Bool) -> {Nat.is_eq(Nat.mod(2048n, Bool.pick(Nat, kv, 256n, 128n)), 0n) == True{} : Bool}:
  match kv:
    case True{}:
      %L.nat_mod_mul(8n, 255n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}
    case False{}:
      %L.nat_mod_mul(16n, 127n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}

def ikf_shape_mod_256(kv: Bool) -> {Nat.is_eq(Nat.mod(256n, Bool.pick(Nat, kv, 256n, 128n)), 0n) == True{} : Bool}:
  match kv:
    case True{}:
      %L.nat_mod_mul(1n, 255n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}
    case False{}:
      %L.nat_mod_mul(2n, 127n) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}

def ikf_shape_4096_ok(kv: Bool) -> {ikf_kv_shape_ok(128n, 4096n, 4096n, kv) == True{} : Bool}:
  match kv:
    case True{}:
      +hm = ikf_shape_mod_4096(True{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 256n), 0n), True{}, hm) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}
    case False{}:
      +hm = ikf_shape_mod_4096(False{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 128n), 0n), True{}, hm) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}

def ikf_shape_2048_ok(kv: Bool) -> {ikf_kv_shape_ok(128n, 2048n, 4096n, kv) == True{} : Bool}:
  match kv:
    case True{}:
      +hmc = ikf_shape_mod_4096(True{})
      +hmr = ikf_shape_mod_2048(True{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(2048n, 256n), 0n), True{}, hmr) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(Nat.mod(4096n, 256n), 0n))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 256n), 0n), True{}, hmc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}
    case False{}:
      +hmc = ikf_shape_mod_4096(False{})
      +hmr = ikf_shape_mod_2048(False{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(2048n, 128n), 0n), True{}, hmr) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(Nat.mod(4096n, 128n), 0n))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 128n), 0n), True{}, hmc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}

def ikf_shape_256_ok(kv: Bool) -> {ikf_kv_shape_ok(128n, 256n, 4096n, kv) == True{} : Bool}:
  match kv:
    case True{}:
      +hmc = ikf_shape_mod_4096(True{})
      +hmr = ikf_shape_mod_256(True{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(256n, 256n), 0n), True{}, hmr) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(Nat.mod(4096n, 256n), 0n))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 256n), 0n), True{}, hmc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}
    case False{}:
      +hmc = ikf_shape_mod_4096(False{})
      +hmr = ikf_shape_mod_256(False{})
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(256n, 128n), 0n), True{}, hmr) : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, _)), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(Nat.mod(4096n, 128n), 0n))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 128n), 0n), True{}, hmc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}

def ikf_shape_128_bf16_ok() -> {ikf_kv_shape_ok(128n, 128n, 4096n, False{}) == True{} : Bool}:
  +hmc = ikf_shape_mod_4096(False{})
  +hmr = L.nat_mod_mul(1n, 127n)
  %hmr : {Bool.and(True{}, Bool.and(Bool.and(True{}, Bool.and(True{}, Nat.is_eq(_, 0n))), Bool.and(True{}, Bool.and(True{}, Nat.is_eq(Nat.mod(4096n, 128n), 0n))))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_eq(Nat.mod(4096n, 128n), 0n), True{}, hmc) : {Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
  {==}

def ikf_st8_low_proof(+i: Nat, +j: Nat, +li: {Nat.is_lt(i, 32n) == True{} : Bool}, +lj: {Nat.is_lt(j, 2n) == True{} : Bool}) -> {ikf_st8_dst(Nat.add(Nat.mul(2n, i), j)) == Nat.add(Nat.mul(i, 4n), j) : Nat}:
  +row = Nat.add(Nat.mul(2n, i), j)
  +hr64 = K.kc_two_lt(i, j, 64n, L.nat_split_lt(i, j, 32n, 1n, li, lj))
  %Equal.sym(Bool, Nat.is_lt(row, 64n), True{}, hr64) : {ikf_st8_dst_if(row, _) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  +sum2 = Nat.add(Nat.mul(i, 2n), j)
  %L.nat_mul_comm(i, 2n) : {Nat.add(Nat.mul(4n, Nat.div(Nat.add(_, j), 2n)), Nat.mod(Nat.add(Nat.mul(2n, i), j), 2n)) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %L.nat_mul_comm(i, 2n) : {Nat.add(Nat.mul(4n, Nat.div(sum2, 2n)), Nat.mod(Nat.add(_, j), 2n)) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %Equal.sym(Nat, Nat.div(sum2, 2n), i, L.nat_div_split(i, j, 1n, lj)) : {Nat.add(Nat.mul(4n, _), Nat.mod(sum2, 2n)) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %Equal.sym(Nat, Nat.mod(sum2, 2n), j, L.nat_mod_split(i, j, 1n, lj)) : {Nat.add(Nat.mul(4n, i), _) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %L.nat_mul_comm(4n, i) : {Nat.add(Nat.mul(4n, i), j) == Nat.add(_, j) : Nat}
  {==}

def ikf_st8_high_proof(+i: Nat, +j: Nat, +li: {Nat.is_lt(i, 32n) == True{} : Bool}, +gj: {Nat.is_le(2n, j) == True{} : Bool}, +lj: {Nat.is_lt(j, 4n) == True{} : Bool}) -> {ikf_st8_dst(Nat.add(64n, Nat.add(Nat.mul(2n, i), Nat.sub(j, 2n)))) == Nat.add(Nat.mul(i, 4n), j) : Nat}:
  +r2 = Nat.sub(j, 2n)
  +hr2 = L.nat_sub_lt(j, 2n, 2n, {==}, lj)
  +inner = Nat.add(Nat.mul(2n, i), r2)
  +row = Nat.add(64n, inner)
  +hnlt = ikf_add_not_lt_false(64n, inner)
  %Equal.sym(Bool, Nat.is_lt(row, 64n), False{}, hnlt) : {ikf_st8_dst_if(row, _) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  +sum2 = Nat.add(Nat.mul(i, 2n), r2)
  %Equal.sym(Nat, Nat.sub(row, 64n), inner, L.nat_add_sub_cancel_l(64n, inner)) : {Nat.add(Nat.mul(4n, Nat.div(_, 2n)), Nat.add(2n, Nat.mod(Nat.sub(row, 64n), 2n))) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %Equal.sym(Nat, Nat.sub(row, 64n), inner, L.nat_add_sub_cancel_l(64n, inner)) : {Nat.add(Nat.mul(4n, Nat.div(inner, 2n)), Nat.add(2n, Nat.mod(_, 2n))) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %L.nat_mul_comm(i, 2n) : {Nat.add(Nat.mul(4n, Nat.div(Nat.add(_, r2), 2n)), Nat.add(2n, Nat.mod(inner, 2n))) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %L.nat_mul_comm(i, 2n) : {Nat.add(Nat.mul(4n, Nat.div(sum2, 2n)), Nat.add(2n, Nat.mod(Nat.add(_, r2), 2n))) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %Equal.sym(Nat, Nat.div(sum2, 2n), i, L.nat_div_split(i, r2, 1n, hr2)) : {Nat.add(Nat.mul(4n, _), Nat.add(2n, Nat.mod(sum2, 2n))) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %Equal.sym(Nat, Nat.mod(sum2, 2n), r2, L.nat_mod_split(i, r2, 1n, hr2)) : {Nat.add(Nat.mul(4n, i), Nat.add(2n, _)) == Nat.add(Nat.mul(i, 4n), j) : Nat}
  %L.nat_mul_comm(4n, i) : {Nat.add(Nat.mul(4n, i), Nat.add(2n, r2)) == Nat.add(_, j) : Nat}
  %L.nat_add_comm(r2, 2n) : {Nat.add(Nat.mul(4n, i), _) == Nat.add(Nat.mul(4n, i), j) : Nat}
  %L.nat_sub_add_cancel(j, 2n, gj) : {Nat.add(Nat.mul(4n, i), Nat.add(r2, 2n)) == Nat.add(Nat.mul(4n, i), _) : Nat}
  {==}

def ikf_st8_vpos_branch(+i: Nat, +j: Nat, +low: Bool, +eql: {low == Nat.is_lt(j, 2n) : Bool}, +li: {Nat.is_lt(i, 32n) == True{} : Bool}, +lj: {Nat.is_lt(j, 4n) == True{} : Bool}) -> {ikf_st8_dst(T.kv8_vpos128_if(i, j, low)) == Nat.add(Nat.mul(i, 4n), j) : Nat}:
  match low:
    case True{}:
      ikf_st8_low_proof(i, j, li, Equal.sym(Bool, True{}, Nat.is_lt(j, 2n), eql))
    case False{}:
      ikf_st8_high_proof(i, j, li, L.nat_not_lt_imp_le(j, 2n, Equal.sym(Bool, False{}, Nat.is_lt(j, 2n), eql)), lj)

def ikf_st8_vpos_id(+q: Nat, +lq: {Nat.is_lt(q, 128n) == True{} : Bool}) -> {ikf_st8_dst(T.kv8_vpos128(q)) == q : Nat}:
  +qm = Nat.mod(q, 128n)
  +i = Nat.div(qm, 4n)
  +j = Nat.mod(qm, 4n)
  +li = K.kc_quarter_lt(q)
  +lj = L.nat_mod_lt(qm, 3n)
  %L.nat_mod_small(q, 127n, lq) : {ikf_st8_dst(T.kv8_vpos128(q)) == _ : Nat}
  %L.nat_div_mod_r(qm, 3n) : {ikf_st8_dst(T.kv8_vpos128(q)) == _ : Nat}
  ikf_st8_vpos_branch(i, j, Nat.is_lt(j, 2n), {==}, li, lj)

def ikf_kv_v_row_blk_lt(+c: Nat, kv: Bool) -> {Nat.is_lt(Bool.pick(Nat, kv, T.kv8_vpos128(T.lane128(c)), T.lane128(c)), 128n) == True{} : Bool}:
  match kv:
    case True{}: K.kc_vpos128_lt(T.lane128(c))
    case False{}: K.kc_lane128_lt(c)

def ikf_lane128_add_base(+h: Nat, +vr: Nat, +lt: {Nat.is_lt(vr, 128n) == True{} : Bool}) -> {T.lane128(vr) == T.lane128(Nat.add(Nat.mul(h, 128n), vr)) : Nat}:
  +hm = L.nat_mod_split(h, vr, 127n, lt)
  +hs = L.nat_mod_small(vr, 127n, lt)
  %Equal.sym(Nat, Nat.mod(Nat.add(Nat.mul(h, 128n), vr), 128n), vr, hm) : {T.lane128(vr) == T.lane128_if(Nat.div(_, 2n), Nat.is_eq(Nat.mod(_, 2n), 0n)) : Nat}
  %Equal.sym(Nat, Nat.mod(vr, 128n), vr, hs) : {T.lane128_if(Nat.div(_, 2n), Nat.is_eq(Nat.mod(_, 2n), 0n)) == T.lane128_if(Nat.div(vr, 2n), Nat.is_eq(Nat.mod(vr, 2n), 0n)) : Nat}
  {==}

# ============================================================================
# 4. Verified Laws (26 total)
# ============================================================================

# --- Weight precision decision laws (`ikf_decide_weights`) ---

# promise: calibration loads always choose BF16 execution for Inkling 2 non-expert weights
# catches: calibration flag ignored in ikf_decide_weights
law ikf_weights_cal_is_bf16:
  for req: IkPrecReq
  for has: Bool
  {ikf_decide_weights(req, True{}, has) == IkRunBf16{} : IkFp8Decision}

def ikf_weights_cal_is_bf16(req, has):
  match req:
    case IkPrecAuto{}: {==}
    case IkPrecBf16{}: {==}
    case IkPrecFp8{}: {==}

# promise: explicit BF16 precision always keeps Inkling 2 non-expert weights in BF16 regardless of scale tables
# catches: IkPrecBf16 branch returns IkRunFp8 when has_table is True
law ikf_weights_bf16_runs_bf16:
  for cal: Bool
  for has: Bool
  {ikf_decide_weights(IkPrecBf16{}, cal, has) == IkRunBf16{} : IkFp8Decision}

def ikf_weights_bf16_runs_bf16(cal, has):
  {==}

# promise: explicit FP8 non-expert weights without calibration or an activation-scale table refuse loading
# catches: missing table returns IkRunBf16 instead of IkRefuseNoTable
law ikf_weights_fp8_no_table_refuses:
  {ikf_decide_weights(IkPrecFp8{}, False{}, False{}) == IkRefuseNoTable{} : IkFp8Decision}

def ikf_weights_fp8_no_table_refuses():
  {==}

# promise: Inkling 2 FP8 non-expert weights never run without an activation-scale table
# catches: IkPrecFp8 branch ignores has_table and returns IkRunFp8
law ikf_weights_no_table_never_fp8:
  for req: IkPrecReq
  for cal: Bool
  {ikf_is_fp8_run(ikf_decide_weights(req, cal, False{})) == False{} : Bool}

def ikf_weights_no_table_never_fp8(req, cal):
  match req:
    case IkPrecAuto{}: {==}
    case IkPrecBf16{}: {==}
    case IkPrecFp8{}:
      match cal:
        case True{}: {==}
        case False{}: {==}

# promise: explicit FP8 non-expert weights run in FP8 whenever not calibrating and a scale table exists
# catches: IkPrecFp8 branch returns IkRunBf16 even when ready
law ikf_weights_fp8_ready_runs_fp8:
  {ikf_decide_weights(IkPrecFp8{}, False{}, True{}) == IkRunFp8{} : IkFp8Decision}

def ikf_weights_fp8_ready_runs_fp8():
  {==}

# --- MTP drafter layer precision laws (`ikf_decide_mtp_layers`) ---

# promise: calibration loads always keep MTP drafter layers in BF16
# catches: cal check omitted in ikf_decide_mtp_layers
law ikf_mtp_cal_is_bf16:
  for s: Bool
  for on: Bool
  for has: Bool
  {ikf_decide_mtp_layers(s, on, True{}, has) == IkRunBf16{} : IkFp8Decision}

def ikf_mtp_cal_is_bf16(s, on, has):
  match s:
    case True{}:
      match on:
        case True{}: {==}
        case False{}: {==}
    case False{}: {==}

# promise: explicitly disabling drafter FP8 always keeps MTP drafter layers in BF16 even when an MTP table exists
# catches: req_on ignored when req_set is True
law ikf_mtp_explicit_off_is_bf16:
  for cal: Bool
  for has: Bool
  {ikf_decide_mtp_layers(True{}, False{}, cal, has) == IkRunBf16{} : IkFp8Decision}

def ikf_mtp_explicit_off_is_bf16(cal, has):
  {==}

# promise: explicitly requesting FP8 MTP layers without calibrating or an activation-scale table refuses loading
# catches: missing table returns IkRunBf16 instead of IkRefuseNoTable
law ikf_mtp_explicit_on_no_table_refuses:
  {ikf_decide_mtp_layers(True{}, True{}, False{}, False{}) == IkRefuseNoTable{} : IkFp8Decision}

def ikf_mtp_explicit_on_no_table_refuses():
  {==}

# promise: MTP drafter layers never run in FP8 without an activation-scale table
# catches: has_table omitted from ikf_decide_mtp_layers
law ikf_mtp_no_table_never_fp8:
  for s: Bool
  for on: Bool
  for cal: Bool
  {ikf_is_fp8_run(ikf_decide_mtp_layers(s, on, cal, False{})) == False{} : Bool}

def ikf_mtp_no_table_never_fp8(s, on, cal):
  match s:
    case True{}:
      match on:
        case True{}:
          match cal:
            case True{}: {==}
            case False{}: {==}
        case False{}: {==}
    case False{}:
      match cal:
        case True{}: {==}
        case False{}: {==}

# promise: explicitly enabling drafter FP8 runs FP8 MTP layers whenever not calibrating and a scale table exists
# catches: ikf_decide_mtp_layers returns IkRunBf16 unconditionally
law ikf_mtp_explicit_on_ready_runs_fp8:
  {ikf_decide_mtp_layers(True{}, True{}, False{}, True{}) == IkRunFp8{} : IkFp8Decision}

def ikf_mtp_explicit_on_ready_runs_fp8():
  {==}

# --- MTP drafter vocabulary head precision laws (`ikf_decide_mtp_head`) ---

# promise: calibration loads always keep the MTP drafter vocabulary head in BF16
# catches: cal ignored in ikf_decide_mtp_head
law ikf_head_cal_is_bf16:
  for l: Bool
  for req: IkMtpHeadPrec
  {ikf_decide_mtp_head(l, True{}, req) == IkHeadBf16{} : IkHeadDecision}

def ikf_head_cal_is_bf16(l, req):
  match l:
    case True{}: {==}
    case False{}: {==}

# promise: requesting a 16-bit BF16 drafter head always keeps W_head in BF16 even when drafter layers use FP8
# catches: IkMtpHeadBf16 returns IkHeadFp8 when layers_fp8 is True
law ikf_head_bf16_always_bf16:
  for l: Bool
  for cal: Bool
  {ikf_decide_mtp_head(l, cal, IkMtpHeadBf16{}) == IkHeadBf16{} : IkHeadDecision}

def ikf_head_bf16_always_bf16(l, cal):
  match l:
    case True{}:
      match cal:
        case True{}: {==}
        case False{}: {==}
    case False{}:
      match cal:
        case True{}: {==}
        case False{}: {==}

# promise: when MTP drafter layers are BF16 the drafter head never runs in FP8
# catches: layers_fp8 ignored in ikf_decide_mtp_head
law ikf_head_no_layers_never_fp8:
  for cal: Bool
  for req: IkMtpHeadPrec
  {ikf_is_head_fp8(ikf_decide_mtp_head(False{}, cal, req)) == False{} : Bool}

def ikf_head_no_layers_never_fp8(cal, req):
  match cal:
    case True{}: {==}
    case False{}:
      match req:
        case IkMtpHeadAuto{}: {==}
        case IkMtpHeadBf16{}: {==}
        case IkMtpHeadFp8{}: {==}

# promise: requesting an FP8 drafter head without FP8 drafter layers outside calibration refuses loading
# catches: IkMtpHeadFp8 returns IkHeadBf16 instead of IkHeadRefuseNoLayers when layers are BF16
law ikf_head_fp8_without_layers_refuses:
  {ikf_decide_mtp_head(False{}, False{}, IkMtpHeadFp8{}) == IkHeadRefuseNoLayers{} : IkHeadDecision}

def ikf_head_fp8_without_layers_refuses():
  {==}

# promise: requesting an FP8 drafter head activates mtw_W_head when drafter layers run in FP8 outside calibration
# catches: IkMtpHeadFp8 returns IkHeadBf16 even when layers_fp8 is True
law ikf_head_fp8_ready_runs_fp8:
  {ikf_decide_mtp_head(True{}, False{}, IkMtpHeadFp8{}) == IkHeadFp8{} : IkHeadDecision}

def ikf_head_fp8_ready_runs_fp8():
  {==}

# --- KV8 ring floor & shape validation laws ---

# promise: a zero sliding-ring requirement stays zero under both BF16 and FP8 KV
# catches: zero base_ring rounded up to 256 when kv_fp8 is True
law ikf_kv_ring_min_zero:
  for kv: Bool
  {ikf_kv_ring_min(0n, kv) == 0n : Nat}

def ikf_kv_ring_min_zero(kv):
  {==}

# promise: the minimum KV ring size is never smaller than the caller's base ring requirement
# catches: ikf_kv_ring_min returns constant 256 even when base_ring exceeds 256
law ikf_kv_ring_min_ge_base:
  for +base: Nat
  for kv: Bool
  {Nat.is_le(base, ikf_kv_ring_min(base, kv)) == True{} : Bool}

def ikf_kv_ring_min_ge_base(base, kv):
  match base:
    case 0n: {==}
    case 1n+p:
      match kv:
        case True{}: ikf_max_ge_l(1n+p, 256n)
        case False{}: L.nat_le_refl(1n+p)

# promise: every positive FP8 KV ring has at least 256 slots (one FP8 softmax P vector block)
# catches: ikf_kv_ring_min returns base_ring unchanged under kv_fp8
law ikf_kv_ring_min_fp8_floor:
  for +p: Nat
  {Nat.is_le(256n, ikf_kv_ring_min(1n+p, True{})) == True{} : Bool}

def ikf_kv_ring_min_fp8_floor(p):
  ikf_max_ge_r(1n+p, 256n)

# promise: ikf_kv_ring_min never inflates a ring beyond max(base_ring, 256) under FP8 KV or base_ring under BF16 KV
# catches: ikf_kv_ring_min adds extra slots above base_ring when kv_fp8 is False
law ikf_kv_ring_min_upper_bound:
  for +base: Nat
  for kv: Bool
  {Nat.is_le(ikf_kv_ring_min(base, kv), Bool.pick(Nat, kv, Nat.max(base, 256n), base)) == True{} : Bool}

def ikf_kv_ring_min_upper_bound(base, kv):
  match base:
    case 0n:
      match kv:
        case True{}: {==}
        case False{}: {==}
    case 1n+p:
      match kv:
        case True{}: L.nat_le_refl(Nat.max(1n+p, 256n))
        case False{}: L.nat_le_refl(1n+p)

# promise: KV kernels reject any head dimension other than 128 channels
# catches: head_dim == 128 check dropped from ikf_kv_shape_ok
law ikf_kv_shape_rejects_bad_dh:
  for +dh: Nat
  for +r: Nat
  for +c: Nat
  for kv: Bool
  for h: {Nat.is_eq(dh, 128n) == False{} : Bool}
  {ikf_kv_shape_ok(dh, r, c, kv) == False{} : Bool}

def ikf_kv_shape_rejects_bad_dh(dh, r, c, kv, h):
  +blk = Bool.pick(Nat, kv, 256n, 128n)
  %Equal.sym(Bool, Nat.is_eq(dh, 128n), False{}, h) : {Bool.and(_, Bool.and(Bool.and(Nat.is_le(blk, r), Bool.and(Nat.is_le(r, 4096n), Nat.is_eq(Nat.mod(r, blk), 0n))), Bool.and(Nat.is_le(blk, c), Bool.and(Nat.is_le(c, 4096n), Nat.is_eq(Nat.mod(c, blk), 0n))))) == False{} : Bool}
  {==}

# promise: accepted KV shapes guarantee lower (256 FP8 / 128 BF16), upper (4096), and divisibility bounds on ring slots and chunk size
# catches: ring upper bound <= 4096 or FP8 256-slot block requirement weakened in ikf_kv_shape_ok_blk
law ikf_kv_shape_enforces_bounds:
  for +r: Nat
  for +c: Nat
  for kv: Bool
  for +h: {ikf_kv_shape_ok(128n, r, c, kv) == True{} : Bool}
  {Bool.and(
     Bool.and(Nat.is_le(Bool.pick(Nat, kv, 256n, 128n), r), Bool.and(Nat.is_le(r, 4096n), Nat.is_eq(Nat.mod(r, Bool.pick(Nat, kv, 256n, 128n)), 0n))),
     Bool.and(Nat.is_le(Bool.pick(Nat, kv, 256n, 128n), c), Bool.and(Nat.is_le(c, 4096n), Nat.is_eq(Nat.mod(c, Bool.pick(Nat, kv, 256n, 128n)), 0n)))
   ) == True{} : Bool}

def ikf_kv_shape_enforces_bounds(r, c, kv, h):
  h

# promise: valid power-of-two KV geometries within 4096 (rings 256, 2048, 4096 under FP8 KV plus 128 under BF16 KV) are accepted
# catches: ikf_kv_shape_ok rejects ring = 4096 or returns False unconditionally
law ikf_kv_shape_accepts_valid:
  for kv: Bool
  {Bool.and(
     ikf_kv_shape_ok(128n, 256n, 4096n, kv),
     Bool.and(
       ikf_kv_shape_ok(128n, 2048n, 4096n, kv),
       Bool.and(
         ikf_kv_shape_ok(128n, 4096n, 4096n, kv),
         ikf_kv_shape_ok(128n, 128n, 4096n, False{})
       )
     )
   ) == True{} : Bool}

def ikf_kv_shape_accepts_valid(kv):
  match kv:
    case True{}:
      +h256 = ikf_shape_256_ok(True{})
      +h2048 = ikf_shape_2048_ok(True{})
      +h4096 = ikf_shape_4096_ok(True{})
      +h128 = ikf_shape_128_bf16_ok()
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 128n, 4096n, False{}), True{}, h128) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, True{}), Bool.and(ikf_kv_shape_ok(128n, 2048n, 4096n, True{}), Bool.and(ikf_kv_shape_ok(128n, 4096n, 4096n, True{}), _))) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 4096n, 4096n, True{}), True{}, h4096) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, True{}), Bool.and(ikf_kv_shape_ok(128n, 2048n, 4096n, True{}), Bool.and(_, True{}))) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 2048n, 4096n, True{}), True{}, h2048) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, True{}), Bool.and(_, True{})) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 256n, 4096n, True{}), True{}, h256) : {Bool.and(_, True{}) == True{} : Bool}
      {==}
    case False{}:
      +h256 = ikf_shape_256_ok(False{})
      +h2048 = ikf_shape_2048_ok(False{})
      +h4096 = ikf_shape_4096_ok(False{})
      +h128 = ikf_shape_128_bf16_ok()
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 128n, 4096n, False{}), True{}, h128) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, False{}), Bool.and(ikf_kv_shape_ok(128n, 2048n, 4096n, False{}), Bool.and(ikf_kv_shape_ok(128n, 4096n, 4096n, False{}), _))) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 4096n, 4096n, False{}), True{}, h4096) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, False{}), Bool.and(ikf_kv_shape_ok(128n, 2048n, 4096n, False{}), Bool.and(_, True{}))) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 2048n, 4096n, False{}), True{}, h2048) : {Bool.and(ikf_kv_shape_ok(128n, 256n, 4096n, False{}), Bool.and(_, True{})) == True{} : Bool}
      %Equal.sym(Bool, ikf_kv_shape_ok(128n, 256n, 4096n, False{}), True{}, h256) : {Bool.and(_, True{}) == True{} : Bool}
      {==}

# --- V-projection row permutation & split-table laws (all heads `c: Nat`) ---

# promise: V-projection row permutation preserves every channel's 128-channel head index (never crosses head boundaries)
# catches: ikf_kv_v_row omits the base head offset Nat.mul(Nat.div(c, 128n), 128n)
law ikf_kv_v_row_same_head:
  for +c: Nat
  for +kv: Bool
  {Nat.div(ikf_kv_v_row(c, kv), 128n) == Nat.div(c, 128n) : Nat}

def ikf_kv_v_row_same_head(c, kv):
  +vr = Bool.pick(Nat, kv, T.kv8_vpos128(T.lane128(c)), T.lane128(c))
  L.nat_div_split(Nat.div(c, 128n), vr, 127n, ikf_kv_v_row_blk_lt(c, kv))

# promise: under BF16 KV, every channel c lands at its head's lane128(c) row
# catches: ikf_kv_v_row applies kv8_vpos128 even when kv_fp8 is False
law ikf_kv_v_row_bf16_lane:
  for +c: Nat
  {ikf_kv_v_row(c, False{}) == Nat.add(Nat.mul(Nat.div(c, 128n), 128n), T.lane128(c)) : Nat}

def ikf_kv_v_row_bf16_lane(c):
  {==}

# promise: under FP8 KV, packing any channel c via ikf_kv_v_row(_, True{}) and storing with PACK8_128 recovers split lane order lane128(c)
# catches: ikf_kv_v_row omits kv8_vpos128 or uses lane128 directly when kv_fp8 is True
law ikf_kv_st8_recovers_split:
  for +c: Nat
  {ikf_st8_dst(Nat.mod(ikf_kv_v_row(c, True{}), 128n)) == T.lane128(c) : Nat}

def ikf_kv_st8_recovers_split(c):
  +vr = T.kv8_vpos128(T.lane128(c))
  +hm = L.nat_mod_split(Nat.div(c, 128n), vr, 127n, K.kc_vpos128_lt(T.lane128(c)))
  %Equal.sym(Nat, Nat.mod(ikf_kv_v_row(c, True{}), 128n), vr, hm) : {ikf_st8_dst(_) == T.lane128(c) : Nat}
  ikf_st8_vpos_id(T.lane128(c), K.kc_lane128_lt(c))

# promise: split f32 convolution tap indices stay in the channel's head block and apply lane128 to ikf_kv_v_row(c, kv_fp8)
# catches: ikf_kv_vcw_lane omits the second lane128 permutation step
law ikf_kv_vcw_lane_matches_v_row:
  for +c: Nat
  for +kv: Bool
  {ikf_kv_vcw_lane(c, kv) == Nat.add(Nat.mul(Nat.div(c, 128n), 128n), T.lane128(ikf_kv_v_row(c, kv))) : Nat}

def ikf_kv_vcw_lane_matches_v_row(c, kv):
  +h = Nat.div(c, 128n)
  +vr = Bool.pick(Nat, kv, T.kv8_vpos128(T.lane128(c)), T.lane128(c))
  %ikf_lane128_add_base(h, vr, ikf_kv_v_row_blk_lt(c, kv)) : {Nat.add(Nat.mul(h, 128n), T.lane128(vr)) == Nat.add(Nat.mul(h, 128n), _) : Nat}
  {==}
