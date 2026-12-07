# Verified bounds and accounting for Qwen4-MoE, general MoE shared-expert widths,
# host-backed sharded N-gram PLE, Qwen Sparse Attention (QSA), and DFlash2 geometry.
# Every law is proved in Bend 2 + Lean (`BEND_VERDICT=require`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. Helper lemmas (erased before Rust codegen)
# ============================================================================

def q4_bool_and_false_r(b: Bool) -> {Bool.and(b, False{}) == False{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def q4_false_eq_and_r(b: Bool) -> {False{} == Bool.and(b, False{}) : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def q4_le_add_succ_false(mn: Nat, extra: Nat) -> {False{} == Nat.is_le(Nat.add(mn, 1n+extra), mn) : Bool}:
  match mn:
    case 0n: {==}
    case 1n+p:
      q4_le_add_succ_false(p, extra)

def q4_lt_add_r_false(n: Nat, extra: Nat) -> {False{} == Nat.is_lt(Nat.add(n, extra), n) : Bool}:
  match n:
    case 0n:
      match extra:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+p:
      q4_lt_add_r_false(p, extra)

def q4_gt_le_false(a: Nat, b: Nat) -> {Nat.is_gt(a, Nat.add(a, b)) == False{} : Bool}:
  match a:
    case 0n:
      match b:
        case 0n: {==}
        case 1n+_: {==}
    case 1n+p:
      q4_gt_le_false(p, b)

def q4_gt_add_succ_true(b: Nat, extra: Nat) -> {Nat.is_gt(Nat.add(b, 1n+extra), b) == True{} : Bool}:
  match b:
    case 0n: {==}
    case 1n+p:
      q4_gt_add_succ_true(p, extra)

# ============================================================================
# 2. Hyper-Connection / Gated Residual geometry
# ============================================================================

def q4_hc_dims_valid(+hc_count: Nat, +hc_lowrank: Nat, +hidden: Nat) -> Bool:
  Bool.and(
    Nat.is_ge(hc_count, 2n),
    Bool.and(
      Nat.is_gt(hc_lowrank, 0n),
      Bool.and(
        Nat.is_eq(Nat.mod(hc_lowrank, 64n), 0n),
        Bool.and(
          Nat.is_gt(hidden, 0n),
          Nat.is_eq(Nat.mod(hidden, 256n), 0n)
        )
      )
    )
  )

# Width of the widened hyper-connection residual stream (hc_count * hidden).
# rusty-bends: total
def q4_hc_stream_dim(+hc_count: Nat, +hidden: Nat) -> Nat:
  Nat.mul(hc_count, hidden)

# Bytes of a block of `rows` rows of `width` elements of `elem` bytes each (a prefill tile's
# residual or PLE staging buffer).
# rusty-bends: total
def q4_rows_bytes(+width: Nat, +rows: Nat, +elem: Nat) -> Nat:
  Nat.mul(Nat.mul(width, rows), elem)

# True when the stream average 1 / hc_count can be folded into BF16 weights without rounding:
# hc_count is a power of two (here: a divisor of 64), so the scale only moves the exponent. A
# larger count would not be folded: the graph would divide after the projection instead.
def q4_hc_fold_exact(+hc_count: Nat) -> Bool:
  Bool.and(Nat.is_gt(hc_count, 0n), Nat.is_eq(Nat.mod(64n, hc_count), 0n))

# ============================================================================
# 3. Host-backed sharded N-gram PLE geometry and shard addressing
# ============================================================================

# Validates PLE n-gram and dilated-convolution dimensions (overflow-safe total def).
# rusty-bends: total
def q4_ple_dims_valid(+ple_embed_dim: Nat, +ngram_size: Nat, +heads_per_ngram: Nat, +conv_k: Nat) -> Bool:
  Bool.and(
    Nat.is_ge(ngram_size, 2n),
    Bool.and(
      Nat.is_ge(heads_per_ngram, 1n),
      Bool.and(
        Nat.is_ge(conv_k, 1n),
        Bool.and(
          Nat.is_gt(ple_embed_dim, 0n),
          Nat.is_eq(Nat.mod(ple_embed_dim, Nat.mul(Nat.sub(ngram_size, 1n), heads_per_ngram)), 0n)
        )
      )
    )
  )

# Overflow-free check that flat n-gram row index falls inside split_parts shards of shard_rows each.
def q4_ple_bounds_ok(+row: Nat, +split_parts: Nat, +shard_rows: Nat) -> Bool:
  Bool.and(
    Nat.is_gt(shard_rows, 0n),
    Nat.is_lt(Nat.div(row, shard_rows), split_parts)
  )

def q4_ple_shard_of(+row: Nat, +shard_rows: Nat) -> Nat:
  Nat.div(row, shard_rows)

def q4_ple_in_shard(+row: Nat, +shard_rows: Nat) -> Nat:
  Nat.mod(row, shard_rows)

# Dilated causal conv1d rolling state length: (conv_k - 1) * dilation.
# rusty-bends: total
def q4_ple_conv_state_len(+conv_k: Nat, +dilation: Nat) -> Nat:
  Nat.mul(Nat.sub(conv_k, 1n), dilation)

# Valid 1-based PLE layer id (`1 <= ple_id <= n_layers`).
def q4_ple_layer_id_valid(+ple_id: Nat, +n_layers: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, ple_id), Nat.is_le(ple_id, n_layers))

# Converts a valid 1-based PLE layer id to a 0-based decoder layer index.
def q4_ple_layer_idx(+ple_id: Nat) -> Nat:
  Nat.sub(ple_id, 1n)

# Gather buffer slot count for QSA (`align_up(4 * nblk + 4, 128)`), covering nblk 4-token blocks plus up to 3 tail tokens + 1 pad.
# rusty-bends: total
def q4_qsa_gather_slots(+nblk: Nat) -> Nat:
  Nat.mul(Nat.div(Nat.add(Nat.add(Nat.mul(4n, nblk), 4n), 127n), 128n), 128n)

# ============================================================================
# 4. Qwen Sparse Attention (QSA) indexer bounds and sparse-mode switch
# ============================================================================

def q4_qsa_dims_valid(+n_heads: Nat, +kv_heads: Nat, +head_dim: Nat, +rotary_dim: Nat, +budget: Nat, +compress_ratio: Nat) -> Bool:
  Bool.and(
    Nat.is_gt(n_heads, 0n),
    Bool.and(
      Nat.is_eq(kv_heads, 1n),
      Bool.and(
        Nat.is_gt(head_dim, 0n),
        Bool.and(
          Nat.is_le(rotary_dim, head_dim),
          Bool.and(
            Nat.is_gt(compress_ratio, 0n),
            Bool.and(
              Nat.is_gt(budget, 0n),
              Nat.is_eq(Nat.mod(budget, compress_ratio), 0n)
            )
          )
        )
      )
    )
  )

def q4_qsa_complete_groups(+valid_tokens: Nat, +compress_ratio: Nat) -> Nat:
  Nat.div(valid_tokens, compress_ratio)

def q4_qsa_tail_len(+valid_tokens: Nat, +compress_ratio: Nat) -> Nat:
  Nat.mod(valid_tokens, compress_ratio)

# Width of the QSA indexer's joint query/key projection (`index_qk_proj`): n_heads query heads
# and kv_heads key heads of head_dim channels each.
# rusty-bends: total
def q4_qsa_proj_dim(+n_heads: Nat, +kv_heads: Nat, +head_dim: Nat) -> Nat:
  Nat.mul(Nat.add(n_heads, kv_heads), head_dim)

# Sparse selection is only active once the visible causal prefix exceeds the token budget.
def q4_qsa_use_sparse(+valid_tokens: Nat, +budget: Nat) -> Bool:
  Nat.is_gt(valid_tokens, budget)

# The most positions a query row may see and still be dense for the masked prefill softmax
# (its `qfull`): the block selection (`gaudium_qsa_select`) writes no mask for a row whose
# complete blocks all fit the budget's (`q4_qsa_complete_groups` of both), and the softmax
# must not read a mask for exactly those rows. With a budget of 2048 and blocks of 4 that is
# 2051 positions, not 2048: the rows that see 2049..2051 positions hold 512 complete blocks.
def q4_qsa_dense_limit(+budget: Nat, +compress_ratio: Nat) -> Nat:
  match compress_ratio:
    case 0n: budget
    case 1n+rp: Nat.add(Nat.mul(Nat.div(budget, 1n+rp), 1n+rp), rp)

# ============================================================================
# 5. General MoE independent shared-expert width accounting
# ============================================================================

# Shared expert width: 0 (no shared expert, e.g. Qwen3-30B-A3B) or a positive multiple of 128.
def q4_moe_shared_valid(+sf: Nat) -> Bool:
  Nat.is_eq(Nat.mod(sf, 128n), 0n)

# Wide MLP intermediate channels covering all routed experts plus the optional shared expert.
# rusty-bends: total
def q4_moe_wide_inter(+ne: Nat, +ef: Nat, +sf: Nat) -> Nat:
  Nat.add(Nat.mul(ne, ef), sf)

# Dense-GEMM MLP width on the device: shared expert only when routed, or full wide MLP when dense-masked.
# rusty-bends: total
def q4_moe_device_inter(routed: Bool, +ne: Nat, +ef: Nat, +sf: Nat) -> Nat:
  match routed:
    case True{}:
      sf
    case False{}:
      q4_moe_wide_inter(ne, ef, sf)

# ============================================================================
# 6. DFlash2 multi-geometry head and layer-tap guards
# ============================================================================

def q4_dflash2_heads_valid(+nh: Nat, +nkv: Nat, +dh: Nat) -> Bool:
  Bool.and(
    Nat.is_gt(nh, 0n),
    Bool.and(
      Nat.is_gt(nkv, 0n),
      Bool.and(
        Nat.is_eq(Nat.mod(nh, nkv), 0n),
        Bool.and(
          Nat.is_eq(dh, 128n),
          Nat.is_le(Nat.div(nh, nkv), 16n)
        )
      )
    )
  )

def q4_dflash2_tap_in_bounds(+tap_id: Nat, +n_layers: Nat) -> Bool:
  Nat.is_lt(tap_id, n_layers)

# Width of a DFlash2 drafter projection over `heads` attention heads of `dh` channels.
# rusty-bends: total
def q4_dflash2_proj_dim(+heads: Nat, +dh: Nat) -> Nat:
  Nat.mul(heads, dh)

# Query heads sharing one KV head (nh / nkv): the trunk's and the MTP head's grouped attention,
# and the DFlash2 drafter's.
def q4_attn_group(+nh: Nat, +nkv: Nat) -> Nat:
  Nat.div(nh, nkv)

# ============================================================================
# 7. Laws and proofs
# ============================================================================

# promise: hyper-connection configs with zero streams are always rejected.
# harm: a zero-stream config would allocate empty residual tensors and divide by zero in stream mixing.
# catches: the hc_count >= 2 guard dropped (allowing hc_count == 0)
law q4_hc_zero_streams_rejected:
  for +lr: Nat
  for +h: Nat
  {q4_hc_dims_valid(0n, lr, h) == False{} : Bool}

def q4_hc_zero_streams_rejected(lr, h):
  {==}

# promise: hyper-connection configs with a single stream are always rejected.
# harm: Qwen4 gated residual blocks require at least two parallel streams to mix and inject.
# catches: hc_count >= 2 weakened to hc_count >= 1
law q4_hc_one_stream_rejected:
  for +lr: Nat
  for +h: Nat
  {q4_hc_dims_valid(1n, lr, h) == False{} : Bool}

def q4_hc_one_stream_rejected(lr, h):
  {==}

# promise: hyper-connection configs with zero bottleneck rank are always rejected.
# harm: a zero low-rank projection would produce empty intermediate GEMMs in the graph compiler.
# catches: the hc_lowrank > 0 guard dropped
law q4_hc_zero_lowrank_rejected:
  for +hc: Nat
  for +h: Nat
  {q4_hc_dims_valid(hc, 0n, h) == False{} : Bool}

def q4_hc_zero_lowrank_rejected(hc, h):
  q4_bool_and_false_r(Nat.is_ge(hc, 2n))

# promise: valid aligned hyper-connection dimensions are accepted.
# harm: an overly strict guard would refuse valid Qwen4 checkpoints at load time.
# catches: q4_hc_dims_valid returning False unconditionally
law q4_hc_valid_liveness:
  {q4_hc_dims_valid(4n, 256n, 2048n) == True{} : Bool}

def q4_hc_valid_liveness():
  {==}

# promise: the widened hyper-connection stream width holds every one of the hc_count residual streams of hidden channels.
# harm: a narrowed stream allocation would overrun when writing parallel residual branches.
# catches: the stream count dropped (min(hc_count, 1) * hidden, one stream's width)
law q4_hc_stream_dim_covers_streams:
  for +hc: Nat
  for +h: Nat
  {Nat.is_le(Nat.mul(hc, h), q4_hc_stream_dim(hc, h)) == True{} : Bool}

def q4_hc_stream_dim_covers_streams(hc, h):
  L.nat_le_refl(Nat.mul(hc, h))

# promise: the widened hyper-connection stream width never exceeds hc_count * hidden.
# harm: over-allocating stream width would break layer weight dimensions and waste HBM.
# catches: an extra hidden stream added beyond hc_count * hidden
law q4_hc_stream_dim_le_prod:
  for +hc: Nat
  for +h: Nat
  {Nat.is_le(q4_hc_stream_dim(hc, h), Nat.mul(hc, h)) == True{} : Bool}

def q4_hc_stream_dim_le_prod(hc, h):
  L.nat_le_refl(Nat.mul(hc, h))

# promise: a row block's byte count holds every element of every row.
# harm: an undersized prefill residual or PLE staging buffer would let a tile's launch write past its suballocation into the next buffer.
# catches: the element size dropped (width * rows)
law q4_rows_bytes_covers:
  for +w: Nat
  for +r: Nat
  for +e: Nat
  {Nat.is_le(Nat.mul(Nat.mul(w, r), e), q4_rows_bytes(w, r, e)) == True{} : Bool}

def q4_rows_bytes_covers(w, r, e):
  L.nat_le_refl(Nat.mul(Nat.mul(w, r), e))

# promise: a row block's byte count never exceeds width * rows * elem bytes.
# harm: an oversized staging buffer wastes HBM and lowers the largest context the plan admits.
# catches: one extra row planned (width * (rows + 1) * elem)
law q4_rows_bytes_within:
  for +w: Nat
  for +r: Nat
  for +e: Nat
  {Nat.is_le(q4_rows_bytes(w, r, e), Nat.mul(Nat.mul(w, r), e)) == True{} : Bool}

def q4_rows_bytes_within(w, r, e):
  L.nat_le_refl(Nat.mul(Nat.mul(w, r), e))

def q4_bool_and_and_not(+g: Bool, +x: Bool) -> {Bool.and(Bool.and(g, x), Bool.not(x)) == False{} : Bool}:
  match g x:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: a stream count that folds divides 64, so it is a power of two and 1 / hc_count is exact in BF16.
# harm: folding 1/3 (or any other non-power-of-two) into BF16 W_dn / W_inj rounds every weight, so the device mixes streams differently from the reference, which divides after the projection.
# catches: the power-of-two test dropped (folds 3); also a multiple-of-4 test (folds 100) and an even-and-not-a-multiple-of-3 test (folds 10)
law q4_hc_fold_only_pow2:
  for +hc: Nat
  {Bool.and(q4_hc_fold_exact(hc), Bool.not(Nat.is_eq(Nat.mod(64n, hc), 0n))) == False{} : Bool}

def q4_hc_fold_only_pow2(hc):
  q4_bool_and_and_not(Nat.is_gt(hc, 0n), Nat.is_eq(Nat.mod(64n, hc), 0n))

# promise: the power-of-two stream counts 2 and 4 may be folded into BF16 weights.
# harm: refusing them would block the released 4-stream checkpoint at load.
# catches: q4_hc_fold_exact returning False for every count
law q4_hc_fold_accepts_pow2:
  {Bool.and(q4_hc_fold_exact(2n), q4_hc_fold_exact(4n)) == True{} : Bool}

def q4_hc_fold_accepts_pow2():
  {==}

# promise: PLE configs with zero conv kernel size are always rejected.
# harm: a zero-tap conv1d kernel would allocate an empty weight tensor and fail graph compilation.
# catches: conv_k >= 1 guard dropped from q4_ple_dims_valid
law q4_ple_zero_conv_rejected:
  for +ed: Nat
  for +ns: Nat
  for +hpn: Nat
  {q4_ple_dims_valid(ed, ns, hpn, 0n) == False{} : Bool}

def q4_ple_zero_conv_rejected(ed, ns, hpn):
  %q4_false_eq_and_r(Nat.is_ge(hpn, 1n)) : {Bool.and(Nat.is_ge(ns, 2n), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_ge(ns, 2n))

# promise: PLE configs with zero embedding dimension are always rejected.
# harm: a zero-width PLE embedding would allocate an empty tensor and zero-size projections.
# catches: ple_embed_dim > 0 guard dropped from q4_ple_dims_valid
law q4_ple_zero_embed_rejected:
  for +ns: Nat
  for +hpn: Nat
  for +ck: Nat
  {q4_ple_dims_valid(0n, ns, hpn, ck) == False{} : Bool}

def q4_ple_zero_embed_rejected(ns, hpn, ck):
  %q4_false_eq_and_r(Nat.is_ge(ck, 1n)) : {Bool.and(Nat.is_ge(ns, 2n), Bool.and(Nat.is_ge(hpn, 1n), _)) == False{} : Bool}
  %q4_false_eq_and_r(Nat.is_ge(hpn, 1n)) : {Bool.and(Nat.is_ge(ns, 2n), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_ge(ns, 2n))

# promise: valid PLE n-gram and convolution dimensions are accepted.
# harm: an overly strict PLE guard would reject Qwen4-35B-A3B at load time.
# catches: q4_ple_dims_valid returning False unconditionally
law q4_ple_dims_liveness:
  {q4_ple_dims_valid(2048n, 3n, 8n, 4n) == True{} : Bool}

def q4_ple_dims_liveness():
  {==}

# promise: zero shard row count is always rejected by the PLE shard bounds check.
# harm: dividing an n-gram row index by zero shard rows would map every lookup to shard 0 out of bounds.
# catches: shard_rows > 0 guard dropped
law q4_ple_zero_shard_rows_rejected:
  for +row: Nat
  for +parts: Nat
  {q4_ple_bounds_ok(row, parts, 0n) == False{} : Bool}

def q4_ple_zero_shard_rows_rejected(row, parts):
  match parts:
    case 0n: {==}
    case 1n+_: {==}

# promise: zero shard count is always rejected by the PLE shard bounds check.
# harm: indexing into an empty shard array would panic or read invalid memory.
# catches: Nat.is_lt replaced by Nat.is_le in q4_ple_bounds_ok
law q4_ple_zero_parts_rejected:
  for +row: Nat
  for +srows: Nat
  {q4_ple_bounds_ok(row, 0n, srows) == False{} : Bool}

def q4_lt_zero_false(n: Nat) -> {False{} == Nat.is_lt(n, 0n) : Bool}:
  match n:
    case 0n: {==}
    case 1n+_: {==}

def q4_ple_zero_parts_rejected(row, srows):
  %q4_lt_zero_false(Nat.div(row, srows)) : {Bool.and(Nat.is_gt(srows, 0n), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_gt(srows, 0n))

# promise: whenever a PLE row passes the shard bounds check, its shard index is strictly below split_parts.
# harm: an out-of-range shard index would panic or read past the safetensors shard table.
# catches: q4_ple_shard_of adding 1 to the quotient
law q4_ple_shard_in_bounds:
  for +row: Nat
  for +parts: Nat
  for +sp: Nat
  for h: {q4_ple_bounds_ok(row, parts, 1n+sp) == True{} : Bool}
  {Nat.is_lt(q4_ple_shard_of(row, 1n+sp), parts) == True{} : Bool}

def q4_ple_shard_in_bounds(row, parts, sp, h):
  h

# promise: for any positive shard size, the within-shard row index is strictly less than shard_rows.
# harm: reading past the end of a shard tensor would read adjacent weights or fault.
# catches: q4_ple_in_shard returning row instead of row % shard_rows
law q4_ple_in_shard_in_bounds:
  for +row: Nat
  for +sp: Nat
  {Nat.is_lt(q4_ple_in_shard(row, 1n+sp), 1n+sp) == True{} : Bool}

def q4_ple_in_shard_in_bounds(row, sp):
  L.nat_mod_lt(row, sp)

# promise: shard index and within-shard offset reconstruct the exact flat n-gram row index.
# harm: mismatched shard division and remainder would fetch the wrong n-gram embedding rows and corrupt logits.
# catches: q4_ple_in_shard using div instead of mod
law q4_ple_shard_reconstruct:
  for +row: Nat
  for +sp: Nat
  {Nat.add(Nat.mul(q4_ple_shard_of(row, 1n+sp), 1n+sp), q4_ple_in_shard(row, 1n+sp)) == row : Nat}

def q4_ple_shard_reconstruct(row, sp):
  L.nat_div_mod_r(row, sp)

# promise: row 0 is always accepted for any positive shard count and shard size.
# harm: an overly strict bounds check could reject valid lookups in shard 0.
# catches: q4_ple_bounds_ok returning False unconditionally
law q4_ple_bounds_liveness:
  for +pp: Nat
  for +sp: Nat
  {q4_ple_bounds_ok(0n, 1n+pp, 1n+sp) == True{} : Bool}

def q4_ple_bounds_liveness(pp, sp):
  {==}

# promise: the PLE dilated conv state holds at least (conv_k - 1) * dilation history slots, the whole reach of the dilated taps.
# harm: a shorter rolling state would drop causal convolution taps and corrupt layer 1 outputs.
# catches: q4_ple_conv_state_len dropping the dilation factor (conv_k - 1 slots)
law q4_ple_conv_state_ge_taps:
  for +k: Nat
  for +dp: Nat
  {Nat.is_le(Nat.mul(k, 1n+dp), q4_ple_conv_state_len(1n+k, 1n+dp)) == True{} : Bool}

def q4_ple_conv_state_ge_taps(k, dp):
  %Equal.sym(Nat, Nat.sub(k, 0n), k, L.nat_sub_zero_r(k)) : {Nat.is_le(Nat.mul(k, 1n+dp), Nat.mul(_, 1n+dp)) == True{} : Bool}
  L.nat_le_refl(Nat.mul(k, 1n+dp))

# promise: the PLE dilated conv state never exceeds (conv_k - 1) * dilation slots.
# harm: an oversized state length would desync the rolling conv window offset from the checkpoint.
# catches: using conv_k instead of conv_k - 1
law q4_ple_conv_state_le_exact:
  for +k: Nat
  for +d: Nat
  {Nat.is_le(q4_ple_conv_state_len(k, d), Nat.mul(Nat.sub(k, 1n), d)) == True{} : Bool}

def q4_ple_conv_state_le_exact(k, d):
  L.nat_le_refl(Nat.mul(Nat.sub(k, 1n), d))

# promise: QSA configs with compress_ratio == 0 are always rejected.
# harm: a zero compression ratio would divide by zero when grouping tokens into index blocks.
# catches: the compress_ratio > 0 guard and the budget % compress_ratio check both dropped (the guard alone is backed up by the check, since budget % 0 = budget)
law q4_qsa_zero_ratio_rejected:
  for +nh: Nat
  for +nkv: Nat
  for +hd: Nat
  for +rd: Nat
  for +b: Nat
  {q4_qsa_dims_valid(nh, nkv, hd, rd, b, 0n) == False{} : Bool}

def q4_qsa_zero_ratio_rejected(nh, nkv, hd, rd, b):
  %q4_false_eq_and_r(Nat.is_le(rd, hd)) : {Bool.and(Nat.is_gt(nh, 0n), Bool.and(Nat.is_eq(nkv, 1n), Bool.and(Nat.is_gt(hd, 0n), _))) == False{} : Bool}
  %q4_false_eq_and_r(Nat.is_gt(hd, 0n)) : {Bool.and(Nat.is_gt(nh, 0n), Bool.and(Nat.is_eq(nkv, 1n), _)) == False{} : Bool}
  %q4_false_eq_and_r(Nat.is_eq(nkv, 1n)) : {Bool.and(Nat.is_gt(nh, 0n), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_gt(nh, 0n))

# promise: QSA configs where rotary_dim exceeds indexer head_dim are always rejected.
# harm: applying partial RoPE wider than the indexer head would read and write past the head buffer.
# catches: rotary_dim <= head_dim guard dropped
law q4_qsa_rotary_overflow_rejected:
  for +nh: Nat
  for +nkv: Nat
  for +hd: Nat
  for +extra: Nat
  for +b: Nat
  for +cr: Nat
  {q4_qsa_dims_valid(nh, nkv, hd, Nat.add(hd, 1n+extra), b, cr) == False{} : Bool}

def q4_qsa_rotary_overflow_rejected(nh, nkv, hd, extra, b, cr):
  %q4_le_add_succ_false(hd, extra) : {Bool.and(Nat.is_gt(nh, 0n), Bool.and(Nat.is_eq(nkv, 1n), Bool.and(Nat.is_gt(hd, 0n), Bool.and(_, Bool.and(Nat.is_gt(cr, 0n), Bool.and(Nat.is_gt(b, 0n), Nat.is_eq(Nat.mod(b, cr), 0n))))))) == False{} : Bool}
  %q4_false_eq_and_r(Nat.is_gt(hd, 0n)) : {Bool.and(Nat.is_gt(nh, 0n), Bool.and(Nat.is_eq(nkv, 1n), _)) == False{} : Bool}
  %q4_false_eq_and_r(Nat.is_eq(nkv, 1n)) : {Bool.and(Nat.is_gt(nh, 0n), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_gt(nh, 0n))

# promise: valid QSA indexer dimensions are accepted.
# harm: an overly strict QSA guard would refuse Qwen4-35B-A3B at load time.
# catches: q4_qsa_dims_valid returning False unconditionally
law q4_qsa_dims_liveness:
  {q4_qsa_dims_valid(4n, 1n, 128n, 64n, 2048n, 4n) == True{} : Bool}

def q4_qsa_dims_liveness():
  {==}

# promise: complete QSA compression groups plus the unfinished tail always partition all valid tokens exactly.
# harm: losing or double-counting tokens between compressed groups and the rolling tail would corrupt attention masks.
# catches: q4_qsa_tail_len returning 0 instead of valid_tokens % compress_ratio
law q4_qsa_partition_conserved:
  for +n: Nat
  for +rp: Nat
  {Nat.add(Nat.mul(q4_qsa_complete_groups(n, 1n+rp), 1n+rp), q4_qsa_tail_len(n, 1n+rp)) == n : Nat}

def q4_qsa_partition_conserved(n, rp):
  L.nat_div_mod_r(n, rp)

# promise: the QSA rolling tail always holds strictly fewer than compress_ratio tokens.
# harm: a full group left in the tail would overflow the fixed tail buffer instead of flushing to compressed keys.
# catches: q4_qsa_tail_len returning compress_ratio instead of mod
law q4_qsa_tail_lt_ratio:
  for +n: Nat
  for +rp: Nat
  {Nat.is_lt(q4_qsa_tail_len(n, 1n+rp), 1n+rp) == True{} : Bool}

def q4_qsa_tail_lt_ratio(n, rp):
  L.nat_mod_lt(n, rp)

# promise: QSA never enables sparse pruning while the visible causal prefix fits within the token budget.
# harm: pruning keys at or below budget would drop valid tokens that exact QSA must attend to.
# catches: Nat.is_gt replaced by Nat.is_ge in q4_qsa_use_sparse
law q4_qsa_dense_within_budget:
  for +n: Nat
  for +extra: Nat
  {q4_qsa_use_sparse(n, Nat.add(n, extra)) == False{} : Bool}

def q4_qsa_dense_within_budget(n, extra):
  q4_gt_le_false(n, extra)

# promise: QSA enables sparse selection as soon as the visible prefix exceeds the token budget.
# harm: failing to switch to sparse mode past budget would degrade long-context attention to O(N) and diverge from Qwen4.
# catches: q4_qsa_use_sparse returning False unconditionally
law q4_qsa_sparse_above_budget:
  for +b: Nat
  for +extra: Nat
  {q4_qsa_use_sparse(Nat.add(b, 1n+extra), b) == True{} : Bool}

def q4_qsa_sparse_above_budget(b, extra):
  q4_gt_add_succ_true(b, extra)

# promise: a query row at the dense limit holds no more complete blocks than the budget, so the masked prefill softmax skips the mask only for rows whose blocks are all attended.
# harm: a row past the budget's blocks run as dense would attend to blocks the selection drops, and the prefill would differ from the model.
# catches: the limit one block too far (`Nat.add(budget, compress_ratio)`: a row with one block more than the budget run as dense)
law q4_qsa_dense_limit_within:
  for +b: Nat
  for +rp: Nat
  {q4_qsa_complete_groups(q4_qsa_dense_limit(b, 1n+rp), 1n+rp) == q4_qsa_complete_groups(b, 1n+rp) : Nat}

def q4_qsa_dense_limit_within(b, rp):
  L.nat_div_split(Nat.div(b, 1n+rp), rp, rp, L.nat_lt_succ_self(rp))

def q4_mul_succ_eq_succ_add(+m: Nat, +cp: Nat) -> {Nat.mul(1n+m, 1n+cp) == 1n+Nat.add(Nat.mul(m, 1n+cp), cp) : Nat}:
  %L.nat_add_succ_r(Nat.mul(m, 1n+cp), cp) : {Nat.mul(1n+m, 1n+cp) == _ : Nat}
  L.nat_add_comm(1n+cp, Nat.mul(m, 1n+cp))

# promise: one position past the dense limit starts a block the budget does not hold, so every row for which the selection writes no mask is run as dense and the softmax never reads a mask that was not written.
# harm: a row with the budget's blocks and a tail run as sparse reads mask words nobody wrote (what an earlier launch left in the workspace), so a prefill depends on what ran before it and two lanes prefilling in turn lose token identity.
# catches: the limit left at the budget (`q4_qsa_dense_limit` returns `budget`: the rows that see up to compress_ratio - 1 positions more read an unwritten mask)
law q4_qsa_dense_limit_reaches:
  for +b: Nat
  for +rp: Nat
  {q4_qsa_complete_groups(1n+q4_qsa_dense_limit(b, 1n+rp), 1n+rp) == 1n+q4_qsa_complete_groups(b, 1n+rp) : Nat}

def q4_qsa_dense_limit_reaches(b, rp):
  +k = Nat.div(b, 1n+rp)
  %q4_mul_succ_eq_succ_add(k, rp) : {Nat.div(_, 1n+rp) == 1n+k : Nat}
  L.nat_div_mul(1n+k, rp)

# promise: a zero shared-expert width is accepted for MoE models without a shared expert.
# harm: refusing sf == 0 would block Qwen3-30B-A3B and other shared-expert-free MoE checkpoints.
# catches: adding sf > 0 to q4_moe_shared_valid
law q4_moe_shared_zero_allowed:
  {q4_moe_shared_valid(0n) == True{} : Bool}

def q4_moe_shared_zero_allowed():
  {==}

# promise: any shared-expert width that is not a multiple of 128 channels is rejected.
# harm: unaligned shared-expert widths would violate the 128-channel TPC activation vector block.
# catches: the alignment checked modulo 64 instead of 128 in q4_moe_shared_valid
law q4_moe_shared_unaligned_rejected:
  for +sf: Nat
  for h: {Nat.is_eq(Nat.mod(sf, 128n), 0n) == False{} : Bool}
  {q4_moe_shared_valid(sf) == False{} : Bool}

def q4_moe_shared_unaligned_rejected(sf, h):
  h

# promise: every shared-expert width that is a multiple of 128 channels is accepted.
# harm: refusing an aligned shared expert would block checkpoints the kernels can run.
# catches: q4_moe_shared_valid accepting only sf == 0
law q4_moe_shared_aligned_allowed:
  for +q: Nat
  {q4_moe_shared_valid(Nat.mul(q, 128n)) == True{} : Bool}

def q4_moe_shared_aligned_allowed(q):
  %Equal.sym(Nat, Nat.mod(Nat.mul(q, 128n), 128n), 0n, L.nat_mod_mul(q, 127n)) : {Nat.is_eq(_, 0n) == True{} : Bool}
  {==}

# promise: the wide MoE intermediate width holds all ne routed experts of width ef and the shared expert of width sf side by side.
# harm: under-sizing the dense-masked MLP would truncate routed or shared expert channels, or overlap them, and corrupt outputs.
# catches: Nat.add replaced by Nat.max in q4_moe_wide_inter
law q4_moe_wide_covers_both:
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(Nat.add(Nat.mul(ne, ef), sf), q4_moe_wide_inter(ne, ef, sf)) == True{} : Bool}

def q4_moe_wide_covers_both(ne, ef, sf):
  L.nat_le_refl(Nat.add(Nat.mul(ne, ef), sf))

# promise: the wide MoE intermediate width never exceeds the routed experts and the shared expert side by side, the channels the packed weights hold.
# harm: a wider dense-masked MLP would read GEMM weight channels past the packed experts.
# catches: a 128-channel pad added to q4_moe_wide_inter
law q4_moe_wide_within:
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(q4_moe_wide_inter(ne, ef, sf), Nat.add(Nat.mul(ne, ef), sf)) == True{} : Bool}

def q4_moe_wide_within(ne, ef, sf):
  L.nat_le_refl(Nat.add(Nat.mul(ne, ef), sf))

# promise: the device dense-GEMM MLP width never exceeds the full wide MoE width.
# harm: allocating more dense MLP channels in routed mode than in dense-masked mode would waste HBM or mis-size buffers.
# catches: routed arm returning ne * ef + sf + 1 instead of sf
law q4_moe_device_le_wide:
  for routed: Bool
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(q4_moe_device_inter(routed, ne, ef, sf), q4_moe_wide_inter(ne, ef, sf)) == True{} : Bool}

def q4_moe_device_le_wide(routed, ne, ef, sf):
  match routed:
    case True{}:
      L.nat_add_le_l(Nat.mul(ne, ef), sf)
    case False{}:
      L.nat_le_refl(Nat.add(Nat.mul(ne, ef), sf))

# promise: in routed mode the device dense-GEMM MLP width holds the shared expert's sf channels.
# harm: a narrower dense MLP would drop shared-expert channels from every MoE layer's output.
# catches: the routed arm of q4_moe_device_inter returning 0 (the shared expert dropped)
law q4_moe_device_routed_covers_shared:
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(sf, q4_moe_device_inter(True{}, ne, ef, sf)) == True{} : Bool}

def q4_moe_device_routed_covers_shared(ne, ef, sf):
  L.nat_le_refl(sf)

# promise: in routed mode the device dense-GEMM MLP width never exceeds the shared expert's sf channels, the only ones packed for it.
# harm: a wider routed dense MLP would size its GEMMs past the packed shared-expert weights and fail the load or read past them.
# catches: the routed arm of q4_moe_device_inter returning the full wide width
law q4_moe_device_routed_within:
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(q4_moe_device_inter(True{}, ne, ef, sf), sf) == True{} : Bool}

def q4_moe_device_routed_within(ne, ef, sf):
  L.nat_le_refl(sf)

# promise: in dense-masked mode the device MLP width holds every routed expert and the shared expert side by side.
# harm: a narrower dense-masked MLP would drop routed or shared expert channels from every MoE layer's output.
# catches: the dense arm of q4_moe_device_inter returning sf alone (the routed experts dropped)
law q4_moe_device_dense_covers_all:
  for +ne: Nat
  for +ef: Nat
  for +sf: Nat
  {Nat.is_le(Nat.add(Nat.mul(ne, ef), sf), q4_moe_device_inter(False{}, ne, ef, sf)) == True{} : Bool}

def q4_moe_device_dense_covers_all(ne, ef, sf):
  L.nat_le_refl(Nat.add(Nat.mul(ne, ef), sf))

# promise: DFlash2 drafter configs with zero KV heads are always rejected.
# harm: zero KV heads would divide by zero when computing GQA group size.
# catches: the nkv > 0 guard and the nh % nkv check both dropped in q4_dflash2_heads_valid (the guard alone is backed up by the check, since nh % 0 = nh)
law q4_dflash2_zero_kv_rejected:
  for +nh: Nat
  for +dh: Nat
  {q4_dflash2_heads_valid(nh, 0n, dh) == False{} : Bool}

def q4_dflash2_zero_kv_rejected(nh, dh):
  match nh:
    case 0n: {==}
    case 1n+_: {==}

# promise: DFlash2 accepts both the 16Q/2KV (Qwen4) and 32Q/8KV (Qwen3.6) head geometries.
# harm: an overly restrictive head check would block either Qwen4 or Qwen3.6 DFlash2 drafters.
# catches: q4_dflash2_heads_valid pinning nkv == 8 or returning False
law q4_dflash2_heads_liveness:
  {Bool.and(q4_dflash2_heads_valid(16n, 2n, 128n), q4_dflash2_heads_valid(32n, 8n, 128n)) == True{} : Bool}

def q4_dflash2_heads_liveness():
  {==}

# promise: a DFlash2 projection width holds every one of its heads' channels.
# harm: a narrowed q / k / v projection would make the graph write past its tensors or the packer refuse the checkpoint's weights.
# catches: the head count dropped (returning dh, one head's width)
law q4_dflash2_proj_dim_covers_heads:
  for +n: Nat
  for +d: Nat
  {Nat.is_le(Nat.mul(n, d), q4_dflash2_proj_dim(n, d)) == True{} : Bool}

def q4_dflash2_proj_dim_covers_heads(n, d):
  L.nat_le_refl(Nat.mul(n, d))

# promise: a DFlash2 projection width never exceeds heads * dh channels.
# harm: a wider projection would no longer match the checkpoint's weight shapes and would waste HBM.
# catches: an extra head added ((heads + 1) * dh)
law q4_dflash2_proj_dim_within:
  for +n: Nat
  for +d: Nat
  {Nat.is_le(q4_dflash2_proj_dim(n, d), Nat.mul(n, d)) == True{} : Bool}

def q4_dflash2_proj_dim_within(n, d):
  L.nat_le_refl(Nat.mul(n, d))

# promise: a query group times the KV head count never exceeds the query heads.
# harm: an oversized group would lay out more query rows per KV head than the projection holds, reading past it.
# catches: the group rounded up (ceil(nh / nkv)) instead of down
law q4_attn_group_within:
  for +nh: Nat
  for +kp: Nat
  {Nat.is_le(Nat.mul(q4_attn_group(nh, 1n+kp), 1n+kp), nh) == True{} : Bool}

def q4_attn_group_within(nh, kp):
  L.nat_align_down_le(nh, kp)

# promise: when the query heads are a multiple of the KV heads, the groups cover every query head.
# harm: an undersized group would drop query heads from attention, changing the drafts.
# catches: the group fixed at 1 query head per KV head
law q4_attn_group_covers:
  for +g: Nat
  for +kp: Nat
  {Nat.is_le(Nat.mul(g, 1n+kp), Nat.mul(q4_attn_group(Nat.mul(g, 1n+kp), 1n+kp), 1n+kp)) == True{} : Bool}

def q4_attn_group_covers(g, kp):
  %Equal.sym(Nat, Nat.div(Nat.mul(g, 1n+kp), 1n+kp), g, L.nat_div_mul(g, kp)) : {Nat.is_le(Nat.mul(g, 1n+kp), Nat.mul(_, 1n+kp)) == True{} : Bool}
  L.nat_le_refl(Nat.mul(g, 1n+kp))

# promise: the QSA indexer projection width holds every query and key head of the indexer.
# harm: a narrowed projection would make the indexer's split read past its tensor or the packer refuse the checkpoint's index_qk_proj.
# catches: the key heads dropped (n_heads * head_dim)
law q4_qsa_proj_dim_covers_heads:
  for +n: Nat
  for +k: Nat
  for +d: Nat
  {Nat.is_le(Nat.mul(Nat.add(n, k), d), q4_qsa_proj_dim(n, k, d)) == True{} : Bool}

def q4_qsa_proj_dim_covers_heads(n, k, d):
  L.nat_le_refl(Nat.mul(Nat.add(n, k), d))

# promise: the QSA indexer projection width never exceeds (n_heads + kv_heads) * head_dim.
# harm: a wider projection would no longer match the checkpoint's index_qk_proj shape and would waste HBM.
# catches: an extra head added ((n_heads + kv_heads + 1) * head_dim)
law q4_qsa_proj_dim_within:
  for +n: Nat
  for +k: Nat
  for +d: Nat
  {Nat.is_le(q4_qsa_proj_dim(n, k, d), Nat.mul(Nat.add(n, k), d)) == True{} : Bool}

def q4_qsa_proj_dim_within(n, k, d):
  L.nat_le_refl(Nat.mul(Nat.add(n, k), d))

# promise: any DFlash2 target layer tap index at or past n_layers is rejected.
# harm: tapping a non-existent target layer would index past the target layer array during context capture.
# catches: Nat.is_lt changed to Nat.is_le in q4_dflash2_tap_in_bounds
law q4_dflash2_tap_oob_rejected:
  for +nl: Nat
  for +extra: Nat
  {q4_dflash2_tap_in_bounds(Nat.add(nl, extra), nl) == False{} : Bool}

def q4_dflash2_tap_oob_rejected(nl, extra):
  Equal.sym(Bool, False{}, Nat.is_lt(Nat.add(nl, extra), nl), q4_lt_add_r_false(nl, extra))

# promise: layer 0 is accepted as a DFlash2 tap whenever the target has at least one layer.
# harm: an overly strict tap check would refuse valid target_layer_ids.
# catches: q4_dflash2_tap_in_bounds returning False unconditionally
law q4_dflash2_tap_liveness:
  for +nlp: Nat
  {q4_dflash2_tap_in_bounds(0n, 1n+nlp) == True{} : Bool}

def q4_dflash2_tap_liveness(nlp):
  {==}

def q4_le_implies_lt_succ(p: Nat, q: Nat, h: {Nat.is_le(p, q) == True{} : Bool}) -> {Nat.is_lt(p, 1n+q) == True{} : Bool}:
  match p:
    case 0n: {==}
    case 1n+pp:
      match q:
        case 0n: L.bool_absurd({Nat.is_lt(1n+pp, 1n) == True{} : Bool}, h)
        case 1n+qq: q4_le_implies_lt_succ(pp, qq, h)

def q4_lt_refl_false(a: Nat) -> {Nat.is_lt(a, a) == False{} : Bool}:
  match a:
    case 0n: {==}
    case 1n+p: q4_lt_refl_false(p)

def q4_align128_ge_absurd(
  +x: Nat,
  +a: Nat,
  +q: Nat,
  +r: Nat,
  hb: {Nat.is_lt(q, x) == True{} : Bool},
  hr_lt: {Nat.is_lt(r, 128n) == True{} : Bool},
  h_eq: {Nat.add(q, r) == a : Nat},
  ha: {a == Nat.add(x, 127n) : Nat}
) -> {Nat.is_le(x, q) == True{} : Bool}:
  hr_le = Equal.trans(Bool, Nat.is_le(r, 127n), Nat.is_lt(r, 128n), True{}, Equal.sym(Bool, Nat.is_lt(r, 128n), Nat.is_le(r, 127n), L.nat_lt_succ_eq_le(r, 127n)), hr_lt)
  h_sum_lt = L.nat_add_lt_le_mono(q, x, r, 127n, hb, hr_le)
  h_qr_a = L.nat_lt_subst_r(Nat.add(q, r), Nat.add(x, 127n), a, Equal.sym(Nat, a, Nat.add(x, 127n), ha), h_sum_lt)
  h_aa_lt = L.nat_lt_subst_l(Nat.add(q, r), a, a, h_eq, h_qr_a)
  h_false = Equal.trans(Bool, True{}, Nat.is_lt(a, a), False{}, Equal.sym(Bool, Nat.is_lt(a, a), True{}, h_aa_lt), q4_lt_refl_false(a))
  L.bool_absurd_tf({Nat.is_le(x, q) == True{} : Bool}, h_false)

def q4_align128_ge_case(+x: Nat, b: Bool, hb: {Nat.is_lt(Nat.mul(Nat.div(Nat.add(x, 127n), 128n), 128n), x) == b : Bool}) -> {Nat.is_le(x, Nat.mul(Nat.div(Nat.add(x, 127n), 128n), 128n)) == True{} : Bool}:
  match b:
    case False{}:
      L.nat_not_lt_imp_le(Nat.mul(Nat.div(Nat.add(x, 127n), 128n), 128n), x, hb)
    case True{}:
      q4_align128_ge_absurd(
        x,
        Nat.add(x, 127n),
        Nat.mul(Nat.div(Nat.add(x, 127n), 128n), 128n),
        Nat.mod(Nat.add(x, 127n), 128n),
        hb,
        L.nat_mod_lt(Nat.add(x, 127n), 127n),
        L.nat_div_mod_r(Nat.add(x, 127n), 127n),
        {==}
      )

# promise: a zero 1-based PLE layer id is always rejected.
# harm: accepting 0 for a 1-based ple_layer_id would underflow when converting to a 0-based layer index.
# catches: the 0 < ple_id guard (Nat.is_lt(0n, ple_id)) dropped in q4_ple_layer_id_valid
law q4_ple_layer_id_zero_rejected:
  for +nl: Nat
  {q4_ple_layer_id_valid(0n, nl) == False{} : Bool}

def q4_ple_layer_id_zero_rejected(nl):
  {==}

# promise: any 1-based PLE layer id past n_layers is always rejected.
# harm: an out-of-range ple_layer_id would never match any decoder layer or index past the layer array.
# catches: Nat.is_le(ple_id, n_layers) guard dropped in q4_ple_layer_id_valid
law q4_ple_layer_id_oob_rejected:
  for +nl: Nat
  for +extra: Nat
  {q4_ple_layer_id_valid(Nat.add(nl, 1n+extra), nl) == False{} : Bool}

def q4_ple_layer_id_oob_rejected(nl, extra):
  %q4_le_add_succ_false(nl, extra) : {Bool.and(Nat.is_lt(0n, Nat.add(nl, 1n+extra)), _) == False{} : Bool}
  q4_bool_and_false_r(Nat.is_lt(0n, Nat.add(nl, 1n+extra)))

# promise: converting any valid 1-based PLE layer id produces a 0-based index strictly below n_layers.
# harm: an off-by-one conversion would index past the decoder layer table during PLE binding.
# catches: Nat.pred dropped in q4_ple_layer_idx
law q4_ple_layer_idx_in_bounds:
  for +pid: Nat
  for +nl: Nat
  for h: {q4_ple_layer_id_valid(pid, nl) == True{} : Bool}
  {Nat.is_lt(q4_ple_layer_idx(pid), nl) == True{} : Bool}

def q4_ple_layer_idx_in_bounds(pid, nl, h):
  match pid:
    case 0n:
      L.bool_absurd({Nat.is_lt(0n, nl) == True{} : Bool}, h)
    case 1n+p:
      match nl:
        case 0n:
          L.bool_absurd({Nat.is_lt(Nat.sub(p, 0n), 0n) == True{} : Bool}, h)
        case 1n+q:
          %Equal.sym(Nat, Nat.sub(p, 0n), p, L.nat_sub_zero_r(p)) : {Nat.is_lt(_, 1n+q) == True{} : Bool}
          q4_le_implies_lt_succ(p, q, h)

# promise: every 1-based PLE layer id from 1 up to n_layers is accepted.
# harm: refusing a valid ple_layer_id would refuse a checkpoint the engine runs, and leave the index law about no id.
# catches: q4_ple_layer_id_valid returning False unconditionally
law q4_ple_layer_id_valid_within:
  for +p: Nat
  for +e: Nat
  {q4_ple_layer_id_valid(1n+p, Nat.add(1n+p, e)) == True{} : Bool}

def q4_ple_layer_id_valid_within(p, e):
  L.nat_add_le_r(1n+p, e)

# promise: the 0-based layer index of 1-based PLE layer id p + 1 is p, the layer the checkpoint names.
# harm: an index that stays in bounds but names another layer binds PLE to the wrong decoder layer.
# catches: q4_ple_layer_idx returning 0 (every PLE bound to the first layer)
law q4_ple_layer_idx_exact:
  for +p: Nat
  {q4_ple_layer_idx(1n+p) == p : Nat}

def q4_ple_layer_idx_exact(p):
  L.nat_sub_zero_r(p)

# promise: the QSA gather slot count is always a multiple of 128.
# harm: an unaligned gather buffer breaks gaudium_qsa_gather and gaudium_qsa_sp_softmax's 128-slot VPERM blocks.
# catches: 128-slot alignment removed from q4_qsa_gather_slots
law q4_qsa_gather_slots_aligned:
  for +nblk: Nat
  {Nat.mod(q4_qsa_gather_slots(nblk), 128n) == 0n : Nat}

def q4_qsa_gather_slots_aligned(nblk):
  L.nat_mod_mul(Nat.div(Nat.add(Nat.add(Nat.mul(4n, nblk), 4n), 127n), 128n), 127n)

# promise: the QSA gather slot count always holds all 4*nblk block slots plus the 4 tail slots.
# harm: under-sizing the gather buffer would truncate tail tokens or fail the Synapse glue size check.
# catches: + 4n dropped from q4_qsa_gather_slots
law q4_qsa_gather_slots_covers_budget:
  for +nblk: Nat
  {Nat.is_le(Nat.add(Nat.mul(4n, nblk), 4n), q4_qsa_gather_slots(nblk)) == True{} : Bool}

def q4_qsa_gather_slots_covers_budget(nblk):
  q4_align128_ge_case(
    Nat.add(Nat.mul(4n, nblk), 4n),
    Nat.is_lt(
      Nat.mul(Nat.div(Nat.add(Nat.add(Nat.mul(4n, nblk), 4n), 127n), 128n), 128n),
      Nat.add(Nat.mul(4n, nblk), 4n)
    ),
    {==}
  )

# ============================================================================
# Engine runtime: prefill tiles, the readout row, recurrent-state pairs
# ============================================================================

# One less than the ladder tile for `n` rows: the widest of 64, 32, 16, 8 and 4 rows that is not
# above `n`, else 1 row. The ladder keeps the set of compiled tile widths small; any width runs.
def q4_ladder_pred(+n: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_ge(n, 2048n), 2047n, Bool.pick(Nat, Nat.is_ge(n, 1024n), 1023n, Bool.pick(Nat, Nat.is_ge(n, 512n), 511n, Bool.pick(Nat, Nat.is_ge(n, 256n), 255n, Bool.pick(Nat, Nat.is_ge(n, 128n), 127n, Bool.pick(Nat, Nat.is_ge(n, 64n), 63n, Bool.pick(Nat, Nat.is_ge(n, 32n), 31n, Bool.pick(Nat, Nat.is_ge(n, 16n), 15n, Bool.pick(Nat, Nat.is_ge(n, 8n), 7n, Bool.pick(Nat, Nat.is_ge(n, 4n), 3n, 0n))))))))))

# Prompt rows the next prefill tile carries: the ladder tile for the rows `left`, at most `cap`
# (the planned tile). Exact rows, never padded: the recurrent state would take the padding in.
def q4_tile_take(+left: Nat, +cap: Nat) -> Nat:
  Nat.min(Nat.min(left, cap), Nat.add(1n, q4_ladder_pred(Nat.min(left, cap))))

# Byte offset of the last row of a tile of `rows` rows of `row_bytes` bytes each (the activation
# buffers are row-major `{width, rows}`).
def q4_last_row_off(+rows: Nat, +row_bytes: Nat) -> Nat:
  Nat.mul(Nat.sub(rows, 1n), row_bytes)

# The buffer of a recurrent-state pair a pass binds: side `out` (False: the pass's input, True:
# its output) at state parity `p` (False: buffer 0 is the input).
def q4_pair_slot(out: Bool, p: Bool) -> Bool:
  Bool.xor(out, p)

# The state parity of the pass after a pass at parity `p`.
def q4_next_parity(p: Bool) -> Bool:
  Bool.not(p)

# promise: a prefill tile never carries more prompt rows than are left.
# harm: a tile past the prompt's end reads ids past the prompt and writes KV and recurrent state for tokens that do not exist.
# catches: the rows-left bound dropped (the ladder tile of the cap alone)
law q4_tile_take_le_left:
  for +left: Nat
  for +cap: Nat
  {Nat.is_le(q4_tile_take(left, cap), left) == True{} : Bool}

def q4_tile_take_le_left(left, cap):
  L.nat_le_trans(Nat.min(Nat.min(left, cap), Nat.add(1n, q4_ladder_pred(Nat.min(left, cap)))), Nat.min(left, cap), left, L.nat_min_le_l(Nat.min(left, cap), Nat.add(1n, q4_ladder_pred(Nat.min(left, cap)))), L.nat_min_le_l(left, cap))

# promise: a prefill tile never carries more rows than the planned tile, whose row buffers it writes.
# harm: a wider tile writes its activations past the end of the planned row buffers.
# catches: the cap dropped (the ladder tile of the rows left alone)
law q4_tile_take_le_cap:
  for +left: Nat
  for +cap: Nat
  {Nat.is_le(q4_tile_take(left, cap), cap) == True{} : Bool}

def q4_tile_take_le_cap(left, cap):
  L.nat_le_trans(Nat.min(Nat.min(left, cap), Nat.add(1n, q4_ladder_pred(Nat.min(left, cap)))), Nat.min(left, cap), cap, L.nat_min_le_l(Nat.min(left, cap), Nat.add(1n, q4_ladder_pred(Nat.min(left, cap)))), L.nat_min_le_r(left, cap))

# promise: while prompt rows are left and the planned tile holds a row, the next prefill tile carries at least one row, so prefill ends.
# harm: a tile of zero rows loops forever without moving through the prompt.
# catches: the one-row step of the ladder returning 0 rows (the succ dropped)
law q4_tile_take_progress:
  for +lp: Nat
  for +cp: Nat
  {Nat.is_gt(q4_tile_take(1n+lp, 1n+cp), 0n) == True{} : Bool}

def q4_tile_take_progress(lp, cp):
  {==}

# promise: the readout reads the tile's last row: the row ends exactly where the tile's rows end.
# harm: a row past the tile (or an earlier row) is not the last prompt token, and the first generated token is picked from it.
# catches: the offset of row `rows` instead of row `rows - 1`
law q4_last_row_ends_tile:
  for +k: Nat
  for +b: Nat
  {Nat.add(q4_last_row_off(1n+k, b), b) == Nat.mul(1n+k, b) : Nat}

def q4_sub_zero_rev(+a: Nat) -> {a == Nat.sub(a, 0n) : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      {==}

def q4_last_row_ends_tile(k, b):
  %q4_sub_zero_rev(k) : {Nat.add(Nat.mul(_, b), b) == Nat.add(b, Nat.mul(k, b)) : Nat}
  L.nat_add_comm(Nat.mul(k, b), b)

# promise: a pass writes the other buffer of a recurrent-state pair than the one it reads.
# harm: the state kernels read state they are overwriting in the same launch, and the launch check refuses a buffer bound twice.
# catches: the output side bound to the parity's buffer (xor replaced by the parity alone)
law q4_pair_in_out_differ:
  for p: Bool
  {q4_pair_slot(True{}, p) == Bool.not(q4_pair_slot(False{}, p)) : Bool}

def q4_pair_in_out_differ(p):
  match p:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: the pass after a pass reads the buffer that pass wrote.
# harm: decode resumes from the recurrent state before the last pass, and the stream leaves the K=0 reference.
# catches: the parity not flipped between passes (q4_next_parity returning p)
law q4_next_pass_reads_written:
  for p: Bool
  {q4_pair_slot(False{}, q4_next_parity(p)) == q4_pair_slot(True{}, p) : Bool}

def q4_next_pass_reads_written(p):
  match p:
    case True{}:
      {==}
    case False{}:
      {==}

# ============================================================================
# Speculative decoding with a block drafter (DFlash2)
# ============================================================================

# Context positions the caches, the RoPE tables and the graphs are planned for: the served
# context `max_ctx`, plus the rows a speculative step may write past the last admitted position
# (`step_rows`; 0 without a drafter). Admission stays on `max_ctx`: a step starts at a cursor
# below it and writes `step_rows` rows from there.
def q4_spec_rows(+max_ctx: Nat, +step_rows: Nat) -> Nat:
  Nat.add(max_ctx, step_rows)

# Whether the next speculative step may read state checkpoint `a` (the row the card's verify
# accepted) of the `slots` checkpoints the step wrote.
def q4_slot_ok(+a: Nat, +slots: Nat) -> Bool:
  Nat.is_lt(a, slots)

# Whether a request decodes with the speculative step: the drafter is on for it (`on`), and the
# request is greedy (the verify keeps the card's argmax), asks for no log-probabilities (the step
# has no readout of them) and forces no tokens (teacher forcing reads every row of the K = 0 run).
def q4_spec_path(on: Bool, greedy: Bool, logprobs: Bool, forced: Bool) -> Bool:
  Bool.and(Bool.and(on, greedy), Bool.not(Bool.or(logprobs, forced)))

# promise: the planned positions hold every row a speculative step writes from a cursor inside the served context.
# harm: the last steps of a long reply write KV and RoPE rows past the end of their buffers.
# catches: the step rows dropped (the served context alone)
law q4_spec_rows_cover_step:
  for +m: Nat
  for +s: Nat
  {Nat.is_le(Nat.add(m, s), q4_spec_rows(m, s)) == True{} : Bool}

def q4_spec_rows_cover_step(m, s):
  L.nat_le_refl(Nat.add(m, s))

# promise: the planned positions never exceed the served context plus one step's rows, the last position a step can write.
# harm: planning positions no step writes wastes HBM and lowers the largest context the block selection accepts.
# catches: the step rows counted twice in q4_spec_rows
law q4_spec_rows_within:
  for +m: Nat
  for +s: Nat
  {Nat.is_le(q4_spec_rows(m, s), Nat.add(m, s)) == True{} : Bool}

def q4_spec_rows_within(m, s):
  L.nat_le_refl(Nat.add(m, s))

# promise: a checkpoint slot at or past the slots the step wrote is never read.
# harm: the next step resumes from state no pass wrote, and the stream leaves the K=0 reference.
# catches: the bound compared with is_le (slot `slots` accepted)
law q4_slot_ok_refuses_past:
  for +s: Nat
  for +e: Nat
  {q4_slot_ok(Nat.add(s, e), s) == False{} : Bool}

def q4_slot_ok_refuses_past(s, e):
  G.g_nat_lt_add_r_false(s, e)

# promise: the first checkpoint of a step that wrote any is readable.
# catches: a constant False (no step ever continues)
law q4_slot_ok_first:
  for +sp: Nat
  {q4_slot_ok(0n, 1n+sp) == True{} : Bool}

def q4_slot_ok_first(sp):
  {==}

# promise: a request with the drafter off never takes the speculative step.
# harm: a request that turned speculation off still runs the drafter.
# catches: the drafter switch ignored
law q4_spec_path_off:
  for g: Bool
  for lp: Bool
  for f: Bool
  {q4_spec_path(False{}, g, lp, f) == False{} : Bool}

def q4_spec_path_off(g, lp, f):
  {==}

# promise: a sampled request never takes the speculative step.
# harm: the greedy verify replaces sampled tokens with argmax tokens.
# catches: the greedy check dropped
law q4_spec_path_greedy_only:
  for on: Bool
  for lp: Bool
  for f: Bool
  {q4_spec_path(on, False{}, lp, f) == False{} : Bool}

def q4_spec_path_greedy_only(on, lp, f):
  match on:
    case True{}:
      {==}
    case False{}:
      {==}

# promise: a request that asks for log-probabilities never takes the speculative step.
# harm: the reply comes back without the log-probabilities it asked for.
# catches: the log-probability check dropped
law q4_spec_path_no_logprobs:
  for on: Bool
  for g: Bool
  for f: Bool
  {q4_spec_path(on, g, True{}, f) == False{} : Bool}

def q4_spec_path_no_logprobs(on, g, f):
  match on:
    case True{}:
      match g:
        case True{}:
          {==}
        case False{}:
          {==}
    case False{}:
      {==}

# promise: a teacher-forced request never takes the speculative step.
# harm: the forced tokens are ignored and the forks against the reference are never recorded.
# catches: the forced-token check dropped
law q4_spec_path_no_forced:
  for on: Bool
  for g: Bool
  for lp: Bool
  {q4_spec_path(on, g, lp, True{}) == False{} : Bool}

def q4_spec_path_no_forced(on, g, lp):
  match on:
    case True{}:
      match g:
        case True{}:
          match lp:
            case True{}:
              {==}
            case False{}:
              {==}
        case False{}:
          {==}
    case False{}:
      {==}

# promise: a greedy request with the drafter on, no log-probabilities and no forced tokens takes the speculative step.
# catches: a constant False (the drafter never runs)
law q4_spec_path_runs:
  for w: Bool
  {q4_spec_path(True{}, True{}, False{}, False{}) == True{} : Bool}

def q4_spec_path_runs(w):
  {==}

# Whether the QSA block selection can rank every index block of `positions` planned positions in
# groups of `ratio` tokens (a partial last block is a block): it ranks at most `max_blocks` blocks,
# the blocks its tie bitmap has a bit for (a property of the kernel build, passed in by the Rust shell). The
# product is of the two kernel constants, never of a value a client sets.
def q4_qsa_blocks_fit(+positions: Nat, +ratio: Nat, +max_blocks: Nat) -> Bool:
  Nat.is_le(positions, Nat.mul(max_blocks, ratio))

# promise: a plan with a position past the last index block the block selection can rank is refused.
# harm: the selection's 16-bit block keys wrap past the limit and the last positions attend to the wrong blocks.
# catches: a partial last block not counted (positions floor-divided by the ratio)
law q4_qsa_blocks_fit_refuses_past:
  for +rp: Nat
  for +mb: Nat
  for +e: Nat
  {q4_qsa_blocks_fit(Nat.add(Nat.mul(mb, 1n+rp), 1n+e), 1n+rp, mb) == False{} : Bool}

def q4_qsa_blocks_fit_refuses_past(rp, mb, e):
  G.g_nat_le_add_succ_false(Nat.mul(mb, 1n+rp), e)

# promise: a plan whose positions all fall in index blocks the block selection can rank is accepted.
# catches: the ratio dropped (positions compared with the block limit)
law q4_qsa_blocks_fit_within:
  for +rp: Nat
  for +mb: Nat
  for +d: Nat
  {q4_qsa_blocks_fit(Nat.sub(Nat.mul(mb, 1n+rp), d), 1n+rp, mb) == True{} : Bool}

def q4_qsa_blocks_fit_within(rp, mb, d):
  G.g_nat_sub_le_self(Nat.mul(mb, 1n+rp), d)

# Whether a speculative step may verify `k` drafts after its anchor when the drafter drafts blocks
# of `block` rows: at least one draft, and the anchor and its drafts fit in one block. The step's
# buffers, its checkpoint slots and the drafter's next block are planned at `block` rows, and the
# plan's positions leave `block` rows past the context, so a wider step would run past all four.
def q4_spec_width_ok(+k: Nat, +block: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, k), Nat.is_lt(k, block))

# promise: a step that verifies no draft is never a speculative width.
# catches: the zero-draft check dropped (only the block bound kept)
law q4_spec_width_ok_refuses_zero:
  for +b: Nat
  {q4_spec_width_ok(0n, b) == False{} : Bool}

def q4_spec_width_ok_refuses_zero(b):
  {==}

# promise: a width whose anchor and drafts do not fit in one drafter block is refused.
# harm: the step writes rows past its planned buffers, checkpoint slots and the context's position slack.
# catches: the block bound compared with is_le (a width of a whole block accepted)
law q4_spec_width_ok_refuses_past:
  for +b: Nat
  for +e: Nat
  {q4_spec_width_ok(Nat.add(b, e), b) == False{} : Bool}

def q4_spec_width_ok_refuses_past(b, e):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(b, e), b), False{}, G.g_nat_lt_add_r_false(b, e)) : {Bool.and(Nat.is_lt(0n, Nat.add(b, e)), _) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_lt(0n, Nat.add(b, e)))

# promise: every width from one draft up to a whole block less its anchor is accepted.
# catches: the block bound off by one (the widest width of a block refused)
law q4_spec_width_ok_within:
  for +kp: Nat
  for +e: Nat
  {q4_spec_width_ok(1n+kp, Nat.add(1n+kp, 1n+e)) == True{} : Bool}

def q4_spec_width_ok_within(kp, e):
  G.g_bool_and_tt(Nat.is_lt(0n, 1n+kp), Nat.is_lt(1n+kp, Nat.add(1n+kp, 1n+e)), {==}, G.g_nat_lt_add_succ(1n+kp, e))

# ============================================================================
# Fused hyper-connection combine + norm kernel shape eligibility
# ============================================================================

# Whether `gaudium_hc_comb_norm` can fuse a hyper-connection write-back with the next
# per-stream RMSNorm: `hid` is a positive multiple of 256 (two 128-lane BF16 vector loads per
# block) with `hid / 256 <= vlm_blocks` (fitting the kernel's static VLM staging), and
# `1 <= hc <= max_streams` (fitting the injection weight broadcast).
def q4_hc_comb_norm_fits(+hid: Nat, +hc: Nat, +vlm_blocks: Nat, +max_streams: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)),
    Bool.and(
      Nat.is_le(Nat.div(hid, 256n), vlm_blocks),
      Bool.and(Nat.is_le(1n, hc), Nat.is_le(hc, max_streams))
    )
  )

# promise: a zero hidden width is never accepted for fused hyper-connection combine-norm.
# harm: zero width breaks the kernel's positive block-count assumption and glue validation.
# catches: positive-width check dropped (hid == 0 accepted)
law q4_hc_comb_norm_refuses_zero_hid:
  for +hc: Nat
  for +vb: Nat
  for +ms: Nat
  {q4_hc_comb_norm_fits(0n, hc, vb, ms) == False{} : Bool}

def q4_hc_comb_norm_refuses_zero_hid(hc, vb, ms):
  {==}

# promise: any hidden width not divisible by 256 is refused for fused hyper-connection combine-norm.
# harm: the kernel issues pairs of 128-lane BF16 vector loads across HID / 256 blocks, so an unaligned width truncates tail channels.
# catches: 256-channel alignment check dropped
law q4_hc_comb_norm_refuses_unaligned:
  for +q: Nat
  for +r: Nat
  for +hc: Nat
  for +vb: Nat
  for +ms: Nat
  {q4_hc_comb_norm_fits(Nat.add(Nat.mul(q, 256n), 1n+Nat.mod(r, 255n)), hc, vb, ms) == False{} : Bool}

def q4_hc_comb_norm_refuses_unaligned(q, r, hc, vb, ms):
  +hid = Nat.add(Nat.mul(q, 256n), 1n+Nat.mod(r, 255n))
  +hm = L.nat_mod_split(q, 1n+Nat.mod(r, 255n), 255n, L.nat_mod_lt(r, 254n))
  %Equal.sym(Nat, Nat.mod(hid, 256n), 1n+Nat.mod(r, 255n), hm) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(_, 0n)), Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), Bool.and(Nat.is_le(1n, hc), Nat.is_le(hc, ms)))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_lt(0n, hid), False{}), False{}, G.g_bool_and_false_r(Nat.is_lt(0n, hid))) : {Bool.and(_, Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), Bool.and(Nat.is_le(1n, hc), Nat.is_le(hc, ms)))) == False{} : Bool}
  {==}

# promise: a hidden width needing more 256-element blocks than the kernel's VLM staging holds is refused.
# harm: exceeding the static VLM staging array overflows per-TPC vector local memory or fails glue validation.
# catches: VLM block limit dropped (any multiple of 256 accepted)
law q4_hc_comb_norm_refuses_over_vlm:
  for +vb: Nat
  for +e: Nat
  for +hc: Nat
  for +ms: Nat
  {q4_hc_comb_norm_fits(Nat.mul(Nat.add(vb, 1n+e), 256n), hc, vb, ms) == False{} : Bool}

def q4_hc_comb_norm_refuses_over_vlm(vb, e, hc, ms):
  +hid = Nat.mul(Nat.add(vb, 1n+e), 256n)
  +hd = L.nat_div_mul(Nat.add(vb, 1n+e), 255n)
  %Equal.sym(Nat, Nat.div(hid, 256n), Nat.add(vb, 1n+e), hd) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), Bool.and(Nat.is_le(_, vb), Bool.and(Nat.is_le(1n, hc), Nat.is_le(hc, ms)))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(vb, 1n+e), vb), False{}, G.g_nat_le_add_succ_false(vb, e)) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), Bool.and(_, Bool.and(Nat.is_le(1n, hc), Nat.is_le(hc, ms)))) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)))

# promise: zero hyper-connection streams is never accepted for fused combine-norm.
# harm: zero streams produces an empty index space and fails glue validation.
# catches: minimum stream count check dropped (hc == 0 accepted)
law q4_hc_comb_norm_refuses_zero_streams:
  for +hid: Nat
  for +vb: Nat
  for +ms: Nat
  {q4_hc_comb_norm_fits(hid, 0n, vb, ms) == False{} : Bool}

def q4_hc_comb_norm_refuses_zero_streams(hid, vb, ms):
  %Equal.sym(Bool, Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(Nat.div(hid, 256n), vb))) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)))

# promise: more hyper-connection streams than the kernel broadcasts is refused.
# harm: streams past the broadcast cap read unbroadcast injection weights and corrupt residual streams.
# catches: maximum stream count check dropped (hc > max_streams accepted)
law q4_hc_comb_norm_refuses_too_many_streams:
  for +hid: Nat
  for +ms: Nat
  for +e: Nat
  for +vb: Nat
  {q4_hc_comb_norm_fits(hid, Nat.add(ms, 1n+e), vb, ms) == False{} : Bool}

def q4_hc_comb_norm_refuses_too_many_streams(hid, ms, e, vb):
  +hc = Nat.add(ms, 1n+e)
  %Equal.sym(Bool, Nat.is_le(hc, ms), False{}, G.g_nat_le_add_succ_false(ms, e)) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), Bool.and(Nat.is_le(1n, hc), _))) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_le(1n, hc), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(1n, hc))) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), _)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_le(Nat.div(hid, 256n), vb), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(Nat.div(hid, 256n), vb))) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(Nat.mod(hid, 256n), 0n)))

# promise: every positive 256-aligned width within the VLM block cap and stream count within 1..=max_streams is accepted.
# catches: VLM block cap off by one (exact cap refused)
law q4_hc_comb_norm_accepts_valid:
  for +kp: Nat
  for +ev: Nat
  for +sp: Nat
  for +es: Nat
  {q4_hc_comb_norm_fits(Nat.mul(1n+kp, 256n), 1n+sp, Nat.add(1n+kp, ev), Nat.add(1n+sp, es)) == True{} : Bool}

def q4_hc_comb_norm_accepts_valid(kp, ev, sp, es):
  +hid = Nat.mul(1n+kp, 256n)
  +hm = L.nat_mod_mul(1n+kp, 255n)
  +hd = L.nat_div_mul(1n+kp, 255n)
  %Equal.sym(Nat, Nat.mod(hid, 256n), 0n, hm) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), Nat.is_eq(_, 0n)), Bool.and(Nat.is_le(Nat.div(hid, 256n), Nat.add(1n+kp, ev)), Bool.and(Nat.is_le(1n, 1n+sp), Nat.is_le(1n+sp, Nat.add(1n+sp, es))))) == True{} : Bool}
  %Equal.sym(Nat, Nat.div(hid, 256n), 1n+kp, hd) : {Bool.and(Bool.and(Nat.is_lt(0n, hid), True{}), Bool.and(Nat.is_le(_, Nat.add(1n+kp, ev)), Bool.and(Nat.is_le(1n, 1n+sp), Nat.is_le(1n+sp, Nat.add(1n+sp, es))))) == True{} : Bool}
  G.g_bool_and_tt(
    Bool.and(Nat.is_lt(0n, hid), True{}),
    Bool.and(Nat.is_le(1n+kp, Nat.add(1n+kp, ev)), Bool.and(Nat.is_le(1n, 1n+sp), Nat.is_le(1n+sp, Nat.add(1n+sp, es)))),
    {==},
    G.g_bool_and_tt(
      Nat.is_le(1n+kp, Nat.add(1n+kp, ev)),
      Bool.and(Nat.is_le(1n, 1n+sp), Nat.is_le(1n+sp, Nat.add(1n+sp, es))),
      L.nat_add_le_r(1n+kp, ev),
      G.g_bool_and_tt(
        Nat.is_le(1n, 1n+sp),
        Nat.is_le(1n+sp, Nat.add(1n+sp, es)),
        L.nat_le_zero(sp),
        L.nat_add_le_r(1n+sp, es)
      )
    )
  )

# ============================================================================
# Qwen4 native MTP drafter bounds (layer count, draft chain, slack, draft vocab)
# ============================================================================

# Whether a checkpoint's MTP head layer count is supported by the engine (`1 <= mtp_layers <= max_layers`).
def q4_mtp_layers_ok(+mtp_layers: Nat, +max_layers: Nat) -> Bool:
  Bool.and(Nat.is_lt(0n, mtp_layers), Nat.is_le(mtp_layers, max_layers))

# Whether a Qwen4 MTP step may chain `kd` drafts given the engine's cap `max_drafts` and
# fresh-window capacity `fresh_slots` (`1 <= kd <= max_drafts` and the `kd - 1` recursive drafts fit).
def q4_mtp_drafts_fit(+kd: Nat, +max_drafts: Nat, +fresh_slots: Nat) -> Bool:
  Bool.and(
    Bool.and(Nat.is_lt(0n, kd), Nat.is_le(kd, max_drafts)),
    Nat.is_le(Nat.sub(kd, 1n), fresh_slots)
  )

# Context position slack rows past `max_ctx` needed by an MTP step of at most `k_max` drafts:
# `k_max + 1` verify/catch-up rows plus `k_max - 1` recursive-draft RoPE rows (`2 * k_max`).
# rusty-bends: total
def q4_mtp_slack_rows(+k_max: Nat) -> Nat:
  Nat.mul(2n, k_max)

# Whether `nvd` is a valid MTP draft-vocabulary size (0 = full `lm_head`, or a 128-aligned subset <= `vocab`).
def q4_mtp_draft_vocab_ok(+nvd: Nat, +vocab: Nat) -> Bool:
  Bool.and(Nat.is_le(nvd, vocab), Nat.is_eq(Nat.mod(nvd, 128n), 0n))

# promise: a checkpoint with zero MTP layers is refused when MTP speculation is requested.
# harm: loading MTP without any MTP layer in the checkpoint would fail weight binding or read missing tensors.
# catches: the positive layer-count check (0 < mtp_layers) dropped in q4_mtp_layers_ok
law q4_mtp_layers_refuses_zero:
  for +ml: Nat
  {q4_mtp_layers_ok(0n, ml) == False{} : Bool}

def q4_mtp_layers_refuses_zero(ml):
  {==}

# promise: a checkpoint with more MTP layers than the engine wires is refused.
# harm: silently ignoring extra MTP layers would run an unintended head or fail layout checks.
# catches: the upper layer-count check (mtp_layers <= max_layers) dropped in q4_mtp_layers_ok
law q4_mtp_layers_refuses_past:
  for +ml: Nat
  for +e: Nat
  {q4_mtp_layers_ok(Nat.add(ml, 1n+e), ml) == False{} : Bool}

def q4_mtp_layers_refuses_past(ml, e):
  %Equal.sym(Bool, Nat.is_le(Nat.add(ml, 1n+e), ml), False{}, G.g_nat_le_add_succ_false(ml, e)) : {Bool.and(Nat.is_lt(0n, Nat.add(ml, 1n+e)), _) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_lt(0n, Nat.add(ml, 1n+e)))

# promise: every positive MTP layer count up to max_layers is accepted.
# catches: the upper bound using is_lt instead of is_le (refusing max_layers)
law q4_mtp_layers_accepts_within:
  for +lp: Nat
  for +e: Nat
  {q4_mtp_layers_ok(1n+lp, Nat.add(1n+lp, e)) == True{} : Bool}

def q4_mtp_layers_accepts_within(lp, e):
  L.nat_add_le_r(1n+lp, e)

# promise: an MTP chain with zero drafts is always refused.
# harm: a zero-draft speculative step wastes checkpoint state without proposing any draft token.
# catches: the positive draft-count check (0 < kd) dropped in q4_mtp_drafts_fit
law q4_mtp_drafts_refuses_zero:
  for +md: Nat
  for +fs: Nat
  {q4_mtp_drafts_fit(0n, md, fs) == False{} : Bool}

def q4_mtp_drafts_refuses_zero(md, fs):
  {==}

# promise: an MTP chain longer than max_drafts is always refused.
# harm: exceeding the engine's chain cap overruns candidate buffers and compiled step tables.
# catches: the max_drafts cap (kd <= max_drafts) dropped in q4_mtp_drafts_fit
law q4_mtp_drafts_refuses_over_cap:
  for +md: Nat
  for +e: Nat
  for +fs: Nat
  {q4_mtp_drafts_fit(Nat.add(md, 1n+e), md, fs) == False{} : Bool}

def q4_mtp_drafts_refuses_over_cap(md, e, fs):
  +kd = Nat.add(md, 1n+e)
  %Equal.sym(Bool, Nat.is_le(kd, md), False{}, G.g_nat_le_add_succ_false(md, e)) : {Bool.and(Bool.and(Nat.is_lt(0n, kd), _), Nat.is_le(Nat.sub(kd, 1n), fs)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_lt(0n, kd), False{}), False{}, G.g_bool_and_false_r(Nat.is_lt(0n, kd))) : {Bool.and(_, Nat.is_le(Nat.sub(kd, 1n), fs)) == False{} : Bool}
  {==}

# promise: an MTP chain whose recursive drafts exceed the fresh-window slot count is always refused.
# harm: writing a recursive draft past fresh_slots overwrites memory outside the fresh K/V/indexer window.
# catches: the fresh-window bound (kd - 1 <= fresh_slots) dropped in q4_mtp_drafts_fit
law q4_mtp_drafts_refuses_over_window:
  for +fs: Nat
  for +e: Nat
  for +md: Nat
  {q4_mtp_drafts_fit(Nat.add(fs, 2n+e), md, fs) == False{} : Bool}

def q4_mtp_sub1_add2(+fs: Nat, +e: Nat) -> {Nat.sub(Nat.add(fs, 2n+e), 1n) == Nat.add(fs, 1n+e) : Nat}:
  match fs:
    case 0n:
      L.nat_sub_zero_r(1n+e)
    case 1n+fsp:
      %Equal.sym(Nat, Nat.sub(Nat.add(fsp, 2n+e), 0n), Nat.add(fsp, 2n+e), L.nat_sub_zero_r(Nat.add(fsp, 2n+e))) : {_ == 1n+Nat.add(fsp, 1n+e) : Nat}
      L.nat_add_succ_r(fsp, 1n+e)

def q4_mtp_drafts_refuses_over_window(fs, e, md):
  +kd = Nat.add(fs, 2n+e)
  %Equal.sym(Nat, Nat.sub(kd, 1n), Nat.add(fs, 1n+e), q4_mtp_sub1_add2(fs, e)) : {Bool.and(Bool.and(Nat.is_lt(0n, kd), Nat.is_le(kd, md)), Nat.is_le(_, fs)) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_le(Nat.add(fs, 1n+e), fs), False{}, G.g_nat_le_add_succ_false(fs, e)) : {Bool.and(Bool.and(Nat.is_lt(0n, kd), Nat.is_le(kd, md)), _) == False{} : Bool}
  G.g_bool_and_false_r(Bool.and(Nat.is_lt(0n, kd), Nat.is_le(kd, md)))

# promise: every positive MTP chain within max_drafts whose recursive drafts fit in fresh_slots is accepted.
# catches: requiring kd <= fresh_slots instead of kd - 1 <= fresh_slots
law q4_mtp_drafts_accepts_within:
  for +kp: Nat
  for +em: Nat
  for +ef: Nat
  {q4_mtp_drafts_fit(1n+kp, Nat.add(1n+kp, em), Nat.add(kp, ef)) == True{} : Bool}

def q4_mtp_drafts_accepts_within(kp, em, ef):
  %Equal.sym(Nat, Nat.sub(kp, 0n), kp, L.nat_sub_zero_r(kp)) : {Bool.and(Nat.is_le(1n+kp, Nat.add(1n+kp, em)), Nat.is_le(_, Nat.add(kp, ef))) == True{} : Bool}
  G.g_bool_and_tt(
    Nat.is_le(1n+kp, Nat.add(1n+kp, em)),
    Nat.is_le(kp, Nat.add(kp, ef)),
    L.nat_add_le_r(1n+kp, em),
    L.nat_add_le_r(kp, ef)
  )

def q4_mtp_double_eq_sum(+kp: Nat) -> {Nat.add(Nat.add(1n+kp, 1n), kp) == Nat.mul(2n, 1n+kp) : Nat}:
  %Equal.sym(Nat, Nat.add(1n+kp, 0n), 1n+kp, L.nat_add_zero_r(1n+kp)) : {Nat.add(Nat.add(1n+kp, 1n), kp) == Nat.add(1n+kp, _) : Nat}
  L.nat_add_assoc(1n+kp, 1n, kp)

# promise: the MTP position slack covers both the k_max + 1 verify/catch-up rows and the k_max - 1 recursive draft RoPE rows.
# harm: under-planning slack rows reads past the RoPE tables when the last step accepts all drafts and runs recursive drafts.
# catches: returning k_max + 1 alone (recursive draft RoPE rows dropped)
law q4_mtp_slack_covers_verify_and_rec:
  for +kp: Nat
  {Nat.is_le(Nat.add(Nat.add(1n+kp, 1n), kp), q4_mtp_slack_rows(1n+kp)) == True{} : Bool}

def q4_mtp_slack_covers_verify_and_rec(kp):
  %Equal.sym(Nat, Nat.add(Nat.add(1n+kp, 1n), kp), Nat.mul(2n, 1n+kp), q4_mtp_double_eq_sum(kp)) : {Nat.is_le(_, Nat.mul(2n, 1n+kp)) == True{} : Bool}
  L.nat_le_refl(Nat.mul(2n, 1n+kp))

# promise: a zero draft vocabulary (full lm_head readout) is always accepted.
# harm: refusing nvd == 0 would block full-vocabulary MTP drafting.
# catches: requiring nvd > 0 in q4_mtp_draft_vocab_ok
law q4_mtp_draft_vocab_allows_full:
  for +v: Nat
  {q4_mtp_draft_vocab_ok(0n, v) == True{} : Bool}

def q4_mtp_draft_vocab_allows_full(v):
  match v:
    case 0n:
      {==}
    case 1n+_:
      {==}

# promise: any draft vocabulary larger than the model's vocabulary is refused.
# harm: slicing past the LM head weight table would read out of bounds or fail weight packing.
# catches: the nvd <= vocab upper bound dropped in q4_mtp_draft_vocab_ok
law q4_mtp_draft_vocab_refuses_past:
  for +v: Nat
  for +e: Nat
  {q4_mtp_draft_vocab_ok(Nat.add(v, 1n+e), v) == False{} : Bool}

def q4_mtp_draft_vocab_refuses_past(v, e):
  %Equal.sym(Bool, Nat.is_le(Nat.add(v, 1n+e), v), False{}, G.g_nat_le_add_succ_false(v, e)) : {Bool.and(_, Nat.is_eq(Nat.mod(Nat.add(v, 1n+e), 128n), 0n)) == False{} : Bool}
  {==}

# promise: any draft vocabulary not aligned to 128 rows is refused.
# harm: unaligned draft readout rows violate the 128-lane BF16 argmax/MME tiling grid.
# catches: the 128-row alignment check dropped in q4_mtp_draft_vocab_ok
law q4_mtp_draft_vocab_refuses_unaligned:
  for +q: Nat
  for +r: Nat
  for +v: Nat
  {q4_mtp_draft_vocab_ok(Nat.add(Nat.mul(q, 128n), 1n+Nat.mod(r, 127n)), v) == False{} : Bool}

def q4_mtp_draft_vocab_refuses_unaligned(q, r, v):
  +nvd = Nat.add(Nat.mul(q, 128n), 1n+Nat.mod(r, 127n))
  +hm = L.nat_mod_split(q, 1n+Nat.mod(r, 127n), 127n, L.nat_mod_lt(r, 126n))
  %Equal.sym(Nat, Nat.mod(nvd, 128n), 1n+Nat.mod(r, 127n), hm) : {Bool.and(Nat.is_le(nvd, v), Nat.is_eq(_, 0n)) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_le(nvd, v))

# promise: every 128-aligned draft vocabulary within the model's vocabulary is accepted.
# catches: accepting only nvd == 0 (refusing non-zero aligned draft vocabularies)
law q4_mtp_draft_vocab_accepts_aligned:
  for +q: Nat
  for +e: Nat
  {q4_mtp_draft_vocab_ok(Nat.mul(q, 128n), Nat.add(Nat.mul(q, 128n), e)) == True{} : Bool}

def q4_mtp_draft_vocab_accepts_aligned(q, e):
  %Equal.sym(Nat, Nat.mod(Nat.mul(q, 128n), 128n), 0n, L.nat_mod_mul(q, 127n)) : {Bool.and(Nat.is_le(Nat.mul(q, 128n), Nat.add(Nat.mul(q, 128n), e)), Nat.is_eq(_, 0n)) == True{} : Bool}
  G.g_bool_and_tt(
    Nat.is_le(Nat.mul(q, 128n), Nat.add(Nat.mul(q, 128n), e)),
    True{},
    L.nat_add_le_r(Nat.mul(q, 128n), e),
    {==}
  )

# Opt-in MTP verify-width gate for Qwen4-MoE DFlash2: verify wide when MTP's first draft agrees
# with DFlash2's first draft, narrow when it disagrees.
def q4_mtp_gate_width(agree: Bool, narrow_k: Nat, wide_k: Nat) -> Nat:
  match agree:
    case True{}:
      wide_k
    case False{}:
      narrow_k

# promise: the MTP gate always selects one of the two configured verify widths (narrow_k or wide_k).
# harm: returning an unconfigured width would fall outside the compiled step recipes or exceed planned buffers.
# catches: returning 0n instead of narrow_k on disagree
law q4_mtp_gate_width_is_configured:
  for agree: Bool
  for +n: Nat
  for +w: Nat
  {Bool.or(Nat.is_eq(q4_mtp_gate_width(agree, n, w), n), Nat.is_eq(q4_mtp_gate_width(agree, n, w), w)) == True{} : Bool}

def q4_mtp_gate_width_is_configured(agree, n, w):
  match agree:
    case True{}:
      %Equal.sym(Bool, Nat.is_eq(w, w), True{}, G.g_nat_eq_refl(w)) : {Bool.or(Nat.is_eq(w, n), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_eq(w, n))
    case False{}:
      %Equal.sym(Bool, Nat.is_eq(n, n), True{}, G.g_nat_eq_refl(n)) : {Bool.or(_, Nat.is_eq(n, w)) == True{} : Bool}
      {==}

# ============================================================================
# Vision M-RoPE table rewrite window
# ============================================================================

# Exclusive upper row of the slot-indexed RoPE tables (`rope_c` / `rope_s`) rewritten for a Qwen4
# vision request: covers the prompt, the decode budget, and the speculative lookahead margin,
# capped at the planned table height `lmax` (which includes speculative slack past `max_ctx`).
# rusty-bends: total
def q4_vision_rope_hi(+prompt_len: Nat, +max_new: Nat, +margin: Nat, +lmax: Nat) -> Nat:
  Nat.min(Nat.add(Nat.add(prompt_len, max_new), margin), lmax)

# promise: the RoPE rewrite end row for a Qwen4 vision request never exceeds the planned table height lmax.
# harm: rewriting rows past lmax would overflow rope_c and rope_s into the next HBM buffer.
# catches: dropping the Nat.min(..., lmax) cap so prompt + max_new + margin runs past lmax
law q4_vision_rope_hi_le_lmax:
  for +p: Nat
  for +m: Nat
  for +margin: Nat
  for +lmax: Nat
  {Nat.is_le(q4_vision_rope_hi(p, m, margin, lmax), lmax) == True{} : Bool}

def q4_vision_rope_hi_le_lmax(p, m, margin, lmax):
  L.nat_min_le_r(Nat.add(Nat.add(p, m), margin), lmax)

# promise: the RoPE rewrite end row for a Qwen4 vision request covers prompt, decode budget, and lookahead margin up to lmax.
# harm: leaving decode or speculative lookahead rows with text-only positions after an image breaks token identity.
# catches: dropping margin from the sum (returning Nat.min(Nat.add(p, m), lmax))
law q4_vision_rope_hi_covers_need:
  for +p: Nat
  for +m: Nat
  for +margin: Nat
  for +lmax: Nat
  {Nat.is_le(Nat.min(Nat.add(Nat.add(p, m), margin), lmax), q4_vision_rope_hi(p, m, margin, lmax)) == True{} : Bool}

def q4_vision_rope_hi_covers_need(p, m, margin, lmax):
  L.nat_le_refl(Nat.min(Nat.add(Nat.add(p, m), margin), lmax))

# ============================================================================
# FP8 weights, calibration policy, routed moe_hf8 selection, and expert extents
# ============================================================================

# Requested precision mode for Qwen4-MoE trunk weights (`--precision auto|bf16|fp8`).
type Q4PrecReq is Data:
  Q4PrecAuto{}
  Q4PrecBf16{}
  Q4PrecFp8{}

# Verified decision for Qwen4-MoE trunk weight precision at load.
type Q4Fp8Decision is Data:
  Q4RunBf16{}
  Q4RunFp8{}
  Q4RefuseCalFp8{}
  Q4RefuseNoTable{}

def q4_is_fp8_run(d: Q4Fp8Decision) -> Bool:
  match d:
    case Q4RunBf16{}:
      False{}
    case Q4RunFp8{}:
      True{}
    case Q4RefuseCalFp8{}:
      False{}
    case Q4RefuseNoTable{}:
      False{}

def q4_is_fp8_refuse(d: Q4Fp8Decision) -> Bool:
  match d:
    case Q4RunBf16{}:
      False{}
    case Q4RunFp8{}:
      False{}
    case Q4RefuseCalFp8{}:
      True{}
    case Q4RefuseNoTable{}:
      True{}

# Decides Qwen4-MoE trunk weight precision from the user's request (`req`), whether this load is
# an FP8 calibration pass (`cal`), whether the checkpoint is already FP8 (`ckpt_fp8`), and whether
# a validated activation-scale table for this model was loaded (`has_table`).
def q4_decide_fp8(req: Q4PrecReq, cal: Bool, ckpt_fp8: Bool, has_table: Bool) -> Q4Fp8Decision:
  match req:
    case Q4PrecBf16{}:
      Q4RunBf16{}
    case Q4PrecFp8{}:
      match cal:
        case True{}:
          Q4RefuseCalFp8{}
        case False{}:
          Bool.pick(Q4Fp8Decision, has_table, Q4RunFp8{}, Q4RefuseNoTable{})
    case Q4PrecAuto{}:
      match cal:
        case True{}:
          Q4RunBf16{}
        case False{}:
          match ckpt_fp8:
            case True{}:
              Bool.pick(Q4Fp8Decision, has_table, Q4RunFp8{}, Q4RefuseNoTable{})
            case False{}:
              Q4RunBf16{}

# promise: Qwen4-MoE never runs FP8 trunk graphs without a validated activation-scale table.
# harm: running FP8 graphs without calibrated site and expert scales would quantize activations with arbitrary scales and corrupt token identity.
# catches: ignoring has_table and returning Q4RunFp8{} for Q4PrecFp8{}
law q4_fp8_never_without_table:
  for req: Q4PrecReq
  for cal: Bool
  for ckpt: Bool
  {q4_is_fp8_run(q4_decide_fp8(req, cal, ckpt, False{})) == False{} : Bool}

def q4_fp8_never_without_table(req, cal, ckpt):
  match req cal ckpt:
    case Q4PrecAuto{} True{} True{}: {==}
    case Q4PrecAuto{} True{} False{}: {==}
    case Q4PrecAuto{} False{} True{}: {==}
    case Q4PrecAuto{} False{} False{}: {==}
    case Q4PrecBf16{} True{} True{}: {==}
    case Q4PrecBf16{} True{} False{}: {==}
    case Q4PrecBf16{} False{} True{}: {==}
    case Q4PrecBf16{} False{} False{}: {==}
    case Q4PrecFp8{} True{} True{}: {==}
    case Q4PrecFp8{} True{} False{}: {==}
    case Q4PrecFp8{} False{} True{}: {==}
    case Q4PrecFp8{} False{} False{}: {==}

# promise: a Qwen4-MoE FP8 calibration load never runs FP8 graphs.
# harm: measuring activation maxima on already-quantized FP8 graphs would produce clipped scales and fail on missing scale tensors.
# catches: ignoring cal in Q4PrecFp8{} or Q4PrecAuto{} and returning Q4RunFp8{}
law q4_fp8_never_during_cal:
  for req: Q4PrecReq
  for ckpt: Bool
  for has_t: Bool
  {q4_is_fp8_run(q4_decide_fp8(req, True{}, ckpt, has_t)) == False{} : Bool}

def q4_fp8_never_during_cal(req, ckpt, has_t):
  match req ckpt has_t:
    case Q4PrecAuto{} True{} True{}: {==}
    case Q4PrecAuto{} True{} False{}: {==}
    case Q4PrecAuto{} False{} True{}: {==}
    case Q4PrecAuto{} False{} False{}: {==}
    case Q4PrecBf16{} True{} True{}: {==}
    case Q4PrecBf16{} True{} False{}: {==}
    case Q4PrecBf16{} False{} True{}: {==}
    case Q4PrecBf16{} False{} False{}: {==}
    case Q4PrecFp8{} True{} True{}: {==}
    case Q4PrecFp8{} True{} False{}: {==}
    case Q4PrecFp8{} False{} True{}: {==}
    case Q4PrecFp8{} False{} False{}: {==}

# promise: an explicit BF16 precision request on Qwen4-MoE always runs BF16 and is never refused or run in FP8.
# harm: ignoring --precision bf16 would prevent BF16 baseline comparison and calibration on FP8 checkpoints.
# catches: letting ckpt_fp8 override Q4PrecBf16{} or returning Q4RefuseNoTable{} on Q4PrecBf16{}
law q4_fp8_bf16_req_always_bf16:
  for cal: Bool
  for ckpt: Bool
  for has_t: Bool
  {Bool.or(q4_is_fp8_run(q4_decide_fp8(Q4PrecBf16{}, cal, ckpt, has_t)), q4_is_fp8_refuse(q4_decide_fp8(Q4PrecBf16{}, cal, ckpt, has_t))) == False{} : Bool}

def q4_fp8_bf16_req_always_bf16(cal, ckpt, has_t):
  {==}

# promise: an explicit FP8 request on Qwen4-MoE runs FP8 (and is not refused) whenever calibration is off and the activation-scale table is present.
# harm: an overly restrictive policy or broken predicate that never admits Q4RunFp8{} would disable FP8 execution.
# catches: q4_decide_fp8 returning Q4RunBf16{} or q4_is_fp8_run returning False{} unconditionally
law q4_fp8_explicit_with_table_runs:
  for ckpt: Bool
  {Bool.and(q4_is_fp8_run(q4_decide_fp8(Q4PrecFp8{}, False{}, ckpt, True{})), Bool.not(q4_is_fp8_refuse(q4_decide_fp8(Q4PrecFp8{}, False{}, ckpt, True{})))) == True{} : Bool}

def q4_fp8_explicit_with_table_runs(ckpt):
  {==}

# promise: an explicit FP8 request on Qwen4-MoE without a validated activation-scale table is refused rather than silently downgraded.
# harm: silently running BF16 when the caller asked for FP8 would violate HBM budgets and mislead benchmarks.
# catches: returning Q4RunBf16{} instead of Q4RefuseNoTable{} when has_table is False
law q4_fp8_explicit_no_table_refused:
  for ckpt: Bool
  {q4_is_fp8_refuse(q4_decide_fp8(Q4PrecFp8{}, False{}, ckpt, False{})) == True{} : Bool}

def q4_fp8_explicit_no_table_refused(ckpt):
  {==}

# promise: an explicit FP8 request combined with FP8 calibration is refused.
# harm: allowing --precision fp8 --fp8-calibrate would silently ignore the conflicting precision flag.
# catches: returning Q4RunBf16{} instead of Q4RefuseCalFp8{} when cal is True on Q4PrecFp8{}
law q4_fp8_explicit_cal_refused:
  for ckpt: Bool
  for has_t: Bool
  {q4_is_fp8_refuse(q4_decide_fp8(Q4PrecFp8{}, True{}, ckpt, has_t)) == True{} : Bool}

def q4_fp8_explicit_cal_refused(ckpt, has_t):
  {==}

# Routed MoE kernel mode for one Qwen4 MoE sublayer: plain BF16 `moe_bf16`, BF16 `moe_bf16` with
# `MOE_FLAGS_CALC_AMAX` per-expert intermediate amax measurement (calibration prefill), or native
# FP8 `moe_hf8` with per-channel FP8 weights and static per-expert intermediate scales.
type Q4MoeMode is Data:
  Q4MoeBf16{}
  Q4MoeBf16Amax{}
  Q4MoeHf8Static{}

def q4_moe_is_hf8(m: Q4MoeMode) -> Bool:
  match m:
    case Q4MoeBf16{}:
      False{}
    case Q4MoeBf16Amax{}:
      False{}
    case Q4MoeHf8Static{}:
      True{}

def q4_moe_is_amax(m: Q4MoeMode) -> Bool:
  match m:
    case Q4MoeBf16{}:
      False{}
    case Q4MoeBf16Amax{}:
      True{}
    case Q4MoeHf8Static{}:
      False{}

# Selects the routed MoE kernel mode for a Qwen4 sublayer. Only routed trunk layers (`L<l>_` / `L_`)
# run `moe_hf8` (under FP8 weights, outside calibration) or `MOE_FLAGS_CALC_AMAX` (under calibration,
# on BF16 weights); non-trunk layers such as the native MTP head (`M_`) and non-routed sublayers
# stay on plain `moe_bf16`.
def q4_routed_moe_mode(routed: Bool, fp8_weights: Bool, cal_amax: Bool, is_trunk: Bool) -> Q4MoeMode:
  match routed fp8_weights cal_amax is_trunk:
    case True{} True{} False{} True{}: Q4MoeHf8Static{}
    case True{} False{} True{} True{}: Q4MoeBf16Amax{}
    case True{} True{} True{} True{}: Q4MoeBf16{}
    case True{} False{} False{} True{}: Q4MoeBf16{}
    case True{} True{} False{} False{}: Q4MoeBf16{}
    case True{} False{} True{} False{}: Q4MoeBf16{}
    case True{} True{} True{} False{}: Q4MoeBf16{}
    case True{} False{} False{} False{}: Q4MoeBf16{}
    case False{} True{} False{} True{}: Q4MoeBf16{}
    case False{} False{} True{} True{}: Q4MoeBf16{}
    case False{} True{} True{} True{}: Q4MoeBf16{}
    case False{} False{} False{} True{}: Q4MoeBf16{}
    case False{} True{} False{} False{}: Q4MoeBf16{}
    case False{} False{} True{} False{}: Q4MoeBf16{}
    case False{} True{} True{} False{}: Q4MoeBf16{}
    case False{} False{} False{} False{}: Q4MoeBf16{}

# promise: non-trunk MoE layers (such as the MTP head) never enter moe_hf8.
# harm: applying moe_hf8 to the uncalibrated MTP layer would expect missing M_EW*_scale and M_EW_int_sa tensors.
# catches: dropping the is_trunk guard in q4_routed_moe_mode
law q4_moe_hf8_never_non_trunk:
  for r: Bool
  for f: Bool
  for c: Bool
  {q4_moe_is_hf8(q4_routed_moe_mode(r, f, c, False{})) == False{} : Bool}

def q4_moe_hf8_never_non_trunk(r, f, c):
  match r f c:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: moe_hf8 never runs when routed execution is off or FP8 weights are off (including when both are off).
# harm: emitting moe_hf8 on a BF16 or non-routed graph would bind BF16 weights to an FP8 kernel.
# catches: returning Q4MoeHf8Static{} when routed is False or fp8_weights is False (including both False)
law q4_moe_hf8_requires_routed_and_fp8:
  for r: Bool
  for f: Bool
  for c: Bool
  for t: Bool
  {Bool.and(q4_moe_is_hf8(q4_routed_moe_mode(r, f, c, t)), Bool.not(Bool.and(r, f))) == False{} : Bool}

def q4_moe_hf8_requires_routed_and_fp8(r, f, c, t):
  match r f c t:
    case True{} True{} True{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} False{} True{} True{}: {==}
    case True{} False{} True{} False{}: {==}
    case True{} False{} False{} True{}: {==}
    case True{} False{} False{} False{}: {==}
    case False{} True{} True{} True{}: {==}
    case False{} True{} True{} False{}: {==}
    case False{} True{} False{} True{}: {==}
    case False{} True{} False{} False{}: {==}
    case False{} False{} True{} True{}: {==}
    case False{} False{} True{} False{}: {==}
    case False{} False{} False{} True{}: {==}
    case False{} False{} False{} False{}: {==}

# promise: moe_hf8 never runs while intermediate amax calibration is active.
# harm: calibration must measure BF16 intermediate activations via moe_bf16 with MOE_FLAGS_CALC_AMAX.
# catches: ignoring cal_amax when fp8_weights is True in q4_routed_moe_mode
law q4_moe_hf8_never_during_cal:
  for r: Bool
  for f: Bool
  for t: Bool
  {q4_moe_is_hf8(q4_routed_moe_mode(r, f, True{}, t)) == False{} : Bool}

def q4_moe_hf8_never_during_cal(r, f, t):
  match r f t:
    case True{} True{} True{}: {==}
    case True{} True{} False{}: {==}
    case True{} False{} True{}: {==}
    case True{} False{} False{}: {==}
    case False{} True{} True{}: {==}
    case False{} True{} False{}: {==}
    case False{} False{} True{}: {==}
    case False{} False{} False{}: {==}

# promise: intermediate amax measurement only runs on routed BF16 calibration of a trunk layer (never on FP8, non-cal, non-routed, or non-trunk layers).
# harm: emitting MOE_FLAGS_CALC_AMAX outside trunk BF16 calibration adds an unbound L_eamax output tensor or conflicts with moe_hf8.
# catches: ignoring fp8_weights, cal_amax, routed, or is_trunk when selecting Q4MoeBf16Amax{}
law q4_moe_amax_only_on_trunk_cal:
  for r: Bool
  for f: Bool
  for c: Bool
  for t: Bool
  {Bool.and(q4_moe_is_amax(q4_routed_moe_mode(r, f, c, t)), Bool.not(Bool.and(r, Bool.and(Bool.not(f), Bool.and(c, t))))) == False{} : Bool}

def q4_moe_amax_only_on_trunk_cal(r, f, c, t):
  match r f c t:
    case True{} True{} True{} True{}: {==}
    case True{} True{} True{} False{}: {==}
    case True{} True{} False{} True{}: {==}
    case True{} True{} False{} False{}: {==}
    case True{} False{} True{} True{}: {==}
    case True{} False{} True{} False{}: {==}
    case True{} False{} False{} True{}: {==}
    case True{} False{} False{} False{}: {==}
    case False{} True{} True{} True{}: {==}
    case False{} True{} True{} False{}: {==}
    case False{} True{} False{} True{}: {==}
    case False{} True{} False{} False{}: {==}
    case False{} False{} True{} True{}: {==}
    case False{} False{} True{} False{}: {==}
    case False{} False{} False{} True{}: {==}
    case False{} False{} False{} False{}: {==}

# promise: a routed trunk layer under FP8 weights outside calibration selects Q4MoeHf8Static.
# harm: failing to enter moe_hf8 would keep routed experts in BF16 and lose the FP8 weight HBM savings.
# catches: q4_routed_moe_mode returning Q4MoeBf16{} or Q4MoeBf16Amax{} on a routed FP8 trunk layer
law q4_moe_hf8_trunk_liveness:
  {q4_routed_moe_mode(True{}, True{}, False{}, True{}) == Q4MoeHf8Static{} : Q4MoeMode}

def q4_moe_hf8_trunk_liveness():
  {==}

# promise: a routed trunk layer under BF16 calibration selects Q4MoeBf16Amax.
# harm: failing to enable MOE_FLAGS_CALC_AMAX during calibration would leave per-expert intermediate scales unmeasured.
# catches: dropping the cal_amax branch or returning Q4MoeHf8Static{} on BF16 calibration
law q4_moe_amax_trunk_liveness:
  {q4_routed_moe_mode(True{}, False{}, True{}, True{}) == Q4MoeBf16Amax{} : Q4MoeMode}

def q4_moe_amax_trunk_liveness():
  {==}

# promise: the Q4MoeMode predicates recognize their exact constructors (Q4MoeHf8Static and Q4MoeBf16Amax).
# harm: inverted or constant predicates would cause the Rust shell to pack or inspect the wrong MoE mode.
# catches: q4_moe_is_hf8 or q4_moe_is_amax returning False{} on its constructor or swapping the two predicates
law q4_moe_predicates_match_ctors:
  {Bool.and(q4_moe_is_hf8(Q4MoeHf8Static{}), q4_moe_is_amax(Q4MoeBf16Amax{})) == True{} : Bool}

def q4_moe_predicates_match_ctors():
  {==}

# Total FP8 (`fp8_143`, 1 byte/element) weight bytes of one layer's stacked routed experts:
# `EW12 {H, 2*EF, NE}` + `EW3 {EF, H, NE}` = `3 * H * EF * NE` bytes.
# rusty-bends: total
def q4_fp8_expert_bytes(+h: Nat, +ef: Nat, +ne: Nat) -> Nat:
  Nat.mul(3n, Nat.mul(Nat.mul(h, ef), ne))

# Total F32 (4 bytes/element) scale bytes of one layer's FP8 routed experts:
# `EW12_scale {2*EF, NE}` + `EW3_scale {H, NE}` + `EW_int_sa {1, NE}` = `4 * (2*EF + H + 1) * NE`.
# rusty-bends: total
def q4_fp8_expert_scale_bytes(+h: Nat, +ef: Nat, +ne: Nat) -> Nat:
  Nat.mul(4n, Nat.mul(Nat.add(Nat.add(Nat.mul(2n, ef), h), 1n), ne))

def q4_fp8_expert_eq(+h: Nat, +ef: Nat, +ne: Nat) -> {q4_fp8_expert_bytes(h, ef, ne) == Nat.add(Nat.mul(Nat.mul(h, Nat.mul(2n, ef)), ne), Nat.mul(Nat.mul(ef, h), ne)) : Nat}:
  +p = Nat.mul(h, ef)
  +pn = Nat.mul(p, ne)
  # RHS term 1: (h * (2 * ef)) * ne == 2 * pn
  %L.nat_mul_assoc(h, 2n, ef) : {Nat.mul(3n, pn) == Nat.add(Nat.mul(_, ne), Nat.mul(Nat.mul(ef, h), ne)) : Nat}
  %L.nat_mul_comm(2n, h) : {Nat.mul(3n, pn) == Nat.add(Nat.mul(Nat.mul(_, ef), ne), Nat.mul(Nat.mul(ef, h), ne)) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(2n, h), ef), Nat.mul(2n, p), L.nat_mul_assoc(2n, h, ef)) : {Nat.mul(3n, pn) == Nat.add(Nat.mul(_, ne), Nat.mul(Nat.mul(ef, h), ne)) : Nat}
  %Equal.sym(Nat, Nat.mul(Nat.mul(2n, p), ne), Nat.mul(2n, pn), L.nat_mul_assoc(2n, p, ne)) : {Nat.mul(3n, pn) == Nat.add(_, Nat.mul(Nat.mul(ef, h), ne)) : Nat}
  # RHS term 2: (ef * h) * ne == pn
  %L.nat_mul_comm(h, ef) : {Nat.mul(3n, pn) == Nat.add(Nat.mul(2n, pn), Nat.mul(_, ne)) : Nat}
  # LHS: 3 * pn == pn + (pn + (pn + 0)) == (pn + (pn + 0)) + pn == 2 * pn + pn
  %L.nat_add_comm(pn, Nat.mul(2n, pn)) : {Nat.add(pn, Nat.mul(2n, pn)) == _ : Nat}
  {==}

# promise: one layer's FP8 routed expert weight bytes cover both EW12 {H, 2*EF, NE} and EW3 {EF, H, NE}.
# harm: under-sizing the FP8 routed expert allocation would truncate expert weights in HBM.
# catches: dropping EW3 (using 2n instead of 3n in q4_fp8_expert_bytes)
law q4_fp8_expert_bytes_covers_both:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {Nat.is_le(Nat.add(Nat.mul(Nat.mul(h, Nat.mul(2n, ef)), ne), Nat.mul(Nat.mul(ef, h), ne)), q4_fp8_expert_bytes(h, ef, ne)) == True{} : Bool}

def q4_fp8_expert_bytes_covers_both(h, ef, ne):
  %q4_fp8_expert_eq(h, ef, ne) : {Nat.is_le(_, q4_fp8_expert_bytes(h, ef, ne)) == True{} : Bool}
  L.nat_le_refl(q4_fp8_expert_bytes(h, ef, ne))

# promise: one layer's FP8 routed expert weight bytes never exceed EW12 + EW3 at 1 byte per element.
# harm: over-allocating at BF16 width would lose the FP8 routed-expert HBM savings.
# catches: multiplying by 2n (BF16 width) in q4_fp8_expert_bytes
law q4_fp8_expert_bytes_within:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {Nat.is_le(q4_fp8_expert_bytes(h, ef, ne), Nat.add(Nat.mul(Nat.mul(h, Nat.mul(2n, ef)), ne), Nat.mul(Nat.mul(ef, h), ne))) == True{} : Bool}

def q4_fp8_expert_bytes_within(h, ef, ne):
  %q4_fp8_expert_eq(h, ef, ne) : {Nat.is_le(q4_fp8_expert_bytes(h, ef, ne), _) == True{} : Bool}
  L.nat_le_refl(q4_fp8_expert_bytes(h, ef, ne))

def q4_fp8_scale_eq(+h: Nat, +ef: Nat, +ne: Nat) -> {q4_fp8_expert_scale_bytes(h, ef, ne) == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(Nat.mul(2n, ef), ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}:
  +a = Nat.mul(2n, ef)
  +ab = Nat.add(a, h)
  %Equal.sym(Nat, Nat.mul(Nat.add(ab, 1n), ne), Nat.add(Nat.mul(ab, ne), Nat.mul(1n, ne)), L.nat_mul_add_dist_r(ab, 1n, ne)) : {Nat.mul(4n, _) == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}
  %Equal.sym(Nat, Nat.mul(ab, ne), Nat.add(Nat.mul(a, ne), Nat.mul(h, ne)), L.nat_mul_add_dist_r(a, h, ne)) : {Nat.mul(4n, Nat.add(_, Nat.mul(1n, ne))) == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}
  %Equal.sym(Nat, Nat.add(ne, 0n), ne, L.nat_add_zero_r(ne)) : {Nat.mul(4n, Nat.add(Nat.add(Nat.mul(a, ne), Nat.mul(h, ne)), _)) == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}
  %Equal.sym(Nat, Nat.mul(4n, Nat.add(Nat.add(Nat.mul(a, ne), Nat.mul(h, ne)), ne)), Nat.add(Nat.mul(4n, Nat.add(Nat.mul(a, ne), Nat.mul(h, ne))), Nat.mul(4n, ne)), L.nat_mul_add_dist_l(4n, Nat.add(Nat.mul(a, ne), Nat.mul(h, ne)), ne)) : {_ == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}
  %Equal.sym(Nat, Nat.mul(4n, Nat.add(Nat.mul(a, ne), Nat.mul(h, ne))), Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), L.nat_mul_add_dist_l(4n, Nat.mul(a, ne), Nat.mul(h, ne))) : {Nat.add(_, Nat.mul(4n, ne)) == Nat.add(Nat.add(Nat.mul(4n, Nat.mul(a, ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)) : Nat}
  {==}

# promise: one layer's FP8 routed expert scale bytes cover EW12_scale {2*EF, NE}, EW3_scale {H, NE}, and EW_int_sa {1, NE} at 4 bytes each.
# harm: under-sizing the scale allocation would truncate per-channel or per-expert scales in HBM.
# catches: dropping the + 1n per-expert EW_int_sa entry from q4_fp8_expert_scale_bytes
law q4_fp8_scale_bytes_covers_all:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {Nat.is_le(Nat.add(Nat.add(Nat.mul(4n, Nat.mul(Nat.mul(2n, ef), ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne)), q4_fp8_expert_scale_bytes(h, ef, ne)) == True{} : Bool}

def q4_fp8_scale_bytes_covers_all(h, ef, ne):
  %q4_fp8_scale_eq(h, ef, ne) : {Nat.is_le(_, q4_fp8_expert_scale_bytes(h, ef, ne)) == True{} : Bool}
  L.nat_le_refl(q4_fp8_expert_scale_bytes(h, ef, ne))

# promise: one layer's FP8 routed expert scale bytes never exceed the exact F32 sizes of EW12_scale, EW3_scale, and EW_int_sa.
# harm: over-sizing the scale tensors would disagree with the graph tensor sizes and fail the load check.
# catches: doubling the F32 scale width from 4n to 8n in q4_fp8_expert_scale_bytes
law q4_fp8_scale_bytes_within:
  for +h: Nat
  for +ef: Nat
  for +ne: Nat
  {Nat.is_le(q4_fp8_expert_scale_bytes(h, ef, ne), Nat.add(Nat.add(Nat.mul(4n, Nat.mul(Nat.mul(2n, ef), ne)), Nat.mul(4n, Nat.mul(h, ne))), Nat.mul(4n, ne))) == True{} : Bool}

def q4_fp8_scale_bytes_within(h, ef, ne):
  %q4_fp8_scale_eq(h, ef, ne) : {Nat.is_le(q4_fp8_expert_scale_bytes(h, ef, ne), _) == True{} : Bool}
  L.nat_le_refl(q4_fp8_expert_scale_bytes(h, ef, ne))

# ============================================================================
# 11. Qwen4-MoE FP8 routed-expert row-group partitioning & scale fallback
# ============================================================================

# Effective row-group cap for an FP8 routed-expert pass of `t` rows: `group_rows == 0` disables
# splitting (one group of `t` rows); a positive cap clamps at `t`.
def q4_moe_group_cap(+t: Nat, +group_rows: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_eq(group_rows, 0n), t, Nat.min(t, group_rows))

# Number of contiguous row groups covering `t` rows under cap `group_rows` (`0` iff `t == 0`).
# rusty-bends: total
def q4_moe_group_count(+t: Nat, +group_rows: Nat) -> Nat:
  match t:
    case 0n:
      0n
    case 1n+tp:
      +g = q4_moe_group_cap(1n+tp, group_rows)
      1n+Nat.div(tp, g)

# Start row offset of group `i` in `[0, t]`.
# rusty-bends: total
def q4_moe_group_start(+i: Nat, +t: Nat, +group_rows: Nat) -> Nat:
  Nat.min(Nat.mul(i, q4_moe_group_cap(t, group_rows)), t)

# Row count of group `i` (positive for every `i < q4_moe_group_count(t, group_rows)`).
# rusty-bends: total
def q4_moe_group_len(+i: Nat, +t: Nat, +group_rows: Nat) -> Nat:
  +g = q4_moe_group_cap(t, group_rows)
  Nat.min(g, Nat.sub(t, Nat.mul(i, g)))

# Helper: `min(s, t) + min(g, t - s) == min(g + s, t)` for all `s, t, g : Nat`.
def q4_min_add_sub_step(+s: Nat, +t: Nat, +g: Nat) -> {Nat.add(Nat.min(s, t), Nat.min(g, Nat.sub(t, s))) == Nat.min(Nat.add(g, s), t) : Nat}:
  match s t:
    case 0n 0n:
      %L.nat_min_comm(0n, g) : {_ == Nat.min(Nat.add(g, 0n), 0n) : Nat}
      %L.nat_min_comm(0n, Nat.add(g, 0n)) : {0n == _ : Nat}
      {==}
    case 0n 1n+tp:
      %Equal.sym(Nat, Nat.add(g, 0n), g, L.nat_add_zero_r(g)) : {Nat.min(g, 1n+tp) == Nat.min(_, 1n+tp) : Nat}
      {==}
    case 1n+sp 0n:
      %L.nat_min_comm(0n, g) : {_ == Nat.min(Nat.add(g, 1n+sp), 0n) : Nat}
      %L.nat_min_comm(0n, Nat.add(g, 1n+sp)) : {0n == _ : Nat}
      {==}
    case 1n+sp 1n+tp:
      %Equal.sym(Nat, Nat.add(g, 1n+sp), 1n+Nat.add(g, sp), L.nat_add_succ_r(g, sp)) : {1n+Nat.add(Nat.min(sp, tp), Nat.min(g, Nat.sub(tp, sp))) == Nat.min(_, 1n+tp) : Nat}
      %Equal.sym(Nat, Nat.add(Nat.min(sp, tp), Nat.min(g, Nat.sub(tp, sp))), Nat.min(Nat.add(g, sp), tp), q4_min_add_sub_step(sp, tp, g)) : {1n+_ == 1n+Nat.min(Nat.add(g, sp), tp) : Nat}
      {==}

# Helper: `Nat.is_le(a, b) == True` implies `Nat.min(b, a) == a`.
def q4_min_of_ge(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.min(b, a) == a : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+bp:
      %L.nat_min_comm(0n, 1n+bp) : {_ == 0n : Nat}
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.min(0n, 1n+ap) == 1n+ap : Nat}, h)
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.min(bp, ap), ap, q4_min_of_ge(ap, bp, h)) : {1n+_ == 1n+ap : Nat}
      {==}

# Helper: `q4_moe_group_cap(1n+tp, gr)` is always a successor `1n+x` (`Nat.is_lt(0n, g) == True`).
def q4_cap_succ_pos(+tp: Nat, +gr: Nat) -> {Nat.is_eq(q4_moe_group_cap(1n+tp, gr), 0n) == False{} : Bool}:
  match gr:
    case 0n: {==}
    case 1n+gp: {==}

# Helper: `(1 + tp / (1 + k)) * (1 + k) >= 1 + tp`.
def q4_ceil_mul_ge(+tp: Nat, +k: Nat) -> {Nat.is_le(1n+tp, Nat.mul(1n+Nat.div(tp, 1n+k), 1n+k)) == True{} : Bool}:
  +q = Nat.div(tp, 1n+k)
  +r = Nat.mod(tp, 1n+k)
  +h_rlt = L.nat_mod_lt(tp, k)
  +h_rle = Equal.trans(Bool, Nat.is_le(r, k), Nat.is_lt(r, 1n+k), True{}, Equal.sym(Bool, Nat.is_lt(r, 1n+k), Nat.is_le(r, k), L.nat_lt_succ_eq_le(r, k)), h_rlt)
  # 1+r <= 1+k, so (1+r) + q*(1+k) <= (1+k) + q*(1+k)
  +h_add = L.nat_add_le_mono(1n+r, 1n+k, Nat.mul(q, 1n+k), Nat.mul(q, 1n+k), h_rle, L.nat_le_refl(Nat.mul(q, 1n+k)))
  # 1 + (r + q*(1+k)) == 1 + tp
  %L.nat_div_mod(tp, k) : {Nat.is_le(1n+_, Nat.add(1n+k, Nat.mul(q, 1n+k))) == True{} : Bool}
  h_add

# Helper: for positive `a, b`, `Nat.min(1n+a, 1n+b)` is nonzero (`Nat.is_eq(..., 0n) == False`).
def q4_lt_imp_sub_succ(+a: Nat, +b: Nat, h: {Nat.is_lt(a, b) == True{} : Bool}) -> {Nat.is_eq(Nat.sub(b, a), 0n) == False{} : Bool}:
  match a b:
    case 0n 0n:
      L.bool_absurd({Nat.is_eq(0n, 0n) == False{} : Bool}, h)
    case 0n 1n+bp:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.is_eq(0n, 0n) == False{} : Bool}, h)
    case 1n+ap 1n+bp:
      q4_lt_imp_sub_succ(ap, bp, h)

def q4_min_nonzero(+a: Nat, +b: Nat, ha: {Nat.is_eq(a, 0n) == False{} : Bool}, hb: {Nat.is_eq(b, 0n) == False{} : Bool}) -> {Nat.is_eq(Nat.min(a, b), 0n) == False{} : Bool}:
  match a b:
    case 0n 0n: L.bool_absurd_tf({True{} == False{} : Bool}, ha)
    case 0n 1n+bp: L.bool_absurd_tf({True{} == False{} : Bool}, ha)
    case 1n+ap 0n: L.bool_absurd_tf({True{} == False{} : Bool}, hb)
    case 1n+ap 1n+bp: {==}

# promise: a positive row-group cap never exceeds either the requested group cap or the total row count.
# harm: exceeding group_rows would emit wider moe_hf8 nodes than planned; exceeding t would split past the input rows.
# catches: returning group_rows without clamping to t, or returning t without clamping to group_rows
law q4_moe_group_cap_within:
  for +t: Nat
  for +gp: Nat
  {Bool.and(Nat.is_le(q4_moe_group_cap(t, 1n+gp), 1n+gp), Nat.is_le(q4_moe_group_cap(t, 1n+gp), t)) == True{} : Bool}

def q4_moe_group_cap_within(t, gp):
  %Equal.sym(Bool, Nat.is_le(Nat.min(t, 1n+gp), 1n+gp), True{}, L.nat_min_le_r(t, 1n+gp)) : {Bool.and(_, Nat.is_le(Nat.min(t, 1n+gp), t)) == True{} : Bool}
  L.nat_min_le_l(t, 1n+gp)

# promise: each FP8 expert row group ends at the exact start offset of the next group, with no overlap or gap.
# harm: overlapping or gapped row partitions would corrupt split/concat token ordering across speculative verify rows.
# catches: an off-by-one in q4_moe_group_start or q4_moe_group_len
law q4_moe_group_contiguous:
  for +i: Nat
  for +t: Nat
  for +gr: Nat
  {Nat.add(q4_moe_group_start(i, t, gr), q4_moe_group_len(i, t, gr)) == q4_moe_group_start(1n+i, t, gr) : Nat}

def q4_moe_group_contiguous(i, t, gr):
  +g = q4_moe_group_cap(t, gr)
  q4_min_add_sub_step(Nat.mul(i, g), t, g)

# promise: the q4_moe_group_count(t, gr) contiguous row groups cover all t rows exactly.
# harm: dropping tail rows (e.g. floor instead of ceiling division) would leave verify rows uncomputed.
# catches: dropping Nat.succ in q4_moe_group_count so partial tail groups are omitted
law q4_moe_groups_cover_exact:
  for +t: Nat
  for +gr: Nat
  {q4_moe_group_start(q4_moe_group_count(t, gr), t, gr) == t : Nat}

def q4_moe_groups_cover_exact(t, gr):
  match t:
    case 0n:
      {==}
    case 1n+tp:
      match gr:
        case 0n:
          q4_min_of_ge(1n+tp, Nat.mul(1n+Nat.div(tp, 1n+tp), 1n+tp), q4_ceil_mul_ge(tp, tp))
        case 1n+gp:
          q4_min_of_ge(1n+tp, Nat.mul(1n+Nat.div(tp, 1n+Nat.min(tp, gp)), 1n+Nat.min(tp, gp)), q4_ceil_mul_ge(tp, Nat.min(tp, gp)))

# promise: every FP8 expert row group below q4_moe_group_count(t, gr) has at least one row.
# harm: an empty zero-row split tensor fails SynapseAI graph validation on moe_hf8.
# catches: adding an extra group past ceil(t / g) or returning 0n in q4_moe_group_len
law q4_moe_group_nonempty:
  for +i: Nat
  for +t: Nat
  for +gr: Nat
  {Bool.and(Nat.is_lt(i, q4_moe_group_count(t, gr)), Nat.is_eq(q4_moe_group_len(i, t, gr), 0n)) == False{} : Bool}

def q4_moe_group_nonempty.case(b: Bool, +i: Nat, +tp: Nat, +k: Nat, +hb: {Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)) == b : Bool}) -> {Bool.and(Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), Nat.is_eq(Nat.min(1n+k, Nat.sub(1n+tp, Nat.mul(i, 1n+k))), 0n)) == False{} : Bool}:
  match b:
    case False{}:
      %Equal.sym(Bool, Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), False{}, hb) : {Bool.and(_, Nat.is_eq(Nat.min(1n+k, Nat.sub(1n+tp, Nat.mul(i, 1n+k))), 0n)) == False{} : Bool}
      {==}
    case True{}:
      +h_le_q = Equal.trans(Bool, Nat.is_le(i, Nat.div(tp, 1n+k)), Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), True{}, Equal.sym(Bool, Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), Nat.is_le(i, Nat.div(tp, 1n+k)), L.nat_lt_succ_eq_le(i, Nat.div(tp, 1n+k))), hb)
      +h_mul = L.nat_mul_le_mono_r(i, Nat.div(tp, 1n+k), 1n+k, h_le_q)
      +h_down = L.nat_align_down_le(tp, k)
      +h_le_tp = L.nat_le_trans(Nat.mul(i, 1n+k), Nat.mul(Nat.div(tp, 1n+k), 1n+k), tp, h_mul, h_down)
      +h_lt_t = L.nat_le_lt_trans(Nat.mul(i, 1n+k), tp, 1n+tp, h_le_tp, L.nat_lt_succ_self(tp))
      +h_sub_nz = q4_lt_imp_sub_succ(Nat.mul(i, 1n+k), 1n+tp, h_lt_t)
      +h_min_nz = q4_min_nonzero(1n+k, Nat.sub(1n+tp, Nat.mul(i, 1n+k)), {==}, h_sub_nz)
      %Equal.sym(Bool, Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), True{}, hb) : {Bool.and(_, Nat.is_eq(Nat.min(1n+k, Nat.sub(1n+tp, Nat.mul(i, 1n+k))), 0n)) == False{} : Bool}
      h_min_nz

def q4_moe_group_nonempty.go(+i: Nat, +tp: Nat, +k: Nat) -> {Bool.and(Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), Nat.is_eq(Nat.min(1n+k, Nat.sub(1n+tp, Nat.mul(i, 1n+k))), 0n)) == False{} : Bool}:
  q4_moe_group_nonempty.case(Nat.is_lt(i, 1n+Nat.div(tp, 1n+k)), i, tp, k, {==})

def q4_moe_group_nonempty(i, t, gr):
  match i t:
    case 0n 0n: {==}
    case 1n+ip 0n: {==}
    case 0n 1n+tp:
      match gr:
        case 0n:
          q4_moe_group_nonempty.go(0n, tp, tp)
        case 1n+gp:
          q4_moe_group_nonempty.go(0n, tp, Nat.min(tp, gp))
    case 1n+ip 1n+tp:
      match gr:
        case 0n:
          q4_moe_group_nonempty.go(1n+ip, tp, tp)
        case 1n+gp:
          q4_moe_group_nonempty.go(1n+ip, tp, Nat.min(tp, gp))

# promise: no FP8 expert row group ever exceeds the effective row-group cap.
# harm: a group wider than the cap would violate the moe_hf8 row bound used to plan workspace and compile time.
# catches: returning Nat.sub(t, Nat.mul(i, g)) without clamping by Nat.min(g, ...)
law q4_moe_group_len_within_cap:
  for +i: Nat
  for +t: Nat
  for +gr: Nat
  {Nat.is_le(q4_moe_group_len(i, t, gr), q4_moe_group_cap(t, gr)) == True{} : Bool}

def q4_moe_group_len_within_cap(i, t, gr):
  +g = q4_moe_group_cap(t, gr)
  L.nat_min_le_l(g, Nat.sub(t, Nat.mul(i, g)))

# Source selection for a routed expert's static intermediate dequantization scale (`EW_int_sa`):
# use the expert's own calibrated entry when present with a positive finite maximum, else fall
# back to the layer-wide routed-expert maximum (`L<l>_me`).
type Q4ScaleSource is Data:
  Q4UseExpertScale{}
  Q4UseLayerFallback{}

def q4_expert_scale_source(has_expert: Bool, expert_pos: Bool) -> Q4ScaleSource:
  match has_expert expert_pos:
    case True{} True{}: Q4UseExpertScale{}
    case True{} False{}: Q4UseLayerFallback{}
    case False{} True{}: Q4UseLayerFallback{}
    case False{} False{}: Q4UseLayerFallback{}

def q4_uses_expert_scale(s: Q4ScaleSource) -> Bool:
  match s:
    case Q4UseExpertScale{}: True{}
    case Q4UseLayerFallback{}: False{}

# promise: a missing per-expert calibration entry always falls back to the layer-wide scale.
# harm: reading an uncalibrated expert scale would feed zero or arbitrary scale into moe_hf8 and break token identity.
# catches: returning Q4UseExpertScale{} when has_expert is False{}
law q4_expert_scale_missing_falls_back:
  for pos: Bool
  {q4_uses_expert_scale(q4_expert_scale_source(False{}, pos)) == False{} : Bool}

def q4_expert_scale_missing_falls_back(pos):
  match pos:
    case True{}: {==}
    case False{}: {==}

# promise: a per-expert calibration entry whose maximum is not strictly positive and finite falls back to the layer-wide scale.
# harm: using a zero or non-finite expert amax would produce a degenerate FP8 intermediate scale and corrupt routed outputs.
# catches: ignoring expert_pos and selecting Q4UseExpertScale{} when has_expert is True{}
law q4_expert_scale_nonpos_falls_back:
  for has: Bool
  {q4_uses_expert_scale(q4_expert_scale_source(has, False{})) == False{} : Bool}

def q4_expert_scale_nonpos_falls_back(has):
  match has:
    case True{}: {==}
    case False{}: {==}

# promise: a present per-expert calibration entry with a positive finite maximum is selected over the layer-wide fallback.
# harm: always falling back to the layer-wide maximum wastes FP8 dynamic range on quieter experts.
# catches: q4_expert_scale_source always returning Q4UseLayerFallback{} or q4_uses_expert_scale returning False{}
law q4_expert_scale_valid_uses_expert:
  {q4_uses_expert_scale(q4_expert_scale_source(True{}, True{})) == True{} : Bool}

def q4_expert_scale_valid_uses_expert():
  {==}

# ============================================================================
# 10. Prefill chunked MME GDN, active QSA chunk bucketing, and tile stepping
# ============================================================================

# Chunked MME GDN prefill eligibility: requires no per-row checkpoints, a positive tile width,
# a positive chunk width, and exact divisibility so every row is covered without padding.
def q4_gdn_chunked_ok(+t: Nat, +chunk: Nat, write_ckpt: Bool) -> Bool:
  match write_ckpt:
    case True{}: False{}
    case False{}:
      Bool.and(Nat.is_gt(t, 0n), Bool.and(Nat.is_gt(chunk, 0n), Nat.is_eq(Nat.mod(t, chunk), 0n)))

# Number of GDN MME chunks covering `t` rows at chunk size `chunk`.
def q4_gdn_chunk_count(+t: Nat, +chunk: Nat) -> Nat:
  Nat.div(t, chunk)

# promise: speculative passes that require per-row checkpoints never take the chunked MME GDN path.
# harm: chunked MME GDN writes only the final chunk state, leaving rollback checkpoints unwritten.
# catches: ignoring write_ckpt and allowing chunked GDN when write_ckpt is True{}
law q4_gdn_chunked_no_ckpt:
  for +t: Nat
  for +chunk: Nat
  {q4_gdn_chunked_ok(t, chunk, True{}) == False{} : Bool}

def q4_gdn_chunked_no_ckpt(t, chunk):
  {==}

# promise: zero tile rows or zero chunk size never enables chunked MME GDN.
# harm: zero chunk size or empty tiles would build degenerate zero-dimension batch GEMMs.
# catches: dropping the Nat.is_gt(t, 0n) guard in q4_gdn_chunked_ok
law q4_gdn_chunked_zero_rejected:
  for +t: Nat
  for +chunk: Nat
  {Bool.or(q4_gdn_chunked_ok(0n, chunk, False{}), q4_gdn_chunked_ok(t, 0n, False{})) == False{} : Bool}

def q4_gdn_chunked_zero_rejected(t, chunk):
  match t:
    case 0n: {==}
    case 1n+_: {==}

def q4_gdn_mul_eq_of_mod_zero(+tp: Nat, +cp: Nat, h_mod: {Nat.mod(1n+tp, 1n+cp) == 0n : Nat}) -> {Nat.mul(Nat.div(1n+tp, 1n+cp), 1n+cp) == 1n+tp : Nat}:
  +h_dm = L.nat_div_mod(1n+tp, cp)
  %h_mod : {Nat.add(_, Nat.mul(Nat.div(1n+tp, 1n+cp), 1n+cp)) == 1n+tp : Nat}
  h_dm

def q4_gdn_div_pos_of_mul_succ(+q: Nat, +cp: Nat, +tp: Nat, h_eq: {Nat.mul(q, 1n+cp) == 1n+tp : Nat}) -> {Nat.is_gt(q, 0n) == True{} : Bool}:
  match q:
    case 0n:
      %Equal.sym(Nat, 0n, 1n+tp, h_eq) : {Nat.is_gt(_, 0n) == True{} : Bool}
      {==}
    case 1n+_:
      {==}

def q4_is_eq_true_of_eq(+a: Nat, +b: Nat, h: {a == b : Nat}) -> {Nat.is_eq(a, b) == True{} : Bool}:
  %Equal.sym(Nat, a, b, h) : {Nat.is_eq(_, b) == True{} : Bool}
  G.g_nat_eq_refl(b)

def q4_gdn_chunked_exact_cover.case(b: Bool, +tp: Nat, +cp: Nat, eb: {Nat.is_eq(Nat.mod(1n+tp, 1n+cp), 0n) == b : Bool}) -> {Bool.or(Bool.not(b), Bool.and(Nat.is_eq(Nat.mul(Nat.div(1n+tp, 1n+cp), 1n+cp), 1n+tp), Nat.is_gt(Nat.div(1n+tp, 1n+cp), 0n))) == True{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +h_mod = G.g_nat_eq_of_is_eq(Nat.mod(1n+tp, 1n+cp), 0n, eb)
      +h_mul = q4_gdn_mul_eq_of_mod_zero(tp, cp, h_mod)
      +h_mul_b = q4_is_eq_true_of_eq(Nat.mul(Nat.div(1n+tp, 1n+cp), 1n+cp), 1n+tp, h_mul)
      +h_pos = q4_gdn_div_pos_of_mul_succ(Nat.div(1n+tp, 1n+cp), cp, tp, h_mul)
      G.g_bool_and_tt(Nat.is_eq(Nat.mul(Nat.div(1n+tp, 1n+cp), 1n+cp), 1n+tp), Nat.is_gt(Nat.div(1n+tp, 1n+cp), 0n), h_mul_b, h_pos)

# promise: whenever chunked MME GDN is selected, its chunk count is positive and covers all t rows with zero remainder.
# harm: a non-divisible tile or wrong chunk count would drop tail rows or read uninitialised padding into the GDN state.
# catches: dropping the Nat.mod(t, chunk) == 0 check or using Nat.sub(Nat.div(t, chunk), 1n) in q4_gdn_chunk_count
law q4_gdn_chunked_exact_cover:
  for +t: Nat
  for +chunk: Nat
  {Bool.or(Bool.not(q4_gdn_chunked_ok(t, chunk, False{})), Bool.and(Nat.is_eq(Nat.mul(q4_gdn_chunk_count(t, chunk), chunk), t), Nat.is_gt(q4_gdn_chunk_count(t, chunk), 0n))) == True{} : Bool}

def q4_gdn_chunked_exact_cover(t, chunk):
  match t chunk:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+_ 0n: {==}
    case 1n+tp 1n+cp:
      q4_gdn_chunked_exact_cover.case(Nat.is_eq(Nat.mod(1n+tp, 1n+cp), 0n), tp, cp, {==})

# promise: chunked MME GDN accepts every positive exact multiple of a positive chunk size when checkpoints are off.
# harm: refusing valid multiples would silently fall back to the slow per-row TPC GDN kernel on prefill tiles.
# catches: flipping Nat.is_eq to Nat.is_ne or returning False{} unconditionally in q4_gdn_chunked_ok
law q4_gdn_chunked_accepts_exact:
  for +kp: Nat
  for +cp: Nat
  {q4_gdn_chunked_ok(Nat.mul(1n+kp, 1n+cp), 1n+cp, False{}) == True{} : Bool}

def q4_mul_succ_gt_zero(+kp: Nat, +cp: Nat) -> {Nat.is_gt(Nat.mul(1n+kp, 1n+cp), 0n) == True{} : Bool}:
  {==}

def q4_gdn_chunked_accepts_exact(kp, cp):
  +h_mod = L.nat_mod_mul(1n+kp, cp)
  %Equal.sym(Nat, Nat.mod(Nat.mul(1n+kp, 1n+cp), 1n+cp), 0n, h_mod) : {Bool.and(Nat.is_gt(Nat.mul(1n+kp, 1n+cp), 0n), Nat.is_eq(_, 0n)) == True{} : Bool}
  q4_mul_succ_gt_zero(kp, cp)

# Active QSA cache chunk bucket covering `need` chunks inside an engine of `nch_max` chunks.
def q4_qsa_bucket(+need: Nat, +nch_max: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_le(need, 1n), 1n,
  Bool.pick(Nat, Nat.is_le(need, 2n), 2n,
  Bool.pick(Nat, Nat.is_le(need, 4n), 4n,
  Bool.pick(Nat, Nat.is_le(need, 8n), 8n, nch_max))))

# Number of leading KV chunks bound for a QSA prefill tile ending at `end_pos` (exclusive)
# inside an engine with `nch_max` chunks of `chunk_len` tokens each.
def q4_qsa_active_chunks(+end_pos: Nat, +chunk_len: Nat, +nch_max: Nat) -> Nat:
  match chunk_len:
    case 0n: 0n
    case 1n+cp:
      +need = Nat.max(1n, Nat.div(Nat.add(end_pos, cp), 1n+cp))
      Nat.min(nch_max, Nat.max(need, q4_qsa_bucket(need, nch_max)))

# Whether a QSA prefill tile over `nch_run` active chunks uses chunked masked attention
# (`gaudium_attn_softmax_chunk -DQSA`) instead of the gathered sparse core.
def q4_qsa_use_chunked(+nch_run: Nat, +chunked_cap: Nat) -> Bool:
  Bool.and(Nat.is_gt(nch_run, 0n), Nat.is_le(nch_run, chunked_cap))

# promise: the active QSA chunk count never exceeds the engine's allocated KV chunk count.
# harm: binding more chunks than allocated would read and write past the end of kcache, vcache, ikcache, and ibcache.
# catches: returning q4_qsa_bucket(need, nch_max) without clamping by Nat.min(nch_max, ...)
law q4_qsa_active_chunks_within:
  for +end_pos: Nat
  for +chunk_len: Nat
  for +nch_max: Nat
  {Nat.is_le(q4_qsa_active_chunks(end_pos, chunk_len, nch_max), nch_max) == True{} : Bool}

def q4_qsa_active_chunks_within(end_pos, chunk_len, nch_max):
  match chunk_len:
    case 0n:
      L.nat_le_zero(nch_max)
    case 1n+cp:
      +need = Nat.max(1n, Nat.div(Nat.add(end_pos, cp), 1n+cp))
      L.nat_min_le_l(nch_max, Nat.max(need, q4_qsa_bucket(need, nch_max)))

def q4_gt_zero_of_ge_one(+x: Nat, h: {Nat.is_le(1n, x) == True{} : Bool}) -> {Nat.is_gt(x, 0n) == True{} : Bool}:
  match x:
    case 0n:
      L.bool_absurd({Nat.is_gt(0n, 0n) == True{} : Bool}, h)
    case 1n+_:
      {==}

def q4_nat_min_ge_one(+a: Nat, +b: Nat, ha: {Nat.is_le(1n, a) == True{} : Bool}, hb: {Nat.is_le(1n, b) == True{} : Bool}) -> {Nat.is_gt(Nat.min(a, b), 0n) == True{} : Bool}:
  q4_gt_zero_of_ge_one(Nat.min(a, b), G.g_nat_le_min(a, b, 1n, ha, hb))

# promise: for any positive chunk size and positive KV cache capacity, at least one chunk is bound.
# harm: binding zero chunks would produce invalid zero-size cache tensors in Synapse graph compilation.
# catches: returning raw ceil division Nat.min(nch_max, Nat.div(Nat.add(end_pos, cp), 1n+cp)) without the positive floor and bucket
law q4_qsa_active_chunks_pos:
  for +end_pos: Nat
  for +cp: Nat
  for +mp: Nat
  {Nat.is_gt(q4_qsa_active_chunks(end_pos, 1n+cp, 1n+mp), 0n) == True{} : Bool}

def q4_qsa_active_chunks_pos(end_pos, cp, mp):
  +need = Nat.max(1n, Nat.div(Nat.add(end_pos, cp), 1n+cp))
  +b = q4_qsa_bucket(need, 1n+mp)
  +h_need = L.nat_max_ge_l(1n, Nat.div(Nat.add(end_pos, cp), 1n+cp))
  +h_max = L.nat_le_trans(1n, need, Nat.max(need, b), h_need, L.nat_max_ge_l(need, b))
  q4_nat_min_ge_one(1n+mp, Nat.max(need, b), L.nat_le_zero(mp), h_max)

def q4_succ_add_mul_eq(+m: Nat, +cp: Nat) -> {1n+Nat.add(Nat.mul(m, 1n+cp), cp) == Nat.mul(1n+m, 1n+cp) : Nat}:
  +h_add_s = L.nat_add_succ_r(Nat.mul(m, 1n+cp), cp)
  +h_comm = L.nat_add_comm(Nat.mul(m, 1n+cp), 1n+cp)
  %h_add_s : {_ == Nat.mul(1n+m, 1n+cp) : Nat}
  h_comm

def q4_ceil_le_of_le_mul(+n: Nat, +cp: Nat, +m: Nat, h: {Nat.is_le(n, Nat.mul(m, 1n+cp)) == True{} : Bool}) -> {Nat.is_le(Nat.div(Nat.add(n, cp), 1n+cp), m) == True{} : Bool}:
  +h1 = L.nat_add_le_mono(n, Nat.mul(m, 1n+cp), cp, cp, h, L.nat_le_refl(cp))
  +h2 = L.nat_lt_succ_self(Nat.add(Nat.mul(m, 1n+cp), cp))
  +h_rhs = q4_succ_add_mul_eq(m, cp)
  +h_lt = L.nat_le_lt_trans(Nat.add(n, cp), Nat.add(Nat.mul(m, 1n+cp), cp), 1n+Nat.add(Nat.mul(m, 1n+cp), cp), h1, h2)
  +h_lt2 = L.nat_lt_subst_r(Nat.add(n, cp), 1n+Nat.add(Nat.mul(m, 1n+cp), cp), Nat.mul(1n+m, 1n+cp), h_rhs, h_lt)
  +h_div_lt = L.nat_div_lt_of_lt_mul(Nat.add(n, cp), 1n+m, cp, h_lt2)
  %L.nat_lt_succ_eq_le(Nat.div(Nat.add(n, cp), 1n+cp), m) : {_ == True{} : Bool}
  h_div_lt

def q4_qsa_active_chunks_covers.case(b: Bool, +end_pos: Nat, +cp: Nat, +nch_max: Nat, eb: {Nat.is_le(end_pos, Nat.mul(nch_max, 1n+cp)) == b : Bool}) -> {Bool.or(Bool.not(b), Nat.is_le(end_pos, Nat.mul(q4_qsa_active_chunks(end_pos, 1n+cp, nch_max), 1n+cp))) == True{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +c = Nat.div(Nat.add(end_pos, cp), 1n+cp)
      +need = Nat.max(1n, c)
      +bkt = q4_qsa_bucket(need, nch_max)
      +h_c_le_m = q4_ceil_le_of_le_mul(end_pos, cp, nch_max, eb)
      +h_c_le_need = L.nat_max_ge_r(1n, c)
      +h_c_le_max = L.nat_le_trans(c, need, Nat.max(need, bkt), h_c_le_need, L.nat_max_ge_l(need, bkt))
      +h_c_le_res = G.g_nat_le_min(nch_max, Nat.max(need, bkt), c, h_c_le_m, h_c_le_max)
      +h_cov = G.g_nat_ceil_div_covers(end_pos, cp)
      +h_mul = L.nat_mul_le_mono_r(c, Nat.min(nch_max, Nat.max(need, bkt)), 1n+cp, h_c_le_res)
      L.nat_le_trans(end_pos, Nat.mul(c, 1n+cp), Nat.mul(Nat.min(nch_max, Nat.max(need, bkt)), 1n+cp), h_cov, h_mul)

# promise: whenever end_pos fits within nch_max chunks, the active QSA chunk prefix covers every position up to end_pos.
# harm: binding too few chunks would drop visible KV history or write past the bound cache prefix.
# catches: using floor division Nat.div(end_pos, chunk_len) instead of ceiling division in q4_qsa_active_chunks
law q4_qsa_active_chunks_covers:
  for +end_pos: Nat
  for +cp: Nat
  for +nch_max: Nat
  {Bool.or(Bool.not(Nat.is_le(end_pos, Nat.mul(nch_max, 1n+cp))), Nat.is_le(end_pos, Nat.mul(q4_qsa_active_chunks(end_pos, 1n+cp, nch_max), 1n+cp))) == True{} : Bool}

def q4_qsa_active_chunks_covers(end_pos, cp, nch_max):
  q4_qsa_active_chunks_covers.case(Nat.is_le(end_pos, Nat.mul(nch_max, 1n+cp)), end_pos, cp, nch_max, {==})

def q4_use_chunked_false_of_le_false(+x: Nat, +cap: Nat, h: {Nat.is_le(x, cap) == False{} : Bool}) -> {q4_qsa_use_chunked(x, cap) == False{} : Bool}:
  match x:
    case 0n:
      {==}
    case 1n+_:
      h

# promise: chunked QSA is never chosen for zero active chunks or past the chunked-attention cap.
# harm: running chunked QSA past the cap would blow up scores/P workspace above the planned shared workspace.
# catches: dropping the Nat.is_le(nch_run, chunked_cap) check or allowing nch_run == 0n
law q4_qsa_use_chunked_bounds:
  for +cap: Nat
  for +extra: Nat
  {Bool.or(q4_qsa_use_chunked(0n, cap), q4_qsa_use_chunked(Nat.add(cap, 1n+extra), cap)) == False{} : Bool}

def q4_qsa_use_chunked_bounds(cap, extra):
  q4_use_chunked_false_of_le_false(Nat.add(cap, 1n+extra), cap, G.g_nat_le_add_succ_false(cap, extra))

# promise: chunked QSA accepts a positive active chunk count right at the inclusive chunked-attention cap.
# harm: using strict < instead of <= would drop the top chunked bucket to the slower sparse gather path.
# catches: replacing Nat.is_le with Nat.is_lt in q4_qsa_use_chunked
law q4_qsa_use_chunked_accepts_cap:
  for +cp: Nat
  {q4_qsa_use_chunked(1n+cp, 1n+cp) == True{} : Bool}

def q4_qsa_use_chunked_accepts_cap(cp):
  L.nat_le_refl(1n+cp)

def q4_prefill_step_pick(below: Bool, +pos: Nat, +left: Nat, +planned_tile: Nat, +chunked_limit: Nat, +gather_tile: Nat) -> Nat:
  match below:
    case True{}:
      q4_tile_take(left, Nat.min(planned_tile, Nat.sub(chunked_limit, pos)))
    case False{}:
      q4_tile_take(left, Nat.min(planned_tile, gather_tile))

# Next prefill tile width at cursor `pos` with `left` prompt rows remaining:
# below `chunked_limit`, stays inside `chunked_limit` at up to `planned_tile` rows;
# at or past `chunked_limit`, caps to `gather_tile` so gathered-QSA workspace stays bounded.
def q4_prefill_step(+pos: Nat, +left: Nat, +planned_tile: Nat, +chunked_limit: Nat, +gather_tile: Nat) -> Nat:
  q4_prefill_step_pick(Nat.is_lt(pos, chunked_limit), pos, left, planned_tile, chunked_limit, gather_tile)

def q4_prefill_step_le_left.case(b: Bool, +pos: Nat, +left: Nat, +planned: Nat, +lim: Nat, +gather: Nat) -> {Nat.is_le(q4_prefill_step_pick(b, pos, left, planned, lim, gather), left) == True{} : Bool}:
  match b:
    case True{}:
      q4_tile_take_le_left(left, Nat.min(planned, Nat.sub(lim, pos)))
    case False{}:
      q4_tile_take_le_left(left, Nat.min(planned, gather))

# promise: a prefill step never takes more rows than remain in the prompt.
# harm: overrunning the prompt reads garbage token ids and advances KV/GDN state past the prompt.
# catches: passing planned_tile instead of left as the first argument to q4_tile_take
law q4_prefill_step_le_left:
  for +pos: Nat
  for +left: Nat
  for +planned: Nat
  for +lim: Nat
  for +gather: Nat
  {Nat.is_le(q4_prefill_step(pos, left, planned, lim, gather), left) == True{} : Bool}

def q4_prefill_step_le_left(pos, left, planned, lim, gather):
  q4_prefill_step_le_left.case(Nat.is_lt(pos, lim), pos, left, planned, lim, gather)

def q4_prefill_step_le_planned.case(b: Bool, +pos: Nat, +left: Nat, +planned: Nat, +lim: Nat, +gather: Nat) -> {Nat.is_le(q4_prefill_step_pick(b, pos, left, planned, lim, gather), planned) == True{} : Bool}:
  match b:
    case True{}:
      L.nat_le_trans(q4_tile_take(left, Nat.min(planned, Nat.sub(lim, pos))), Nat.min(planned, Nat.sub(lim, pos)), planned, q4_tile_take_le_cap(left, Nat.min(planned, Nat.sub(lim, pos))), L.nat_min_le_l(planned, Nat.sub(lim, pos)))
    case False{}:
      L.nat_le_trans(q4_tile_take(left, Nat.min(planned, gather)), Nat.min(planned, gather), planned, q4_tile_take_le_cap(left, Nat.min(planned, gather)), L.nat_min_le_l(planned, gather))

# promise: a prefill step never exceeds the planned prefill tile width whose scratch buffers were allocated.
# harm: a tile wider than planned_tile writes past R_in, R_out, x0, and PLE buffers.
# catches: dropping Nat.min(planned_tile, ...) in either branch of q4_prefill_step
law q4_prefill_step_le_planned:
  for +pos: Nat
  for +left: Nat
  for +planned: Nat
  for +lim: Nat
  for +gather: Nat
  {Nat.is_le(q4_prefill_step(pos, left, planned, lim, gather), planned) == True{} : Bool}

def q4_prefill_step_le_planned(pos, left, planned, lim, gather):
  q4_prefill_step_le_planned.case(Nat.is_lt(pos, lim), pos, left, planned, lim, gather)

def q4_prefill_step_progress.sub(+d: Nat, +lp: Nat, +pp: Nat, h_nz: {Nat.is_eq(d, 0n) == False{} : Bool}) -> {Nat.is_gt(q4_tile_take(1n+lp, Nat.min(1n+pp, d)), 0n) == True{} : Bool}:
  match d:
    case 0n:
      L.bool_absurd_tf({Nat.is_gt(q4_tile_take(1n+lp, Nat.min(1n+pp, 0n)), 0n) == True{} : Bool}, h_nz)
    case 1n+dp:
      q4_tile_take_progress(lp, Nat.min(pp, dp))

def q4_prefill_step_progress.case(b: Bool, +pos: Nat, +lp: Nat, +pp: Nat, +lim: Nat, +gp: Nat, eb: {Nat.is_lt(pos, lim) == b : Bool}) -> {Nat.is_gt(q4_prefill_step_pick(b, pos, 1n+lp, 1n+pp, lim, 1n+gp), 0n) == True{} : Bool}:
  match b:
    case True{}:
      q4_prefill_step_progress.sub(Nat.sub(lim, pos), lp, pp, q4_lt_imp_sub_succ(pos, lim, eb))
    case False{}:
      q4_tile_take_progress(lp, Nat.min(pp, gp))

# promise: while prompt rows remain and both planned_tile and gather_tile are positive, every prefill step advances by at least one row.
# harm: returning zero rows would cause the prefill loop to spin forever without finishing.
# catches: returning 0n in either branch of q4_prefill_step
law q4_prefill_step_progress:
  for +pos: Nat
  for +lp: Nat
  for +pp: Nat
  for +lim: Nat
  for +gp: Nat
  {Nat.is_gt(q4_prefill_step(pos, 1n+lp, 1n+pp, lim, 1n+gp), 0n) == True{} : Bool}

def q4_prefill_step_progress(pos, lp, pp, lim, gp):
  q4_prefill_step_progress.case(Nat.is_lt(pos, lim), pos, lp, pp, lim, gp, {==})

def q4_add_sub_eq_of_le(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.add(a, Nat.sub(b, a)) == b : Nat}:
  match a b:
    case 0n 0n: {==}
    case 0n 1n+_: {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.add(1n+ap, 0n) == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      +ih = q4_add_sub_eq_of_le(ap, bp, h)
      %Equal.sym(Nat, Nat.add(ap, Nat.sub(bp, ap)), bp, ih) : {1n+_ == 1n+bp : Nat}
      {==}

def q4_prefill_step_chunked_stays_in.case(b: Bool, +pos: Nat, +left: Nat, +planned: Nat, +lim: Nat, +gather: Nat, eb: {Nat.is_lt(pos, lim) == b : Bool}) -> {Bool.or(Bool.not(b), Nat.is_le(Nat.add(pos, q4_prefill_step_pick(b, pos, left, planned, lim, gather)), lim)) == True{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      +t = q4_tile_take(left, Nat.min(planned, Nat.sub(lim, pos)))
      +h_le_rem = L.nat_le_trans(t, Nat.min(planned, Nat.sub(lim, pos)), Nat.sub(lim, pos), q4_tile_take_le_cap(left, Nat.min(planned, Nat.sub(lim, pos))), L.nat_min_le_r(planned, Nat.sub(lim, pos)))
      +h_add = L.nat_add_le_mono(pos, pos, t, Nat.sub(lim, pos), L.nat_le_refl(pos), h_le_rem)
      +h_eq = q4_add_sub_eq_of_le(pos, lim, L.nat_lt_imp_le(pos, lim, eb))
      L.nat_le_subst_r(Nat.add(pos, t), Nat.add(pos, Nat.sub(lim, pos)), lim, h_eq, h_add)

# promise: a prefill tile starting below chunked_limit never crosses past chunked_limit into the gathered-QSA region.
# harm: crossing chunked_limit with a wide tile would launch a gathered-QSA recipe wider than gather_tile and overflow workspace.
# catches: dropping Nat.sub(chunked_limit, pos) from the cap in the pos < chunked_limit branch
law q4_prefill_step_chunked_stays_in:
  for +pos: Nat
  for +left: Nat
  for +planned: Nat
  for +lim: Nat
  for +gather: Nat
  {Bool.or(Bool.not(Nat.is_lt(pos, lim)), Nat.is_le(Nat.add(pos, q4_prefill_step(pos, left, planned, lim, gather)), lim)) == True{} : Bool}

def q4_prefill_step_chunked_stays_in(pos, left, planned, lim, gather):
  q4_prefill_step_chunked_stays_in.case(Nat.is_lt(pos, lim), pos, left, planned, lim, gather, {==})

def q4_prefill_step_gather_bounded.case(b: Bool, +pos: Nat, +left: Nat, +planned: Nat, +lim: Nat, +gather: Nat) -> {Bool.or(b, Nat.is_le(q4_prefill_step_pick(b, pos, left, planned, lim, gather), gather)) == True{} : Bool}:
  match b:
    case True{}:
      {==}
    case False{}:
      L.nat_le_trans(q4_tile_take(left, Nat.min(planned, gather)), Nat.min(planned, gather), gather, q4_tile_take_le_cap(left, Nat.min(planned, gather)), L.nat_min_le_r(planned, gather))

# promise: at or past chunked_limit, every prefill tile is bounded by gather_tile so gathered-QSA workspace stays within the plan.
# harm: launching gathered QSA at a wider tile would exceed the planned shared workspace.
# catches: ignoring gather_tile in the pos >= chunked_limit branch of q4_prefill_step
law q4_prefill_step_gather_bounded:
  for +pos: Nat
  for +left: Nat
  for +planned: Nat
  for +lim: Nat
  for +gather: Nat
  {Bool.or(Nat.is_lt(pos, lim), Nat.is_le(q4_prefill_step(pos, left, planned, lim, gather), gather)) == True{} : Bool}

def q4_prefill_step_gather_bounded(pos, left, planned, lim, gather):
  q4_prefill_step_gather_bounded.case(Nat.is_lt(pos, lim), pos, left, planned, lim, gather)

# ============================================================================
# Direct 24-TPC indexed routed-MoE dispatch gate (decode & speculative verify)
# ============================================================================

# Whether a routed MoE pass of `t` rows uses the direct TPC indexed matvec kernels
# (`gaudium_moe_idx_gu[_fp8]` / `_dn[_fp8]` / `_sum`) instead of the vendor `moe` node:
# requires routed experts, all experts resident in stacked EW12/EW3 (not spilled or packed),
# calibration off (calibration needs `eamax` from `moe_bf16`), `1 <= t <= max_t`, positive
# alignment `align` dividing both `hidden` and `ef`, both fitting inside the kernel's `vlm_cap`
# VLM staging array, `1 <= ek <= ek_cap`, and `ne > 0`.
def q4_use_tpc_indexed_moe(routed: Bool, all_resident: Bool, keep_cal: Bool, +t: Nat, +max_t: Nat, +hidden: Nat, +ef: Nat, +ek: Nat, +ek_cap: Nat, +ne: Nat, +align: Nat, +vlm_cap: Nat) -> Bool:
  Bool.and(routed, Bool.and(all_resident, Bool.and(Bool.not(keep_cal), Bool.and(Nat.is_gt(t, 0n), Bool.and(Nat.is_le(t, max_t), Bool.and(Nat.is_gt(align, 0n), Bool.and(Nat.is_gt(hidden, 0n), Bool.and(Nat.is_le(hidden, vlm_cap), Bool.and(Nat.is_eq(Nat.mod(hidden, align), 0n), Bool.and(Nat.is_gt(ef, 0n), Bool.and(Nat.is_le(ef, vlm_cap), Bool.and(Nat.is_eq(Nat.mod(ef, align), 0n), Bool.and(Nat.is_gt(ek, 0n), Bool.and(Nat.is_le(ek, ek_cap), Nat.is_gt(ne, 0n)))))))))))))))

def q4_and_imp_l(+a: Bool, b: Bool) -> {Bool.or(Bool.not(Bool.and(a, b)), a) == True{} : Bool}:
  match a:
    case True{}:
      match b:
        case True{}: {==}
        case False{}: {==}
    case False{}: {==}

def q4_and_imp_r(a: Bool, b: Bool, c: Bool, h: {Bool.or(Bool.not(b), c) == True{} : Bool}) -> {Bool.or(Bool.not(Bool.and(a, b)), c) == True{} : Bool}:
  match a:
    case True{}: h
    case False{}: {==}

def q4_imp_both(+a: Bool, +p: Bool, q: Bool, hp: {Bool.or(Bool.not(a), p) == True{} : Bool}, hq: {Bool.or(Bool.not(a), q) == True{} : Bool}) -> {Bool.or(Bool.not(a), Bool.and(p, q)) == True{} : Bool}:
  match a:
    case False{}: {==}
    case True{}:
      match p:
        case False{}:
          L.bool_absurd({Bool.and(False{}, q) == True{} : Bool}, hp)
        case True{}:
          hq

# promise: a dense-masked MoE model never takes the direct TPC indexed-expert path.
# harm: dense-masked models have no stacked EW12/EW3 tensors and would fail binding or read invalid memory.
# catches: dropping the routed guard from q4_use_tpc_indexed_moe
law q4_tpc_moe_requires_routed:
  for res: Bool
  for kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {q4_use_tpc_indexed_moe(False{}, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc) == False{} : Bool}

def q4_tpc_moe_requires_routed(res, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  {==}

# promise: a layer whose routed experts are spilled or packed never takes the direct TPC indexed-expert path.
# harm: the TPC indexed kernels index directly into all ne experts of stacked EW12/EW3 and would read out of bounds on a partial slot table.
# catches: dropping the all_resident guard from q4_use_tpc_indexed_moe
law q4_tpc_moe_requires_resident:
  for r: Bool
  for kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {q4_use_tpc_indexed_moe(r, False{}, kc, t, mt, h, ef, ek, ekc, ne, al, vc) == False{} : Bool}

def q4_tpc_moe_requires_resident(r, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  match r:
    case True{}: {==}
    case False{}: {==}

# promise: an FP8 calibration pass never takes the direct TPC indexed-expert path, preserving per-expert eamax collection.
# harm: calibration would skip MOE_FLAGS_CALC_AMAX and fail to produce EW_int_sa scales.
# catches: dropping or inverting the keep_cal guard in q4_use_tpc_indexed_moe
law q4_tpc_moe_requires_no_cal:
  for r: Bool
  for res: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {q4_use_tpc_indexed_moe(r, res, True{}, t, mt, h, ef, ek, ekc, ne, al, vc) == False{} : Bool}

def q4_tpc_moe_requires_no_cal(r, res, t, mt, h, ef, ek, ekc, ne, al, vc):
  match r:
    case True{}:
      match res:
        case True{}: {==}
        case False{}: {==}
    case False{}: {==}

# promise: whenever the direct TPC indexed-expert path is taken, the row count is positive and does not exceed max_t.
# harm: running the TPC matvec on wide prefill tiles or zero rows would under-utilize MME or produce empty launches.
# catches: dropping Nat.is_le(t, max_t) or Nat.is_gt(t, 0n) from q4_use_tpc_indexed_moe
law q4_tpc_moe_rows_bounded:
  for +r: Bool
  for +res: Bool
  for +kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {Bool.or(Bool.not(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc)), Bool.and(Nat.is_gt(t, 0n), Nat.is_le(t, mt))) == True{} : Bool}

def q4_tpc_moe_rows_bounded(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  +rest = Bool.and(Nat.is_gt(al, 0n), Bool.and(Nat.is_gt(h, 0n), Bool.and(Nat.is_le(h, vc), Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), Bool.and(Nat.is_gt(ef, 0n), Bool.and(Nat.is_le(ef, vc), Bool.and(Nat.is_eq(Nat.mod(ef, al), 0n), Bool.and(Nat.is_gt(ek, 0n), Bool.and(Nat.is_le(ek, ekc), Nat.is_gt(ne, 0n))))))))))
  +t1 = Bool.and(Nat.is_le(t, mt), rest)
  +t2 = Bool.and(Nat.is_gt(t, 0n), t1)
  +t3 = Bool.and(Bool.not(kc), t2)
  +t4 = Bool.and(res, t3)
  +h1 = q4_and_imp_r(r, t4, Nat.is_gt(t, 0n),
        q4_and_imp_r(res, t3, Nat.is_gt(t, 0n),
        q4_and_imp_r(Bool.not(kc), t2, Nat.is_gt(t, 0n),
        q4_and_imp_l(Nat.is_gt(t, 0n), t1))))
  +h2 = q4_and_imp_r(r, t4, Nat.is_le(t, mt),
        q4_and_imp_r(res, t3, Nat.is_le(t, mt),
        q4_and_imp_r(Bool.not(kc), t2, Nat.is_le(t, mt),
        q4_and_imp_r(Nat.is_gt(t, 0n), t1, Nat.is_le(t, mt),
        q4_and_imp_l(Nat.is_le(t, mt), rest)))))
  q4_imp_both(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc), Nat.is_gt(t, 0n), Nat.is_le(t, mt), h1, h2)

# promise: whenever the direct TPC indexed-expert path is taken, hidden and ef both fit within vlm_cap.
# harm: staging a row wider than the kernel's static VLM buffer would write out of bounds in local memory.
# catches: dropping Nat.is_le(hidden, vlm_cap) or Nat.is_le(ef, vlm_cap) from q4_use_tpc_indexed_moe
law q4_tpc_moe_dims_in_vlm:
  for +r: Bool
  for +res: Bool
  for +kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {Bool.or(Bool.not(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc)), Bool.and(Nat.is_le(h, vc), Nat.is_le(ef, vc))) == True{} : Bool}

def q4_tpc_moe_dims_in_vlm(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  +t1 = Bool.and(Nat.is_eq(Nat.mod(ef, al), 0n), Bool.and(Nat.is_gt(ek, 0n), Bool.and(Nat.is_le(ek, ekc), Nat.is_gt(ne, 0n))))
  +t2 = Bool.and(Nat.is_le(ef, vc), t1)
  +t3 = Bool.and(Nat.is_gt(ef, 0n), t2)
  +t4 = Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), t3)
  +t5 = Bool.and(Nat.is_le(h, vc), t4)
  +t6 = Bool.and(Nat.is_gt(h, 0n), t5)
  +t7 = Bool.and(Nat.is_gt(al, 0n), t6)
  +t8 = Bool.and(Nat.is_le(t, mt), t7)
  +t9 = Bool.and(Nat.is_gt(t, 0n), t8)
  +t10 = Bool.and(Bool.not(kc), t9)
  +t11 = Bool.and(res, t10)
  +hh = q4_and_imp_r(r, t11, Nat.is_le(h, vc),
        q4_and_imp_r(res, t10, Nat.is_le(h, vc),
        q4_and_imp_r(Bool.not(kc), t9, Nat.is_le(h, vc),
        q4_and_imp_r(Nat.is_gt(t, 0n), t8, Nat.is_le(h, vc),
        q4_and_imp_r(Nat.is_le(t, mt), t7, Nat.is_le(h, vc),
        q4_and_imp_r(Nat.is_gt(al, 0n), t6, Nat.is_le(h, vc),
        q4_and_imp_r(Nat.is_gt(h, 0n), t5, Nat.is_le(h, vc),
        q4_and_imp_l(Nat.is_le(h, vc), t4))))))))
  +he = q4_and_imp_r(r, t11, Nat.is_le(ef, vc),
        q4_and_imp_r(res, t10, Nat.is_le(ef, vc),
        q4_and_imp_r(Bool.not(kc), t9, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_gt(t, 0n), t8, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_le(t, mt), t7, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_gt(al, 0n), t6, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_gt(h, 0n), t5, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_le(h, vc), t4, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_eq(Nat.mod(h, al), 0n), t3, Nat.is_le(ef, vc),
        q4_and_imp_r(Nat.is_gt(ef, 0n), t2, Nat.is_le(ef, vc),
        q4_and_imp_l(Nat.is_le(ef, vc), t1)))))))))))
  q4_imp_both(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc), Nat.is_le(h, vc), Nat.is_le(ef, vc), hh, he)

# promise: whenever the direct TPC indexed-expert path is taken, hidden and ef are exact multiples of align.
# harm: unaligned vector loads along hidden or ef would read past the tensor row or corrupt the dot product.
# catches: dropping the modulo alignment check on hidden or ef from q4_use_tpc_indexed_moe
law q4_tpc_moe_dims_aligned:
  for +r: Bool
  for +res: Bool
  for +kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {Bool.or(Bool.not(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc)), Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), Nat.is_eq(Nat.mod(ef, al), 0n))) == True{} : Bool}

def q4_tpc_moe_dims_aligned(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  +t0 = Bool.and(Nat.is_gt(ek, 0n), Bool.and(Nat.is_le(ek, ekc), Nat.is_gt(ne, 0n)))
  +t1 = Bool.and(Nat.is_eq(Nat.mod(ef, al), 0n), t0)
  +t2 = Bool.and(Nat.is_le(ef, vc), t1)
  +t3 = Bool.and(Nat.is_gt(ef, 0n), t2)
  +t4 = Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), t3)
  +t5 = Bool.and(Nat.is_le(h, vc), t4)
  +t6 = Bool.and(Nat.is_gt(h, 0n), t5)
  +t7 = Bool.and(Nat.is_gt(al, 0n), t6)
  +t8 = Bool.and(Nat.is_le(t, mt), t7)
  +t9 = Bool.and(Nat.is_gt(t, 0n), t8)
  +t10 = Bool.and(Bool.not(kc), t9)
  +t11 = Bool.and(res, t10)
  +hh = q4_and_imp_r(r, t11, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(res, t10, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Bool.not(kc), t9, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Nat.is_gt(t, 0n), t8, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Nat.is_le(t, mt), t7, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Nat.is_gt(al, 0n), t6, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Nat.is_gt(h, 0n), t5, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_r(Nat.is_le(h, vc), t4, Nat.is_eq(Nat.mod(h, al), 0n),
        q4_and_imp_l(Nat.is_eq(Nat.mod(h, al), 0n), t3)))))))))
  +he = q4_and_imp_r(r, t11, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(res, t10, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Bool.not(kc), t9, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_gt(t, 0n), t8, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_le(t, mt), t7, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_gt(al, 0n), t6, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_gt(h, 0n), t5, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_le(h, vc), t4, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_eq(Nat.mod(h, al), 0n), t3, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_gt(ef, 0n), t2, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_r(Nat.is_le(ef, vc), t1, Nat.is_eq(Nat.mod(ef, al), 0n),
        q4_and_imp_l(Nat.is_eq(Nat.mod(ef, al), 0n), t0))))))))))))
  q4_imp_both(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc), Nat.is_eq(Nat.mod(h, al), 0n), Nat.is_eq(Nat.mod(ef, al), 0n), hh, he)

def q4_mod_self(+ap: Nat) -> {Nat.mod(1n+ap, 1n+ap) == 0n : Nat}:
  +h = L.nat_mod_mul(1n, ap)
  %L.nat_add_zero_r(1n+ap) : {Nat.mod(_, 1n+ap) == 0n : Nat}
  h

# promise: a routed resident non-calibration single-row pass whose hidden and ef equal a 256-aligned width within vlm_cap is accepted by the direct TPC indexed-expert path.
# harm: an overly strict gate (such as a constant False) would silently fall back to the slower vendor node on every decode step.
# catches: constant False returned by q4_use_tpc_indexed_moe
law q4_tpc_moe_accepts_valid:
  for +mp: Nat
  for +ap: Nat
  for +kp: Nat
  for +np: Nat
  {q4_use_tpc_indexed_moe(True{}, True{}, False{}, 1n, 1n+mp, Nat.mul(1n+ap, 256n), Nat.mul(1n+ap, 256n), 1n, 1n+kp, 1n+np, Nat.mul(1n+ap, 256n), Nat.mul(1n+ap, 256n)) == True{} : Bool}

def q4_tpc_moe_accepts_valid(mp, ap, kp, np):
  +dp = Nat.add(255n, Nat.mul(ap, 256n))
  %Equal.sym(Bool, Nat.is_le(0n, mp), True{}, L.nat_le_zero(mp)) : {Bool.and(_, Bool.and(Nat.is_le(1n+dp, 1n+dp), Bool.and(Nat.is_eq(Nat.mod(1n+dp, 1n+dp), 0n), Bool.and(Nat.is_le(1n+dp, 1n+dp), Bool.and(Nat.is_eq(Nat.mod(1n+dp, 1n+dp), 0n), Bool.and(Nat.is_le(0n, kp), True{})))))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(1n+dp, 1n+dp), True{}, L.nat_le_refl(1n+dp)) : {Bool.and(_, Bool.and(Nat.is_eq(Nat.mod(1n+dp, 1n+dp), 0n), Bool.and(_, Bool.and(Nat.is_eq(Nat.mod(1n+dp, 1n+dp), 0n), Bool.and(Nat.is_le(0n, kp), True{}))))) == True{} : Bool}
  %Equal.sym(Nat, Nat.mod(1n+dp, 1n+dp), 0n, q4_mod_self(dp)) : {Bool.and(Nat.is_eq(_, 0n), Bool.and(Nat.is_eq(_, 0n), Bool.and(Nat.is_le(0n, kp), True{}))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(0n, kp), True{}, L.nat_le_zero(kp)) : {Bool.and(_, True{}) == True{} : Bool}
  {==}

def q4_imp_refl(+a: Bool) -> {Bool.or(Bool.not(a), a) == True{} : Bool}:
  match a:
    case True{}: {==}
    case False{}: {==}

# promise: whenever the direct TPC indexed-expert path is taken, hidden, ef, ek, and ne are positive and ek fits within ek_cap.
# harm: zero dimensions or ek > ek_cap would be rejected by the TPC glue or divide by zero in index-space calculation.
# catches: dropping Nat.is_gt(hidden, 0n), Nat.is_gt(ef, 0n), Nat.is_gt(ek, 0n), Nat.is_le(ek, ek_cap), or Nat.is_gt(ne, 0n) from q4_use_tpc_indexed_moe
law q4_tpc_moe_valid_shape:
  for +r: Bool
  for +res: Bool
  for +kc: Bool
  for +t: Nat
  for +mt: Nat
  for +h: Nat
  for +ef: Nat
  for +ek: Nat
  for +ekc: Nat
  for +ne: Nat
  for +al: Nat
  for +vc: Nat
  {Bool.or(Bool.not(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc)), Bool.and(Nat.is_gt(h, 0n), Bool.and(Nat.is_gt(ef, 0n), Bool.and(Nat.is_gt(ek, 0n), Bool.and(Nat.is_le(ek, ekc), Nat.is_gt(ne, 0n)))))) == True{} : Bool}

def q4_tpc_moe_valid_shape(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc):
  +t0 = Bool.and(Nat.is_le(ek, ekc), Nat.is_gt(ne, 0n))
  +t1 = Bool.and(Nat.is_gt(ek, 0n), t0)
  +t2 = Bool.and(Nat.is_eq(Nat.mod(ef, al), 0n), t1)
  +t3 = Bool.and(Nat.is_le(ef, vc), t2)
  +t4 = Bool.and(Nat.is_gt(ef, 0n), t3)
  +t5 = Bool.and(Nat.is_eq(Nat.mod(h, al), 0n), t4)
  +t6 = Bool.and(Nat.is_le(h, vc), t5)
  +t7 = Bool.and(Nat.is_gt(h, 0n), t6)
  +t8 = Bool.and(Nat.is_gt(al, 0n), t7)
  +t9 = Bool.and(Nat.is_le(t, mt), t8)
  +t10 = Bool.and(Nat.is_gt(t, 0n), t9)
  +t11 = Bool.and(Bool.not(kc), t10)
  +t12 = Bool.and(res, t11)
  +hh = q4_and_imp_r(r, t12, Nat.is_gt(h, 0n),
        q4_and_imp_r(res, t11, Nat.is_gt(h, 0n),
        q4_and_imp_r(Bool.not(kc), t10, Nat.is_gt(h, 0n),
        q4_and_imp_r(Nat.is_gt(t, 0n), t9, Nat.is_gt(h, 0n),
        q4_and_imp_r(Nat.is_le(t, mt), t8, Nat.is_gt(h, 0n),
        q4_and_imp_r(Nat.is_gt(al, 0n), t7, Nat.is_gt(h, 0n),
        q4_and_imp_l(Nat.is_gt(h, 0n), t6)))))))
  +he = q4_and_imp_r(r, t12, Nat.is_gt(ef, 0n),
        q4_and_imp_r(res, t11, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Bool.not(kc), t10, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_gt(t, 0n), t9, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_le(t, mt), t8, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_gt(al, 0n), t7, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_gt(h, 0n), t6, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_le(h, vc), t5, Nat.is_gt(ef, 0n),
        q4_and_imp_r(Nat.is_eq(Nat.mod(h, al), 0n), t4, Nat.is_gt(ef, 0n),
        q4_and_imp_l(Nat.is_gt(ef, 0n), t3))))))))))
  +hk = q4_and_imp_r(r, t12, t1,
        q4_and_imp_r(res, t11, t1,
        q4_and_imp_r(Bool.not(kc), t10, t1,
        q4_and_imp_r(Nat.is_gt(t, 0n), t9, t1,
        q4_and_imp_r(Nat.is_le(t, mt), t8, t1,
        q4_and_imp_r(Nat.is_gt(al, 0n), t7, t1,
        q4_and_imp_r(Nat.is_gt(h, 0n), t6, t1,
        q4_and_imp_r(Nat.is_le(h, vc), t5, t1,
        q4_and_imp_r(Nat.is_eq(Nat.mod(h, al), 0n), t4, t1,
        q4_and_imp_r(Nat.is_gt(ef, 0n), t3, t1,
        q4_and_imp_r(Nat.is_le(ef, vc), t2, t1,
        q4_and_imp_r(Nat.is_eq(Nat.mod(ef, al), 0n), t1, t1,
        q4_imp_refl(t1)))))))))))))
  q4_imp_both(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc), Nat.is_gt(h, 0n), Bool.and(Nat.is_gt(ef, 0n), t1),
    hh, q4_imp_both(q4_use_tpc_indexed_moe(r, res, kc, t, mt, h, ef, ek, ekc, ne, al, vc), Nat.is_gt(ef, 0n), t1, he, hk))

# ---- Routed MoE prefill chunk-size gate ----

# Selects a non-zero `chunk_size` for the vendor `moe_bf16` / `moe_hf8` prefill node only when
# `chunk` is positive, 64-row aligned, does not exceed the tile width `t`, `ne > 0`, and
# `ceil(t / chunk) <= max_chunks_per_expert` (checked without multiplication overflow as
# `Nat.div(Nat.sub(t, 1n), chunk) < max_chunks_per_expert`). Returns `0n` (vendor default) otherwise.
def q4_moe_chunk_size(+t: Nat, +ne: Nat, +chunk: Nat, +max_ratio: Nat) -> Nat:
  Bool.pick(Nat, Bool.and(Nat.is_gt(ne, 0n), Bool.and(Nat.is_gt(chunk, 0n), Bool.and(Nat.is_le(chunk, t), Bool.and(Nat.is_eq(Nat.mod(chunk, 64n), 0n), Nat.is_lt(Nat.div(Nat.sub(t, 1n), chunk), max_ratio))))), chunk, 0n)

def q4_moe_chunk_bounds_aux(+ok: Bool, +t: Nat, +ch: Nat, +mr: Nat, h: {Bool.or(Bool.not(ok), Bool.and(Nat.is_le(ch, t), Nat.is_lt(Nat.div(Nat.sub(t, 1n), ch), mr))) == True{} : Bool}) -> {Bool.or(Bool.not(Nat.is_gt(Bool.pick(Nat, ok, ch, 0n), 0n)), Bool.and(Nat.is_le(Bool.pick(Nat, ok, ch, 0n), t), Nat.is_lt(Nat.div(Nat.sub(t, 1n), Bool.pick(Nat, ok, ch, 0n)), mr))) == True{} : Bool}:
  match ok:
    case True{}:
      match ch:
        case 0n: {==}
        case 1n+cp: h
    case False{}:
      {==}

# promise: whenever q4_moe_chunk_size returns a non-zero chunk c, c <= t and ceil(t / c) <= max_ratio (checked as (t - 1) / c < max_ratio).
# harm: a chunk larger than the tile or splitting a tile into too many chunks per expert overflows the vendor MoE kernel and zeroes outputs.
# catches: dropping the chunk <= t or (t - 1) / chunk < max_ratio guard from q4_moe_chunk_size
law q4_moe_chunk_bounds:
  for +t: Nat
  for +ne: Nat
  for +ch: Nat
  for +mr: Nat
  {Bool.or(Bool.not(Nat.is_gt(q4_moe_chunk_size(t, ne, ch, mr), 0n)), Bool.and(Nat.is_le(q4_moe_chunk_size(t, ne, ch, mr), t), Nat.is_lt(Nat.div(Nat.sub(t, 1n), q4_moe_chunk_size(t, ne, ch, mr)), mr))) == True{} : Bool}

def q4_moe_chunk_bounds(t, ne, ch, mr):
  +t1 = Nat.is_lt(Nat.div(Nat.sub(t, 1n), ch), mr)
  +t2 = Bool.and(Nat.is_eq(Nat.mod(ch, 64n), 0n), t1)
  +t3 = Bool.and(Nat.is_le(ch, t), t2)
  +t4 = Bool.and(Nat.is_gt(ch, 0n), t3)
  +ok = Bool.and(Nat.is_gt(ne, 0n), t4)
  +hle = q4_and_imp_r(Nat.is_gt(ne, 0n), t4, Nat.is_le(ch, t),
         q4_and_imp_r(Nat.is_gt(ch, 0n), t3, Nat.is_le(ch, t),
         q4_and_imp_l(Nat.is_le(ch, t), t2)))
  +hmr = q4_and_imp_r(Nat.is_gt(ne, 0n), t4, t1,
         q4_and_imp_r(Nat.is_gt(ch, 0n), t3, t1,
         q4_and_imp_r(Nat.is_le(ch, t), t2, t1,
         q4_and_imp_r(Nat.is_eq(Nat.mod(ch, 64n), 0n), t1, t1,
         q4_imp_refl(t1)))))
  +hboth = q4_imp_both(ok, Nat.is_le(ch, t), t1, hle, hmr)
  q4_moe_chunk_bounds_aux(ok, t, ch, mr, hboth)

# promise: with zero routed experts, q4_moe_chunk_size returns 0 (vendor default).
# harm: passing a non-zero custom chunk size for an empty expert table would configure an invalid MoE node.
# catches: dropping Nat.is_gt(ne, 0n) from q4_moe_chunk_size
law q4_moe_chunk_requires_experts:
  for +t: Nat
  for +ch: Nat
  for +mr: Nat
  {q4_moe_chunk_size(t, 0n, ch, mr) == 0n : Nat}

def q4_moe_chunk_requires_experts(t, ch, mr):
  {==}

# promise: q4_moe_chunk_size grants a non-zero chunk for some valid request: one 256-row chunk over a 256-row tile with 256 routed experts and one chunk per expert allowed.
# harm: a chunk size that is always 0 silently turns custom MoE prefill chunking off at every call site.
# catches: q4_moe_chunk_size replaced by the constant 0n
law q4_moe_chunk_grants_some:
  {Nat.is_gt(q4_moe_chunk_size(256n, 256n, 256n, 1n), 0n) == True{} : Bool}

def q4_moe_chunk_grants_some():
  {==}

# ============================================================================
# Pinned host buffer of the per-step inputs (step IDs, cursors, drafter inputs, PLE rows)
# ============================================================================

# Bytes of the pinned host buffer that stages one step's inputs for a single batched H2D copy:
# `small_pieces` pieces of up to `rows` 4-byte IDs and `ple_layers` PLE pieces of `rows` rows of
# `ple_row_bytes` each. Every piece starts on an `align` boundary, so each may take its payload
# plus `align` bytes. `floor` covers the buffer's other uses (logits and ID read-backs).
def q4_stage_io_bytes(+rows: Nat, +ple_layers: Nat, +ple_row_bytes: Nat, +small_pieces: Nat, +align: Nat, +floor: Nat) -> Nat:
  Nat.add(floor, Nat.add(Nat.mul(small_pieces, Nat.add(Nat.mul(rows, 4n), align)), Nat.mul(ple_layers, Nat.add(Nat.mul(rows, ple_row_bytes), align))))

def q4_stage_io_covers_go(+f: Nat, +x: Nat) -> {Bool.and(Nat.is_le(f, Nat.add(f, x)), Nat.is_le(x, Nat.add(f, x))) == True{} : Bool}:
  G.g_bool_and_tt(Nat.is_le(f, Nat.add(f, x)), Nat.is_le(x, Nat.add(f, x)), L.nat_add_le_r(f, x), L.nat_add_le_l(f, x))

# promise: the step-input buffer is never smaller than its floor, nor than all pieces of a step's layout (each piece's payload plus one alignment, every PLE layer included).
# harm: a buffer sized for fewer PLE layers or without alignment room refuses the step inputs of a full prefill tile, so long prompts fail.
# catches: the PLE term sized for a single layer (ple_layers dropped from q4_stage_io_bytes)
law q4_stage_io_covers:
  for +rows: Nat
  for +pl: Nat
  for +rb: Nat
  for +sp: Nat
  for +al: Nat
  for +fl: Nat
  {Bool.and(Nat.is_le(fl, q4_stage_io_bytes(rows, pl, rb, sp, al, fl)), Nat.is_le(Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, 4n), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, rb), al))), q4_stage_io_bytes(rows, pl, rb, sp, al, fl))) == True{} : Bool}

def q4_stage_io_covers(rows, pl, rb, sp, al, fl):
  q4_stage_io_covers_go(fl, Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, 4n), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, rb), al))))

def q4_stage_io_row_le(+rows: Nat, +w: Nat, +rb: Nat, +al: Nat) -> {Nat.is_le(Nat.add(Nat.mul(rows, w), al), Nat.add(Nat.mul(rows, Nat.add(w, rb)), al)) == True{} : Bool}:
  L.nat_add_le_mono(Nat.mul(rows, w), Nat.mul(rows, Nat.add(w, rb)), al, al, L.nat_mul_le_mono_l(rows, w, Nat.add(w, rb), L.nat_add_le_r(w, rb)), L.nat_le_refl(al))

def q4_stage_io_row_le_r(+rows: Nat, +w: Nat, +rb: Nat, +al: Nat) -> {Nat.is_le(Nat.add(Nat.mul(rows, rb), al), Nat.add(Nat.mul(rows, Nat.add(w, rb)), al)) == True{} : Bool}:
  L.nat_add_le_mono(Nat.mul(rows, rb), Nat.mul(rows, Nat.add(w, rb)), al, al, L.nat_mul_le_mono_l(rows, rb, Nat.add(w, rb), L.nat_add_le_l(w, rb)), L.nat_le_refl(al))

# promise: the step-input buffer never exceeds its floor plus one full-width row block (all IDs and PLE bytes of `rows` rows, plus one alignment) per piece.
# harm: an oversized formula pins far more host memory than a step can use.
# catches: the PLE term counted once per layer squared (Nat.mul(ple_layers, Nat.mul(ple_layers, ...)))
law q4_stage_io_within:
  for +rows: Nat
  for +pl: Nat
  for +rb: Nat
  for +sp: Nat
  for +al: Nat
  for +fl: Nat
  {Nat.is_le(q4_stage_io_bytes(rows, pl, rb, sp, al, fl), Nat.add(fl, Nat.mul(Nat.add(sp, pl), Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)))) == True{} : Bool}

def q4_stage_io_within(rows, pl, rb, sp, al, fl):
  %Equal.sym(Nat, Nat.mul(Nat.add(sp, pl), Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)), Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al))), L.nat_mul_add_dist_r(sp, pl, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al))) : {Nat.is_le(Nat.add(fl, Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, 4n), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, rb), al)))), Nat.add(fl, _)) == True{} : Bool}
  L.nat_add_le_mono(fl, fl, Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, 4n), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, rb), al))), Nat.add(Nat.mul(sp, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al))), L.nat_le_refl(fl), L.nat_add_le_mono(Nat.mul(sp, Nat.add(Nat.mul(rows, 4n), al)), Nat.mul(sp, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, rb), al)), Nat.mul(pl, Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al)), L.nat_mul_le_mono_l(sp, Nat.add(Nat.mul(rows, 4n), al), Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al), q4_stage_io_row_le(rows, 4n, rb, al)), L.nat_mul_le_mono_l(pl, Nat.add(Nat.mul(rows, rb), al), Nat.add(Nat.mul(rows, Nat.add(4n, rb)), al), q4_stage_io_row_le_r(rows, 4n, rb, al))))

# ============================================================================
# Gathered-QSA per-row intermediate footprint and serialized sub-tile planner
# ============================================================================

# Conservative per-row byte footprint of one gathered-QSA sub-tile: the twelve kernel
# intermediates reused per sub-tile (shapes and dtypes fixed by the TPC kernel ABI in
# `gdn_glue.cpp`). It does not count the per-span split / reshape parts of `qb`, `qi`, `qg` or the
# per-span `gs{s}_core` outputs, which live beside the sub-tiles for the whole layer:
# - indexer scores/masks: `isc` f32 {nb, inh*m} + `iss` f32 {nb, m} + `qsel` i32 {64, nw, m} + `qbm` i32 {64, nbw, m}
# - gathered KV: `kg` + `vg` bf16 {dh, g_slots, nkv*m}
# - attention scores/P/query/output/stats: `scores` f32 + `P` bf16 {g_slots, gq, nkv*m},
#   `q2` bf16 + `ao_part`/`ao` f32 {dh, gq, nkv*m}, `stats` f32 {64, 2, gq, nkv*m}.
# rusty-bends: total
def q4_qsa_gather_row_bytes(+dh: Nat, +g_slots: Nat, +gq: Nat, +nkv: Nat, +nb: Nat, +inh: Nat, +nw: Nat, +nbw: Nat) -> Nat:
  Nat.add(
    Nat.add(Nat.mul(4n, Nat.mul(nb, Nat.add(inh, 1n))), Nat.mul(256n, Nat.add(nw, nbw))),
    Nat.add(
      Nat.mul(4n, Nat.mul(dh, Nat.mul(g_slots, nkv))),
      Nat.mul(Nat.add(Nat.mul(6n, g_slots), Nat.add(Nat.mul(10n, dh), 512n)), Nat.mul(gq, nkv))
    )
  )

# promise: the per-row gathered-QSA footprint covers all twelve ABI-fixed intermediate tensors (indexer scores and bitmaps, gathered K/V, attention scores/P, query/output, and softmax stats).
# harm: under-sizing the per-row footprint lets the sub-tile planner pick a sub-tile wider than the shared workspace budget.
# catches: replacing the sum of indexer and gathered-KV/attention bytes with Nat.max (or dropping the gathered-KV term) in q4_qsa_gather_row_bytes
law q4_qsa_gather_row_bytes_covers:
  for +dh: Nat
  for +g_slots: Nat
  for +gq: Nat
  for +nkv: Nat
  for +nb: Nat
  for +inh: Nat
  for +nw: Nat
  for +nbw: Nat
  {Nat.is_le(
    Nat.add(
      Nat.add(Nat.mul(4n, Nat.mul(nb, Nat.add(inh, 1n))), Nat.mul(256n, Nat.add(nw, nbw))),
      Nat.add(
        Nat.mul(4n, Nat.mul(dh, Nat.mul(g_slots, nkv))),
        Nat.mul(Nat.add(Nat.mul(6n, g_slots), Nat.add(Nat.mul(10n, dh), 512n)), Nat.mul(gq, nkv))
      )
    ),
    q4_qsa_gather_row_bytes(dh, g_slots, gq, nkv, nb, inh, nw, nbw)
  ) == True{} : Bool}

def q4_qsa_gather_row_bytes_covers(dh, g_slots, gq, nkv, nb, inh, nw, nbw):
  L.nat_le_refl(q4_qsa_gather_row_bytes(dh, g_slots, gq, nkv, nb, inh, nw, nbw))

def q4_qsa_gather_subtile_fit(+t: Nat, +fit: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_le(t, fit), t, Bool.pick(Nat, Nat.is_eq(fit, 0n), 1n, q4_tile_take(fit, t)))

# Planned row count per serialized gathered-QSA sub-tile for an outer tile of `t` rows whose
# gathered-QSA intermediates take `row_bytes` bytes per row inside a `ws_budget`-byte budget:
# keeps `t` intact when all rows fit (zero split overhead on decode/verify/narrow tiles), else
# chooses the widest ladder rung fitting `ws_budget / row_bytes` (at least `1n` for progress).
def q4_qsa_gather_subtile(+t: Nat, +row_bytes: Nat, +ws_budget: Nat) -> Nat:
  match t:
    case 0n: 0n
    case 1n+tp:
      match row_bytes:
        case 0n: 1n+tp
        case 1n+rb:
          q4_qsa_gather_subtile_fit(1n+tp, Nat.div(ws_budget, 1n+rb))

def q4_qsa_subtile_fit_le_t(b1: Bool, +tp: Nat, +fit: Nat) -> {Nat.is_le(Bool.pick(Nat, b1, 1n+tp, Bool.pick(Nat, Nat.is_eq(fit, 0n), 1n, q4_tile_take(fit, 1n+tp))), 1n+tp) == True{} : Bool}:
  match b1:
    case True{}:
      L.nat_le_refl(1n+tp)
    case False{}:
      match fit:
        case 0n:
          L.nat_le_zero(tp)
        case 1n+fp:
          q4_tile_take_le_cap(1n+fp, 1n+tp)

# promise: a gathered-QSA sub-tile never carries more rows than the outer tile.
# harm: a sub-tile wider than the tile would slice past qb, qi, and qg and write past core.
# catches: returning fit without clamping to t in q4_qsa_gather_subtile_fit
law q4_qsa_gather_subtile_le_tile:
  for +t: Nat
  for +rb: Nat
  for +ws: Nat
  {Nat.is_le(q4_qsa_gather_subtile(t, rb, ws), t) == True{} : Bool}

def q4_qsa_gather_subtile_le_tile(t, rb, ws):
  match t:
    case 0n: {==}
    case 1n+tp:
      match rb:
        case 0n:
          L.nat_le_refl(1n+tp)
        case 1n+rbp:
          +fit = Nat.div(ws, 1n+rbp)
          q4_qsa_subtile_fit_le_t(Nat.is_le(1n+tp, fit), tp, fit)

def q4_qsa_subtile_fit_pos(b1: Bool, +tp: Nat, +fit: Nat) -> {Nat.is_gt(Bool.pick(Nat, b1, 1n+tp, Bool.pick(Nat, Nat.is_eq(fit, 0n), 1n, q4_tile_take(fit, 1n+tp))), 0n) == True{} : Bool}:
  match b1:
    case True{}: {==}
    case False{}:
      match fit:
        case 0n: {==}
        case 1n+fp:
          q4_tile_take_progress(fp, tp)

# promise: for any positive tile width, the gathered-QSA sub-tile width is at least one row.
# harm: a zero-row sub-tile would loop forever in graph construction or create invalid zero-size tensors.
# catches: returning fit directly when ws_budget < row_bytes (fit == 0n) in q4_qsa_gather_subtile_fit
law q4_qsa_gather_subtile_progress:
  for +tp: Nat
  for +rb: Nat
  for +ws: Nat
  {Nat.is_gt(q4_qsa_gather_subtile(1n+tp, rb, ws), 0n) == True{} : Bool}

def q4_qsa_gather_subtile_progress(tp, rb, ws):
  match rb:
    case 0n: {==}
    case 1n+rbp:
      +fit = Nat.div(ws, 1n+rbp)
      q4_qsa_subtile_fit_pos(Nat.is_le(1n+tp, fit), tp, fit)

def q4_qsa_subtile_mul_le_ws(+n: Nat, +rb: Nat, +ws: Nat, hn: {Nat.is_le(n, Nat.div(ws, 1n+rb)) == True{} : Bool}) -> {Nat.is_le(Nat.mul(n, 1n+rb), ws) == True{} : Bool}:
  L.nat_le_trans(
    Nat.mul(n, 1n+rb),
    Nat.mul(Nat.div(ws, 1n+rb), 1n+rb),
    ws,
    L.nat_mul_le_mono_r(n, Nat.div(ws, 1n+rb), 1n+rb, hn),
    L.nat_align_down_le(ws, rb)
  )

def q4_qsa_subtile_fit_budget(b1: Bool, +tp: Nat, +rb: Nat, +ws: Nat, +fit: Nat, ef: {fit == Nat.div(ws, 1n+rb) : Nat}, eb1: {Nat.is_le(1n+tp, fit) == b1 : Bool}, hone: {Nat.is_le(1n+rb, ws) == True{} : Bool}) -> {Nat.is_le(Nat.mul(Bool.pick(Nat, b1, 1n+tp, Bool.pick(Nat, Nat.is_eq(fit, 0n), 1n, q4_tile_take(fit, 1n+tp))), 1n+rb), ws) == True{} : Bool}:
  match b1:
    case True{}:
      q4_qsa_subtile_mul_le_ws(1n+tp, rb, ws, L.nat_le_subst_r(1n+tp, fit, Nat.div(ws, 1n+rb), ef, eb1))
    case False{}:
      match fit:
        case 0n:
          %Equal.sym(Nat, Nat.add(1n+rb, 0n), 1n+rb, L.nat_add_zero_r(1n+rb)) : {Nat.is_le(_, ws) == True{} : Bool}
          hone
        case 1n+fp:
          +hle = L.nat_le_subst_r(q4_tile_take(1n+fp, 1n+tp), 1n+fp, Nat.div(ws, 1n+rb), ef, q4_tile_take_le_left(1n+fp, 1n+tp))
          q4_qsa_subtile_mul_le_ws(q4_tile_take(1n+fp, 1n+tp), rb, ws, hle)

def q4_qsa_subtile_budget_case(b: Bool, +tp: Nat, +rb: Nat, +ws: Nat, eb: {Nat.is_le(1n+rb, ws) == b : Bool}) -> {Bool.or(Bool.not(b), Nat.is_le(Nat.mul(q4_qsa_gather_subtile_fit(1n+tp, Nat.div(ws, 1n+rb)), 1n+rb), ws)) == True{} : Bool}:
  match b:
    case False{}: {==}
    case True{}:
      +fit = Nat.div(ws, 1n+rb)
      q4_qsa_subtile_fit_budget(Nat.is_le(1n+tp, fit), tp, rb, ws, fit, {==}, {==}, eb)

# promise: whenever at least one row fits in ws_budget, the sub-tile's per-row workspace footprint never exceeds ws_budget.
# harm: a sub-tile exceeding ws_budget would blow past the planned shared workspace and fail recipe binding at runtime.
# catches: returning t unconditionally (ignoring ws_budget) in q4_qsa_gather_subtile_fit
law q4_qsa_gather_subtile_within_budget:
  for +t: Nat
  for +rb: Nat
  for +ws: Nat
  {Bool.or(Bool.not(Nat.is_le(1n+rb, ws)), Nat.is_le(Nat.mul(q4_qsa_gather_subtile(t, 1n+rb, ws), 1n+rb), ws)) == True{} : Bool}

def q4_qsa_gather_subtile_within_budget(t, rb, ws):
  match t:
    case 0n:
      %Equal.sym(Bool, Nat.is_le(0n, ws), True{}, L.nat_le_zero(ws)) : {Bool.or(Bool.not(Nat.is_le(1n+rb, ws)), _) == True{} : Bool}
      G.g_bool_or_true_r(Bool.not(Nat.is_le(1n+rb, ws)))
    case 1n+tp:
      q4_qsa_subtile_budget_case(Nat.is_le(1n+rb, ws), tp, rb, ws, {==})

# Per-row bytes a gathered-QSA prefill graph sizes its sub-tiles from: its own per-row footprint
# `rb`, raised to the footprint `plan_rb` of the graph the sealed shared workspace was planned
# with (the widest active-context bucket). A narrower bucket, whose rows are lighter, then takes
# sub-tiles no wider than the planned graph's, so a recipe compiled lazily after the workspace is
# sealed never needs more gathered-QSA workspace than the plan holds.
def q4_qsa_gather_plan_row_bytes(+rb: Nat, +plan_rb: Nat) -> Nat:
  Nat.max(rb, plan_rb)

# `max(a, b) == b` whenever `a <= b`.
def q4_nat_max_of_le(+a: Nat, +b: Nat, h: {Nat.is_le(a, b) == True{} : Bool}) -> {Nat.max(a, b) == b : Nat}:
  match a b:
    case 0n _:
      {==}
    case 1n+ap 0n:
      L.bool_absurd({Nat.max(1n+ap, 0n) == 0n : Nat}, h)
    case 1n+ap 1n+bp:
      %Equal.sym(Nat, Nat.max(ap, bp), bp, q4_nat_max_of_le(ap, bp, h)) : {1n+_ == 1n+bp : Nat}
      {==}

# promise: a gathered-QSA graph never sizes its sub-tiles from fewer bytes per row than its own intermediates take.
# harm: sizing from lighter rows than the graph's own picks sub-tiles whose intermediates exceed the workspace budget.
# catches: q4_qsa_gather_plan_row_bytes returning plan_rb alone (the bucket's own heavier rows ignored)
law q4_qsa_gather_plan_row_bytes_covers:
  for +rb: Nat
  for +prb: Nat
  {Nat.is_le(rb, q4_qsa_gather_plan_row_bytes(rb, prb)) == True{} : Bool}

def q4_qsa_gather_plan_row_bytes_covers(rb, prb):
  L.nat_max_ge_l(rb, prb)

def q4_qsa_bucket_plan_case(b: Bool, +t: Nat, +rb: Nat, +prb: Nat, +ws: Nat, +eb: {Nat.is_le(rb, prb) == b : Bool}) -> {Bool.or(Bool.not(b), Nat.is_le(Nat.mul(q4_qsa_gather_subtile(t, q4_qsa_gather_plan_row_bytes(rb, prb), ws), rb), Nat.mul(q4_qsa_gather_subtile(t, q4_qsa_gather_plan_row_bytes(prb, prb), ws), prb))) == True{} : Bool}:
  match b:
    case False{}: {==}
    case True{}:
      %Equal.sym(Nat, Nat.max(rb, prb), prb, q4_nat_max_of_le(rb, prb, eb)) : {Nat.is_le(Nat.mul(q4_qsa_gather_subtile(t, _, ws), rb), Nat.mul(q4_qsa_gather_subtile(t, Nat.max(prb, prb), ws), prb)) == True{} : Bool}
      %Equal.sym(Nat, Nat.max(prb, prb), prb, q4_nat_max_of_le(prb, prb, L.nat_le_refl(prb))) : {Nat.is_le(Nat.mul(q4_qsa_gather_subtile(t, prb, ws), rb), Nat.mul(q4_qsa_gather_subtile(t, _, ws), prb)) == True{} : Bool}
      L.nat_mul_le_mono_l(q4_qsa_gather_subtile(t, prb, ws), rb, prb, eb)

# promise: a gathered-QSA bucket whose rows are no heavier than the planned graph's never takes a larger sub-tile footprint than the planned graph.
# harm: a lazily compiled narrower bucket with wider sub-tiles needs more workspace than the sealed pool and is refused mid-request.
# catches: q4_qsa_gather_plan_row_bytes returning rb alone (each bucket sized from its own lighter rows)
law q4_qsa_gather_bucket_within_plan:
  for +t: Nat
  for +rb: Nat
  for +prb: Nat
  for +ws: Nat
  {Bool.or(Bool.not(Nat.is_le(rb, prb)), Nat.is_le(Nat.mul(q4_qsa_gather_subtile(t, q4_qsa_gather_plan_row_bytes(rb, prb), ws), rb), Nat.mul(q4_qsa_gather_subtile(t, q4_qsa_gather_plan_row_bytes(prb, prb), ws), prb))) == True{} : Bool}

def q4_qsa_gather_bucket_within_plan(t, rb, prb, ws):
  q4_qsa_bucket_plan_case(Nat.is_le(rb, prb), t, rb, prb, ws, {==})

# Rows of the serialized gathered-QSA sub-tile that starts at row `off` of a tile of `t` rows cut
# into sub-tiles of at most `sub` rows: `sub`, or the rows left when fewer remain. The sub-tiles
# start at row 0 and each next one starts where the last ended, until row `t`.
def q4_qsa_gather_span(+t: Nat, +sub: Nat, +off: Nat) -> Nat:
  Nat.min(sub, Nat.sub(t, off))

# promise: a gathered-QSA sub-tile span never carries more rows than the planned sub-tile width.
# harm: a wider span needs more gathered-QSA workspace than the sub-tile plan sized.
# catches: q4_qsa_gather_span returning the rows left (t - off) without the sub-tile cap
law q4_qsa_gather_span_le_sub:
  for +t: Nat
  for +s: Nat
  for +off: Nat
  {Nat.is_le(q4_qsa_gather_span(t, s, off), s) == True{} : Bool}

def q4_qsa_gather_span_le_sub(t, s, off):
  L.nat_min_le_l(s, Nat.sub(t, off))

# promise: a gathered-QSA sub-tile span that starts inside the tile ends inside the tile.
# harm: a span past the tile's last row splits qb, qi and qg past their end and writes core past its rows.
# catches: q4_qsa_gather_span returning the sub-tile width without the clamp to the rows left
law q4_qsa_gather_span_in_tile:
  for +t: Nat
  for +s: Nat
  for +off: Nat
  {Bool.or(Bool.not(Nat.is_le(off, t)), Nat.is_le(Nat.add(off, q4_qsa_gather_span(t, s, off)), t)) == True{} : Bool}

def q4_qsa_gather_span_in_tile(t, s, off):
  match t off:
    case 0n 0n:
      L.nat_min_le_r(s, 0n)
    case 0n 1n+op:
      {==}
    case 1n+tp 0n:
      L.nat_min_le_r(s, 1n+tp)
    case 1n+tp 1n+op:
      q4_qsa_gather_span_in_tile(tp, s, op)

# promise: while rows of the tile are left, the next gathered-QSA sub-tile span takes at least one row, so the split ends.
# harm: a zero-row span loops forever building the graph or emits zero-size tensors.
# catches: q4_qsa_gather_span off by one in the rows left (t - off - 1)
law q4_qsa_gather_span_progress:
  for +t: Nat
  for +sp: Nat
  for +off: Nat
  {Bool.or(Bool.not(Nat.is_lt(off, t)), Nat.is_gt(q4_qsa_gather_span(t, 1n+sp, off), 0n)) == True{} : Bool}

def q4_qsa_gather_span_progress(t, sp, off):
  match t off:
    case 0n 0n:
      {==}
    case 0n 1n+op:
      {==}
    case 1n+tp 0n:
      {==}
    case 1n+tp 1n+op:
      q4_qsa_gather_span_progress(tp, sp, op)

# ---------------------------------------------------------------------------------------------
# Gathered-QSA sub-tile query layouts. A sub-tile span of `w` rows starting at row `off` of a
# `t`-row tile takes its queries from three tensors, whose dim-1 orders are fixed by the kernels:
# - `qb {dh, gq*t, nkv}` (attn_prep, read by qsa_gather) is head-outer: row `h*t + r` holds query
#   head `h` of tile row `r`. The shell views it as `{dh, t, gq, nkv}`, splits the `t` axis into
#   `{dh, w, gq, nkv}` parts and views each as `{dh, gq*w, nkv}`, so sub-tile row `h*w + r'`
#   is parent row `h*t + off + r'` (both are `q4_qsa_qb_row`, the sub-tile's with `off = 0n`).
# - `qi {id, inh*t}` (qsa_prep, read through the indexer GEMM and qsa_score) is row-outer:
#   column `inh*r + i` holds indexer head `i` of tile row `r`; `qg {qg_dim, t}` is row-outer
#   with one column per row. A span is the contiguous columns `[n*off, n*(off+w))`, split on
#   dim 1 with part widths `q4_qsa_span_cols(n, w)`.
# ---------------------------------------------------------------------------------------------

# Dim-1 row of query head `h`, tile row `off + r`, in a head-outer query block of `t` rows per head.
def q4_qsa_qb_row(+t: Nat, +off: Nat, +h: Nat, +r: Nat) -> Nat:
  Nat.add(Nat.mul(h, t), Nat.add(off, r))

# Dim-1 rows of a head-outer query block of `gq` heads by `t` rows per head.
def q4_qsa_qb_rows(+gq: Nat, +t: Nat) -> Nat:
  Nat.mul(gq, t)

# Rows of the 4-D view `{dh, inner, outer, nkv}` the shell gives a head-outer query block of `gq`
# heads by `t` rows per head, so a sub-tile span is a split of the `inner` axis (axis 1): the
# `inner` extent (tile rows) and the `outer` extent (query heads).
def q4_qsa_qb_view_inner(+gq: Nat, +t: Nat) -> Nat:
  t

def q4_qsa_qb_view_outer(+gq: Nat, +t: Nat) -> Nat:
  gq

# Reference: Synapse's dense layout (dim 0 fastest) puts index `a` of an axis of extent
# `d_inner` and index `b` of the next axis at merged index `a + d_inner*b`, which is the row a
# reshape of `{.., d_inner, d_outer, ..}` to `{.., d_inner*d_outer, ..}` reads.
def q4_dense_row(+d_inner: Nat, +a: Nat, +b: Nat) -> Nat:
  Nat.add(a, Nat.mul(d_inner, b))

# Dim-1 columns of `w` rows of a row-outer tensor holding `n` columns per row; the span starting
# at row `off` starts at column `q4_qsa_span_cols(n, off)`.
def q4_qsa_span_cols(+n: Nat, +w: Nat) -> Nat:
  Nat.mul(w, n)

# promise: every query head and row of a head-outer query block lands on a row inside the block.
# harm: a sub-tile query row past the block reads another layer's data or past the qb tensor.
# catches: q4_qsa_qb_row with head and row swapped (row-outer (off + r)*t + h instead of head-outer h*t + off + r)
law q4_qsa_qb_row_in_block:
  for +gq: Nat
  for +t: Nat
  for +off: Nat
  for +h: Nat
  for +r: Nat
  for hh: {Nat.is_lt(h, gq) == True{} : Bool}
  for hr: {Nat.is_lt(Nat.add(off, r), t) == True{} : Bool}
  {Nat.is_lt(q4_qsa_qb_row(t, off, h, r), q4_qsa_qb_rows(gq, t)) == True{} : Bool}

def q4_qsa_qb_row_in_block(gq, t, off, h, r, hh, hr):
  match t:
    case 0n:
      G.g_nat_lt_zero_absurd({Nat.is_lt(q4_qsa_qb_row(0n, off, h, r), q4_qsa_qb_rows(gq, 0n)) == True{} : Bool}, Nat.add(off, r), hr)
    case 1n+tp:
      L.nat_split_lt(h, Nat.add(off, r), gq, tp, hh, hr)

# promise: a head-outer query block row is read back as the query head it was written for.
# harm: a sub-tile would attend with another head's query, silently changing every token after it.
# catches: q4_qsa_qb_row dropping the head term (off + r only)
law q4_qsa_qb_row_head:
  for +tp: Nat
  for +off: Nat
  for +h: Nat
  for +r: Nat
  for hr: {Nat.is_lt(Nat.add(off, r), 1n+tp) == True{} : Bool}
  {Nat.div(q4_qsa_qb_row(1n+tp, off, h, r), 1n+tp) == h : Nat}

def q4_qsa_qb_row_head(tp, off, h, r, hr):
  L.nat_div_split(h, Nat.add(off, r), tp, hr)

# promise: a head-outer query block row is read back as the tile row it was written for.
# harm: a sub-tile would attend with another token's query, silently changing the output.
# catches: q4_qsa_qb_row dropping the span offset off (every sub-tile reads span 0's rows)
law q4_qsa_qb_row_in_head:
  for +tp: Nat
  for +off: Nat
  for +h: Nat
  for +r: Nat
  for hr: {Nat.is_lt(Nat.add(off, r), 1n+tp) == True{} : Bool}
  {Nat.mod(q4_qsa_qb_row(1n+tp, off, h, r), 1n+tp) == Nat.add(off, r) : Nat}

def q4_qsa_qb_row_in_head(tp, off, h, r, hr):
  L.nat_mod_split(h, Nat.add(off, r), tp, hr)

# promise: every row of a head-outer query block is the row of some query head and tile row.
# harm: a block row no head and row maps to is a sub-tile query never copied from its parent.
# catches: q4_qsa_qb_row with head and row swapped (r*t + h)
law q4_qsa_qb_row_onto:
  for +tp: Nat
  for +j: Nat
  {q4_qsa_qb_row(1n+tp, 0n, Nat.div(j, 1n+tp), Nat.mod(j, 1n+tp)) == j : Nat}

def q4_qsa_qb_row_onto(tp, j):
  L.nat_div_mod_r(j, tp)

# promise: every row of a head-outer query block belongs to one of its query heads.
# harm: rows past the last head make the sub-tile block larger than its parent's share, so the view reshape mismatches.
# catches: q4_qsa_qb_rows counting one head too many (Nat.mul(Nat.add(gq, 1n), t))
law q4_qsa_qb_rows_tight:
  for +gq: Nat
  for +tp: Nat
  for +j: Nat
  for hj: {Nat.is_lt(j, q4_qsa_qb_rows(gq, 1n+tp)) == True{} : Bool}
  {Nat.is_lt(Nat.div(j, 1n+tp), gq) == True{} : Bool}

def q4_qsa_qb_rows_tight(gq, tp, j, hj):
  L.nat_div_lt_of_lt_mul(j, gq, tp, hj)

# promise: the columns before a row-outer span plus its own columns end exactly where the next span starts.
# harm: a gap or overlap between split parts hands a sub-tile another row's indexer queries or gate.
# catches: q4_qsa_span_cols with a one-column pad per span (Nat.add(Nat.mul(w, n), 1n))
law q4_qsa_span_cols_contiguous:
  for +n: Nat
  for +off: Nat
  for +w: Nat
  {Nat.add(q4_qsa_span_cols(n, off), q4_qsa_span_cols(n, w)) == q4_qsa_span_cols(n, Nat.add(off, w)) : Nat}

def q4_qsa_span_cols_contiguous(n, off, w):
  Equal.sym(Nat, Nat.mul(Nat.add(off, w), n), Nat.add(Nat.mul(off, n), Nat.mul(w, n)), L.nat_mul_add_dist_r(off, w, n))

# promise: a row-outer span that ends inside the tile ends inside the tile's columns.
# harm: a split part past the parent's columns reads past qi or qg.
# catches: q4_qsa_span_cols counting one row too many (Nat.mul(Nat.add(w, 1n), n))
law q4_qsa_span_cols_in_tile:
  for +n: Nat
  for +t: Nat
  for +off: Nat
  for +w: Nat
  for hs: {Nat.is_le(Nat.add(off, w), t) == True{} : Bool}
  {Nat.is_le(Nat.add(q4_qsa_span_cols(n, off), q4_qsa_span_cols(n, w)), q4_qsa_span_cols(n, t)) == True{} : Bool}

def q4_qsa_span_cols_in_tile(n, t, off, w, hs):
  %L.nat_mul_add_dist_r(off, w, n) : {Nat.is_le(_, Nat.mul(t, n)) == True{} : Bool}
  L.nat_mul_le_mono_r(Nat.add(off, w), t, n, hs)

# promise: one row of a row-outer tensor is exactly its per-row columns.
# harm: a part width that is not n columns per row splits qi across indexer heads of different rows.
# catches: q4_qsa_span_cols returning w (one column per row, the indexer heads dropped)
law q4_qsa_span_cols_row:
  for +n: Nat
  {q4_qsa_span_cols(n, 1n) == n : Nat}

def q4_qsa_span_cols_row(n):
  L.nat_add_zero_r(n)

# promise: the parent query view's (tile row, head) element is the head-outer qb row of that head and tile row.
# harm: a view with its axes swapped splits qb across heads instead of tile rows, so a sub-tile attends with other tokens' queries.
# catches: q4_qsa_qb_view_inner and q4_qsa_qb_view_outer returning swapped extents (gq as the inner extent, t as the outer)
law q4_qsa_qb_view_row:
  for +gq: Nat
  for +t: Nat
  for +off: Nat
  for +h: Nat
  for +r: Nat
  {q4_dense_row(q4_qsa_qb_view_inner(gq, t), Nat.add(off, r), h) == q4_qsa_qb_row(t, off, h, r) : Nat}

def q4_qsa_qb_view_row(gq, t, off, h, r):
  %L.nat_mul_comm(t, h) : {Nat.add(Nat.add(off, r), Nat.mul(t, h)) == Nat.add(_, Nat.add(off, r)) : Nat}
  L.nat_add_comm(Nat.add(off, r), Nat.mul(t, h))

# promise: a sub-tile span's query part, viewed back as a head-outer block of its own rows, holds each head and span row at the row the sub-tile kernels read.
# harm: a part whose merged rows are not head-outer over the span hands qsa_gather another head's or row's query.
# catches: q4_qsa_qb_view_inner returning the whole block's rows (Nat.mul(gq, t): a contiguous dim-1 split of the 3-D qb)
law q4_qsa_qb_view_part_row:
  for +gq: Nat
  for +w: Nat
  for +h: Nat
  for +r: Nat
  {q4_dense_row(q4_qsa_qb_view_inner(gq, w), r, h) == q4_qsa_qb_row(w, 0n, h, r) : Nat}

def q4_qsa_qb_view_part_row(gq, w, h, r):
  %L.nat_mul_comm(w, h) : {Nat.add(r, Nat.mul(w, h)) == Nat.add(_, r) : Nat}
  L.nat_add_comm(r, Nat.mul(w, h))

# promise: the 4-D query view holds exactly the rows of the head-outer block it reshapes.
# harm: a view with more or fewer rows than the block is a reshape Synapse refuses or one that reads past qb.
# catches: q4_qsa_qb_view_outer returning t (the query heads dropped from the view)
law q4_qsa_qb_view_size:
  for +gq: Nat
  for +t: Nat
  {Nat.mul(q4_qsa_qb_view_inner(gq, t), q4_qsa_qb_view_outer(gq, t)) == q4_qsa_qb_rows(gq, t) : Nat}

def q4_qsa_qb_view_size(gq, t):
  L.nat_mul_comm(t, gq)

# ---------------------------------------------------------------------------------------------
# Gathered-QSA sub-tile cursor offset. Row `r` of a pass with cursor offset `coff` sits at KV
# position `cursor + coff + r`, and the kernels read `coff` as an `i32`. The shell encodes it as
# the Nat `enc = coff + 2^31` (so `i32::MIN` is `0n` and `i32::MAX` is `lim = 2^32 - 1`) and
# decodes the result the same way; the bias cancels in every position, so positions compare
# directly in the encoding.
# ---------------------------------------------------------------------------------------------

# Encoded cursor offset of the sub-tile span starting `off` rows into its pass.
def q4_qsa_sub_coff(+enc: Nat, +off: Nat) -> Nat:
  Nat.add(enc, off)

# Whether the span's encoded cursor offset stays at or below `lim` (the encoded `i32::MAX`),
# written so that it cannot overflow.
def q4_qsa_coff_fits(+enc: Nat, +off: Nat, +lim: Nat) -> Bool:
  Bool.and(Nat.is_le(enc, lim), Nat.is_le(off, Nat.sub(lim, enc)))

# promise: every row of a gathered-QSA sub-tile reads and writes the KV position its row has in the whole pass.
# harm: a shifted sub-tile selects, gathers and masks another token's KV window, silently changing the output.
# catches: q4_qsa_sub_coff dropping the span offset (returning enc: every sub-tile at the pass's first rows)
law q4_qsa_sub_coff_keeps_position:
  for +enc: Nat
  for +off: Nat
  for +r: Nat
  {Nat.add(q4_qsa_sub_coff(enc, off), r) == Nat.add(enc, Nat.add(off, r)) : Nat}

def q4_qsa_sub_coff_keeps_position(enc, off, r):
  L.nat_add_assoc(enc, off, r)

# promise: an accepted sub-tile cursor offset stays inside the kernel's i32 range.
# harm: an offset past i32::MAX wraps in the kernel to a negative position and reads before the cache.
# catches: q4_qsa_coff_fits checking only the span offset against the limit (Nat.is_le(off, lim))
law q4_qsa_coff_fits_in_range:
  for +enc: Nat
  for +off: Nat
  for +lim: Nat
  for ok: {q4_qsa_coff_fits(enc, off, lim) == True{} : Bool}
  {Nat.is_le(q4_qsa_sub_coff(enc, off), lim) == True{} : Bool}

def q4_qsa_coff_fits_in_range(enc, off, lim, ok):
  match enc lim:
    case 0n 0n:
      ok
    case 0n 1n+lp:
      ok
    case 1n+ep 0n:
      L.bool_absurd({Nat.is_le(q4_qsa_sub_coff(1n+ep, off), 0n) == True{} : Bool}, ok)
    case 1n+ep 1n+lp:
      q4_qsa_coff_fits_in_range(ep, off, lp, ok)

# promise: a sub-tile cursor offset inside the kernel's i32 range is never refused.
# harm: refusing a valid offset fails the prefill graph build for a prompt the engine can serve.
# catches: q4_qsa_coff_fits off by one at the limit (Nat.is_lt(off, Nat.sub(lim, enc)))
law q4_qsa_coff_in_range_fits:
  for +enc: Nat
  for +off: Nat
  for +lim: Nat
  for hin: {Nat.is_le(q4_qsa_sub_coff(enc, off), lim) == True{} : Bool}
  {q4_qsa_coff_fits(enc, off, lim) == True{} : Bool}

def q4_qsa_coff_in_range_fits(enc, off, lim, hin):
  match enc lim:
    case 0n 0n:
      hin
    case 0n 1n+lp:
      hin
    case 1n+ep 0n:
      L.bool_absurd({q4_qsa_coff_fits(1n+ep, off, 0n) == True{} : Bool}, hin)
    case 1n+ep 1n+lp:
      q4_qsa_coff_in_range_fits(ep, off, lp, hin)
