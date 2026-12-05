# Slice — Verified Gemma 4 Parallel Lanes & Multi-Request Accounting
# Formally specifies and proves the safety and memory invariants for batched Gemma 4 lanes
# (`--parallel N` across E2B, E4B, 12B, 31B in BF16 and FP8):
#
# - RMS normalization mode (`g4l_norm_allowed`): multi-lane execution (`lanes > 1`) requires a
#   batch-invariant norm (e.g. `G4NormMode::Row`) because vendor `rms_norm_fwd_bf16` shifts
#   `1 / rms` by 1-2 ULPs when the batch column count changes; FP8 weight execution requires an
#   FP8-safe norm; single-lane BF16 permits any supported norm mode (`Row`, `Tile`, or `Vendor`).
# - KV-sharing resolution & binding (`g4l_kv_source`, `g4l_kv_source_valid`): unshared layers
#   (`layer < first_shared`) resolve to and bind only themselves; shared layers bind a same-kind
#   unshared donor below `first_shared` (when `first_shared > 0`).
#   every one of the `lanes` lanes gets its own copy of `target_bytes + dflash_bytes`.
# - Sliding-window ring bounds (`g4l_ring_ok`): two-sided bounds ensuring `ring` holds at least
#   `window + max(max_rows, 1) - 1` (plain/DFlash) or `window + max(max_rows, 1)` (Assistant) and
#   at most the kernel's `max_ring`.
# - Per-lane & total HBM accounting (`g4l_layer_kv_bytes`, `g4l_lane_bytes`,
#   `g4l_total_plan_bytes`, `g4l_arena_cache_bytes`, `g4l_lane_act_bytes`, `g4l_per_lane_act_bytes`,
#   `g4l_shared_plan_bytes`, `g4l_total_act_arena_bytes`): KV-shared layers allocate 0 KV/ring bytes
#   per lane, per-lane bytes equal unshared KV + unshared rings + DFlash per-lane state + per-lane
#   I/O & spec state, total activation and cache arenas conserve the exact multi-lane plan total.
# - Exclusive job admission (`g4l_job_exclusive`): requests carrying images or audio run
#   exclusively on engines sharing media buffers across lanes.
# - Lane admission rule (`g4l_lanes_allowed`): calibration loads with shared state and unsupported
#   drafters refuse multi-lane serving; K=0, Assistant, and DFlash admit lanes.
# - Batched speculative context & RoPE bounds (`g4l_spec_step_fits`): verifies `verify_rows > 0`,
#   `cursor + verify_rows <= max_ctx`, and `cursor + verify_rows < draft_rope_len`.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# Helper lemmas local to Gemma 4 lane proofs
# ============================================================================

def g4l_sub_gt_from_add_lt(+w: Nat, +d: Nat, +r: Nat, hw: {Nat.is_le(w, r) == True{} : Bool}, h: {Nat.is_lt(r, Nat.add(w, d)) == True{} : Bool}) -> {Nat.is_lt(Nat.sub(r, w), d) == True{} : Bool}:
  match w r:
    case 0n 0n:
      h
    case 0n 1n+rp:
      h
    case 1n+wp 0n:
      L.bool_absurd({Nat.is_lt(0n, d) == True{} : Bool}, hw)
    case 1n+wp 1n+rp:
      g4l_sub_gt_from_add_lt(wp, d, rp, hw, h)

# ============================================================================
# 1. Normalization Mode Admission
# ============================================================================

# Whether a candidate RMS normalization mode is permitted for `lanes` served lanes and `fp8`
# weights: multi-lane execution (`lanes > 1`) requires `batch_invariant == True{}` and FP8 weight
# execution requires `fp8_safe == True{}`, while single-lane BF16 allows any mode.
def g4l_norm_allowed(+lanes: Nat, fp8: Bool, batch_invariant: Bool, fp8_safe: Bool) -> Bool:
  Bool.and(Bool.or(Nat.is_le(lanes, 1n), batch_invariant), Bool.or(Bool.not(fp8), fp8_safe))

# promise: serving more than one lane refuses any norm mode that is not batch-invariant.
# harm: vendor RMS norm changes 1/rms by 1-2 ULPs across batch column counts, breaking token identity in lanes.
# catches: g4l_norm_allowed drops the Nat.is_le(lanes, 1n) or batch_invariant guard
law g4l_lanes_refuse_batch_variant_norm:
  for +lp: Nat
  for fp8: Bool
  for fs: Bool
  {g4l_norm_allowed(Nat.add(2n, lp), fp8, False{}, fs) == False{} : Bool}

def g4l_lanes_refuse_batch_variant_norm(lp, fp8, fs):
  match lp:
    case 0n: {==}
    case 1n+_: {==}

# promise: FP8 weight execution refuses any norm mode that is not FP8-safe.
# harm: single-lane or multi-lane FP8 runs suffer quantization divergence under non-FP8-safe norm modes.
# catches: g4l_norm_allowed drops the fp8_safe guard
law g4l_fp8_refuses_unsafe_norm:
  for +lanes: Nat
  for bi: Bool
  {g4l_norm_allowed(lanes, True{}, bi, False{}) == False{} : Bool}

def g4l_fp8_refuses_unsafe_norm(lanes, bi):
  G.g_bool_and_false_r(Bool.or(Nat.is_le(lanes, 1n), bi))

# promise: single-lane BF16 permits any norm mode regardless of batch-invariance or FP8-safety flags.
# harm: explicit single-lane BF16 overrides (e.g. tile or vendor) would be refused unnecessarily.
# catches: g4l_norm_allowed returns False{} unconditionally or requires batch_invariant for single-lane BF16
law g4l_single_bf16_allows_norm:
  for bi: Bool
  for fs: Bool
  {g4l_norm_allowed(1n, False{}, bi, fs) == True{} : Bool}

def g4l_single_bf16_allows_norm(bi, fs):
  {==}

# promise: for every positive lane count, a batch-invariant norm is accepted in BF16 regardless of fp8_safe and in FP8 whenever fp8_safe holds.
# harm: safe row normalization would be refused on valid positive-lane BF16 or FP8 loads, or multi-lane BF16 would needlessly require fp8_safe.
# catches: g4l_norm_allowed requires fp8_safe in BF16 or returns False{} unconditionally
law g4l_safe_norm_allowed:
  for +lp: Nat
  for fp8: Bool
  for fs: Bool
  {g4l_norm_allowed(Nat.add(1n, lp), fp8, True{}, Bool.or(fp8, fs)) == True{} : Bool}

def g4l_safe_norm_allowed(lp, fp8, fs):
  match fp8:
    case True{}:
      %Equal.sym(Bool, Bool.or(Nat.is_le(lp, 0n), True{}), True{}, G.g_bool_or_true_r(Nat.is_le(lp, 0n))) : {Bool.and(_, True{}) == True{} : Bool}
      {==}
    case False{}:
      %Equal.sym(Bool, Bool.or(Nat.is_le(lp, 0n), True{}), True{}, G.g_bool_or_true_r(Nat.is_le(lp, 0n))) : {Bool.and(_, True{}) == True{} : Bool}
      {==}

# promise: single-lane FP8 accepts any FP8-safe norm mode regardless of batch invariance.
# harm: a single-lane FP8-safe norm that is not batch-invariant would be needlessly refused when lanes == 1.
# catches: g4l_norm_allowed requires batch_invariant even when lanes == 1 and fp8 is True{}
law g4l_single_fp8_allows_safe_norm:
  for bi: Bool
  {g4l_norm_allowed(1n, True{}, bi, True{}) == True{} : Bool}

def g4l_single_fp8_allows_safe_norm(bi):
  {==}

# ============================================================================
# 2. KV-Sharing Layer Resolution & Binding
# ============================================================================

# Which layer holds the KV buffers read by `layer`: unshared layers (`layer < first_shared`)
# use their own index `layer`; shared layers delegate to `shared_src`.
def g4l_kv_source(+layer: Nat, +first_shared: Nat, +shared_src: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_lt(layer, first_shared), layer, shared_src)

# promise: every unshared layer below first_shared resolves to its own layer index.
# harm: an unshared layer aliases another layer's KV cache during graph wiring or byte accounting.
# catches: g4l_kv_source returns shared_src for unshared layers
law g4l_unshared_source_is_self:
  for +layer: Nat
  for +rest: Nat
  for +ss: Nat
  {g4l_kv_source(layer, Nat.add(Nat.add(layer, 1n), rest), ss) == layer : Nat}

def g4l_unshared_source_is_self(layer, rest, ss):
  %Equal.sym(Nat, Nat.add(Nat.add(layer, 1n), rest), Nat.add(layer, 1n+rest), L.nat_add_assoc(layer, 1n, rest)) : {Bool.pick(Nat, Nat.is_lt(layer, _), layer, ss) == layer : Nat}
  %Equal.sym(Bool, Nat.is_lt(layer, Nat.add(layer, 1n+rest)), True{}, G.g_nat_lt_add_succ(layer, rest)) : {Bool.pick(Nat, _, layer, ss) == layer : Nat}
  {==}

# promise: every KV-shared layer at or past first_shared resolves to its designated donor layer.
# harm: a shared layer reads unallocated self buffers instead of its donor layer's KV cache.
# catches: g4l_kv_source returns layer unconditionally instead of shared_src for shared layers
law g4l_shared_source_uses_donor:
  for +fs: Nat
  for +ld: Nat
  for +ss: Nat
  {g4l_kv_source(Nat.add(fs, ld), fs, ss) == ss : Nat}

def g4l_shared_source_uses_donor(fs, ld, ss):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, ld), fs), False{}, G.g_nat_lt_add_r_false(fs, ld)) : {Bool.pick(Nat, _, Nat.add(fs, ld), ss) == ss : Nat}
  {==}

# Whether layer `layer` may bind KV buffer source `src` given `first_shared` and `same_kind`:
# both layers must have matching attention kind (`same_kind`), unshared layers (`layer < first_shared`)
# bind only themselves, and shared layers (`layer >= first_shared`) bind an unshared source (`src < first_shared`).
def g4l_kv_source_valid(+layer: Nat, +first_shared: Nat, +src: Nat, same_kind: Bool) -> Bool:
  Bool.and(
    same_kind,
    Bool.pick(
      Bool,
      Nat.is_lt(layer, first_shared),
      Nat.is_eq(src, layer),
      Nat.is_lt(src, first_shared)
    )
  )

# promise: a layer at or past first_shared never binds a source at or past first_shared (no shared-to-shared chaining).
# harm: a shared layer binds an unallocated or another shared layer's KV slot, corrupting attention keys/values.
# catches: g4l_kv_source_valid returns True{} when layer >= first_shared without checking src < first_shared
law g4l_shared_binds_unshared_only:
  for +fs: Nat
  for +ld: Nat
  for +sd: Nat
  for sk: Bool
  {g4l_kv_source_valid(Nat.add(fs, ld), fs, Nat.add(fs, sd), sk) == False{} : Bool}

def g4l_shared_binds_unshared_only(fs, ld, sd, sk):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, ld), fs), False{}, G.g_nat_lt_add_r_false(fs, ld)) : {Bool.and(sk, Bool.pick(Bool, _, Nat.is_eq(Nat.add(fs, sd), Nat.add(fs, ld)), Nat.is_lt(Nat.add(fs, sd), fs))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, sd), fs), False{}, G.g_nat_lt_add_r_false(fs, sd)) : {Bool.and(sk, _) == False{} : Bool}
  G.g_bool_and_false_r(sk)

# promise: binding a KV source of a mismatched attention kind is always refused.
# harm: a global layer binds a sliding ring or vice versa, reading wrong head dimensions and layouts.
# catches: g4l_kv_source_valid ignores same_kind
law g4l_kv_source_requires_same_kind:
  for +layer: Nat
  for +fs: Nat
  for +src: Nat
  {g4l_kv_source_valid(layer, fs, src, False{}) == False{} : Bool}

def g4l_kv_source_requires_same_kind(layer, fs, src):
  {==}

# promise: every unshared layer below first_shared binds its own KV buffer when attention kinds match.
# harm: an unshared layer reads or overwrites another layer's cache instead of its own.
# catches: g4l_kv_source_valid checks Nat.is_eq(src, 0n) instead of Nat.is_eq(src, layer) for unshared layers
law g4l_unshared_binds_self:
  for +layer: Nat
  for +rest: Nat
  {g4l_kv_source_valid(layer, Nat.add(Nat.add(layer, 1n), rest), layer, True{}) == True{} : Bool}

def g4l_unshared_binds_self(layer, rest):
  %Equal.sym(Nat, Nat.add(Nat.add(layer, 1n), rest), Nat.add(layer, 1n+rest), L.nat_add_assoc(layer, 1n, rest)) : {Bool.pick(Bool, Nat.is_lt(layer, _), Nat.is_eq(layer, layer), Nat.is_lt(layer, Nat.add(Nat.add(layer, 1n), rest))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(layer, Nat.add(layer, 1n+rest)), True{}, G.g_nat_lt_add_succ(layer, rest)) : {Bool.pick(Bool, _, Nat.is_eq(layer, layer), Nat.is_lt(layer, Nat.add(Nat.add(layer, 1n), rest))) == True{} : Bool}
  G.g_nat_eq_refl(layer)

def g4l_ne_refl_false(+src: Nat, +layer: Nat, b: Bool, hb: {Nat.is_eq(src, layer) == b : Bool}) -> {Bool.and(Nat.is_ne(src, layer), b) == False{} : Bool}:
  match b:
    case False{}:
      G.g_bool_and_false_r(Nat.is_ne(src, layer))
    case True{}:
      %Equal.sym(Nat, src, layer, G.g_nat_eq_of_is_eq(src, layer, hb)) : {Bool.and(Nat.is_ne(_, layer), True{}) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_eq(layer, layer), True{}, G.g_nat_eq_refl(layer)) : {Bool.and(Bool.not(_), True{}) == False{} : Bool}
      {==}

def g4l_unshared_other_src.go(+layer: Nat, +rest: Nat, +src: Nat, sk: Bool) -> {Bool.and(Nat.is_ne(src, layer), Bool.and(sk, Nat.is_eq(src, layer))) == False{} : Bool}:
  match sk:
    case False{}:
      %Equal.sym(Bool, Bool.and(False{}, Nat.is_eq(src, layer)), False{}, {==}) : {Bool.and(Nat.is_ne(src, layer), _) == False{} : Bool}
      G.g_bool_and_false_r(Nat.is_ne(src, layer))
    case True{}:
      g4l_ne_refl_false(src, layer, Nat.is_eq(src, layer), {==})

# promise: an unshared layer never binds a different layer's KV buffer.
# harm: an unshared layer aliases another layer's cache even when both are below first_shared.
# catches: g4l_kv_source_valid accepts any src < first_shared for unshared layers without checking src == layer
law g4l_unshared_refuses_other_src:
  for +layer: Nat
  for +rest: Nat
  for +src: Nat
  for sk: Bool
  {Bool.and(Nat.is_ne(src, layer), g4l_kv_source_valid(layer, Nat.add(Nat.add(layer, 1n), rest), src, sk)) == False{} : Bool}

def g4l_unshared_refuses_other_src(layer, rest, src, sk):
  %Equal.sym(Nat, Nat.add(Nat.add(layer, 1n), rest), Nat.add(layer, 1n+rest), L.nat_add_assoc(layer, 1n, rest)) : {Bool.and(Nat.is_ne(src, layer), Bool.and(sk, Bool.pick(Bool, Nat.is_lt(layer, _), Nat.is_eq(src, layer), Nat.is_lt(src, Nat.add(Nat.add(layer, 1n), rest))))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(layer, Nat.add(layer, 1n+rest)), True{}, G.g_nat_lt_add_succ(layer, rest)) : {Bool.and(Nat.is_ne(src, layer), Bool.and(sk, Bool.pick(Bool, _, Nat.is_eq(src, layer), Nat.is_lt(src, Nat.add(Nat.add(layer, 1n), rest))))) == False{} : Bool}
  g4l_unshared_other_src.go(layer, rest, src, sk)

# promise: every KV-shared layer at or past first_shared accepts a same-kind unshared donor below first_shared.
# harm: refusing valid shared donors would reject every KV-sharing Gemma 4 model (E2B, E4B, 12B, 31B).
# catches: g4l_kv_source_valid returns False{} for all shared layers
law g4l_shared_accepts_unshared_donor:
  for +src: Nat
  for +sd: Nat
  for +ld: Nat
  {g4l_kv_source_valid(Nat.add(Nat.add(src, 1n+sd), ld), Nat.add(src, 1n+sd), src, True{}) == True{} : Bool}

def g4l_shared_accepts_unshared_donor(src, sd, ld):
  +fs = Nat.add(src, 1n+sd)
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, ld), fs), False{}, G.g_nat_lt_add_r_false(fs, ld)) : {Bool.pick(Bool, _, Nat.is_eq(src, Nat.add(fs, ld)), Nat.is_lt(src, fs)) == True{} : Bool}
  G.g_nat_lt_add_succ(src, sd)

# ============================================================================
# 3. Sliding-Window Ring Bounds
# ============================================================================

# Whether a sliding-attention ring of `ring` slots satisfies both lower and upper bounds:
# - plain/DFlash: `ring >= window + max(max_rows, 1) - 1`
# - Assistant:    `ring >= window + max(max_rows, 1)` (covers `window + 1` keys + `max_rows - 1` lookahead = `window + max_rows` inclusive slots)
# - kernel limit: `ring <= max_ring`
# Written overflow-free (subtraction against `ring - window` rather than `Nat.add` on inputs).
def g4l_ring_ok(+ring: Nat, +window: Nat, +max_rows: Nat, is_assist: Bool, +max_ring: Nat) -> Bool:
  match is_assist:
    case True{}:
      Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring))
    case False{}:
      Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring))

def g4l_max_zero_r(+r: Nat) -> {Nat.max(r, 0n) == r : Nat}:
  match r:
    case 0n: {==}
    case 1n+_: {==}

def g4l_max_zero_one(+r: Nat) -> {Nat.max(r, 1n) == Bool.pick(Nat, Nat.is_eq(r, 0n), 1n, r) : Nat}:
  match r:
    case 0n: {==}
    case 1n+rp:
      %Equal.sym(Nat, Nat.max(rp, 0n), rp, g4l_max_zero_r(rp)) : {1n+_ == 1n+rp : Nat}
      {==}

def g4l_sub1_le_max1(+r: Nat) -> {Nat.is_le(Nat.sub(r, 1n), Nat.max(r, 1n)) == True{} : Bool}:
  match r:
    case 0n: {==}
    case 1n+rp:
      %Equal.sym(Nat, Nat.sub(1n+rp, 1n), rp, L.nat_sub_zero_r(rp)) : {Nat.is_le(_, Nat.max(1n+rp, 1n)) == True{} : Bool}
      %Equal.sym(Nat, Nat.max(rp, 0n), rp, g4l_max_zero_r(rp)) : {Nat.is_le(rp, 1n+_) == True{} : Bool}
      L.nat_le_succ_r(rp, rp, L.nat_le_refl(rp))

def g4l_ring_too_small_plain.zero_not_le(
  +ring: Nat,
  +window: Nat,
  h_lt: {Nat.is_lt(ring, Nat.add(window, 0n)) == True{} : Bool}
) -> {Nat.is_le(window, ring) == False{} : Bool}:
  L.nat_lt_le_false(ring, window, L.nat_lt_subst_r(ring, Nat.add(window, 0n), window, L.nat_add_zero_r(window), h_lt))

def g4l_ring_too_small_plain.zero(
  +ring: Nat,
  +window: Nat,
  is_assist: Bool,
  +max_ring: Nat,
  h_lt: {Nat.is_lt(ring, Nat.add(window, 0n)) == True{} : Bool}
) -> {g4l_ring_ok(ring, window, 0n, is_assist, max_ring) == False{} : Bool}:
  match is_assist:
    case True{}:
      %Equal.sym(Bool, Nat.is_le(window, ring), False{}, g4l_ring_too_small_plain.zero_not_le(ring, window, h_lt)) : {Bool.and(Bool.and(_, Nat.is_le(1n, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
      {==}
    case False{}:
      %Equal.sym(Bool, Nat.is_le(window, ring), False{}, g4l_ring_too_small_plain.zero_not_le(ring, window, h_lt)) : {Bool.and(Bool.and(_, Nat.is_le(0n, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
      {==}

def g4l_ring_too_small_plain.dec(
  +ring: Nat,
  +window: Nat,
  +rp: Nat,
  is_assist: Bool,
  +max_ring: Nat,
  hw: {Nat.is_le(window, ring) == True{} : Bool},
  h_lt: {Nat.is_lt(ring, Nat.add(window, rp)) == True{} : Bool}
) -> {g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring) == False{} : Bool}:
  match is_assist:
    case False{}:
      +h_sub_lt = g4l_sub_gt_from_add_lt(window, rp, ring, hw, h_lt)
      %Equal.sym(Nat, Nat.sub(rp, 0n), rp, L.nat_sub_zero_r(rp)) : {Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(_, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_le(rp, Nat.sub(ring, window)), False{}, L.nat_lt_le_false(Nat.sub(ring, window), rp, h_sub_lt)) : {Bool.and(Bool.and(Nat.is_le(window, ring), _), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Nat.is_le(window, ring), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(window, ring))) : {Bool.and(_, Nat.is_le(ring, max_ring)) == False{} : Bool}
      {==}
    case True{}:
      +h_sub_lt = g4l_sub_gt_from_add_lt(window, rp, ring, hw, h_lt)
      +h_succ_lt = L.nat_lt_trans(Nat.sub(ring, window), rp, 1n+rp, h_sub_lt, L.nat_lt_succ_self(rp))
      %Equal.sym(Nat, Nat.max(rp, 0n), rp, g4l_max_zero_r(rp)) : {Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(1n+_, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_le(1n+rp, Nat.sub(ring, window)), False{}, L.nat_lt_le_false(Nat.sub(ring, window), 1n+rp, h_succ_lt)) : {Bool.and(Bool.and(Nat.is_le(window, ring), _), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Nat.is_le(window, ring), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(window, ring))) : {Bool.and(_, Nat.is_le(ring, max_ring)) == False{} : Bool}
      {==}

def g4l_add_sub_pred_eq(+w: Nat, +rp: Nat) -> {Nat.add(w, Nat.sub(rp, 0n)) == Nat.add(w, rp) : Nat}:
  %Equal.sym(Nat, Nat.sub(rp, 0n), rp, L.nat_sub_zero_r(rp)) : {Nat.add(w, _) == Nat.add(w, rp) : Nat}
  {==}

def g4l_ring_too_small_plain.go(
  +ring: Nat,
  +window: Nat,
  +max_rows: Nat,
  blt: Bool,
  eblt: {blt == Nat.is_lt(ring, Nat.add(window, Nat.sub(max_rows, 1n))) : Bool},
  is_assist: Bool,
  +max_ring: Nat,
  bw: Bool,
  ebw: {bw == Nat.is_le(window, ring) : Bool}
) -> {Bool.and(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring), blt) == False{} : Bool}:
  match max_rows blt:
    case _ False{}:
      G.g_bool_and_false_r(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring))
    case 0n True{}:
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(ring, Nat.add(window, 0n)), eblt)
      %Equal.sym(Bool, g4l_ring_ok(ring, window, 0n, is_assist, max_ring), False{}, g4l_ring_too_small_plain.zero(ring, window, is_assist, max_ring, hlt)) : {Bool.and(_, True{}) == False{} : Bool}
      {==}
    case 1n+rp True{}:
      match is_assist bw:
        case True{} False{}:
          %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_le(Nat.max(1n+rp, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
          {==}
        case False{} False{}:
          %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_le(Nat.sub(1n+rp, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
          {==}
        case _ True{}:
          +hw = Equal.sym(Bool, True{}, Nat.is_le(window, ring), ebw)
          +hlt0 = Equal.sym(Bool, True{}, Nat.is_lt(ring, Nat.add(window, Nat.sub(1n+rp, 1n))), eblt)
          +hlt = L.nat_lt_subst_r(ring, Nat.add(window, Nat.sub(rp, 0n)), Nat.add(window, rp), g4l_add_sub_pred_eq(window, rp), hlt0)
          %Equal.sym(Bool, g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring), False{}, g4l_ring_too_small_plain.dec(ring, window, rp, is_assist, max_ring, hw, hlt)) : {Bool.and(_, True{}) == False{} : Bool}
          {==}

# promise: a sliding ring smaller than window + max(max_rows, 1) - 1 is refused across all row counts including zero.
# harm: unvalidated future or verify rows wrap and overwrite keys still inside the sliding window.
# catches: g4l_ring_ok ignores max_rows and only checks window <= ring
law g4l_ring_below_window_rows_refused:
  for +ring: Nat
  for +window: Nat
  for +max_rows: Nat
  for is_assist: Bool
  for +max_ring: Nat
  {Bool.and(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring), Nat.is_lt(ring, Nat.add(window, Nat.sub(max_rows, 1n)))) == False{} : Bool}

def g4l_ring_below_window_rows_refused(ring, window, max_rows, is_assist, max_ring):
  +mr = {max_rows : Nat}
  g4l_ring_too_small_plain.go(ring, window, mr, Nat.is_lt(ring, Nat.add(window, Nat.sub(mr, 1n))), {==}, is_assist, max_ring, Nat.is_le(window, ring), {==})

def g4l_ring_too_small_assist_step(
  +ring: Nat,
  +window: Nat,
  +max_rows: Nat,
  +max_ring: Nat,
  hw: {Nat.is_le(window, ring) == True{} : Bool},
  hlt: {Nat.is_lt(ring, Nat.add(window, Nat.max(max_rows, 1n))) == True{} : Bool}
) -> {g4l_ring_ok(ring, window, max_rows, True{}, max_ring) == False{} : Bool}:
  +req = Nat.max(max_rows, 1n)
  +h_sub = g4l_sub_gt_from_add_lt(window, req, ring, hw, hlt)
  +h_not_le = L.nat_lt_le_false(Nat.sub(ring, window), req, h_sub)
  %Equal.sym(Bool, Nat.is_le(req, Nat.sub(ring, window)), False{}, h_not_le) : {Bool.and(Bool.and(Nat.is_le(window, ring), _), Nat.is_le(ring, max_ring)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_le(window, ring), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(window, ring))) : {Bool.and(_, Nat.is_le(ring, max_ring)) == False{} : Bool}
  {==}

def g4l_ring_assist_small.go(
  +ring: Nat,
  +window: Nat,
  +max_rows: Nat,
  +max_ring: Nat,
  bw: Bool,
  ebw: {bw == Nat.is_le(window, ring) : Bool},
  blt: Bool,
  eblt: {blt == Nat.is_lt(ring, Nat.add(window, Nat.max(max_rows, 1n))) : Bool}
) -> {Bool.and(g4l_ring_ok(ring, window, max_rows, True{}, max_ring), blt) == False{} : Bool}:
  match bw blt:
    case _ False{}:
      G.g_bool_and_false_r(g4l_ring_ok(ring, window, max_rows, True{}, max_ring))
    case False{} True{}:
      %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
      {==}
    case True{} True{}:
      +hw = Equal.sym(Bool, True{}, Nat.is_le(window, ring), ebw)
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(ring, Nat.add(window, Nat.max(max_rows, 1n))), eblt)
      %Equal.sym(Bool, g4l_ring_ok(ring, window, max_rows, True{}, max_ring), False{}, g4l_ring_too_small_assist_step(ring, window, max_rows, max_ring, hw, hlt)) : {Bool.and(_, True{}) == False{} : Bool}
      {==}

# promise: with an Assistant drafter, a ring smaller than window + max(max_rows, 1) is refused across all row counts including zero.
# harm: Assistant drafter softmax over window + 1 validated keys reads rows overwritten during speculative verification.
# catches: g4l_ring_ok ignores is_assist and applies the plain window + max(max_rows, 1) - 1 bound to Assistant too
law g4l_ring_assist_below_bound_refused:
  for +ring: Nat
  for +window: Nat
  for +max_rows: Nat
  for +max_ring: Nat
  {Bool.and(g4l_ring_ok(ring, window, max_rows, True{}, max_ring), Nat.is_lt(ring, Nat.add(window, Nat.max(max_rows, 1n)))) == False{} : Bool}

def g4l_ring_assist_below_bound_refused(ring, window, max_rows, max_ring):
  +mr = {max_rows : Nat}
  g4l_ring_assist_small.go(ring, window, mr, max_ring, Nat.is_le(window, ring), {==}, Nat.is_lt(ring, Nat.add(window, Nat.max(mr, 1n))), {==})

def g4l_ring_over_max.go(
  +ring: Nat,
  +window: Nat,
  +max_rows: Nat,
  is_assist: Bool,
  +max_ring: Nat,
  b: Bool,
  eb: {b == Nat.is_lt(max_ring, ring) : Bool}
) -> {Bool.and(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring), b) == False{} : Bool}:
  match is_assist b:
    case _ False{}:
      G.g_bool_and_false_r(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring))
    case True{} True{}:
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(max_ring, ring), eb)
      +hfalse = L.nat_lt_le_false(max_ring, ring, hlt)
      %Equal.sym(Bool, Nat.is_le(ring, max_ring), False{}, hfalse) : {Bool.and(Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))), _), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))), False{}), False{}, G.g_bool_and_false_r(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))))) : {Bool.and(_, True{}) == False{} : Bool}
      {==}
    case False{} True{}:
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(max_ring, ring), eb)
      +hfalse = L.nat_lt_le_false(max_ring, ring, hlt)
      %Equal.sym(Bool, Nat.is_le(ring, max_ring), False{}, hfalse) : {Bool.and(Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))), _), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))), False{}), False{}, G.g_bool_and_false_r(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))))) : {Bool.and(_, True{}) == False{} : Bool}
      {==}

# promise: a sliding ring larger than the kernel cap max_ring is refused.
# harm: exceeding the softmax kernel's maximum ring triggers out-of-bounds kernel scratch reads or failure.
# catches: g4l_ring_ok drops the max_ring upper bound and only checks the lower bound
law g4l_ring_above_max_refused:
  for +ring: Nat
  for +window: Nat
  for +max_rows: Nat
  for is_assist: Bool
  for +max_ring: Nat
  {Bool.and(g4l_ring_ok(ring, window, max_rows, is_assist, max_ring), Nat.is_lt(max_ring, ring)) == False{} : Bool}

def g4l_ring_above_max_refused(ring, window, max_rows, is_assist, max_ring):
  g4l_ring_over_max.go(ring, window, max_rows, is_assist, max_ring, Nat.is_lt(max_ring, ring), {==})

def g4l_sub_add_exact(+w: Nat, +x: Nat) -> {Nat.sub(Nat.add(w, x), w) == x : Nat}:
  match w:
    case 0n:
      L.nat_sub_zero_r(x)
    case 1n+wp:
      g4l_sub_add_exact(wp, x)

# promise: any sliding ring at least the branch minimum (window + max_rows - 1 for plain/DFlash, window + max(max_rows, 1) for Assistant) and within max_ring is admitted.
# harm: overly strict ring bounds or using the Assistant minimum for plain/DFlash rejects valid tight sliding-window rings.
# catches: g4l_ring_ok uses the Assistant minimum (Nat.max(max_rows, 1n)) for both branches or returns False{} unconditionally
law g4l_ring_with_headroom_ok:
  for +window: Nat
  for +max_rows: Nat
  for +extra: Nat
  for +headroom: Nat
  for is_assist: Bool
  {g4l_ring_ok(
    Nat.add(Nat.add(window, Bool.pick(Nat, is_assist, Nat.max(max_rows, 1n), Nat.sub(max_rows, 1n))), extra),
    window,
    max_rows,
    is_assist,
    Nat.add(Nat.add(Nat.add(window, Bool.pick(Nat, is_assist, Nat.max(max_rows, 1n), Nat.sub(max_rows, 1n))), extra), headroom)
  ) == True{} : Bool}

def g4l_subst_le_l(+a: Nat, +b: Nat, +c: Nat, h: {a == b : Nat}, le: {Nat.is_le(a, c) == True{} : Bool}) -> {Nat.is_le(b, c) == True{} : Bool}:
  %h : {Nat.is_le(_, c) == True{} : Bool}
  le

def g4l_ring_with_headroom_ok.go(
  +window: Nat,
  +max_rows: Nat,
  +extra: Nat,
  +headroom: Nat,
  is_assist: Bool,
  +ring: Nat,
  +max_ring: Nat,
  +req: Nat,
  ering: {ring == Nat.add(Nat.add(window, req), extra) : Nat},
  emaxr: {max_ring == Nat.add(ring, headroom) : Nat},
  ereq: {req == Bool.pick(Nat, is_assist, Nat.max(max_rows, 1n), Nat.sub(max_rows, 1n)) : Nat},
  hw: {Nat.is_le(window, ring) == True{} : Bool},
  hcap: {Nat.is_le(ring, max_ring) == True{} : Bool},
  hreq: {Nat.is_le(req, Nat.sub(ring, window)) == True{} : Bool}
) -> {g4l_ring_ok(ring, window, max_rows, is_assist, max_ring) == True{} : Bool}:
  match is_assist:
    case True{}:
      +hreq_raw = g4l_subst_le_l(req, Nat.max(max_rows, 1n), Nat.sub(ring, window), ereq, hreq)
      +h1 = G.g_bool_and_tt(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window)), hw, hreq_raw)
      G.g_bool_and_tt(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.max(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring), h1, hcap)
    case False{}:
      +hreq_raw = g4l_subst_le_l(req, Nat.sub(max_rows, 1n), Nat.sub(ring, window), ereq, hreq)
      +h1 = G.g_bool_and_tt(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window)), hw, hreq_raw)
      G.g_bool_and_tt(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring), h1, hcap)

def g4l_sub_subst_l(+a: Nat, +b: Nat, +c: Nat, h: {a == b : Nat}) -> {Nat.sub(a, c) == Nat.sub(b, c) : Nat}:
  %Equal.sym(Nat, a, b, h) : {Nat.sub(_, c) == Nat.sub(b, c) : Nat}
  {==}

def g4l_add_subst_l(+a: Nat, +b: Nat, +c: Nat, h: {a == b : Nat}) -> {Nat.add(a, c) == Nat.add(b, c) : Nat}:
  %Equal.sym(Nat, a, b, h) : {Nat.add(_, c) == Nat.add(b, c) : Nat}
  {==}

def g4l_add_subst_r(+a: Nat, +b: Nat, +c: Nat, h: {b == c : Nat}) -> {Nat.add(a, b) == Nat.add(a, c) : Nat}:
  %Equal.sym(Nat, b, c, h) : {Nat.add(a, _) == Nat.add(a, c) : Nat}
  {==}

def g4l_ring_with_headroom_req(
  +window: Nat,
  +max_rows: Nat,
  +extra: Nat,
  +headroom: Nat,
  is_assist: Bool,
  +req: Nat,
  ereq: {req == Bool.pick(Nat, is_assist, Nat.max(max_rows, 1n), Nat.sub(max_rows, 1n)) : Nat}
) -> {g4l_ring_ok(
  Nat.add(Nat.add(window, req), extra),
  window,
  max_rows,
  is_assist,
  Nat.add(Nat.add(Nat.add(window, req), extra), headroom)
) == True{} : Bool}:
  +ring = Nat.add(Nat.add(window, req), extra)
  +max_ring = Nat.add(ring, headroom)
  +hw = L.nat_le_add_add(window, req, extra)
  +hcap = L.nat_add_le_r(ring, headroom)
  +hm_eq = L.nat_add_assoc(window, req, extra)
  +hsub_eq = Equal.trans(
    Nat,
    Nat.sub(ring, window),
    Nat.sub(Nat.add(window, Nat.add(req, extra)), window),
    Nat.add(req, extra),
    g4l_sub_subst_l(ring, Nat.add(window, Nat.add(req, extra)), window, hm_eq),
    g4l_sub_add_exact(window, Nat.add(req, extra))
  )
  +hreq = L.nat_le_subst_r(req, Nat.add(req, extra), Nat.sub(ring, window), Equal.sym(Nat, Nat.sub(ring, window), Nat.add(req, extra), hsub_eq), L.nat_add_le_r(req, extra))
  g4l_ring_with_headroom_ok.go(window, max_rows, extra, headroom, is_assist, ring, max_ring, req, {==}, {==}, ereq, hw, hcap, hreq)

def g4l_ring_with_headroom_ok(window, max_rows, extra, headroom, is_assist):
  match is_assist:
    case True{}:
      g4l_ring_with_headroom_req(window, max_rows, extra, headroom, True{}, Nat.max(max_rows, 1n), {==})
    case False{}:
      g4l_ring_with_headroom_req(window, max_rows, extra, headroom, False{}, Nat.sub(max_rows, 1n), {==})

# ============================================================================
# 4. Shared-KV Zero Accounting & Multi-Lane HBM Plan Totals
# ============================================================================

# Per-layer KV or sliding-ring byte contribution for a single lane:
# unshared layers (`layer < first_shared`) allocate `kv_bytes`, shared layers add 0 bytes.
def g4l_layer_kv_bytes(+layer: Nat, +first_shared: Nat, +kv_bytes: Nat) -> Nat:
  Bool.pick(Nat, Nat.is_lt(layer, first_shared), kv_bytes, 0n)

# promise: a KV-shared layer adds zero KV or ring bytes to a lane's HBM footprint.
# harm: multi-lane HBM planning over-allocates unowned caches for shared layers and refuses configurations that fit.
# catches: g4l_layer_kv_bytes ignores first_shared and returns kv_bytes for every layer
law g4l_shared_layer_adds_zero_kv:
  for +fs: Nat
  for +d: Nat
  for +kb: Nat
  {g4l_layer_kv_bytes(Nat.add(fs, d), fs, kb) == 0n : Nat}

def g4l_shared_layer_adds_zero_kv(fs, d, kb):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, d), fs), False{}, G.g_nat_lt_add_r_false(fs, d)) : {Bool.pick(Nat, _, kb, 0n) == 0n : Nat}
  {==}

# promise: an unshared layer below first_shared keeps its full KV or ring byte allocation.
# harm: unshared layers are dropped from the per-lane memory plan, causing out-of-memory failures at allocation seal.
# catches: g4l_layer_kv_bytes returns 0n unconditionally
law g4l_unshared_layer_keeps_kv:
  for +layer: Nat
  for +rest: Nat
  for +kb: Nat
  {g4l_layer_kv_bytes(layer, Nat.add(Nat.add(layer, 1n), rest), kb) == kb : Nat}

def g4l_unshared_layer_keeps_kv(layer, rest, kb):
  %Equal.sym(Nat, Nat.add(Nat.add(layer, 1n), rest), Nat.add(layer, 1n+rest), L.nat_add_assoc(layer, 1n, rest)) : {Bool.pick(Nat, Nat.is_lt(layer, _), kb, 0n) == kb : Nat}
  %Equal.sym(Bool, Nat.is_lt(layer, Nat.add(layer, 1n+rest)), True{}, G.g_nat_lt_add_succ(layer, rest)) : {Bool.pick(Nat, _, kb, 0n) == kb : Nat}
  {==}

# Per-lane byte footprint across unshared global KV, unshared sliding rings, DFlash per-lane
# context state, and per-lane step I/O + sampler buffers.
# rusty-bends: total
def g4l_lane_bytes(+unshared_kv: Nat, +unshared_rings: Nat, +dflash_state: Nat, +io_bytes: Nat) -> Nat:
  Nat.add(Nat.add(unshared_kv, unshared_rings), Nat.add(dflash_state, io_bytes))

# promise: a lane's total byte budget covers its unshared KV, unshared rings, DFlash state, and I/O buffers.
# harm: omitting or taking max over per-lane buffers causes the lane arena to under-allocate and overlap neighbor lanes.
# catches: g4l_lane_bytes replaces addition of dflash_state and io_bytes with Nat.max(dflash_state, io_bytes)
law g4l_lane_bytes_covers_parts:
  for +uk: Nat
  for +ur: Nat
  for +df: Nat
  for +io: Nat
  {Nat.is_le(Nat.add(Nat.add(uk, ur), Nat.add(df, io)), g4l_lane_bytes(uk, ur, df, io)) == True{} : Bool}

def g4l_lane_bytes_covers_parts(uk, ur, df, io):
  L.nat_le_refl(Nat.add(Nat.add(uk, ur), Nat.add(df, io)))

# promise: a lane's byte budget adds no phantom padding beyond its four accounted byte categories.
# harm: MemReport reconciliation diverges from the planned total and reports spurious memory consumption.
# catches: g4l_lane_bytes counts unshared_kv twice
law g4l_lane_bytes_within_sum:
  for +uk: Nat
  for +ur: Nat
  for +df: Nat
  for +io: Nat
  {Nat.is_le(g4l_lane_bytes(uk, ur, df, io), Nat.add(Nat.add(uk, ur), Nat.add(df, io))) == True{} : Bool}

def g4l_lane_bytes_within_sum(uk, ur, df, io):
  L.nat_le_refl(Nat.add(Nat.add(uk, ur), Nat.add(df, io)))

# Total HBM bytes planned across `lanes` lanes and `shared_bytes` shared device allocations.
# rusty-bends: total
def g4l_total_plan_bytes(+lanes: Nat, +lane_bytes: Nat, +shared_bytes: Nat) -> Nat:
  Nat.add(shared_bytes, Nat.mul(lanes, lane_bytes))

# promise: the Gemma 4 multi-lane HBM plan covers shared device bytes plus all lanes in full.
# harm: undercounting a lane's share lets multi-lane loads start without room for every lane's KV/ring buffers.
# catches: g4l_total_plan_bytes multiplies Nat.sub(lanes, 1n) by lane_bytes instead of all lanes
law g4l_total_plan_covers_all:
  for +lanes: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(Nat.add(sh, Nat.mul(lanes, lb)), g4l_total_plan_bytes(lanes, lb, sh)) == True{} : Bool}

def g4l_total_plan_covers_all(lanes, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(lanes, lb)))

# promise: the Gemma 4 multi-lane HBM plan adds nothing beyond shared_bytes and lanes * lane_bytes.
# harm: MemReport breakdown and HBM plan fit check disagree on total bytes.
# catches: g4l_total_plan_bytes multiplies shared_bytes by lanes instead of adding shared_bytes once
law g4l_total_plan_within_sum:
  for +lanes: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(g4l_total_plan_bytes(lanes, lb, sh), Nat.add(sh, Nat.mul(lanes, lb))) == True{} : Bool}

def g4l_total_plan_within_sum(lanes, lb, sh):
  L.nat_le_refl(Nat.add(sh, Nat.mul(lanes, lb)))

# promise: adding more lanes never decreases the Gemma 4 multi-lane HBM plan.
# harm: a plan could fit more lanes in fewer reported bytes than fewer lanes, hiding capacity shortfalls.
# catches: g4l_total_plan_bytes subtracts Nat.mul(lanes, lane_bytes) from shared_bytes
law g4l_total_plan_mono_lanes:
  for +n: Nat
  for +d: Nat
  for +lb: Nat
  for +sh: Nat
  {Nat.is_le(g4l_total_plan_bytes(n, lb, sh), g4l_total_plan_bytes(Nat.add(n, d), lb, sh)) == True{} : Bool}

def g4l_total_plan_mono_lanes(n, d, lb, sh):
  L.nat_add_le_mono(sh, sh, Nat.mul(n, lb), Nat.mul(Nat.add(n, d), lb), L.nat_le_refl(sh), L.nat_mul_le_mono_r(n, Nat.add(n, d), lb, L.nat_add_le_r(n, d)))

# Replicated multi-lane cache arena bytes (global KV or sliding-window rings):
# every one of the `lanes` lanes gets its own copy of `target_bytes + dflash_bytes`.
# rusty-bends: total
def g4l_arena_cache_bytes(+target_bytes: Nat, +dflash_bytes: Nat, +lanes: Nat) -> Nat:
  Nat.mul(lanes, Nat.add(target_bytes, dflash_bytes))

# promise: each multi-lane cache arena (KV or rings) covers lanes * (target_bytes + dflash_bytes).
# harm: using lanes - 1 or dropping drafter state under-allocates the arena and panics during G4LaneRt suballocation.
# catches: g4l_arena_cache_bytes multiplies Nat.sub(lanes, 1n) instead of lanes or drops dflash_bytes
law g4l_arena_cache_covers_all:
  for +tb: Nat
  for +df: Nat
  for +lanes: Nat
  {Nat.is_le(Nat.mul(lanes, Nat.add(tb, df)), g4l_arena_cache_bytes(tb, df, lanes)) == True{} : Bool}

def g4l_arena_cache_covers_all(tb, df, lanes):
  L.nat_le_refl(Nat.mul(lanes, Nat.add(tb, df)))

# promise: each multi-lane cache arena adds no extra bytes beyond lanes * (target_bytes + dflash_bytes).
# harm: over-charging KV or ring arenas disagrees with the verified multi-lane HBM fit total.
# catches: g4l_arena_cache_bytes adds an extra lane copy or extra byte beyond lanes * (target + dflash)
law g4l_arena_cache_within_sum:
  for +tb: Nat
  for +df: Nat
  for +lanes: Nat
  {Nat.is_le(g4l_arena_cache_bytes(tb, df, lanes), Nat.mul(lanes, Nat.add(tb, df))) == True{} : Bool}

def g4l_arena_cache_within_sum(tb, df, lanes):
  L.nat_le_refl(Nat.mul(lanes, Nat.add(tb, df)))

def g4l_add_comm3_mid(+a: Nat, +b: Nat, +c: Nat) -> {Nat.add(a, Nat.add(b, c)) == Nat.add(b, Nat.add(a, c)) : Nat}:
  %L.nat_add_assoc(a, b, c) : {_ == Nat.add(b, Nat.add(a, c)) : Nat}
  %L.nat_add_comm(b, a) : {Nat.add(_, c) == Nat.add(b, Nat.add(a, c)) : Nat}
  L.nat_add_assoc(b, a, c)

def g4l_add4_inner(+a: Nat, +b: Nat, +c: Nat, +d: Nat) -> {Nat.add(Nat.add(a, b), Nat.add(c, d)) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), Nat.add(c, d)), Nat.add(a, Nat.add(b, Nat.add(c, d))), L.nat_add_assoc(a, b, Nat.add(c, d))) : {_ == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  %Equal.sym(Nat, Nat.add(b, Nat.add(c, d)), Nat.add(c, Nat.add(b, d)), g4l_add_comm3_mid(b, c, d)) : {Nat.add(a, _) == Nat.add(Nat.add(a, c), Nat.add(b, d)) : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(a, c), Nat.add(b, d)), Nat.add(a, Nat.add(c, Nat.add(b, d))), L.nat_add_assoc(a, c, Nat.add(b, d)))

# rusty-bends: total
def g4l_per_lane_act_bytes(+sp_one: Nat, +per_lane_io: Nat) -> Nat:
  Nat.add(sp_one, per_lane_io)

# rusty-bends: total
def g4l_shared_plan_bytes(+weights: Nat, +single_act_base: Nat, +shared_io: Nat, +step_act: Nat, +ws: Nat) -> Nat:
  Nat.add(weights, Nat.add(Nat.add(single_act_base, Nat.add(shared_io, step_act)), ws))

# rusty-bends: total
def g4l_total_act_arena_bytes(+single_act_base: Nat, +shared_io: Nat, +step_act: Nat, +per_lane_io: Nat, +sp_one: Nat, +lanes: Nat) -> Nat:
  match lanes:
    case 0n:
      Nat.add(single_act_base, Nat.add(shared_io, step_act))
    case 1n+lp:
      Nat.add(
        Nat.add(single_act_base, sp_one),
        Nat.add(Nat.add(Nat.add(shared_io, Nat.mul(1n+lp, per_lane_io)), step_act), Nat.mul(sp_one, lp))
      )

def g4l_total_act_eq.go(+sb: Nat, +sio: Nat, +sa: Nat, +plio: Nat, +sp: Nat, +lanes: Nat) -> {g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes) == Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))) : Nat}:
  match lanes:
    case 0n:
      %Equal.sym(Nat, Nat.add(Nat.add(sb, Nat.add(sio, sa)), 0n), Nat.add(sb, Nat.add(sio, sa)), L.nat_add_zero_r(Nat.add(sb, Nat.add(sio, sa)))) : {Nat.add(sb, Nat.add(sio, sa)) == _ : Nat}
      {==}
    case 1n+lp:
      +rhs_base = Nat.add(sb, Nat.add(sio, sa))
      +pio = Nat.mul(1n+lp, plio)
      +spl = Nat.mul(sp, lp)
      +spl_full = Nat.mul(1n+lp, sp)
      +rhs = Nat.add(rhs_base, Nat.mul(1n+lp, Nat.add(sp, plio)))
      %Equal.sym(Nat, Nat.add(Nat.add(Nat.add(sio, pio), sa), spl), Nat.add(Nat.add(sio, pio), Nat.add(sa, spl)), L.nat_add_assoc(Nat.add(sio, pio), sa, spl)) : {Nat.add(Nat.add(sb, sp), _) == rhs : Nat}
      %Equal.sym(Nat, Nat.add(Nat.add(sio, pio), Nat.add(sa, spl)), Nat.add(Nat.add(sio, sa), Nat.add(pio, spl)), g4l_add4_inner(sio, pio, sa, spl)) : {Nat.add(Nat.add(sb, sp), _) == rhs : Nat}
      %Equal.sym(Nat, Nat.add(Nat.add(sb, sp), Nat.add(Nat.add(sio, sa), Nat.add(pio, spl))), Nat.add(rhs_base, Nat.add(sp, Nat.add(pio, spl))), g4l_add4_inner(sb, sp, Nat.add(sio, sa), Nat.add(pio, spl))) : {_ == rhs : Nat}
      %g4l_add_comm3_mid(pio, sp, spl) : {Nat.add(rhs_base, _) == rhs : Nat}
      %L.nat_mul_succ_r(sp, lp) : {Nat.add(rhs_base, Nat.add(pio, _)) == rhs : Nat}
      %L.nat_mul_comm(1n+lp, sp) : {Nat.add(rhs_base, Nat.add(pio, _)) == rhs : Nat}
      %L.nat_add_comm(spl_full, pio) : {Nat.add(rhs_base, _) == rhs : Nat}
      g4l_add_subst_r(rhs_base, Nat.add(spl_full, pio), Nat.mul(1n+lp, Nat.add(sp, plio)), Equal.sym(Nat, Nat.mul(1n+lp, Nat.add(sp, plio)), Nat.add(spl_full, pio), L.nat_mul_add_dist_l(1n+lp, sp, plio)))

# promise: the Gemma 4 multi-lane activation arena covers shared base activations, step I/O/scratch, and lanes * per-lane I/O & speculative state.
# harm: under-allocating the activation arena causes suballocation panics or neighbor lane buffer overlap.
# catches: g4l_total_act_arena_bytes and g4l_per_lane_act_bytes both omit sp_one, or g4l_total_act_arena_bytes drops single_act_base
law g4l_total_act_arena_covers_all:
  for +sb: Nat
  for +sio: Nat
  for +sa: Nat
  for +plio: Nat
  for +sp: Nat
  for +lanes: Nat
  {Nat.is_le(Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))), g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes)) == True{} : Bool}

def g4l_total_act_arena_covers_all(sb, sio, sa, plio, sp, lanes):
  %Equal.sym(Nat, g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes), Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))), g4l_total_act_eq.go(sb, sio, sa, plio, sp, lanes)) : {Nat.is_le(Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))), _) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))))

# promise: the Gemma 4 multi-lane activation arena charges no extra bytes beyond base activations plus lanes * per-lane I/O & speculative state.
# harm: over-charging activation arena bytes disagrees with g4l_total_plan_bytes and falsely refuses fitting lane counts.
# catches: g4l_total_act_arena_bytes and g4l_per_lane_act_bytes both double sp_one across lanes
law g4l_total_act_arena_within_sum:
  for +sb: Nat
  for +sio: Nat
  for +sa: Nat
  for +plio: Nat
  for +sp: Nat
  for +lanes: Nat
  {Nat.is_le(g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes), Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio)))) == True{} : Bool}

def g4l_total_act_arena_within_sum(sb, sio, sa, plio, sp, lanes):
  %Equal.sym(Nat, g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes), Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))), g4l_total_act_eq.go(sb, sio, sa, plio, sp, lanes)) : {Nat.is_le(_, Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio)))) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(sb, Nat.add(sio, sa)), Nat.mul(lanes, Nat.add(sp, plio))))

def g4l_mul_dist_caches(+l: Nat, +uk: Nat, +ur: Nat, +dk: Nat, +dr: Nat, +pl_act: Nat) -> {Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, dk)), Nat.mul(l, Nat.add(ur, dr))), Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}:
  %Equal.sym(Nat, Nat.mul(l, Nat.add(uk, dk)), Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), L.nat_mul_add_dist_l(l, uk, dk)) : {Nat.add(Nat.add(_, Nat.mul(l, Nat.add(ur, dr))), Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %Equal.sym(Nat, Nat.mul(l, Nat.add(ur, dr)), Nat.add(Nat.mul(l, ur), Nat.mul(l, dr)), L.nat_mul_add_dist_l(l, ur, dr)) : {Nat.add(Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), _), Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), Nat.add(Nat.mul(l, ur), Nat.mul(l, dr))), Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, ur)), Nat.add(Nat.mul(l, dk), Nat.mul(l, dr))), g4l_add4_inner(Nat.mul(l, uk), Nat.mul(l, dk), Nat.mul(l, ur), Nat.mul(l, dr))) : {Nat.add(_, Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %L.nat_mul_add_dist_l(l, uk, ur) : {Nat.add(Nat.add(_, Nat.add(Nat.mul(l, dk), Nat.mul(l, dr))), Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %L.nat_mul_add_dist_l(l, dk, dr) : {Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, ur)), _), Nat.mul(l, pl_act)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(dk, dr))), Nat.mul(l, pl_act)), Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.add(Nat.mul(l, Nat.add(dk, dr)), Nat.mul(l, pl_act))), L.nat_add_assoc(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(dk, dr)), Nat.mul(l, pl_act))) : {_ == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  %L.nat_mul_add_dist_l(l, Nat.add(dk, dr), pl_act) : {Nat.add(Nat.mul(l, Nat.add(uk, ur)), _) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))) : Nat}
  Equal.sym(Nat, Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act))), Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(Nat.add(dk, dr), pl_act))), L.nat_mul_add_dist_l(l, Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), pl_act)))

# promise: the Gemma 4 per-arena breakdown (weights, KV arena, ring arena, activation arena, workspace) conserves exact total planned bytes with the complete verified activation split.
# harm: arena allocation sizes could drift from the multi-lane fit check and panic during HBM allocation or misreport capacity.
# catches: g4l_arena_cache_bytes multiplies Nat.sub(lanes, 1n) instead of lanes while g4l_total_plan_bytes keeps lanes
law g4l_arenas_conserve_total:
  for +lanes: Nat
  for +uk: Nat
  for +ur: Nat
  for +df_kv: Nat
  for +df_ring: Nat
  for +sb: Nat
  for +sio: Nat
  for +sa: Nat
  for +plio: Nat
  for +sp: Nat
  for +w: Nat
  for +ws: Nat
  {Nat.add(
    Nat.add(w, ws),
    Nat.add(
      Nat.add(g4l_arena_cache_bytes(uk, df_kv, lanes), g4l_arena_cache_bytes(ur, df_ring, lanes)),
      g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes)
    )
  ) == g4l_total_plan_bytes(
    lanes,
    g4l_lane_bytes(uk, ur, Nat.add(df_kv, df_ring), g4l_per_lane_act_bytes(sp, plio)),
    g4l_shared_plan_bytes(w, sb, sio, sa, ws)
  ) : Nat}

def g4l_arenas_conserve_total(lanes, uk, ur, df_kv, df_ring, sb, sio, sa, plio, sp, w, ws):
  +kv = Nat.mul(lanes, Nat.add(uk, df_kv))
  +rg = Nat.mul(lanes, Nat.add(ur, df_ring))
  +sh_act = Nat.add(sb, Nat.add(sio, sa))
  +pl_act = Nat.add(sp, plio)
  +li = Nat.mul(lanes, pl_act)
  +ml = Nat.mul(lanes, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(df_kv, df_ring), pl_act)))
  +rhs = Nat.add(Nat.add(w, Nat.add(sh_act, ws)), ml)
  %Equal.sym(Nat, g4l_total_act_arena_bytes(sb, sio, sa, plio, sp, lanes), Nat.add(sh_act, li), g4l_total_act_eq.go(sb, sio, sa, plio, sp, lanes)) : {Nat.add(Nat.add(w, ws), Nat.add(Nat.add(kv, rg), _)) == rhs : Nat}
  %L.nat_add_comm(li, sh_act) : {Nat.add(Nat.add(w, ws), Nat.add(Nat.add(kv, rg), _)) == rhs : Nat}
  %L.nat_add_assoc(Nat.add(kv, rg), li, sh_act) : {Nat.add(Nat.add(w, ws), _) == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(kv, rg), li), ml, g4l_mul_dist_caches(lanes, uk, ur, df_kv, df_ring, pl_act)) : {Nat.add(Nat.add(w, ws), Nat.add(_, sh_act)) == rhs : Nat}
  %L.nat_add_comm(sh_act, ml) : {Nat.add(Nat.add(w, ws), _) == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(w, ws), Nat.add(sh_act, ml)), Nat.add(Nat.add(w, sh_act), Nat.add(ws, ml)), g4l_add4_inner(w, ws, sh_act, ml)) : {_ == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(w, sh_act), Nat.add(ws, ml)), Nat.add(w, Nat.add(sh_act, Nat.add(ws, ml))), L.nat_add_assoc(w, sh_act, Nat.add(ws, ml))) : {_ == rhs : Nat}
  %L.nat_add_assoc(sh_act, ws, ml) : {Nat.add(w, _) == rhs : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(w, Nat.add(sh_act, ws)), ml), Nat.add(w, Nat.add(Nat.add(sh_act, ws), ml)), L.nat_add_assoc(w, Nat.add(sh_act, ws), ml))

# ============================================================================
# 5. Exclusive Job Admission (Images & Audio)
# ============================================================================

# Whether a queued request must take the card alone in lane mode on an engine sharing media
# buffers across lanes: true whenever the request carries images OR audio clips.
def g4l_job_exclusive(has_images: Bool, has_audio: Bool) -> Bool:
  Bool.or(has_images, has_audio)

# promise: a request carrying images runs exclusively in lanes when media buffers are shared.
# harm: concurrent lanes overwrite shared vis_feat/tower scratch during multimodal prefill, corrupting responses.
# catches: g4l_job_exclusive checks has_audio alone and ignores has_images
law g4l_images_run_exclusive:
  for has_audio: Bool
  {g4l_job_exclusive(True{}, has_audio) == True{} : Bool}

def g4l_images_run_exclusive(has_audio):
  {==}

# promise: a request carrying audio clips runs exclusively in lanes when media buffers are shared.
# harm: concurrent lanes overwrite shared audio/feature buffers during audio prefill, corrupting transcriptions.
# catches: g4l_job_exclusive checks has_images alone and ignores has_audio
law g4l_audio_run_exclusive:
  for has_images: Bool
  {g4l_job_exclusive(has_images, True{}) == True{} : Bool}

def g4l_audio_run_exclusive(has_images):
  match has_images:
    case True{}: {==}
    case False{}: {==}

# promise: a plain text request without images or audio is not marked exclusive and can batch across lanes.
# harm: text requests lose all multi-lane throughput because each request drains and hogs the card.
# catches: g4l_job_exclusive returns True{} unconditionally
law g4l_text_only_not_exclusive:
  {g4l_job_exclusive(False{}, False{}) == False{} : Bool}

def g4l_text_only_not_exclusive():
  {==}

# ============================================================================
# 6. Gemma 4 Multi-Lane Enablement Rule
# ============================================================================

type G4LaneDrafter is Data:
  G4LdNone{}
  G4LdAssist{}
  G4LdDFlash{}
  G4LdOther{}

# Whether a Gemma 4 load may serve more than one lane concurrently (`--parallel > 1`).
# Calibration loads with shared engine-wide accumulators and unsupported drafters run single-stream;
# plain K=0, Assistant, and DFlash admit concurrent lanes.
def g4l_lanes_allowed(shared_calib_state: Bool, drafter: G4LaneDrafter) -> Bool:
  match shared_calib_state drafter:
    case True{} _:
      False{}
    case False{} G4LdOther{}:
      False{}
    case False{} G4LdNone{}:
      True{}
    case False{} G4LdAssist{}:
      True{}
    case False{} G4LdDFlash{}:
      True{}

# promise: a Gemma 4 calibration load with shared engine-wide state never runs multiple concurrent lanes.
# harm: concurrent requests mix or overwrite shared calibration accumulators.
# catches: g4l_lanes_allowed ignores shared_calib_state
law g4l_shared_calib_refuses_lanes:
  for d: G4LaneDrafter
  {g4l_lanes_allowed(True{}, d) == False{} : Bool}

def g4l_shared_calib_refuses_lanes(d):
  {==}

# promise: an unsupported drafter never enables multiple concurrent Gemma 4 lanes.
# harm: unsupported drafters enter batched lane paths without compiled batched steps.
# catches: g4l_lanes_allowed admits G4LdOther when shared_calib_state is False{}
law g4l_other_drafter_refuses_lanes:
  for c: Bool
  {g4l_lanes_allowed(c, G4LdOther{}) == False{} : Bool}

def g4l_other_drafter_refuses_lanes(c):
  match c:
    case True{}: {==}
    case False{}: {==}

# promise: plain K=0 Gemma 4 serving without shared calibration state admits multi-lane serving.
# harm: returning False unconditionally silently reduces plain Gemma 4 loads down to one lane.
# catches: g4l_lanes_allowed rejects G4LdNone when shared_calib_state is False{}
law g4l_k0_allows_lanes:
  {g4l_lanes_allowed(False{}, G4LdNone{}) == True{} : Bool}

def g4l_k0_allows_lanes():
  {==}

# promise: Assistant Gemma 4 serving without shared calibration state admits multi-lane serving.
# harm: returning False on Assistant silently loses multi-lane speculative throughput.
# catches: g4l_lanes_allowed rejects G4LdAssist when shared_calib_state is False{}
law g4l_assist_allows_lanes:
  {g4l_lanes_allowed(False{}, G4LdAssist{}) == True{} : Bool}

def g4l_assist_allows_lanes():
  {==}

# promise: DFlash Gemma 4 serving without shared calibration state admits multi-lane serving.
# harm: returning False on DFlash silently loses multi-lane speculative throughput.
# catches: g4l_lanes_allowed rejects G4LdDFlash when shared_calib_state is False{}
law g4l_dflash_allows_lanes:
  {g4l_lanes_allowed(False{}, G4LdDFlash{}) == True{} : Bool}

def g4l_dflash_allows_lanes():
  {==}

# ============================================================================
# 7. Batched Speculative Step Context Boundary & RoPE Headroom
# ============================================================================

# Whether a batched speculative verify-and-draft step starting at `cursor` (`verify_rows` target
# rows, followed by positive-width drafter passes at `cursor_out <= cursor + verify_rows`) fits
# inside `max_ctx` and `draft_rope_len`:
# - `verify_rows > 0`,
# - target verification stays within `max_ctx` (`cursor <= max_ctx` and `verify_rows <= max_ctx - cursor`),
# - draft passes stay strictly below `draft_rope_len` (`cursor <= draft_rope_len` and `verify_rows < draft_rope_len - cursor`).
def g4l_spec_step_fits(+cursor: Nat, +verify_rows: Nat, +max_ctx: Nat, +draft_rope_len: Nat) -> Bool:
  ctx_ok = Bool.and(Nat.is_le(cursor, max_ctx), Nat.is_le(verify_rows, Nat.sub(max_ctx, cursor)))
  draft_ok = Bool.and(Nat.is_le(cursor, draft_rope_len), Nat.is_lt(verify_rows, Nat.sub(draft_rope_len, cursor)))
  Bool.and(Nat.is_gt(verify_rows, 0n), Bool.and(ctx_ok, draft_ok))

def g4l_spec_add_sub_eq(+c: Nat, +m: Nat, hc: {Nat.is_le(c, m) == True{} : Bool}) -> {Nat.add(c, Nat.sub(m, c)) == m : Nat}:
  Equal.trans(Nat, Nat.add(c, Nat.sub(m, c)), Nat.add(Nat.sub(m, c), c), m, L.nat_add_comm(c, Nat.sub(m, c)), L.nat_sub_add_cancel(m, c, hc))

def g4l_spec_draft_rope.inner(
  +c: Nat,
  +v: Nat,
  +m: Nat,
  +rl: Nat,
  ctx_ok: Bool,
  bcr: Bool,
  ebcr: {bcr == Nat.is_le(c, rl) : Bool},
  blt: Bool,
  eblt: {blt == Nat.is_lt(v, Nat.sub(rl, c)) : Bool},
  hv: {Nat.is_gt(v, 0n) == True{} : Bool},
  hctx: {ctx_ok == Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))) : Bool}
) -> {Bool.or(Bool.not(Bool.and(Nat.is_gt(v, 0n), Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}:
  match bcr blt:
    case False{} _:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %hctx : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %ebcr : {Bool.or(Bool.not(Bool.and(ctx_ok, Bool.and(_, Nat.is_lt(v, Nat.sub(rl, c))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %Equal.sym(Bool, Bool.and(ctx_ok, False{}), False{}, G.g_bool_and_false_r(ctx_ok)) : {Bool.or(Bool.not(_), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      {==}
    case True{} False{}:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %hctx : {Bool.or(Bool.not(Bool.and(_, Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %ebcr : {Bool.or(Bool.not(Bool.and(ctx_ok, Bool.and(_, Nat.is_lt(v, Nat.sub(rl, c))))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %eblt : {Bool.or(Bool.not(Bool.and(ctx_ok, _)), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      %Equal.sym(Bool, Bool.and(ctx_ok, False{}), False{}, G.g_bool_and_false_r(ctx_ok)) : {Bool.or(Bool.not(_), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      {==}
    case True{} True{}:
      +hc = Equal.sym(Bool, True{}, Nat.is_le(c, rl), ebcr)
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(v, Nat.sub(rl, c)), eblt)
      +hlt_sum = L.nat_add_lt_l(c, v, Nat.sub(rl, c), hlt)
      +hlt_rl = L.nat_lt_subst_r(Nat.add(c, v), Nat.add(c, Nat.sub(rl, c)), rl, g4l_spec_add_sub_eq(c, rl, hc), hlt_sum)
      %Equal.sym(Bool, Nat.is_lt(Nat.add(c, v), rl), True{}, hlt_rl) : {Bool.or(Bool.not(Bool.and(Nat.is_gt(v, 0n), Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), _) == True{} : Bool}
      G.g_bool_or_true_r(Bool.not(Bool.and(Nat.is_gt(v, 0n), Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))))

def g4l_spec_draft_rope.go(
  +c: Nat,
  +v: Nat,
  +m: Nat,
  +rl: Nat,
  bv: Bool,
  ebv: {bv == Nat.is_gt(v, 0n) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}:
  match bv:
    case False{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      +draft_ok = Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))
      %ebv : {Bool.or(Bool.not(Bool.and(_, Bool.and(ctx_ok, draft_ok))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      {==}
    case True{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      g4l_spec_draft_rope.inner(c, v, m, rl, ctx_ok, Nat.is_le(c, rl), {==}, Nat.is_lt(v, Nat.sub(rl, c)), {==}, Equal.sym(Bool, True{}, Nat.is_gt(v, 0n), ebv), {==})

# promise: every admitted batched speculative step keeps cursor + verify_rows strictly below draft_rope_len so draft passes stay inside the drafter's RoPE table.
# harm: cursor_out = cursor + verify_rows reaches or exceeds draft_rope_len and indexes past the end of rope_c/rope_s during drafter passes.
# catches: g4l_spec_step_fits uses Nat.is_le(verify_rows, Nat.sub(draft_rope_len, cursor)) instead of Nat.is_lt
law g4l_spec_step_draft_within_rope:
  for +c: Nat
  for +v: Nat
  for +m: Nat
  for +rl: Nat
  {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}

def g4l_spec_step_draft_within_rope(c, v, m, rl):
  g4l_spec_draft_rope.go(c, v, m, rl, Nat.is_gt(v, 0n), {==})

def g4l_spec_verify_bound.aux(
  +c: Nat,
  +v: Nat,
  +m: Nat,
  hc: {Nat.is_le(c, m) == True{} : Bool},
  hle: {Nat.is_le(v, Nat.sub(m, c)) == True{} : Bool}
) -> {Nat.is_le(Nat.add(c, v), m) == True{} : Bool}:
  +hle_sum = L.nat_add_le_mono(c, c, v, Nat.sub(m, c), L.nat_le_refl(c), hle)
  L.nat_le_subst_r(Nat.add(c, v), Nat.add(c, Nat.sub(m, c)), m, g4l_spec_add_sub_eq(c, m, hc), hle_sum)

def g4l_spec_verify.inner(
  +c: Nat,
  +v: Nat,
  +m: Nat,
  +rl: Nat,
  draft_ok: Bool,
  bcm: Bool,
  ebcm: {bcm == Nat.is_le(c, m) : Bool},
  bvm: Bool,
  ebvm: {bvm == Nat.is_le(v, Nat.sub(m, c)) : Bool},
  hv: {Nat.is_gt(v, 0n) == True{} : Bool},
  hdok: {draft_ok == Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}:
  match bcm bvm:
    case False{} _:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %hdok : {Bool.or(Bool.not(Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), _)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebcm : {Bool.or(Bool.not(Bool.and(Bool.and(_, Nat.is_le(v, Nat.sub(m, c))), draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{} False{}:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %hdok : {Bool.or(Bool.not(Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), _)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebcm : {Bool.or(Bool.not(Bool.and(Bool.and(_, Nat.is_le(v, Nat.sub(m, c))), draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebvm : {Bool.or(Bool.not(Bool.and(_, draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{} True{}:
      +hc = Equal.sym(Bool, True{}, Nat.is_le(c, m), ebcm)
      +hle = Equal.sym(Bool, True{}, Nat.is_le(v, Nat.sub(m, c)), ebvm)
      +hm = g4l_spec_verify_bound.aux(c, v, m, hc, hle)
      %Equal.sym(Bool, Nat.is_le(Nat.add(c, v), m), True{}, hm) : {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), _) == True{} : Bool}
      G.g_bool_or_true_r(Bool.not(g4l_spec_step_fits(c, v, m, rl)))

def g4l_spec_verify.go(
  +c: Nat,
  +v: Nat,
  +m: Nat,
  +rl: Nat,
  bv: Bool,
  ebv: {bv == Nat.is_gt(v, 0n) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}:
  match bv:
    case False{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      +draft_ok = Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))
      %ebv : {Bool.or(Bool.not(Bool.and(_, Bool.and(ctx_ok, draft_ok))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{}:
      +draft_ok = Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))
      g4l_spec_verify.inner(c, v, m, rl, draft_ok, Nat.is_le(c, m), {==}, Nat.is_le(v, Nat.sub(m, c)), {==}, Equal.sym(Bool, True{}, Nat.is_gt(v, 0n), ebv), {==})

# promise: every admitted batched speculative step keeps cursor + verify_rows within max_ctx.
# harm: target verification rows overrun max_ctx KV/RoPE bounds.
# catches: g4l_spec_step_fits drops the Nat.is_le(verify_rows, Nat.sub(max_ctx, cursor)) check
law g4l_spec_step_verify_within_ctx:
  for +c: Nat
  for +v: Nat
  for +m: Nat
  for +rl: Nat
  {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}

def g4l_spec_step_verify_within_ctx(c, v, m, rl):
  g4l_spec_verify.go(c, v, m, rl, Nat.is_gt(v, 0n), {==})

# promise: a degenerate step with zero verify rows is always refused.
# harm: empty step dispatch stalls cursor progress or launches a zero-row kernel step.
# catches: g4l_spec_step_fits drops the Nat.is_gt(verify_rows, 0n) guard
law g4l_spec_step_refuses_zero_rows:
  for +c: Nat
  for +m: Nat
  for +rl: Nat
  {g4l_spec_step_fits(c, 0n, m, rl) == False{} : Bool}

def g4l_spec_step_refuses_zero_rows(c, m, rl):
  {==}

# promise: any positive-row step whose cursor + verify_rows fits within max_ctx and strictly below draft_rope_len is admitted.
# harm: returning False unconditionally or over-tightening headroom blocks valid speculative launches.
# catches: g4l_spec_step_fits returns False{} unconditionally or refuses cursor + verify_rows == draft_rope_len - 1
law g4l_spec_step_accepts_within_bounds:
  for +c: Nat
  for +vp: Nat
  for +ctx_slack: Nat
  for +rope_slack: Nat
  {g4l_spec_step_fits(c, 1n+vp, Nat.add(Nat.add(c, 1n+vp), ctx_slack), Nat.add(Nat.add(Nat.add(c, 1n+vp), 1n), rope_slack)) == True{} : Bool}

def g4l_spec_step_accepts_within_bounds(c, vp, ctx_slack, rope_slack):
  +v = {1n+vp : Nat}
  +m = Nat.add(Nat.add(c, v), ctx_slack)
  +r_tail = Nat.add(Nat.add(v, 1n), rope_slack)
  +rl = Nat.add(Nat.add(Nat.add(c, v), 1n), rope_slack)
  +hcm = L.nat_le_add_add(c, v, ctx_slack)
  +hm_assoc = L.nat_add_assoc(c, v, ctx_slack)
  +hm_sub = Equal.trans(
    Nat,
    Nat.sub(m, c),
    Nat.sub(Nat.add(c, Nat.add(v, ctx_slack)), c),
    Nat.add(v, ctx_slack),
    g4l_sub_subst_l(m, Nat.add(c, Nat.add(v, ctx_slack)), c, hm_assoc),
    g4l_sub_add_exact(c, Nat.add(v, ctx_slack))
  )
  +hvm = L.nat_le_subst_r(v, Nat.add(v, ctx_slack), Nat.sub(m, c), Equal.sym(Nat, Nat.sub(m, c), Nat.add(v, ctx_slack), hm_sub), L.nat_add_le_r(v, ctx_slack))
  +hctx = G.g_bool_and_tt(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)), hcm, hvm)
  +hrl_assoc = Equal.trans(
    Nat,
    rl,
    Nat.add(Nat.add(c, Nat.add(v, 1n)), rope_slack),
    Nat.add(c, r_tail),
    g4l_add_subst_l(Nat.add(Nat.add(c, v), 1n), Nat.add(c, Nat.add(v, 1n)), rope_slack, L.nat_add_assoc(c, v, 1n)),
    L.nat_add_assoc(c, Nat.add(v, 1n), rope_slack)
  )
  +hcr = L.nat_le_subst_r(c, Nat.add(c, r_tail), rl, Equal.sym(Nat, rl, Nat.add(c, r_tail), hrl_assoc), L.nat_add_le_r(c, r_tail))
  +hrl_sub = Equal.trans(
    Nat,
    Nat.sub(rl, c),
    Nat.sub(Nat.add(c, r_tail), c),
    r_tail,
    g4l_sub_subst_l(rl, Nat.add(c, r_tail), c, hrl_assoc),
    g4l_sub_add_exact(c, r_tail)
  )
  +h_rt_eq = g4l_add_subst_l(Nat.add(v, 1n), 1n+v, rope_slack, Equal.sym(Nat, 1n+v, Nat.add(v, 1n), L.nat_add_comm(1n, v)))
  +hlt_raw = L.nat_lt_le_trans(v, 1n+v, Nat.add(1n+v, rope_slack), L.nat_lt_succ_self(v), L.nat_add_le_r(1n+v, rope_slack))
  +hvrl = L.nat_lt_subst_r(v, r_tail, Nat.sub(rl, c), Equal.sym(Nat, Nat.sub(rl, c), r_tail, hrl_sub), L.nat_lt_subst_r(v, Nat.add(1n+v, rope_slack), r_tail, Equal.sym(Nat, r_tail, Nat.add(1n+v, rope_slack), h_rt_eq), hlt_raw))
  +hdraft = G.g_bool_and_tt(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)), hcr, hvrl)
  G.g_bool_and_tt(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), hctx, hdraft)

# ============================================================================
# 8. Lane Activation Arena Size
# ============================================================================

# Total lane activation arena bytes: shared batched step I/O and activation scratch
# plus `sp_copies` copies of per-lane speculative state buffers.
# rusty-bends: total
def g4l_lane_act_bytes(+io_bytes: Nat, +step_act_bytes: Nat, +sp_per_lane_bytes: Nat, +sp_copies: Nat) -> Nat:
  Nat.add(Nat.add(io_bytes, step_act_bytes), Nat.mul(sp_per_lane_bytes, sp_copies))

# promise: the lane activation arena covers shared I/O, step scratch, and sp_copies per-lane speculative state copies.
# harm: omitting lane copies or using max instead of sum under-allocates g4_act_arena and overflows during lane suballocation.
# catches: g4l_lane_act_bytes drops Nat.mul(sp_per_lane_bytes, sp_copies) or replaces addition with Nat.max
law g4l_lane_act_covers_all:
  for +io: Nat
  for +act: Nat
  for +sp: Nat
  for +copies: Nat
  {Nat.is_le(Nat.add(Nat.add(io, act), Nat.mul(sp, copies)), g4l_lane_act_bytes(io, act, sp, copies)) == True{} : Bool}

def g4l_lane_act_covers_all(io, act, sp, copies):
  L.nat_le_refl(Nat.add(Nat.add(io, act), Nat.mul(sp, copies)))

# promise: the lane activation arena adds no extra bytes beyond I/O, step scratch, and sp_copies speculative copies.
# harm: lane activation sizing diverges from the multi-lane HBM fit plan and MemReport reconciliation.
# catches: g4l_lane_act_bytes adds an extra copy of sp_per_lane_bytes
law g4l_lane_act_within_sum:
  for +io: Nat
  for +act: Nat
  for +sp: Nat
  for +copies: Nat
  {Nat.is_le(g4l_lane_act_bytes(io, act, sp, copies), Nat.add(Nat.add(io, act), Nat.mul(sp, copies))) == True{} : Bool}

def g4l_lane_act_within_sum(io, act, sp, copies):
  L.nat_le_refl(Nat.add(Nat.add(io, act), Nat.mul(sp, copies)))

# ============================================================================
# 9. Verified Drafter RoPE Table Length & Admission Limit
# ============================================================================

# Drafter RoPE table length: DFlash allocates `max_ctx + rope_pad` positions (`rope128_c`/`rope128_s`),
# whereas Assistant (`G4LdAssist{}`) and other configurations allocate `max_ctx` rows.
# Refused (`None` in Rust) on u64 overflow.
# rusty-bends: total
def g4l_draft_rope_table_len(drafter: G4LaneDrafter, +max_ctx: Nat, +rope_pad: Nat) -> Nat:
  match drafter:
    case G4LdDFlash{}:
      Nat.add(max_ctx, rope_pad)
    case G4LdAssist{}:
      max_ctx
    case G4LdNone{}:
      max_ctx
    case G4LdOther{}:
      max_ctx

# Drafter RoPE admission bound supplied to `g4l_spec_step_fits`: Assistant caps directly at
# its unpadded `max_ctx`-row table, whereas DFlash reserves `draft_k` positions inside its padded
# table (`(max_ctx + rope_pad) - draft_k`) so target verify (`cursor_out < limit`) plus block
# draft never overrun `rope128_c`/`rope128_s`.
# Refused (`None` in Rust) on u64 overflow of `g4l_draft_rope_table_len`.
# rusty-bends: total
def g4l_draft_rope_limit(drafter: G4LaneDrafter, +max_ctx: Nat, +rope_pad: Nat, +draft_k: Nat) -> Nat:
  match drafter:
    case G4LdDFlash{}:
      Nat.sub(g4l_draft_rope_table_len(G4LdDFlash{}, max_ctx, rope_pad), draft_k)
    case G4LdAssist{}:
      g4l_draft_rope_table_len(G4LdAssist{}, max_ctx, rope_pad)
    case G4LdNone{}:
      g4l_draft_rope_table_len(G4LdNone{}, max_ctx, rope_pad)
    case G4LdOther{}:
      g4l_draft_rope_table_len(G4LdOther{}, max_ctx, rope_pad)

def g4l_sub_zero_of_not_le(+t: Nat, +kd: Nat, h: {Nat.is_le(kd, t) == False{} : Bool}) -> {Nat.sub(t, kd) == 0n : Nat}:
  match t kd:
    case 0n _:
      {==}
    case 1n+tp 0n:
      L.bool_absurd_tf({Nat.sub(1n+tp, 0n) == 0n : Nat}, h)
    case 1n+tp 1n+kp:
      g4l_sub_zero_of_not_le(tp, kp, h)

def g4l_dflash_span_dec(+t: Nat, +kd: Nat, b: Bool, eb: {Nat.is_le(kd, t) == b : Bool}) -> {Bool.or(Nat.is_eq(Nat.sub(t, kd), 0n), Nat.is_le(Nat.add(Nat.sub(t, kd), kd), t)) == True{} : Bool}:
  match b:
    case False{}:
      +hz = g4l_sub_zero_of_not_le(t, kd, eb)
      %Equal.sym(Nat, Nat.sub(t, kd), 0n, hz) : {Bool.or(Nat.is_eq(_, 0n), Nat.is_le(Nat.add(Nat.sub(t, kd), kd), t)) == True{} : Bool}
      {==}
    case True{}:
      +hcancel = L.nat_sub_add_cancel(t, kd, eb)
      %Equal.sym(Nat, Nat.add(Nat.sub(t, kd), kd), t, hcancel) : {Bool.or(Nat.is_eq(Nat.sub(t, kd), 0n), Nat.is_le(_, t)) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(t, t), True{}, L.nat_le_refl(t)) : {Bool.or(Nat.is_eq(Nat.sub(t, kd), 0n), _) == True{} : Bool}
      G.g_bool_or_true_r(Nat.is_eq(Nat.sub(t, kd), 0n))

def g4l_sub_lt_add_le_dec(+x: Nat, +t: Nat, +kd: Nat, b: Bool, eb: {Nat.is_le(kd, t) == b : Bool}, hlt: {Nat.is_lt(x, Nat.sub(t, kd)) == True{} : Bool}) -> {Nat.is_lt(Nat.add(x, kd), t) == True{} : Bool}:
  match b:
    case False{}:
      +hz = g4l_sub_zero_of_not_le(t, kd, eb)
      G.g_nat_lt_zero_absurd({Nat.is_lt(Nat.add(x, kd), t) == True{} : Bool}, x, L.nat_lt_subst_r(x, Nat.sub(t, kd), 0n, hz, hlt))
    case True{}:
      +hsum = L.nat_add_lt_le_mono(x, Nat.sub(t, kd), kd, kd, hlt, L.nat_le_refl(kd))
      L.nat_lt_subst_r(Nat.add(x, kd), Nat.add(Nat.sub(t, kd), kd), t, L.nat_sub_add_cancel(t, kd, eb), hsum)

def g4l_sub_or_elim(+a: Bool, +b: Bool, ha: {a == True{} : Bool}, hor: {Bool.or(Bool.not(a), b) == True{} : Bool}) -> {b == True{} : Bool}:
  match a:
    case True{}:
      hor
    case False{}:
      L.bool_absurd({b == True{} : Bool}, ha)

def g4l_add_plus_succ(+s: Nat, +e: Nat) -> {Nat.add(s, 1n+e) == 1n+Nat.add(s, e) : Nat}:
  match s:
    case 0n:
      {==}
    case 1n+sp:
      %Equal.sym(Nat, Nat.add(sp, 1n+e), 1n+Nat.add(sp, e), g4l_add_plus_succ(sp, e)) : {1n+_ == 1n+(1n+Nat.add(sp, e)) : Nat}
      {==}

def g4l_dflash_step_in_table_dec(+c: Nat, +v: Nat, +m: Nat, +pad: Nat, +kd: Nat, admit: Bool, ead: {g4l_spec_step_fits(c, v, m, g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd)) == admit : Bool}) -> {Bool.or(Bool.not(admit), Nat.is_lt(Nat.add(Nat.add(c, v), kd), g4l_draft_rope_table_len(G4LdDFlash{}, m, pad))) == True{} : Bool}:
  match admit:
    case False{}:
      {==}
    case True{}:
      +tlen = g4l_draft_rope_table_len(G4LdDFlash{}, m, pad)
      +lim = g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd)
      +hw = g4l_spec_step_draft_within_rope(c, v, m, lim)
      +hlt_lim = g4l_sub_or_elim(g4l_spec_step_fits(c, v, m, lim), Nat.is_lt(Nat.add(c, v), lim), ead, hw)
      g4l_sub_lt_add_le_dec(Nat.add(c, v), tlen, kd, Nat.is_le(kd, tlen), {==}, hlt_lim)

# promise: Assistant's draft RoPE limit never exceeds its declared g4l_draft_rope_table_len, and that table never exceeds max_ctx so shared target and Assistant rope_c/rope_s declarations match.
# harm: an undersized Assistant table lets admitted steps read out of bounds, while a padded table mismatches the target's shared rope_c/rope_s tensor shape.
# catches: g4l_draft_rope_table_len pads G4LdAssist beyond max_ctx (Nat.add(m, pad)), or g4l_draft_rope_limit gives G4LdAssist the padded DFlash limit instead of g4l_draft_rope_table_len
law g4l_draft_rope_assist_within_ctx:
  for +m: Nat
  for +pad: Nat
  for +kd: Nat
  {Bool.and(Nat.is_le(g4l_draft_rope_limit(G4LdAssist{}, m, pad, kd), g4l_draft_rope_table_len(G4LdAssist{}, m, 0n)), Nat.is_le(g4l_draft_rope_table_len(G4LdAssist{}, m, pad), m)) == True{} : Bool}

def g4l_draft_rope_assist_within_ctx(m, pad, kd):
  +hl = L.nat_le_refl(m)
  %Equal.sym(Bool, Nat.is_le(m, m), True{}, hl) : {Bool.and(_, Nat.is_le(m, m)) == True{} : Bool}
  hl

# promise: Assistant's draft RoPE limit reaches the full allocated max_ctx RoPE table size without over-subtracting padding or draft_k.
# harm: shrinking Assistant's limit below max_ctx needlessly blocks valid boundary steps before the end of context.
# catches: g4l_draft_rope_limit returns 0n or subtracts draft_k, or g4l_draft_rope_table_len undersizes G4LdAssist (Nat.sub(m, 1n))
law g4l_draft_rope_assist_reaches_ctx:
  for +m: Nat
  for +pad: Nat
  for +kd: Nat
  {Nat.is_le(m, g4l_draft_rope_limit(G4LdAssist{}, m, pad, kd)) == True{} : Bool}

def g4l_draft_rope_assist_reaches_ctx(m, pad, kd):
  L.nat_le_refl(m)

# promise: DFlash's declared RoPE table length always covers the full target context `max_ctx` for prefill independently of speculative admission.
# harm: undersizing the DFlash RoPE table below `max_ctx` leaves prefill positions out of bounds in `rope128_c`/`rope128_s`.
# catches: g4l_draft_rope_table_len returns rope_pad alone for G4LdDFlash{} instead of max_ctx + rope_pad
law g4l_draft_rope_dflash_table_covers_ctx:
  for +m: Nat
  for +pad: Nat
  {Nat.is_le(m, g4l_draft_rope_table_len(G4LdDFlash{}, m, pad)) == True{} : Bool}

def g4l_draft_rope_dflash_table_covers_ctx(m, pad):
  L.nat_add_le_r(m, pad)

# promise: any positive DFlash RoPE limit plus draft_k candidate positions stays within the allocated padded DFlash RoPE table length.
# harm: omitting draft_k headroom or computing max_ctx + (rope_pad - draft_k) overruns rope128_c/rope128_s when drafting from cursor_out.
# catches: g4l_draft_rope_limit omits subtracting draft_k or adds rope_pad - draft_k which overruns when draft_k > rope_pad
law g4l_draft_rope_dflash_span_in_table:
  for +m: Nat
  for +pad: Nat
  for +kd: Nat
  {Bool.or(Nat.is_eq(g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd), 0n), Nat.is_le(Nat.add(g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd), kd), g4l_draft_rope_table_len(G4LdDFlash{}, m, pad))) == True{} : Bool}

def g4l_draft_rope_dflash_span_in_table(m, pad, kd):
  g4l_dflash_span_dec(Nat.add(m, pad), kd, Nat.is_le(kd, Nat.add(m, pad)), {==})

def g4l_add_lt_to_lt_sub(+a: Nat, +k: Nat, +t: Nat, hlt: {Nat.is_lt(Nat.add(a, k), t) == True{} : Bool}) -> {Nat.is_lt(a, Nat.sub(t, k)) == True{} : Bool}:
  match k t:
    case 0n _:
      +hsub = Equal.sym(Nat, Nat.sub(t, 0n), t, L.nat_sub_zero_r(t))
      +hl = L.nat_lt_subst_l(Nat.add(a, 0n), a, t, L.nat_add_zero_r(a), hlt)
      L.nat_lt_subst_r(a, t, Nat.sub(t, 0n), hsub, hl)
    case 1n+kp 0n:
      +hs = Equal.sym(Nat, Nat.add(a, 1n+kp), 1n+Nat.add(a, kp), g4l_add_plus_succ(a, kp))
      +habs = L.nat_lt_subst_l(Nat.add(a, 1n+kp), 1n+Nat.add(a, kp), 0n, g4l_add_plus_succ(a, kp), hlt)
      L.bool_absurd({Nat.is_lt(a, Nat.sub(0n, 1n+kp)) == True{} : Bool}, habs)
    case 1n+kp 1n+tp:
      +hrec = L.nat_lt_subst_l(Nat.add(a, 1n+kp), 1n+Nat.add(a, kp), 1n+tp, g4l_add_plus_succ(a, kp), hlt)
      g4l_add_lt_to_lt_sub(a, kp, tp, hrec)

def g4l_dflash_covers_table_aux(
  +c: Nat,
  +vp: Nat,
  +slack: Nat,
  +pad: Nat,
  +kd: Nat,
  fit_b: Bool,
  efit: {fit_b == Nat.is_lt(Nat.add(Nat.add(c, 1n+vp), kd), Nat.add(Nat.add(Nat.add(c, 1n+vp), slack), pad)) : Bool}
) -> {Bool.or(Bool.not(fit_b), g4l_spec_step_fits(c, 1n+vp, Nat.add(Nat.add(c, 1n+vp), slack), Nat.sub(Nat.add(Nat.add(Nat.add(c, 1n+vp), slack), pad), kd))) == True{} : Bool}:
  match fit_b:
    case False{}:
      {==}
    case True{}:
      +v = {1n+vp : Nat}
      +cv = Nat.add(c, v)
      +m = Nat.add(cv, slack)
      +tlen = Nat.add(m, pad)
      +lim = Nat.sub(tlen, kd)
      +m_assoc = Nat.add(c, Nat.add(v, slack))
      +h_m = L.nat_add_assoc(c, v, slack)
      +h_c_le_m = L.nat_le_subst_r(
        c,
        m_assoc,
        m,
        Equal.sym(Nat, m, m_assoc, h_m),
        L.nat_add_le_r(c, Nat.add(v, slack))
      )
      +h_sub_m = Equal.trans(
        Nat,
        Nat.sub(m, c),
        Nat.sub(m_assoc, c),
        Nat.add(v, slack),
        g4l_sub_subst_l(m, m_assoc, c, h_m),
        L.nat_add_sub_cancel_l(c, Nat.add(v, slack))
      )
      +h_v_le_sub_m = L.nat_le_subst_r(
        v,
        Nat.add(v, slack),
        Nat.sub(m, c),
        Equal.sym(Nat, Nat.sub(m, c), Nat.add(v, slack), h_sub_m),
        L.nat_add_le_r(v, slack)
      )
      +hlt_sum = Equal.sym(Bool, True{}, Nat.is_lt(Nat.add(cv, kd), tlen), efit)
      +hlt_cv_lim = g4l_add_lt_to_lt_sub(cv, kd, tlen, hlt_sum)
      +h_c_lt_lim = L.nat_le_lt_trans(c, cv, lim, L.nat_add_le_r(c, v), hlt_cv_lim)
      +h_c_le_lim = L.nat_lt_imp_le(c, lim, h_c_lt_lim)
      +hlt_vc_lim = L.nat_lt_subst_l(cv, Nat.add(v, c), lim, L.nat_add_comm(c, v), hlt_cv_lim)
      +h_v_lt_sub_lim = g4l_add_lt_to_lt_sub(v, c, lim, hlt_vc_lim)
      %Equal.sym(Bool, Nat.is_le(c, m), True{}, h_c_le_m) : {Bool.or(False{}, Bool.and(Nat.is_gt(v, 0n), Bool.and(Bool.and(_, Nat.is_le(v, Nat.sub(m, c))), Bool.and(Nat.is_le(c, lim), Nat.is_lt(v, Nat.sub(lim, c)))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(v, Nat.sub(m, c)), True{}, h_v_le_sub_m) : {Bool.or(False{}, Bool.and(Nat.is_gt(v, 0n), Bool.and(Bool.and(True{}, _), Bool.and(Nat.is_le(c, lim), Nat.is_lt(v, Nat.sub(lim, c)))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_le(c, lim), True{}, h_c_le_lim) : {Bool.or(False{}, Bool.and(Nat.is_gt(v, 0n), Bool.and(True{}, Bool.and(_, Nat.is_lt(v, Nat.sub(lim, c)))))) == True{} : Bool}
      %Equal.sym(Bool, Nat.is_lt(v, Nat.sub(lim, c)), True{}, h_v_lt_sub_lim) : {Bool.or(False{}, Bool.and(Nat.is_gt(v, 0n), Bool.and(True{}, Bool.and(True{}, _)))) == True{} : Bool}
      {==}

# promise: whenever DFlash's actual RoPE table length strictly exceeds `cursor + verify_rows + draft_k` for a positive target-safe verify step (`cursor + verify_rows <= max_ctx`), `g4l_spec_step_fits` admits the step against `g4l_draft_rope_limit`.
# harm: dropping rope_pad or reserving extra headroom beyond draft_k stalls reachable speculative verify steps even when the allocated DFlash RoPE table has enough rows.
# catches: g4l_draft_rope_limit ignores rope_pad, returns 0n, or reserves an extra headroom row beyond draft_k (table_len - kd - 1)
law g4l_draft_rope_dflash_covers_padded_ctx:
  for +c: Nat
  for +vp: Nat
  for +slack: Nat
  for +pad: Nat
  for +kd: Nat
  {Bool.or(
    Bool.not(Nat.is_lt(Nat.add(Nat.add(c, 1n+vp), kd), g4l_draft_rope_table_len(G4LdDFlash{}, Nat.add(Nat.add(c, 1n+vp), slack), pad))),
    g4l_spec_step_fits(c, 1n+vp, Nat.add(Nat.add(c, 1n+vp), slack), g4l_draft_rope_limit(G4LdDFlash{}, Nat.add(Nat.add(c, 1n+vp), slack), pad, kd))
  ) == True{} : Bool}

def g4l_draft_rope_dflash_covers_padded_ctx(c, vp, slack, pad, kd):
  +v = {1n+vp : Nat}
  +cv = Nat.add(c, v)
  +tlen = Nat.add(Nat.add(cv, slack), pad)
  g4l_dflash_covers_table_aux(c, vp, slack, pad, kd, Nat.is_lt(Nat.add(cv, kd), tlen), {==})

# promise: every DFlash step admitted against g4l_draft_rope_limit keeps cursor + verify_rows + draft_k strictly below the allocated DFlash RoPE table length.
# harm: omitting draft_k headroom lets DFlash block passes index past rope128_c/rope128_s when drafting from cursor_out = cursor + verify_rows.
# catches: g4l_draft_rope_limit drops the draft_k subtraction or g4l_spec_step_fits uses <= instead of <
law g4l_spec_step_dflash_stays_in_table:
  for +c: Nat
  for +v: Nat
  for +m: Nat
  for +pad: Nat
  for +kd: Nat
  {Bool.or(Bool.not(g4l_spec_step_fits(c, v, m, g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd))), Nat.is_lt(Nat.add(Nat.add(c, v), kd), g4l_draft_rope_table_len(G4LdDFlash{}, m, pad))) == True{} : Bool}

def g4l_spec_step_dflash_stays_in_table(c, v, m, pad, kd):
  +lim = g4l_draft_rope_limit(G4LdDFlash{}, m, pad, kd)
  g4l_dflash_step_in_table_dec(c, v, m, pad, kd, g4l_spec_step_fits(c, v, m, lim), {==})
