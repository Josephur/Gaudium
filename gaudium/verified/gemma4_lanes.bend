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
# - Sliding-window ring bounds (`g4l_ring_ok`): two-sided bounds ensuring `ring` holds at least
#   `window + max_rows - 1` (or `window + max_rows + 1` with an Assistant drafter) and at most
#   the kernel's `max_ring`.
# - Per-lane & total HBM accounting (`g4l_layer_kv_bytes`, `g4l_lane_bytes`,
#   `g4l_total_plan_bytes`, `g4l_lane_act_bytes`): KV-shared layers allocate 0 KV/ring bytes per
#   lane, per-lane bytes equal unshared KV + unshared rings + DFlash per-lane state + I/O scalars,
#   the multi-lane plan covers `lanes * lane_bytes + shared_bytes` monotonically in `lanes`, and
#   the lane activation arena covers shared I/O + step scratch + `sp_copies` extra lane copies.
# - Exclusive job admission (`g4l_job_exclusive`): requests carrying images or audio run
#   exclusively in lanes whenever the engine uses shared vision/audio buffers.
# - Lane admission rule (`g4l_lanes_allowed`): calibration loads with shared engine-wide state
#   and DFlash + active vision loads when DFlash lacks vision support refuse multi-lane serving;
#   plain K=0, Assistant, and supported DFlash modes admit lanes.
# - Batched speculative context & RoPE bounds (`g4l_spec_step_fits`): verifies `verify_rows > 0`,
#   `cursor + verify_rows <= max_ctx`, and when `draft_k > 0`, `cursor + verify_rows < draft_rope_len`.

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

# promise: a batch-invariant and FP8-safe norm mode is accepted for any lane count and precision.
# harm: safe row normalization would be refused on valid single-lane or multi-lane loads.
# catches: g4l_norm_allowed returns False{} unconditionally or refuses safe norms in multi-lane / FP8
law g4l_safe_norm_allowed:
  for +lanes: Nat
  for fp8: Bool
  {g4l_norm_allowed(lanes, fp8, True{}, True{}) == True{} : Bool}

def g4l_safe_norm_allowed(lanes, fp8):
  %Equal.sym(Bool, Bool.or(Nat.is_le(lanes, 1n), True{}), True{}, G.g_bool_or_true_r(Nat.is_le(lanes, 1n))) : {Bool.and(_, Bool.or(Bool.not(fp8), True{})) == True{} : Bool}
  G.g_bool_or_true_r(Bool.not(fp8))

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

# ============================================================================
# 3. Sliding-Window Ring Bounds
# ============================================================================

# Whether a sliding-attention ring of `ring` slots satisfies both lower and upper bounds:
# - plain/DFlash: `ring >= window + max(max_rows, 1) - 1`
# - Assistant:    `ring >= window + max(max_rows, 1) + 1`
# - kernel limit: `ring <= max_ring`
# Written overflow-free (subtraction against `ring - window` rather than `Nat.add` on inputs).
def g4l_ring_ok(+ring: Nat, +window: Nat, +max_rows: Nat, is_assist: Bool, +max_ring: Nat) -> Bool:
  match is_assist:
    case True{}:
      Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_lt(Nat.max(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring))
    case False{}:
      Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_le(Nat.sub(max_rows, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring))

def g4l_nat_max_one_l(+r: Nat) -> {Nat.max(1n+r, 1n) == 1n+r : Nat}:
  match r:
    case 0n: {==}
    case 1n+_: {==}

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
      %Equal.sym(Nat, Nat.max(1n+rp, 1n), 1n+rp, g4l_nat_max_one_l(rp)) : {Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_lt(_, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Nat.is_lt(1n+rp, Nat.sub(ring, window)), False{}, L.nat_le_lt_false(1n+rp, Nat.sub(ring, window), L.nat_lt_imp_le(Nat.sub(ring, window), 1n+rp, h_succ_lt))) : {Bool.and(Bool.and(Nat.is_le(window, ring), _), Nat.is_le(ring, max_ring)) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Nat.is_le(window, ring), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(window, ring))) : {Bool.and(_, Nat.is_le(ring, max_ring)) == False{} : Bool}
      {==}

def g4l_ring_too_small_plain.go(
  +ring: Nat,
  +window: Nat,
  +rp: Nat,
  is_assist: Bool,
  +max_ring: Nat,
  bw: Bool,
  ebw: {bw == Nat.is_le(window, ring) : Bool},
  blt: Bool,
  eblt: {blt == Nat.is_lt(ring, Nat.add(window, rp)) : Bool}
) -> {Bool.and(g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring), blt) == False{} : Bool}:
  match is_assist bw blt:
    case _ _ False{}:
      G.g_bool_and_false_r(g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring))
    case True{} False{} True{}:
      %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_lt(Nat.max(1n+rp, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
      {==}
    case False{} False{} True{}:
      %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_le(Nat.sub(1n+rp, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
      {==}
    case _ True{} True{}:
      +hw = Equal.sym(Bool, True{}, Nat.is_le(window, ring), ebw)
      +hlt = Equal.sym(Bool, True{}, Nat.is_lt(ring, Nat.add(window, rp)), eblt)
      %Equal.sym(Bool, g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring), False{}, g4l_ring_too_small_plain.dec(ring, window, rp, is_assist, max_ring, hw, hlt)) : {Bool.and(_, True{}) == False{} : Bool}
      {==}

# promise: a sliding ring smaller than window + max_rows - 1 is refused.
# harm: unvalidated future or verify rows wrap and overwrite keys still inside the sliding window.
# catches: g4l_ring_ok ignores max_rows and only checks window <= ring
law g4l_ring_below_window_rows_refused:
  for +ring: Nat
  for +window: Nat
  for +rp: Nat
  for is_assist: Bool
  for +max_ring: Nat
  {Bool.and(g4l_ring_ok(ring, window, 1n+rp, is_assist, max_ring), Nat.is_lt(ring, Nat.add(window, rp))) == False{} : Bool}

def g4l_ring_below_window_rows_refused(ring, window, rp, is_assist, max_ring):
  g4l_ring_too_small_plain.go(ring, window, rp, is_assist, max_ring, Nat.is_le(window, ring), {==}, Nat.is_lt(ring, Nat.add(window, rp)), {==})

def g4l_ring_too_small_assist_step(
  +ring: Nat,
  +window: Nat,
  +rp: Nat,
  +max_ring: Nat,
  hw: {Nat.is_le(window, ring) == True{} : Bool},
  hlt: {Nat.is_lt(ring, Nat.add(Nat.add(window, 1n+rp), 1n)) == True{} : Bool}
) -> {g4l_ring_ok(ring, window, 1n+rp, True{}, max_ring) == False{} : Bool}:
  +h_assoc = L.nat_add_assoc(window, 1n+rp, 1n)
  +h_lt2 = L.nat_lt_subst_r(ring, Nat.add(Nat.add(window, 1n+rp), 1n), Nat.add(window, Nat.add(1n+rp, 1n)), h_assoc, hlt)
  +h_sub = g4l_sub_gt_from_add_lt(window, Nat.add(1n+rp, 1n), ring, hw, h_lt2)
  +h_sub2 = L.nat_lt_subst_r(Nat.sub(ring, window), Nat.add(1n+rp, 1n), 1n+(1n+rp), L.nat_add_comm(1n+rp, 1n), h_sub)
  +h_le = Equal.sym(Bool, Nat.is_lt(Nat.sub(ring, window), 1n+(1n+rp)), Nat.is_le(Nat.sub(ring, window), 1n+rp), L.nat_lt_succ_eq_le(Nat.sub(ring, window), 1n+rp))
  +h_not_lt = L.nat_le_lt_false(1n+rp, Nat.sub(ring, window), Equal.trans(Bool, Nat.is_le(Nat.sub(ring, window), 1n+rp), Nat.is_lt(Nat.sub(ring, window), 1n+(1n+rp)), True{}, h_le, h_sub2))
  %Equal.sym(Nat, Nat.max(1n+rp, 1n), 1n+rp, g4l_nat_max_one_l(rp)) : {Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_lt(_, Nat.sub(ring, window))), Nat.is_le(ring, max_ring)) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(1n+rp, Nat.sub(ring, window)), False{}, h_not_lt) : {Bool.and(Bool.and(Nat.is_le(window, ring), _), Nat.is_le(ring, max_ring)) == False{} : Bool}
  %Equal.sym(Bool, Bool.and(Nat.is_le(window, ring), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(window, ring))) : {Bool.and(_, Nat.is_le(ring, max_ring)) == False{} : Bool}
  {==}

def g4l_ring_assist_small.go(
  +ring: Nat,
  +window: Nat,
  +rp: Nat,
  +max_ring: Nat,
  bw: Bool,
  ebw: {bw == Nat.is_le(window, ring) : Bool},
  blt: Bool,
  eblt: {blt == Nat.is_lt(ring, Nat.add(Nat.add(window, 1n+rp), 1n)) : Bool}
) -> {Bool.and(g4l_ring_ok(ring, window, 1n+rp, True{}, max_ring), blt) == False{} : Bool}:
  match bw blt:
    case _ False{}:
      G.g_bool_and_false_r(g4l_ring_ok(ring, window, 1n+rp, True{}, max_ring))
    case False{} True{}:
      %ebw : {Bool.and(Bool.and(Bool.and(_, Nat.is_lt(Nat.max(1n+rp, 1n), Nat.sub(ring, window))), Nat.is_le(ring, max_ring)), True{}) == False{} : Bool}
      {==}
    case True{} True{}:
      +hw = Equal.sym(Bool, True{}, Nat.is_le(window, ring), ebw)
      +hlt0 = Equal.sym(Bool, True{}, Nat.is_lt(ring, Nat.add(Nat.add(window, 1n+rp), 1n)), eblt)
      %Equal.sym(Bool, g4l_ring_ok(ring, window, 1n+rp, True{}, max_ring), False{}, g4l_ring_too_small_assist_step(ring, window, rp, max_ring, hw, hlt0)) : {Bool.and(_, True{}) == False{} : Bool}
      {==}

# promise: with an Assistant drafter, a ring smaller than window + max_rows + 1 is refused.
# harm: Assistant drafter softmax over window + 1 validated keys reads rows overwritten by unverified verify slots.
# catches: g4l_ring_ok ignores is_assist and applies the plain window + max_rows - 1 bound to Assistant too
law g4l_ring_assist_below_bound_refused:
  for +ring: Nat
  for +window: Nat
  for +rp: Nat
  for +max_ring: Nat
  {Bool.and(g4l_ring_ok(ring, window, 1n+rp, True{}, max_ring), Nat.is_lt(ring, Nat.add(Nat.add(window, 1n+rp), 1n))) == False{} : Bool}

def g4l_ring_assist_below_bound_refused(ring, window, rp, max_ring):
  g4l_ring_assist_small.go(ring, window, rp, max_ring, Nat.is_le(window, ring), {==}, Nat.is_lt(ring, Nat.add(Nat.add(window, 1n+rp), 1n)), {==})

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
      %Equal.sym(Bool, Nat.is_le(ring, max_ring), False{}, hfalse) : {Bool.and(Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_lt(Nat.max(max_rows, 1n), Nat.sub(ring, window))), _), True{}) == False{} : Bool}
      %Equal.sym(Bool, Bool.and(Bool.and(Nat.is_le(window, ring), Nat.is_lt(Nat.max(max_rows, 1n), Nat.sub(ring, window))), False{}), False{}, G.g_bool_and_false_r(Bool.and(Nat.is_le(window, ring), Nat.is_lt(Nat.max(max_rows, 1n), Nat.sub(ring, window))))) : {Bool.and(_, True{}) == False{} : Bool}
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

# promise: a standard power-of-two sliding ring with headroom below max_ring is admitted for both plain and Assistant drafters.
# harm: overly strict ring checks refuse standard configurations or constant false blocks all sliding-window loads.
# catches: g4l_ring_ok returns False{} unconditionally
law g4l_ring_pow2_with_headroom_ok:
  for is_assist: Bool
  {g4l_ring_ok(1024n, 512n, 1n, is_assist, 4096n) == True{} : Bool}

def g4l_ring_pow2_with_headroom_ok(is_assist):
  match is_assist:
    case True{}: {==}
    case False{}: {==}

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

def g4l_mul_dist_caches(+l: Nat, +uk: Nat, +ur: Nat, +dk: Nat, +dr: Nat, +io: Nat) -> {Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, dk)), Nat.mul(l, Nat.add(ur, dr))), Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}:
  %Equal.sym(Nat, Nat.mul(l, Nat.add(uk, dk)), Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), L.nat_mul_add_dist_l(l, uk, dk)) : {Nat.add(Nat.add(_, Nat.mul(l, Nat.add(ur, dr))), Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %Equal.sym(Nat, Nat.mul(l, Nat.add(ur, dr)), Nat.add(Nat.mul(l, ur), Nat.mul(l, dr)), L.nat_mul_add_dist_l(l, ur, dr)) : {Nat.add(Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), _), Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, dk)), Nat.add(Nat.mul(l, ur), Nat.mul(l, dr))), Nat.add(Nat.add(Nat.mul(l, uk), Nat.mul(l, ur)), Nat.add(Nat.mul(l, dk), Nat.mul(l, dr))), g4l_add4_inner(Nat.mul(l, uk), Nat.mul(l, dk), Nat.mul(l, ur), Nat.mul(l, dr))) : {Nat.add(_, Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %L.nat_mul_add_dist_l(l, uk, ur) : {Nat.add(Nat.add(_, Nat.add(Nat.mul(l, dk), Nat.mul(l, dr))), Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %L.nat_mul_add_dist_l(l, dk, dr) : {Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, ur)), _), Nat.mul(l, io)) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(dk, dr))), Nat.mul(l, io)), Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.add(Nat.mul(l, Nat.add(dk, dr)), Nat.mul(l, io))), L.nat_add_assoc(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(dk, dr)), Nat.mul(l, io))) : {_ == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  %L.nat_mul_add_dist_l(l, Nat.add(dk, dr), io) : {Nat.add(Nat.mul(l, Nat.add(uk, ur)), _) == Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))) : Nat}
  Equal.sym(Nat, Nat.mul(l, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io))), Nat.add(Nat.mul(l, Nat.add(uk, ur)), Nat.mul(l, Nat.add(Nat.add(dk, dr), io))), L.nat_mul_add_dist_l(l, Nat.add(uk, ur), Nat.add(Nat.add(dk, dr), io)))

# promise: the Gemma 4 per-arena breakdown (weights, KV arena, ring arena, activation arena, workspace) conserves exact total planned bytes.
# harm: arena allocation sizes could drift from the multi-lane fit check and panic during HBM allocation or misreport capacity.
# catches: g4l_arena_cache_bytes multiplies Nat.sub(lanes, 1n) instead of lanes while g4l_total_plan_bytes keeps lanes
law g4l_arenas_conserve_total:
  for +lanes: Nat
  for +uk: Nat
  for +ur: Nat
  for +df_kv: Nat
  for +df_ring: Nat
  for +io: Nat
  for +sh_act: Nat
  for +w: Nat
  for +ws: Nat
  {Nat.add(
    Nat.add(w, ws),
    Nat.add(
      Nat.add(g4l_arena_cache_bytes(uk, df_kv, lanes), g4l_arena_cache_bytes(ur, df_ring, lanes)),
      Nat.add(sh_act, Nat.mul(lanes, io))
    )
  ) == g4l_total_plan_bytes(
    lanes,
    g4l_lane_bytes(uk, ur, Nat.add(df_kv, df_ring), io),
    Nat.add(w, Nat.add(sh_act, ws))
  ) : Nat}

def g4l_arenas_conserve_total(lanes, uk, ur, df_kv, df_ring, io, sh_act, w, ws):
  +kv = Nat.mul(lanes, Nat.add(uk, df_kv))
  +rg = Nat.mul(lanes, Nat.add(ur, df_ring))
  +li = Nat.mul(lanes, io)
  +ml = Nat.mul(lanes, Nat.add(Nat.add(uk, ur), Nat.add(Nat.add(df_kv, df_ring), io)))
  +rhs = Nat.add(Nat.add(w, Nat.add(sh_act, ws)), ml)
  %L.nat_add_comm(li, sh_act) : {Nat.add(Nat.add(w, ws), Nat.add(Nat.add(kv, rg), _)) == rhs : Nat}
  %L.nat_add_assoc(Nat.add(kv, rg), li, sh_act) : {Nat.add(Nat.add(w, ws), _) == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(kv, rg), li), ml, g4l_mul_dist_caches(lanes, uk, ur, df_kv, df_ring, io)) : {Nat.add(Nat.add(w, ws), Nat.add(_, sh_act)) == rhs : Nat}
  %L.nat_add_comm(sh_act, ml) : {Nat.add(Nat.add(w, ws), _) == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(w, ws), Nat.add(sh_act, ml)), Nat.add(Nat.add(w, sh_act), Nat.add(ws, ml)), g4l_add4_inner(w, ws, sh_act, ml)) : {_ == rhs : Nat}
  %Equal.sym(Nat, Nat.add(Nat.add(w, sh_act), Nat.add(ws, ml)), Nat.add(w, Nat.add(sh_act, Nat.add(ws, ml))), L.nat_add_assoc(w, sh_act, Nat.add(ws, ml))) : {_ == rhs : Nat}
  %L.nat_add_assoc(sh_act, ws, ml) : {Nat.add(w, _) == rhs : Nat}
  Equal.sym(Nat, Nat.add(Nat.add(w, Nat.add(sh_act, ws)), ml), Nat.add(w, Nat.add(Nat.add(sh_act, ws), ml)), L.nat_add_assoc(w, Nat.add(sh_act, ws), ml))

# ============================================================================
# 5. Exclusive Job Admission (Images & Audio)
# ============================================================================

# Whether a queued request must take the card alone in lane mode: true whenever the engine
# uses shared per-request media buffers and the request carries images OR audio clips.
def g4l_job_exclusive(has_images: Bool, has_audio: Bool, shared_media_buffers: Bool) -> Bool:
  Bool.and(shared_media_buffers, Bool.or(has_images, has_audio))

# promise: a request carrying images runs exclusively in lanes whenever shared media buffers are active.
# harm: concurrent lanes overwrite shared vis_feat/tower scratch during multimodal prefill, corrupting responses.
# catches: g4l_job_exclusive checks has_audio alone and ignores has_images
law g4l_images_run_exclusive:
  for has_audio: Bool
  {g4l_job_exclusive(True{}, has_audio, True{}) == True{} : Bool}

def g4l_images_run_exclusive(has_audio):
  {==}

# promise: a request carrying audio clips runs exclusively in lanes whenever shared media buffers are active.
# harm: concurrent lanes overwrite shared audio/feature buffers during audio prefill, corrupting transcriptions.
# catches: g4l_job_exclusive checks has_images alone and ignores has_audio
law g4l_audio_run_exclusive:
  for has_images: Bool
  {g4l_job_exclusive(has_images, True{}, True{}) == True{} : Bool}

def g4l_audio_run_exclusive(has_images):
  match has_images:
    case True{}: {==}
    case False{}: {==}

# promise: a plain text request without images or audio is not marked exclusive and can batch across lanes.
# harm: text requests lose all multi-lane throughput because each request drains and hogs the card.
# catches: g4l_job_exclusive returns shared_media_buffers unconditionally
law g4l_text_only_not_exclusive:
  for shared: Bool
  {g4l_job_exclusive(False{}, False{}, shared) == False{} : Bool}

def g4l_text_only_not_exclusive(shared):
  match shared:
    case True{}: {==}
    case False{}: {==}

# promise: when media buffers are per-lane rather than shared (`shared_media_buffers == False{}`), multimodal requests never require exclusive lane access.
# harm: image and audio requests remain serialized even after per-lane media buffers are enabled.
# catches: g4l_job_exclusive ignores shared_media_buffers and returns Bool.or(has_images, has_audio)
law g4l_private_media_not_exclusive:
  for img: Bool
  for aud: Bool
  {g4l_job_exclusive(img, aud, False{}) == False{} : Bool}

def g4l_private_media_not_exclusive(img, aud):
  {==}

# ============================================================================
# 6. Gemma 4 Multi-Lane Enablement Rule
# ============================================================================

# Whether a Gemma 4 load may serve more than one lane concurrently (`--parallel > 1`).
# Calibration loads with shared engine-wide accumulators run single-stream; DFlash with active
# vision runs single-stream when `dflash_vision_ok == False`; plain K=0, Assistant, and
# vision-capable/text DFlash admit lanes.
def g4l_lanes_allowed(shared_calib_state: Bool, +is_dflash: Bool, is_assist: Bool, has_vision: Bool, dflash_vision_ok: Bool) -> Bool:
  Bool.and(
    Bool.not(shared_calib_state),
    Bool.and(
      Bool.not(Bool.and(is_dflash, is_assist)),
      Bool.not(Bool.and(is_dflash, Bool.and(has_vision, Bool.not(dflash_vision_ok))))
    )
  )

# promise: a Gemma 4 calibration load with shared engine-wide state never runs multiple concurrent lanes.
# harm: concurrent requests mix or overwrite shared calibration accumulators.
# catches: g4l_lanes_allowed ignores shared_calib_state
law g4l_shared_calib_refuses_lanes:
  for d: Bool
  for a: Bool
  for v: Bool
  for dv: Bool
  {g4l_lanes_allowed(True{}, d, a, v, dv) == False{} : Bool}

def g4l_shared_calib_refuses_lanes(d, a, v, dv):
  {==}

# promise: a Gemma 4 DFlash load with active vision refuses multi-lane serving when the drafter lacks vision support.
# harm: server advertises lanes while engine rejects DFlash+vision or skips image prompt routing.
# catches: g4l_lanes_allowed omits the has_vision and not(dflash_vision_ok) guard when is_dflash is True{}
law g4l_dflash_with_vision_refuses_lanes:
  for c: Bool
  for a: Bool
  {g4l_lanes_allowed(c, True{}, a, True{}, False{}) == False{} : Bool}

def g4l_dflash_with_vision_refuses_lanes(c, a):
  match c a:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: DFlash and Assistant flags cannot both be active in Gemma 4 lane admission.
# harm: contradictory drafter modes could be admitted simultaneously into lane planning.
# catches: g4l_lanes_allowed omits the mutual exclusion between is_dflash and is_assist
law g4l_dflash_assist_exclusive:
  for c: Bool
  for v: Bool
  for dv: Bool
  {g4l_lanes_allowed(c, True{}, True{}, v, dv) == False{} : Bool}

def g4l_dflash_assist_exclusive(c, v, dv):
  match c:
    case True{}: {==}
    case False{}: {==}

# promise: plain K=0 text-only serving without shared calibration state admits multi-lane serving.
# harm: returning False unconditionally silently reduces every eligible model down to one lane.
# catches: g4l_lanes_allowed returns False{} unconditionally
law g4l_plain_text_k0_allows_lanes:
  for dv: Bool
  {g4l_lanes_allowed(False{}, False{}, False{}, False{}, dv) == True{} : Bool}

def g4l_plain_text_k0_allows_lanes(dv):
  {==}

# ============================================================================
# 7. Batched Speculative Step Context Boundary & RoPE Headroom
# ============================================================================

# Whether a speculative verify-and-draft step starting at `cursor` (`verify_rows` target rows,
# followed by `draft_k` drafter passes at `cursor_out <= cursor + verify_rows`) fits inside `max_ctx`
# and `draft_rope_len`:
# - `verify_rows > 0`,
# - target verification stays within `max_ctx` (`cursor <= max_ctx` and `verify_rows <= max_ctx - cursor`),
# - when `draft_k > 0`, draft passes stay strictly below `draft_rope_len` (`cursor + verify_rows < draft_rope_len`).
def g4l_spec_step_fits(+cursor: Nat, +verify_rows: Nat, +draft_k: Nat, +max_ctx: Nat, +draft_rope_len: Nat) -> Bool:
  ctx_ok = Bool.and(Nat.is_le(cursor, max_ctx), Nat.is_le(verify_rows, Nat.sub(max_ctx, cursor)))
  draft_ok = Bool.pick(Bool, Nat.is_gt(draft_k, 0n), Bool.and(Nat.is_le(cursor, draft_rope_len), Nat.is_lt(verify_rows, Nat.sub(draft_rope_len, cursor))), True{})
  Bool.and(Nat.is_gt(verify_rows, 0n), Bool.and(ctx_ok, draft_ok))

def g4l_spec_add_sub_eq(+c: Nat, +m: Nat, hc: {Nat.is_le(c, m) == True{} : Bool}) -> {Nat.add(c, Nat.sub(m, c)) == m : Nat}:
  Equal.trans(Nat, Nat.add(c, Nat.sub(m, c)), Nat.add(Nat.sub(m, c), c), m, L.nat_add_comm(c, Nat.sub(m, c)), L.nat_sub_add_cancel(m, c, hc))

def g4l_spec_draft_rope.inner(
  +c: Nat,
  +v: Nat,
  +kd_m1: Nat,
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
  +kd_m1: Nat,
  +m: Nat,
  +rl: Nat,
  bv: Bool,
  ebv: {bv == Nat.is_gt(v, 0n) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, 1n+kd_m1, m, rl)), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}:
  match bv:
    case False{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      +draft_ok = Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c)))
      %ebv : {Bool.or(Bool.not(Bool.and(_, Bool.and(ctx_ok, draft_ok))), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}
      {==}
    case True{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      g4l_spec_draft_rope.inner(c, v, kd_m1, m, rl, ctx_ok, Nat.is_le(c, rl), {==}, Nat.is_lt(v, Nat.sub(rl, c)), {==}, Equal.sym(Bool, True{}, Nat.is_gt(v, 0n), ebv), {==})

# promise: when draft_k > 0, an admitted batched speculative step keeps cursor + verify_rows strictly below draft_rope_len so draft passes stay inside the drafter's RoPE table.
# harm: cursor_out = cursor + verify_rows reaches or exceeds draft_rope_len and indexes past the end of rope_c/rope_s during drafter passes.
# catches: g4l_spec_step_fits uses Nat.is_le(verify_rows, Nat.sub(draft_rope_len, cursor)) instead of Nat.is_lt
law g4l_spec_step_draft_within_rope:
  for +c: Nat
  for +v: Nat
  for +kd_m1: Nat
  for +m: Nat
  for +rl: Nat
  {Bool.or(Bool.not(g4l_spec_step_fits(c, v, 1n+kd_m1, m, rl)), Nat.is_lt(Nat.add(c, v), rl)) == True{} : Bool}

def g4l_spec_step_draft_within_rope(c, v, kd_m1, m, rl):
  g4l_spec_draft_rope.go(c, v, kd_m1, m, rl, Nat.is_gt(v, 0n), {==})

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
  +k: Nat,
  +m: Nat,
  +rl: Nat,
  draft_ok: Bool,
  bcm: Bool,
  ebcm: {bcm == Nat.is_le(c, m) : Bool},
  bvm: Bool,
  ebvm: {bvm == Nat.is_le(v, Nat.sub(m, c)) : Bool},
  hv: {Nat.is_gt(v, 0n) == True{} : Bool},
  hdok: {draft_ok == Bool.pick(Bool, Nat.is_gt(k, 0n), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), True{}) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, k, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}:
  match bcm bvm:
    case False{} _:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.pick(Bool, Nat.is_gt(k, 0n), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), True{})))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %hdok : {Bool.or(Bool.not(Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), _)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebcm : {Bool.or(Bool.not(Bool.and(Bool.and(_, Nat.is_le(v, Nat.sub(m, c))), draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{} False{}:
      %Equal.sym(Bool, Nat.is_gt(v, 0n), True{}, hv) : {Bool.or(Bool.not(Bool.and(_, Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), Bool.pick(Bool, Nat.is_gt(k, 0n), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), True{})))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %hdok : {Bool.or(Bool.not(Bool.and(Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c))), _)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebcm : {Bool.or(Bool.not(Bool.and(Bool.and(_, Nat.is_le(v, Nat.sub(m, c))), draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      %ebvm : {Bool.or(Bool.not(Bool.and(_, draft_ok)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{} True{}:
      +hc = Equal.sym(Bool, True{}, Nat.is_le(c, m), ebcm)
      +hle = Equal.sym(Bool, True{}, Nat.is_le(v, Nat.sub(m, c)), ebvm)
      +hm = g4l_spec_verify_bound.aux(c, v, m, hc, hle)
      %Equal.sym(Bool, Nat.is_le(Nat.add(c, v), m), True{}, hm) : {Bool.or(Bool.not(g4l_spec_step_fits(c, v, k, m, rl)), _) == True{} : Bool}
      G.g_bool_or_true_r(Bool.not(g4l_spec_step_fits(c, v, k, m, rl)))

def g4l_spec_verify.go(
  +c: Nat,
  +v: Nat,
  +k: Nat,
  +m: Nat,
  +rl: Nat,
  bv: Bool,
  ebv: {bv == Nat.is_gt(v, 0n) : Bool}
) -> {Bool.or(Bool.not(g4l_spec_step_fits(c, v, k, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}:
  match bv:
    case False{}:
      +ctx_ok = Bool.and(Nat.is_le(c, m), Nat.is_le(v, Nat.sub(m, c)))
      +draft_ok = Bool.pick(Bool, Nat.is_gt(k, 0n), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), True{})
      %ebv : {Bool.or(Bool.not(Bool.and(_, Bool.and(ctx_ok, draft_ok))), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}
      {==}
    case True{}:
      +draft_ok = Bool.pick(Bool, Nat.is_gt(k, 0n), Bool.and(Nat.is_le(c, rl), Nat.is_lt(v, Nat.sub(rl, c))), True{})
      g4l_spec_verify.inner(c, v, k, m, rl, draft_ok, Nat.is_le(c, m), {==}, Nat.is_le(v, Nat.sub(m, c)), {==}, Equal.sym(Bool, True{}, Nat.is_gt(v, 0n), ebv), {==})

# promise: every admitted batched speculative step keeps cursor + verify_rows within max_ctx.
# harm: target verification rows overrun max_ctx KV/RoPE bounds.
# catches: g4l_spec_step_fits drops the Nat.is_le(verify_rows, Nat.sub(max_ctx, cursor)) check
law g4l_spec_step_verify_within_ctx:
  for +c: Nat
  for +v: Nat
  for +k: Nat
  for +m: Nat
  for +rl: Nat
  {Bool.or(Bool.not(g4l_spec_step_fits(c, v, k, m, rl)), Nat.is_le(Nat.add(c, v), m)) == True{} : Bool}

def g4l_spec_step_verify_within_ctx(c, v, k, m, rl):
  g4l_spec_verify.go(c, v, k, m, rl, Nat.is_gt(v, 0n), {==})

# promise: a degenerate step with zero verify rows is always refused.
# harm: empty step dispatch stalls cursor progress or launches a zero-row kernel step.
# catches: g4l_spec_step_fits drops the Nat.is_gt(verify_rows, 0n) guard
law g4l_spec_step_refuses_zero_rows:
  for +c: Nat
  for +k: Nat
  for +m: Nat
  for +rl: Nat
  {g4l_spec_step_fits(c, 0n, k, m, rl) == False{} : Bool}

def g4l_spec_step_refuses_zero_rows(c, k, m, rl):
  {==}

# promise: when draft_k == 0, a step reaching the exact context limit cursor + verify_rows == max_ctx is admitted regardless of draft_rope_len.
# harm: returning False unconditionally or forcing strict RoPE headroom for K=0 tails blocks the final valid context token.
# catches: g4l_spec_step_fits returns False{} unconditionally or refuses draft_k == 0n when cursor + verify_rows == max_ctx
law g4l_spec_step_k0_accepts_ctx_edge:
  for +c: Nat
  for +vp: Nat
  for +rl: Nat
  {g4l_spec_step_fits(c, 1n+vp, 0n, Nat.add(c, 1n+vp), rl) == True{} : Bool}

def g4l_spec_step_k0_accepts_ctx_edge(c, vp, rl):
  +m = Nat.add(c, 1n+vp)
  %Equal.sym(Bool, Nat.is_le(c, m), True{}, L.nat_add_le_r(c, 1n+vp)) : {Bool.and(Bool.and(_, Nat.is_le(1n+vp, Nat.sub(m, c))), True{}) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(m, c), 1n+vp, g4l_sub_add_exact(c, 1n+vp)) : {Bool.and(Nat.is_le(1n+vp, _), True{}) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(1n+vp, 1n+vp), True{}, L.nat_le_refl(1n+vp)) : {Bool.and(_, True{}) == True{} : Bool}
  {==}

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
