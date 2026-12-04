# Slice — Verified Gemma 4 Parallel Lanes & Multi-Request Accounting
# Formally specifies and proves the safety and memory invariants for batched Gemma 4 lanes
# (`--parallel N` across E2B, E4B, 12B, 31B in BF16 and FP8):
#
# - RMS normalization mode (`g4l_norm_row_required`): multi-lane execution (`lanes > 1`) and
#   FP8 weight execution both require `G4NormMode::Row`, because vendor `rms_norm_fwd_bf16` shifts
#   `1 / rms` by 1-2 ULPs when the batch column count changes.
# - KV-sharing binding (`g4l_kv_source_valid`): layers at or past `first_shared` must read an
#   unshared source below `first_shared` (when `first_shared > 0`); unshared layers bind self.
# - Sliding-window ring bounds (`g4l_ring_ok`): two-sided bounds ensuring `ring` holds at least
#   `window + max_rows - 1` (or `window + max_rows + 1` with an Assistant drafter) and at most
#   the kernel's `max_ring`.
# - Per-lane & total HBM accounting (`g4l_layer_kv_bytes`, `g4l_lane_bytes`,
#   `g4l_total_plan_bytes`): KV-shared layers allocate 0 KV/ring bytes per lane, per-lane bytes
#   equal unshared KV + unshared rings + DFlash per-lane state + I/O scalars, and the multi-lane
#   plan covers `lanes * lane_bytes + shared_bytes` monotonically in `lanes`.
# - Exclusive job admission (`g4l_job_exclusive`): requests carrying images or audio run
#   exclusively in lanes whenever the engine uses shared vision/audio buffers.
# - Lane admission rule (`g4l_lanes_allowed`): calibration loads and DFlash + active vision loads
#   when DFlash lacks vision support refuse multi-lane serving; plain K=0, Assistant, and
#   supported DFlash modes admit lanes.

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
# 1. Normalization Mode Requirement
# ============================================================================

# Whether row-wise RMS normalization (`G4NormMode::Row`) is mandatory: required whenever
# `lanes > 1` (concurrent lanes change column count across passes/requests) or `fp8` is enabled.
def g4l_norm_row_required(+lanes: Nat, fp8: Bool) -> Bool:
  Bool.or(Nat.is_gt(lanes, 1n), fp8)

# promise: serving more than one lane forces row-wise RMS normalization regardless of weight precision.
# harm: vendor RMS norm changes 1/rms by 1-2 ULPs across batch column counts, breaking token identity in lanes.
# catches: g4l_norm_row_required checks fp8 alone and ignores lanes
law g4l_lanes_force_row_norm:
  for +lp: Nat
  for fp8: Bool
  {g4l_norm_row_required(Nat.add(2n, lp), fp8) == True{} : Bool}

def g4l_lanes_force_row_norm(lp, fp8):
  match lp:
    case 0n: {==}
    case 1n+_: {==}

# promise: FP8 weights force row-wise RMS normalization for any lane count.
# harm: single-lane or multi-lane FP8 runs suffer quantization divergence under non-row norm modes.
# catches: g4l_norm_row_required checks Nat.is_gt(lanes, 1n) alone and ignores fp8
law g4l_fp8_forces_row_norm:
  for +lanes: Nat
  {g4l_norm_row_required(lanes, True{}) == True{} : Bool}

def g4l_fp8_forces_row_norm(lanes):
  match lanes:
    case 0n: {==}
    case 1n+lp:
      match lp:
        case 0n: {==}
        case 1n+_: {==}

# ============================================================================
# 2. KV-Sharing Layer Binding
# ============================================================================

# Whether layer `layer` may bind KV buffer source `src` given `first_shared`:
# unshared layers (`layer < first_shared`) bind only themselves; shared layers (`layer >= first_shared`)
# bind an unshared source (`src < first_shared`, which also rejects any layer when `first_shared == 0`).
def g4l_kv_source_valid(+layer: Nat, +first_shared: Nat, +src: Nat) -> Bool:
  Bool.pick(
    Bool,
    Nat.is_lt(layer, first_shared),
    Nat.is_eq(src, layer),
    Nat.is_lt(src, first_shared)
  )

# promise: a layer at or past first_shared never binds a source at or past first_shared (no shared-to-shared chaining).
# harm: a shared layer binds an unallocated or another shared layer's KV slot, corrupting attention keys/values.
# catches: g4l_kv_source_valid returns True{} when layer >= first_shared without checking src < first_shared
law g4l_shared_binds_unshared_only:
  for +fs: Nat
  for +ld: Nat
  for +sd: Nat
  {g4l_kv_source_valid(Nat.add(fs, ld), fs, Nat.add(fs, sd)) == False{} : Bool}

def g4l_shared_binds_unshared_only(fs, ld, sd):
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, ld), fs), False{}, G.g_nat_lt_add_r_false(fs, ld)) : {Bool.pick(Bool, _, Nat.is_eq(Nat.add(fs, sd), Nat.add(fs, ld)), Nat.is_lt(Nat.add(fs, sd), fs)) == False{} : Bool}
  G.g_nat_lt_add_r_false(fs, sd)

# promise: every unshared layer below first_shared binds its own KV buffer.
# harm: an unshared layer reads or overwrites another layer's cache instead of its own.
# catches: g4l_kv_source_valid checks Nat.is_eq(src, 0n) instead of Nat.is_eq(src, layer) for unshared layers
law g4l_unshared_binds_self:
  for +layer: Nat
  for +rest: Nat
  {g4l_kv_source_valid(layer, Nat.add(Nat.add(layer, 1n), rest), layer) == True{} : Bool}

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

# promise: an unshared layer never binds a different layer's KV buffer.
# harm: an unshared layer aliases another layer's cache even when both are below first_shared.
# catches: g4l_kv_source_valid accepts any src < first_shared for unshared layers without checking src == layer
law g4l_unshared_refuses_other_src:
  for +layer: Nat
  for +rest: Nat
  for +src: Nat
  {Bool.and(Nat.is_ne(src, layer), g4l_kv_source_valid(layer, Nat.add(Nat.add(layer, 1n), rest), src)) == False{} : Bool}

def g4l_unshared_refuses_other_src(layer, rest, src):
  %Equal.sym(Nat, Nat.add(Nat.add(layer, 1n), rest), Nat.add(layer, 1n+rest), L.nat_add_assoc(layer, 1n, rest)) : {Bool.and(Nat.is_ne(src, layer), Bool.pick(Bool, Nat.is_lt(layer, _), Nat.is_eq(src, layer), Nat.is_lt(src, Nat.add(Nat.add(layer, 1n), rest)))) == False{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(layer, Nat.add(layer, 1n+rest)), True{}, G.g_nat_lt_add_succ(layer, rest)) : {Bool.and(Nat.is_ne(src, layer), Bool.pick(Bool, _, Nat.is_eq(src, layer), Nat.is_lt(src, Nat.add(Nat.add(layer, 1n), rest)))) == False{} : Bool}
  g4l_ne_refl_false(src, layer, Nat.is_eq(src, layer), {==})

# promise: a KV-shared layer accepts any valid unshared source below first_shared.
# harm: valid KV-shared layers are rejected unnecessarily when binding to the last preceding layer of their kind.
# catches: g4l_kv_source_valid returns False{} unconditionally or checks Nat.is_eq(src, layer) for shared layers too
law g4l_shared_accepts_unshared_src:
  for +src: Nat
  for +frest: Nat
  for +lrest: Nat
  {g4l_kv_source_valid(Nat.add(Nat.add(Nat.add(src, 1n), frest), lrest), Nat.add(Nat.add(src, 1n), frest), src) == True{} : Bool}

def g4l_shared_accepts_unshared_src(src, frest, lrest):
  +fs = Nat.add(Nat.add(src, 1n), frest)
  %Equal.sym(Bool, Nat.is_lt(Nat.add(fs, lrest), fs), False{}, G.g_nat_lt_add_r_false(fs, lrest)) : {Bool.pick(Bool, _, Nat.is_eq(src, Nat.add(fs, lrest)), Nat.is_lt(src, fs)) == True{} : Bool}
  %Equal.sym(Nat, fs, Nat.add(src, 1n+frest), L.nat_add_assoc(src, 1n, frest)) : {Nat.is_lt(src, _) == True{} : Bool}
  G.g_nat_lt_add_succ(src, frest)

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

# promise: a tight plain/DFlash ring equal to window + max_rows - 1 within max_ring is accepted.
# harm: plain K=0 or DFlash configurations would needlessly reject valid ring sizes or double ring HBM usage.
# catches: g4l_ring_ok enforces the Assistant window + max_rows + 1 requirement even when is_assist is False{}
law g4l_ring_plain_tight_ok:
  for +window: Nat
  for +rp: Nat
  for +slack: Nat
  {g4l_ring_ok(Nat.add(window, rp), window, 1n+rp, False{}, Nat.add(Nat.add(window, rp), slack)) == True{} : Bool}

def g4l_ring_plain_tight_ok(window, rp, slack):
  +r = Nat.add(window, rp)
  %Equal.sym(Nat, Nat.sub(rp, 0n), rp, L.nat_sub_zero_r(rp)) : {Bool.and(Bool.and(Nat.is_le(window, r), Nat.is_le(_, Nat.sub(r, window))), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(window, r), True{}, L.nat_add_le_r(window, rp)) : {Bool.and(Bool.and(_, Nat.is_le(rp, Nat.sub(r, window))), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(r, window), rp, g4l_sub_add_exact(window, rp)) : {Bool.and(Nat.is_le(rp, _), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_le(rp, rp), True{}, L.nat_le_refl(rp)) : {Bool.and(_, Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  L.nat_add_le_r(r, slack)

# promise: a tight Assistant ring equal to window + max_rows + 1 within max_ring is accepted.
# harm: valid Assistant speculative configurations with power-of-two rings at the boundary would be refused.
# catches: g4l_ring_ok returns False{} unconditionally
law g4l_ring_assist_tight_ok:
  for +window: Nat
  for +rp: Nat
  for +slack: Nat
  {g4l_ring_ok(Nat.add(window, 1n+1n+rp), window, 1n+rp, True{}, Nat.add(Nat.add(window, 1n+1n+rp), slack)) == True{} : Bool}

def g4l_ring_assist_tight_ok(window, rp, slack):
  +r = Nat.add(window, 1n+1n+rp)
  %Equal.sym(Bool, Nat.is_le(window, r), True{}, L.nat_add_le_r(window, 1n+1n+rp)) : {Bool.and(Bool.and(_, Nat.is_lt(Nat.max(1n+rp, 1n), Nat.sub(r, window))), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Nat, Nat.max(1n+rp, 1n), 1n+rp, g4l_nat_max_one_l(rp)) : {Bool.and(Nat.is_lt(_, Nat.sub(r, window)), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(r, window), 1n+1n+rp, g4l_sub_add_exact(window, 1n+1n+rp)) : {Bool.and(Nat.is_lt(1n+rp, _), Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  %Equal.sym(Bool, Nat.is_lt(1n+rp, 1n+1n+rp), True{}, L.nat_lt_succ_self(1n+rp)) : {Bool.and(_, Nat.is_le(r, Nat.add(r, slack))) == True{} : Bool}
  L.nat_add_le_r(r, slack)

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
# Calibration loads run single-stream; DFlash with active vision runs single-stream when
# `dflash_vision_ok == False`; plain K=0, Assistant, and vision-capable/text DFlash admit lanes.
def g4l_lanes_allowed(calibrating: Bool, +is_dflash: Bool, is_assist: Bool, has_vision: Bool, dflash_vision_ok: Bool) -> Bool:
  Bool.and(
    Bool.not(calibrating),
    Bool.and(
      Bool.not(Bool.and(is_dflash, is_assist)),
      Bool.not(Bool.and(is_dflash, Bool.and(has_vision, Bool.not(dflash_vision_ok))))
    )
  )

# promise: a Gemma 4 calibration load never runs multiple concurrent lanes.
# harm: calibration measurements mix batches or invalid norm modes across requests.
# catches: g4l_lanes_allowed ignores calibrating
law g4l_calibrating_refuses_lanes:
  for d: Bool
  for a: Bool
  for v: Bool
  for dv: Bool
  {g4l_lanes_allowed(True{}, d, a, v, dv) == False{} : Bool}

def g4l_calibrating_refuses_lanes(d, a, v, dv):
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
