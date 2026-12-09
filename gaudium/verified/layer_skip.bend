import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# Layer-skip self-drafting invariants (issue #293)
#
# Pure domain rules for training-free layer-skip self-drafting:
#   1. Per-layer execution modes (`LayerSkipMode`, `ls_mode_of`) and KV / GDN
#      state touch disjointness and polarity.
#   2. Plan validity (`ls_plan_ok`): non-empty active subset within `n_layers`
#      that strictly reduces at least one sub-block.
#   3. Context-room & capacity draft-width capping (`ls_next_draft_k`): draft
#      writes and the following verify step stay within remaining context room
#      and planned `kmax`.
#   4. GDN draft scratch ring selection (`ls_gdn_in_buf` / `ls_gdn_out_buf`):
#      every draft step preserves the verified checkpoint ring, never aliases
#      its input and output buffers (Synapse persistent section exclusivity),
#      and chains sequentially from step `d` to step `d + 1`.
# ============================================================================

# Per-layer draft execution mode: skip whole layer, run attention/GDN only,
# run MLP/MoE only, or run the full layer.
type LayerSkipMode is Data:
  LsSkip{}
  LsAttnOnly{}
  LsMlpOnly{}
  LsFull{}

# Constructs a `LayerSkipMode` from whether attention/GDN and MLP/MoE run.
def ls_mode_of(runs_attn: Bool, runs_mlp: Bool) -> LayerSkipMode:
  match runs_attn runs_mlp:
    case False{} False{}:
      LsSkip{}
    case True{} False{}:
      LsAttnOnly{}
    case False{} True{}:
      LsMlpOnly{}
    case True{} True{}:
      LsFull{}

# Whether a layer mode executes the attention / GDN sub-block.
def ls_mode_runs_attn(m: LayerSkipMode) -> Bool:
  match m:
    case LsSkip{}:
      False{}
    case LsAttnOnly{}:
      True{}
    case LsMlpOnly{}:
      False{}
    case LsFull{}:
      True{}

# Whether a layer mode executes the MLP / MoE sub-block.
def ls_mode_runs_mlp(m: LayerSkipMode) -> Bool:
  match m:
    case LsSkip{}:
      False{}
    case LsAttnOnly{}:
      False{}
    case LsMlpOnly{}:
      True{}
    case LsFull{}:
      True{}

# Whether a layer mode performs any work during drafting.
def ls_mode_active(m: LayerSkipMode) -> Bool:
  match m:
    case LsSkip{}:
      False{}
    case LsAttnOnly{}:
      True{}
    case LsMlpOnly{}:
      True{}
    case LsFull{}:
      True{}

# Whether a layer in mode `m` touches the full-attention KV cache.
def ls_layer_touches_kv(m: LayerSkipMode, is_full_attn: Bool) -> Bool:
  Bool.and(ls_mode_runs_attn(m), is_full_attn)

# Whether a layer in mode `m` touches the GDN recurrent/conv state.
def ls_layer_touches_gdn(m: LayerSkipMode, is_full_attn: Bool) -> Bool:
  Bool.and(ls_mode_runs_attn(m), Bool.not(is_full_attn))

# Whether a layer-skip plan over `n_layers` layers is valid:
#   - model has at least 1 layer
#   - at least 1 and at most `n_layers` active layers
#   - active attention and MLP counts each fit within `active_layers`
#   - every active layer runs at least one sub-block (`active_layers - active_attn <= active_mlp`)
#   - at least one attention/GDN or MLP/MoE sub-block is skipped
def ls_plan_ok(+n_layers: Nat, +active_layers: Nat, +active_attn: Nat, +active_mlp: Nat) -> Bool:
  c_n = Nat.is_gt(n_layers, 0n)
  c_a_pos = Nat.is_gt(active_layers, 0n)
  c_a_le = Nat.is_le(active_layers, n_layers)
  c_attn_le = Nat.is_le(active_attn, active_layers)
  c_mlp_le = Nat.is_le(active_mlp, active_layers)
  c_cover = Nat.is_le(Nat.sub(active_layers, active_attn), active_mlp)
  c_reduced = Bool.or(Nat.is_lt(active_attn, n_layers), Nat.is_lt(active_mlp, n_layers))
  Bool.and(c_n, Bool.and(c_a_pos, Bool.and(c_a_le, Bool.and(c_attn_le, Bool.and(c_mlp_le, Bool.and(c_cover, c_reduced))))))

# Maximum draft tokens `kd <= min(want_k, kmax)` that may be drafted after a
# verify step of `verify_rows` rows when `room` positions remain before
# `max_ctx`, so that both the `kd` draft positions and the next verify step's
# `kd + 1` rows fit in `room`.
def ls_next_draft_k(+room: Nat, +verify_rows: Nat, +want_k: Nat, +kmax: Nat) -> Nat:
  avail = Nat.sub(Nat.sub(room, verify_rows), 1n)
  Nat.min(Nat.min(want_k, kmax), avail)

# GDN state buffer roles during a draft sequence.
#   GbRing0   state ring 0 (verified when verify_parity == False, dead when True)
#   GbRing1   state ring 1 (verified when verify_parity == True, dead when False)
#   GbScratch dedicated 1-slot draft scratch buffer per active GDN layer
type GdnBuf is Data:
  GbRing0{}
  GbRing1{}
  GbScratch{}

def ls_gdn_buf_eq(a: GdnBuf, b: GdnBuf) -> Bool:
  match a b:
    case GbRing0{} GbRing0{}:
      True{}
    case GbRing1{} GbRing1{}:
      True{}
    case GbScratch{} GbScratch{}:
      True{}
    case _ _:
      False{}

# Which ring holds the verified GDN state checkpoints after verify parity `vp`.
def ls_gdn_verified_buf(vp: Bool) -> GdnBuf:
  match vp:
    case False{}:
      GbRing0{}
    case True{}:
      GbRing1{}

# The other (dead) ring that draft passes may reuse as scratch slot 0.
def ls_gdn_dead_buf(vp: Bool) -> GdnBuf:
  match vp:
    case False{}:
      GbRing1{}
    case True{}:
      GbRing0{}

# Whether a step index is odd (for ping-ponging between dead ring and scratch).
def ls_step_odd(n: Nat) -> Bool:
  match n:
    case 0n:
      False{}
    case 1n+p:
      Bool.not(ls_step_odd(p))

def ls_gdn_in_odd(vp: Bool, odd: Bool) -> GdnBuf:
  match odd:
    case False{}:
      ls_gdn_dead_buf(vp)
    case True{}:
      GbScratch{}

def ls_gdn_out_odd(vp: Bool, odd: Bool) -> GdnBuf:
  match odd:
    case False{}:
      GbScratch{}
    case True{}:
      ls_gdn_dead_buf(vp)

# GDN state input buffer for draft pass `d` (0-indexed) given verified parity `vp`.
def ls_gdn_in_buf(vp: Bool, d: Nat) -> GdnBuf:
  match d:
    case 0n:
      ls_gdn_verified_buf(vp)
    case 1n+p:
      ls_gdn_in_odd(vp, ls_step_odd(p))

# GDN state output buffer for draft pass `d` (0-indexed) given verified parity `vp`.
def ls_gdn_out_buf(vp: Bool, d: Nat) -> GdnBuf:
  match d:
    case 0n:
      ls_gdn_dead_buf(vp)
    case 1n+p:
      ls_gdn_out_odd(vp, ls_step_odd(p))

# ============================================================================
# Helper lemmas (erased before Rust codegen)
# ============================================================================

def ls_bool_not_b(b: Bool) -> {Bool.and(b, Bool.not(b)) == False{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_bool_and_true_r(b: Bool) -> {Bool.and(b, True{}) == b : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_buf_dead_ne_verified(vp: Bool) -> {ls_gdn_buf_eq(ls_gdn_dead_buf(vp), ls_gdn_verified_buf(vp)) == False{} : Bool}:
  match vp:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_buf_scratch_ne_verified(vp: Bool) -> {ls_gdn_buf_eq(GbScratch{}, ls_gdn_verified_buf(vp)) == False{} : Bool}:
  match vp:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_buf_verified_ne_dead(vp: Bool) -> {ls_gdn_buf_eq(ls_gdn_verified_buf(vp), ls_gdn_dead_buf(vp)) == False{} : Bool}:
  match vp:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_buf_dead_ne_scratch(vp: Bool) -> {ls_gdn_buf_eq(ls_gdn_dead_buf(vp), GbScratch{}) == False{} : Bool}:
  match vp:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_buf_scratch_ne_dead(vp: Bool) -> {ls_gdn_buf_eq(GbScratch{}, ls_gdn_dead_buf(vp)) == False{} : Bool}:
  match vp:
    case False{}:
      {==}
    case True{}:
      {==}

def ls_nat_min_add_l(a: Nat, b: Nat) -> {Nat.min(a, Nat.add(a, b)) == a : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      %ls_nat_min_add_l(p, b) : {1n+Nat.min(p, Nat.add(p, b)) == 1n+_ : Nat}
      {==}

def ls_nat_sub_add_zero(a: Nat, b: Nat) -> {Nat.sub(a, Nat.add(a, b)) == 0n : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      ls_nat_sub_add_zero(p, b)

def ls_nat_min_zero_r(a: Nat) -> {Nat.min(a, 0n) == 0n : Nat}:
  match a:
    case 0n:
      {==}
    case 1n+p:
      {==}

def ls_gdn_never_clobbers_aux(vp: Bool, odd: Bool) -> {ls_gdn_buf_eq(ls_gdn_out_odd(vp, odd), ls_gdn_verified_buf(vp)) == False{} : Bool}:
  match odd:
    case False{}:
      ls_buf_scratch_ne_verified(vp)
    case True{}:
      ls_buf_dead_ne_verified(vp)

def ls_gdn_no_alias_aux(vp: Bool, odd: Bool) -> {ls_gdn_buf_eq(ls_gdn_in_odd(vp, odd), ls_gdn_out_odd(vp, odd)) == False{} : Bool}:
  match odd:
    case False{}:
      ls_buf_dead_ne_scratch(vp)
    case True{}:
      ls_buf_scratch_ne_dead(vp)

def ls_gdn_chains_aux(vp: Bool, odd: Bool) -> {ls_gdn_in_odd(vp, Bool.not(odd)) == ls_gdn_out_odd(vp, odd) : GdnBuf}:
  match odd:
    case False{}:
      {==}
    case True{}:
      {==}

# ============================================================================
# Laws
# ============================================================================

# promise: no layer mode ever touches both the full-attention KV cache and GDN state
# catches: ls_layer_touches_gdn omits Bool.not on is_full_attn
law ls_kv_gdn_disjoint:
  for m: LayerSkipMode
  for is_full: Bool
  {Bool.and(ls_layer_touches_kv(m, is_full), ls_layer_touches_gdn(m, is_full)) == False{} : Bool}

def ls_kv_gdn_disjoint(m, is_full):
  match m:
    case LsSkip{}:
      {==}
    case LsAttnOnly{}:
      ls_bool_not_b(is_full)
    case LsMlpOnly{}:
      {==}
    case LsFull{}:
      ls_bool_not_b(is_full)

# promise: a skipped layer touches neither KV cache nor GDN state
# catches: ls_mode_runs_attn returns True for LsSkip
law ls_skip_touches_nothing:
  for is_full: Bool
  {Bool.or(ls_layer_touches_kv(LsSkip{}, is_full), ls_layer_touches_gdn(LsSkip{}, is_full)) == False{} : Bool}

def ls_skip_touches_nothing(is_full):
  match is_full:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a full active layer always touches either KV cache or GDN state
# catches: ls_mode_runs_attn returns False for LsFull
law ls_full_touches_one:
  for is_full: Bool
  {Bool.or(ls_layer_touches_kv(LsFull{}, is_full), ls_layer_touches_gdn(LsFull{}, is_full)) == True{} : Bool}

def ls_full_touches_one(is_full):
  match is_full:
    case False{}:
      {==}
    case True{}:
      {==}

# promise: a full-attention layer touches the KV cache if and only if its mode runs attention
# catches: ls_layer_touches_kv negates is_full_attn
law ls_kv_matches_full_attn:
  for m: LayerSkipMode
  {ls_layer_touches_kv(m, True{}) == ls_mode_runs_attn(m) : Bool}

def ls_kv_matches_full_attn(m):
  match m:
    case LsSkip{}:
      {==}
    case LsAttnOnly{}:
      {==}
    case LsMlpOnly{}:
      {==}
    case LsFull{}:
      {==}

# promise: a linear-attention layer touches GDN state if and only if its mode runs attention
# catches: ls_layer_touches_gdn omits Bool.not on is_full_attn
law ls_gdn_matches_linear_attn:
  for m: LayerSkipMode
  {ls_layer_touches_gdn(m, False{}) == ls_mode_runs_attn(m) : Bool}

def ls_gdn_matches_linear_attn(m):
  match m:
    case LsSkip{}:
      {==}
    case LsAttnOnly{}:
      {==}
    case LsMlpOnly{}:
      {==}
    case LsFull{}:
      {==}

# promise: a layer mode is active if and only if it runs attention/GDN or MLP/MoE
# catches: ls_mode_active returns False for LsMlpOnly
law ls_mode_active_iff_subblock:
  for m: LayerSkipMode
  {ls_mode_active(m) == Bool.or(ls_mode_runs_attn(m), ls_mode_runs_mlp(m)) : Bool}

def ls_mode_active_iff_subblock(m):
  match m:
    case LsSkip{}:
      {==}
    case LsAttnOnly{}:
      {==}
    case LsMlpOnly{}:
      {==}
    case LsFull{}:
      {==}

# promise: ls_mode_runs_attn recovers the attention flag passed to ls_mode_of
# catches: ls_mode_runs_attn returns True for LsMlpOnly
law ls_mode_of_runs_attn:
  for a: Bool
  for b: Bool
  {ls_mode_runs_attn(ls_mode_of(a, b)) == a : Bool}

def ls_mode_of_runs_attn(a, b):
  match a b:
    case False{} False{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case True{} True{}:
      {==}

# promise: ls_mode_runs_mlp recovers the MLP flag passed to ls_mode_of
# catches: ls_mode_runs_mlp returns False for LsFull
law ls_mode_of_runs_mlp:
  for a: Bool
  for b: Bool
  {ls_mode_runs_mlp(ls_mode_of(a, b)) == b : Bool}

def ls_mode_of_runs_mlp(a, b):
  match a b:
    case False{} False{}:
      {==}
    case True{} False{}:
      {==}
    case False{} True{}:
      {==}
    case True{} True{}:
      {==}

# promise: a layer-skip plan with zero active layers is always refused
# catches: active_layers > 0 guard dropped from ls_plan_ok
law ls_plan_rejects_empty:
  for n_layers: Nat
  for active_attn: Nat
  for active_mlp: Nat
  {ls_plan_ok(n_layers, 0n, active_attn, active_mlp) == False{} : Bool}

def ls_plan_rejects_empty(n_layers, active_attn, active_mlp):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      {==}

# promise: a layer-skip plan with more active layers than model layers is always refused
# catches: active_layers <= n_layers check dropped from ls_plan_ok
law ls_plan_rejects_overflow:
  for n_layers: Nat
  for d: Nat
  for active_attn: Nat
  for active_mlp: Nat
  {ls_plan_ok(n_layers, Nat.add(n_layers, 1n+d), active_attn, active_mlp) == False{} : Bool}

def ls_plan_rejects_overflow(n_layers, d, active_attn, active_mlp):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      e_le = Equal.sym(Bool, Nat.is_le(Nat.add(p, 1n+d), p), False{}, G.g_nat_le_add_succ_false(p, d))
      %e_le : {Bool.and(_, Bool.and(Nat.is_le(active_attn, 1n+Nat.add(p, 1n+d)), Bool.and(Nat.is_le(active_mlp, 1n+Nat.add(p, 1n+d)), Bool.and(Nat.is_le(Nat.sub(1n+Nat.add(p, 1n+d), active_attn), active_mlp), Bool.or(Nat.is_lt(active_attn, 1n+p), Nat.is_lt(active_mlp, 1n+p)))))) == False{} : Bool}
      {==}

# promise: a layer-skip plan that skips neither attention nor MLP in any layer is refused
# catches: strict reduction check dropped from ls_plan_ok
law ls_plan_rejects_full_unreduced:
  for n_layers: Nat
  {ls_plan_ok(n_layers, n_layers, n_layers, n_layers) == False{} : Bool}

def ls_plan_rejects_full_aux(+p: Nat) -> {ls_plan_ok(1n+p, 1n+p, 1n+p, 1n+p) == False{} : Bool}:
  e_lt = Equal.sym(Bool, Nat.is_lt(1n+p, 1n+p), False{}, G.g_nat_lt_irrefl(1n+p))
  %e_lt : {Bool.and(Nat.is_le(1n+p, 1n+p), Bool.and(Nat.is_le(1n+p, 1n+p), Bool.and(Nat.is_le(1n+p, 1n+p), Bool.and(Nat.is_le(Nat.sub(1n+p, 1n+p), 1n+p), Bool.or(_, _))))) == False{} : Bool}
  e_r = Equal.sym(Bool, Nat.is_le(1n+p, 1n+p), True{}, L.nat_le_refl(1n+p))
  %e_r : {Bool.and(_, Bool.and(_, Bool.and(_, Bool.and(Nat.is_le(Nat.sub(1n+p, 1n+p), 1n+p), False{})))) == False{} : Bool}
  e_s = Equal.sym(Nat, Nat.sub(1n+p, 1n+p), 0n, L.nat_sub_self(1n+p))
  %e_s : {Bool.and(Nat.is_le(_, 1n+p), False{}) == False{} : Bool}
  {==}

def ls_plan_rejects_full_unreduced(n_layers):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      ls_plan_rejects_full_aux(p)

# promise: keeping one active full layer in any model with at least two layers is accepted
# catches: ls_plan_ok returns False unconditionally
law ls_plan_accepts_reduced:
  for extra: Nat
  {ls_plan_ok(Nat.add(2n, extra), 1n, 1n, 1n) == True{} : Bool}

def ls_plan_accepts_reduced(extra):
  {==}

# promise: a layer-skip plan with more active attention layers than active layers is refused
# catches: active_attn <= active_layers check dropped from ls_plan_ok
law ls_plan_rejects_excess_attn:
  for n_layers: Nat
  for active_layers: Nat
  for d: Nat
  for active_mlp: Nat
  {ls_plan_ok(n_layers, active_layers, Nat.add(active_layers, 1n+d), active_mlp) == False{} : Bool}

def ls_plan_rejects_excess_attn_aux(+p: Nat, +q: Nat, +d: Nat, +active_mlp: Nat) -> {ls_plan_ok(1n+p, 1n+q, Nat.add(1n+q, 1n+d), active_mlp) == False{} : Bool}:
  e_le = Equal.sym(Bool, Nat.is_le(Nat.add(q, 1n+d), q), False{}, G.g_nat_le_add_succ_false(q, d))
  %e_le : {Bool.and(Nat.is_le(q, p), Bool.and(_, Bool.and(Nat.is_le(active_mlp, 1n+q), Bool.and(Nat.is_le(Nat.sub(1n+q, 1n+Nat.add(q, 1n+d)), active_mlp), Bool.or(Nat.is_lt(1n+Nat.add(q, 1n+d), 1n+p), Nat.is_lt(active_mlp, 1n+p)))))) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_le(q, p))

def ls_plan_rejects_excess_attn(n_layers, active_layers, d, active_mlp):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      match active_layers:
        case 0n:
          {==}
        case 1n+q:
          ls_plan_rejects_excess_attn_aux(p, q, d, active_mlp)

# promise: a layer-skip plan with more active MLP layers than active layers is refused
# catches: active_mlp <= active_layers check dropped from ls_plan_ok
law ls_plan_rejects_excess_mlp:
  for n_layers: Nat
  for active_layers: Nat
  for active_attn: Nat
  for d: Nat
  {ls_plan_ok(n_layers, active_layers, active_attn, Nat.add(active_layers, 1n+d)) == False{} : Bool}

def ls_plan_rejects_excess_mlp_aux(+p: Nat, +q: Nat, +active_attn: Nat, +d: Nat) -> {ls_plan_ok(1n+p, 1n+q, active_attn, Nat.add(1n+q, 1n+d)) == False{} : Bool}:
  e_le = Equal.sym(Bool, Nat.is_le(Nat.add(q, 1n+d), q), False{}, G.g_nat_le_add_succ_false(q, d))
  %e_le : {Bool.and(Nat.is_le(q, p), Bool.and(Nat.is_le(active_attn, 1n+q), Bool.and(_, Bool.and(Nat.is_le(Nat.sub(1n+q, active_attn), 1n+Nat.add(q, 1n+d)), Bool.or(Nat.is_lt(active_attn, 1n+p), Nat.is_lt(1n+Nat.add(q, 1n+d), 1n+p)))))) == False{} : Bool}
  e_a = Equal.sym(Bool, Bool.and(Nat.is_le(active_attn, 1n+q), False{}), False{}, G.g_bool_and_false_r(Nat.is_le(active_attn, 1n+q)))
  %e_a : {Bool.and(Nat.is_le(q, p), _) == False{} : Bool}
  G.g_bool_and_false_r(Nat.is_le(q, p))

def ls_plan_rejects_excess_mlp(n_layers, active_layers, active_attn, d):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      match active_layers:
        case 0n:
          {==}
        case 1n+q:
          ls_plan_rejects_excess_mlp_aux(p, q, active_attn, d)

# promise: a layer-skip plan claiming active layers with zero attention and zero MLP is refused
# catches: active_layers - active_attn <= active_mlp cover check dropped from ls_plan_ok
law ls_plan_rejects_uncovered_active:
  for n_layers: Nat
  for k: Nat
  {ls_plan_ok(n_layers, 1n+k, 0n, 0n) == False{} : Bool}

def ls_plan_rejects_uncovered_active_aux(+p: Nat, +k: Nat) -> {ls_plan_ok(1n+p, 1n+k, 0n, 0n) == False{} : Bool}:
  G.g_bool_and_false_r(Nat.is_le(k, p))

def ls_plan_rejects_uncovered_active(n_layers, k):
  match n_layers:
    case 0n:
      {==}
    case 1n+p:
      ls_plan_rejects_uncovered_active_aux(p, k)

# promise: the capped next draft count never exceeds the requested draft width
# catches: outer Nat.min replaced by Nat.max in ls_next_draft_k
law ls_next_draft_k_le_want:
  for room: Nat
  for verify_rows: Nat
  for want_k: Nat
  for kmax: Nat
  {Nat.is_le(ls_next_draft_k(room, verify_rows, want_k, kmax), want_k) == True{} : Bool}

def ls_next_draft_k_le_want_aux(+room: Nat, +verify_rows: Nat, +want_k: Nat, +kmax: Nat) -> {Nat.is_le(ls_next_draft_k(room, verify_rows, want_k, kmax), want_k) == True{} : Bool}:
  +avail = Nat.sub(Nat.sub(room, verify_rows), 1n)
  L.nat_le_trans(Nat.min(Nat.min(want_k, kmax), avail), Nat.min(want_k, kmax), want_k, L.nat_min_le_l(Nat.min(want_k, kmax), avail), L.nat_min_le_l(want_k, kmax))

def ls_next_draft_k_le_want(room, verify_rows, want_k, kmax):
  ls_next_draft_k_le_want_aux(room, verify_rows, want_k, kmax)

# promise: the capped next draft count never exceeds the planned maximum draft width kmax
# catches: inner Nat.min(want_k, kmax) replaced by want_k in ls_next_draft_k
law ls_next_draft_k_le_kmax:
  for room: Nat
  for verify_rows: Nat
  for want_k: Nat
  for kmax: Nat
  {Nat.is_le(ls_next_draft_k(room, verify_rows, want_k, kmax), kmax) == True{} : Bool}

def ls_next_draft_k_le_kmax_aux(+room: Nat, +verify_rows: Nat, +want_k: Nat, +kmax: Nat) -> {Nat.is_le(ls_next_draft_k(room, verify_rows, want_k, kmax), kmax) == True{} : Bool}:
  +avail = Nat.sub(Nat.sub(room, verify_rows), 1n)
  L.nat_le_trans(Nat.min(Nat.min(want_k, kmax), avail), Nat.min(want_k, kmax), kmax, L.nat_min_le_l(Nat.min(want_k, kmax), avail), L.nat_min_le_r(want_k, kmax))

def ls_next_draft_k_le_kmax(room, verify_rows, want_k, kmax):
  ls_next_draft_k_le_kmax_aux(room, verify_rows, want_k, kmax)

# promise: when room does not exceed verify_rows, ls_next_draft_k drafts zero tokens
# catches: ls_next_draft_k returns want_k when room <= verify_rows
law ls_next_draft_k_none_without_room:
  for room: Nat
  for d: Nat
  for want_k: Nat
  for kmax: Nat
  {ls_next_draft_k(room, Nat.add(room, d), want_k, kmax) == 0n : Nat}

def ls_next_draft_k_none_without_room_aux(+room: Nat, +d: Nat, +want_k: Nat, +kmax: Nat) -> {ls_next_draft_k(room, Nat.add(room, d), want_k, kmax) == 0n : Nat}:
  e_z = Equal.sym(Nat, Nat.sub(room, Nat.add(room, d)), 0n, ls_nat_sub_add_zero(room, d))
  %e_z : {Nat.min(Nat.min(want_k, kmax), Nat.sub(_, 1n)) == 0n : Nat}
  ls_nat_min_zero_r(Nat.min(want_k, kmax))

def ls_next_draft_k_none_without_room(room, d, want_k, kmax):
  ls_next_draft_k_none_without_room_aux(room, d, want_k, kmax)

# promise: verify rows plus capped draft tokens plus the next verify anchor fit in room
# catches: subtracting 1n for the next verify anchor dropped in ls_next_draft_k
law ls_next_draft_k_fits_room:
  for verify_rows: Nat
  for extra: Nat
  for want_k: Nat
  for kmax: Nat
  {Nat.is_le(Nat.add(Nat.add(verify_rows, ls_next_draft_k(Nat.add(verify_rows, 1n+extra), verify_rows, want_k, kmax)), 1n), Nat.add(verify_rows, 1n+extra)) == True{} : Bool}

def ls_next_draft_k_fits_room_aux(+verify_rows: Nat, +extra: Nat, +want_k: Nat, +kmax: Nat) -> {Nat.is_le(Nat.add(Nat.add(verify_rows, ls_next_draft_k(Nat.add(verify_rows, 1n+extra), verify_rows, want_k, kmax)), 1n), Nat.add(verify_rows, 1n+extra)) == True{} : Bool}:
  e_sub1 = Equal.sym(Nat, Nat.sub(Nat.add(verify_rows, 1n+extra), verify_rows), 1n+extra, L.nat_add_sub_cancel_l(verify_rows, 1n+extra))
  e_sub2 = Equal.sym(Nat, Nat.sub(extra, 0n), extra, L.nat_sub_zero_r(extra))
  e_min = L.nat_min_le_r(Nat.min(want_k, kmax), extra)
  e_step1 = L.nat_add_le_mono(verify_rows, verify_rows, Nat.min(Nat.min(want_k, kmax), extra), extra, L.nat_le_refl(verify_rows), e_min)
  e_step2 = L.nat_add_le_mono(Nat.add(verify_rows, Nat.min(Nat.min(want_k, kmax), extra)), Nat.add(verify_rows, extra), 1n, 1n, e_step1, {==})
  e_succ = Equal.sym(Nat, Nat.add(verify_rows, 1n+extra), 1n+Nat.add(verify_rows, extra), L.nat_add_succ_r(verify_rows, extra))
  e_add1 = Equal.sym(Nat, 1n+Nat.add(verify_rows, extra), Nat.add(Nat.add(verify_rows, extra), 1n), L.nat_add_comm(1n, Nat.add(verify_rows, extra)))
  %e_sub1 : {Nat.is_le(Nat.add(Nat.add(verify_rows, Nat.min(Nat.min(want_k, kmax), Nat.sub(_, 1n))), 1n), Nat.add(verify_rows, 1n+extra)) == True{} : Bool}
  %e_sub2 : {Nat.is_le(Nat.add(Nat.add(verify_rows, Nat.min(Nat.min(want_k, kmax), _)), 1n), Nat.add(verify_rows, 1n+extra)) == True{} : Bool}
  %e_succ : {Nat.is_le(Nat.add(Nat.add(verify_rows, Nat.min(Nat.min(want_k, kmax), extra)), 1n), _) == True{} : Bool}
  %e_add1 : {Nat.is_le(Nat.add(Nat.add(verify_rows, Nat.min(Nat.min(want_k, kmax), extra)), 1n), _) == True{} : Bool}
  e_step2

def ls_next_draft_k_fits_room(verify_rows, extra, want_k, kmax):
  ls_next_draft_k_fits_room_aux(verify_rows, extra, want_k, kmax)

# promise: whenever room covers verify_rows + want_k + 1 and want_k <= kmax, ls_next_draft_k keeps all want_k drafts
# catches: ls_next_draft_k returns 0n whenever room exceeds the exact boundary
law ls_next_draft_k_keeps_want:
  for verify_rows: Nat
  for want_k: Nat
  for kmax_extra: Nat
  for room_extra: Nat
  {ls_next_draft_k(Nat.add(verify_rows, Nat.add(1n+want_k, room_extra)), verify_rows, want_k, Nat.add(want_k, kmax_extra)) == want_k : Nat}

def ls_next_draft_k_keeps_want_aux(+verify_rows: Nat, +want_k: Nat, +kmax_extra: Nat, +room_extra: Nat) -> {ls_next_draft_k(Nat.add(verify_rows, Nat.add(1n+want_k, room_extra)), verify_rows, want_k, Nat.add(want_k, kmax_extra)) == want_k : Nat}:
  e_sub1 = Equal.sym(Nat, Nat.sub(Nat.add(verify_rows, Nat.add(1n+want_k, room_extra)), verify_rows), Nat.add(1n+want_k, room_extra), L.nat_add_sub_cancel_l(verify_rows, Nat.add(1n+want_k, room_extra)))
  e_sub2 = Equal.sym(Nat, Nat.sub(Nat.add(want_k, room_extra), 0n), Nat.add(want_k, room_extra), L.nat_sub_zero_r(Nat.add(want_k, room_extra)))
  e_kmax = Equal.sym(Nat, Nat.min(want_k, Nat.add(want_k, kmax_extra)), want_k, ls_nat_min_add_l(want_k, kmax_extra))
  %e_sub1 : {Nat.min(Nat.min(want_k, Nat.add(want_k, kmax_extra)), Nat.sub(_, 1n)) == want_k : Nat}
  %e_sub2 : {Nat.min(Nat.min(want_k, Nat.add(want_k, kmax_extra)), _) == want_k : Nat}
  %e_kmax : {Nat.min(_, Nat.add(want_k, room_extra)) == want_k : Nat}
  ls_nat_min_add_l(want_k, room_extra)

def ls_next_draft_k_keeps_want(verify_rows, want_k, kmax_extra, room_extra):
  ls_next_draft_k_keeps_want_aux(verify_rows, want_k, kmax_extra, room_extra)

# promise: GDN buffer equality is reflexive on every buffer role
# catches: ls_gdn_buf_eq returns False unconditionally
law ls_gdn_buf_eq_refl:
  for b: GdnBuf
  {ls_gdn_buf_eq(b, b) == True{} : Bool}

def ls_gdn_buf_eq_refl(b):
  match b:
    case GbRing0{}:
      {==}
    case GbRing1{}:
      {==}
    case GbScratch{}:
      {==}

# promise: no draft pass ever writes to the verified GDN checkpoint ring
# catches: ls_gdn_out_buf returns ls_gdn_verified_buf instead of ls_gdn_dead_buf
law ls_gdn_never_clobbers_verified:
  for vp: Bool
  for d: Nat
  {ls_gdn_buf_eq(ls_gdn_out_buf(vp, d), ls_gdn_verified_buf(vp)) == False{} : Bool}

def ls_gdn_never_clobbers_verified(vp, d):
  match d:
    case 0n:
      ls_buf_dead_ne_verified(vp)
    case 1n+p:
      ls_gdn_never_clobbers_aux(vp, ls_step_odd(p))

# promise: no draft pass ever aliases its GDN input and output buffers
# catches: ls_gdn_out_buf returns ls_gdn_dead_buf on both odd and even steps
law ls_gdn_no_alias:
  for vp: Bool
  for d: Nat
  {ls_gdn_buf_eq(ls_gdn_in_buf(vp, d), ls_gdn_out_buf(vp, d)) == False{} : Bool}

def ls_gdn_no_alias(vp, d):
  match d:
    case 0n:
      ls_buf_verified_ne_dead(vp)
    case 1n+p:
      ls_gdn_no_alias_aux(vp, ls_step_odd(p))

# promise: draft pass d + 1 always reads the exact GDN buffer that draft pass d wrote
# catches: ls_gdn_in_buf swaps GbScratch and ls_gdn_dead_buf on odd steps
law ls_gdn_step_chains:
  for vp: Bool
  for d: Nat
  {ls_gdn_in_buf(vp, 1n+d) == ls_gdn_out_buf(vp, d) : GdnBuf}

def ls_gdn_step_chains(vp, d):
  match d:
    case 0n:
      {==}
    case 1n+p:
      ls_gdn_chains_aux(vp, ls_step_odd(p))

# promise: the first draft pass always reads from the verified GDN checkpoint ring
# catches: ls_gdn_in_buf returns ls_gdn_dead_buf at draft_step 0
law ls_gdn_first_reads_verified:
  for vp: Bool
  {ls_gdn_in_buf(vp, 0n) == ls_gdn_verified_buf(vp) : GdnBuf}

def ls_gdn_first_reads_verified(vp):
  {==}
