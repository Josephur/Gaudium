# Fused FP8 decode kernel planning and eligibility rules.
# Governs when fixed-shape FP8-output TPC-C kernels (`gaudium_fused_add_norm_fp8`,
# `gaudium_gdn_post_fp8`, `gaudium_attn_post_f32_fp8`) may replace unfused BF16
# ops + `convert_to_fp8_bf16`, and whether fused add-norm must also emit BF16 `y`
# for BF16 consumers. Every public function is called by `engine::qwen3`.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# Proof helpers (erased before Rust codegen)
# ============================================================================

def ff_imp_refl(b: Bool) -> {Bool.or(Bool.not(b), b) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ff_bool_eq_refl(b: Bool) -> {Bool.not(Bool.xor(b, b)) == True{} : Bool}:
  match b:
    case True{}: {==}
    case False{}: {==}

def ff_eq_zero(x: Nat, hx: {x == 0n : Nat}) -> {Nat.is_eq(x, 0n) == True{} : Bool}:
  %Equal.sym(Nat, x, 0n, hx) : {Nat.is_eq(_, 0n) == True{} : Bool}
  {==}

# ============================================================================
# 1. Fused residual add + RMSNorm + FP8 cast (`add_norm_fp8*`)
# ============================================================================

# Output plan for `gaudium_fused_add_norm_fp8`:
# - `Fp8AnormNone`: fall back to unfused BF16 add-norm.
# - `Fp8AnormOnly`: 2-output kernel writing `(sum, y_xq)` (FP8 consumers only).
# - `Fp8AnormBoth`: 3-output kernel writing `(sum, y, y_xq)` (mixed BF16 + FP8 consumers).
type Fp8AddNormPlan is Data:
  Fp8AnormNone{}
  Fp8AnormOnly{}
  Fp8AnormBoth{}

# Whether the plan uses `gaudium_fused_add_norm_fp8`. Called by `engine::qwen3`.
def fp8_anorm_is_fused(plan: Fp8AddNormPlan) -> Bool:
  match plan:
    case Fp8AnormNone{}: False{}
    case Fp8AnormOnly{}: True{}
    case Fp8AnormBoth{}: True{}

# Whether the plan also emits BF16 `y` alongside FP8 `y_xq`. Called by `engine::qwen3`.
def fp8_anorm_writes_y(plan: Fp8AddNormPlan) -> Bool:
  match plan:
    case Fp8AnormNone{}: False{}
    case Fp8AnormOnly{}: False{}
    case Fp8AnormBoth{}: True{}

def ff_anorm_pick_safe(
  ok: Bool,
  needs_bf16_y: Bool
) -> {Bool.and(
        Bool.or(
          Bool.not(fp8_anorm_is_fused(Bool.pick(Fp8AddNormPlan, ok, Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}), Fp8AnormNone{}))),
          ok
        ),
        Bool.or(
          Bool.not(Bool.and(fp8_anorm_is_fused(Bool.pick(Fp8AddNormPlan, ok, Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}), Fp8AnormNone{})), needs_bf16_y)),
          fp8_anorm_writes_y(Bool.pick(Fp8AddNormPlan, ok, Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}), Fp8AnormNone{}))
        )
      ) == True{} : Bool}:
  match ok needs_bf16_y:
    case False{} _: {==}
    case True{} True{}: {==}
    case True{} False{}: {==}

def ff_anorm_both_or_only_fused(needs_bf16_y: Bool) -> {fp8_anorm_is_fused(Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{})) == True{} : Bool}:
  match needs_bf16_y:
    case True{}: {==}
    case False{}: {==}

def ff_anorm_pick_fused_true(
  cond: Bool,
  h: {cond == True{} : Bool},
  +needs_bf16_y: Bool
) -> {fp8_anorm_is_fused(Bool.pick(Fp8AddNormPlan, cond, Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}), Fp8AnormNone{})) == True{} : Bool}:
  %Equal.sym(Bool, cond, True{}, h) : {fp8_anorm_is_fused(Bool.pick(Fp8AddNormPlan, _, Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}), Fp8AnormNone{})) == True{} : Bool}
  ff_anorm_both_or_only_fused(needs_bf16_y)

# Plans fused FP8 add-norm given:
# - `fp8_weights`: graph runs FP8 trunk weights,
# - `consumer_fp8`: site has an FP8 matrix consumer (false for BF16 MTP `M_*` and `h_final`),
# - `needs_bf16_y`: site also has a BF16 consumer (e.g. GDN `W_ba`),
# - `policy_ok`: shell opt-in (fused add-norm enabled, supported layout/tuning),
# - `norm_plus1` / `elf_norm_plus1`: model vs compiled ELF norm formula,
# - `hidden`, `align`, `max_hidden`: vector store alignment and static VLM ceiling.
def fp8_add_norm_plan(
  fp8_weights: Bool,
  consumer_fp8: Bool,
  needs_bf16_y: Bool,
  policy_ok: Bool,
  norm_plus1: Bool,
  elf_norm_plus1: Bool,
  +hidden: Nat,
  +align: Nat,
  +max_hidden: Nat
) -> Fp8AddNormPlan:
  Bool.pick(
    Fp8AddNormPlan,
    Bool.and(policy_ok,
    Bool.and(fp8_weights,
    Bool.and(consumer_fp8,
    Bool.and(Bool.not(Bool.xor(norm_plus1, elf_norm_plus1)),
    Bool.and(Nat.is_gt(align, 0n),
    Bool.and(Nat.is_gt(hidden, 0n),
    Bool.and(Nat.is_le(hidden, max_hidden),
             Nat.is_eq(Nat.mod(hidden, align), 0n)))))))),
    Bool.pick(Fp8AddNormPlan, needs_bf16_y, Fp8AnormBoth{}, Fp8AnormOnly{}),
    Fp8AnormNone{}
  )

# promise: A fused FP8 add-norm plan requires policy approval, FP8 mode, an FP8 consumer, matching norm formula, and positive aligned hidden within max_hidden, and emits BF16 y whenever a BF16 consumer needs it.
# catches: selecting Fp8AnormOnly when needs_bf16_y is True in fp8_add_norm_plan
law fp8_add_norm_plan_safe:
  for fp8_weights: Bool
  for consumer_fp8: Bool
  for needs_bf16_y: Bool
  for policy_ok: Bool
  for norm_plus1: Bool
  for elf_norm_plus1: Bool
  for +hidden: Nat
  for +align: Nat
  for +max_hidden: Nat
  {Bool.and(
    Bool.or(
      Bool.not(fp8_anorm_is_fused(fp8_add_norm_plan(fp8_weights, consumer_fp8, needs_bf16_y, policy_ok, norm_plus1, elf_norm_plus1, hidden, align, max_hidden))),
      Bool.and(policy_ok,
      Bool.and(fp8_weights,
      Bool.and(consumer_fp8,
      Bool.and(Bool.not(Bool.xor(norm_plus1, elf_norm_plus1)),
      Bool.and(Nat.is_gt(align, 0n),
      Bool.and(Nat.is_gt(hidden, 0n),
      Bool.and(Nat.is_le(hidden, max_hidden),
               Nat.is_eq(Nat.mod(hidden, align), 0n))))))))
    ),
    Bool.or(
      Bool.not(Bool.and(fp8_anorm_is_fused(fp8_add_norm_plan(fp8_weights, consumer_fp8, needs_bf16_y, policy_ok, norm_plus1, elf_norm_plus1, hidden, align, max_hidden)), needs_bf16_y)),
      fp8_anorm_writes_y(fp8_add_norm_plan(fp8_weights, consumer_fp8, needs_bf16_y, policy_ok, norm_plus1, elf_norm_plus1, hidden, align, max_hidden))
    )
  ) == True{} : Bool}

def fp8_add_norm_plan_safe(fp8_weights, consumer_fp8, needs_bf16_y, policy_ok, norm_plus1, elf_norm_plus1, hidden, align, max_hidden):
  +ok = Bool.and(policy_ok,
        Bool.and(fp8_weights,
        Bool.and(consumer_fp8,
        Bool.and(Bool.not(Bool.xor(norm_plus1, elf_norm_plus1)),
        Bool.and(Nat.is_gt(align, 0n),
        Bool.and(Nat.is_gt(hidden, 0n),
        Bool.and(Nat.is_le(hidden, max_hidden),
                 Nat.is_eq(Nat.mod(hidden, align), 0n))))))))
  ff_anorm_pick_safe(ok, needs_bf16_y)

# promise: Any positive multiple of a positive vector alignment within max_hidden with matching norm formula yields a fused plan when policy and FP8 consumer are enabled.
# catches: returning Fp8AnormNone unconditionally in fp8_add_norm_plan
law fp8_add_norm_plan_accepts_aligned:
  for +norm_plus1: Bool
  for +needs_bf16_y: Bool
  for +bp: Nat
  for +ap: Nat
  for +slack: Nat
  {fp8_anorm_is_fused(fp8_add_norm_plan(
    True{},
    True{},
    needs_bf16_y,
    True{},
    norm_plus1,
    norm_plus1,
    Nat.mul(1n+bp, 1n+ap),
    1n+ap,
    Nat.add(Nat.mul(1n+bp, 1n+ap), slack)
  )) == True{} : Bool}

def fp8_add_norm_plan_accepts_aligned(norm_plus1, needs_bf16_y, bp, ap, slack):
  +h = Nat.mul(1n+bp, 1n+ap)
  +heq_n = ff_bool_eq_refl(norm_plus1)
  +hle = L.nat_add_le_r(h, slack)
  +hmod = ff_eq_zero(Nat.mod(h, 1n+ap), L.nat_mod_mul(1n+bp, ap))
  +p1 = G.g_bool_and_tt(Nat.is_le(h, Nat.add(h, slack)), Nat.is_eq(Nat.mod(h, 1n+ap), 0n), hle, hmod)
  +p2 = G.g_bool_and_tt(Bool.not(Bool.xor(norm_plus1, norm_plus1)), Bool.and(Nat.is_le(h, Nat.add(h, slack)), Nat.is_eq(Nat.mod(h, 1n+ap), 0n)), heq_n, p1)
  ff_anorm_pick_fused_true(
    Bool.and(Bool.not(Bool.xor(norm_plus1, norm_plus1)), Bool.and(Nat.is_le(h, Nat.add(h, slack)), Nat.is_eq(Nat.mod(h, 1n+ap), 0n))),
    p2,
    needs_bf16_y
  )

# ============================================================================
# 2. Fused Gated DeltaNet post-norm + FP8 cast (`gdn_postd_fp8`)
# ============================================================================

# Eligible when policy, FP8 weights, and an FP8 consumer (`{wpfx}W_o` on matching
# prefix) are active, head counts, key/value dims, and the ELF's value-head
# store grouping (`elf_head_group`) are positive, `v_heads` is divisible by
# `elf_head_group` and `k_heads`, and all four shape dimensions match the ELF.
def fp8_gdn_post_eligible(
  fp8_weights: Bool,
  consumer_fp8: Bool,
  policy_ok: Bool,
  +k_heads: Nat,
  +v_heads: Nat,
  +k_dim: Nat,
  +v_dim: Nat,
  +elf_k_heads: Nat,
  +elf_v_heads: Nat,
  +elf_k_dim: Nat,
  +elf_v_dim: Nat,
  +elf_head_group: Nat
) -> Bool:
  Bool.and(policy_ok,
  Bool.and(fp8_weights,
  Bool.and(consumer_fp8,
  Bool.and(Nat.is_gt(k_heads, 0n),
  Bool.and(Nat.is_gt(v_heads, 0n),
  Bool.and(Nat.is_gt(k_dim, 0n),
  Bool.and(Nat.is_gt(v_dim, 0n),
  Bool.and(Nat.is_gt(elf_head_group, 0n),
  Bool.and(Nat.is_eq(Nat.mod(v_heads, elf_head_group), 0n),
  Bool.and(Nat.is_eq(Nat.mod(v_heads, k_heads), 0n),
  Bool.and(Nat.is_eq(k_heads, elf_k_heads),
  Bool.and(Nat.is_eq(v_heads, elf_v_heads),
  Bool.and(Nat.is_eq(k_dim, elf_k_dim),
           Nat.is_eq(v_dim, elf_v_dim))))))))))))))

# promise: Selecting fused FP8 GDN post guarantees policy approval, FP8 mode, an FP8 consumer, positive value heads divisible by elf_head_group and k_heads, positive key/value dims, and an exact ELF shape match.
# catches: dropping the consumer_fp8 check in fp8_gdn_post_eligible
law fp8_gdn_post_safe:
  for fp8_weights: Bool
  for consumer_fp8: Bool
  for policy_ok: Bool
  for +k_heads: Nat
  for +v_heads: Nat
  for +k_dim: Nat
  for +v_dim: Nat
  for +elf_k_heads: Nat
  for +elf_v_heads: Nat
  for +elf_k_dim: Nat
  for +elf_v_dim: Nat
  for +elf_head_group: Nat
  {Bool.or(
    Bool.not(fp8_gdn_post_eligible(fp8_weights, consumer_fp8, policy_ok, k_heads, v_heads, k_dim, v_dim, elf_k_heads, elf_v_heads, elf_k_dim, elf_v_dim, elf_head_group)),
    Bool.and(policy_ok,
    Bool.and(fp8_weights,
    Bool.and(consumer_fp8,
    Bool.and(Nat.is_gt(k_heads, 0n),
    Bool.and(Nat.is_gt(v_heads, 0n),
    Bool.and(Nat.is_gt(k_dim, 0n),
    Bool.and(Nat.is_gt(v_dim, 0n),
    Bool.and(Nat.is_gt(elf_head_group, 0n),
    Bool.and(Nat.is_eq(Nat.mod(v_heads, elf_head_group), 0n),
    Bool.and(Nat.is_eq(Nat.mod(v_heads, k_heads), 0n),
    Bool.and(Nat.is_eq(k_heads, elf_k_heads),
    Bool.and(Nat.is_eq(v_heads, elf_v_heads),
    Bool.and(Nat.is_eq(k_dim, elf_k_dim),
             Nat.is_eq(v_dim, elf_v_dim))))))))))))))
  ) == True{} : Bool}

def fp8_gdn_post_safe(fp8_weights, consumer_fp8, policy_ok, k_heads, v_heads, k_dim, v_dim, elf_k_heads, elf_v_heads, elf_k_dim, elf_v_dim, elf_head_group):
  ff_imp_refl(fp8_gdn_post_eligible(fp8_weights, consumer_fp8, policy_ok, k_heads, v_heads, k_dim, v_dim, elf_k_heads, elf_v_heads, elf_k_dim, elf_v_dim, elf_head_group))

# promise: Every positive matching GDN shape with v_heads divisible by positive elf_head_group and k_heads is accepted when FP8 mode, FP8 consumer, and policy are enabled.
# catches: requiring an even repeat v_heads / k_heads in fp8_gdn_post_eligible
law fp8_gdn_post_accepts_matching_shape:
  for +kp: Nat
  for +vp: Nat
  for +kdp: Nat
  for +vdp: Nat
  for +gp: Nat
  for hg: {Nat.is_eq(Nat.mod(1n+vp, 1n+gp), 0n) == True{} : Bool}
  for hk: {Nat.is_eq(Nat.mod(1n+vp, 1n+kp), 0n) == True{} : Bool}
  {fp8_gdn_post_eligible(
    True{},
    True{},
    True{},
    1n+kp,
    1n+vp,
    1n+kdp,
    1n+vdp,
    1n+kp,
    1n+vp,
    1n+kdp,
    1n+vdp,
    1n+gp
  ) == True{} : Bool}

def fp8_gdn_post_accepts_matching_shape(kp, vp, kdp, vdp, gp, hg, hk):
  +kh = {1n+kp : Nat}
  +vh = {1n+vp : Nat}
  +kd = {1n+kdp : Nat}
  +vd = {1n+vdp : Nat}
  +eg = {1n+gp : Nat}
  +p1 = G.g_bool_and_tt(Nat.is_eq(kd, kd), Nat.is_eq(vd, vd), G.g_nat_eq_refl(kd), G.g_nat_eq_refl(vd))
  +p2 = G.g_bool_and_tt(Nat.is_eq(vh, vh), Bool.and(Nat.is_eq(kd, kd), Nat.is_eq(vd, vd)), G.g_nat_eq_refl(vh), p1)
  +p3 = G.g_bool_and_tt(Nat.is_eq(kh, kh), Bool.and(Nat.is_eq(vh, vh), Bool.and(Nat.is_eq(kd, kd), Nat.is_eq(vd, vd))), G.g_nat_eq_refl(kh), p2)
  +p4 = G.g_bool_and_tt(Nat.is_eq(Nat.mod(vh, kh), 0n), Bool.and(Nat.is_eq(kh, kh), Bool.and(Nat.is_eq(vh, vh), Bool.and(Nat.is_eq(kd, kd), Nat.is_eq(vd, vd)))), hk, p3)
  G.g_bool_and_tt(Nat.is_eq(Nat.mod(vh, eg), 0n), Bool.and(Nat.is_eq(Nat.mod(vh, kh), 0n), Bool.and(Nat.is_eq(kh, kh), Bool.and(Nat.is_eq(vh, vh), Bool.and(Nat.is_eq(kd, kd), Nat.is_eq(vd, vd))))), hg, p4)

# ============================================================================
# 3. Fused full-attention post-gate + FP8 cast (`attn_post_f32_fp8`)
# ============================================================================

# Eligible when policy, FP8 weights, and an FP8 consumer (single unprefixed slot
# feeding FP8 `{wpfx}W_o`) are active, head_dim / n_kv_heads / n_heads are
# positive, n_heads is a multiple of n_kv_heads (valid GQA), and the shape
# matches the compiled ELF.
def fp8_attn_post_eligible(
  fp8_weights: Bool,
  consumer_fp8: Bool,
  policy_ok: Bool,
  +head_dim: Nat,
  +n_kv_heads: Nat,
  +n_heads: Nat,
  +elf_head_dim: Nat,
  +elf_kv_heads: Nat,
  +elf_n_heads: Nat
) -> Bool:
  Bool.and(policy_ok,
  Bool.and(fp8_weights,
  Bool.and(consumer_fp8,
  Bool.and(Nat.is_gt(head_dim, 0n),
  Bool.and(Nat.is_gt(n_kv_heads, 0n),
  Bool.and(Nat.is_gt(n_heads, 0n),
  Bool.and(Nat.is_eq(Nat.mod(n_heads, n_kv_heads), 0n),
  Bool.and(Nat.is_eq(head_dim, elf_head_dim),
  Bool.and(Nat.is_eq(n_kv_heads, elf_kv_heads),
           Nat.is_eq(n_heads, elf_n_heads))))))))))

def ff_and_imp_r(a: Bool, b: Bool) -> {Bool.or(Bool.not(Bool.and(a, b)), b) == True{} : Bool}:
  match a b:
    case True{} True{}: {==}
    case True{} False{}: {==}
    case False{} True{}: {==}
    case False{} False{}: {==}

# promise: Selecting fused FP8 attention post guarantees FP8 mode, an FP8 consumer, positive GQA-divisible head geometry, and an exact ELF shape match.
# catches: dropping the consumer_fp8 check in fp8_attn_post_eligible
law fp8_attn_post_safe:
  for fp8_weights: Bool
  for consumer_fp8: Bool
  for policy_ok: Bool
  for +head_dim: Nat
  for +n_kv_heads: Nat
  for +n_heads: Nat
  for +elf_head_dim: Nat
  for +elf_kv_heads: Nat
  for +elf_n_heads: Nat
  {Bool.or(
    Bool.not(fp8_attn_post_eligible(fp8_weights, consumer_fp8, policy_ok, head_dim, n_kv_heads, n_heads, elf_head_dim, elf_kv_heads, elf_n_heads)),
    Bool.and(fp8_weights,
    Bool.and(consumer_fp8,
    Bool.and(Nat.is_gt(head_dim, 0n),
    Bool.and(Nat.is_gt(n_kv_heads, 0n),
    Bool.and(Nat.is_gt(n_heads, 0n),
    Bool.and(Nat.is_eq(Nat.mod(n_heads, n_kv_heads), 0n),
    Bool.and(Nat.is_eq(head_dim, elf_head_dim),
    Bool.and(Nat.is_eq(n_kv_heads, elf_kv_heads),
             Nat.is_eq(n_heads, elf_n_heads)))))))))
  ) == True{} : Bool}

def fp8_attn_post_safe(fp8_weights, consumer_fp8, policy_ok, head_dim, n_kv_heads, n_heads, elf_head_dim, elf_kv_heads, elf_n_heads):
  ff_and_imp_r(
    policy_ok,
    Bool.and(fp8_weights,
    Bool.and(consumer_fp8,
    Bool.and(Nat.is_gt(head_dim, 0n),
    Bool.and(Nat.is_gt(n_kv_heads, 0n),
    Bool.and(Nat.is_gt(n_heads, 0n),
    Bool.and(Nat.is_eq(Nat.mod(n_heads, n_kv_heads), 0n),
    Bool.and(Nat.is_eq(head_dim, elf_head_dim),
    Bool.and(Nat.is_eq(n_kv_heads, elf_kv_heads),
             Nat.is_eq(n_heads, elf_n_heads)))))))))
  )

# promise: Refusing policy always refuses fused FP8 attention post regardless of shape or FP8 flags.
# catches: replacing policy_ok with True in fp8_attn_post_eligible
law fp8_attn_post_respects_policy:
  for fp8_weights: Bool
  for consumer_fp8: Bool
  for +head_dim: Nat
  for +n_kv_heads: Nat
  for +n_heads: Nat
  for +elf_head_dim: Nat
  for +elf_kv_heads: Nat
  for +elf_n_heads: Nat
  {fp8_attn_post_eligible(fp8_weights, consumer_fp8, False{}, head_dim, n_kv_heads, n_heads, elf_head_dim, elf_kv_heads, elf_n_heads) == False{} : Bool}

def fp8_attn_post_respects_policy(fp8_weights, consumer_fp8, head_dim, n_kv_heads, n_heads, elf_head_dim, elf_kv_heads, elf_n_heads):
  {==}

# promise: Any positive matching GQA shape is accepted by fp8_attn_post_eligible when FP8 mode, FP8 consumer, and policy are enabled.
# catches: returning False unconditionally in fp8_attn_post_eligible
law fp8_attn_post_accepts_matching_gqa:
  for +dp: Nat
  for +kp: Nat
  for +gp: Nat
  {fp8_attn_post_eligible(
    True{},
    True{},
    True{},
    1n+dp,
    1n+kp,
    Nat.mul(1n+gp, 1n+kp),
    1n+dp,
    1n+kp,
    Nat.mul(1n+gp, 1n+kp)
  ) == True{} : Bool}

def fp8_attn_post_accepts_matching_gqa(dp, kp, gp):
  +dh = {1n+dp : Nat}
  +nkv = {1n+kp : Nat}
  +nh = Nat.mul(1n+gp, nkv)
  +hmod = ff_eq_zero(Nat.mod(nh, nkv), L.nat_mod_mul(1n+gp, kp))
  +heq_d = G.g_nat_eq_refl(dh)
  +heq_k = G.g_nat_eq_refl(nkv)
  +heq_h = G.g_nat_eq_refl(nh)
  +p1 = G.g_bool_and_tt(Nat.is_eq(nkv, nkv), Nat.is_eq(nh, nh), heq_k, heq_h)
  +p2 = G.g_bool_and_tt(Nat.is_eq(dh, dh), Bool.and(Nat.is_eq(nkv, nkv), Nat.is_eq(nh, nh)), heq_d, p1)
  G.g_bool_and_tt(Nat.is_eq(Nat.mod(nh, nkv), 0n), Bool.and(Nat.is_eq(dh, dh), Bool.and(Nat.is_eq(nkv, nkv), Nat.is_eq(nh, nh))), hmod, p2)
