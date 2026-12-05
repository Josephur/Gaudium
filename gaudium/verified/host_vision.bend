# Host-CPU vision tower placement, zero-HBM planning, linear host working-memory accounting,
# and host-memory image admission (issue #283).
# Every law is proved in Bend 2 + Lean (`BEND_VERDICT=require`) and erased before Rust emission.

import Base
import nat_lemmas.bend as L
import lemmas.bend as G

# ============================================================================
# 1. Execution target & zero-HBM planning
# ============================================================================

# Where the vision tower runs:
#   VisCard: weights and activation buffers planned in HBM; tower runs on the HPU
#   VisHost: weights stay in host RAM, zero HBM planned for the tower; working memory
#            allocated per image encode and freed afterwards
type VisDevice is Data:
  VisCard{}
  VisHost{}

# HBM bytes planned for a vision tower buffer of `planned` bytes under `dev`.
def vis_hbm_bytes(dev: VisDevice, +planned: Nat) -> Nat:
  match dev:
    case VisCard{}:
      planned
    case VisHost{}:
      0n

# ============================================================================
# 2. Linear host working-memory accounting & budget admission
# ============================================================================

# Host working memory (bytes) required for one image encode of `n_patches` patches:
# linear per-patch activations (`n_patches * per_patch_bytes`), fixed scratch (tiled
# attention and strip buffers), and output embeddings (`emb_bytes`).
# Overflow-safe total def: emits `Option<u64>` in Rust (`None` on u64 overflow).
# rusty-bends: total
def vis_host_work_bytes(+n_patches: Nat, +per_patch_bytes: Nat, +fixed_bytes: Nat, +emb_bytes: Nat) -> Nat:
  Nat.add(Nat.add(Nat.mul(n_patches, per_patch_bytes), fixed_bytes), emb_bytes)

# Effective host-memory budget for one image encode: usable host memory (`host_avail - reserve`),
# capped by a positive explicit `configured` budget (`0n` means no explicit cap beyond usable memory).
def vis_host_budget(+configured: Nat, +host_avail: Nat, +reserve: Nat) -> Nat:
  Bool.pick(
    Nat,
    Nat.is_eq(configured, 0n),
    Nat.sub(host_avail, reserve),
    Nat.min(configured, Nat.sub(host_avail, reserve))
  )

# Whether an image encode needing `need` bytes of host working memory is admitted under
# the effective host-memory budget.
def vis_host_admit(+need: Nat, +configured: Nat, +host_avail: Nat, +reserve: Nat) -> Bool:
  Nat.is_le(need, vis_host_budget(configured, host_avail, reserve))

# Largest multiple of `ppt` (patches per token) patches whose linear working memory
# (`n * per_patch_bytes + fixed_bytes`) fits inside `budget`. Overflow-free and total
# (returns 0n when per_patch_bytes == 0n or ppt == 0n).
def vis_host_max_patches(+budget: Nat, +fixed_bytes: Nat, +per_patch_bytes: Nat, +ppt: Nat) -> Nat:
  +raw = Nat.div(Nat.sub(budget, fixed_bytes), per_patch_bytes)
  Nat.sub(raw, Nat.mod(raw, ppt))

# ============================================================================
# 3. Helper lemmas (erased before Rust codegen)
# ============================================================================

def hv_sub_ge_zero(+a: Nat, +extra: Nat) -> {Nat.sub(a, Nat.add(a, extra)) == 0n : Nat}:
  match a:
    case 0n: {==}
    case 1n+ap:
      hv_sub_ge_zero(ap, extra)

def hv_min_zero_r(+a: Nat) -> {Nat.min(a, 0n) == 0n : Nat}:
  match a:
    case 0n: {==}
    case 1n+_: {==}

def hv_align_down_eq_mul(+a: Nat, +bp: Nat) -> {Nat.sub(a, Nat.mod(a, 1n+bp)) == Nat.mul(Nat.div(a, 1n+bp), 1n+bp) : Nat}:
  +q = Nat.div(a, 1n+bp)
  +r = Nat.mod(a, 1n+bp)
  %L.nat_div_mod_r(a, bp) : {Nat.sub(_, r) == Nat.mul(q, 1n+bp) : Nat}
  L.nat_add_sub_cancel_r(Nat.mul(q, 1n+bp), r)

def hv_div_ge_one(+raw: Nat, +pptp: Nat, h: {Nat.is_le(1n+pptp, raw) == True{} : Bool}) -> {Nat.is_le(1n, Nat.div(raw, 1n+pptp)) == True{} : Bool}:
  %L.nat_sub_add_cancel(raw, 1n+pptp, h) : {Nat.is_le(1n, Nat.div(_, 1n+pptp)) == True{} : Bool}
  %L.nat_add_comm(1n+pptp, Nat.sub(raw, 1n+pptp)) : {Nat.is_le(1n, Nat.div(_, 1n+pptp)) == True{} : Bool}
  G.g_div_holds_one(pptp, Nat.sub(raw, 1n+pptp))

def hv_le_false_of_bound(+x: Nat, +b: Nat, +extra: Nat, h: {Nat.is_le(b, x) == True{} : Bool}) -> {Nat.is_le(Nat.add(x, 1n+extra), b) == False{} : Bool}:
  L.nat_lt_le_false(b, Nat.add(x, 1n+extra), L.nat_le_lt_trans(b, x, Nat.add(x, 1n+extra), h, G.g_nat_lt_add_succ(x, extra)))

# ============================================================================
# 4. Laws and proofs
# ============================================================================

# promise: host-vision mode reserves zero HBM for any vision tower buffer.
# harm: reserving device memory when vision runs on the host would waste GiB of HBM needed for context and lanes.
# catches: VisHost arm returning planned instead of 0n
law vis_host_reserves_no_hbm:
  for +b: Nat
  {vis_hbm_bytes(VisHost{}, b) == 0n : Nat}

def vis_host_reserves_no_hbm(b):
  {==}

# promise: card-vision mode reserves at least the full planned HBM bytes for every vision buffer.
# harm: under-planning HBM in card mode would fail allocation or overwrite adjacent device buffers.
# catches: VisCard arm returning 0n instead of planned
law vis_card_hbm_covers_plan:
  for +b: Nat
  {Nat.is_le(b, vis_hbm_bytes(VisCard{}, b)) == True{} : Bool}

def vis_card_hbm_covers_plan(b):
  L.nat_le_refl(b)

# promise: planned vision HBM bytes never exceed the buffer's planned size under either execution device.
# harm: over-charging HBM beyond the planned buffer size would reject valid contexts that fit on the card.
# catches: VisCard arm adding 1 to planned
law vis_hbm_within_plan:
  for d: VisDevice
  for +b: Nat
  {Nat.is_le(vis_hbm_bytes(d, b), b) == True{} : Bool}

def vis_hbm_within_plan(d, b):
  match d:
    case VisCard{}:
      L.nat_le_refl(b)
    case VisHost{}:
      L.nat_le_zero(b)

# promise: host working memory covers linear per-patch activations plus fixed scratch plus output embeddings.
# harm: under-counting any component could admit an image that OOMs the host or container during encode.
# catches: Nat.add replaced by Nat.max in vis_host_work_bytes
law vis_host_work_covers_linear:
  for +n: Nat
  for +pb: Nat
  for +fb: Nat
  for +eb: Nat
  {Nat.is_le(Nat.add(Nat.mul(n, pb), Nat.add(fb, eb)), vis_host_work_bytes(n, pb, fb, eb)) == True{} : Bool}

def vis_host_work_covers_linear(n, pb, fb, eb):
  %L.nat_add_assoc(Nat.mul(n, pb), fb, eb) : {Nat.is_le(_, Nat.add(Nat.add(Nat.mul(n, pb), fb), eb)) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(Nat.mul(n, pb), fb), eb))

# promise: host working memory stays linear in patch count and never exceeds n * per_patch + fixed + emb.
# harm: quadratic working memory growth would cap large images unnecessarily and reject images that fit with tiled attention.
# catches: extra n * n term added to vis_host_work_bytes
law vis_host_work_linear_bound:
  for +n: Nat
  for +pb: Nat
  for +fb: Nat
  for +eb: Nat
  {Nat.is_le(vis_host_work_bytes(n, pb, fb, eb), Nat.add(Nat.mul(n, pb), Nat.add(fb, eb))) == True{} : Bool}

def vis_host_work_linear_bound(n, pb, fb, eb):
  %L.nat_add_assoc(Nat.mul(n, pb), fb, eb) : {Nat.is_le(Nat.add(Nat.add(Nat.mul(n, pb), fb), eb), _) == True{} : Bool}
  L.nat_le_refl(Nat.add(Nat.add(Nat.mul(n, pb), fb), eb))

# promise: the effective host budget never dips into the host safety reserve.
# harm: ignoring the reserve could let an image encode exhaust host or cgroup memory and trigger the OOM killer.
# catches: vis_host_budget ignoring reserve and returning host_avail
law vis_host_budget_keeps_reserve:
  for +cfg: Nat
  for +res: Nat
  for +rem: Nat
  {Nat.is_le(vis_host_budget(cfg, Nat.add(res, rem), res), rem) == True{} : Bool}

def vis_host_budget_keeps_reserve(cfg, res, rem):
  match cfg:
    case 0n:
      %Equal.sym(Nat, Nat.sub(Nat.add(res, rem), res), rem, L.nat_add_sub_cancel_l(res, rem)) : {Nat.is_le(_, rem) == True{} : Bool}
      L.nat_le_refl(rem)
    case 1n+cp:
      %Equal.sym(Nat, Nat.sub(Nat.add(res, rem), res), rem, L.nat_add_sub_cancel_l(res, rem)) : {Nat.is_le(Nat.min(1n+cp, _), rem) == True{} : Bool}
      L.nat_min_le_r(1n+cp, rem)

# promise: when a positive host-memory budget is configured, the effective budget never exceeds it.
# harm: ignoring --vision-host-mb would allow an image encode to exceed the operator's memory cap.
# catches: vis_host_budget ignoring configured and returning usable
law vis_host_budget_le_configured:
  for +cp: Nat
  for +avail: Nat
  for +res: Nat
  {Nat.is_le(vis_host_budget(1n+cp, avail, res), 1n+cp) == True{} : Bool}

def vis_host_budget_le_configured(cp, avail, res):
  L.nat_min_le_l(1n+cp, Nat.sub(avail, res))

# promise: when available host memory does not exceed the safety reserve, the effective budget is zero.
# harm: admitting work when host memory is already at or below the reserve could OOM the process.
# catches: vis_host_budget returning configured even when available <= reserve
law vis_host_budget_zero_when_exhausted:
  for +cfg: Nat
  for +avail: Nat
  for +extra: Nat
  {vis_host_budget(cfg, avail, Nat.add(avail, extra)) == 0n : Nat}

def vis_host_budget_zero_when_exhausted(cfg, avail, extra):
  match cfg:
    case 0n:
      hv_sub_ge_zero(avail, extra)
    case 1n+cp:
      %Equal.sym(Nat, Nat.sub(avail, Nat.add(avail, extra)), 0n, hv_sub_ge_zero(avail, extra)) : {Nat.min(1n+cp, _) == 0n : Nat}
      hv_min_zero_r(1n+cp)

# promise: any image encode needing strictly more than usable host memory (host_avail - reserve) is refused.
# harm: admitting an image past usable host memory could trigger the OOM killer even if a higher budget was configured.
# catches: vis_host_admit ignoring reserve or returning True unconditionally
law vis_host_admit_rejects_over_usable:
  for +cfg: Nat
  for +res: Nat
  for +rem: Nat
  for +extra: Nat
  {vis_host_admit(Nat.add(rem, 1n+extra), cfg, Nat.add(res, rem), res) == False{} : Bool}

def vis_host_admit_rejects_over_usable(cfg, res, rem, extra):
  hv_le_false_of_bound(rem, vis_host_budget(cfg, Nat.add(res, rem), res), extra, vis_host_budget_keeps_reserve(cfg, res, rem))

# promise: any image encode needing strictly more than a positive configured budget is refused.
# harm: ignoring --vision-host-mb in admission would allow images past the operator's host RAM cap.
# catches: vis_host_budget ignoring positive configured budget or vis_host_admit returning True unconditionally
law vis_host_admit_rejects_over_configured:
  for +cp: Nat
  for +avail: Nat
  for +res: Nat
  for +extra: Nat
  {vis_host_admit(Nat.add(1n+cp, 1n+extra), 1n+cp, avail, res) == False{} : Bool}

def vis_host_admit_rejects_over_configured(cp, avail, res, extra):
  hv_le_false_of_bound(1n+cp, vis_host_budget(1n+cp, avail, res), extra, vis_host_budget_le_configured(cp, avail, res))

# promise: with no explicit cap, an image needing at most available host memory minus reserve is admitted.
# harm: an overly strict admission check would refuse valid images when the host has plenty of free RAM.
# catches: vis_host_admit returning False unconditionally or treating configured == 0 as zero bytes
law vis_host_admit_accepts_within_usable:
  for +need: Nat
  for +res: Nat
  for +extra: Nat
  {vis_host_admit(need, 0n, Nat.add(res, Nat.add(need, extra)), res) == True{} : Bool}

def vis_host_admit_accepts_within_usable(need, res, extra):
  %Equal.sym(Nat, Nat.sub(Nat.add(res, Nat.add(need, extra)), res), Nat.add(need, extra), L.nat_add_sub_cancel_l(res, Nat.add(need, extra))) : {Nat.is_le(need, _) == True{} : Bool}
  L.nat_add_le_r(need, extra)

# promise: with a positive configured budget, an image fitting both the configured budget and usable host memory is admitted.
# harm: subtracting the reserve from the configured budget or refusing positive budgets would reject valid images.
# catches: vis_host_budget returning 0 for positive configured budgets
law vis_host_admit_accepts_within_configured:
  for +need: Nat
  for +c_extra: Nat
  for +a_extra: Nat
  for +res: Nat
  {vis_host_admit(need, Nat.add(need, 1n+c_extra), Nat.add(res, Nat.add(need, a_extra)), res) == True{} : Bool}

def vis_host_admit_accepts_within_configured(need, c_extra, a_extra, res):
  +h_cfg = L.nat_add_le_r(need, 1n+c_extra)
  +h_ava = L.nat_add_le_r(need, a_extra)
  %Equal.sym(Nat, Nat.add(need, 1n+c_extra), 1n+Nat.add(need, c_extra), L.nat_add_succ_r(need, c_extra)) : {Nat.is_le(need, vis_host_budget(_, Nat.add(res, Nat.add(need, a_extra)), res)) == True{} : Bool}
  %Equal.sym(Nat, Nat.sub(Nat.add(res, Nat.add(need, a_extra)), res), Nat.add(need, a_extra), L.nat_add_sub_cancel_l(res, Nat.add(need, a_extra))) : {Nat.is_le(need, Nat.min(1n+Nat.add(need, c_extra), _)) == True{} : Bool}
  %L.nat_add_succ_r(need, c_extra) : {Nat.is_le(need, Nat.min(_, Nat.add(need, a_extra))) == True{} : Bool}
  G.g_nat_le_min(Nat.add(need, 1n+c_extra), Nat.add(need, a_extra), need, h_cfg, h_ava)

# promise: the maximum patch count derived from a host budget always keeps its linear working memory within that budget.
# harm: over-estimating max patches would admit images that fail or OOM during host encode.
# catches: vis_host_max_patches ignoring fixed_bytes
law vis_host_max_patches_fits_budget:
  for +rem: Nat
  for +fb: Nat
  for +pbp: Nat
  for +pptp: Nat
  {Nat.is_le(Nat.add(Nat.mul(vis_host_max_patches(Nat.add(fb, rem), fb, 1n+pbp, 1n+pptp), 1n+pbp), fb), Nat.add(fb, rem)) == True{} : Bool}

def vis_host_max_patches_fits_budget(rem, fb, pbp, pptp):
  %Equal.sym(Nat, Nat.sub(Nat.add(fb, rem), fb), rem, L.nat_add_sub_cancel_l(fb, rem)) : {Nat.is_le(Nat.add(Nat.mul(Nat.sub(Nat.div(_, 1n+pbp), Nat.mod(Nat.div(_, 1n+pbp), 1n+pptp)), 1n+pbp), fb), Nat.add(fb, rem)) == True{} : Bool}
  +raw = Nat.div(rem, 1n+pbp)
  +aligned = Nat.sub(raw, Nat.mod(raw, 1n+pptp))
  +h_al_le_raw = G.g_nat_sub_le_self(raw, Nat.mod(raw, 1n+pptp))
  +h_mul_le = L.nat_mul_le_mono_r(aligned, raw, 1n+pbp, h_al_le_raw)
  +h_bytes_le = L.nat_le_trans(Nat.mul(aligned, 1n+pbp), Nat.mul(raw, 1n+pbp), rem, h_mul_le, L.nat_align_down_le(rem, pbp))
  %L.nat_add_comm(fb, Nat.mul(aligned, 1n+pbp)) : {Nat.is_le(_, Nat.add(fb, rem)) == True{} : Bool}
  L.nat_add_le_mono(fb, fb, Nat.mul(aligned, 1n+pbp), rem, L.nat_le_refl(fb), h_bytes_le)

# promise: the maximum patch count derived from a host budget is always an exact multiple of patches per token.
# harm: an unaligned patch cap would fail VisionTower validation and reject images at startup or request time.
# catches: vis_host_max_patches returning raw without aligning down to a multiple of ppt
law vis_host_max_patches_aligned:
  for +b: Nat
  for +fb: Nat
  for +pb: Nat
  for +pptp: Nat
  {Nat.is_eq(Nat.mod(vis_host_max_patches(b, fb, pb, 1n+pptp), 1n+pptp), 0n) == True{} : Bool}

def vis_host_max_patches_aligned(b, fb, pb, pptp):
  match pb:
    case 0n: {==}
    case 1n+pbp:
      +raw = Nat.div(Nat.sub(b, fb), 1n+pbp)
      %Equal.sym(Nat, Nat.sub(raw, Nat.mod(raw, 1n+pptp)), Nat.mul(Nat.div(raw, 1n+pptp), 1n+pptp), hv_align_down_eq_mul(raw, pptp)) : {Nat.is_eq(Nat.mod(_, 1n+pptp), 0n) == True{} : Bool}
      %Equal.sym(Nat, Nat.mod(Nat.mul(Nat.div(raw, 1n+pptp), 1n+pptp), 1n+pptp), 0n, L.nat_mod_mul(Nat.div(raw, 1n+pptp), pptp)) : {Nat.is_eq(_, 0n) == True{} : Bool}
      {==}

# promise: when the host budget does not exceed fixed scratch overhead, zero patches fit.
# harm: returning a positive patch cap when even fixed scratch does not fit would admit impossible images.
# catches: vis_host_max_patches ignoring fixed_bytes when budget <= fixed_bytes
law vis_host_max_patches_zero_when_short:
  for +b: Nat
  for +extra: Nat
  for +pb: Nat
  for +ppt: Nat
  {vis_host_max_patches(b, Nat.add(b, extra), pb, ppt) == 0n : Nat}

def vis_host_max_patches_zero_when_short(b, extra, pb, ppt):
  match pb:
    case 0n: {==}
    case 1n+pbp:
      %Equal.sym(Nat, Nat.sub(b, Nat.add(b, extra)), 0n, hv_sub_ge_zero(b, extra)) : {Nat.sub(Nat.div(_, 1n+pbp), Nat.mod(Nat.div(_, 1n+pbp), ppt)) == 0n : Nat}
      {==}

# promise: a zero per-patch byte cost yields zero max patches safely without dividing by zero.
# harm: returning budget instead of dividing by per_patch_bytes would yield an invalid huge patch count on degenerate specs.
# catches: vis_host_max_patches returning budget unchanged
law vis_host_max_patches_zero_per_patch:
  for +b: Nat
  for +fb: Nat
  for +ppt: Nat
  {vis_host_max_patches(b, fb, 0n, ppt) == 0n : Nat}

def vis_host_max_patches_zero_per_patch(b, fb, ppt):
  {==}

# promise: a zero patches-per-token divisor yields zero max patches safely without dividing by zero.
# harm: dropping alignment subtraction would leave raw nonzero patches when ppt == 0.
# catches: vis_host_max_patches returning raw without subtracting raw % ppt
law vis_host_max_patches_zero_ppt:
  for +b: Nat
  for +fb: Nat
  for +pb: Nat
  {vis_host_max_patches(b, fb, pb, 0n) == 0n : Nat}

def vis_host_max_patches_zero_ppt(b, fb, pb):
  L.nat_sub_self(Nat.div(Nat.sub(b, fb), pb))

# promise: when the host budget covers fixed scratch plus at least one full token of patches, at least one token of patches is admitted.
# harm: returning 0 unconditionally would disable host vision even when host RAM is ample.
# catches: vis_host_max_patches returning 0 unconditionally
law vis_host_max_patches_liveness:
  for +fb: Nat
  for +pbp: Nat
  for +pptp: Nat
  for +extra: Nat
  {Nat.is_le(1n+pptp, vis_host_max_patches(Nat.add(fb, Nat.add(Nat.mul(1n+pptp, 1n+pbp), extra)), fb, 1n+pbp, 1n+pptp)) == True{} : Bool}

def vis_host_max_patches_liveness(fb, pbp, pptp, extra):
  +rem = Nat.add(Nat.mul(1n+pptp, 1n+pbp), extra)
  %Equal.sym(Nat, Nat.sub(Nat.add(fb, rem), fb), rem, L.nat_add_sub_cancel_l(fb, rem)) : {Nat.is_le(1n+pptp, Nat.sub(Nat.div(_, 1n+pbp), Nat.mod(Nat.div(_, 1n+pbp), 1n+pptp))) == True{} : Bool}
  +raw = Nat.div(rem, 1n+pbp)
  %Equal.sym(Nat, Nat.sub(raw, Nat.mod(raw, 1n+pptp)), Nat.mul(Nat.div(raw, 1n+pptp), 1n+pptp), hv_align_down_eq_mul(raw, pptp)) : {Nat.is_le(1n+pptp, _) == True{} : Bool}
  +h_q_ge_1 = hv_div_ge_one(raw, pptp, G.g_div_mul_add_ge(1n+pptp, pbp, extra))
  +h_mul = L.nat_mul_le_mono_r(1n, Nat.div(raw, 1n+pptp), 1n+pptp, h_q_ge_1)
  %L.nat_add_zero_r(1n+pptp) : {Nat.is_le(_, Nat.mul(Nat.div(raw, 1n+pptp), 1n+pptp)) == True{} : Bool}
  h_mul
