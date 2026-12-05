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
# linear per-patch activations (`n_patches * per_patch_bytes`) plus fixed scratch
# (`fixed_bytes`), rounded up to `page_align` for huge-page slab mapping, plus output
# embeddings (`emb_bytes`).
# Overflow-safe total def: emits `Option<u64>` in Rust (`None` on u64 overflow).
# rusty-bends: total
def vis_host_work_bytes(
  +n_patches: Nat,
  +per_patch_bytes: Nat,
  +fixed_bytes: Nat,
  +emb_bytes: Nat,
  +page_align: Nat
) -> Nat:
  +slab = Nat.add(Nat.mul(n_patches, per_patch_bytes), fixed_bytes)
  +rem = Nat.mod(slab, page_align)
  +pad = Bool.pick(Nat, Nat.is_eq(rem, 0n), 0n, Nat.sub(page_align, rem))
  Nat.add(Nat.add(slab, pad), emb_bytes)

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

def hv_le_false_of_bound(+x: Nat, +b: Nat, +extra: Nat, h: {Nat.is_le(b, x) == True{} : Bool}) -> {Nat.is_le(Nat.add(x, 1n+extra), b) == False{} : Bool}:
  L.nat_lt_le_false(b, Nat.add(x, 1n+extra), L.nat_le_lt_trans(b, x, Nat.add(x, 1n+extra), h, G.g_nat_lt_add_succ(x, extra)))

def hv_budget_le_sub(+cfg: Nat, +avail: Nat, +res: Nat) -> {Nat.is_le(vis_host_budget(cfg, avail, res), Nat.sub(avail, res)) == True{} : Bool}:
  match cfg:
    case 0n:
      L.nat_le_refl(Nat.sub(avail, res))
    case 1n+cp:
      L.nat_min_le_r(1n+cp, Nat.sub(avail, res))

def hv_pad_le_align(c: Bool, +pa: Nat, +rem: Nat) -> {Nat.is_le(Bool.pick(Nat, c, 0n, Nat.sub(pa, rem)), pa) == True{} : Bool}:
  match c:
    case True{}:
      L.nat_le_zero(pa)
    case False{}:
      G.g_nat_sub_le_self(pa, rem)

def hv_add_mid_le(+a: Nat, +b: Nat, +c: Nat, +d: Nat, h: {Nat.is_le(b, d) == True{} : Bool}) -> {Nat.is_le(Nat.add(Nat.add(a, b), c), Nat.add(Nat.add(a, c), d)) == True{} : Bool}:
  %Equal.sym(Nat, Nat.add(Nat.add(a, b), c), Nat.add(a, Nat.add(b, c)), L.nat_add_assoc(a, b, c)) : {Nat.is_le(_, Nat.add(Nat.add(a, c), d)) == True{} : Bool}
  %L.nat_add_comm(c, b) : {Nat.is_le(Nat.add(a, _), Nat.add(Nat.add(a, c), d)) == True{} : Bool}
  %L.nat_add_assoc(a, c, b) : {Nat.is_le(_, Nat.add(Nat.add(a, c), d)) == True{} : Bool}
  L.nat_add_le_mono(Nat.add(a, c), Nat.add(a, c), b, d, L.nat_le_refl(Nat.add(a, c)), h)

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
  for +pa: Nat
  {Nat.is_le(Nat.add(Nat.mul(n, pb), Nat.add(fb, eb)), vis_host_work_bytes(n, pb, fb, eb, pa)) == True{} : Bool}

def vis_host_work_covers_linear(n, pb, fb, eb, pa):
  +slab = Nat.add(Nat.mul(n, pb), fb)
  +rem = Nat.mod(slab, pa)
  +pad = Bool.pick(Nat, Nat.is_eq(rem, 0n), 0n, Nat.sub(pa, rem))
  %L.nat_add_assoc(Nat.mul(n, pb), fb, eb) : {Nat.is_le(_, Nat.add(Nat.add(slab, pad), eb)) == True{} : Bool}
  L.nat_add_le_mono(slab, Nat.add(slab, pad), eb, eb, L.nat_add_le_r(slab, pad), L.nat_le_refl(eb))

# promise: host working memory stays linear in patch count, within at most one page_align quantum above n * per_patch + fixed + emb.
# harm: quadratic working memory growth would cap large images unnecessarily and reject images that fit with tiled attention.
# catches: extra n * n term added to vis_host_work_bytes
law vis_host_work_linear_bound:
  for +n: Nat
  for +pb: Nat
  for +fb: Nat
  for +eb: Nat
  for +pa: Nat
  {Nat.is_le(vis_host_work_bytes(n, pb, fb, eb, pa), Nat.add(Nat.add(Nat.mul(n, pb), Nat.add(fb, eb)), pa)) == True{} : Bool}

def vis_host_work_linear_bound(n, pb, fb, eb, pa):
  +slab = Nat.add(Nat.mul(n, pb), fb)
  +rem = Nat.mod(slab, pa)
  +pad = Bool.pick(Nat, Nat.is_eq(rem, 0n), 0n, Nat.sub(pa, rem))
  %L.nat_add_assoc(Nat.mul(n, pb), fb, eb) : {Nat.is_le(Nat.add(Nat.add(slab, pad), eb), Nat.add(_, pa)) == True{} : Bool}
  hv_add_mid_le(slab, pad, eb, pa, hv_pad_le_align(Nat.is_eq(rem, 0n), pa, rem))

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

# promise: any image encode needing strictly more than usable host memory (saturating host_avail - reserve, including when host_avail <= reserve) is refused.
# harm: admitting an image past usable host memory or when memory is below reserve could trigger the OOM killer even if a higher budget was configured.
# catches: vis_host_admit ignoring reserve or admitting below reserve
law vis_host_admit_rejects_over_usable:
  for +cfg: Nat
  for +avail: Nat
  for +res: Nat
  for +extra: Nat
  {vis_host_admit(Nat.add(Nat.sub(avail, res), 1n+extra), cfg, avail, res) == False{} : Bool}

def vis_host_admit_rejects_over_usable(cfg, avail, res, extra):
  hv_le_false_of_bound(Nat.sub(avail, res), vis_host_budget(cfg, avail, res), extra, hv_budget_le_sub(cfg, avail, res))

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

# promise: with a positive configured budget, any positive request fitting both the configured budget (including exact equality) and usable host memory is admitted.
# harm: subtracting the reserve from the configured budget or rejecting exact-equality fits would refuse valid images.
# catches: vis_host_budget returning 0 for positive configured budgets or vis_host_admit using strict Nat.is_lt
law vis_host_admit_accepts_within_configured:
  for +needp: Nat
  for +c_extra: Nat
  for +a_extra: Nat
  for +res: Nat
  {vis_host_admit(1n+needp, Nat.add(1n+needp, c_extra), Nat.add(res, Nat.add(1n+needp, a_extra)), res) == True{} : Bool}

def vis_host_admit_accepts_within_configured(needp, c_extra, a_extra, res):
  +h_cfg = L.nat_add_le_r(1n+needp, c_extra)
  +h_ava = L.nat_add_le_r(1n+needp, a_extra)
  %Equal.sym(Nat, Nat.sub(Nat.add(res, Nat.add(1n+needp, a_extra)), res), Nat.add(1n+needp, a_extra), L.nat_add_sub_cancel_l(res, Nat.add(1n+needp, a_extra))) : {Nat.is_le(1n+needp, Nat.min(1n+Nat.add(needp, c_extra), _)) == True{} : Bool}
  G.g_nat_le_min(1n+Nat.add(needp, c_extra), Nat.add(1n+needp, a_extra), 1n+needp, h_cfg, h_ava)
