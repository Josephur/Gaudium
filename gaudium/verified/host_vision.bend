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

# promise: host working memory covers the page_align-rounded linear slab (n * per_patch + fixed) plus output embeddings.
# harm: under-counting any component or dropping huge-page slab rounding could admit an image whose mapped slab exceeds the budget.
# catches: Nat.add replaced by Nat.max or page_align padding dropped in vis_host_work_bytes
law vis_host_work_covers_linear:
  for +n: Nat
  for +pb: Nat
  for +fb: Nat
  for +eb: Nat
  for +pa: Nat
  {Nat.is_le(Nat.add(Nat.add(Nat.add(Nat.mul(n, pb), fb), Bool.pick(Nat, Nat.is_eq(Nat.mod(Nat.add(Nat.mul(n, pb), fb), pa), 0n), 0n, Nat.sub(pa, Nat.mod(Nat.add(Nat.mul(n, pb), fb), pa)))), eb), vis_host_work_bytes(n, pb, fb, eb, pa)) == True{} : Bool}

def vis_host_work_covers_linear(n, pb, fb, eb, pa):
  L.nat_le_refl(vis_host_work_bytes(n, pb, fb, eb, pa))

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


# ============================================================================
# 5. Verified host working-memory slab layout (strip sizing, aligned disjoint
#    partitions, huge-page mapping, and admission-budget linkage)
# ============================================================================

# Exact aligned working-memory slab layout for one host-CPU vision encode:
#   9 disjoint aligned partitions inside one anonymous mapping:
#     x, norm_x, q_h, k_h, v_h (each `sz_nh`),
#     cos, sin (each `sz_rope`),
#     strip (`sz_strip`), merge_out (`sz_merge`),
#   plus `raw_bytes` (end of last partition) and `mapped_bytes` (rounded up to `page_align`).
type VisHostSlab is Data:
  VisHostSlab{off_x: Nat, off_norm: Nat, off_q: Nat, off_k: Nat, off_v: Nat, off_cos: Nat, off_sin: Nat, off_strip: Nat, off_merge: Nat, sz_nh: Nat, sz_rope: Nat, sz_strip: Nat, sz_merge: Nat, raw_bytes: Nat, mapped_bytes: Nat}

# Shared strip element count for patch-embed, QKV, MLP, and 2x2 merger strips (O(1) in n and m_tok).
# Overflow-safe total def: emits `Option<u64>` in Rust.
# rusty-bends: total
def vis_host_strip_elems(
  +n: Nat,
  +m_tok: Nat,
  +h: Nat,
  +inter: Nat,
  +patch_row: Nat,
  +mw: Nat,
  +strip_p: Nat,
  +merge_t: Nat
) -> Nat:
  +ps = Nat.min(n, strip_p)
  +ts = Nat.min(m_tok, merge_t)
  +w_p = Nat.max(Nat.max(inter, Nat.mul(3n, h)), patch_row)
  Nat.max(Nat.mul(ps, w_p), Nat.mul(ts, mw))

# Exact aligned sizes, disjoint offsets, raw total, and page-aligned mapped size for the
# host-vision working slab. Consumed directly by both admission and slab slicing in Rust.
# Overflow-safe total def: emits `Option<VisHostSlab>` in Rust.
# rusty-bends: total
def vis_host_slab_layout(
  +nh_bytes: Nat,
  +rope_bytes: Nat,
  +strip_bytes: Nat,
  +merge_out_bytes: Nat,
  +align: Nat,
  +page_align: Nat
) -> VisHostSlab:
  +r_nh = Nat.mod(nh_bytes, align)
  +sz_nh = Nat.add(nh_bytes, Bool.pick(Nat, Nat.is_eq(r_nh, 0n), 0n, Nat.sub(align, r_nh)))
  +r_rp = Nat.mod(rope_bytes, align)
  +sz_rope = Nat.add(rope_bytes, Bool.pick(Nat, Nat.is_eq(r_rp, 0n), 0n, Nat.sub(align, r_rp)))
  +r_st = Nat.mod(strip_bytes, align)
  +sz_strip = Nat.add(strip_bytes, Bool.pick(Nat, Nat.is_eq(r_st, 0n), 0n, Nat.sub(align, r_st)))
  +r_mg = Nat.mod(merge_out_bytes, align)
  +sz_merge = Nat.add(merge_out_bytes, Bool.pick(Nat, Nat.is_eq(r_mg, 0n), 0n, Nat.sub(align, r_mg)))
  +off_norm = sz_nh
  +off_q = Nat.add(off_norm, sz_nh)
  +off_k = Nat.add(off_q, sz_nh)
  +off_v = Nat.add(off_k, sz_nh)
  +off_cos = Nat.add(off_v, sz_nh)
  +off_sin = Nat.add(off_cos, sz_rope)
  +off_strip = Nat.add(off_sin, sz_rope)
  +off_merge = Nat.add(off_strip, sz_strip)
  +raw_bytes = Nat.add(off_merge, sz_merge)
  +r_pg = Nat.mod(raw_bytes, page_align)
  +mapped_bytes = Nat.add(raw_bytes, Bool.pick(Nat, Nat.is_eq(r_pg, 0n), 0n, Nat.sub(page_align, r_pg)))
  VisHostSlab{0n, off_norm, off_q, off_k, off_v, off_cos, off_sin, off_strip, off_merge, sz_nh, sz_rope, sz_strip, sz_merge, raw_bytes, mapped_bytes}

def vis_host_slab_mapped(s: VisHostSlab) -> Nat:
  match s:
    case VisHostSlab{_, _, _, _, _, _, _, _, _, _, _, _, _, _, mapped_bytes}:
      mapped_bytes

# Specification predicates over a `VisHostSlab` (zero checked-growth ops).
def vis_host_slab_covers(s: VisHostSlab, +nh: Nat, +rp: Nat, +st: Nat, +mg: Nat) -> Bool:
  match s:
    case VisHostSlab{_, _, _, _, _, _, _, _, _, sz_nh, sz_rope, sz_strip, sz_merge, _, _}:
      Bool.and(
        Nat.is_le(nh, sz_nh),
        Bool.and(
          Nat.is_le(rp, sz_rope),
          Bool.and(Nat.is_le(st, sz_strip), Nat.is_le(mg, sz_merge))
        )
      )

def vis_host_slab_disjoint(+s: VisHostSlab) -> Bool:
  match s:
    case VisHostSlab{+ox, +on, +oq, +ok, +ov, +oc, +os, +ost, +omg, +snh, +srp, +sst, +smg, +raw, +mapped}:
      Bool.and(
        Bool.and(Nat.is_le(ox, on), Nat.is_le(snh, Nat.sub(on, ox))),
        Bool.and(
          Bool.and(Nat.is_le(on, oq), Nat.is_le(snh, Nat.sub(oq, on))),
          Bool.and(
            Bool.and(Nat.is_le(oq, ok), Nat.is_le(snh, Nat.sub(ok, oq))),
            Bool.and(
              Bool.and(Nat.is_le(ok, ov), Nat.is_le(snh, Nat.sub(ov, ok))),
              Bool.and(
                Bool.and(Nat.is_le(ov, oc), Nat.is_le(snh, Nat.sub(oc, ov))),
                Bool.and(
                  Bool.and(Nat.is_le(oc, os), Nat.is_le(srp, Nat.sub(os, oc))),
                  Bool.and(
                    Bool.and(Nat.is_le(os, ost), Nat.is_le(srp, Nat.sub(ost, os))),
                    Bool.and(
                      Bool.and(Nat.is_le(ost, omg), Nat.is_le(sst, Nat.sub(omg, ost))),
                      Bool.and(
                        Bool.and(Nat.is_le(omg, raw), Nat.is_le(smg, Nat.sub(raw, omg))),
                        Nat.is_le(raw, mapped)
                      )
                    )
                  )
                )
              )
            )
          )
        )
      )

def vis_host_slab_aligned_ok(+s: VisHostSlab, +align: Nat, +page_align: Nat) -> Bool:
  match s:
    case VisHostSlab{+ox, +on, +oq, +ok, +ov, +oc, +os, +ost, +omg, +snh, +srp, +sst, +smg, _, +mapped}:
      Bool.and(
        Nat.is_eq(Nat.mod(ox, align), 0n),
        Bool.and(
          Nat.is_eq(Nat.mod(on, align), 0n),
          Bool.and(
            Nat.is_eq(Nat.mod(oq, align), 0n),
            Bool.and(
              Nat.is_eq(Nat.mod(ok, align), 0n),
              Bool.and(
                Nat.is_eq(Nat.mod(ov, align), 0n),
                Bool.and(
                  Nat.is_eq(Nat.mod(oc, align), 0n),
                  Bool.and(
                    Nat.is_eq(Nat.mod(os, align), 0n),
                    Bool.and(
                      Nat.is_eq(Nat.mod(ost, align), 0n),
                      Bool.and(
                        Nat.is_eq(Nat.mod(omg, align), 0n),
                        Bool.and(
                          Nat.is_eq(Nat.mod(snh, align), 0n),
                          Bool.and(
                            Nat.is_eq(Nat.mod(srp, align), 0n),
                            Bool.and(
                              Nat.is_eq(Nat.mod(sst, align), 0n),
                              Bool.and(
                                Nat.is_eq(Nat.mod(smg, align), 0n),
                                Nat.is_eq(Nat.mod(mapped, page_align), 0n)
                              )
                            )
                          )
                        )
                      )
                    )
                  )
                )
              )
            )
          )
        )
      )

# ============================================================================
# 6. Helper lemmas for Section 5 (erased before Rust codegen)
# ============================================================================

def hv_span_ok(+a: Nat, +s: Nat) -> {Bool.and(Nat.is_le(a, Nat.add(a, s)), Nat.is_le(s, Nat.sub(Nat.add(a, s), a))) == True{} : Bool}:
  %Equal.sym(Nat, Nat.sub(Nat.add(a, s), a), s, L.nat_add_sub_cancel_l(a, s)) : {Bool.and(Nat.is_le(a, Nat.add(a, s)), Nat.is_le(s, _)) == True{} : Bool}
  G.g_bool_and_tt(Nat.is_le(a, Nat.add(a, s)), Nat.is_le(s, s), L.nat_add_le_r(a, s), L.nat_le_refl(s))

def hv_span_zero(+s: Nat) -> {Bool.and(Nat.is_le(0n, s), Nat.is_le(s, Nat.sub(s, 0n))) == True{} : Bool}:
  %Equal.sym(Nat, Nat.sub(s, 0n), s, L.nat_sub_zero_r(s)) : {Bool.and(Nat.is_le(0n, s), Nat.is_le(s, _)) == True{} : Bool}
  G.g_bool_and_tt(Nat.is_le(0n, s), Nat.is_le(s, s), L.nat_le_zero(s), L.nat_le_refl(s))

def hv_align_up_mod_aux(
  +x: Nat,
  +ap: Nat,
  b: Bool,
  eb: {b == Nat.is_eq(Nat.mod(x, 1n+ap), 0n) : Bool}
) -> {Nat.mod(Nat.add(x, Bool.pick(Nat, b, 0n, Nat.sub(1n+ap, Nat.mod(x, 1n+ap)))), 1n+ap) == 0n : Nat}:
  match b:
    case True{}:
      %Equal.sym(Nat, Nat.add(x, 0n), x, L.nat_add_zero_r(x)) : {Nat.mod(_, 1n+ap) == 0n : Nat}
      G.g_nat_eq_of_is_eq(Nat.mod(x, 1n+ap), 0n, Equal.sym(Bool, True{}, Nat.is_eq(Nat.mod(x, 1n+ap), 0n), eb))
    case False{}:
      %Equal.sym(Nat, Nat.add(x, Nat.sub(1n+ap, Nat.mod(x, 1n+ap))), Nat.mul(1n+Nat.div(x, 1n+ap), 1n+ap), G.g_nat_align_up_nz_sum(x, ap, Nat.mod(x, 1n+ap), {==}, L.nat_mod_lt(x, ap))) : {Nat.mod(_, 1n+ap) == 0n : Nat}
      L.nat_mod_mul(1n+Nat.div(x, 1n+ap), ap)

def hv_align_up_mod_zero(+x: Nat, +ap: Nat) -> {Nat.mod(Nat.add(x, Bool.pick(Nat, Nat.is_eq(Nat.mod(x, 1n+ap), 0n), 0n, Nat.sub(1n+ap, Nat.mod(x, 1n+ap)))), 1n+ap) == 0n : Nat}:
  hv_align_up_mod_aux(x, ap, Nat.is_eq(Nat.mod(x, 1n+ap), 0n), {==})

def hv_eq_mul_of_mod_zero(+a: Nat, +ap: Nat, ha: {Nat.mod(a, 1n+ap) == 0n : Nat}) -> {Nat.mul(Nat.div(a, 1n+ap), 1n+ap) == a : Nat}:
  %L.nat_add_zero_r(Nat.mul(Nat.div(a, 1n+ap), 1n+ap)) : {_ == a : Nat}
  %ha : {Nat.add(Nat.mul(Nat.div(a, 1n+ap), 1n+ap), _) == a : Nat}
  L.nat_div_mod_r(a, ap)

def hv_mod_add_zero(+a: Nat, +b: Nat, +ap: Nat, ha: {Nat.mod(a, 1n+ap) == 0n : Nat}, hb: {Nat.mod(b, 1n+ap) == 0n : Nat}) -> {Nat.mod(Nat.add(a, b), 1n+ap) == 0n : Nat}:
  +qa = Nat.div(a, 1n+ap)
  +qb = Nat.div(b, 1n+ap)
  %hv_eq_mul_of_mod_zero(a, ap, ha) : {Nat.mod(Nat.add(_, b), 1n+ap) == 0n : Nat}
  %hv_eq_mul_of_mod_zero(b, ap, hb) : {Nat.mod(Nat.add(Nat.mul(qa, 1n+ap), _), 1n+ap) == 0n : Nat}
  %L.nat_mul_add_dist_r(qa, qb, 1n+ap) : {Nat.mod(_, 1n+ap) == 0n : Nat}
  L.nat_mod_mul(Nat.add(qa, qb), ap)

def hv_is_eq_zero_of_eq(+x: Nat, hx: {x == 0n : Nat}) -> {Nat.is_eq(x, 0n) == True{} : Bool}:
  %Equal.sym(Nat, x, 0n, hx) : {Nat.is_eq(_, 0n) == True{} : Bool}
  {==}

def hv_align_up_le_add(+x: Nat, +a: Nat) -> {Nat.is_le(Nat.add(x, Bool.pick(Nat, Nat.is_eq(Nat.mod(x, a), 0n), 0n, Nat.sub(a, Nat.mod(x, a)))), Nat.add(x, a)) == True{} : Bool}:
  L.nat_add_le_mono(x, x, Bool.pick(Nat, Nat.is_eq(Nat.mod(x, a), 0n), 0n, Nat.sub(a, Nat.mod(x, a))), a, L.nat_le_refl(x), hv_pad_le_align(Nat.is_eq(Nat.mod(x, a), 0n), a, Nat.mod(x, a)))

def hv_cong_add_l(+k: Nat, +x: Nat, +y: Nat, e: {x == y : Nat}) -> {Nat.add(k, x) == Nat.add(k, y) : Nat}:
  %e : {Nat.add(k, x) == Nat.add(k, _) : Nat}
  {==}

def hv_cong_add_r(+k: Nat, +x: Nat, +y: Nat, e: {x == y : Nat}) -> {Nat.add(x, k) == Nat.add(y, k) : Nat}:
  %e : {Nat.add(x, k) == Nat.add(_, k) : Nat}
  {==}

def hv_add_pair_le(
  +a1: Nat,
  +a2: Nat,
  +b1: Nat,
  +b2: Nat,
  +c1: Nat,
  +c2: Nat,
  h1: {Nat.is_le(a1, Nat.add(b1, c1)) == True{} : Bool},
  h2: {Nat.is_le(a2, Nat.add(b2, c2)) == True{} : Bool}
) -> {Nat.is_le(Nat.add(a1, a2), Nat.add(Nat.add(b1, b2), Nat.add(c1, c2))) == True{} : Bool}:
  +hsum = L.nat_add_le_mono(a1, Nat.add(b1, c1), a2, Nat.add(b2, c2), h1, h2)
  +e1 = Equal.trans(
    Nat,
    Nat.add(Nat.add(b1, c1), Nat.add(b2, c2)),
    Nat.add(b1, Nat.add(c1, Nat.add(b2, c2))),
    Nat.add(b1, Nat.add(Nat.add(b2, c1), c2)),
    L.nat_add_assoc(b1, c1, Nat.add(b2, c2)),
    Equal.trans(
      Nat,
      Nat.add(b1, Nat.add(c1, Nat.add(b2, c2))),
      Nat.add(b1, Nat.add(Nat.add(c1, b2), c2)),
      Nat.add(b1, Nat.add(Nat.add(b2, c1), c2)),
      hv_cong_add_l(b1, Nat.add(c1, Nat.add(b2, c2)), Nat.add(Nat.add(c1, b2), c2), Equal.sym(Nat, Nat.add(Nat.add(c1, b2), c2), Nat.add(c1, Nat.add(b2, c2)), L.nat_add_assoc(c1, b2, c2))),
      hv_cong_add_l(b1, Nat.add(Nat.add(c1, b2), c2), Nat.add(Nat.add(b2, c1), c2), hv_cong_add_r(c2, Nat.add(c1, b2), Nat.add(b2, c1), L.nat_add_comm(c1, b2)))
    )
  )
  +e2 = Equal.trans(
    Nat,
    Nat.add(b1, Nat.add(Nat.add(b2, c1), c2)),
    Nat.add(b1, Nat.add(b2, Nat.add(c1, c2))),
    Nat.add(Nat.add(b1, b2), Nat.add(c1, c2)),
    hv_cong_add_l(b1, Nat.add(Nat.add(b2, c1), c2), Nat.add(b2, Nat.add(c1, c2)), L.nat_add_assoc(b2, c1, c2)),
    Equal.sym(Nat, Nat.add(Nat.add(b1, b2), Nat.add(c1, c2)), Nat.add(b1, Nat.add(b2, Nat.add(c1, c2))), L.nat_add_assoc(b1, b2, Nat.add(c1, c2)))
  )
  L.nat_le_subst_r(Nat.add(a1, a2), Nat.add(Nat.add(b1, c1), Nat.add(b2, c2)), Nat.add(Nat.add(b1, b2), Nat.add(c1, c2)), Equal.trans(Nat, Nat.add(Nat.add(b1, c1), Nat.add(b2, c2)), Nat.add(b1, Nat.add(Nat.add(b2, c1), c2)), Nat.add(Nat.add(b1, b2), Nat.add(c1, c2)), e1, e2), hsum)

def vis_host_work_covers_linear_raw(+n: Nat, +pb: Nat, +fb: Nat, +eb: Nat, +pa: Nat) -> {Nat.is_le(Nat.add(Nat.mul(n, pb), Nat.add(fb, eb)), vis_host_work_bytes(n, pb, fb, eb, pa)) == True{} : Bool}:
  +slab = Nat.add(Nat.mul(n, pb), fb)
  +rem = Nat.mod(slab, pa)
  +pad = Bool.pick(Nat, Nat.is_eq(rem, 0n), 0n, Nat.sub(pa, rem))
  %L.nat_add_assoc(Nat.mul(n, pb), fb, eb) : {Nat.is_le(_, Nat.add(Nat.add(slab, pad), eb)) == True{} : Bool}
  L.nat_add_le_mono(slab, Nat.add(slab, pad), eb, eb, L.nat_add_le_r(slab, pad), L.nat_le_refl(eb))

def hv_admit_imp_le(
  +mapped: Nat,
  +ts: Nat,
  +eb: Nat,
  +cfg: Nat,
  +avail: Nat,
  +res: Nat,
  h_ad: {vis_host_admit(vis_host_work_bytes(1n, mapped, ts, eb, 0n), cfg, avail, res) == True{} : Bool}
) -> {Nat.is_le(Nat.add(mapped, Nat.add(ts, eb)), vis_host_budget(cfg, avail, res)) == True{} : Bool}:
  +bud = vis_host_budget(cfg, avail, res)
  +h_m_le_mul = L.nat_le_subst_r(mapped, mapped, Nat.mul(1n, mapped), Equal.sym(Nat, Nat.mul(1n, mapped), mapped, L.nat_add_zero_r(mapped)), L.nat_le_refl(mapped))
  +h_sum_le = L.nat_add_le_mono(mapped, Nat.mul(1n, mapped), Nat.add(ts, eb), Nat.add(ts, eb), h_m_le_mul, L.nat_le_refl(Nat.add(ts, eb)))
  +h_sum_le_need = L.nat_le_trans(Nat.add(mapped, Nat.add(ts, eb)), Nat.add(Nat.mul(1n, mapped), Nat.add(ts, eb)), vis_host_work_bytes(1n, mapped, ts, eb, 0n), h_sum_le, vis_host_work_covers_linear_raw(1n, mapped, ts, eb, 0n))
  L.nat_le_trans(Nat.add(mapped, Nat.add(ts, eb)), vis_host_work_bytes(1n, mapped, ts, eb, 0n), bud, h_sum_le_need, h_ad)

def hv_admit_imp_or(
  +mapped: Nat,
  +ts: Nat,
  +eb: Nat,
  +cfg: Nat,
  +avail: Nat,
  +res: Nat,
  b: Bool,
  eb_eq: {b == vis_host_admit(vis_host_work_bytes(1n, mapped, ts, eb, 0n), cfg, avail, res) : Bool}
) -> {Bool.or(Bool.not(b), Nat.is_le(Nat.add(mapped, Nat.add(ts, eb)), vis_host_budget(cfg, avail, res))) == True{} : Bool}:
  match b:
    case False{}:
      {==}
    case True{}:
      hv_admit_imp_le(mapped, ts, eb, cfg, avail, res, Equal.sym(Bool, True{}, vis_host_admit(vis_host_work_bytes(1n, mapped, ts, eb, 0n), cfg, avail, res), eb_eq))

# ============================================================================
# 7. Laws and proofs for the verified host slab layout
# ============================================================================

# promise: the shared host strip buffer covers every MLP strip element (min(n, strip_p) * intermediate).
# harm: under-sizing the strip for MLP activations would panic or corrupt adjacent slab partitions.
# catches: dropping intermediate from vis_host_strip_elems
law vis_host_strip_covers_mlp:
  for +n: Nat
  for +mt_n: Nat
  for +h: Nat
  for +inter: Nat
  for +pr: Nat
  for +mw: Nat
  for +sp: Nat
  for +mt: Nat
  {Nat.is_le(Nat.mul(Nat.min(n, sp), inter), vis_host_strip_elems(n, mt_n, h, inter, pr, mw, sp, mt)) == True{} : Bool}

def vis_host_strip_covers_mlp(n, mt_n, h, inter, pr, mw, sp, mt):
  +ps = Nat.min(n, sp)
  +w1 = Nat.max(inter, Nat.mul(3n, h))
  +wp = Nat.max(w1, pr)
  +hw = L.nat_le_trans(inter, w1, wp, L.nat_max_ge_l(inter, Nat.mul(3n, h)), L.nat_max_ge_l(w1, pr))
  L.nat_le_trans(Nat.mul(ps, inter), Nat.mul(ps, wp), Nat.max(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)), L.nat_mul_le_mono_l(ps, inter, wp, hw), L.nat_max_ge_l(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)))

# promise: the shared host strip buffer covers every fused QKV strip element (min(n, strip_p) * 3 * hidden).
# harm: under-sizing the strip for QKV projections would panic or overwrite neighboring slab buffers.
# catches: dropping 3 * h from vis_host_strip_elems
law vis_host_strip_covers_qkv:
  for +n: Nat
  for +mt_n: Nat
  for +h: Nat
  for +inter: Nat
  for +pr: Nat
  for +mw: Nat
  for +sp: Nat
  for +mt: Nat
  {Nat.is_le(Nat.mul(Nat.min(n, sp), Nat.mul(3n, h)), vis_host_strip_elems(n, mt_n, h, inter, pr, mw, sp, mt)) == True{} : Bool}

def vis_host_strip_covers_qkv(n, mt_n, h, inter, pr, mw, sp, mt):
  +ps = Nat.min(n, sp)
  +w1 = Nat.max(inter, Nat.mul(3n, h))
  +wp = Nat.max(w1, pr)
  +hw = L.nat_le_trans(Nat.mul(3n, h), w1, wp, L.nat_max_ge_r(inter, Nat.mul(3n, h)), L.nat_max_ge_l(w1, pr))
  L.nat_le_trans(Nat.mul(ps, Nat.mul(3n, h)), Nat.mul(ps, wp), Nat.max(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)), L.nat_mul_le_mono_l(ps, Nat.mul(3n, h), wp, hw), L.nat_max_ge_l(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)))

# promise: the shared host strip buffer covers every patch-embedding input strip element (min(n, strip_p) * patch_row).
# harm: omitting patch_row from the strip calculation would under-size the slab on wide-patch models.
# catches: dropping patch_row from vis_host_strip_elems
law vis_host_strip_covers_patch:
  for +n: Nat
  for +mt_n: Nat
  for +h: Nat
  for +inter: Nat
  for +pr: Nat
  for +mw: Nat
  for +sp: Nat
  for +mt: Nat
  {Nat.is_le(Nat.mul(Nat.min(n, sp), pr), vis_host_strip_elems(n, mt_n, h, inter, pr, mw, sp, mt)) == True{} : Bool}

def vis_host_strip_covers_patch(n, mt_n, h, inter, pr, mw, sp, mt):
  +ps = Nat.min(n, sp)
  +w1 = Nat.max(inter, Nat.mul(3n, h))
  +wp = Nat.max(w1, pr)
  L.nat_le_trans(Nat.mul(ps, pr), Nat.mul(ps, wp), Nat.max(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)), L.nat_mul_le_mono_l(ps, pr, wp, L.nat_max_ge_r(w1, pr)), L.nat_max_ge_l(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw)))

# promise: the shared host strip buffer covers every 2x2 merger strip element (min(m_tok, merge_t) * merged_width).
# harm: under-sizing the strip for merger hidden states would fail slicing during the final projection.
# catches: dropping merge strip term from vis_host_strip_elems
law vis_host_strip_covers_merge:
  for +n: Nat
  for +mt_n: Nat
  for +h: Nat
  for +inter: Nat
  for +pr: Nat
  for +mw: Nat
  for +sp: Nat
  for +mt: Nat
  {Nat.is_le(Nat.mul(Nat.min(mt_n, mt), mw), vis_host_strip_elems(n, mt_n, h, inter, pr, mw, sp, mt)) == True{} : Bool}

def vis_host_strip_covers_merge(n, mt_n, h, inter, pr, mw, sp, mt):
  +ps = Nat.min(n, sp)
  +wp = Nat.max(Nat.max(inter, Nat.mul(3n, h)), pr)
  L.nat_max_ge_r(Nat.mul(ps, wp), Nat.mul(Nat.min(mt_n, mt), mw))

# promise: the shared host strip buffer stays O(1) in image patch count n and token count m_tok, bounded by the strip-cap extents.
# harm: letting the strip buffer grow with full n or m_tok would defeat strip chunking and inflate host RAM on large images.
# catches: using n instead of Nat.min(n, strip_p) in vis_host_strip_elems
law vis_host_strip_bounded:
  for +n: Nat
  for +mt_n: Nat
  for +h: Nat
  for +inter: Nat
  for +pr: Nat
  for +mw: Nat
  for +sp: Nat
  for +mt: Nat
  {Nat.is_le(vis_host_strip_elems(n, mt_n, h, inter, pr, mw, sp, mt), Nat.max(Nat.mul(sp, Nat.max(Nat.max(inter, Nat.mul(3n, h)), pr)), Nat.mul(mt, mw))) == True{} : Bool}

def vis_host_strip_bounded(n, mt_n, h, inter, pr, mw, sp, mt):
  +wp = Nat.max(Nat.max(inter, Nat.mul(3n, h)), pr)
  +cap = Nat.max(Nat.mul(sp, wp), Nat.mul(mt, mw))
  +hl = L.nat_le_trans(Nat.mul(Nat.min(n, sp), wp), Nat.mul(sp, wp), cap, L.nat_mul_le_mono_r(Nat.min(n, sp), sp, wp, L.nat_min_le_r(n, sp)), L.nat_max_ge_l(Nat.mul(sp, wp), Nat.mul(mt, mw)))
  +hr = L.nat_le_trans(Nat.mul(Nat.min(mt_n, mt), mw), Nat.mul(mt, mw), cap, L.nat_mul_le_mono_r(Nat.min(mt_n, mt), mt, mw, L.nat_min_le_r(mt_n, mt)), L.nat_max_ge_r(Nat.mul(sp, wp), Nat.mul(mt, mw)))
  G.g_nat_max_le(Nat.mul(Nat.min(n, sp), wp), Nat.mul(Nat.min(mt_n, mt), mw), cap, hl, hr)

# promise: every partition size in the verified host slab covers its requested tensor byte extent.
# harm: shrinking any partition below its tensor byte extent would truncate activations or panic during slicing.
# catches: subtracting alignment remainder instead of adding padding in vis_host_slab_layout
law vis_host_slab_covers_extents:
  for +nh: Nat
  for +rp: Nat
  for +st: Nat
  for +mg: Nat
  for +al: Nat
  for +pa: Nat
  {vis_host_slab_covers(vis_host_slab_layout(nh, rp, st, mg, al, pa), nh, rp, st, mg) == True{} : Bool}

def vis_host_slab_covers_extents(nh, rp, st, mg, al, pa):
  +p_nh = Bool.pick(Nat, Nat.is_eq(Nat.mod(nh, al), 0n), 0n, Nat.sub(al, Nat.mod(nh, al)))
  +p_rp = Bool.pick(Nat, Nat.is_eq(Nat.mod(rp, al), 0n), 0n, Nat.sub(al, Nat.mod(rp, al)))
  +p_st = Bool.pick(Nat, Nat.is_eq(Nat.mod(st, al), 0n), 0n, Nat.sub(al, Nat.mod(st, al)))
  +p_mg = Bool.pick(Nat, Nat.is_eq(Nat.mod(mg, al), 0n), 0n, Nat.sub(al, Nat.mod(mg, al)))
  +b1 = Nat.is_le(nh, Nat.add(nh, p_nh))
  +b2 = Nat.is_le(rp, Nat.add(rp, p_rp))
  +b3 = Nat.is_le(st, Nat.add(st, p_st))
  +b4 = Nat.is_le(mg, Nat.add(mg, p_mg))
  +h34 = G.g_bool_and_tt(b3, b4, L.nat_add_le_r(st, p_st), L.nat_add_le_r(mg, p_mg))
  +h234 = G.g_bool_and_tt(b2, Bool.and(b3, b4), L.nat_add_le_r(rp, p_rp), h34)
  G.g_bool_and_tt(b1, Bool.and(b2, Bool.and(b3, b4)), L.nat_add_le_r(nh, p_nh), h234)

# promise: all nine host slab partitions are pairwise disjoint in order, fit within raw_bytes, and raw_bytes fits within mapped_bytes.
# harm: overlapping partitions or out-of-bounds offsets would alias mutable slices and corrupt vision embeddings or panic.
# catches: reusing the same offset for two partitions in vis_host_slab_layout
law vis_host_slab_disjoint_in_bounds:
  for +nh: Nat
  for +rp: Nat
  for +st: Nat
  for +mg: Nat
  for +al: Nat
  for +pa: Nat
  {vis_host_slab_disjoint(vis_host_slab_layout(nh, rp, st, mg, al, pa)) == True{} : Bool}

def vis_host_slab_disjoint_in_bounds(nh, rp, st, mg, al, pa):
  +snh = Nat.add(nh, Bool.pick(Nat, Nat.is_eq(Nat.mod(nh, al), 0n), 0n, Nat.sub(al, Nat.mod(nh, al))))
  +srp = Nat.add(rp, Bool.pick(Nat, Nat.is_eq(Nat.mod(rp, al), 0n), 0n, Nat.sub(al, Nat.mod(rp, al))))
  +sst = Nat.add(st, Bool.pick(Nat, Nat.is_eq(Nat.mod(st, al), 0n), 0n, Nat.sub(al, Nat.mod(st, al))))
  +smg = Nat.add(mg, Bool.pick(Nat, Nat.is_eq(Nat.mod(mg, al), 0n), 0n, Nat.sub(al, Nat.mod(mg, al))))
  +on = snh
  +oq = Nat.add(on, snh)
  +ok = Nat.add(oq, snh)
  +ov = Nat.add(ok, snh)
  +oc = Nat.add(ov, snh)
  +os = Nat.add(oc, srp)
  +ost = Nat.add(os, srp)
  +omg = Nat.add(ost, sst)
  +raw = Nat.add(omg, smg)
  +mpad = Bool.pick(Nat, Nat.is_eq(Nat.mod(raw, pa), 0n), 0n, Nat.sub(pa, Nat.mod(raw, pa)))
  +b1 = Bool.and(Nat.is_le(0n, on), Nat.is_le(snh, Nat.sub(on, 0n)))
  +b2 = Bool.and(Nat.is_le(on, oq), Nat.is_le(snh, Nat.sub(oq, on)))
  +b3 = Bool.and(Nat.is_le(oq, ok), Nat.is_le(snh, Nat.sub(ok, oq)))
  +b4 = Bool.and(Nat.is_le(ok, ov), Nat.is_le(snh, Nat.sub(ov, ok)))
  +b5 = Bool.and(Nat.is_le(ov, oc), Nat.is_le(snh, Nat.sub(oc, ov)))
  +b6 = Bool.and(Nat.is_le(oc, os), Nat.is_le(srp, Nat.sub(os, oc)))
  +b7 = Bool.and(Nat.is_le(os, ost), Nat.is_le(srp, Nat.sub(ost, os)))
  +b8 = Bool.and(Nat.is_le(ost, omg), Nat.is_le(sst, Nat.sub(omg, ost)))
  +b9 = Bool.and(Nat.is_le(omg, raw), Nat.is_le(smg, Nat.sub(raw, omg)))
  +b10 = Nat.is_le(raw, Nat.add(raw, mpad))
  +c9 = Bool.and(b9, b10)
  +c8 = Bool.and(b8, c9)
  +c7 = Bool.and(b7, c8)
  +c6 = Bool.and(b6, c7)
  +c5 = Bool.and(b5, c6)
  +c4 = Bool.and(b4, c5)
  +c3 = Bool.and(b3, c4)
  +c2 = Bool.and(b2, c3)
  +h9 = G.g_bool_and_tt(b9, b10, hv_span_ok(omg, smg), L.nat_add_le_r(raw, mpad))
  +h8 = G.g_bool_and_tt(b8, c9, hv_span_ok(ost, sst), h9)
  +h7 = G.g_bool_and_tt(b7, c8, hv_span_ok(os, srp), h8)
  +h6 = G.g_bool_and_tt(b6, c7, hv_span_ok(oc, srp), h7)
  +h5 = G.g_bool_and_tt(b5, c6, hv_span_ok(ov, snh), h6)
  +h4 = G.g_bool_and_tt(b4, c5, hv_span_ok(ok, snh), h5)
  +h3 = G.g_bool_and_tt(b3, c4, hv_span_ok(oq, snh), h4)
  +h2 = G.g_bool_and_tt(b2, c3, hv_span_ok(on, snh), h3)
  G.g_bool_and_tt(b1, c2, hv_span_zero(snh), h2)

# promise: for positive alignment and page alignment, every host slab offset and partition size is aligned to align and mapped_bytes is aligned to page_align.
# harm: unaligned partition offsets would break f32/SIMD pointer alignment assumptions and unaligned mapped_bytes would mismatch huge-page mapping.
# catches: omitting align rounding on partition sizes or page_align rounding on mapped_bytes in vis_host_slab_layout
law vis_host_slab_aligned:
  for +nh: Nat
  for +rp: Nat
  for +st: Nat
  for +mg: Nat
  for +ap: Nat
  for +pp: Nat
  {vis_host_slab_aligned_ok(vis_host_slab_layout(nh, rp, st, mg, 1n+ap, 1n+pp), 1n+ap, 1n+pp) == True{} : Bool}

def vis_host_slab_aligned(nh, rp, st, mg, ap, pp):
  +al = Nat.add(1n, ap)
  +pa = Nat.add(1n, pp)
  +snh = Nat.add(nh, Bool.pick(Nat, Nat.is_eq(Nat.mod(nh, al), 0n), 0n, Nat.sub(al, Nat.mod(nh, al))))
  +srp = Nat.add(rp, Bool.pick(Nat, Nat.is_eq(Nat.mod(rp, al), 0n), 0n, Nat.sub(al, Nat.mod(rp, al))))
  +sst = Nat.add(st, Bool.pick(Nat, Nat.is_eq(Nat.mod(st, al), 0n), 0n, Nat.sub(al, Nat.mod(st, al))))
  +smg = Nat.add(mg, Bool.pick(Nat, Nat.is_eq(Nat.mod(mg, al), 0n), 0n, Nat.sub(al, Nat.mod(mg, al))))
  +m_snh = hv_align_up_mod_zero(nh, ap)
  +m_srp = hv_align_up_mod_zero(rp, ap)
  +m_sst = hv_align_up_mod_zero(st, ap)
  +m_smg = hv_align_up_mod_zero(mg, ap)
  +on = snh
  +oq = Nat.add(on, snh)
  +ok = Nat.add(oq, snh)
  +ov = Nat.add(ok, snh)
  +oc = Nat.add(ov, snh)
  +os = Nat.add(oc, srp)
  +ost = Nat.add(os, srp)
  +omg = Nat.add(ost, sst)
  +raw = Nat.add(omg, smg)
  +m_oq = hv_mod_add_zero(on, snh, ap, m_snh, m_snh)
  +m_ok = hv_mod_add_zero(oq, snh, ap, m_oq, m_snh)
  +m_ov = hv_mod_add_zero(ok, snh, ap, m_ok, m_snh)
  +m_oc = hv_mod_add_zero(ov, snh, ap, m_ov, m_snh)
  +m_os = hv_mod_add_zero(oc, srp, ap, m_oc, m_srp)
  +m_ost = hv_mod_add_zero(os, srp, ap, m_os, m_srp)
  +m_omg = hv_mod_add_zero(ost, sst, ap, m_ost, m_sst)
  +mapped = Nat.add(raw, Bool.pick(Nat, Nat.is_eq(Nat.mod(raw, pa), 0n), 0n, Nat.sub(pa, Nat.mod(raw, pa))))
  +m_map = hv_align_up_mod_zero(raw, pp)
  +b1 = Nat.is_eq(Nat.mod(0n, al), 0n)
  +b2 = Nat.is_eq(Nat.mod(on, al), 0n)
  +b3 = Nat.is_eq(Nat.mod(oq, al), 0n)
  +b4 = Nat.is_eq(Nat.mod(ok, al), 0n)
  +b5 = Nat.is_eq(Nat.mod(ov, al), 0n)
  +b6 = Nat.is_eq(Nat.mod(oc, al), 0n)
  +b7 = Nat.is_eq(Nat.mod(os, al), 0n)
  +b8 = Nat.is_eq(Nat.mod(ost, al), 0n)
  +b9 = Nat.is_eq(Nat.mod(omg, al), 0n)
  +b10 = Nat.is_eq(Nat.mod(snh, al), 0n)
  +b11 = Nat.is_eq(Nat.mod(srp, al), 0n)
  +b12 = Nat.is_eq(Nat.mod(sst, al), 0n)
  +b13 = Nat.is_eq(Nat.mod(smg, al), 0n)
  +b14 = Nat.is_eq(Nat.mod(mapped, pa), 0n)
  +c13 = Bool.and(b13, b14)
  +c12 = Bool.and(b12, c13)
  +c11 = Bool.and(b11, c12)
  +c10 = Bool.and(b10, c11)
  +c9 = Bool.and(b9, c10)
  +c8 = Bool.and(b8, c9)
  +c7 = Bool.and(b7, c8)
  +c6 = Bool.and(b6, c7)
  +c5 = Bool.and(b5, c6)
  +c4 = Bool.and(b4, c5)
  +c3 = Bool.and(b3, c4)
  +c2 = Bool.and(b2, c3)
  +h13 = G.g_bool_and_tt(b13, b14, hv_is_eq_zero_of_eq(Nat.mod(smg, al), m_smg), hv_is_eq_zero_of_eq(Nat.mod(mapped, pa), m_map))
  +h12 = G.g_bool_and_tt(b12, c13, hv_is_eq_zero_of_eq(Nat.mod(sst, al), m_sst), h13)
  +h11 = G.g_bool_and_tt(b11, c12, hv_is_eq_zero_of_eq(Nat.mod(srp, al), m_srp), h12)
  +h10 = G.g_bool_and_tt(b10, c11, hv_is_eq_zero_of_eq(Nat.mod(snh, al), m_snh), h11)
  +h9 = G.g_bool_and_tt(b9, c10, hv_is_eq_zero_of_eq(Nat.mod(omg, al), m_omg), h10)
  +h8 = G.g_bool_and_tt(b8, c9, hv_is_eq_zero_of_eq(Nat.mod(ost, al), m_ost), h9)
  +h7 = G.g_bool_and_tt(b7, c8, hv_is_eq_zero_of_eq(Nat.mod(os, al), m_os), h8)
  +h6 = G.g_bool_and_tt(b6, c7, hv_is_eq_zero_of_eq(Nat.mod(oc, al), m_oc), h7)
  +h5 = G.g_bool_and_tt(b5, c6, hv_is_eq_zero_of_eq(Nat.mod(ov, al), m_ov), h6)
  +h4 = G.g_bool_and_tt(b4, c5, hv_is_eq_zero_of_eq(Nat.mod(ok, al), m_ok), h5)
  +h3 = G.g_bool_and_tt(b3, c4, hv_is_eq_zero_of_eq(Nat.mod(oq, al), m_oq), h4)
  +h2 = G.g_bool_and_tt(b2, c3, hv_is_eq_zero_of_eq(Nat.mod(on, al), m_snh), h3)
  G.g_bool_and_tt(b1, c2, {==}, h2)

# promise: the page-aligned host slab size never exceeds the sum of the nine raw tensor extents plus nine partition alignment quanta and one page quantum.
# harm: unbounded or quadratic slab inflation would reject valid large images that fit with tiled attention and strip chunking.
# catches: extra nh * nh term added to mapped_bytes in vis_host_slab_layout
law vis_host_slab_overhead_bounded:
  for +nh: Nat
  for +rp: Nat
  for +st: Nat
  for +mg: Nat
  for +al: Nat
  for +pa: Nat
  {Nat.is_le(
    vis_host_slab_mapped(vis_host_slab_layout(nh, rp, st, mg, al, pa)),
    Nat.add(
      Nat.add(
        Nat.add(
          Nat.add(
            Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp),
            rp
          ),
          st
        ),
        mg
      ),
      Nat.add(
        Nat.add(
          Nat.add(
            Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al),
            al
          ),
          al
        ),
        Nat.add(al, pa)
      )
    )
  ) == True{} : Bool}

def vis_host_slab_overhead_bounded(nh, rp, st, mg, al, pa):
  +snh = Nat.add(nh, Bool.pick(Nat, Nat.is_eq(Nat.mod(nh, al), 0n), 0n, Nat.sub(al, Nat.mod(nh, al))))
  +srp = Nat.add(rp, Bool.pick(Nat, Nat.is_eq(Nat.mod(rp, al), 0n), 0n, Nat.sub(al, Nat.mod(rp, al))))
  +sst = Nat.add(st, Bool.pick(Nat, Nat.is_eq(Nat.mod(st, al), 0n), 0n, Nat.sub(al, Nat.mod(st, al))))
  +smg = Nat.add(mg, Bool.pick(Nat, Nat.is_eq(Nat.mod(mg, al), 0n), 0n, Nat.sub(al, Nat.mod(mg, al))))
  +h_nh = hv_align_up_le_add(nh, al)
  +h_rp = hv_align_up_le_add(rp, al)
  +h_st = hv_align_up_le_add(st, al)
  +h_mg = hv_align_up_le_add(mg, al)
  +h2 = hv_add_pair_le(snh, snh, nh, nh, al, al, h_nh, h_nh)
  +h3 = hv_add_pair_le(Nat.add(snh, snh), snh, Nat.add(nh, nh), nh, Nat.add(al, al), al, h2, h_nh)
  +h4 = hv_add_pair_le(Nat.add(Nat.add(snh, snh), snh), snh, Nat.add(Nat.add(nh, nh), nh), nh, Nat.add(Nat.add(al, al), al), al, h3, h_nh)
  +h5 = hv_add_pair_le(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh, Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh, Nat.add(Nat.add(Nat.add(al, al), al), al), al, h4, h_nh)
  +h6 = hv_add_pair_le(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp, Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp, Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al, h5, h_rp)
  +h7 = hv_add_pair_le(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al), al, h6, h_rp)
  +h8 = hv_add_pair_le(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), sst, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al), al), al, h7, h_st)
  +h9 = hv_add_pair_le(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), sst), smg, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st), mg, Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al), al), al), al, h8, h_mg)
  +raw = Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), sst), smg)
  +h_map = hv_align_up_le_add(raw, pa)
  +sum_raw = Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st), mg)
  +al8 = Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(al, al), al), al), al), al), al), al)
  +h_raw_pa = L.nat_add_le_mono(raw, Nat.add(sum_raw, Nat.add(al8, al)), pa, pa, h9, L.nat_le_refl(pa))
  +e_assoc = Equal.trans(
    Nat,
    Nat.add(Nat.add(sum_raw, Nat.add(al8, al)), pa),
    Nat.add(sum_raw, Nat.add(Nat.add(al8, al), pa)),
    Nat.add(sum_raw, Nat.add(al8, Nat.add(al, pa))),
    L.nat_add_assoc(sum_raw, Nat.add(al8, al), pa),
    hv_cong_add_l(sum_raw, Nat.add(Nat.add(al8, al), pa), Nat.add(al8, Nat.add(al, pa)), L.nat_add_assoc(al8, al, pa))
  )
  L.nat_le_trans(
    Nat.add(raw, Bool.pick(Nat, Nat.is_eq(Nat.mod(raw, pa), 0n), 0n, Nat.sub(pa, Nat.mod(raw, pa)))),
    Nat.add(raw, pa),
    Nat.add(sum_raw, Nat.add(al8, Nat.add(al, pa))),
    h_map,
    L.nat_le_subst_r(Nat.add(raw, pa), Nat.add(Nat.add(sum_raw, Nat.add(al8, al)), pa), Nat.add(sum_raw, Nat.add(al8, Nat.add(al, pa))), e_assoc, h_raw_pa)
  )

# promise: vis_host_slab_mapped returns the slab's mapped_bytes field, and for positive page alignment the mapped slab covers the nine raw tensor extents, is page-aligned, and whenever admission accepts the combined work total the mapped slab plus thread scratch and output embeddings fit within the effective host budget.
# harm: misprojecting mapped_bytes, dropping page rounding, or decoupling admission from the mapped slab plus allowances would undersize the slab or exceed the host budget.
# catches: vis_host_slab_mapped returning raw_bytes or 0n, vis_host_slab_layout omitting page alignment, or vis_host_admit returning True unconditionally
law vis_host_slab_admitted_fits_budget:
  for +f0: Nat
  for +f1: Nat
  for +f2: Nat
  for +f3: Nat
  for +nh: Nat
  for +rp: Nat
  for +st: Nat
  for +mg: Nat
  for +al: Nat
  for +pp: Nat
  for +ts: Nat
  for +eb: Nat
  for +cfg: Nat
  for +avail: Nat
  for +res: Nat
  {Bool.and(
    Nat.is_eq(vis_host_slab_mapped(VisHostSlab{f0, f1, f2, f3, ts, eb, cfg, avail, res, al, rp, st, mg, pp, nh}), nh),
    Bool.and(
      Nat.is_le(
        Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st), mg),
        vis_host_slab_mapped(vis_host_slab_layout(nh, rp, st, mg, al, 1n+pp))
      ),
      Bool.and(
        Nat.is_eq(Nat.mod(vis_host_slab_mapped(vis_host_slab_layout(nh, rp, st, mg, al, 1n+pp)), 1n+pp), 0n),
        Bool.or(
          Bool.not(vis_host_admit(vis_host_work_bytes(1n, vis_host_slab_mapped(vis_host_slab_layout(nh, rp, st, mg, al, 1n+pp)), ts, eb, 0n), cfg, avail, res)),
          Nat.is_le(Nat.add(vis_host_slab_mapped(vis_host_slab_layout(nh, rp, st, mg, al, 1n+pp)), Nat.add(ts, eb)), vis_host_budget(cfg, avail, res))
        )
      )
    )
  ) == True{} : Bool}

def vis_host_slab_admitted_fits_budget(f0, f1, f2, f3, nh, rp, st, mg, al, pp, ts, eb, cfg, avail, res):
  +pa = Nat.add(1n, pp)
  +pnh = Bool.pick(Nat, Nat.is_eq(Nat.mod(nh, al), 0n), 0n, Nat.sub(al, Nat.mod(nh, al)))
  +prp = Bool.pick(Nat, Nat.is_eq(Nat.mod(rp, al), 0n), 0n, Nat.sub(al, Nat.mod(rp, al)))
  +pst = Bool.pick(Nat, Nat.is_eq(Nat.mod(st, al), 0n), 0n, Nat.sub(al, Nat.mod(st, al)))
  +pmg = Bool.pick(Nat, Nat.is_eq(Nat.mod(mg, al), 0n), 0n, Nat.sub(al, Nat.mod(mg, al)))
  +snh = Nat.add(nh, pnh)
  +srp = Nat.add(rp, prp)
  +sst = Nat.add(st, pst)
  +smg = Nat.add(mg, pmg)
  +raw = Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), sst), smg)
  +mpad = Bool.pick(Nat, Nat.is_eq(Nat.mod(raw, pa), 0n), 0n, Nat.sub(pa, Nat.mod(raw, pa)))
  +mapped = Nat.add(raw, mpad)
  +sum_raw = Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st), mg)
  +lnh = L.nat_add_le_r(nh, pnh)
  +lrp = L.nat_add_le_r(rp, prp)
  +lst = L.nat_add_le_r(st, pst)
  +lmg = L.nat_add_le_r(mg, pmg)
  +l2 = L.nat_add_le_mono(nh, snh, nh, snh, lnh, lnh)
  +l3 = L.nat_add_le_mono(Nat.add(nh, nh), Nat.add(snh, snh), nh, snh, l2, lnh)
  +l4 = L.nat_add_le_mono(Nat.add(Nat.add(nh, nh), nh), Nat.add(Nat.add(snh, snh), snh), nh, snh, l3, lnh)
  +l5 = L.nat_add_le_mono(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), nh, snh, l4, lnh)
  +l6 = L.nat_add_le_mono(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), rp, srp, l5, lrp)
  +l7 = L.nat_add_le_mono(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), rp, srp, l6, lrp)
  +l8 = L.nat_add_le_mono(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), st, sst, l7, lst)
  +l9 = L.nat_add_le_mono(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(nh, nh), nh), nh), nh), rp), rp), st), Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(Nat.add(snh, snh), snh), snh), snh), srp), srp), sst), mg, smg, l8, lmg)
  +b0 = Nat.is_eq(nh, nh)
  +b1 = Nat.is_le(sum_raw, mapped)
  +b2 = Nat.is_eq(Nat.mod(mapped, pa), 0n)
  +b3 = Bool.or(Bool.not(vis_host_admit(vis_host_work_bytes(1n, mapped, ts, eb, 0n), cfg, avail, res)), Nat.is_le(Nat.add(mapped, Nat.add(ts, eb)), vis_host_budget(cfg, avail, res)))
  +h0 = G.g_nat_eq_refl(nh)
  +h1 = L.nat_le_trans(sum_raw, raw, mapped, l9, L.nat_add_le_r(raw, mpad))
  +h2 = hv_is_eq_zero_of_eq(Nat.mod(mapped, pa), hv_align_up_mod_zero(raw, pp))
  +h3 = hv_admit_imp_or(mapped, ts, eb, cfg, avail, res, vis_host_admit(vis_host_work_bytes(1n, mapped, ts, eb, 0n), cfg, avail, res), {==})
  G.g_bool_and_tt(b0, Bool.and(b1, Bool.and(b2, b3)), h0, G.g_bool_and_tt(b1, Bool.and(b2, b3), h1, G.g_bool_and_tt(b2, b3, h2, h3)))
