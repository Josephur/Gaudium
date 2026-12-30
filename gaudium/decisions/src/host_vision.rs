//! The vision tower on the host processor: placement, working memory and admission.

/// Where the vision tower runs:
///   VisCard: weights and activation buffers planned in HBM; tower runs on the HPU
///   VisHost: weights stay in host RAM, zero HBM planned for the tower; working memory
///            allocated per image encode and freed afterwards
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisDevice {
    VisCard,
    VisHost,
}

/// HBM bytes planned for a vision tower buffer of `planned` bytes under `dev`.
#[inline]
pub fn vis_hbm_bytes(dev: VisDevice, planned: u64) -> u64 {
    match dev {
        VisDevice::VisCard => planned,
        VisDevice::VisHost => 0_u64,
    }
}

/// Host working memory (bytes) required for one image encode of `n_patches` patches:
/// linear per-patch activations (`n_patches * per_patch_bytes`) plus fixed scratch
/// (`fixed_bytes`), rounded up to `page_align` for huge-page slab mapping, plus output
/// embeddings (`emb_bytes`).
/// Overflow-safe total def: emits `Option<u64>` in Rust (`None` on u64 overflow).
#[inline]
pub fn vis_host_work_bytes(n_patches: u64, per_patch_bytes: u64, fixed_bytes: u64, emb_bytes: u64, page_align: u64) -> Option<u64> {
    Some({
        let slab = ((n_patches).checked_mul(per_patch_bytes)?).checked_add(fixed_bytes)?;
        {
        let rem = { let __a = slab; let __b = page_align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let pad = if ((rem) == (0_u64)) { 0_u64 } else { (page_align).saturating_sub(rem) };
        ((slab).checked_add(pad)?).checked_add(emb_bytes)?
    }
    }
    })
}

/// Effective host-memory budget for one image encode: usable host memory (`host_avail - reserve`),
/// capped by a positive explicit `configured` budget (`0` means no explicit cap beyond usable memory).
#[inline]
pub fn vis_host_budget(configured: u64, host_avail: u64, reserve: u64) -> u64 {
    if ((configured) == (0_u64)) { (host_avail).saturating_sub(reserve) } else { (configured).min((host_avail).saturating_sub(reserve)) }
}

/// Whether an image encode needing `need` bytes of host working memory is admitted under
/// the effective host-memory budget.
#[inline]
pub fn vis_host_admit(need: u64, configured: u64, host_avail: u64, reserve: u64) -> bool {
    ((need) <= (vis_host_budget(configured, host_avail, reserve)))
}

/// Exact aligned working-memory slab layout for one host-CPU vision encode:
///   9 disjoint aligned partitions inside one anonymous mapping:
///     x, norm_x, q_h, k_h, v_h (each `sz_nh`),
///     cos, sin (each `sz_rope`),
///     strip (`sz_strip`), merge_out (`sz_merge`),
///   plus `raw_bytes` (end of last partition) and `mapped_bytes` (rounded up to `page_align`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisHostSlab {
    VisHostSlab(u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64),
}

/// Shared strip element count for patch-embed, QKV, MLP, and 2x2 merger strips (O(1) in n and m_tok).
/// Overflow-safe total def: emits `Option<u64>` in Rust.
#[inline]
pub fn vis_host_strip_elems(n: u64, m_tok: u64, h: u64, inter: u64, patch_row: u64, mw: u64, strip_p: u64, merge_t: u64) -> Option<u64> {
    Some({
        let ps = (n).min(strip_p);
        {
        let ts = (m_tok).min(merge_t);
        {
        let w_p = ((inter).max((3_u64).checked_mul(h)?)).max(patch_row);
        ((ps).checked_mul(w_p)?).max((ts).checked_mul(mw)?)
    }
    }
    })
}

/// Exact aligned sizes, disjoint offsets, raw total, and page-aligned mapped size for the
/// host-vision working slab. Consumed directly by both admission and slab slicing in Rust.
/// Overflow-safe total def: emits `Option<VisHostSlab>` in Rust.
#[inline]
pub fn vis_host_slab_layout(nh_bytes: u64, rope_bytes: u64, strip_bytes: u64, merge_out_bytes: u64, align: u64, page_align: u64) -> Option<VisHostSlab> {
    Some({
        let r_nh = { let __a = nh_bytes; let __b = align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let sz_nh = (nh_bytes).checked_add(if ((r_nh) == (0_u64)) { 0_u64 } else { (align).saturating_sub(r_nh) })?;
        {
        let r_rp = { let __a = rope_bytes; let __b = align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let sz_rope = (rope_bytes).checked_add(if ((r_rp) == (0_u64)) { 0_u64 } else { (align).saturating_sub(r_rp) })?;
        {
        let r_st = { let __a = strip_bytes; let __b = align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let sz_strip = (strip_bytes).checked_add(if ((r_st) == (0_u64)) { 0_u64 } else { (align).saturating_sub(r_st) })?;
        {
        let r_mg = { let __a = merge_out_bytes; let __b = align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let sz_merge = (merge_out_bytes).checked_add(if ((r_mg) == (0_u64)) { 0_u64 } else { (align).saturating_sub(r_mg) })?;
        {
        let off_norm = sz_nh;
        {
        let off_q = (off_norm.clone()).checked_add(sz_nh)?;
        {
        let off_k = (off_q).checked_add(sz_nh)?;
        {
        let off_v = (off_k).checked_add(sz_nh)?;
        {
        let off_cos = (off_v).checked_add(sz_nh)?;
        {
        let off_sin = (off_cos).checked_add(sz_rope)?;
        {
        let off_strip = (off_sin).checked_add(sz_rope)?;
        {
        let off_merge = (off_strip).checked_add(sz_strip)?;
        {
        let raw_bytes = (off_merge).checked_add(sz_merge)?;
        {
        let r_pg = { let __a = raw_bytes; let __b = page_align; if __b == 0_u64 { __a } else { __a % __b } };
        {
        let mapped_bytes = (raw_bytes).checked_add(if ((r_pg) == (0_u64)) { 0_u64 } else { (page_align).saturating_sub(r_pg) })?;
        VisHostSlab::VisHostSlab(0_u64, off_norm.clone(), off_q, off_k, off_v, off_cos, off_sin, off_strip, off_merge, sz_nh, sz_rope, sz_strip, sz_merge, raw_bytes, mapped_bytes)
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    }
    })
}

#[inline]
pub fn vis_host_slab_mapped(s: VisHostSlab) -> u64 {
    match s {
        VisHostSlab::VisHostSlab(_, _, _, _, _, _, _, _, _, _, _, _, _, _, mapped_bytes) => mapped_bytes,
    }
}

/// Specification predicates over a `VisHostSlab` (zero checked-growth ops).
#[inline]
pub fn vis_host_slab_covers(s: VisHostSlab, nh: u64, rp: u64, st: u64, mg: u64) -> bool {
    match s {
        VisHostSlab::VisHostSlab(_, _, _, _, _, _, _, _, _, sz_nh, sz_rope, sz_strip, sz_merge, _, _) => ((((nh) <= (sz_nh))) && (((((rp) <= (sz_rope))) && (((((st) <= (sz_strip))) && (((mg) <= (sz_merge)))))))),
    }
}

#[inline]
pub fn vis_host_slab_disjoint(s: VisHostSlab) -> bool {
    match s {
        VisHostSlab::VisHostSlab(ox, on, oq, ok, ov, oc, os, ost, omg, snh, srp, sst, smg, raw, mapped) => ((((((ox) <= (on))) && (((snh) <= ((on).saturating_sub(ox)))))) && (((((((on) <= (oq))) && (((snh) <= ((oq).saturating_sub(on)))))) && (((((((oq) <= (ok))) && (((snh) <= ((ok).saturating_sub(oq)))))) && (((((((ok) <= (ov))) && (((snh) <= ((ov).saturating_sub(ok)))))) && (((((((ov) <= (oc))) && (((snh) <= ((oc).saturating_sub(ov)))))) && (((((((oc) <= (os))) && (((srp) <= ((os).saturating_sub(oc)))))) && (((((((os) <= (ost))) && (((srp) <= ((ost).saturating_sub(os)))))) && (((((((ost) <= (omg))) && (((sst) <= ((omg).saturating_sub(ost)))))) && (((((((omg) <= (raw))) && (((smg) <= ((raw).saturating_sub(omg)))))) && (((raw) <= (mapped)))))))))))))))))))),
    }
}

#[inline]
pub fn vis_host_slab_aligned_ok(s: VisHostSlab, align: u64, page_align: u64) -> bool {
    match s {
        VisHostSlab::VisHostSlab(ox, on, oq, ok, ov, oc, os, ost, omg, snh, srp, sst, smg, _, mapped) => (((({ let __a = ox; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = on; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = oq; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = ok; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = ov; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = oc; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = os; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = ost; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = omg; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = snh; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = srp; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = sst; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((((({ let __a = smg; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && ((({ let __a = mapped; let __b = page_align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))))))))))))))))))))))))))),
    }
}
