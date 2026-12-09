//! Mixed-precision AutoRound sub-4-bit (2/3/4-bit) routed MoE expert support (`#295`).
//!
//! Reads Hugging Face AutoRound / GPTQ `quantization_config` (including per-layer, per-tensor,
//! and per-expert `extra_config` overrides), validates every bitwidth, group size, alignment,
//! GPTQ shape, and HBM budget through `gaudium/verified/moe_autoround.bend`, and repacks streamed
//! safetensors shards (`qweight`, `scales`, `qzeros`) into Gaudi 2 TPC 512-weight superblocks
//! expanded on-card by `kernels/tpc/moe_ar_expand_gaudi2.c`.
//!
//! Every routed expert stays resident on the card with zero per-token allocations:
//! - **Decode**: `gaudium_moe_pack_ids` + `gaudium_moe_ar_expand` -> `moe_bf16` (or with hot
//!   BF16 expert slots: `gaudium_moe_hot` + `gaudium_moe_ar_expandd` -> `moe_bf16`).
//! - **Prefill**: `build_expand_all_ar_graph` expands each AutoRound layer whole into the shared
//!   one-layer BF16 staging tensors (`MS_EW12`, `MS_EW3`) once per super-tile, then runs the
//!   standard `moe_bf16` prefill recipe.

use std::collections::BTreeMap;

use crate::fp8::f32_to_bf16_rne;
use crate::json::JsonValue;
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use crate::verified::{
    ar_acc_layer, ar_bf16_layer_bytes, ar_bits_ok, ar_cols_ok, ar_gptq_qweight_rows,
    ar_gptq_qzeros_cols, ar_gptq_shape_ok, ar_group_ok, ar_groups_per_row, ar_hot_slots,
    ar_layer_bytes, ar_layer_kind, ar_mat_bytes, ar_mat_codes_bytes, ar_mat_scales_bytes,
    ar_mat_zeros_bytes, ar_packed_row_bytes, ar_plan_fits, ar_plan_total, ar_promote_bits,
    ar_promote_group, ar_promote_ok, ar_rows_ok, mp_entries, mp_expert_bf16, mp_pass_ok,
    ArLayerKind,
};

/// Maximum matrix column count (`D0`) supported by `moe_ar_expand_gaudi2.c`.
pub const AR_MAX_D0: u64 = 4096;

/// Device tensor suffixes for AutoRound stacked routed-expert matrices:
/// `(bf16_key, codes_key, scales_key, zeros_key)`.
pub const AR_KEYS: [(&str, &str, &str, &str); 2] = [
    ("EW12", "AQ12", "AS12", "AZ12"),
    ("EW3", "AQ3", "AS3", "AZ3"),
];

/// Per-module / per-layer override entry inside `quantization_config.extra_config`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AutoRoundOverride {
    pub bits: Option<u64>,
    pub group_size: Option<u64>,
    pub sym: Option<bool>,
}

/// Checkpoint-level AutoRound / GPTQ quantization metadata parsed from `config.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AutoRoundConfig {
    pub quant_method: String,
    pub bits: u64,
    pub group_size: u64,
    pub sym: bool,
    /// Offset added to unpacked `qzeros` values (`1` for legacy AutoGPTQ where `qzeros` stores
    /// `zp - 1`; `0` for `gptq_v2` / `auto_round:gptqmodel` / `sym_zero`).
    pub zp_offset: u8,
    pub extra_config: BTreeMap<String, AutoRoundOverride>,
}

/// Resolved quantization parameters for one stacked expert matrix (`EW12` or `EW3`) of one layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ArMatSpec {
    pub bits: u64,
    pub group_size: u64,
    pub sym: bool,
}

/// Verified mixed-precision AutoRound plan across all trunk layers of a routed MoE model.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ArPlan {
    /// Per trunk layer `l`: `Some((ew12_spec, ew3_spec))` when layer `l`'s routed experts use
    /// AutoRound sub-4-bit/4-bit packing, or `None` when layer `l` stays BF16.
    pub layers: Vec<Option<(ArMatSpec, ArMatSpec)>>,
    /// Total HBM bytes of all routed expert tensors (AutoRound layers + any BF16 expert layers).
    pub packed_bytes: u64,
    /// One-layer BF16 prefill staging bytes (`MS_EW12` + `MS_EW3`).
    pub stage_bytes: u64,
    /// Hot BF16 expert slots kept per AutoRound layer (`0` when disabled).
    pub hot: u64,
    /// Widest decode pass row count covered by `hot` slots (`0` when `hot == 0`).
    pub hot_rows: u64,
}

impl AutoRoundConfig {
    /// Parses `quantization_config` from a Hugging Face `config.json` root object.
    /// Returns `Ok(None)` when the checkpoint is not AutoRound / GPTQ (e.g. BF16 or block-FP8).
    pub fn from_config_root(root: &JsonValue) -> Result<Option<Self>, String> {
        let Some(qc) = root.get("quantization_config") else {
            return Ok(None);
        };
        if qc.as_object().is_none() {
            return Ok(None);
        }
        let method = qc
            .get("quant_method")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(
            method.as_str(),
            "auto-round" | "autoround" | "auto_round" | "gptq"
        ) {
            return Ok(None);
        }
        let bits = qc.get("bits").and_then(JsonValue::as_u64).unwrap_or(4);
        let group_size = qc
            .get("group_size")
            .and_then(JsonValue::as_u64)
            .unwrap_or(128);
        let sym = qc.get("sym").and_then(JsonValue::as_bool).unwrap_or(true);
        let packing_format = qc
            .get("packing_format")
            .or_else(|| qc.get("checkpoint_format"))
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let explicit_zp_off = qc
            .get("zp_offset")
            .and_then(JsonValue::as_u64)
            .map(|v| v.min(1) as u8);
        let zp_offset = explicit_zp_off.unwrap_or_else(|| {
            if packing_format.contains("v2")
                || packing_format.contains("gptqmodel")
                || packing_format.contains("sym_zero")
                || packing_format.contains("gaudium")
            {
                0
            } else {
                1
            }
        });

        let mut extra_config = BTreeMap::new();
        if let Some(ec) = qc.get("extra_config").and_then(JsonValue::as_object) {
            for (k, v) in ec {
                if v.as_object().is_none() {
                    continue;
                }
                let ov = AutoRoundOverride {
                    bits: v.get("bits").and_then(JsonValue::as_u64),
                    group_size: v.get("group_size").and_then(JsonValue::as_u64),
                    sym: v.get("sym").and_then(JsonValue::as_bool),
                };
                extra_config.insert(k.clone(), ov);
            }
        }
        Ok(Some(Self {
            quant_method: method,
            bits,
            group_size,
            sym,
            zp_offset,
            extra_config,
        }))
    }

    /// Resolves `(bits, group_size, sym)` for a full module path (e.g.
    /// `"model.language_model.layers.12.mlp.experts.0.down_proj"`), choosing the longest matching
    /// key in `extra_config` (exact match or dot-delimited prefix match, with or without leading
    /// `text_prefix`).
    pub fn resolve_module(&self, full_name: &str, text_prefix: &str) -> (u64, u64, bool) {
        let stripped = full_name.strip_prefix(text_prefix).unwrap_or(full_name);
        let mut best_len = 0usize;
        let mut best: Option<&AutoRoundOverride> = None;
        for (pat, ov) in &self.extra_config {
            let p = pat.trim_end_matches('.');
            let matches_candidate = |cand: &str| {
                cand == p
                    || (cand.len() > p.len()
                        && cand.starts_with(p)
                        && cand.as_bytes()[p.len()] == b'.')
            };
            if (matches_candidate(full_name) || matches_candidate(stripped)) && p.len() >= best_len
            {
                best_len = p.len();
                best = Some(ov);
            }
        }
        let bits = best.and_then(|o| o.bits).unwrap_or(self.bits);
        let group_size = best.and_then(|o| o.group_size).unwrap_or(self.group_size);
        let sym = best.and_then(|o| o.sym).unwrap_or(self.sym);
        (bits, group_size, sym)
    }

    /// Resolves the AutoRound specification for trunk layer `l`'s stacked expert matrices
    /// `(EW12, EW3)`. Returns `Ok(None)` when layer `l`'s routed experts stay unquantized
    /// (`bits >= 8`, e.g. BF16/FP8), or `Err` when a sub-8-bit configuration violates verified
    /// bounds (`ar_bits_ok`, `ar_group_ok`, `ar_cols_ok`, `ar_rows_ok`).
    pub fn resolve_layer(
        &self,
        spec: &ModelSpec,
        layer: usize,
    ) -> Result<Option<(ArMatSpec, ArMatSpec)>, String> {
        let pfx = format!("{}layers.{layer}.mlp.experts", spec.text_prefix);
        let resolve_proj = |proj: &str| -> (u64, u64, bool) {
            // Check layer-level / fused-level key first, then per-expert overrides if present.
            let fused_name = format!("{pfx}.{proj}");
            let (mut max_bits, mut min_group, fs) = self.resolve_module(&fused_name, &spec.text_prefix);
            let mut any_asym = !fs;
            let exp_prefix = format!("layers.{layer}.mlp.experts.");
            let has_expert_override = self.extra_config.keys().any(|k| {
                k.split_once(&exp_prefix)
                    .and_then(|(_, rest)| rest.split('.').next())
                    .is_some_and(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_digit()))
            });
            if has_expert_override {
                max_bits = 0;
                min_group = u64::MAX;
                any_asym = false;
                for e in 0..spec.n_experts {
                    let ename = format!("{pfx}.{e}.{proj}");
                    let (eb, eg, es) = self.resolve_module(&ename, &spec.text_prefix);
                    max_bits = ar_promote_bits(max_bits, eb);
                    min_group = if min_group == u64::MAX {
                        eg
                    } else {
                        ar_promote_group(min_group, eg)
                    };
                    any_asym |= !es;
                }
            }
            (max_bits, min_group, !any_asym)
        };

        let (gb, gg, gs) = resolve_proj("gate_proj");
        let (ub, ug, us) = resolve_proj("up_proj");
        let (db, dg, ds) = resolve_proj("down_proj");

        // Also check fused `gate_up_proj` override if explicitly declared.
        let (fgu_b, fgu_g, fgu_s) = self.resolve_module(&format!("{pfx}.gate_up_proj"), &spec.text_prefix);
        let has_fused_gu = self
            .extra_config
            .keys()
            .any(|k| k.ends_with(&format!("layers.{layer}.mlp.experts.gate_up_proj")));
        let (b12, g12, s12) = if has_fused_gu {
            (fgu_b, fgu_g, fgu_s)
        } else {
            (ar_promote_bits(gb, ub), ar_promote_group(gg, ug), gs && us)
        };

        // Verified layer classification (`ar_layer_kind`): BF16 fallback, packed AutoRound, or invalid.
        match ar_layer_kind(b12, db) {
            ArLayerKind::ArLayerBf16 => return Ok(None),
            ArLayerKind::ArLayerInvalid => {
                return Err(format!(
                    "autoround layer {layer}: unsupported or mixed bitwidths EW12={b12}-bit, EW3={db}-bit (both must be 2/3/4-bit or both >=8-bit)"
                ));
            }
            ArLayerKind::ArLayerPacked => {}
        }

        let validate_mat = |label: &str, d0: u64, d1: u64, b: u64, g: u64| -> Result<(), String> {
            if !ar_bits_ok(b) {
                return Err(format!(
                    "autoround layer {layer} {label}: unsupported bitwidth {b} (supported: 2, 3, 4)"
                ));
            }
            if !ar_group_ok(g) {
                return Err(format!(
                    "autoround layer {layer} {label}: unsupported group_size {g} (supported: 32, 64, 128)"
                ));
            }
            if !ar_cols_ok(d0, g, AR_MAX_D0) {
                return Err(format!(
                    "autoround layer {layer} {label}: column width {d0} incompatible with group_size {g} and kernel superblock (512-aligned, <= {AR_MAX_D0})"
                ));
            }
            if !ar_rows_ok(d1) {
                return Err(format!(
                    "autoround layer {layer} {label}: row count {d1} must be nonzero and a multiple of 8"
                ));
            }
            if !ar_gptq_shape_ok(d0, d1) {
                return Err(format!(
                    "autoround layer {layer} {label}: shape [{d1}, {d0}] must be 32-aligned for GPTQ int32 packing"
                ));
            }
            Ok(())
        };

        validate_mat("EW12", spec.hidden, 2 * spec.moe_intermediate, b12, g12)?;
        validate_mat("EW3", spec.moe_intermediate, spec.hidden, db, dg)?;
        if !ar_gptq_shape_ok(spec.hidden, spec.moe_intermediate) {
            return Err(format!(
                "autoround layer {layer}: per-expert projection [{}, {}] must be 32-aligned for GPTQ int32 packing",
                spec.moe_intermediate, spec.hidden
            ));
        }

        Ok(Some((
            ArMatSpec {
                bits: b12,
                group_size: g12,
                sym: s12,
            },
            ArMatSpec {
                bits: db,
                group_size: dg,
                sym: ds,
            },
        )))
    }
}

impl ArPlan {
    /// Builds and verifies the mixed-precision AutoRound plan for `spec`.
    /// `budget_bytes`: optional HBM cap (`0` = no cap, keep every AutoRound expert resident with
    /// hot BF16 slots disabled unless a budget with headroom is given).
    pub fn build(
        spec: &ModelSpec,
        budget_bytes: u64,
        pass_rows: u64,
        allow_hot: bool,
    ) -> Result<Option<Self>, String> {
        let Some(cfg) = spec.autoround.as_ref() else {
            return Ok(None);
        };
        if !spec.is_moe() {
            return Ok(None);
        }
        let (h, f, ne) = (spec.hidden, spec.moe_intermediate, spec.n_experts);
        let eb = mp_expert_bf16(h, f).ok_or("autoround: expert BF16 size overflows u64")?;
        let mut layers = Vec::with_capacity(spec.n_layers as usize);
        let mut packed_bytes = 0u64;
        let mut ar_layers = 0u64;

        for l in 0..spec.n_layers as usize {
            match cfg.resolve_layer(spec, l)? {
                Some((m12, m3)) => {
                    let lb = ar_layer_bytes(
                        ne,
                        h,
                        f,
                        m12.bits,
                        m12.group_size,
                        m3.bits,
                        m3.group_size,
                    )
                    .ok_or_else(|| format!("autoround layer {l}: HBM byte size overflows u64"))?;
                    packed_bytes = ar_acc_layer(packed_bytes, lb)
                        .ok_or("autoround: total expert bytes overflow u64")?;
                    ar_layers += 1;
                    layers.push(Some((m12, m3)));
                }
                None => {
                    let lb = ar_bf16_layer_bytes(ne, eb)
                        .ok_or("autoround: BF16 layer bytes overflow u64")?;
                    packed_bytes = ar_acc_layer(packed_bytes, lb)
                        .ok_or("autoround: total expert bytes overflow u64")?;
                    layers.push(None);
                }
            }
        }

        if ar_layers == 0 {
            return Ok(None);
        }

        // Verify numbering kernel pass capacity (`mp_pass_ok`).
        let k = spec.experts_per_tok;
        if mp_pass_ok(k, crate::engine::moe::MOE_GROUP_ROWS, crate::engine::moe_pack::MAX_PASS_IDS)
            != Some(true)
        {
            return Err(format!(
                "autoround: a pass of {} rows x {k} experts exceeds numbering kernel limit {}",
                crate::engine::moe::MOE_GROUP_ROWS,
                crate::engine::moe_pack::MAX_PASS_IDS
            ));
        }

        let stage_bytes = ar_bf16_layer_bytes(ne, eb)
            .ok_or("autoround: staging bytes overflow u64")?;
        let base_total = ar_plan_total(packed_bytes, stage_bytes, 0)
            .ok_or("autoround: base HBM total overflows u64")?;

        if budget_bytes > 0
            && ar_plan_fits(packed_bytes, stage_bytes, 0, budget_bytes) != Some(true)
        {
            let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
            return Err(format!(
                "autoround: {:.2} GiB budget cannot hold {:.2} GiB of mixed-bit experts + {:.2} GiB staging ({:.2} GiB total)",
                gib(budget_bytes),
                gib(packed_bytes),
                gib(stage_bytes),
                gib(base_total)
            ));
        }

        let mut hot = 0u64;
        let mut hot_rows = 0u64;
        if allow_hot && budget_bytes > base_total && pass_rows > 0 {
            if mp_pass_ok(k, pass_rows, crate::engine::moe_pack::MAX_PASS_IDS) == Some(true) {
                if let Some(need) = mp_entries(k, pass_rows) {
                    if let Some(slots) = ar_hot_slots(
                        ar_layers,
                        ne,
                        eb,
                        base_total,
                        budget_bytes,
                        need,
                        crate::engine::moe_pack::MAX_HOT_TABLE,
                    ) {
                        if slots > 0 {
                            hot = slots;
                            hot_rows = pass_rows;
                        }
                    }
                }
            }
        }

        Ok(Some(Self {
            layers,
            packed_bytes,
            stage_bytes,
            hot,
            hot_rows,
        }))
    }

    /// Number of trunk layers using AutoRound packed experts.
    pub fn ar_layer_count(&self) -> u64 {
        self.layers.iter().filter(|x| x.is_some()).count() as u64
    }

    /// Specification of trunk layer `l` (`None` when BF16).
    pub fn layer(&self, l: usize) -> Option<(ArMatSpec, ArMatSpec)> {
        self.layers.get(l).copied().flatten()
    }

    /// Total planned HBM bytes for routed experts (packed + BF16 layers + staging + hot slots).
    pub fn device_bytes(&self, spec: &ModelSpec) -> u64 {
        let eb = mp_expert_bf16(spec.hidden, spec.moe_intermediate).unwrap_or(0);
        let hot_bytes = self
            .ar_layer_count()
            .saturating_mul(self.hot)
            .saturating_mul(eb);
        ar_plan_total(self.packed_bytes, self.stage_bytes, hot_bytes).unwrap_or(u64::MAX)
    }

    /// Weighted average code bitwidth across AutoRound layers (excluding scales/zeros).
    pub fn avg_code_bits(&self, spec: &ModelSpec) -> f64 {
        let w12 = (spec.hidden * 2 * spec.moe_intermediate) as f64;
        let w3 = (spec.moe_intermediate * spec.hidden) as f64;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for l in &self.layers {
            if let Some((m12, m3)) = l {
                num += w12 * m12.bits as f64 + w3 * m3.bits as f64;
                den += w12 + w3;
            }
        }
        if den > 0.0 { num / den } else { 0.0 }
    }

    /// Required kernel ELF env-var names for this plan.
    pub fn required_elfs(&self) -> Vec<&'static str> {
        let mut bits_used = [false; 5];
        for l in &self.layers {
            if let Some((m12, m3)) = l {
                for b in [m12.bits, m3.bits] {
                    if (2..=4).contains(&b) {
                        bits_used[b as usize] = true;
                    }
                }
            }
        }
        let mut elfs = Vec::new();
        // Always include non-DST expand ELFs (used by prefill expand_all and decode scratch).
        if bits_used[2] {
            elfs.push("GAUDIUM_MOEAR2EXP_ELF");
        }
        if bits_used[3] {
            elfs.push("GAUDIUM_MOEAR3EXP_ELF");
        }
        if bits_used[4] {
            elfs.push("GAUDIUM_MOEAR4EXP_ELF");
        }
        elfs.push("GAUDIUM_MOEPACKIDS_ELF");
        if self.hot > 0 {
            elfs.push("GAUDIUM_MOEHOT_ELF");
            if bits_used[2] {
                elfs.push("GAUDIUM_MOEAR2EXPD_ELF");
            }
            if bits_used[3] {
                elfs.push("GAUDIUM_MOEAR3EXPD_ELF");
            }
            if bits_used[4] {
                elfs.push("GAUDIUM_MOEAR4EXPD_ELF");
            }
        }
        elfs
    }

    /// One-line summary for engine load logging.
    pub fn describe(&self, spec: &ModelSpec) -> String {
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let mut c = [0usize; 5];
        for l in &self.layers {
            if let Some((m12, m3)) = l {
                if (2..=4).contains(&m12.bits) {
                    c[m12.bits as usize] += 1;
                }
                if (2..=4).contains(&m3.bits) {
                    c[m3.bits as usize] += 1;
                }
            }
        }
        let hot_str = if self.hot > 0 {
            format!(", {} hot BF16 slots/layer", self.hot)
        } else {
            String::new()
        };
        format!(
            "moe autoround: {} of {} layers mixed-bit (avg {:.2} bits/wt; tensors: {}×2b, {}×3b, {}×4b){hot_str}: {:.2} GiB experts + {:.2} GiB staging = {:.2} GiB in HBM",
            self.ar_layer_count(),
            spec.n_layers,
            self.avg_code_bits(spec),
            c[2],
            c[3],
            c[4],
            gib(self.packed_bytes),
            gib(self.stage_bytes),
            gib(self.device_bytes(spec)),
        )
    }
}

/// Distinct `(bits, group_size)` pairs present across all AutoRound layers for one matrix kind
/// (`0` = EW12, `1` = EW3), so prefill `build_expand_all_ar_graph` compiles one recipe per unique
/// `(ew12_spec, ew3_spec)` pair rather than one per layer.
pub fn unique_layer_pairs(plan: &ArPlan) -> Vec<(ArMatSpec, ArMatSpec)> {
    let mut out = Vec::new();
    for l in &plan.layers {
        if let Some(pair) = l {
            if !out.contains(pair) {
                out.push(*pair);
            }
        }
    }
    out
}

/// Exact device tensor byte sizes `(codes_bytes, scales_bytes, zeros_bytes)` for one expert's
/// matrix `{d0, d1}` under `mat`.
pub fn expert_matrix_bytes(d0: u64, d1: u64, mat: ArMatSpec) -> Result<(u64, u64, u64), String> {
    let c = ar_mat_codes_bytes(d0, d1, mat.bits).ok_or("autoround: codes bytes overflow")?;
    let s = ar_mat_scales_bytes(d0, d1, mat.group_size).ok_or("autoround: scales bytes overflow")?;
    let z = ar_mat_zeros_bytes(d0, d1, mat.group_size).ok_or("autoround: zeros bytes overflow")?;
    let tot = ar_mat_bytes(d0, d1, mat.bits, mat.group_size).ok_or("autoround: mat bytes overflow")?;
    debug_assert_eq!(tot, c + s + z);
    Ok((c, s, z))
}

// ============================================================================
// GPTQ / AutoRound Safetensors Unpacking & Gaudi 2 Superblock Repacking
// ============================================================================

/// Converts a little-endian IEEE 754 `f16` bit pattern to `f32`.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exp = ((bits >> 10) & 0x1F) as i32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16
        let v = (mant as f32) * (1.0f32 / (1u32 << 24) as f32);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        let f_mant = mant << 13;
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    let f_exp = ((exp + 112) as u32) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

/// Converts a tensor's raw bytes (`BF16`, `F16`, or `F32`) into BF16 `u16` elements.
fn decode_scales_bf16(dtype: &str, raw: &[u8], expected: usize) -> Result<Vec<u16>, String> {
    let mut out = Vec::with_capacity(expected);
    match dtype {
        "BF16" => {
            if raw.len() != expected * 2 {
                return Err(format!("BF16 scales byte length {} != {}", raw.len(), expected * 2));
            }
            for ch in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }
        "F16" => {
            if raw.len() != expected * 2 {
                return Err(format!("F16 scales byte length {} != {}", raw.len(), expected * 2));
            }
            for ch in raw.chunks_exact(2) {
                out.push(f32_to_bf16_rne(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]))));
            }
        }
        "F32" => {
            if raw.len() != expected * 4 {
                return Err(format!("F32 scales byte length {} != {}", raw.len(), expected * 4));
            }
            for ch in raw.chunks_exact(4) {
                out.push(f32_to_bf16_rne(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
            }
        }
        other => {
            return Err(format!("unsupported scales dtype '{other}' (expected BF16, F16, or F32)"));
        }
    }
    Ok(out)
}

/// Unpacks 32 values of `bits` (`2`, `3`, or `4`) from GPTQ/AutoRound `int32` words.
/// For `bits == 2`: 1 word -> 16 values (`block_words = 1`, `vals_per_block = 16`).
/// For `bits == 4`: 1 word -> 8 values (`block_words = 1`, `vals_per_block = 8`).
/// For `bits == 3`: 3 words -> 32 values (`block_words = 3`, `vals_per_block = 32`), using the
/// standard GPTQ/AutoRound 3-bit packed stream layout.
#[inline]
pub fn unpack_gptq_32(words: &[u32], bits: u64, dst: &mut [u8]) {
    match bits {
        2 => {
            let w = words[0];
            for i in 0..16 {
                dst[i] = ((w >> (2 * i)) & 0x3) as u8;
            }
        }
        4 => {
            let w = words[0];
            for i in 0..8 {
                dst[i] = ((w >> (4 * i)) & 0xF) as u8;
            }
        }
        3 => {
            let (w0, w1, w2) = (words[0], words[1], words[2]);
            for i in 0..10 {
                dst[i] = ((w0 >> (3 * i)) & 0x7) as u8;
            }
            dst[10] = (((w0 >> 30) & 0x3) | ((w1 & 0x1) << 2)) as u8;
            for i in 0..10 {
                dst[11 + i] = ((w1 >> (1 + 3 * i)) & 0x7) as u8;
            }
            dst[21] = (((w1 >> 31) & 0x1) | ((w2 & 0x3) << 1)) as u8;
            for i in 0..10 {
                dst[22 + i] = ((w2 >> (2 + 3 * i)) & 0x7) as u8;
            }
        }
        _ => unreachable!("validated by ar_bits_ok"),
    }
}

/// Packs one row of `d0` integer codes (`q[0..d0]`, each in `0..(1<<bits)`) into our Gaudi 2 TPC
/// 512-weight superblock layout (`dst.len() == d0 * bits / 8`), matching `moe_ar_expand_gaudi2.c`
/// bit-for-bit.
pub fn pack_row_tpc(q_row: &[u8], bits: u64, dst: &mut [u8]) {
    let d0 = q_row.len();
    debug_assert_eq!(d0 % 512, 0);
    debug_assert_eq!(dst.len(), (d0 * bits as usize) / 8);
    let n_sb = d0 / 512;
    for m in 0..n_sb {
        let blk = &q_row[512 * m..512 * (m + 1)];
        match bits {
            4 => {
                let out = &mut dst[256 * m..256 * (m + 1)];
                for i in 0..128 {
                    out[i] = (blk[i] & 0x0F) | ((blk[128 + i] & 0x0F) << 4);
                    out[128 + i] = (blk[256 + i] & 0x0F) | ((blk[384 + i] & 0x0F) << 4);
                }
            }
            2 => {
                let out = &mut dst[128 * m..128 * (m + 1)];
                for i in 0..128 {
                    out[i] = (blk[i] & 0x3)
                        | ((blk[128 + i] & 0x3) << 2)
                        | ((blk[256 + i] & 0x3) << 4)
                        | ((blk[384 + i] & 0x3) << 6);
                }
            }
            3 => {
                let out = &mut dst[192 * m..192 * (m + 1)];
                let (out_lo, out_hi) = out.split_at_mut(128);
                for i in 0..128 {
                    out_lo[i] = (blk[i] & 0x3)
                        | ((blk[128 + i] & 0x3) << 2)
                        | ((blk[256 + i] & 0x3) << 4)
                        | ((blk[384 + i] & 0x3) << 6);
                }
                for j in 0..64 {
                    let (i0, i1) = (2 * j, 2 * j + 1);
                    let h0 = ((blk[i0] >> 2) & 1)
                        | (((blk[128 + i0] >> 2) & 1) << 1)
                        | (((blk[256 + i0] >> 2) & 1) << 2)
                        | (((blk[384 + i0] >> 2) & 1) << 3);
                    let h1 = ((blk[i1] >> 2) & 1)
                        | (((blk[128 + i1] >> 2) & 1) << 1)
                        | (((blk[256 + i1] >> 2) & 1) << 2)
                        | (((blk[384 + i1] >> 2) & 1) << 3);
                    out_hi[j] = h0 | (h1 << 4);
                }
            }
            _ => unreachable!("validated by ar_bits_ok"),
        }
    }
}

/// Unpacks a single GPTQ/AutoRound linear projection `<base>.{qweight,scales[,qzeros]}` of shape
/// `out_f x in_f` (where `qweight` is `[in_f * src_bits / 32, out_f]`) and appends its TPC-packed
/// codes, BF16 scales (`[out_f, in_f / dst_g]`), or U8 zero-points (`[out_f, in_f / dst_g]`) to
/// `out`.
///
/// Supports lossless promotion when `src_bits < dst_bits` (e.g. fusing 2-bit `gate_proj` and 3-bit
/// `up_proj` into one 3-bit `EW12` tensor) and group refinement when `src_g > dst_g` (replicating
/// each group's scale/zero into `src_g / dst_g` finer sub-groups).
#[allow(clippy::too_many_arguments)]
fn unpack_gptq_proj_into(
    store: &SafetensorsStore,
    base: &str,
    in_f: u64,
    out_f: u64,
    src_bits: u64,
    src_g: u64,
    src_sym: bool,
    zp_offset: u8,
    dst_mat: ArMatSpec,
    part: ArTensorPart,
    out: &mut Vec<u8>,
) -> Result<(), String> {
    if !ar_gptq_shape_ok(in_f, out_f) {
        return Err(format!(
            "'{base}': GPTQ shape [{out_f}, {in_f}] must be nonzero and 32-aligned"
        ));
    }
    if !ar_promote_ok(src_bits, src_g, dst_mat.bits, dst_mat.group_size) {
        return Err(format!(
            "'{base}': cannot promote ({src_bits}-bit, g={src_g}) into ({}-bit, g={})",
            dst_mat.bits, dst_mat.group_size
        ));
    }
    let ng_src = ar_groups_per_row(in_f, src_g) as usize;
    let ng_dst = ar_groups_per_row(in_f, dst_mat.group_size) as usize;
    let g_rep = (src_g / dst_mat.group_size) as usize;
    let out_n = out_f as usize;
    let in_n = in_f as usize;

    match part {
        ArTensorPart::Codes => {
            let qw_name = format!("{base}.qweight");
            let meta = store
                .get(&qw_name)
                .map_err(|e| format!("missing AutoRound qweight '{qw_name}': {e}"))?;
            let want_rows = ar_gptq_qweight_rows(in_f, src_bits)
                .ok_or_else(|| format!("'{qw_name}': qweight rows overflow"))?;
            if meta.dtype != "I32" || meta.shape != [want_rows, out_f] {
                return Err(format!(
                    "'{qw_name}': expected I32 [{want_rows}, {out_f}], got {} {:?}",
                    meta.dtype, meta.shape
                ));
            }
            let row_bytes = ar_packed_row_bytes(in_f, dst_mat.bits)
                .ok_or_else(|| format!("'{qw_name}': packed row bytes overflow"))?
                as usize;
            // Optional g_idx check: AutoRound uses sequential groups (no desc_act permutation).
            let g_idx_name = format!("{base}.g_idx");
            if let Some(gm) = store.find(&g_idx_name) {
                if gm.dtype != "I32" || gm.shape != [in_f] {
                    return Err(format!(
                        "'{g_idx_name}': expected I32 [{in_f}], got {} {:?}",
                        gm.dtype, gm.shape
                    ));
                }
                store.stream_tensor_bytes(&g_idx_name, |raw| {
                    for (i, ch) in raw.chunks_exact(4).enumerate() {
                        let g = i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        if g != (i as u64 / src_g) as i32 {
                            return Err(format!(
                                "'{g_idx_name}': non-sequential desc_act group index at {i} (got {g}, expected {})",
                                i as u64 / src_g
                            ));
                        }
                    }
                    Ok(())
                })?;
            }
            store.stream_tensor_bytes(&qw_name, |raw| {
                let words_per_blk = if src_bits == 3 { 3usize } else { 1usize };
                let vals_per_blk = if src_bits == 3 {
                    32usize
                } else {
                    (32 / src_bits) as usize
                };
                let n_blks = in_n / vals_per_blk;
                let base_out = out.len();
                out.resize(base_out + out_n * row_bytes, 0);
                // Transpose from GPTQ `[want_rows, out_f]` into row-major `[out_f, in_f]`, then
                // pack each output row directly into TPC 512-weight superblocks.
                let mut q_row = vec![0u8; in_n];
                let mut blk_words = [0u32; 3];
                let mut blk_vals = [0u8; 32];
                for r in 0..out_n {
                    for blk in 0..n_blks {
                        let w_row0 = blk * words_per_blk;
                        for wi in 0..words_per_blk {
                            let idx = ((w_row0 + wi) * out_n + r) * 4;
                            blk_words[wi] = u32::from_le_bytes([
                                raw[idx],
                                raw[idx + 1],
                                raw[idx + 2],
                                raw[idx + 3],
                            ]);
                        }
                        unpack_gptq_32(&blk_words[..words_per_blk], src_bits, &mut blk_vals);
                        q_row[blk * vals_per_blk..(blk + 1) * vals_per_blk]
                            .copy_from_slice(&blk_vals[..vals_per_blk]);
                    }
                    pack_row_tpc(
                        &q_row,
                        dst_mat.bits,
                        &mut out[base_out + r * row_bytes..base_out + (r + 1) * row_bytes],
                    );
                }
                Ok(())
            })?;
        }
        ArTensorPart::Scales => {
            let sc_name = format!("{base}.scales");
            let meta = store
                .get(&sc_name)
                .map_err(|e| format!("missing AutoRound scales '{sc_name}': {e}"))?;
            if meta.shape != [ng_src as u64, out_f] {
                return Err(format!(
                    "'{sc_name}': expected [{ng_src}, {out_f}], got {:?}",
                    meta.shape
                ));
            }
            let dtype = meta.dtype.clone();
            store.stream_tensor_bytes(&sc_name, |raw| {
                let sc = decode_scales_bf16(&dtype, raw, ng_src * out_n)?;
                out.reserve(out_n * ng_dst * 2);
                for r in 0..out_n {
                    for g in 0..ng_src {
                        let b = sc[g * out_n + r].to_le_bytes();
                        for _ in 0..g_rep {
                            out.extend_from_slice(&b);
                        }
                    }
                }
                Ok(())
            })?;
        }
        ArTensorPart::Zeros => {
            let qz_name = format!("{base}.qzeros");
            if let Some(meta) = store.find(&qz_name) {
                let want_cols = ar_gptq_qzeros_cols(out_f, src_bits)
                    .ok_or_else(|| format!("'{qz_name}': qzeros cols overflow"))?;
                if meta.dtype != "I32" || meta.shape != [ng_src as u64, want_cols] {
                    return Err(format!(
                        "'{qz_name}': expected I32 [{ng_src}, {want_cols}], got {} {:?}",
                        meta.dtype, meta.shape
                    ));
                }
                store.stream_tensor_bytes(&qz_name, |raw| {
                    let words_per_blk = if src_bits == 3 { 3usize } else { 1usize };
                    let vals_per_blk = if src_bits == 3 {
                        32usize
                    } else {
                        (32 / src_bits) as usize
                    };
                    let n_blks = out_n / vals_per_blk;
                    let cols_n = want_cols as usize;
                    let mut zp_mat = vec![0u8; ng_src * out_n];
                    let mut blk_words = [0u32; 3];
                    let mut blk_vals = [0u8; 32];
                    let max_q = ((1u64 << src_bits) - 1) as u8;
                    for g in 0..ng_src {
                        for blk in 0..n_blks {
                            let c0 = blk * words_per_blk;
                            for wi in 0..words_per_blk {
                                let idx = (g * cols_n + c0 + wi) * 4;
                                blk_words[wi] = u32::from_le_bytes([
                                    raw[idx],
                                    raw[idx + 1],
                                    raw[idx + 2],
                                    raw[idx + 3],
                                ]);
                            }
                            unpack_gptq_32(&blk_words[..words_per_blk], src_bits, &mut blk_vals);
                            for k in 0..vals_per_blk {
                                zp_mat[g * out_n + blk * vals_per_blk + k] =
                                    blk_vals[k].saturating_add(zp_offset).min(max_q);
                            }
                        }
                    }
                    out.reserve(out_n * ng_dst);
                    for r in 0..out_n {
                        for g in 0..ng_src {
                            let z = zp_mat[g * out_n + r];
                            for _ in 0..g_rep {
                                out.push(z);
                            }
                        }
                    }
                    Ok(())
                })?;
            } else if src_sym {
                let z = (1u64 << (src_bits - 1)) as u8;
                out.resize(out.len() + out_n * ng_dst, z);
            } else {
                return Err(format!(
                    "missing AutoRound qzeros '{qz_name}' for asymmetric quantization"
                ));
            }
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArTensorPart {
    Codes,
    Scales,
    Zeros,
}

/// Identifies an AutoRound stacked expert tensor suffix (`AQ12`/`AS12`/`AZ12`/`AQ3`/`AS3`/`AZ3`)
/// -> `(is_ew12, part)`.
pub fn classify_ar_suffix(suffix: &str) -> Option<(bool, ArTensorPart)> {
    match suffix {
        "AQ12" => Some((true, ArTensorPart::Codes)),
        "AS12" => Some((true, ArTensorPart::Scales)),
        "AZ12" => Some((true, ArTensorPart::Zeros)),
        "AQ3" => Some((false, ArTensorPart::Codes)),
        "AS3" => Some((false, ArTensorPart::Scales)),
        "AZ3" => Some((false, ArTensorPart::Zeros)),
        _ => None,
    }
}

/// Packs one device tensor `L<l>_{AQ12,AS12,AZ12,AQ3,AS3,AZ3}` from the checkpoint's AutoRound /
/// GPTQ safetensors shards into our Gaudi 2 TPC layout.
///
/// Supports both:
/// 1. Standard per-expert GPTQ/AutoRound tensors:
///    `<prefix>layers.<l>.mlp.experts.<e>.{gate,up,down}_proj.{qweight,scales[,qzeros]}`
/// 2. Fused 3-D Gaudium/AutoRound stacked tensors:
///    `<prefix>layers.<l>.mlp.experts.{gate_up_proj,down_proj}.{qweight,scales[,qzeros]}`
pub fn pack_ar_layer_tensor(
    store: &SafetensorsStore,
    spec: &ModelSpec,
    layer: usize,
    is_ew12: bool,
    part: ArTensorPart,
) -> Result<Vec<u8>, String> {
    let cfg = spec
        .autoround
        .as_ref()
        .ok_or("pack_ar_layer_tensor called without AutoRoundConfig")?;
    let (m12, m3) = spec
        .autoround_plan
        .as_ref()
        .and_then(|p| p.layer(layer))
        .ok_or_else(|| format!("layer {layer} is not in the AutoRound plan"))?;
    let dst_mat = if is_ew12 { m12 } else { m3 };
    let (d0, d1) = if is_ew12 {
        (spec.hidden, 2 * spec.moe_intermediate)
    } else {
        (spec.moe_intermediate, spec.hidden)
    };
    let (cb, sb, zb) = expert_matrix_bytes(d0, d1, dst_mat)?;
    let per_expert = match part {
        ArTensorPart::Codes => cb,
        ArTensorPart::Scales => sb,
        ArTensorPart::Zeros => zb,
    };
    let total_bytes = per_expert
        .checked_mul(spec.n_experts)
        .and_then(|v| usize::try_from(v).ok())
        .ok_or_else(|| format!("autoround layer {layer} ({part:?}): tensor byte size overflow"))?;
    let lp = format!("{}layers.{layer}.mlp.experts", spec.text_prefix);

    // Fast path: fused 3-D pre-packed Gaudium AutoRound tensors (`tpc_codes` / `tpc_scales` / `tpc_zeros`)
    let fused_proj = if is_ew12 { "gate_up_proj" } else { "down_proj" };
    let fused_tpc = match part {
        ArTensorPart::Codes => format!("{lp}.{fused_proj}.tpc_codes"),
        ArTensorPart::Scales => format!("{lp}.{fused_proj}.tpc_scales"),
        ArTensorPart::Zeros => format!("{lp}.{fused_proj}.tpc_zeros"),
    };
    if let Some(meta) = store.find(&fused_tpc) {
        if meta.nbytes != total_bytes {
            return Err(format!(
                "'{fused_tpc}': byte size {} != expected {total_bytes}",
                meta.nbytes
            ));
        }
        return store.stream_tensor_bytes(&fused_tpc, |raw| Ok(raw.to_vec()));
    }

    // Standard per-expert GPTQ/AutoRound safetensors layout
    let mut out = Vec::with_capacity(total_bytes);
    for e in 0..spec.n_experts {
        if is_ew12 {
            for pj in ["gate_proj", "up_proj"] {
                let base = format!("{lp}.{e}.{pj}");
                let (sb, sg, ssym) = cfg.resolve_module(&base, &spec.text_prefix);
                unpack_gptq_proj_into(
                    store,
                    &base,
                    spec.hidden,
                    spec.moe_intermediate,
                    sb,
                    sg,
                    ssym,
                    cfg.zp_offset,
                    dst_mat,
                    part,
                    &mut out,
                )?;
            }
        } else {
            let base = format!("{lp}.{e}.down_proj");
            let (sb, sg, ssym) = cfg.resolve_module(&base, &spec.text_prefix);
            unpack_gptq_proj_into(
                store,
                &base,
                spec.moe_intermediate,
                spec.hidden,
                sb,
                sg,
                ssym,
                cfg.zp_offset,
                dst_mat,
                part,
                &mut out,
            )?;
        }
    }
    if out.len() != total_bytes {
        return Err(format!(
            "autoround layer {layer} ({part:?}): packed {} bytes != expected {total_bytes}",
            out.len()
        ));
    }
    Ok(out)
}

/// Host reference dequantizer matching `kernels/tpc/moe_ar_expand_gaudi2.c` bit-for-bit:
/// expands one TPC-packed expert matrix `(codes, scales, zeros)` into row-major BF16 `u16`s.
pub fn dequant_tpc_expert_bf16(
    codes: &[u8],
    scales_bf16: &[u16],
    zeros: &[u8],
    d0: usize,
    d1: usize,
    bits: u64,
    group_size: u64,
) -> Vec<u16> {
    let row_bytes = (d0 * bits as usize) / 8;
    let ng = d0 / group_size as usize;
    let n_sb = d0 / 512;
    let mut out = vec![0u16; d0 * d1];
    let mut q_row = vec![0u8; d0];
    for r in 0..d1 {
        let src = &codes[r * row_bytes..(r + 1) * row_bytes];
        for m in 0..n_sb {
            let blk = &mut q_row[512 * m..512 * (m + 1)];
            match bits {
                4 => {
                    let s = &src[256 * m..256 * (m + 1)];
                    for i in 0..128 {
                        blk[i] = s[i] & 0x0F;
                        blk[128 + i] = s[i] >> 4;
                        blk[256 + i] = s[128 + i] & 0x0F;
                        blk[384 + i] = s[128 + i] >> 4;
                    }
                }
                2 => {
                    let s = &src[128 * m..128 * (m + 1)];
                    for i in 0..128 {
                        blk[i] = s[i] & 0x3;
                        blk[128 + i] = (s[i] >> 2) & 0x3;
                        blk[256 + i] = (s[i] >> 4) & 0x3;
                        blk[384 + i] = s[i] >> 6;
                    }
                }
                3 => {
                    let s_lo = &src[192 * m..192 * m + 128];
                    let s_hi = &src[192 * m + 128..192 * (m + 1)];
                    for i in 0..128 {
                        let hb = s_hi[i / 2];
                        let hn = if i % 2 == 0 { hb & 0x0F } else { hb >> 4 };
                        blk[i] = (s_lo[i] & 0x3) | ((hn & 1) << 2);
                        blk[128 + i] = ((s_lo[i] >> 2) & 0x3) | ((hn & 2) << 1);
                        blk[256 + i] = ((s_lo[i] >> 4) & 0x3) | (hn & 4);
                        blk[384 + i] = (s_lo[i] >> 6) | ((hn >> 1) & 4);
                    }
                }
                _ => unreachable!("validated by ar_bits_ok"),
            }
        }
        for c in 0..d0 {
            let g = c / group_size as usize;
            let sc = crate::fp8::bf16_to_f32(scales_bf16[r * ng + g]);
            let z = zeros[r * ng + g] as i32;
            let q = q_row[c] as i32;
            let mut w = f32_to_bf16_rne(((q - z) as f32) * sc);
            if w == 0x8000 {
                w = 0;
            }
            out[r * d0 + c] = w;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn pack_gptq_col(vals: &[u8], bits: u64) -> Vec<u32> {
        let mut out = Vec::new();
        match bits {
            2 => {
                for ch in vals.chunks_exact(16) {
                    let mut w = 0u32;
                    for (i, &v) in ch.iter().enumerate() {
                        w |= ((v as u32) & 0x3) << (2 * i);
                    }
                    out.push(w);
                }
            }
            4 => {
                for ch in vals.chunks_exact(8) {
                    let mut w = 0u32;
                    for (i, &v) in ch.iter().enumerate() {
                        w |= ((v as u32) & 0xF) << (4 * i);
                    }
                    out.push(w);
                }
            }
            3 => {
                for ch in vals.chunks_exact(32) {
                    let mut w0 = 0u32;
                    for i in 0..10 {
                        w0 |= ((ch[i] as u32) & 0x7) << (3 * i);
                    }
                    w0 |= ((ch[10] as u32) & 0x3) << 30;
                    let mut w1 = ((ch[10] as u32) >> 2) & 0x1;
                    for i in 0..10 {
                        w1 |= ((ch[11 + i] as u32) & 0x7) << (1 + 3 * i);
                    }
                    w1 |= ((ch[21] as u32) & 0x1) << 31;
                    let mut w2 = ((ch[21] as u32) >> 1) & 0x3;
                    for i in 0..10 {
                        w2 |= ((ch[22 + i] as u32) & 0x7) << (2 + 3 * i);
                    }
                    out.extend_from_slice(&[w0, w1, w2]);
                }
            }
            _ => unreachable!(),
        }
        out
    }

    #[test]
    fn gptq_3bit_2bit_4bit_roundtrip_matches_tpc_layout() {
        for bits in [2u64, 3, 4] {
            let mask = ((1u64 << bits) - 1) as u8;
            let mut vals = vec![0u8; 512];
            for (i, v) in vals.iter_mut().enumerate() {
                *v = ((i * 7 + 3) as u8) & mask;
            }
            let packed_i32 = pack_gptq_col(&vals, bits);
            let words_per_blk = if bits == 3 { 3 } else { 1 };
            let vals_per_blk = if bits == 3 { 32 } else { (32 / bits) as usize };
            let mut unpacked = vec![0u8; 512];
            for (b, ch) in packed_i32.chunks_exact(words_per_blk).enumerate() {
                let mut tmp = [0u8; 32];
                unpack_gptq_32(ch, bits, &mut tmp);
                unpacked[b * vals_per_blk..(b + 1) * vals_per_blk]
                    .copy_from_slice(&tmp[..vals_per_blk]);
            }
            assert_eq!(unpacked, vals, "GPTQ unpack mismatch at {bits}-bit");

            // Now pack into TPC superblock and verify dequant matches direct formula bit-for-bit.
            let mut tpc = vec![0u8; (512 * bits as usize) / 8];
            pack_row_tpc(&vals, bits, &mut tpc);
            for g in [32u64, 64, 128] {
                let ng = 512 / g as usize;
                let scales: Vec<u16> = (0..ng)
                    .map(|i| f32_to_bf16_rne(0.01 * (i + 1) as f32))
                    .collect();
                let zeros: Vec<u8> = (0..ng).map(|i| (i as u8) & mask).collect();
                let got = dequant_tpc_expert_bf16(&tpc, &scales, &zeros, 512, 1, bits, g);
                for c in 0..512 {
                    let gi = c / g as usize;
                    let sc = crate::fp8::bf16_to_f32(scales[gi]);
                    let mut want =
                        f32_to_bf16_rne(((vals[c] as i32 - zeros[gi] as i32) as f32) * sc);
                    if want == 0x8000 {
                        want = 0;
                    }
                    assert_eq!(got[c], want, "bits={bits} g={g} col={c}");
                }
            }
        }
    }

    #[test]
    fn parses_mixed_precision_autoround_config_and_plans_hbm() {
        let json = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "quantization_config": {
            "quant_method": "auto-round",
            "bits": 3,
            "group_size": 64,
            "sym": false,
            "packing_format": "auto_round:gptqmodel",
            "extra_config": {
              "model.language_model.layers.0.mlp.experts": {"bits": 4, "group_size": 64},
              "model.language_model.layers.1.mlp.experts.gate_proj": {"bits": 2, "group_size": 32},
              "model.language_model.layers.1.mlp.experts.up_proj": {"bits": 3, "group_size": 64},
              "model.language_model.layers.1.mlp.experts.down_proj": {"bits": 2, "group_size": 32},
              "model.language_model.layers.3.mlp.experts": {"bits": 16}
            }
          },
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 2048,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
          }
        }"#;
        let root = parse_json(json).unwrap();
        let cfg = AutoRoundConfig::from_config_root(&root).unwrap().unwrap();
        assert_eq!(cfg.bits, 3);
        assert_eq!(cfg.group_size, 64);
        assert_eq!(cfg.zp_offset, 0);

        let mut spec = ModelSpec::from_config_json(json).unwrap();
        assert!(!spec.fp8_quantized, "AutoRound checkpoint must not set fp8_quantized");
        assert!(spec.autoround.is_some());
        spec.moe_routed = true;

        let plan = ArPlan::build(&spec, 0, 1, false).unwrap().unwrap();
        assert_eq!(plan.ar_layer_count(), 3);
        // Layer 0: 4-bit g64
        assert_eq!(plan.layer(0).unwrap().0.bits, 4);
        assert_eq!(plan.layer(0).unwrap().1.bits, 4);
        // Layer 1: gate_proj 2b/g32 + up_proj 3b/g64 -> EW12 promoted to 3b/g32; EW3 is 2b/g32
        assert_eq!(plan.layer(1).unwrap().0.bits, 3);
        assert_eq!(plan.layer(1).unwrap().0.group_size, 32);
        assert_eq!(plan.layer(1).unwrap().1.bits, 2);
        assert_eq!(plan.layer(1).unwrap().1.group_size, 32);
        // Layer 2: default 3-bit g64
        assert_eq!(plan.layer(2).unwrap().0.bits, 3);
        // Layer 3: bits=16 -> BF16 (None)
        assert!(plan.layer(3).is_none());

        // Hot BF16 slots allocated when budget has headroom for 1 pass (need = 8 slots)
        let base = plan.device_bytes(&spec);
        let eb = mp_expert_bf16(spec.hidden, spec.moe_intermediate).unwrap();
        let budget_with_hot = base + 3 * 16 * eb;
        let plan_hot = ArPlan::build(&spec, budget_with_hot, 1, true).unwrap().unwrap();
        assert_eq!(plan_hot.hot, 16);
        assert!(plan_hot.device_bytes(&spec) <= budget_with_hot);
    }

    #[test]
    fn streams_per_expert_gptq_safetensors_into_tpc_tensors() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("gaudium_ar_st_{nanos}"));
        fs::create_dir_all(&dir).unwrap();

        let h = 512u64;
        let f = 512u64;
        let ne = 2u64;
        let bits = 3u64;
        let g = 64u64;
        let qw_rows = (h * bits / 32) as usize;
        let qz_cols = (f * bits / 32) as usize;
        let ng = (h / g) as usize;

        // Build a synthetic single-shard safetensors file with 2 experts (gate, up, down) at 3-bit g64
        let mut header_entries = Vec::new();
        let mut payload = Vec::new();
        let mut add_tensor = |name: &str, dtype: &str, shape: &[u64], bytes: &[u8]| {
            let beg = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            let sh: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{beg},{end}]}}",
                sh.join(",")
            ));
        };

        for e in 0..ne {
            for pj in ["gate_proj", "up_proj", "down_proj"] {
                let pfx = format!("model.language_model.layers.0.mlp.experts.{e}.{pj}");
                // qweight [qw_rows, f] I32: column r holds q = (r + c + e) & 7
                let mut qw = vec![0u8; qw_rows * f as usize * 4];
                for r in 0..f as usize {
                    let col: Vec<u8> = (0..h as usize)
                        .map(|c| ((r + c + e as usize) & 7) as u8)
                        .collect();
                    let packed = pack_gptq_col(&col, bits);
                    for (ri, &w) in packed.iter().enumerate() {
                        let off = (ri * f as usize + r) * 4;
                        qw[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                add_tensor(&format!("{pfx}.qweight"), "I32", &[qw_rows as u64, f], &qw);
                let mut sc = vec![0u8; ng * f as usize * 2];
                for gi in 0..ng {
                    for r in 0..f as usize {
                        let v = f32_to_bf16_rne(0.02 + 0.001 * (gi as f32));
                        let off = (gi * f as usize + r) * 2;
                        sc[off..off + 2].copy_from_slice(&v.to_le_bytes());
                    }
                }
                add_tensor(&format!("{pfx}.scales"), "BF16", &[ng as u64, f], &sc);
                let mut qz = vec![0u8; ng * qz_cols * 4];
                for gi in 0..ng {
                    let zrow: Vec<u8> = (0..f as usize).map(|r| ((r + gi) & 7) as u8).collect();
                    let packed = pack_gptq_col(&zrow, bits);
                    for (ci, &w) in packed.iter().enumerate() {
                        let off = (gi * qz_cols + ci) * 4;
                        qz[off..off + 4].copy_from_slice(&w.to_le_bytes());
                    }
                }
                add_tensor(&format!("{pfx}.qzeros"), "I32", &[ng as u64, qz_cols as u64], &qz);
            }
        }
        let hdr = format!("{{{}}}", header_entries.join(","));
        let mut st_bytes = Vec::new();
        st_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(hdr.as_bytes());
        st_bytes.extend_from_slice(&payload);
        fs::write(dir.join("model.safetensors"), &st_bytes).unwrap();

        let store = SafetensorsStore::open(&dir).unwrap();
        let cfg_json = r#"{
          "architectures": ["Qwen3_5MoeForConditionalGeneration"],
          "model_type": "qwen3_5_moe",
          "quantization_config": {
            "quant_method": "auto-round",
            "bits": 3,
            "group_size": 64,
            "sym": false,
            "packing_format": "auto_round:gptqmodel"
          },
          "text_config": {
            "model_type": "qwen3_5_moe_text",
            "hidden_size": 512,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "num_experts": 2,
            "num_experts_per_tok": 2,
            "num_hidden_layers": 1,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 1024,
            "rms_norm_eps": 1e-6,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "rope_parameters": { "rope_theta": 10000000.0, "partial_rotary_factor": 0.25 }
          }
        }"#;
        let mut spec = ModelSpec::from_config_json(cfg_json).unwrap();
        spec.moe_routed = true;
        spec.autoround_plan = ArPlan::build(&spec, 0, 1, false).unwrap();

        let aq3 = pack_ar_layer_tensor(&store, &spec, 0, false, ArTensorPart::Codes).unwrap();
        let as3 = pack_ar_layer_tensor(&store, &spec, 0, false, ArTensorPart::Scales).unwrap();
        let az3 = pack_ar_layer_tensor(&store, &spec, 0, false, ArTensorPart::Zeros).unwrap();
        assert_eq!(aq3.len(), (ne * f * (h * bits / 8)) as usize);
        assert_eq!(as3.len(), (ne * f * ng as u64 * 2) as usize);
        assert_eq!(az3.len(), (ne * f * ng as u64) as usize);

        // Verify expert 1 down_proj dequant matches exact expected values!
        let e1_codes = &aq3[aq3.len() / 2..];
        let e1_scales: Vec<u16> = as3[as3.len() / 2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let e1_zeros = &az3[az3.len() / 2..];
        let deq = dequant_tpc_expert_bf16(e1_codes, &e1_scales, e1_zeros, h as usize, f as usize, bits, g);
        for r in [0usize, 17, 511] {
            for c in [0usize, 63, 64, 511] {
                let gi = c / g as usize;
                let q = ((r + c + 1) & 7) as i32;
                let z = ((r + gi) & 7) as i32;
                let sc = crate::fp8::bf16_to_f32(f32_to_bf16_rne(0.02 + 0.001 * gi as f32));
                let mut want = f32_to_bf16_rne(((q - z) as f32) * sc);
                if want == 0x8000 {
                    want = 0;
                }
                assert_eq!(deq[r * h as usize + c], want, "r={r} c={c}");
            }
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn pins_current_admitted_autoround_values() {
        // Pin today's admitted bitwidths, group sizes, and geometry bounds in Rust tests
        // (leaving sealed Bend laws as future-safe bounds per AGENTS.md §3a).
        assert!(!ar_bits_ok(0));
        assert!(!ar_bits_ok(1));
        assert!(ar_bits_ok(2));
        assert!(ar_bits_ok(3));
        assert!(ar_bits_ok(4));
        assert!(!ar_bits_ok(5));

        assert!(!ar_group_ok(0));
        assert!(!ar_group_ok(16));
        assert!(ar_group_ok(32));
        assert!(ar_group_ok(64));
        assert!(ar_group_ok(128));
        assert!(!ar_group_ok(256));

        for d0 in [512u64, 1024, 2048, 4096] {
            for g in [32u64, 64, 128] {
                assert!(ar_cols_ok(d0, g, AR_MAX_D0), "d0={d0} g={g}");
            }
        }
        assert!(!ar_cols_ok(256, 64, AR_MAX_D0));
        assert!(!ar_cols_ok(4608, 64, AR_MAX_D0));
        assert!(ar_rows_ok(512));
        assert!(!ar_rows_ok(0));
        assert!(!ar_rows_ok(12));
        assert!(ar_gptq_shape_ok(512, 512));
        assert!(!ar_gptq_shape_ok(512, 24));
        assert_eq!(ar_layer_kind(2, 3), ArLayerKind::ArLayerPacked);
        assert_eq!(ar_layer_kind(16, 16), ArLayerKind::ArLayerBf16);
        assert_eq!(ar_layer_kind(16, 4), ArLayerKind::ArLayerInvalid);
        assert!(ar_promote_ok(2, 64, 3, 32));
        assert!(!ar_promote_ok(4, 64, 3, 64));
        assert!(!ar_promote_ok(3, 32, 3, 64));
    }
}
