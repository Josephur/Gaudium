//! Itemised device-memory report of a loaded engine: every planned buffer under one of the five
//! ledger categories and a named part of it, for the live record's `hbm`, `hbm_detail` and
//! `sources` fields and for the plan lines in the log.
//!
//! Every sum here is a verified ledger (`core::hbm::HbmLedgerGuard`, law
//! `hbm_ledger_add_conserved`): one for the five categories and one per named part. What stays
//! in this file is presentation: which buffer name goes under which part, and the JSON and log
//! text. The names of the parts are the ones the live protocol lists, plus finer ones.

use std::collections::BTreeMap;

use crate::core::hbm::HbmLedgerGuard;
use crate::json::quote_json;
use crate::verified::{align_up, HbmCat};

const GB: f64 = 1e9;
const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

/// The live protocol's key of a category, in ledger order.
const CAT_KEYS: [&str; 5] = ["weights_gb", "kv_gb", "state_gb", "scratch_gb", "other_gb"];
/// The category names of the log lines, in ledger order.
const CAT_NAMES: [&str; 5] = ["weights", "kv", "state", "scratch", "other"];

fn cat_index(cat: HbmCat) -> usize {
    match cat {
        HbmCat::CatWeights => 0,
        HbmCat::CatKv => 1,
        HbmCat::CatCheckpoints => 2,
        HbmCat::CatScratch => 3,
        HbmCat::CatOther => 4,
    }
}

fn align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// One named part of a category: its verified byte sum, how many buffers it holds and the
/// largest of them.
#[derive(Debug, Clone)]
struct Part {
    sum: HbmLedgerGuard,
    buffers: u64,
    largest: (String, u64),
    /// The part's buffers by kind (the buffer name without its layer index): bytes, count.
    kinds: BTreeMap<String, (HbmLedgerGuard, u64)>,
}

/// How many kinds of one part the live record and the log name; the rest is one "other" line.
const KINDS_SHOWN: usize = 10;

/// Part name recorded when a classified buffer does not match any named part.
pub const UNCLASSIFIED_PART: &str = "unclassified";

/// The itemised plan. Buffers are added as they are planned; the totals are read at the end.
#[derive(Debug, Clone)]
pub struct MemReport {
    cats: HbmLedgerGuard,
    parts: [BTreeMap<String, Part>; 5],
    sources: BTreeMap<String, String>,
    unclassified: Vec<String>,
}

impl Default for MemReport {
    fn default() -> Self {
        Self::new()
    }
}

impl MemReport {
    pub fn new() -> Self {
        Self {
            cats: HbmLedgerGuard::new(),
            parts: Default::default(),
            sources: BTreeMap::new(),
            unclassified: Vec::new(),
        }
    }

    /// Adds one buffer of exactly `bytes` (already aligned by the caller) to `part` of `cat`.
    pub fn add(&mut self, cat: HbmCat, part: &str, name: &str, bytes: u64) {
        if bytes == 0 {
            return;
        }
        self.cats.record(cat, bytes);
        let p = self.parts[cat_index(cat)]
            .entry(part.to_string())
            .or_insert_with(|| Part {
                sum: HbmLedgerGuard::new(),
                buffers: 0,
                largest: (String::new(), 0),
                kinds: BTreeMap::new(),
            });
        p.sum.record(cat, bytes);
        p.buffers += 1;
        let k = p
            .kinds
            .entry(kind_of(name).to_string())
            .or_insert_with(|| (HbmLedgerGuard::new(), 0));
        k.0.record(cat, bytes);
        k.1 += 1;
        if bytes > p.largest.1 {
            p.largest = (name.to_string(), bytes);
        }
    }

    /// Adds every buffer of a plan map (`name -> bytes`, each rounded up to the 256-byte
    /// allocation unit as the allocator does), under the part `part_of(name)` names.
    pub fn add_map(
        &mut self,
        cat: HbmCat,
        specs: &BTreeMap<String, u64>,
        part_of: impl Fn(&str) -> &'static str,
    ) {
        for (name, &bytes) in specs {
            self.add(cat, part_of(name), name, align256(bytes));
        }
    }

    /// Adds one buffer of exactly `bytes` (already aligned by the caller) under `part`, or under
    /// [`UNCLASSIFIED_PART`] (recording `name` in [`Self::unclassified`]) when `part` is `None`.
    pub fn add_classified(
        &mut self,
        cat: HbmCat,
        part: Option<&str>,
        name: &str,
        bytes: u64,
    ) {
        if bytes == 0 {
            return;
        }
        let part = match part {
            Some(p) => p,
            None => {
                self.unclassified.push(name.to_string());
                UNCLASSIFIED_PART
            }
        };
        self.add(cat, part, name, bytes);
    }

    /// Adds every buffer of a plan map (`name -> bytes`, each rounded up to the 256-byte
    /// allocation unit as the allocator does), under the part `part_of(name)` names. Buffers for
    /// which `part_of` returns `None` are still counted under [`UNCLASSIFIED_PART`] and recorded
    /// in [`Self::unclassified`].
    pub fn add_classified_map(
        &mut self,
        cat: HbmCat,
        specs: &BTreeMap<String, u64>,
        part_of: impl Fn(&str) -> Option<&'static str>,
    ) {
        for (name, &bytes) in specs {
            self.add_classified(cat, part_of(name), name, align256(bytes));
        }
    }

    /// Records every buffer of a shared [`crate::vision::vit::VisionTower`] under `(CatOther, "vision")`
    /// (matching Qwen3, Gemma 4 and Inkling 2 so one number reports what vision costs), sized
    /// directly through the verified `vis_hbm_bytes` plan (`0` in host-vision mode).
    pub fn add_vision_tower(&mut self, v: &crate::vision::vit::VisionTower) {
        if v.hbm_weights_bytes() == 0 && v.hbm_act_bytes() == 0 {
            return;
        }
        let dev = v.device();
        let plan = v.memory_plan();
        for (name, &bytes) in &plan.weights {
            let b = crate::verified::vis_hbm_bytes(dev, align256(bytes));
            if b > 0 {
                self.add_classified(HbmCat::CatOther, vision_tower_weight_part(name), name, b);
            }
        }
        for (name, &bytes) in &plan.acts {
            let b = crate::verified::vis_hbm_bytes(dev, align256(bytes));
            if b > 0 {
                self.add_classified(HbmCat::CatOther, vision_tower_act_part(name), name, b);
            }
        }
        let xbuf = crate::verified::vis_hbm_bytes(dev, align256(plan.xbuf_bytes));
        if xbuf > 0 {
            self.add(HbmCat::CatOther, "vision", "block rows A", xbuf);
            self.add(HbmCat::CatOther, "vision", "block rows B", xbuf);
        }
        let emb = crate::verified::vis_hbm_bytes(dev, align256(plan.emb_bytes));
        if emb > 0 {
            self.add(HbmCat::CatOther, "vision", "image embeddings", emb);
        }
        self.set_source(
            "vision",
            format!(
                "vision tower, up to {} patches ({} image tokens): weights {:.2} GiB + activations {:.2} GiB",
                v.max_patches(),
                v.max_tokens(),
                plan.weights_bytes() as f64 / GIB,
                plan.act_bytes() as f64 / GIB,
            ),
        );
    }

    /// Buffer names that fell outside every named part (empty for every complete report).
    pub fn unclassified(&self) -> &[String] {
        &self.unclassified
    }

    /// Checks that every planned byte is accounted for in this report exactly once. Logs a
    /// warning (and trips `debug_assert!` in debug builds) if the totals differ.
    pub fn matches_plan(&self, planned_total: u64) -> bool {
        let ok = self.total_bytes() == planned_total;
        debug_assert!(
            ok,
            "the itemised memory report ({} bytes) misses the plan ({planned_total} bytes)",
            self.total_bytes()
        );
        if !ok {
            eprintln!(
                "[gaudium] the itemised memory report ({} bytes) differs from the plan ({planned_total} bytes): reporting the five categories only",
                self.total_bytes()
            );
        }
        ok
    }

    /// Prints the itemised plan lines (`HBM plan by part: ...`) to stderr.
    pub fn log_plan(&self) {
        for line in self.log_lines() {
            say(format_args!("[gaudium] {line}"));
        }
    }

    /// Publishes `hbm`, `hbm_detail`, `hbm_kinds` and `sources` to the live status reporter.
    pub fn publish_live(&self, live: &crate::live_report::LiveReporter) {
        let t = self.totals();
        live.set_hbm_detail(self.detail_json());
        live.set_hbm_kinds(self.kinds_json());
        live.set_sources(self.sources_json());
        live.set_hbm_bytes(t[0], t[1], t[2], t[3], t[4]);
    }

    /// What a part was loaded from or sized for, as a short name (never a path).
    pub fn set_source(&mut self, part: &str, text: impl Into<String>) {
        self.sources.insert(part.to_string(), text.into());
    }

    /// Bytes of the five categories `[weights, kv, state, scratch, other]`.
    pub fn totals(&self) -> [u64; 5] {
        let (w, kv, st, sc, ot) = self.cats.breakdown();
        [w, kv, st, sc, ot]
    }

    /// Bytes of everything in the report.
    pub fn total_bytes(&self) -> u64 {
        self.cats.total_bytes()
    }

    /// Bytes of the parts whose name begins with one of `names`.
    pub fn bytes_of(&self, names: &[&str]) -> u64 {
        self.parts.iter().flatten().filter(|(part, _)| names.iter().any(|n| part.starts_with(n))).map(|(_, p)| p.sum.total_bytes()).sum()
    }

    /// Bytes of one named part across the categories it appears in.
    pub fn part_bytes(&self, part: &str) -> u64 {
        self.parts
            .iter()
            .filter_map(|m| m.get(part))
            .map(|p| p.sum.total_bytes())
            .sum()
    }

    /// The parts of one category, largest first.
    fn sorted(&self, ci: usize) -> Vec<(&String, &Part)> {
        let mut v: Vec<(&String, &Part)> = self.parts[ci].iter().collect();
        v.sort_by(|a, b| {
            b.1.sum
                .total_bytes()
                .cmp(&a.1.sum.total_bytes())
                .then(a.0.cmp(b.0))
        });
        v
    }

    /// The live record's `hbm_detail` object: each category by named part, in GB (1e9 bytes)
    /// with three decimals. The parts of a category add up to the category's own printed
    /// value exactly: the largest part takes what the rounding of the others leaves.
    pub fn detail_json(&self) -> String {
        let milli = |b: u64| (b as f64 / GB * 1000.0).round() as i64;
        let totals = self.totals();
        let mut out = String::from("{");
        let mut first_cat = true;
        for (ci, key) in CAT_KEYS.iter().enumerate() {
            let parts = self.sorted(ci);
            if parts.is_empty() {
                continue;
            }
            let rest: i64 = parts[1..]
                .iter()
                .map(|(_, p)| milli(p.sum.total_bytes()))
                .sum();
            let head = (milli(totals[ci]) - rest).max(0);
            if !first_cat {
                out.push(',');
            }
            first_cat = false;
            out.push_str(&format!("\"{key}\":{{"));
            for (i, (name, p)) in parts.iter().enumerate() {
                let m = if i == 0 {
                    head
                } else {
                    milli(p.sum.total_bytes())
                };
                if i > 0 {
                    out.push(',');
                }
                out.push_str(&format!("{}:{}.{:03}", quote_json(name), m / 1000, m % 1000));
            }
            out.push('}');
        }
        out.push('}');
        out
    }

    /// The kinds of one part, largest first: `(kind, bytes, buffers)`. At most `KINDS_SHOWN`
    /// are named; what is left is one last entry `other` (its count = the buffers in it).
    fn kinds_of(p: &Part) -> Vec<(String, u64, u64)> {
        let mut v: Vec<(String, u64, u64)> = p
            .kinds
            .iter()
            .map(|(k, (sum, n))| (k.clone(), sum.total_bytes(), *n))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        if v.len() > KINDS_SHOWN {
            let rest = v.split_off(KINDS_SHOWN - 1);
            v.push((
                "other".to_string(),
                rest.iter().map(|x| x.1).sum(),
                rest.iter().map(|x| x.2).sum(),
            ));
        }
        v
    }

    /// The live record's `hbm_kinds` object: under each category and part, the part's buffers
    /// by kind as `[[kind, GB, buffers], ...]`, largest first. A part made of one buffer kind
    /// that carries the part's own name is left out.
    pub fn kinds_json(&self) -> String {
        let mut cats: Vec<String> = Vec::new();
        for (ci, key) in CAT_KEYS.iter().enumerate() {
            let mut parts: Vec<String> = Vec::new();
            for (name, p) in self.sorted(ci) {
                let kinds = Self::kinds_of(p);
                if kinds.len() == 1 && kinds[0].0 == *name {
                    continue;
                }
                let body: Vec<String> = kinds
                    .iter()
                    .map(|(k, b, n)| format!("[{},{:.3},{n}]", quote_json(k), *b as f64 / GB))
                    .collect();
                parts.push(format!("{}:[{}]", quote_json(name), body.join(",")));
            }
            if !parts.is_empty() {
                cats.push(format!("\"{key}\":{{{}}}", parts.join(",")));
            }
        }
        format!("{{{}}}", cats.join(","))
    }

    /// The live record's `sources` object.
    pub fn sources_json(&self) -> String {
        let body: Vec<String> = self
            .sources
            .iter()
            .map(|(k, v)| format!("{}:{}", quote_json(k), quote_json(v)))
            .collect();
        format!("{{{}}}", body.join(","))
    }

    /// Log lines of the itemised plan, in GiB: one per category, then one per part with its
    /// buffer count and largest buffer.
    pub fn log_lines(&self) -> Vec<String> {
        let gib = |b: u64| b as f64 / GIB;
        let totals = self.totals();
        let mut out = vec![format!(
            "HBM plan by part: {:.2} GiB in {} buffers",
            gib(self.total_bytes()),
            self.parts
                .iter()
                .flat_map(|m| m.values())
                .map(|p| p.buffers)
                .sum::<u64>()
        )];
        for (ci, cat) in CAT_NAMES.iter().enumerate() {
            let parts = self.sorted(ci);
            if parts.is_empty() {
                continue;
            }
            out.push(format!("  {cat} {:.2} GiB", gib(totals[ci])));
            for (name, p) in parts {
                let b = p.sum.total_bytes();
                let size = if b >= (GIB as u64) / 100 {
                    format!("{:.2} GiB", gib(b))
                } else {
                    format!("{:.2} MiB", b as f64 / (1024.0 * 1024.0))
                };
                let src = self
                    .sources
                    .get(name.as_str())
                    .map(|s| format!(" [{s}]"))
                    .unwrap_or_default();
                out.push(format!(
                    "    {name:<16} {size:>12}  {} buffer(s), largest {} {:.2} MiB{src}",
                    p.buffers,
                    p.largest.0,
                    p.largest.1 as f64 / (1024.0 * 1024.0)
                ));
                let kinds = Self::kinds_of(p);
                if kinds.len() > 1 {
                    for (k, kb, n) in kinds {
                        out.push(format!(
                            "      {k:<28} {:>10.2} MiB  x{n}",
                            kb as f64 / (1024.0 * 1024.0)
                        ));
                    }
                }
            }
        }
        out
    }
}

/// The kind of a buffer: its name without a leading layer or block index (`L11_scores` and
/// `L3_scores` are both `scores`, `V26_fc1` is `fc1`). A name without such an index is its own
/// kind.
pub fn kind_of(name: &str) -> &str {
    // `L11_scores` -> `scores`; the tile recipes' generic `L_vnat` -> `vnat`
    let name = strip_index(name, 3).unwrap_or(name);
    let name = name.strip_prefix("L_").filter(|r| !r.is_empty()).unwrap_or(name);
    // a chunk group of a tile recipe: `g12_scores` -> `scores`
    match strip_index(name, 1) {
        Some(rest) if name.starts_with('g') => rest,
        _ => name,
    }
}

/// `rest` of `<1..=max_letters letters><digits>_<rest>`, when `name` has that form.
fn strip_index(name: &str, max_letters: usize) -> Option<&str> {
    let letters = name.chars().take_while(|c| c.is_ascii_alphabetic()).count();
    let digits = name[letters..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .count();
    let rest = &name[letters + digits..];
    if (1..=max_letters).contains(&letters) && digits > 0 && rest.len() > 1 && rest.starts_with('_')
    {
        Some(&rest[1..])
    } else {
        None
    }
}

/// The part of a buffer of the step taps (`engine/insight/`): a tapped tensor's further
/// buffers, a drafter's scratch of one, the radar's summaries and the probes' weights.
pub fn tap_part(name: &str) -> Option<&'static str> {
    name.starts_with("nc_").then_some("step-taps")
}

/// The part of a buffer of the single-stream step's activations: the step taps' own, or the
/// step's activations.
pub fn step_act_part(name: &str) -> &'static str {
    tap_part(name).unwrap_or("activations")
}

/// The part of a buffer of the speculative step's plan: the drafter's own buffers, or the
/// verify rows' activations (trunk layer buffers at the verify width).
pub fn spec_act_part(name: &str) -> &'static str {
    if let Some(p) = tap_part(name) {
        return p;
    }
    let drafter = name.starts_with("ds")
        || name.starts_with("df")
        || name.starts_with("mtp")
        || name.starts_with("as_")
        || name.starts_with("ls_")
        || (name.starts_with('D') && name[1..].starts_with(|c: char| c.is_ascii_digit()));
    if drafter {
        "drafter"
    } else {
        "verify"
    }
}

/// The part of a trunk weight or table of the Qwen3 / Qwen3.5 / Qwen3.8 engine, or `None` when
/// the buffer name is not recognized.
pub fn qwen3_weight_part(name: &str) -> Option<&'static str> {
    match name {
        "embed_table" => Some("embedding"),
        "W_lm" => Some("lm-head"),
        // the opt-in FP8 readout: its codes, row scales and cast scales (`engine/lm_head.rs`)
        n if crate::engine::lm_head::is_fp8_tensor(n) => Some("lm-head"),
        "rope_c" | "rope_s" => Some("rope"),
        "w_final" | "norm_ones" | "zero_slot" | "fp8_one" | "moe_gate_ctl" => Some("tables"),
        "moe_gate_region" | "moe_src_all" | "MS_EW12" | "MS_EW3" | "MS_EQ12" | "MS_EQ3" => {
            Some("target-moe")
        }
        _ => match layer_suffix(name) {
            Some("W_qg" | "W_k" | "W_v" | "qn_w" | "kn_w") => Some("target-attn"),
            Some("W_qkvz" | "W_ba" | "conv_w" | "conv_b" | "A_log" | "dt_bias" | "norm_w") => {
                Some("target-deltanet")
            }
            Some("W_o") => Some("target-out-proj"),
            Some("W_gate" | "W_up" | "W_down") => Some("target-mlp"),
            Some(
                "W_router" | "W_sgate" | "EW12" | "EW3" | "EQ12" | "EQ3" | "AQ12" | "AQ3" | "HW12"
                | "HW3" | "ESLOT" | "EGATE" | "HSTATE",
            ) => Some("target-moe"),
            Some("w_in" | "w_post") => Some("target-norms"),
            Some(s)
                if matches!(s, "ES12" | "ES3" | "AS12" | "AS3" | "AZ12" | "AZ3")
                    || crate::engine::fp8_graph::is_fp8_aux_suffix(s)
                    || crate::engine::qwen3::kv8::is_kv8_suffix(s) =>
            {
                Some("target-scales")
            }
            _ => None,
        },
    }
}

/// The part of a per-lane decoder M-RoPE table (`s{j}_rope_c` / `s{j}_rope_s`), or `None` when
/// unrecognized.
pub fn qwen3_lane_rope_part(name: &str) -> Option<&'static str> {
    let rest = name.strip_prefix('s')?;
    let (idx, tail) = rest.split_once('_')?;
    if idx.is_empty() || !idx.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    matches!(tail, "rope_c" | "rope_s").then_some("lanes")
}

/// The part of a trunk weight or table, from its device name.
pub fn trunk_weight_part(name: &str) -> &'static str {
    if let Some(p) = qwen3_weight_part(name) {
        return p;
    }
    match layer_suffix(name) {
        Some(_) => "target-scales",
        None => "target",
    }
}

/// The part of a Gemma 4 weight or table tensor, or `None` when unrecognized.
pub fn gemma4_weight_part(name: &str) -> Option<&'static str> {
    if crate::engine::gemma4::spec::is_spec_weight(name) {
        return Some("drafter");
    }
    match name {
        "embed_table" | "embed_scale" => Some("embedding"),
        "rope_c" | "rope_s" | "rope_sc" | "rope_ss" => Some("rope"),
        "ple_table" | "ple_scale" | "W_plm" | "plm_scale" | "ple_mix" | "w_plm" => Some("ple"),
        "w_final" => Some("tables"),
        // (activation steering's direction, `engine::gemma4::steer_rt::STEER_R`)
        "steer_r" => Some("steering"),
        _ => match layer_suffix(name) {
            Some("W_qg" | "W_k" | "W_v" | "qn_w" | "kn_w") => Some("target-attn"),
            Some("W_o") => Some("target-out-proj"),
            Some("W_gate" | "W_up" | "W_down") => Some("target-mlp"),
            Some("w_in" | "w_pa" | "w_post" | "w_pf" | "ls") => Some("target-norms"),
            Some("W_pg" | "W_pp" | "w_pl") => Some("target-ple"),
            Some(s) if crate::engine::fp8_graph::is_fp8_aux_suffix(s) => Some("target-scales"),
            _ => None,
        },
    }
}

/// The part of a Gemma 4 global KV cache tensor, or `None` when unrecognized.
pub fn gemma4_kv_part(name: &str) -> Option<&'static str> {
    if crate::engine::gemma4::spec::is_spec_state(name) {
        return Some("kv-drafter");
    }
    match layer_suffix(name) {
        Some("kcache" | "vcache") => Some("kv-target"),
        _ => None,
    }
}

/// The part of a Gemma 4 sliding ring tensor, or `None` when unrecognized.
pub fn gemma4_ring_part(name: &str) -> Option<&'static str> {
    if crate::engine::gemma4::spec::is_spec_state(name) {
        return Some("rings-drafter");
    }
    match layer_suffix(name) {
        Some("kring" | "vring") => Some("rings"),
        _ => None,
    }
}

/// The part of a Gemma 4 step activation buffer (`step_acts`).
pub fn gemma4_step_act_part(name: &str, has_spec: bool) -> &'static str {
    if let Some(p) = tap_part(name) {
        return p;
    }
    if !has_spec {
        return "activations";
    }
    let drafter = name.starts_with("df_")
        || name.starts_with("blk_")
        || name.starts_with("ctx_")
        || name.starts_with("b0_")
        || name.starts_with("sp_")
        || matches!(name, "g4_tok0" | "g4_h0" | "a_out" | "fix_out")
        || strip_index(name, 2).is_some()
            && (name.starts_with("gp")
                || (name.starts_with('D')
                    && name[1..].starts_with(|c: char| c.is_ascii_digit())));
    if drafter {
        "drafter"
    } else {
        "verify"
    }
}

/// The part of an Inkling 2 weight or table tensor, or `None` when unrecognized.
pub fn inkling2_weight_part(name: &str) -> Option<&'static str> {
    match name {
        "embed" | "w_embed" => Some("embedding"),
        "W_head" => Some("lm-head"),
        "w_final" | "q_fin" | "tau" | "ctl_fin" | "ctl_msg" | "ik_nvfp4_lut" => Some("tables"),
        _ => {
            if let Some(sfx) = app_suffix(name) {
                return match sfx {
                    "ctl" => Some("tables"),
                    s if s.ends_with("_cs") || s.ends_with("_sa") => Some("target-scales"),
                    _ => None,
                };
            }
            match layer_suffix(name) {
                Some(
                    "W_qx" | "W_kx" | "W_vx" | "W_sink" | "qsc" | "rsc" | "PROJ" | "kcw" | "vcw"
                    | "acw",
                ) => Some("target-attn"),
                Some("W_o") => Some("target-out-proj"),
                Some(
                    "W_router" | "rb" | "W_gate" | "W_up" | "W_down" | "W13_c" | "W13_s"
                    | "W2_c" | "W2_s" | "mcw",
                ) => Some("target-moe"),
                Some("w_q" | "w_k" | "w_v" | "w_mlp" | "q_attn" | "q_mlp" | "q_msg") => {
                    Some("target-norms")
                }
                Some(s) if s.starts_with("W_gd_") || s.starts_with("W_gf_") => {
                    Some("target-gates")
                }
                Some(s)
                    if crate::engine::fp8_graph::is_fp8_aux_suffix(s)
                        || s.ends_with("_scale")
                        || s.ends_with("_cs")
                        || s.ends_with("_sa") =>
                {
                    Some("target-scales")
                }
                _ => None,
            }
        }
    }
}

/// The part of an Inkling 2 global KV cache tensor, or `None` when unrecognized.
pub fn inkling2_kv_part(name: &str) -> Option<&'static str> {
    match app_suffix(name) {
        Some("kcache" | "vcache") => Some("kv-target"),
        _ => None,
    }
}

/// The part of an Inkling 2 bounded ring tensor, or `None` when unrecognized.
pub fn inkling2_ring_part(name: &str) -> Option<&'static str> {
    match app_suffix(name) {
        Some("kring" | "vring") => Some("rings"),
        Some("kraw" | "vraw" | "araw" | "mraw") => Some("conv-rings"),
        _ => None,
    }
}

/// The part of a shared `VisionTower` weight tensor, or `None` when unrecognized.
pub fn vision_tower_weight_part(name: &str) -> Option<&'static str> {
    if matches!(
        name,
        "V_patch_W"
            | "V_patch_b"
            | "V_m_n_w"
            | "V_m_n_b"
            | "V_m_fc1_W"
            | "V_m_fc1_b"
            | "V_m_fc2_W"
            | "V_m_fc2_b"
    ) {
        return Some("vision");
    }
    if let Some(rest) = name.strip_prefix('V') {
        if let Some((digits, kind)) = rest.split_once('_') {
            if !digits.is_empty()
                && digits.bytes().all(|b| b.is_ascii_digit())
                && crate::vision::vit::BLOCK_WEIGHTS.contains(&kind)
            {
                return Some("vision");
            }
        }
    }
    None
}

/// The part of a shared `VisionTower` activation / input buffer, or `None` when unrecognized.
pub fn vision_tower_act_part(name: &str) -> Option<&'static str> {
    if name.starts_with("v_") || name.starts_with("vb_") || name.starts_with("vm_") {
        Some("vision")
    } else {
        None
    }
}

/// The part of a Qwen4-MoE weight or table tensor, or `None` when unrecognized.
pub fn qwen4_weight_part(name: &str) -> Option<&'static str> {
    if crate::engine::qwen3::spec::dflash2::is_drafter_weight(name)
        || matches!(
            name,
            crate::engine::qwen3::spec::dflash2::DV_HEAD
                | crate::engine::qwen3::spec::dflash2::DV_IDS
        )
    {
        return Some("drafter");
    }
    if crate::engine::qwen4::mtp::is_q4_mtp_weight(name) {
        return Some("mtp");
    }
    match name {
        "F_hc_norm_w" | "F_hc_W_dn" | "F_hc_W_up" => Some("target-hc"),
        "q4_quarter" | "sp_parent" | "sp_depth" => Some("tables"),
        _ => {
            if let Some(p) = qwen3_weight_part(name) {
                return Some(p);
            }
            match layer_suffix(name) {
                Some(
                    "ahc_norm_w" | "ahc_W_dn" | "ahc_W_up" | "ahc_W_inj" | "mhc_norm_w"
                    | "mhc_W_dn" | "mhc_W_up" | "mhc_W_inj",
                ) => Some("target-hc"),
                Some("W_ple_k" | "W_ple_v" | "ple_nk_w" | "ple_nq_w" | "ple_nc_w" | "ple_conv_w") => {
                    Some("target-ple")
                }
                Some("W_iqk" | "iqn_w" | "ikn_w") => Some("target-qsa"),
                Some("EW12_scale" | "EW3_scale" | "EW_int_sa") => Some("target-scales"),
                _ => None,
            }
        }
    }
}

/// The part of a Qwen4-MoE KV cache tensor, or `None` when unrecognized.
pub fn qwen4_kv_part(name: &str) -> Option<&'static str> {
    if crate::engine::qwen3::spec::dflash2::is_drafter_kv(name) {
        return Some("kv-drafter");
    }
    if crate::engine::qwen4::mtp::is_q4_mtp_kv(name) {
        return Some("kv-mtp");
    }
    match layer_suffix(name) {
        Some("kcache" | "vcache") => Some("kv-target"),
        Some("ikcache" | "ibcache") => Some("kv-indexer"),
        _ => None,
    }
}

/// The part of a Qwen4-MoE ping-pong state pair (`L<l>_S`, `L<l>_cs`, `L<l>_ps`), or `None`.
pub fn qwen4_pair_part(name: &str) -> Option<&'static str> {
    match layer_suffix(name) {
        Some("S") => Some("rings"),
        Some("cs") => Some("conv-rings"),
        Some("ps") => Some("ple-state"),
        Some("rpk" | "rpd" | "rpg") => Some("replay-rings"),
        _ => None,
    }
}

/// The part of a Qwen4-MoE state checkpoint buffer (`L<l>_S_ckpt`, `L<l>_cs_ckpt`, `L<l>_ps_ck`, `sp_rp_first`), or `None`.
pub fn qwen4_ckpt_part(name: &str) -> Option<&'static str> {
    if name == "sp_rp_first" {
        return Some("replay-rings");
    }
    match layer_suffix(name) {
        Some("S_ckpt" | "cs_ckpt" | "ps_ck") => Some("checkpoints"),
        Some("gs" | "gk" | "gd") => Some("rings"),
        _ => None,
    }
}

/// Category and part of a Qwen4-MoE scratch / activation buffer (`Q4Plan::scratch`), or `None`
/// when unrecognized.
pub fn qwen4_scratch_cat_part(name: &str, has_spec: bool) -> Option<(HbmCat, &'static str)> {
    if name.starts_with("L_") {
        return Some((HbmCat::CatScratch, "prefill-scratch"));
    }
    if matches!(
        name,
        "R_in" | "R_out" | "x0" | "pf_ids" | "pf_cursor" | "ctx_cursor"
    ) || layer_suffix(name) == Some("ple_emb")
    {
        return Some((HbmCat::CatOther, "prefill"));
    }
    if matches!(
        name,
        "mtp_ctx_ids" | "mtp_tok0" | "mtp_cur0" | "mtp_cur_big" | "mtp_first_ids" | "mtp_gate_id"
    ) {
        return Some((HbmCat::CatOther, "mtp"));
    }
    if has_spec
        && (name.starts_with("df_")
            || name.starts_with("blk_")
            || (name.starts_with('D')
                && name[1..].starts_with(|c: char| c.is_ascii_digit())))
    {
        return Some((HbmCat::CatOther, "drafter"));
    }
    if name == crate::engine::mme_moe::MME_WAVE_CTRL_BUF {
        return Some((HbmCat::CatOther, "mme-wave"));
    }
    if matches!(
        name,
        "ids" | "cursor" | "tokens" | "logits" | "a_in" | "a_out" | "cursor_out" | "emitted"
            | "next_ids"
    ) {
        return Some((
            HbmCat::CatOther,
            if has_spec { "verify" } else { "activations" },
        ));
    }
    None
}

/// `"W_up"` of `"L12_W_up"`: the per-layer weight name without its layer index.
fn layer_suffix(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('L')?;
    let sep = rest.find('_')?;
    let (idx, tail) = rest.split_at(sep);
    if idx.is_empty() || !idx.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(&tail[1..])
}

/// `"kcache"` of `"A12_kcache"`: the per-application tensor name without its application index.
fn app_suffix(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('A')?;
    let sep = rest.find('_')?;
    let (idx, tail) = rest.split_at(sep);
    if idx.is_empty() || !idx.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(&tail[1..])
}

/// Writes one log line to stderr in one piece. The server and its workers share stderr, and
/// `eprintln!` writes a line in parts, so lines of two processes can run into each other.
pub(crate) fn say(line: std::fmt::Arguments<'_>) {
    say_to(&mut std::io::stderr(), line);
}

// TODO(rusty-bends-overhaul): one call writes the whole line and its end, whatever the line's arguments.
fn say_to(out: &mut impl std::io::Write, line: std::fmt::Arguments<'_>) {
    // A log that nobody reads any more must not end the server.
    let _ = out.write_all(format!("{line}\n").as_bytes());
}

/// Records any HBM share of `plan` inside [`MemReport`] under `(HbmCat::CatOther, "vdec")`.
pub fn record_vdec_in_mem_report(
    report: &mut MemReport,
    cfg: &crate::media::config::VdecConfig,
    plan: crate::core::vdec::VdecPoolPlanResult,
) {
    if plan.hbm_bytes > 0 {
        report.set_source("vdec", format!("vdec split {} bps", cfg.hbm_bps));
        report.add(HbmCat::CatOther, "vdec", "vdec_hbm_pool", plan.hbm_bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_log_line_is_written_in_one_piece() {
        struct Pieces(Vec<Vec<u8>>);
        impl std::io::Write for Pieces {
            fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
                self.0.push(b.to_vec());
                Ok(b.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let mut out = Pieces(Vec::new());
        say_to(&mut out, format_args!("[gaudium] L{}: {:.2} GiB, {} chunks", 1, 38.0, 7));
        assert_eq!(out.0, [b"[gaudium] L1: 38.00 GiB, 7 chunks\n".to_vec()]);
        let vcfg = crate::media::config::VdecConfig { hbm_bps: 10_000, pool_bytes: 2 << 30, ..Default::default() };
        let vplan = crate::core::vdec::VdecPoolPlanResult { hbm_bytes: 512 << 20, host_bytes: 1536 << 20, total_bytes: 2 << 30 };
        let mut vrep = MemReport::new();
        record_vdec_in_mem_report(&mut vrep, &vcfg, vplan);
        assert_eq!(vrep.total_bytes(), vplan.hbm_bytes);
        assert_eq!(vrep.part_bytes("vdec"), vplan.hbm_bytes);
    }

    fn sample() -> MemReport {
        let mut r = MemReport::new();
        r.add(HbmCat::CatWeights, "target-mlp", "L0_W_up", 30_000_000_512);
        r.add(HbmCat::CatWeights, "target-mlp", "L1_W_up", 1_000_000_256);
        r.add(HbmCat::CatWeights, "drafter", "ds_w", 4_530_000_128);
        r.add(HbmCat::CatKv, "kv-target", "L3_kcache", 17_179_869_184);
        r.add(HbmCat::CatScratch, "arena", "prefill attention", 13_840_000_000);
        r.add(HbmCat::CatOther, "vision", "V_scores", 12_944_000_000);
        r.add(HbmCat::CatOther, "vision", "V0_fc1", 1_059_000_064);
        r.add(HbmCat::CatOther, "workspace", "shared workspace", 268_435_456);
        r.add(HbmCat::CatOther, "empty", "nothing", 0);
        r
    }

    #[test]
    fn parts_add_up_to_their_category_and_the_categories_to_the_total() {
        let r = sample();
        let totals = r.totals();
        for (ci, total) in totals.iter().enumerate() {
            let parts: u64 = r.parts[ci].values().map(|p| p.sum.total_bytes()).sum();
            assert_eq!(parts, *total, "category {ci}");
        }
        assert_eq!(totals.iter().sum::<u64>(), r.total_bytes());
        assert_eq!(r.part_bytes("vision"), 12_944_000_000 + 1_059_000_064);
        // a zero-byte buffer adds no part
        assert!(!r.parts[4].contains_key("empty"));
    }

    #[test]
    fn detail_json_parts_sum_to_the_printed_category_value() {
        let r = sample();
        let v = crate::json::parse_json(&r.detail_json()).unwrap();
        let totals = r.totals();
        for (ci, key) in CAT_KEYS.iter().enumerate() {
            let Some(obj) = v.get(key).and_then(|o| o.as_object()) else {
                assert_eq!(totals[ci], 0, "{key} is missing");
                continue;
            };
            let sum_milli: i64 = obj
                .iter()
                .map(|(_, x)| (x.as_f64().unwrap() * 1000.0).round() as i64)
                .sum();
            let cat_milli = (totals[ci] as f64 / 1e9 * 1000.0).round() as i64;
            assert_eq!(sum_milli, cat_milli, "{key}");
        }
        let vision = v.get("other_gb").and_then(|o| o.get("vision")).unwrap();
        assert_eq!(vision.as_f64().unwrap(), 14.003);
        assert!(v.get("state_gb").is_none());
    }

    #[test]
    fn sources_and_log_lines_name_the_parts() {
        let mut r = sample();
        r.set_source("vision", "vision tower, \"8192\" patches");
        let s = crate::json::parse_json(&r.sources_json()).unwrap();
        assert_eq!(
            s.get("vision").and_then(|x| x.as_str()),
            Some("vision tower, \"8192\" patches")
        );
        let lines = r.log_lines().join("\n");
        assert!(lines.contains("other 13.29 GiB"), "{lines}");
        assert!(lines.contains("vision") && lines.contains("largest V_scores"), "{lines}");
        assert!(lines.contains("2 buffer(s)"), "{lines}");
    }

    #[test]
    fn kinds_group_buffers_across_layers_and_keep_the_part_total() {
        let mut r = MemReport::new();
        for l in 0..12 {
            r.add(HbmCat::CatOther, "verify", &format!("L{l}_scores"), 1 << 20);
            r.add(HbmCat::CatOther, "verify", &format!("L{l}_p8"), 1 << 19);
        }
        for i in 0..10 {
            r.add(HbmCat::CatOther, "verify", &format!("misc{i}x"), 1000 + i);
        }
        r.add(HbmCat::CatScratch, "arena", "arena", 4096);
        let p = &r.parts[4]["verify"];
        let kinds = MemReport::kinds_of(p);
        assert_eq!(kinds.len(), KINDS_SHOWN);
        assert_eq!(kinds[0], ("scores".to_string(), 12 << 20, 12));
        assert_eq!(kinds[1], ("p8".to_string(), 12 << 19, 12));
        assert_eq!(kinds.last().unwrap().0, "other");
        assert_eq!(kinds.iter().map(|k| k.1).sum::<u64>(), p.sum.total_bytes());
        assert_eq!(kinds.iter().map(|k| k.2).sum::<u64>(), p.buffers);
        let v = crate::json::parse_json(&r.kinds_json()).unwrap();
        let first = v
            .get("other_gb")
            .and_then(|o| o.get("verify"))
            .and_then(|a| a.as_array())
            .unwrap()[0]
            .as_array()
            .unwrap()
            .to_vec();
        assert_eq!(first[0].as_str(), Some("scores"));
        assert_eq!(first[2].as_u64(), Some(12));
        // one buffer kind named like its part adds nothing to say
        assert!(v.get("scratch_gb").is_none());
    }

    #[test]
    fn buffer_names_map_to_kinds_and_spec_parts() {
        assert_eq!(kind_of("L11_scores"), "scores");
        assert_eq!(kind_of("V26_fc1"), "fc1");
        assert_eq!(kind_of("D0_kcache"), "kcache");
        assert_eq!(kind_of("embed_table"), "embed_table");
        assert_eq!(kind_of("ds_W_lmd_f8"), "ds_W_lmd_f8");
        assert_eq!(kind_of("L_w_in"), "w_in");
        assert_eq!(kind_of("L_g12_scores"), "scores");
        assert_eq!(kind_of("L_vnat"), "vnat");
        assert_eq!(kind_of("g_x"), "g_x");
        assert_eq!(kind_of("vb_scores"), "vb_scores");
        assert_eq!(kind_of("x2_"), "x2_");
        assert_eq!(spec_act_part("ds_ctx_ring"), "drafter");
        assert_eq!(spec_act_part("D3_scores"), "drafter");
        assert_eq!(spec_act_part("L11_scores"), "verify");
        assert_eq!(spec_act_part("Dense_x"), "verify");
    }

    #[test]
    fn trunk_weight_names_map_to_parts() {
        assert_eq!(trunk_weight_part("embed_table"), "embedding");
        assert_eq!(trunk_weight_part("W_lm"), "lm-head");
        // the FP8 readout's tensors are the head's part too; the drafter's BF16 copy is the
        // drafter's
        for n in ["W_lm8", "W_lm8_scale", "lm_head_cs", "lm_head_sa"] {
            assert_eq!(trunk_weight_part(n), "lm-head", "{n}");
        }
        assert_eq!(spec_act_part(crate::engine::qwen3::spec::dspine::DS_LM), "drafter");
        assert_eq!(trunk_weight_part("rope_s"), "rope");
        assert_eq!(trunk_weight_part("L12_W_up"), "target-mlp");
        assert_eq!(trunk_weight_part("L3_W_qg"), "target-attn");
        assert_eq!(trunk_weight_part("L0_W_qkvz"), "target-deltanet");
        assert_eq!(trunk_weight_part("L63_W_o"), "target-out-proj");
        assert_eq!(trunk_weight_part("L5_w_in"), "target-norms");
        assert_eq!(trunk_weight_part("L5_some_scale"), "target-scales");
        assert_eq!(trunk_weight_part("Lx_W_up"), "target");
        assert_eq!(qwen3_lane_rope_part("s1_rope_c"), Some("lanes"));
        assert_eq!(qwen3_lane_rope_part("s12_rope_s"), Some("lanes"));
        assert_eq!(qwen3_lane_rope_part("s_rope_c"), None);
        assert_eq!(qwen3_lane_rope_part("s1_other"), None);
    }

    #[test]
    fn classified_map_records_unclassified_buffers() {
        let mut specs = BTreeMap::new();
        specs.insert("embed_table".to_string(), 4096);
        specs.insert("mystery_tensor".to_string(), 1024);
        let mut r = MemReport::new();
        r.add_classified_map(HbmCat::CatWeights, &specs, gemma4_weight_part);
        assert_eq!(r.unclassified(), &["mystery_tensor".to_string()]);
        assert_eq!(r.part_bytes("embedding"), 4096);
        assert_eq!(r.part_bytes(UNCLASSIFIED_PART), 1024);
        assert_eq!(r.total_bytes(), 4096 + 1024);
    }

    #[test]
    fn qwen4_mtp_gate_and_vision_buffers_classify_cleanly() {
        assert_eq!(qwen4_weight_part("M_EW12"), Some("mtp"));
        assert_eq!(qwen4_weight_part("M_W_qg"), Some("mtp"));
        assert_eq!(qwen4_weight_part("mtp_W_fc_e"), Some("mtp"));
        assert_eq!(qwen4_weight_part("mtp_W_lmd"), Some("mtp"));
        assert_eq!(qwen4_weight_part("mtp_zero"), Some("mtp"));
        assert_eq!(qwen4_weight_part("M_unknown_weight"), None);
        assert_eq!(qwen4_weight_part("sp_parent"), Some("tables"));
        assert_eq!(qwen4_weight_part("sp_depth"), Some("tables"));
        assert_eq!(qwen4_weight_part("df_W_lmd"), Some("drafter"));

        assert_eq!(qwen4_kv_part("M_kcache"), Some("kv-mtp"));
        assert_eq!(qwen4_kv_part("M_vcache"), Some("kv-mtp"));
        assert_eq!(qwen4_kv_part("M_ikcache"), Some("kv-mtp"));
        assert_eq!(qwen4_kv_part("M_ibcache"), Some("kv-mtp"));
        assert_eq!(qwen4_kv_part("M_mystery"), None);

        assert_eq!(
            qwen4_scratch_cat_part("mtp_gate_id", true),
            Some((HbmCat::CatOther, "mtp"))
        );
        assert_eq!(
            qwen4_scratch_cat_part("mtp_ctx_ids", true),
            Some((HbmCat::CatOther, "mtp"))
        );
        assert_eq!(
            qwen4_scratch_cat_part("blk_drafts", true),
            Some((HbmCat::CatOther, "drafter"))
        );
        assert_eq!(
            qwen4_scratch_cat_part("x0", false),
            Some((HbmCat::CatOther, "prefill"))
        );
        assert_eq!(qwen4_scratch_cat_part("mystery_scratch", true), None);

        assert_eq!(vision_tower_weight_part("V_patch_W"), Some("vision"));
        assert_eq!(vision_tower_weight_part("V0_fc1_W"), Some("vision"));
        assert_eq!(vision_tower_weight_part("V26_n2_b"), Some("vision"));
        assert_eq!(vision_tower_weight_part("V0_bogus"), None);
        assert_eq!(vision_tower_act_part("vb_scores"), Some("vision"));
        assert_eq!(vision_tower_act_part("vm_f1"), Some("vision"));
        assert_eq!(vision_tower_act_part("v_pix"), Some("vision"));
        assert_eq!(vision_tower_act_part("other_buf"), None);
    }
}
