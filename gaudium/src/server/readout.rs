//! Builders of what a readout client (the Gaudium Web UI) reads from this server: the model
//! description, the method names, a request's timings, its accept sequence and its sections.
//!
//! Everything here is a pure function of facts the engine or the request measured. A value that
//! was not measured is left out of the JSON (or `null`), never filled with a default, so a
//! client shows it as unknown.

use crate::engine::shared::spec::SpecInfo;
use crate::engine::qwen3_traffic::StepDtypes;
use crate::live_report::{LaunchRec, RequestSummary};
use crate::model_spec::{ModelSpec, MoeSlots};
use crate::synapse::ffi::SynDataType;

/// The drafter of a served model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DrafterFacts {
    /// `dspine`, `dflash2`, `mtp`, `mtp-tree`, or a test method's name.
    pub kind: String,
    /// Drafts verified per launch, widest first (several: the adaptive policy's set).
    pub draft_k: Vec<u64>,
    /// Whether sampled requests run speculatively too.
    pub samples: bool,
    pub tree: Option<String>,
    /// Data type of the drafter's own matrices (known once the engine is loaded).
    pub matrix: Option<SynDataType>,
    /// Directory name of the drafter checkpoint.
    pub checkpoint: Option<String>,
}

impl DrafterFacts {
    pub fn from_engine(info: &SpecInfo, checkpoint: Option<String>) -> Self {
        Self {
            kind: info.method.to_string(),
            draft_k: info.draft_k.clone(),
            samples: info.samples,
            tree: info.tree.clone(),
            matrix: info.drafter_matrix,
            checkpoint,
        }
    }

    /// The drafter's name in a model description's `drafters` list (`None`: a test method
    /// that has no drafter of its own).
    pub fn desc_name(&self) -> Option<&'static str> {
        match self.kind.as_str() {
            "dspine" => Some("dspine"),
            "dfusion" => Some("dfusion"),
            "dflash2" => Some("dflash2"),
            "mtp" | "mtp-tree" => Some("mtp"),
            _ => None,
        }
    }
}

/// How a served model runs on the card.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RunFacts {
    /// `true`: read from the loaded engine. `false`: what the server's configuration will load
    /// (the model is not resident), reported as `planned`.
    pub from_engine: bool,
    /// The projection / MLP matrices run as FP8.
    pub fp8_weights: bool,
    /// Routed MoE experts run as FP8 (set for both `--precision fp8` and `--precision hybrid-moe-fp8`).
    pub fp8_moe_experts: bool,
    /// Dense projection / MLP matrices run in lossless compressed BF16 (`--precision lbf16`).
    pub lbf16_weights: bool,
    /// The readout matrix's precision (`--lm-head`; BF16 unless asked for).
    pub lm_head: crate::engine::lm_head::LmHeadPrecision,
    pub moe_routed: bool,
    /// [moe] Where the loaded engine keeps its routed experts (`--moe-cache-mb`; the default when
    /// the model is not resident: every expert on the card).
    pub moe_slots: MoeSlots,
    /// [kv8] The K/V cache setting of the load (`--kv-cache`): the trunk's caches follow it.
    pub kv_dtype: crate::verified::KvDtype,
    /// The keys are BF16 and the values FP8. Full FP8 uses `kv_dtype`.
    pub fp8_values: bool,
    /// Sparse-attention indexer key cache format (`--indexer-cache`; `None`: not applicable).
    pub indexer_kv_dtype: Option<crate::verified::KvDtype>,
    pub drafter: Option<DrafterFacts>,
    /// Every part of the weights with the format the load runs it in, for a family whose load
    /// decides more parts than the two flags above say (empty: the flags say all).
    pub parts: Vec<(&'static str, String)>,
    /// The engine was loaded with image input.
    pub vision: bool,
    /// Exact device-memory ledger `[weights, kv, state, scratch, workspace]` of the loaded engine.
    pub hbm_bytes: Option<[u64; 5]>,
}

impl RunFacts {
    /// The format of part `name`, when the load says its parts.
    pub(super) fn part(&self, name: &str) -> Option<&str> {
        self.parts.iter().find(|(part, _)| *part == name).map(|(_, word)| word.as_str())
    }

    /// `,"formats":{..}`: every part of the weights in the words of the load's own record
    /// (nothing for a load that says no parts).
    pub(super) fn parts_member(&self) -> String {
        if self.parts.is_empty() {
            return String::new();
        }
        let items: Vec<String> = self.parts.iter().map(|(part, word)| format!("{}:{}", jq(part), jq(word))).collect();
        format!(",\"formats\":{{{}}}", items.join(","))
    }

    /// The K/V format in the words of `--kv-cache`, and `bf16-fp8` for BF16 keys and FP8 values.
    pub(super) fn kv_name(&self) -> &'static str {
        if self.fp8_values { "bf16-fp8" } else { crate::core::kv_cache::kv_dtype_name(self.kv_dtype) }
    }
}

/// The spec a model's step graph is described from: the checkpoint's, with what its load sets
/// (weight precision, expert form, K/V cache).
pub(super) fn run_spec(spec: &ModelSpec, facts: &RunFacts) -> ModelSpec {
    let mut s = spec.clone();
    s.fp8_weights = facts.fp8_weights;
    s.fp8_moe_experts = facts.fp8_moe_experts;
    s.lbf16_weights = facts.lbf16_weights;
    s.lm_head = facts.lm_head;
    s.moe_routed = facts.moe_routed;
    s.moe_slots = facts.moe_slots;
    // TODO(rusty-bends-overhaul): the readout keeps both the key dtype and the mixed-value flag of this load.
    s.kv_dtype = facts.kv_dtype;
    s.fp8_values = facts.fp8_values;
    s
}

/// [moe] Where a mixture-of-experts model keeps its experts: on the card (`card`; some layers may
/// hold them packed as FP8 codes), or partly in card slots filled from host memory (`hybrid`).
/// `card_gb` counts the MLP tensors of the step graph, without the prefill's staging tensors.
fn placement_json(spec: &ModelSpec, ms: &MoeSlots, dt: Option<&StepDtypes>) -> String {
    let (n, ne) = (spec.n_layers, spec.n_experts);
    let packed = crate::verified::mp_layers(ms.pack);
    let layers: Vec<(u64, u64)> = (0..n)
        .map(|l| (l, ms.layer_slots(l, n, ne)))
        .filter(|&(_, s)| s < ne)
        .collect();
    let (e12, e3) = if packed > 0 {
        crate::engine::moe_pack::code_bytes(spec).unwrap_or_default()
    } else {
        crate::engine::moe_slots::expert_bytes(spec)
    };
    let host = layers.len() as u64 * ne * (e12 + e3);
    let gb = |b: u64| b as f64 / 1e9;
    let mut out = format!(
        "{{\"mode\":{}",
        jq(if layers.is_empty() { "card" } else { "hybrid" })
    );
    if let Some(b) = dt.map(|d| d.mlp_bytes).filter(|&b| b > 0) {
        out.push_str(&format!(",\"card_gb\":{:.2},\"host_gb\":{:.2}", gb(b), gb(host)));
    }
    if packed > 0 {
        out.push_str(&format!(",\"packed_layers\":{packed}"));
    }
    if !layers.is_empty() {
        let rows: Vec<String> = layers.iter().map(|(l, s)| format!("[{l},{s}]")).collect();
        out.push_str(&format!(
            ",\"layers\":[{}],\"cache\":{{\"on\":true,\"policy\":\"lru\",\"gate\":true}}",
            rows.join(",")
        ));
    }
    out.push('}');
    out
}

/// Run label of the method a request takes, in the readout's label grammar: `0` (no drafts),
/// `ds<K>p` / `ds-ap` (DSpine, fixed / adaptive width), `df<K>p` / `df-ap` (DFlash2), `<K>` /
/// `adaptive` (MTP chain), `T<shape>` (MTP tree).
pub(super) fn method_label(drafter: Option<&DrafterFacts>, sampled: bool) -> String {
    let Some(d) = drafter.filter(|d| (!sampled || d.samples) && !d.draft_k.is_empty()) else {
        return "0".to_string();
    };
    let ks = &d.draft_k;
    let block = |p: &str| {
        if ks.len() > 1 {
            format!("{p}-ap")
        } else {
            format!("{p}{}p", ks[0])
        }
    };
    match d.kind.as_str() {
        "dspine" => block("ds"),
        "dflash2" => block("df"),
        "mtp" if ks.len() > 1 => "adaptive".to_string(),
        "mtp" => ks[0].to_string(),
        "mtp-tree" => format!("T{}", d.tree.as_deref().unwrap_or("")),
        other => {
            let k: Vec<String> = ks.iter().map(u64::to_string).collect();
            format!("{other}:{}", k.join(","))
        }
    }
}

/// The method id of a request that runs without speculation (the plain `K = 0` decode).
pub(super) const METHOD_OFF: &str = "0";

/// The method ids a request may name in `gaudium_method`, each one whole (an id may hold commas):
/// the greedy label, the sampled label when it differs, and [`METHOD_OFF`] when the model has a
/// drafter. The first is the greedy requests' default.
pub(super) fn selectable_methods(drafter: Option<&DrafterFacts>) -> Vec<String> {
    let mut out = vec![method_label(drafter, false)];
    let sampled = method_label(drafter, true);
    if !out.contains(&sampled) {
        out.push(sampled);
    }
    if drafter.is_some() && !out.iter().any(|m| m == METHOD_OFF) {
        out.push(METHOD_OFF.to_string());
    }
    out
}

/// `(greedy, sampled, loaded, greedy_only)` labels of a model's requests.
pub(super) fn method_set(drafter: Option<&DrafterFacts>) -> (String, String, String, Vec<String>) {
    let g = method_label(drafter, false);
    let s = method_label(drafter, true);
    if g == s {
        (g.clone(), s, g, Vec::new())
    } else {
        let loaded = format!("{g},{s}");
        (g.clone(), s, loaded, vec![g])
    }
}

/// Accept sequence of a request: one base-32 digit per decode launch, the tokens the launch
/// committed minus one (so `digit + 1` is the launch's bar in a tokens-per-step chart; 31 and
/// more share the last digit). It equals the drafts the launch accepted, except on a launch cut
/// short by the stop token or the token budget.
pub(super) fn aseq(log: &[LaunchRec]) -> String {
    const DIGITS: &[u8; 32] = b"0123456789abcdefghijklmnopqrstuv";
    log.iter()
        .map(|l| DIGITS[usize::from(l.emitted.saturating_sub(1)).min(31)] as char)
        .collect()
}

/// The launches of a reply that ended inside its decode (a stop string, the call limit, the
/// repetition guard) as far as its `decode` kept tokens reach: the launch that committed the
/// last kept token is cut to the tokens it kept, the launches after it are dropped. An engine
/// that runs its launch to the end, or runs on after the server's stop flag, then reports the
/// same steps as one that stopped at the flag (#351). `false`: the log is shorter than the kept
/// tokens (it holds at most its cap of launches) and is left as it is.
pub(super) fn keep_launches(sum: &mut RequestSummary, decode: u64) -> bool {
    // TODO(rusty-bends-overhaul): the kept log's emitted tokens add up to `decode` and it
    // holds no launch after the one that committed the last kept token.
    let mut left = decode;
    let mut keep = 0;
    for l in &sum.log {
        if left == 0 {
            break;
        }
        left -= u64::from(l.emitted).min(left);
        keep += 1;
    }
    if left > 0 {
        return false;
    }
    sum.log.truncate(keep);
    if keep > 0 {
        let before: u64 = sum.log[..keep - 1].iter().map(|l| u64::from(l.emitted)).sum();
        sum.log[keep - 1].emitted = (decode - before) as u16;
    }
    sum.launches = keep as u64;
    sum.gen_tokens = sum.gen_tokens.min(decode + 1);
    true
}

pub(super) fn dtype_label(d: SynDataType) -> &'static str {
    match d {
        SynDataType::Bf16 => "BF16",
        SynDataType::Fp8_143 => "FP8",
        SynDataType::Fp8_152 => "FP8 (fp8_152)",
        SynDataType::Float => "F32",
        SynDataType::Fp16 => "FP16",
        SynDataType::Int8 => "INT8",
        SynDataType::Uint8 => "UINT8",
        SynDataType::Int32 => "INT32",
        SynDataType::Uint32 => "UINT32",
        SynDataType::Int64 => "INT64",
        SynDataType::Uint64 => "UINT64",
    }
}

/// The engine's run precision as one lower-case token (`fp8`, `fp8-all`, `hybrid-moe-fp8`, `lbf16`, `bf16`).
pub(super) fn precision_word(facts: &RunFacts) -> &'static str {
    if facts.fp8_weights && facts.fp8_moe_experts {
        // (the family whose `fp8` is the experts alone)
        "fp8-all"
    } else if facts.fp8_weights {
        "fp8"
    } else if facts.fp8_moe_experts {
        "hybrid-moe-fp8"
    } else if facts.lbf16_weights {
        "lbf16"
    } else {
        "bf16"
    }
}

pub(super) fn jq(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn jopt(v: Option<f64>, prec: usize) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{x:.prec$}"),
        _ => "null".to_string(),
    }
}

/// The `precision` object of a model description.
fn precision_json(spec: &ModelSpec, facts: &RunFacts, dt: Option<&StepDtypes>) -> String {
    if let Some(nc) = spec.nemochonk.as_deref() {
        let dense = if facts.fp8_weights { "FP8" } else { "BF16" };
        let experts = if facts.fp8_moe_experts { "FP8" } else { "MXFP4" };
        let kv = if crate::verified::kv_is_fp8(facts.kv_dtype) { "FP8" } else { "BF16" };
        let indexer_keys = match facts.indexer_kv_dtype {
            Some(d) => if crate::verified::kv_is_fp8(d) { "FP8" } else { "BF16" },
            None => if nc.dsa.fp8_indexer { "FP8" } else { "BF16" },
        };
        let state = "FP32";
        let mut weights = format!("{dense} dense + {experts} experts");
        let fp8 = |part: &str| facts.part(part).is_some_and(|w| w.starts_with("fp8"));
        for (part, words) in [("recurrent", "recurrent mixers"), ("attention", "attention"), ("latent", "expert projections"), ("target-head", "head")] {
            if fp8(part) {
                weights.push_str(&format!(" + FP8 {words}"));
            }
        }
        let mut out = format!(
            "{{\"weights\":{},\"dense\":{},\"experts\":{},\"kv\":{},\"indexer_keys\":{},\"state\":{}",
            jq(&weights),
            jq(dense),
            jq(experts),
            jq(kv),
            jq(indexer_keys),
            jq(state),
        );
        if facts.drafter.is_some() {
            let mut drafter = format!(
                "{} dense + {} experts",
                if fp8("drafter-layers") { "FP8" } else { "BF16" },
                if fp8("drafter-experts") { "FP8" } else { "MXFP4" },
            );
            if let Some(head) = facts.part("draft-head").filter(|w| w.starts_with("fp8")) {
                drafter.push_str(&format!(" + {head} head"));
            }
            out.push_str(&format!(",\"drafter\":{}", jq(&drafter)));
        }
        out.push_str(&facts.parts_member());
        out.push('}');
        return out;
    }
    let matrix = dt.and_then(|d| d.matrix).map(|d| {
        if facts.lbf16_weights && d == SynDataType::Bf16 {
            "LBF16"
        } else {
            dtype_label(d)
        }
    });
    let head = dt.and_then(|d| d.head).map(dtype_label);
    let mut weights = match (matrix, head) {
        // the opt-in FP8 readout matrix: the embedding table stays BF16
        (Some(m), Some(h)) if facts.lm_head.is_fp8() && h == "FP8" => format!(
            "{m} matrices, FP8 readout (--lm-head {}), BF16 embedding",
            facts.lm_head.name()
        ),
        (Some(m), Some(h)) if m != h => format!("{m} matrices, {h} embedding and readout"),
        (Some(m), _) => m.to_string(),
        // a family whose graphs are not described here: the engine's run flags are all we know
        (None, _) => {
            let base = if facts.fp8_weights {
                "FP8".to_string()
            } else if facts.fp8_moe_experts {
                "BF16 dense + FP8 routed MoE".to_string()
            } else if facts.lbf16_weights {
                "LBF16".to_string()
            } else {
                "BF16".to_string()
            };
            if facts.lm_head.is_fp8() {
                format!("{base}, FP8 readout (--lm-head {})", facts.lm_head.name())
            } else {
                base
            }
        }
    };
    if spec.fp8_quantized && !facts.fp8_weights && !facts.fp8_moe_experts && !facts.lbf16_weights {
        weights.push_str(" (FP8 checkpoint dequantised at load)");
    }
    let mut out = format!("{{\"weights\":{}", jq(&weights));
    if !spec.is_embedding {
        out.push_str(&format!(",\"lm_head\":{}", jq(facts.lm_head.name())));
    }
    // StepDtypes samples the key tensor (none: no full attention). A family whose graphs are not described
    // here runs what its load settled on.
    let own = if crate::verified::kv_is_fp8(facts.kv_dtype) { SynDataType::Fp8_143 } else { SynDataType::Bf16 };
    if let Some(kv) = dt.map_or(Some(own), |d| d.kv) {
        // With k8v4 the values are packed separately.
        let label = if crate::verified::kv_is_k8v4(facts.kv_dtype) {
            "FP8 K / INT4 V"
        } else if facts.fp8_values {
            "BF16 keys, FP8 values"
        } else {
            dtype_label(kv)
        };
        out.push_str(&format!(",\"kv\":{}", jq(label)));
    }
    if let Some(st) = dt.and_then(|d| d.state) {
        out.push_str(&format!(",\"state\":{}", jq(dtype_label(st))));
    }
    if let Some(m) = facts.drafter.as_ref().and_then(|d| d.matrix) {
        out.push_str(&format!(",\"drafter\":{}", jq(dtype_label(m))));
    }
    out.push('}');
    out
}

/// The model description (`model_desc`): what the model is and how it runs.
pub(super) fn model_desc_json(
    id: &str,
    checkpoint: &str,
    spec: &ModelSpec,
    n_ctx: u64,
    facts: &RunFacts,
    dt: Option<&StepDtypes>,
) -> String {
    let n_lin = spec.n_linear_layers();
    let n_full = spec.n_full_attention_layers();
    let mut out = format!(
        "{{\"v\":1,\"name\":{},\"checkpoint\":{},\"arch\":{},\"family\":{},\"kind\":{},\
         \"layers\":{},\"hidden\":{},\"attention\":{{\"full\":{n_full},\"linear\":{n_lin}}},\
         \"n_ctx\":{n_ctx},\"precision\":{}",
        jq(id),
        jq(checkpoint),
        jq(&spec.model_type),
        jq(&format!("{:?}", spec.family)),
        jq(if spec.is_moe() { "moe" } else { "dense" }),
        spec.n_layers,
        spec.hidden,
        precision_json(spec, facts, dt),
    );
    if spec.is_moe() {
        out.push_str(&format!(
            ",\"moe\":{{\"experts\":{},\"top_k\":{},\"expert_width\":{},\"form\":{}",
            spec.n_experts,
            spec.experts_per_tok,
            spec.moe_intermediate,
            jq(if facts.moe_routed {
                "routed"
            } else {
                "dense-masked"
            }),
        ));
        out.push_str(&format!(",\"placement\":{}}}", placement_json(spec, &facts.moe_slots, dt)));
    }
    let drafters: Vec<String> = facts
        .drafter
        .iter()
        .filter_map(|d| d.desc_name().map(jq))
        .collect();
    out.push_str(&format!(",\"drafters\":[{}]", drafters.join(",")));
    if let Some(d) = &facts.drafter {
        let ks: Vec<String> = d.draft_k.iter().map(u64::to_string).collect();
        out.push_str(&format!(
            ",\"drafter\":{{\"kind\":{},\"draft_k\":[{}],\"samples\":{}",
            jq(&d.kind),
            ks.join(","),
            d.samples
        ));
        if let Some(c) = &d.checkpoint {
            out.push_str(&format!(",\"checkpoint\":{}", jq(c)));
        }
        if let Some(t) = &d.tree {
            out.push_str(&format!(",\"tree\":{}", jq(t)));
        }
        out.push('}');
    }
    out.push_str(&format!(",\"features\":{{\"vision\":{}}}", facts.vision));
    if let Some(h) = facts.hbm_bytes {
        out.push_str(&format!(
            ",\"hbm_gb\":{{\"weights\":{:.3},\"kv\":{:.3},\"state\":{:.3},\"scratch\":{:.3},\"workspace\":{:.3}}}",
            h[0] as f64 / 1e9,
            h[1] as f64 / 1e9,
            h[2] as f64 / 1e9,
            h[3] as f64 / 1e9,
            h[4] as f64 / 1e9,
        ));
    }
    if !facts.from_engine {
        // not resident: this is the configuration the next load will use
        out.push_str(",\"planned\":true");
    }
    out.push('}');
    out
}

/// Cumulative timings of a request, as every stream chunk and the final message carry them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct Timings {
    /// Prompt tokens taken over from the previous request (prefix reuse), not prefilled.
    pub cache_n: u64,
    /// Prompt tokens this request prefilled: with `cache_n` they add up to the prompt.
    pub prompt_n: u64,
    /// The engine's prefill time: its own clock from the start of the prefill to the first token.
    pub prompt_ms: f64,
    /// Tokens generated so far, the first one included.
    pub predicted_n: u64,
    /// First token on the host to the newest launch's tokens on the host.
    pub predicted_ms: f64,
    /// Decode launches; `None` when the engine reports no launches (the field is left out).
    pub launches: Option<u64>,
    pub draft_n: u64,
    pub draft_n_accepted: u64,
    /// Host-sampled rows drawn from the card's top-64 shortlist, and rows read in full (left
    /// out when the engine sampled no row on the host).
    pub shortlist_rows: u64,
    pub full_rows: u64,
}

impl Timings {
    /// The prompt side of a request of `prompt` tokens of which `reused` were taken over: the
    /// verified split (`pc_reused_rows` + `pc_prefill_rows` == the prompt).
    pub fn of_prompt(prompt: u64, reused: u64) -> Self {
        Self {
            cache_n: crate::verified::pc_reused_rows(prompt, reused),
            prompt_n: crate::verified::pc_prefill_rows(prompt, reused),
            ..Self::default()
        }
    }

    pub fn json(&self) -> String {
        let mut out = format!(
            "{{\"cache_n\":{},\"prompt_n\":{},\"prompt_ms\":{:.2}",
            self.cache_n, self.prompt_n, self.prompt_ms
        );
        if self.prompt_ms > 0.0 && self.prompt_n > 0 {
            out.push_str(&format!(
                ",\"prompt_per_token_ms\":{:.3},\"prompt_per_second\":{:.2}",
                self.prompt_ms / self.prompt_n as f64,
                1e3 * self.prompt_n as f64 / self.prompt_ms
            ));
        }
        out.push_str(&format!(
            ",\"predicted_n\":{},\"predicted_ms\":{:.2}",
            self.predicted_n, self.predicted_ms
        ));
        if self.predicted_ms > 0.0 && self.predicted_n > 0 {
            out.push_str(&format!(
                ",\"predicted_per_token_ms\":{:.3},\"predicted_per_second\":{:.2}",
                self.predicted_ms / self.predicted_n as f64,
                1e3 * self.predicted_n as f64 / self.predicted_ms
            ));
        }
        if let Some(l) = self.launches {
            out.push_str(&format!(
                ",\"launches\":{l},\"draft_n\":{},\"draft_n_accepted\":{}",
                self.draft_n, self.draft_n_accepted
            ));
        }
        if self.shortlist_rows + self.full_rows > 0 {
            out.push_str(&format!(
                ",\"shortlist_rows\":{},\"full_rows\":{}",
                self.shortlist_rows, self.full_rows
            ));
        }
        out.push('}');
        out
    }
}

/// The `spec` section of a request that drafted: what the drafts did.
pub(super) fn spec_section_json(t: &Timings) -> Option<String> {
    if t.draft_n == 0 {
        return None;
    }
    let steps = t.launches.unwrap_or(0);
    let per_step = if steps > 0 {
        // decode tokens per launch: the first token came from the prefill's readout
        Some(t.predicted_n.saturating_sub(1) as f64 / steps as f64)
    } else {
        None
    };
    Some(format!(
        "{{\"drafted\":{},\"accepted\":{},\"rate\":{:.3},\"steps\":{steps},\"tok_per_step\":{}}}",
        t.draft_n,
        t.draft_n_accepted,
        t.draft_n_accepted as f64 / t.draft_n as f64,
        jopt(per_step, 3),
    ))
}

/// The `record` of a `live` event: the request's rolling numbers and the engine's `profile`.
pub(super) fn live_record_json(
    phase: &str,
    method: &str,
    sum: Option<&RequestSummary>,
    hbm_bytes: Option<[u64; 5]>,
    profile: Option<&str>,
) -> String {
    let mut out = format!("{{\"phase\":{},\"method\":{}", jq(phase), jq(method));
    if let Some(s) = sum {
        out.push_str(&format!(
            ",\"engine_method\":{},\"prompt_tokens\":{},\"gen_tokens\":{},\"launches\":{}",
            jq(&s.method),
            s.prompt_tokens
                .map_or("null".to_string(), |p| p.to_string()),
            s.gen_tokens,
            s.launches,
        ));
        out.push_str(&format!(
            ",\"decode_tok_s\":{},\"decode_tok_s_run\":{},\"ttft_ms\":{}",
            jopt(s.decode_tok_s, 2),
            jopt(s.decode_tok_s_run, 2),
            jopt(s.ttft_ms, 1),
        ));
        out.push_str(&format!(
            ",\"tok_per_launch\":{},\"ms_per_launch\":{},\"accept_rate\":{}",
            jopt(s.tok_per_launch, 3),
            jopt(s.ms_per_launch, 3),
            jopt(s.accept_rate, 3),
        ));
    }
    if let Some(h) = hbm_bytes {
        out.push_str(&format!(
            ",\"hbm\":{{\"weights_gb\":{:.3},\"kv_gb\":{:.3},\"state_gb\":{:.3},\"scratch_gb\":{:.3},\"other_gb\":{:.3}}}",
            h[0] as f64 / 1e9,
            h[1] as f64 / 1e9,
            h[2] as f64 / 1e9,
            h[3] as f64 / 1e9,
            h[4] as f64 / 1e9,
        ));
    }
    out.push_str(&format!(",\"profile\":{}}}", profile.unwrap_or("null")));
    out
}

/// The launch waterfall (`synapse::waterfall`): a reply of `GET /gaudium/waterfall`, or with
/// `event` set an event of the stream (`{"type":"waterfall",...}`).
pub(super) fn waterfall_json(w: &crate::synapse::waterfall::Snapshot, event: Option<&str>) -> String {
    let mut out = String::from("{");
    if let Some(t) = event {
        out.push_str(&format!("\"type\":{},", jq(t)));
    }
    out.push_str(&format!(
        "\"active\":{},\"source\":{},\"write_seq\":{},\"races\":{},\"lost\":{},\"passes\":{},\"frames\":[",
        w.active,
        jq(w.source),
        w.write_seq,
        w.races,
        w.lost,
        w.passes
    ));
    for (i, f) in w.frames.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let marks: Vec<String> = f.marks_ns.iter().map(u64::to_string).collect();
        out.push_str(&format!(
            "{{\"seq\":{},\"src_seq\":{},\"set\":{},\"t_start_ns\":{},\"t_last_ns\":{},\"t_reset_ns\":{},\"t_done_ns\":{},\"mme\":{},\"tpc\":{},\"edma\":{},\"samples\":{},\"race\":{},\"nic\":{},\"marks_ns\":[{}]}}",
            f.seq,
            f.src_seq,
            f.set,
            f.t_start_ns,
            f.t_last_ns,
            f.t_reset_ns,
            f.t_done_ns,
            f.mme,
            f.tpc,
            f.edma,
            f.samples,
            f.race,
            f.nic,
            marks.join(",")
        ));
    }
    out.push_str("]}");
    out
}

/// The `vision` section of a request's details: what its images and videos were, and where the
/// time before the first token went. `host_ms` is decoding and preparation on the host (before
/// the request took the card); the tower's times are inside the prefill (`prefill_ms`), and
/// `text_prefill_ms` is the prefill without them.
/// The `prefix_cache` object of `/props`: what the engine keeps to resume a prefill from, and
/// what its requests took over so far.
pub(super) fn prefix_json(
    p: &crate::engine::qwen3::prefix_cache::PrefixStats,
    monitor: Option<crate::engine::nemochonk::runtime::engine::PersistenceStats>,
    ram: Option<crate::cache_ram::CacheStats>,
) -> String {
    let mut out = format!(
        "{{\"positions\":{},\"position_bytes\":{},\"held_positions\":{},\"held_tokens\":{},\
         \"requests\":{},\"hits\":{},\"reused_tokens\":{},\
         \"last\":{{\"hit\":{},\"prompt_tokens\":{},\"reused_tokens\":{},\"common_tokens\":{}}}{}}}",
        p.slots,
        p.slot_bytes,
        p.held_positions,
        p.held_rows,
        p.requests,
        p.hits,
        p.reused_rows,
        p.last_reused_rows > 0,
        p.last_prompt_rows,
        p.last_reused_rows,
        p.last_lcp,
        p.files.map(|f| monitor.map_or(f, |m| m.files)).map_or(String::new(), |f| format!(",\"files\":{{\"saved\":{},\"saved_bytes\":{},\"skipped\":{}}}", f.saved, f.saved_bytes, f.skipped)),
    );
    if let Some(m) = monitor {
        let entries = ram.map_or(m.disk_entries, |r| r.entries);
        let r = ram.unwrap_or_default();
        out.pop();
        out.push_str(&format!(
            r#","lookup_attempts":{},"lookup_hits":{},"lookup_hit_rate":{:.6},"lookup_accepted_tokens":{},"mixed_depth_draft_batches":{},"peak_wave_depth":{},"peak_decode_lanes":{}"#,
            m.lookup_attempts, m.lookup_hits, m.lookup_hits as f64 / m.lookup_attempts.max(1) as f64,
            m.lookup_accepted_tokens, m.mixed_depth_draft_batches, m.peak_wave_depth, m.peak_decode_lanes,
        ));
        out.push_str(&format!(
            ",\"ram_bytes\":{},\"disk_bytes\":{},\"hits_local\":{},\"hits_ram\":{},\"hits_disk\":{},\
             \"restore_ms\":{:.3},\"evictions\":{},\"prefix_tree_entries\":{},\"disk_entries\":{},\
             \"rollbacks\":{},\"queue_depth\":{},\"dropped_writes\":{},\"coalesced_waiters\":{},\
             \"capture_total_rows\":{},\"capture_delta_rows\":{},\"capture_reused_base_rows\":{},\
             \"parent_read_bytes\":{},\"parent_read_passes\":{},\"capture_d2h_ms\":{:.6},\"capture_d2h_gbps\":{:.6},\"restore_h2d_ms\":{:.6},\
             \"restore_h2d_gbps\":{:.6},\"prewarm_compiled_entries\":{},\"catalog_entries\":{}}}",
            r.held_bytes, m.disk_bytes, m.hits_local, m.hits_ram, m.hits_disk, m.restore_ms,
            r.evictions, entries, m.disk_entries, m.rollbacks, m.queue_depth, m.dropped_writes,
            m.coalesced_waiters, m.capture_total_rows, m.capture_delta_rows, m.capture_reused_base_rows,
            m.parent_read_bytes, m.parent_read_passes, m.capture_d2h_ms, m.capture_d2h_gbps, m.restore_h2d_ms, m.restore_h2d_gbps,
            m.prewarm_compiled_entries, m.catalog_entries,
        ));
    }
    out
}

/// The `cache_ram` object of `/props`: the store's budget and what it holds, its counters, and
/// (while an engine with a host tier is on the card) the measured rates the restore rule uses
/// and what an entry costs.
pub fn cache_ram_json(
    st: &crate::cache_ram::CacheStats,
    facts: Option<&crate::engine::qwen3::host_tier::TierFacts>,
    snapshots: Option<crate::cache_ram::SnapshotStats>,
) -> String {
    let mut out = format!(
        "{{\"budget_bytes\":{},\"held_bytes\":{},\"entries\":{},\"held_tokens\":{},\"held_positions\":{},\
         \"saves\":{},\"save_bytes\":{},\"save_ms\":{:.1},\"restores\":{},\"restore_bytes\":{},\"restore_ms\":{:.1},\
         \"evictions\":{},\"dropped_positions\":{},\"refused\":{},\"yielded\":{},\"saves_given_up\":{},\"restores_given_up\":{}",
        st.budget_bytes,
        st.held_bytes,
        st.entries,
        st.held_rows,
        st.held_states,
        st.saves,
        st.save_bytes,
        st.save_s * 1e3,
        st.restores,
        st.restore_bytes,
        st.restore_s * 1e3,
        st.evictions,
        st.dropped_states,
        st.refused,
        st.yielded,
        st.late_saves,
        st.late_restores,
    );
    if let Some(s) = snapshots {
        out.push_str(&format!(
            ",\"snapshots\":{{\"hits\":{},\"prefetched_hits\":{},\"misses\":{},\"restored_tokens\":{},\
             \"restore_bytes\":{},\"restore_ms\":{:.3},\"restore_gbps\":{:.6}}}",
            s.hits, s.prefetched_hits, s.misses, s.restored_tokens, s.restore_bytes, s.restore_ms, s.restore_gbps(),
        ));
    }
    if let Some(f) = facts {
        out.push_str(&format!(
            ",\"engine\":{{\"bytes_per_token\":{},\"bytes_per_position\":{},\"drafter_ring_bytes\":{},\
             \"to_host_bytes_per_s\":{},\"to_device_bytes_per_s\":{},\"prefill_tokens_per_s\":{},\
             \"last\":{}}}",
            f.bytes_per_row,
            f.bytes_per_state,
            f.ring_bytes,
            f.rates.to_host,
            f.rates.to_device,
            f.rates.prefill_rows,
            tier_json(&f.last),
        ));
    }
    out.push('}');
    out
}

/// What the host tier did for one request: `tier` and the copies it made.
pub fn tier_json(t: &crate::engine::qwen3::host_tier::TierReport) -> String {
    format!(
        "{{\"tier\":\"{}\",\"restore_ms\":{:.2},\"restore_bytes\":{},\"restore_tokens\":{},\"save_ms\":{:.2},\"save_bytes\":{}}}",
        t.tier.name(),
        t.restore_ms,
        t.restore_bytes,
        t.restore_rows,
        t.save_ms,
        t.save_bytes,
    )
}

/// What prefix parking did for one request: the copies it made on the card.
pub fn park_json(p: &crate::engine::qwen3::park_tier::ParkReport) -> String {
    format!(
        "{{\"restored\":{},\"restore_ms\":{:.3},\"restore_bytes\":{},\"restore_tokens\":{},\"restore_skipped_tiles\":{},\"parked\":{},\"park_ms\":{:.3},\"park_bytes\":{},\"copy\":\"{}\",\"submit_ms\":{:.3},\"wait_ms\":{:.3}}}",
        p.restored,
        p.restore_ms,
        p.restore_bytes,
        p.restore_rows,
        p.restore_skipped_tiles,
        p.parked,
        p.park_ms,
        p.park_bytes,
        if !(p.restored || p.parked) {
            "none"
        } else if p.edma {
            "edma"
        } else {
            "d2d"
        },
        p.submit_ms,
        p.wait_ms,
    )
}

/// Where the reused rows of a request came from when the engine reports no host tier: the
/// device when any were reused.
pub fn tier_name(
    report: Option<&crate::engine::qwen3::host_tier::TierReport>,
    reused: u64,
) -> &'static str {
    use crate::engine::qwen3::host_tier::Tier;
    report.map_or(Tier::of(false, reused), |r| r.tier).name()
}

pub fn vision_section_json(
    c: &crate::vision::media::MediaCounts,
    host_ms: f64,
    tower: Option<&crate::vision::VisionReport>,
    prefill_ms: f64,
) -> String {
    let mut out = format!(
        "{{\"images\":{},\"videos\":{},\"frames\":{},\"inputs\":{},\"patches\":{},\"tokens\":{},\"host_ms\":{host_ms:.1}",
        c.images, c.videos, c.frames, c.inputs, c.patches, c.tokens
    );
    if let Some(v) = tower {
        let in_prefill = v.prep_ms + v.encode_ms + v.compile_ms + v.rope_ms;
        out.push_str(&format!(
            ",\"upload_ms\":{:.1},\"tower_ms\":{:.1},\"compile_ms\":{:.1},\"rope_ms\":{:.1},\"rope_rows\":{},\
             \"text_prefill_ms\":{:.1},\"reused_images\":{}",
            v.prep_ms,
            v.encode_ms,
            v.compile_ms,
            v.rope_ms,
            v.rope_rows,
            (prefill_ms - in_prefill).max(0.0),
            v.reused_images,
        ));
    }
    out.push('}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json;

    #[test]
    fn cache_ram_snapshot_stats_are_additive_and_weighted_by_elapsed_time() {
        let cache = crate::cache_ram::SharedCache::new(4 << 20, 0, false, false);
        assert_eq!(cache.snapshot_stats().restore_gbps(), 0.0);
        cache.record_snapshot_miss();
        cache.record_snapshot_hit(32, 4_000_000, 1.0, true);
        cache.record_snapshot_hit(64, 6_000_000, 3.0, false);
        let props = |snap| json::parse_json(&cache_ram_json(&cache.stats(), None, snap)).unwrap();
        let plain = props(None);
        assert!(plain.get("snapshots").is_none());
        let full = props(Some(cache.snapshot_stats()));
        for key in ["budget_bytes", "held_bytes", "restores", "restore_bytes", "restore_ms"] {
            assert_eq!(plain.get(key).unwrap().as_f64(), full.get(key).unwrap().as_f64());
        }
        let s = full.get("snapshots").unwrap();
        assert_eq!(s.get("hits").unwrap().as_u64(), Some(2));
        assert_eq!(s.get("prefetched_hits").unwrap().as_u64(), Some(1));
        assert_eq!(s.get("misses").unwrap().as_u64(), Some(1));
        assert_eq!(s.get("restored_tokens").unwrap().as_u64(), Some(96));
        assert_eq!(s.get("restore_bytes").unwrap().as_u64(), Some(10_000_000));
        assert_eq!(s.get("restore_ms").unwrap().as_f64(), Some(4.0));
        assert_eq!(s.get("restore_gbps").unwrap().as_f64(), Some(2.5));
    }

    fn dspine(ks: &[u64]) -> DrafterFacts {
        DrafterFacts {
            kind: "dspine".into(),
            draft_k: ks.to_vec(),
            samples: true,
            tree: None,
            matrix: Some(SynDataType::Bf16),
            checkpoint: Some("Model-DSpine-b16".into()),
        }
    }

    fn spec_27b(fp8: bool) -> ModelSpec {
        let mut spec = ModelSpec::from_config_json(
            r#"{"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
              "text_config": {"model_type": "qwen3_5_text", "hidden_size": 5120,
                "intermediate_size": 17408, "num_hidden_layers": 64, "num_attention_heads": 24,
                "num_key_value_heads": 4, "head_dim": 256, "vocab_size": 248320,
                "rms_norm_eps": 1e-6, "full_attention_interval": 4, "linear_num_key_heads": 16,
                "linear_num_value_heads": 48, "linear_key_head_dim": 128,
                "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25}}}"#,
        )
        .unwrap();
        spec.fp8_weights = fp8;
        spec
    }

    #[test]
    fn method_labels_follow_the_drafter_and_the_request() {
        assert_eq!(method_label(None, false), "0");
        assert_eq!(method_label(None, true), "0");
        assert_eq!(method_label(Some(&dspine(&[15, 7])), false), "ds-ap");
        assert_eq!(method_label(Some(&dspine(&[15, 7])), true), "ds-ap");
        assert_eq!(method_label(Some(&dspine(&[15])), false), "ds15p");
        let mut df = dspine(&[7]);
        df.kind = "dflash2".into();
        assert_eq!(method_label(Some(&df), false), "df7p");
        let mut mtp = dspine(&[4]);
        mtp.kind = "mtp".into();
        mtp.samples = false;
        assert_eq!(method_label(Some(&mtp), false), "4");
        assert_eq!(method_label(Some(&mtp), true), "0", "a greedy-only drafter");
        mtp.draft_k = vec![8, 5, 4, 3, 2];
        assert_eq!(method_label(Some(&mtp), false), "adaptive");

        assert_eq!(
            method_set(Some(&dspine(&[15, 7]))),
            ("ds-ap".into(), "ds-ap".into(), "ds-ap".into(), vec![])
        );
        assert_eq!(
            method_set(Some(&mtp)),
            (
                "adaptive".into(),
                "0".into(),
                "adaptive,0".into(),
                vec!["adaptive".to_string()]
            )
        );
        assert_eq!(method_set(None).2, "0");
    }

    #[test]
    fn selectable_methods_add_off_for_a_drafter() {
        let ids = |d: Option<&DrafterFacts>| selectable_methods(d);
        // DSpine samples too: one method, and off beside it
        assert_eq!(ids(Some(&dspine(&[15, 7]))), ["ds-ap", "0"]);
        // a greedy-only drafter: its sampled label is already `0`, listed once
        let mut mtp = dspine(&[4]);
        mtp.kind = "mtp".into();
        mtp.samples = false;
        assert_eq!(ids(Some(&mtp)), ["4", "0"]);
        // an id with commas stays whole
        let mut other = dspine(&[1, 3, 7]);
        other.kind = "dflash2+mtpgate".into();
        assert_eq!(ids(Some(&other)), ["dflash2+mtpgate:1,3,7", "0"]);
        // no drafter: only the plain decode
        assert_eq!(ids(None), ["0"]);
    }

    #[test]
    fn aseq_has_one_digit_per_launch_and_sums_to_the_decode_tokens() {
        let rec = |emitted: u16, accepted: u16| LaunchRec {
            decode_ms: 0.0,
            emitted,
            drafted: 15,
            accepted,
        };
        // the last launch accepted 6 drafts but the budget cut it after 2 tokens
        let log = [rec(1, 0), rec(16, 15), rec(8, 7), rec(40, 31), rec(2, 6)];
        let s = aseq(&log);
        assert_eq!(s, "0f7v1");
        assert_eq!(s.len(), log.len());
        let bars: u32 = s.chars().take(3).map(|c| c.to_digit(32).unwrap() + 1).sum();
        assert_eq!(bars, 1 + 16 + 8);
        assert_eq!(aseq(&[]), "");
    }

    #[test]
    fn keep_launches_cuts_the_log_at_the_last_kept_token() {
        let rec = |emitted: u16| LaunchRec {
            decode_ms: 0.0,
            emitted,
            drafted: 15,
            accepted: emitted.saturating_sub(1),
        };
        let sum = |emitted: &[u16]| RequestSummary {
            log: emitted.iter().map(|&e| rec(e)).collect(),
            launches: emitted.len() as u64,
            gen_tokens: 1 + emitted.iter().map(|&e| u64::from(e)).sum::<u64>(),
            ..RequestSummary::default()
        };
        let emitted = |s: &RequestSummary| s.log.iter().map(|l| l.emitted).collect::<Vec<_>>();
        // the stop came inside the second launch, which ran 16 tokens; a third ran past the flag
        let mut s = sum(&[16, 16, 10]);
        assert!(keep_launches(&mut s, 21));
        assert_eq!((emitted(&s), s.launches, s.gen_tokens), (vec![16, 5], 2, 22));
        assert_eq!(aseq(&s.log), "f4");
        // one token per launch: the steps are the kept decode tokens
        let mut s = sum(&[1; 26]);
        assert!(keep_launches(&mut s, 16));
        assert_eq!((s.log.len(), s.launches, s.gen_tokens), (16, 16, 17));
        // a stop at the prefill's token keeps no launch
        let mut s = sum(&[4, 4]);
        assert!(keep_launches(&mut s, 0));
        assert_eq!((s.log.len(), s.launches, s.gen_tokens), (0, 0, 1));
        // a stop at a launch's last token keeps that launch whole
        let mut s = sum(&[4, 4, 4]);
        assert!(keep_launches(&mut s, 8));
        assert_eq!(emitted(&s), vec![4, 4]);
        // a log shorter than the kept tokens (its cap) is left whole
        let mut s = sum(&[4, 4]);
        let before = s.clone();
        assert!(!keep_launches(&mut s, 9));
        assert_eq!(s, before);
    }

    #[test]
    fn model_description_states_the_run_precision_and_the_drafter() {
        let spec = spec_27b(true);
        let dt = crate::engine::qwen3_traffic::step_dtypes(&spec).unwrap();
        let facts = RunFacts {
            from_engine: true,
            fp8_weights: true,
            fp8_moe_experts: false,
            lbf16_weights: false,
            lm_head: Default::default(),
            moe_routed: false,
            moe_slots: MoeSlots::default(),
            kv_dtype: crate::verified::KvDtype::KvBf16,
            fp8_values: false,
            indexer_kv_dtype: None,
            drafter: Some(dspine(&[15, 7])),
            parts: Vec::new(),
            vision: false,
            hbm_bytes: Some([
                40_000_000_000,
                9_000_000_000,
                2_000_000_000,
                1_000_000_000,
                500_000_000,
            ]),
        };
        let v = json::parse_json(&model_desc_json(
            "Qwen3.8-27B-FP8",
            "Qwen3.8-27B-FP8",
            &spec,
            131072,
            &facts,
            Some(&dt),
        ))
        .expect("valid JSON");
        let s = |k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);
        assert_eq!(s("kind").as_deref(), Some("dense"));
        assert_eq!(s("arch").as_deref(), Some("qwen3_5"));
        assert_eq!(v.get("n_ctx").and_then(|x| x.as_u64()), Some(131072));
        let att = v.get("attention").unwrap();
        assert_eq!(att.get("full").and_then(|x| x.as_u64()), Some(16));
        assert_eq!(att.get("linear").and_then(|x| x.as_u64()), Some(48));
        let p = v.get("precision").unwrap();
        let w = p.get("weights").and_then(|x| x.as_str()).unwrap();
        assert!(
            w.starts_with("FP8 "),
            "the first word names the matrices: {w}"
        );
        assert!(w.contains("BF16 embedding"));
        assert_eq!(p.get("kv").and_then(|x| x.as_str()), Some("BF16"));
        assert_eq!(p.get("state").and_then(|x| x.as_str()), Some("F32"));
        assert_eq!(p.get("drafter").and_then(|x| x.as_str()), Some("BF16"));
        let d = v.get("drafters").and_then(|x| x.as_array()).unwrap();
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].as_str(), Some("dspine"));
        assert!(v.get("moe").is_none());
        assert!(v.get("planned").is_none());
        assert!(v.get("hbm_gb").is_some());

        // not resident, no drafter, BF16 run of an FP8 checkpoint
        let mut spec_b = spec_27b(false);
        spec_b.fp8_quantized = true;
        let dt_b = crate::engine::qwen3_traffic::step_dtypes(&spec_b).unwrap();
        let planned = RunFacts {
            from_engine: false,
            fp8_weights: false,
            fp8_moe_experts: false,
            lbf16_weights: false,
            lm_head: Default::default(),
            moe_routed: false,
            moe_slots: MoeSlots::default(),
            kv_dtype: crate::verified::KvDtype::KvBf16,
            fp8_values: false,
            indexer_kv_dtype: None,
            drafter: None,
            parts: Vec::new(),
            vision: false,
            hbm_bytes: None,
        };
        let v = json::parse_json(&model_desc_json(
            "m",
            "m",
            &spec_b,
            4096,
            &planned,
            Some(&dt_b),
        ))
        .unwrap();
        assert_eq!(v.get("planned").and_then(|x| x.as_bool()), Some(true));
        assert_eq!(
            v.get("drafters").and_then(|x| x.as_array()).unwrap().len(),
            0
        );
        assert!(v.get("drafter").is_none() && v.get("hbm_gb").is_none());

        // an FP8 K/V load: the description follows the load's cache setting, not the checkpoint
        let fp8_kv = RunFacts {
            kv_dtype: crate::verified::KvDtype::KvFp8,
            ..facts.clone()
        };
        let dt8 = crate::engine::qwen3_traffic::step_dtypes(&run_spec(&spec, &fp8_kv)).unwrap();
        let v8 = json::parse_json(&model_desc_json(
            "m",
            "m",
            &spec,
            131072,
            &fp8_kv,
            Some(&dt8),
        ))
        .unwrap();
        let p8 = v8.get("precision").unwrap();
        assert_eq!(p8.get("kv").and_then(|x| x.as_str()), Some("FP8"));
        // the opt-in FP8 readout matrix is named with its row-scale rule
        let lm8 = RunFacts {
            lm_head: crate::engine::lm_head::LmHeadPrecision::Fp8Amax,
            ..facts.clone()
        };
        let dtl = crate::engine::qwen3_traffic::step_dtypes(&run_spec(&spec, &lm8)).unwrap();
        assert_eq!(dtl.head, Some(SynDataType::Fp8_143));
        let vl = json::parse_json(&model_desc_json("m", "ckpt", &spec, 4096, &lm8, Some(&dtl))).unwrap();
        assert_eq!(
            vl.get("precision").and_then(|p| p.get("weights")).and_then(|x| x.as_str()),
            Some("FP8 matrices, FP8 readout (--lm-head fp8-amax), BF16 embedding")
        );
        assert_eq!(
            p8.get("weights").and_then(|x| x.as_str()),
            p.get("weights").and_then(|x| x.as_str())
        );
        let w = v
            .get("precision")
            .and_then(|p| p.get("weights"))
            .and_then(|x| x.as_str())
            .unwrap();
        assert!(w.starts_with("BF16") && w.contains("dequantised"));
        assert!(v.get("precision").unwrap().get("drafter").is_none());

        // Hybrid MoE FP8 (no qwen3_traffic StepDtypes, e.g. Qwen4-MoE): distinct word and readout
        let hybrid = RunFacts {
            from_engine: true,
            fp8_weights: false,
            fp8_moe_experts: true,
            lbf16_weights: false,
            lm_head: crate::engine::lm_head::LmHeadPrecision::Fp8,
            moe_routed: true,
            moe_slots: MoeSlots::default(),
            kv_dtype: crate::verified::KvDtype::KvBf16,
            fp8_values: false,
            indexer_kv_dtype: None,
            drafter: None,
            parts: Vec::new(),
            vision: false,
            hbm_bytes: None,
        };
        assert_eq!(precision_word(&hybrid), "hybrid-moe-fp8");
        let kept = RunFacts { fp8_weights: true, ..hybrid.clone() };
        assert_eq!(precision_word(&kept), "fp8-all");
        let vh = json::parse_json(&model_desc_json("q4", "q4", &spec_b, 4096, &hybrid, None)).unwrap();
        assert_eq!(
            vh.get("precision").and_then(|p| p.get("weights")).and_then(|x| x.as_str()),
            Some("BF16 dense + FP8 routed MoE, FP8 readout (--lm-head fp8)")
        );
    }

    #[test]
    fn muse_glimmer_lbf16_reports_the_cache_independently_of_the_matrices() {
        let spec = ModelSpec::from_config_json(&crate::engine::muse_glimmer::tests::glimmer_15_config()).unwrap();
        let lbf16 = RunFacts {
            from_engine: true,
            fp8_weights: false,
            fp8_moe_experts: false,
            lbf16_weights: true,
            lm_head: Default::default(),
            moe_routed: false,
            moe_slots: MoeSlots::default(),
            kv_dtype: crate::verified::KvDtype::KvBf16,
            fp8_values: false,
            indexer_kv_dtype: None,
            drafter: None,
            parts: Vec::new(),
            vision: false,
            hbm_bytes: None,
        };
        for (word, label) in [("bf16", "BF16"), ("bf16-fp8", "BF16 keys, FP8 values"), ("fp8", "FP8")] {
            let (kv_dtype, values) = crate::core::kv_cache::parse_kv_cache(word).unwrap();
            for from_engine in [false, true] {
                let facts = RunFacts { from_engine, kv_dtype, fp8_values: values == Some(true), ..lbf16.clone() };
                assert_eq!((precision_word(&facts), facts.kv_name()), ("lbf16", word));
                let run = run_spec(&spec, &facts);
                assert_eq!((run.kv_dtype, crate::engine::fp8_values(&run)), (kv_dtype, values == Some(true)));
                let v = json::parse_json(&model_desc_json("mg", "mg", &spec, 4096, &facts, None)).unwrap();
                let precision = v.get("precision").unwrap();
                assert_eq!(precision.get("weights").and_then(|x| x.as_str()), Some("LBF16"));
                assert_eq!(precision.get("kv").and_then(|x| x.as_str()), Some(label));
            }
        }
    }

    #[test]
    fn timings_and_sections_leave_out_what_was_not_measured() {
        let t = Timings {
            cache_n: 0,
            prompt_n: 100,
            prompt_ms: 50.0,
            predicted_n: 41,
            predicted_ms: 400.0,
            launches: Some(10),
            draft_n: 110,
            draft_n_accepted: 30,
            ..Timings::default()
        };
        let v = json::parse_json(&t.json()).unwrap();
        assert!(v.get("shortlist_rows").is_none() && v.get("full_rows").is_none());
        // host-sampled rows: both counts appear, a fallback row among the full ones
        let sampled = Timings {
            shortlist_rows: 37,
            full_rows: 4,
            ..t
        };
        let v = json::parse_json(&sampled.json()).unwrap();
        assert_eq!(v.get("shortlist_rows").and_then(|x| x.as_u64()), Some(37));
        assert_eq!(v.get("full_rows").and_then(|x| x.as_u64()), Some(4));
        assert_eq!(v.get("launches").and_then(|x| x.as_u64()), Some(10));
        assert_eq!(v.get("draft_n_accepted").and_then(|x| x.as_u64()), Some(30));
        assert!(
            (v.get("prompt_per_second").and_then(|x| x.as_f64()).unwrap() - 2000.0).abs() < 1e-6
        );
        let s = json::parse_json(&spec_section_json(&t).unwrap()).unwrap();
        assert_eq!(s.get("drafted").and_then(|x| x.as_u64()), Some(110));
        assert!((s.get("tok_per_step").and_then(|x| x.as_f64()).unwrap() - 4.0).abs() < 1e-9);
        assert!((s.get("rate").and_then(|x| x.as_f64()).unwrap() - 30.0 / 110.0).abs() < 1e-3);

        // an engine without a launch feed, before the first token
        let t0 = Timings {
            prompt_n: 100,
            ..Timings::default()
        };
        let v = json::parse_json(&t0.json()).unwrap();
        for absent in [
            "launches",
            "draft_n",
            "shortlist_rows",
            "prompt_per_second",
            "predicted_per_second",
        ] {
            assert!(v.get(absent).is_none(), "{absent}");
        }
        assert!(
            spec_section_json(&t0).is_none(),
            "a request that drafted nothing has no spec section"
        );

        let rec = json::parse_json(&live_record_json("decode", "0", None, None, None)).unwrap();
        assert!(rec.get("decode_tok_s").is_none() && rec.get("hbm").is_none());
        assert!(matches!(rec.get("profile"), Some(json::JsonValue::Null)));
    }

    #[test]
    fn the_expert_placement_says_what_is_on_the_card_and_what_in_host_memory() {
        use crate::verified::{MpPlan, MsPlan};
        let spec = crate::engine::moe::tests::qwen36_moe_spec();
        let of = |ms: MoeSlots, b: u64| {
            let dt = StepDtypes { matrix: None, head: None, kv: None, state: None, mlp_bytes: b };
            placement_json(&spec, &ms, Some(&dt))
        };
        assert_eq!(of(MoeSlots::default(), 64_000_000_000), r#"{"mode":"card","card_gb":64.00,"host_gb":0.00}"#);
        let packed = MoeSlots { pack: MpPlan::MpPacked(2), ..Default::default() };
        assert_eq!(
            of(packed, 62_000_000_000),
            r#"{"mode":"card","card_gb":62.00,"host_gb":0.00,"packed_layers":2}"#
        );
        // two spilled layers of 100 BF16 slots; every packed layer's slots hold codes
        let spill = MoeSlots { plan: MsPlan::MsSpill(2, 100), ..Default::default() };
        let v = of(spill, 60_000_000_000);
        assert!(v.starts_with(r#"{"mode":"hybrid","card_gb":60.00,"host_gb":3.22,"layers":[["#), "{v}");
        assert!(v.ends_with(r#",100]],"cache":{"on":true,"policy":"lru","gate":true}}"#), "{v}");
        let both = MoeSlots { pack: MpPlan::MpPacked(40), ..spill };
        assert!(of(both, 30_000_000_000).contains(r#""host_gb":1.61,"packed_layers":40,"#));
    }
}
