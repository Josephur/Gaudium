//! Safe Rust FFI wrapper over Rattle's NemoChonk `params.json` parser (`gr_nemochonk_params`).
//!
//! Geometry and format validation only — zero coupling to chat/text modules.
use crate::json::{message, Parsed, Text};

#[repr(C)]
#[derive(Clone, Copy)]
struct RawNode {
    what: u64,
    at: u64,
}

impl RawNode {
    fn kind(self) -> u8 {
        self.what as u8
    }

    fn string<'a>(self, input: Text<'a>, text: &'a [u8]) -> &'a str {
        let from = if self.what as u8 == 6 { Text::Bytes(text) } else { input };
        from.get(self.at as usize, (self.what >> 8) as usize)
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcBlock {
    pub block_idx: usize,
    pub mixer_sublayer_idx: usize,
    pub ffn_sublayer_idx: usize,
    pub has_ffn_sublayer: bool,
    pub mixer: u8,
    pub ffn: u8,
    pub dsa_sharing: u8,
    pub indexer_source_block: usize,
    pub has_indexer_source: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcGdp {
    pub n_qk_heads: u64,
    pub n_v_heads: u64,
    pub qk_head_dim: u64,
    pub v_head_dim: u64,
    pub conv_kernel_size: u64,
    pub num_householder: u64,
    pub has_decay_lower_bound: bool,
    pub decay_lower_bound: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcDsa {
    pub topk: u64,
    pub n_heads: u64,
    pub head_dim: u64,
    pub norm_eps: f64,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
    pub has_sharing: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMoe {
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    pub num_shared_experts: u64,
    pub expert_hidden_dim: u64,
    pub expert_latent_dim: u64,
    pub routed_scale: f64,
    pub router_bias_space: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcWideResidual {
    pub num_residuals: u64,
    pub write_init_scale: f64,
    pub retention_init: f64,
    pub max_forget: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcQuant {
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcVision {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub hidden_size: u64,
    pub intermediate_size: u64,
    pub num_hidden_layers: u64,
    pub num_attention_heads: u64,
    pub image_size: u64,
    pub max_image_size: u64,
    pub patch_size: u64,
    pub spatial_merge_size: u64,
    pub rope_theta: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct NcMtp {
    pub n_layers: u64,
    pub depth: u64,
    pub shortcut_moe: bool,
    pub dsa: NcDsa,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NcErr {
    code: u8,
    ctx: u8,
    key: u8,
    sym: u8,
    node: RawNode,
    node_idx: usize,
    a: u64,
    b: u64,
    c: u64,
    f: f64,
}

#[repr(C)]
struct Answer {
    parsed: Parsed,
    err: NcErr,
    dim: u64,
    n_layers: u64,
    n_blocks: usize,
    n_sharing: usize,
    head_dim: u64,
    hidden_dim: u64,
    n_heads: u64,
    n_kv_heads: u64,
    rope_theta: f64,
    norm_eps: f64,
    vocab_size: u64,
    max_position_embeddings: u64,
    squared_relu_tanh_clamp_scale: f64,
    unemb_logits_in_fp32: bool,
    hybrid_layer_pattern: RawNode,
    gdp: NcGdp,
    dsa: NcDsa,
    moe: NcMoe,
    wide_residual: NcWideResidual,
    has_quantization: bool,
    quantization: NcQuant,
    has_vision: bool,
    vision: NcVision,
    has_mtp: bool,
    mtp: NcMtp,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_nemochonk_params(
        b: *const u8,
        n: usize,
        utf8: bool,
        max_layers: u64,
        nodes: *mut RawNode,
        nodes_room: usize,
        text: *mut u8,
        text_room: usize,
        sharing_out: *mut u8,
        sharing_room: usize,
        blocks_out: *mut NcBlock,
        blocks_room: usize,
        out: *mut Answer,
    );
}

/// Validated NemoChonk `params.json` output returned from Rattle.
pub struct ParsedNemoParams {
    pub dim: u64,
    pub n_sublayers: usize,
    pub head_dim: u64,
    pub hidden_dim: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub rope_theta: f64,
    pub norm_eps: f64,
    pub vocab_size: u64,
    pub max_position_embeddings: u64,
    pub squared_relu_tanh_clamp_scale: f64,
    pub unemb_logits_in_fp32: bool,
    pub hybrid_layer_pattern: String,
    pub gdp: NcGdp,
    pub dsa: NcDsa,
    pub dsa_sharing: Option<Vec<u8>>,
    pub moe: NcMoe,
    pub wide_residual: NcWideResidual,
    pub quantization: Option<NcQuant>,
    pub vision: Option<NcVision>,
    pub mtp: Option<NcMtp>,
    pub blocks: Vec<NcBlock>,
}

/// Parses and validates a NemoChonk `params.json` string in Rattle with proven layer bounds.
// TODO(rusty-bends-overhaul): no buffer is read past the lengths counted and bounded by `gr_nemochonk_params`.
pub fn parse_params(json: &str, max_layers: u64) -> Result<ParsedNemoParams, String> {
    parse_params_inner(json.as_bytes(), true, Text::Checked(json), max_layers)
}

/// Parses and validates arbitrary raw bytes (including potentially invalid UTF-8) through
/// `gr_nemochonk_params(..., utf8 = false, ...)` so callers and fuzz tests can exercise the
/// FFI UTF-8 validation boundary directly.
pub fn parse_params_bytes(bytes: &[u8], max_layers: u64) -> Result<ParsedNemoParams, String> {
    parse_params_inner(bytes, false, Text::of(bytes), max_layers)
}

fn parse_params_inner(
    bytes: &[u8],
    utf8: bool,
    input: Text<'_>,
    max_layers: u64,
) -> Result<ParsedNemoParams, String> {
    let mut nodes = Vec::<RawNode>::with_capacity(bytes.len() / 4 + 16);
    let mut text = Vec::<u8>::with_capacity(bytes.len());
    let mut sharing = Vec::<u8>::with_capacity(128);
    let mut blocks = Vec::<NcBlock>::with_capacity(128);
    loop {
        // SAFETY: `Answer` consists strictly of primitive integers, floats, bools, and C structs of them.
        let mut a: Answer = unsafe { std::mem::zeroed() };
        // SAFETY: Rattle reads `bytes` and writes at most each buffer's capacity and `a` during the call only.
        unsafe {
            gr_nemochonk_params(
                bytes.as_ptr(),
                bytes.len(),
                utf8,
                max_layers,
                nodes.as_mut_ptr(),
                nodes.capacity(),
                text.as_mut_ptr(),
                text.capacity(),
                sharing.as_mut_ptr(),
                sharing.capacity(),
                blocks.as_mut_ptr(),
                blocks.capacity(),
                &mut a,
            );
        }
        if a.parsed.wrong.code != 0 {
            return Err(format!(
                "params.json: json parse error at byte {}: {}",
                a.parsed.wrong.offset,
                message(&a.parsed.wrong)
            ));
        }
        if a.parsed.n_nodes > nodes.capacity() || a.parsed.n_text > text.capacity() {
            nodes.reserve(a.parsed.n_nodes);
            text.reserve(a.parsed.n_text);
            continue;
        }
        // SAFETY: Rattle had room for `n_nodes` and `n_text` and initialized both prefixes.
        unsafe {
            nodes.set_len(a.parsed.n_nodes);
            text.set_len(a.parsed.n_text);
        }
        if a.err.code == 255 {
            let need_sh = a.n_sharing.max(a.n_layers as usize);
            let need_bl = a.n_blocks.max(a.n_sharing).max(a.n_layers as usize);
            let mut grew = false;
            if need_sh > sharing.capacity() {
                sharing.reserve(need_sh - sharing.len());
                grew = true;
            }
            if need_bl > blocks.capacity() {
                blocks.reserve(need_bl - blocks.len());
                grew = true;
            }
            if !grew {
                return Err("params.json: output buffer capacity exhausted".into());
            }
            nodes.clear();
            text.clear();
            continue;
        }
        if a.err.code != 0 {
            return Err(format_err(&a.err, max_layers, &nodes, input, &text));
        }
        assert!(a.n_blocks <= blocks.capacity());
        assert!(!a.dsa.has_sharing || a.n_sharing <= sharing.capacity());
        // SAFETY: Rattle succeeded with room for `n_blocks` and (if present) `n_sharing`.
        unsafe {
            blocks.set_len(a.n_blocks);
            if a.dsa.has_sharing {
                sharing.set_len(a.n_sharing);
            }
        }
        let pattern = a.hybrid_layer_pattern.string(input, &text).to_owned();
        return Ok(ParsedNemoParams {
            dim: a.dim,
            n_sublayers: a.n_layers as usize,
            head_dim: a.head_dim,
            hidden_dim: a.hidden_dim,
            n_heads: a.n_heads,
            n_kv_heads: a.n_kv_heads,
            rope_theta: a.rope_theta,
            norm_eps: a.norm_eps,
            vocab_size: a.vocab_size,
            max_position_embeddings: a.max_position_embeddings,
            squared_relu_tanh_clamp_scale: a.squared_relu_tanh_clamp_scale,
            unemb_logits_in_fp32: a.unemb_logits_in_fp32,
            hybrid_layer_pattern: pattern,
            gdp: a.gdp,
            dsa: a.dsa,
            dsa_sharing: a.dsa.has_sharing.then_some(sharing),
            moe: a.moe,
            wide_residual: a.wide_residual,
            quantization: a.has_quantization.then_some(a.quantization),
            vision: a.has_vision.then_some(a.vision),
            mtp: a.has_mtp.then_some(a.mtp),
            blocks,
        });
    }
}

fn ctx_name(ctx: u8) -> &'static str {
    match ctx {
        1 => "params.json",
        2 => "gdp",
        3 => "gdp.decay",
        4 => "dsa",
        5 => "moe",
        6 => "residual",
        7 => "residual.wide_residual",
        8 => "residual.wide_residual.retention",
        9 => "quantization",
        10 => "converted",
        11 => "vision_encoder",
        12 => "mtp",
        13 => "mtp.dsa",
        _ => "params.json",
    }
}

fn key_name(ctx: u8, key: u8) -> &'static str {
    const PARAMS: &[&str] = &[
        "dim", "n_layers", "head_dim", "hidden_dim", "n_heads", "n_kv_heads", "rope_theta",
        "norm_eps", "vocab_size", "tied_embeddings", "max_position_embeddings",
        "ragged_attention", "nope", "softmax_tanh_gating", "llama_4_scaling", "q_lora_rank",
        "qk_rope_head_dim", "qk_nope_head_dim", "kv_lora_rank", "v_head_dim", "ssmax_scaling",
        "lerope", "dsa", "yarn", "kv_sharing", "moe", "vision_encoder", "mtp",
        "hybrid_layer_pattern", "layer_naming_convention", "ffn_type",
        "squared_relu_tanh_clamp_scale", "unemb_logits_in_fp32", "gdp", "residual",
        "quantization", "converted",
    ];
    const GDP: &[&str] = &[
        "n_qk_heads", "n_v_heads", "qk_head_dim", "v_head_dim", "conv_kernel_size",
        "output_gate", "decay", "num_householder",
    ];
    const GDP_DECAY: &[&str] = &["activation", "lower_bound"];
    const DSA: &[&str] = &[
        "topk", "n_heads", "head_dim", "rope_head_dim", "match_nope", "ssmax_scaling",
        "norm_eps", "sharing", "fp8_indexer", "fp8_kv_cache",
    ];
    const MOE: &[&str] = &[
        "expert_parallel", "expert_model_parallel", "route_every_n", "first_k_dense_replace",
        "num_experts", "num_experts_per_tok", "num_expert_groups", "num_expert_groups_per_tok",
        "routed_scale", "expert_hidden_dim", "num_shared_experts", "expert_latent_dim",
        "expert_latent_rms_norm", "shortcut_moe_pos1", "experts_fake_quant", "renorm_strategy",
        "use_load_balancing_bias", "router_bias_space",
    ];
    const RESIDUAL: &[&str] = &["residual_discount", "wide_residual"];
    const WIDE_RES: &[&str] = &["num_residuals", "wide_embedding", "write_init_scale", "retention"];
    const RET: &[&str] = &["init", "max_forget"];
    const QUANT: &[&str] = &[
        "qscheme_act", "qformat_weight", "qdynamic_act", "qscheme_weight",
        "use_ue8m0_for_qscales", "block_size_out", "block_size_in", "quantize_kv_a",
        "qformat_act", "quantize_attn_projections", "quantize_indexer_q_projection",
    ];
    const CONV: &[&str] = &["PackMxfp4RoutedExperts"];
    const VISION: &[&str] = &[
        "image_token_id", "image_break_token_id", "image_end_token_id", "intermediate_size",
        "num_hidden_layers", "num_attention_heads", "mm_projector_id", "spatial_merge_size",
        "hidden_size", "num_channels", "image_size", "max_image_size", "patch_size",
        "rope_theta", "add_pre_mm_projector_layer_norm", "adapter_bias",
        "projector_gelu_tanh_approximate",
    ];
    const MTP: &[&str] = &[
        "n_layers", "depth", "ragged_attention", "target_activation_layers", "norm_strategy",
        "dspark", "is_moe", "nope", "shortcut_moe", "dsa",
    ];
    let table = match ctx {
        1 => PARAMS,
        2 => GDP,
        3 => GDP_DECAY,
        4 | 13 => DSA,
        5 => MOE,
        6 => RESIDUAL,
        7 => WIDE_RES,
        8 => RET,
        9 => QUANT,
        10 => CONV,
        11 => VISION,
        12 => MTP,
        _ => PARAMS,
    };
    table.get(key as usize).copied().unwrap_or("?")
}

fn expected_str(id: u64) -> &'static str {
    match id {
        1 => "nope",
        2 => "megatron",
        3 => "squared_relu",
        4 => "mamba2",
        5 => "softplus",
        6 => "mxfp4",
        7 => "NORMALIZED_SIGMOID",
        8 => "BLOCK",
        9 => "fp8_e4m3",
        10 => "patch_merge",
        11 => "-1",
        _ => "",
    }
}

fn sharing_debug(code: u64) -> &'static str {
    match code {
        0 => "Off",
        1 => "Full",
        2 => "Shared",
        _ => "?",
    }
}

/// Iterative compact JSON dump matching `gaudium_base::json::JsonValue::dump` for
/// `expect_null_or_absent` errors (bounded by `nodes.len()`, zero recursion).
fn dump_compact_node(nodes: &[RawNode], start: usize, input: Text<'_>, text: &[u8], out: &mut String) {
    // Stack entries: (is_object, first_elem)
    let mut stack: Vec<(bool, bool)> = Vec::new();
    let mut p = start;
    while p < nodes.len() {
        let n = nodes[p];
        if n.kind() == 9 {
            if let Some((is_obj, _)) = stack.pop() {
                out.push(if is_obj { '}' } else { ']' });
                p += 1;
                if stack.is_empty() {
                    break;
                }
                continue;
            }
            break;
        }
        if let Some((is_obj, first)) = stack.last_mut() {
            if !*first {
                out.push(',');
            }
            *first = false;
            if *is_obj {
                out.push('"');
                escape_json(out, n.string(input, text));
                out.push_str("\":");
                p += 1;
                if p >= nodes.len() {
                    break;
                }
            }
        }
        let v = nodes[p];
        match v.kind() {
            0 => { out.push_str("null"); p += 1; }
            1 => { out.push_str("false"); p += 1; }
            2 => { out.push_str("true"); p += 1; }
            3 => { out.push_str(&(v.at as i64).to_string()); p += 1; }
            4 => {
                let f = f64::from_bits(v.at);
                if !f.is_finite() { out.push_str("null"); } else { out.push_str(&format!("{f:?}")); }
                p += 1;
            }
            5 | 6 => {
                out.push('"');
                escape_json(out, v.string(input, text));
                out.push('"');
                p += 1;
            }
            7 => { out.push('['); stack.push((false, true)); p += 1; continue; }
            8 => { out.push('{'); stack.push((true, true)); p += 1; continue; }
            _ => { p += 1; }
        }
        if stack.is_empty() {
            break;
        }
    }
    while let Some((is_obj, _)) = stack.pop() {
        out.push(if is_obj { '}' } else { ']' });
    }
}

fn escape_json(o: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            '\u{8}' => o.push_str("\\b"),
            '\u{c}' => o.push_str("\\f"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
}

fn format_err(e: &NcErr, max_layers: u64, nodes: &[RawNode], input: Text<'_>, text: &[u8]) -> String {
    let ctx = ctx_name(e.ctx);
    let key = key_name(e.ctx, e.key);
    match e.code {
        1 => format!("{ctx}: expected JSON object"),
        2 => format!("{ctx}: duplicate key {:?}", e.node.string(input, text)),
        3 => format!("{ctx}: unsupported or unknown key {:?}", e.node.string(input, text)),
        4 => format!("{ctx}: missing or non-u64 key {key:?}"),
        5 => format!("{ctx}.{key} must be > 0"),
        6 => format!("{ctx}.{key}={} (at most {max_layers} layers)", e.a),
        7 => format!("{ctx}: missing or non-numeric key {key:?}"),
        8 => format!("{ctx}.{key} must be finite, got {}", e.f),
        9 => format!("{ctx}.{key} must be > 0, got {}", e.f),
        10 => format!("{ctx}: missing or non-boolean key {key:?}"),
        11 => format!("{ctx}: missing or non-string key {key:?}"),
        12 => {
            let mut dumped = String::new();
            dump_compact_node(nodes, e.node_idx, input, text, &mut dumped);
            format!("{ctx}.{key} is not supported (expected null, got {dumped})")
        }
        13 => format!("{ctx}.{key}: unsupported value {:?} (expected {:?})", e.node.string(input, text), expected_str(e.a)),
        14 => format!("{ctx}.{key}: unsupported value {} (expected {})", e.a != 0, e.b != 0),
        15 => format!("{ctx}.{key}: unsupported value {} (expected {})", e.a, e.b),
        16 => format!("{ctx}: missing key \"{key}\""),
        17 => format!("{ctx}: missing \"{key}\""),
        18 => format!("{ctx}.head_dim ({}) must be a multiple of 128", e.a),
        19 => format!("params.json.n_kv_heads: expected 1 (MQA), got {}", e.a),
        20 => format!("gdp: n_qk_heads ({}) must equal n_v_heads ({})", e.a, e.b),
        21 => format!("gdp.conv_kernel_size must be >= 2, got {}", e.a),
        22 => "gdp.decay.lower_bound must be a finite number or null".into(),
        23 => format!("gdp.decay.lower_bound must be finite and <= 0, got {}", e.f),
        24 => format!("{ctx}.sharing must be a string or null"),
        25 => {
            let full = e.node.string(input, text);
            let sub = full.get(e.a as usize..(e.a as usize).saturating_add(e.b as usize)).unwrap_or(full).trim();
            format!("{ctx}.sharing: unknown mode {sub:?} (expected off, full, or shared)")
        }
        26 => format!("{ctx}.sharing has {} entries, expected {} (n_layers)", e.a, e.b),
        27 => format!("moe.num_experts_per_tok ({}) exceeds moe.num_experts ({})", e.a, e.b),
        28 => format!("moe.expert_latent_dim ({}) must be divisible by 32", e.a),
        29 => format!("moe.expert_hidden_dim ({}) must be divisible by 32", e.a),
        30 => format!("moe.router_bias_space: unsupported value {:?} (expected \"score\" or \"logit\")", e.node.string(input, text)),
        31 => format!("residual.wide_residual.retention.init must be in (0, 1), got {}", e.f),
        32 => format!("residual.wide_residual.retention.max_forget must be in (0, 1], got {}", e.f),
        33 => format!("vision_encoder.{key} overflows u32"),
        34 => format!("vision_encoder.hidden_size ({}) not divisible by num_attention_heads ({})", e.a, e.b),
        35 => format!("integer overflow computing vision patch*merge: {} * {}", e.a, e.b),
        36 => format!("vision_encoder image_size ({}) and max_image_size ({}) must be divisible by patch_size * spatial_merge_size ({})", e.a, e.b, e.c),
        37 => format!("vision_encoder.max_image_size ({}) < image_size ({})", e.a, e.b),
        38 => "mtp.shortcut_moe must be a boolean".into(),
        39 => "mtp.dsa.sharing must be null".into(),
        40 => format!("hybrid_layer_pattern length ({}) does not match n_layers ({})", e.a, e.b),
        41 => "hybrid_layer_pattern must not be empty".into(),
        42 => format!("dsa.sharing[{}] must be \"off\" for GDP sublayer 'M', got {}", e.a, sharing_debug(e.b)),
        43 => format!("dsa.sharing[{}] is \"shared\" with no preceding \"full\" indexer", e.a),
        44 => format!("dsa.sharing[{}] is \"off\" on sparse attention sublayer '*': non-sparse attention is not supported", e.a),
        45 => format!("dsa.sharing[{}] must be \"off\" for FFN sublayer {:?}, got {}", e.a, e.sym as char, sharing_debug(e.b)),
        46 => format!("hybrid_layer_pattern[{}] = {:?} has no preceding mixer ('M' or '*')", e.a, e.sym as char),
        47 => format!("hybrid_layer_pattern[{}] = {:?}: consecutive FFN sublayers are not allowed", e.a, e.sym as char),
        48 => format!("hybrid_layer_pattern[{}]: unknown symbol {:?} (expected M, *, -, or E)", e.a, e.sym as char),
        _ => format!("{ctx}: invalid params.json (code {})", e.code),
    }
}
