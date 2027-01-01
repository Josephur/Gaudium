//! The `config.json` of a model, read by the library in Rattle.
use crate::json::{message, Node, Parsed, Text};

/// Of the caller's list.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Range {
    pub first: usize,
    pub n: usize,
}

/// Without `there` the file says nothing.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Maybe {
    pub there: bool,
    pub value: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Yarn {
    pub there: bool,
    pub factor: f64,
    pub original: u64,
    pub beta_fast: Maybe,
    pub beta_slow: Maybe,
    pub magnitude: Maybe,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Trunk {
    pub family: u8,
    pub has_text_config: bool,
    /// A MiniCPM-o file: the text decoder's fields are at its root, and `Spec::minicpm_o` is set.
    pub minicpm_o: bool,
    pub tied: bool,
    pub norm_topk_prob: bool,
    pub has_vision: bool,
    pub has_quantization: bool,
    pub is_embedding: bool,
    pub(crate) architecture: Node,
    pub(crate) model_type: Node,
    pub(crate) pooling: Node,
    pub hidden: u64,
    pub intermediate: u64,
    pub vocab: u64,
    pub n_layers: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub head_dim: u64,
    pub rms_eps: f64,
    pub rope_theta: f64,
    pub rotary_dim: u64,
    /// 0: the file states none.
    pub stated_ctx: u64,
    pub yarn: Yarn,
    pub eos: Range,
    pub layers: Range,
    pub gdn_k_heads: u64,
    pub gdn_v_heads: u64,
    pub gdn_k_dim: u64,
    pub gdn_v_dim: u64,
    pub gdn_conv_k: u64,
    pub n_experts: u64,
    pub experts_per_tok: u64,
    pub moe_intermediate: u64,
    pub shared_expert_intermediate: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Inkling2 {
    pub loop_start: u64,
    pub loop_end: u64,
    pub passes: u64,
    pub gate_rank: u64,
    pub block: u64,
    pub d_rel: u64,
    pub rel_extent: u64,
    pub window: u64,
    pub conv_taps: u64,
    pub log_floor: u64,
    pub log_alpha: f64,
    pub qk_clip: f64,
    pub rel_clip: f64,
    pub gate_softcap: f64,
    pub up_softcap: f64,
    pub logit_softcap: f64,
    pub route_scale: f64,
    pub unpadded_vocab: u64,
    pub image_token_id: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qwen4 {
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub ple_layer_ids: Range,
    pub ple_embed_dim: u64,
    pub ple_conv_kernel_size: u64,
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub ngram_vocab_size_base: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: u64,
    pub seed: u64,
    pub indexer_n_heads: u64,
    pub indexer_kv_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_budget: u64,
    pub indexer_compress_ratio: u64,
    pub output_gate_sigmoid: bool,
    pub mtp_num_hidden_layers: u64,
    pub mtp_rope_theta: f64,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub vision_start_token_id: i32,
    pub vision_end_token_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MuseGlimmer {
    pub sliding_window: u64,
    pub max_position_embeddings: u64,
    pub layer_rope_theta: Range,
    pub qk_scale_factor: f64,
    pub post_norm_eps: f64,
    pub output_multiplier: f64,
    pub final_logit_softcapping: f64,
    pub bos_token_id: i32,
    pub pad_token_id: i32,
    pub image_token_id: i32,
    pub video_token_id: i32,
    pub out_hidden_size: u64,
    pub projector_hidden_size: u64,
    pub(crate) projector_hidden_act: Node,
    pub v_hidden_size: u64,
    pub v_intermediate_size: u64,
    pub v_num_attention_heads: u64,
    pub v_num_hidden_layers: u64,
    pub v_patch_size: u64,
    pub v_patch_temporal: u64,
    pub v_merge_size: u64,
    pub v_pos_emb_height: u64,
    pub v_pos_emb_width: u64,
    pub v_use_ij_pos_encoding: bool,
    pub v_video_compression_ratio: u64,
    pub v_layer_norm_eps: f64,
    pub v_rope_theta: f64,
    pub v_layer_types: Range,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Gemma4 {
    pub unified: bool,
    pub k_eq_v: bool,
    pub double_wide_mlp: bool,
    pub has_audio: bool,
    pub bidirectional_vision: bool,
    pub sliding_window: u64,
    pub global_head_dim: u64,
    pub global_kv_heads: u64,
    pub softcap: f64,
    pub ple_dim: u64,
    pub ple_vocab: u64,
    pub kv_shared: u64,
    pub s_theta: f64,
    pub g_theta: f64,
    pub(crate) s_rope_type: Node,
    pub(crate) g_rope_type: Node,
    pub s_partial: f64,
    pub g_partial: f64,
    pub a_left: u64,
    pub a_right: u64,
    pub v_heads: u64,
    pub v_head_dim: u64,
    pub v_hidden: u64,
    pub pad_id: i32,
    pub audio_token_id: i32,
}

/// What a MiniCPM-o file says of the parts around its text decoder.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MiniCpmO {
    pub(crate) version: Node,
    pub canvas_positions: bool,
    pub has_audio: bool,
    pub has_speech: bool,
    pub duplex_slots: bool,
    pub audio_pool_step: u64,
    pub audio_chunk_seconds: f64,
}

#[repr(C)]
struct Answer {
    parsed: Parsed,
    n_list: usize,
    code: u8,
    older: bool,
    rope_type: Node,
    trunk: Trunk,
    inkling2: Inkling2,
    qwen4: Qwen4,
    muse_glimmer: MuseGlimmer,
    gemma4: Gemma4,
    minicpm_o: MiniCpmO,
}

extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn gr_model_spec(b: *const u8, n: usize, utf8: bool, max_layers: u64, nodes: *mut Node, room: usize, text: *mut u8, text_room: usize, list: *mut Node, list_room: usize, spec: *mut Answer);
}

pub enum Wrong {
    /// Its offset and its message.
    Json(usize, String),
    /// The architecture and the type of the model.
    Family(String, String),
    Layers(u64),
    YarnFactor { older: bool },
    YarnOriginal { older: bool },
    RopeType { older: bool, name: String },
    /// Nothing is wrong with it, but it is a `params.json` of NemoChonk, whose only reader is in Rust.
    NemoChonk,
    /// A MiniCPM-o file around a text decoder nobody reads: the decoder's name.
    MiniCpmOText(String),
}

/// What a file says. Of the parts for one family only that of its own means anything.
pub struct Spec<'a> {
    pub trunk: Trunk,
    pub inkling2: Inkling2,
    pub qwen4: Qwen4,
    pub muse_glimmer: MuseGlimmer,
    pub gemma4: Gemma4,
    pub minicpm_o: MiniCpmO,
    input: Text<'a>,
    text: Vec<u8>,
    list: Vec<Node>,
}

impl<'a> Spec<'a> {
    /// A text model with more than `max_layers` layers is refused before a list of them is counted or written.
    // TODO(proof #1217): no more of the three buffers is read than the library counted and had room for.
    pub fn of(json: &'a str, max_layers: u64) -> Result<Self, Wrong> {
        let input = Text::Checked(json);
        let mut nodes = Vec::<Node>::with_capacity(json.len() / 4 + 8);
        let mut text = Vec::<u8>::with_capacity(json.len());
        let mut list = Vec::<Node>::with_capacity(512);
        loop {
            // SAFETY: an `Answer` is numbers and bools, for which zeros are values.
            let mut a: Answer = unsafe { std::mem::zeroed() };
            // SAFETY: the library reads `json` and writes no more than the capacity of each buffer, and `a`, during
            // the call only. Of the buffers it reads only what it wrote.
            unsafe { gr_model_spec(json.as_ptr(), json.len(), true, max_layers, nodes.as_mut_ptr(), nodes.capacity(), text.as_mut_ptr(), text.capacity(), list.as_mut_ptr(), list.capacity(), &mut a) };
            if a.parsed.wrong.code != 0 {
                return Err(Wrong::Json(a.parsed.wrong.offset, message(&a.parsed.wrong)));
            }
            if a.parsed.n_nodes > nodes.capacity() || a.parsed.n_text > text.capacity() {
                nodes.reserve(a.parsed.n_nodes);
                text.reserve(a.parsed.n_text);
                continue;
            }
            // SAFETY: there was room for all of it, so all of it was written.
            unsafe { text.set_len(a.parsed.n_text) };
            let string = |n: Node| n.string(input, &text).to_owned();
            match a.code {
                0 => {}
                1 => return Err(Wrong::Family(string(a.trunk.architecture), string(a.trunk.model_type))),
                2 => return Err(Wrong::Layers(a.trunk.n_layers)),
                3 => return Err(Wrong::YarnFactor { older: a.older }),
                4 => return Err(Wrong::YarnOriginal { older: a.older }),
                6 => return Err(Wrong::NemoChonk),
                7 => return Err(Wrong::MiniCpmOText(string(a.rope_type))),
                _ => return Err(Wrong::RopeType { older: a.older, name: string(a.rope_type) }),
            }
            if a.n_list > list.capacity() {
                list.reserve(a.n_list);
                text.clear();
                continue;
            }
            // SAFETY: as above.
            unsafe { list.set_len(a.n_list) };
            return Ok(Self { trunk: a.trunk, inkling2: a.inkling2, qwen4: a.qwen4, muse_glimmer: a.muse_glimmer, gemma4: a.gemma4, minicpm_o: a.minicpm_o, input, text, list });
        }
    }

    /// Of the file, or one of the names that stand for something it does not say.
    fn string(&self, n: Node) -> String {
        match n.kind() {
            20 => "full_attention",
            21 => "sliding_attention",
            22 => "linear_attention",
            23 => "default",
            _ => n.string(self.input, &self.text),
        }
        .to_owned()
    }

    pub fn strings(&self, r: Range) -> Vec<String> {
        self.list[r.first..][..r.n].iter().map(|&n| self.string(n)).collect()
    }

    /// The numbers of a list; floats as their bits.
    pub fn numbers(&self, r: Range) -> impl Iterator<Item = u64> + '_ {
        self.list[r.first..][..r.n].iter().map(|n| n.at())
    }

    pub fn architecture(&self) -> String {
        self.string(self.trunk.architecture)
    }

    pub fn model_type(&self) -> String {
        self.string(self.trunk.model_type)
    }

    pub fn minicpm_o_version(&self) -> String {
        self.string(self.minicpm_o.version)
    }

    pub fn pooling(&self) -> String {
        self.string(self.trunk.pooling)
    }

    pub fn projector_hidden_act(&self) -> String {
        self.string(self.muse_glimmer.projector_hidden_act)
    }

    /// Of the sliding layers and of the others.
    pub fn rope_types(&self) -> [String; 2] {
        [self.gemma4.s_rope_type, self.gemma4.g_rope_type].map(|n| self.string(n))
    }
}
