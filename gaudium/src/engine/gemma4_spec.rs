//! Speculative decoding for the Gemma 4 engine with the size's own drafter checkpoint.
//!
//! This is a child module of `engine::gemma4` (declared there with `#[path]`), so it reuses that
//! module's private graph builders and engine fields without widening their visibility.
//!
//! **The drafter** (a size's `-assistant` checkpoint) is a four-layer decoder of the family's
//! layer body with no key or value projections of its own: every layer attends, with its own
//! queries, the *target's* K / V state as it is on the card: a sliding layer the ring of the
//! target's last sliding layer that has keys, a global layer the chunked cache of its last global
//! layer, positions below the cursor only. One pass drafts one token:
//!
//! ```text
//! x  = W_pre [ target_embed(token) ; h ]        h: the target's final-norm row at the last
//! 4 layers, final norm -> y                        validated position, then the previous pass's
//! draft = argmax(y . table^T);  h' = W_post y      h'; every pass at the same position
//! ```
//!
//! **One launch of a step recipe** `g_g4v_T{T}_D{Kd}_C{nch}` does
//! - *verify*: `T` rows (row 0 = the last accepted token, rows `1..T` = drafts) through the whole
//!   decoder. The rows write the rings and caches exactly as a one-row step does; the ring
//!   softmax masks by ring distance, so a row never sees the pass's later rows nor the stale rows
//!   a rejected draft left beyond the cursor, and nothing is undone after a rejection;
//! - *accept* (`gaudium_accept_t`, chain): the longest draft prefix equal to the verify arg-max
//!   chain -> `a_out`, `cursor_out`, `emitted`;
//! - *draft*: `Kd` drafter passes from the accepted row (token = its arg-max, hidden = its
//!   final-norm row) -> `next_ids = [that token, Kd drafts]`.
//!
//! All step state stays on the card and alternates between two buffers by step parity (`ids` /
//! `next_ids`, `cursor` / `cursor_out`, `emitted`), so the host only launches, waits and reads
//! the `emitted` row, and the next step is enqueued while the current one runs. The width of a
//! step's verify is the number of drafts the step before it made, so an adaptive width set is a
//! set of `(T, Kd)` recipes: the policy picks `Kd`, which becomes the verify width one step later.
//!
//! Exactness: tokens are always the verify arg-max chain, so the stream equals the engine's own
//! non-speculative `K = 0` stream whatever the drafts are. A sampled request verifies the same
//! way with the acceptance on the host ([`decode_sampled`]): the verify rows are sampled in order
//! with the position-seeded sampler of the non-speculative loop, so its stream is that loop's
//! stream of the same seed.

use super::*;
use crate::engine::shared::spec::{SpecConfig, SpecMethod, SPEC_MAX_ROWS};
use crate::synapse::ops::GatherParams;
pub use crate::engine::shared::spec::width::DraftWidths as G4Widths;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

#[path = "gemma4_dflash.rs"]
pub mod dflash;

/// Kernel ELFs a speculative step needs beyond the decoder's own.
const SPEC_ELFS: &[&str] = &["GAUDIUM_ACCEPTT_ELF", "GAUDIUM_SEL_ELF"];

/// `ns_TopkNode::Params` (`topk`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct TopkParams {
    bsw: u32,
    axis: u32,
    bottom_k: u32,
}

/// A drafter or shared table tensor (uploaded like a weight, owned by this module).
pub(crate) fn is_spec_weight(name: &str) -> bool {
    name.starts_with("gd") || name == "sp_parent" || name == "sp_depth" || dflash::is_weight(name)
}

/// K / V state a drafter owns on the card (a block drafter's context rings and caches).
pub(crate) fn is_spec_state(name: &str) -> bool {
    dflash::is_state(name)
}

/// Step / first-block tensors bound to parity buffers or to another recipe's buffer at launch.
pub(super) fn is_bound_tensor(name: &str) -> bool {
    matches!(
        name,
        "ids"
            | "next_ids"
            | "cursor"
            | "cursor_out"
            | "emitted"
            | "b0_h"
            | "b0_cur"
            | "b0_ids"
            | "ctx_cursor"
    )
}

// ============================================================================
// The drafter checkpoint
// ============================================================================

/// Configuration of a Gemma 4 drafter checkpoint (`config.json` of the `-assistant` directory).
#[derive(Debug, Clone, PartialEq)]
pub struct G4Assist {
    pub dir: PathBuf,
    pub hid: u64,
    pub inter: u64,
    /// The target's hidden size the pre / post projections map from / to.
    pub backbone: u64,
    pub vocab: u64,
    pub nh: u64,
    /// Per layer: a global layer (reads the target's last global cache).
    pub glob: Vec<bool>,
    window: u64,
    s_nkv: u64,
    s_dh: u64,
    g_nkv: Option<u64>,
    g_dh: u64,
    /// Ordered-embedding readout: `(clusters, clusters a draft looks into, tokens per cluster)`.
    pub ordered: Option<(u64, u64, u64)>,
}

impl G4Assist {
    /// Parses a drafter `config.json` text. Anything this engine does not build is refused by name.
    pub fn from_config_json(dir: &Path, text: &str) -> Result<Self, String> {
        let bad = |what: &str| format!("Gemma 4 drafter {}: {what}", dir.display());
        let root = parse_json(text).map_err(|e| bad(&format!("config.json: {e:?}")))?;
        let mt = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if mt != "gemma4_assistant" && mt != "gemma4_unified_assistant" {
            return Err(bad(&format!(
                "model_type \"{mt}\" is not gemma4_assistant / gemma4_unified_assistant"
            )));
        }
        let tc = root
            .get("text_config")
            .ok_or_else(|| bad("no text_config"))?;
        let num = |o: &JsonValue, k: &str| o.get(k).and_then(JsonValue::as_u64).unwrap_or(0);
        let nl = num(tc, "num_hidden_layers");
        let a = Self {
            dir: dir.to_path_buf(),
            hid: num(tc, "hidden_size"),
            inter: num(tc, "intermediate_size"),
            backbone: num(&root, "backbone_hidden_size"),
            vocab: num(tc, "vocab_size"),
            nh: num(tc, "num_attention_heads"),
            glob: {
                let lt = tc
                    .get("layer_types")
                    .and_then(JsonValue::as_array)
                    .ok_or_else(|| bad("no layer_types"))?;
                let mut g = Vec::with_capacity(lt.len());
                for x in lt {
                    match x.as_str() {
                        Some("full_attention") => g.push(true),
                        Some("sliding_attention") => g.push(false),
                        other => return Err(bad(&format!("layer type {other:?}"))),
                    }
                }
                g
            },
            window: num(tc, "sliding_window"),
            s_nkv: num(tc, "num_key_value_heads"),
            s_dh: num(tc, "head_dim"),
            g_nkv: tc
                .get("num_global_key_value_heads")
                .and_then(JsonValue::as_u64),
            g_dh: num(tc, "global_head_dim"),
            ordered: if root
                .get("use_ordered_embeddings")
                .and_then(JsonValue::as_bool)
                .unwrap_or(false)
            {
                let nc = num(&root, "num_centroids");
                let tk = num(&root, "centroid_intermediate_top_k");
                let vocab = num(tc, "vocab_size");
                if nc == 0 || tk == 0 || tk > nc || !vocab.is_multiple_of(nc) {
                    return Err(bad(&format!(
                        "use_ordered_embeddings with num_centroids {nc}, centroid_intermediate_top_k {tk}"
                    )));
                }
                Some((nc, tk, vocab / nc))
            } else {
                None
            },
        };
        if a.hid == 0 || !a.hid.is_multiple_of(128) || a.inter == 0 || a.nh == 0 || nl == 0 {
            return Err(bad(
                "hidden_size / intermediate_size / num_attention_heads / num_hidden_layers",
            ));
        }
        if a.glob.len() as u64 != nl {
            return Err(bad("layer_types does not have num_hidden_layers entries"));
        }
        if num(tc, "num_kv_shared_layers") != nl {
            return Err(bad(
                "num_kv_shared_layers is not num_hidden_layers: a drafter layer with keys of its own",
            ));
        }
        if num(tc, "hidden_size_per_layer_input") != 0 {
            return Err(bad("per-layer input embeddings on a drafter"));
        }
        if tc
            .get("final_logit_softcapping")
            .is_some_and(|v| v.as_f64().is_some())
        {
            return Err(bad("final_logit_softcapping on a drafter"));
        }
        let act = tc
            .get("hidden_activation")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        if act != "gelu_pytorch_tanh" {
            return Err(bad(&format!("hidden_activation \"{act}\"")));
        }
        if let Some((nc, tk, vpc)) = a.ordered {
            // the candidate arg-max kernel takes whole 256-lane blocks; the centroid GEMM any width
            if !(tk * vpc).is_multiple_of(256) || nc < tk {
                return Err(bad(&format!(
                    "ordered readout over {tk} clusters of {vpc} tokens"
                )));
            }
        }
        Ok(a)
    }

    pub fn open(dir: &Path) -> Result<Self, String> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
        Self::from_config_json(dir, &text)
    }

    /// The drafter's queries meet the target's keys: every head shape must be the target's.
    pub fn check_target(&self, d: &G4Dims, max_rows: u64) -> Result<(), String> {
        let bad = |what: String| format!("Gemma 4 drafter {}: {what}", self.dir.display());
        if self.backbone != d.hid {
            return Err(bad(format!(
                "backbone_hidden_size {} is not the target's hidden size {}",
                self.backbone, d.hid
            )));
        }
        if self.vocab != d.vocab {
            return Err(bad(format!(
                "vocab_size {} is not the target's {}",
                self.vocab, d.vocab
            )));
        }
        if self.window != d.window {
            return Err(bad(format!(
                "sliding_window {} differs from the target's {}",
                self.window, d.window
            )));
        }
        if self.s_nkv != d.s_nkv || self.s_dh != d.s_dh || !self.nh.is_multiple_of(d.s_nkv) {
            return Err(bad(format!(
                "sliding head shape {}q / {}kv x {} differs from the target's kv {} x {}",
                self.nh, self.s_nkv, self.s_dh, d.s_nkv, d.s_dh
            )));
        }
        if self.g_dh != d.g_dh
            || !self.nh.is_multiple_of(d.g_nkv)
            || self.g_nkv.is_some_and(|n| n != d.g_nkv)
        {
            return Err(bad(format!(
                "global head shape {}q / {:?}kv x {} differs from the target's kv {} x {}",
                self.nh, self.g_nkv, self.g_dh, d.g_nkv, d.g_dh
            )));
        }
        if self.glob.iter().any(|&g| !g) && d.src_s.is_none() {
            return Err(bad(
                "a sliding drafter layer, but the target has no sliding layer".into(),
            ));
        }
        // a drafter pass sees the `window + 1` most recent validated keys of the ring, which also
        // holds up to `max_rows - 1` rows beyond the cursor
        if !crate::verified::g4l_ring_ok(d.ring, d.window, max_rows, true, G4_MAX_RING) {
            return Err(format!(
                "Gemma 4 drafter {}: a ring of {} slots is too small for the window {} beside {max_rows} verify rows",
                self.dir.display(),
                d.ring,
                d.window
            ));
        }
        Ok(())
    }

    /// The drafter's layers as a decoder beside the target: none has keys of its own, and the
    /// head shapes, window, ring and rotary tables are the target's.
    // TODO(rusty-bends-overhaul): every layer of these dims is shared, so no pass writes a cache.
    pub(crate) fn decoder_dims(&self, target: &G4Dims) -> G4Dims {
        G4Dims {
            hid: self.hid,
            inter: self.inter,
            inter_shared: self.inter,
            vocab: self.vocab,
            n_layers: self.glob.len(),
            nh: self.nh,
            ple: 0,
            first_shared: 0,
            fp8: false,
            bf16_sites: Default::default(),
            tap_keep: Vec::new(),
            steer: None,
            global: self.glob.clone(),
            ..target.clone()
        }
    }

    fn dh(&self, l: usize) -> u64 {
        if self.glob[l] {
            self.g_dh
        } else {
            self.s_dh
        }
    }

    /// Bytes of the checkpoint's device tensors (reported at load).
    pub fn weight_bytes(&self) -> u64 {
        let h = self.hid;
        let mut b = self.vocab * h * 2 + 3 * self.backbone * h * 2 + h * 2;
        for l in 0..self.glob.len() {
            let dh = self.dh(l);
            b += h * 2 * 4 + 2 + 3 * h * self.inter * 2 + 2 * self.nh * dh * h * 2 + dh * 4;
        }
        if let Some((nc, _, _)) = self.ordered {
            b += nc * h * 2 + self.vocab * 4;
        }
        b
    }
}

/// The drafter of a speculative Gemma 4 load.
#[derive(Debug, Clone)]
pub enum G4Drafter {
    /// The size's own drafter checkpoint (`-assistant`): one pass per drafted token.
    Assist(G4Assist),
    /// A published block drafter (`DFlashDraftModel`): one block pass per step.
    DFlash(dflash::G4DFlash),
}

/// A validated speculative configuration of a Gemma 4 load.
#[derive(Debug, Clone)]
pub struct G4SpecCfg {
    pub drafter: G4Drafter,
    /// Draft counts per launch, widest first (one value: fixed width).
    pub ks: Vec<u64>,
    /// Kernel fingerprints of the speculative graphs (the decoder's plus this module's).
    pub elf_hashes: Vec<(String, String)>,
    /// Rows of the engine's prefill tile (a block drafter's context pass covers a tile).
    pub tile: u64,
}

impl G4SpecCfg {
    /// Reads the drafter named by a `--spec` configuration. The drafter kind is read off the
    /// checkpoint's own `config.json`, whichever method name carried its directory.
    pub fn open(sc: &SpecConfig) -> Result<Self, String> {
        let Some(dir) = sc.draft_model() else {
            return Err(format!(
                "--spec {}: a Gemma 4 model drafts with a drafter checkpoint (--spec assistant, or --spec dflash2 --draft-model <dir> for a block drafter)",
                sc.method_name()
            ));
        };
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read drafter config {}: {e}", path.display()))?;
        let is_block = parse_json(&text).ok().is_some_and(|j| {
            j.get("architectures")
                .and_then(JsonValue::as_array)
                .is_some_and(|a| {
                    a.iter().any(|x| {
                        matches!(x.as_str(), Some("DFlashDraftModel" | "DFlash2DraftModel"))
                    })
                })
                || j.get("dflash_config").is_some()
                || j.get("speculators_config").is_some()
        });
        let drafter = if is_block {
            G4Drafter::DFlash(dflash::G4DFlash::from_config_json(dir, &text)?)
        } else {
            G4Drafter::Assist(G4Assist::from_config_json(dir, &text)?)
        };
        Self::new(drafter, &sc.draft_k)
    }

    /// The drafter in `dir` with the draft widths of its kind (`--draft-beside`).
    pub fn beside(dir: &Path) -> Result<Self, String> {
        let method = SpecMethod::Assistant { draft_model: dir.to_path_buf() };
        let own = Self::open(&SpecConfig { method, draft_k: vec![4] })?;
        match own.drafter {
            G4Drafter::DFlash(_) => Self::new(own.drafter, &dflash::G4DFlash::widths(dir)),
            G4Drafter::Assist(_) => Ok(own),
        }
    }

    /// [`G4SpecCfg::info`] of a load with these drafters: the first one's name and every width.
    pub fn info_of<'a>(all: impl IntoIterator<Item = &'a Self>) -> Option<crate::engine::shared::spec::SpecInfo> {
        all.into_iter().map(Self::info).reduce(|mut a, b| {
            a.draft_k.extend(b.draft_k);
            a.draft_k.sort_unstable_by(|a, b| b.cmp(a));
            a.draft_k.dedup();
            a
        })
    }

    pub fn new(drafter: G4Drafter, draft_k: &[u64]) -> Result<Self, String> {
        if draft_k.is_empty() {
            return Err("--draft-k needs at least one width".into());
        }
        let mut ks: Vec<u64> = Vec::new();
        for &k in draft_k {
            if k == 0 || k + 1 > SPEC_MAX_ROWS {
                return Err(format!(
                    "--draft-k {k}: a speculative step verifies 1..={} drafts",
                    SPEC_MAX_ROWS - 1
                ));
            }
            if !ks.contains(&k) {
                ks.push(k);
            }
        }
        ks.sort_unstable_by(|a, b| b.cmp(a));
        Ok(Self {
            drafter,
            ks,
            elf_hashes: Vec::new(),
            tile: G4_MAX_PREFILL_TILE,
        })
    }

    /// Refuses a drafter the graph path has no passes for, and leaves a block drafter one width there: its
    /// block is paid for whatever the verify width, so it has one graph, the widest up to 7 drafts.
    pub fn for_graph(&mut self) -> Result<(), String> {
        if let G4Drafter::DFlash(c) = &self.drafter {
            c.check_graph()?;
            let width = self.ks.iter().copied().find(|&k| k <= 7).or(self.ks.last().copied());
            self.ks = width.into_iter().collect();
        }
        Ok(())
    }

    pub fn kmax(&self) -> u64 {
        self.ks[0]
    }

    /// Rows of the widest verify pass.
    pub fn max_rows(&self) -> u64 {
        self.kmax() + 1
    }

    /// Whether the drafter embeds prompt rows of its own (a block drafter's context from tapped
    /// layer outputs); the size's assistant reads only the target's states and keys.
    pub fn reads_prompt_rows(&self) -> bool {
        matches!(self.drafter, G4Drafter::DFlash(_))
    }

    /// Method name of the reports.
    /// Single fixed draft width collapsed for batched lane decoding (`ln_lane_width_pick`).
    pub fn lane_width(&self) -> u64 {
        crate::core::lanes::lane_width(self.ks.iter().copied()).unwrap_or(0)
    }

    /// What a load reports of its drafter. The size's own drafter drafts one token per pass, as an
    /// MTP head does (`mtp`); a block drafter is reported under the block drafters' name.
    pub fn info(&self) -> crate::engine::shared::spec::SpecInfo {
        let mut draft_k = self.ks.clone();
        draft_k.sort_unstable_by(|a, b| b.cmp(a));
        crate::engine::shared::spec::SpecInfo {
            method: match self.drafter {
                G4Drafter::Assist(_) => "mtp",
                G4Drafter::DFlash(_) => "dflash2",
            },
            draft_k,
            samples: true,
            tree: None,
            drafter_matrix: None,
        }
    }

    pub fn method_name(&self) -> &'static str {
        match self.drafter {
            G4Drafter::Assist(_) => "assistant",
            G4Drafter::DFlash(_) => "dflash",
        }
    }

    pub fn draft_dir(&self) -> &Path {
        match &self.drafter {
            G4Drafter::Assist(a) => &a.dir,
            G4Drafter::DFlash(c) => &c.dir,
        }
    }

    /// Kernel ELFs the speculative graphs need beyond the decoder's.
    pub(super) fn extra_elfs(&self) -> Vec<&'static str> {
        let mut v = SPEC_ELFS.to_vec();
        if matches!(self.drafter, G4Drafter::DFlash(_)) {
            v.extend_from_slice(dflash::DFLASH_ELFS);
        }
        v
    }

    /// The drafter's head shapes, taps and width against the target's.
    pub(super) fn check_target(&self, d: &G4Dims) -> Result<(), String> {
        match &self.drafter {
            G4Drafter::Assist(a) => a.check_target(d, self.max_rows()),
            G4Drafter::DFlash(c) => c.check_target(d, self.max_rows()),
        }
    }

    /// Slots of a block drafter's context rings (0: the drafter has none).
    fn df_ring(&self) -> u64 {
        match &self.drafter {
            G4Drafter::DFlash(c) => c.ring(self.tile.max(self.max_rows())),
            G4Drafter::Assist(_) => 0,
        }
    }

    /// The graphs whose persistent tensors bound every speculative recipe of this configuration
    /// (every dimension grows with the rows, the drafts and the chunk count).
    pub(super) fn sizing_graphs(
        &self,
        d: &G4Dims,
        lmax: u64,
        max_chunks: u64,
    ) -> Vec<GraphBuilder> {
        let k = self.kmax();
        let mut v = vec![
            build_spec_step_graph(d, self, lmax, max_chunks, k + 1, k),
            build_spec_step_graph(d, self, lmax, max_chunks, 1, 0),
            build_block0_graph(d, self, lmax, max_chunks, k),
        ];
        if let G4Drafter::DFlash(c) = &self.drafter {
            v.push(dflash::build_ctx_graph(
                d,
                c,
                self.tile,
                lmax,
                self.df_ring(),
                &self.elf_hashes,
            ));
        }
        v
    }

    /// The chain tables of the accept kernel (`parent[t] = t - 1`, `depth[t] = t`); a block
    /// drafter's context pass reads `depth` for every row of a prefill tile.
    pub(super) fn table_bytes(&self) -> Vec<(String, u64)> {
        let n = SPEC_MAX_ROWS.max(self.tile);
        vec![("sp_parent".into(), n * 4), ("sp_depth".into(), n * 4)]
    }

    /// Step state that alternates by parity, and the first block's host-written token.
    pub(super) fn state_bytes(&self) -> Vec<(String, u64)> {
        let mut v = Vec::new();
        for p in 0..2 {
            v.push((format!("sp_ids{p}"), SPEC_MAX_ROWS * 4));
            v.push((format!("sp_cur{p}"), 4));
            v.push((format!("sp_emit{p}"), SPEC_MAX_ROWS * 4));
        }
        v.push(("b0_tok".into(), 4));
        v
    }
}

// ============================================================================
// Graph builders (host-testable without the card)
// ============================================================================

/// The target tensors a drafter pass reads, as declared in the graph under construction.
struct AssistKv {
    ring: Option<(TensorId, TensorId)>,
    cache: (TensorId, TensorId),
    rope: G4Rope,
}

/// Declares (or finds) the target's K / V state and RoPE tables the drafter attends.
fn assist_kv(gb: &mut GraphBuilder, d: &G4Dims, lmax: u64, nch: u64) -> AssistKv {
    let bf = SynDataType::Bf16;
    let f32t = SynDataType::Float;
    let lg = d
        .src_g
        .expect("a global layer with keys (checked in from_spec)");
    let cache = (
        gb.get_or_add_persistent_tensor(
            format!("L{lg}_kcache"),
            bf,
            &[d.g_dh, G4_CHUNK, d.g_nkv * nch],
        ),
        gb.get_or_add_persistent_tensor(
            format!("L{lg}_vcache"),
            bf,
            &[d.g_dh, G4_CHUNK, d.g_nkv * nch],
        ),
    );
    let ring = d.src_s.map(|ls| {
        (
            gb.get_or_add_persistent_tensor(format!("L{ls}_kring"), bf, &[d.s_dh, d.ring, d.s_nkv]),
            gb.get_or_add_persistent_tensor(format!("L{ls}_vring"), bf, &[d.s_dh, d.ring, d.s_nkv]),
        )
    });
    let rope_len = crate::verified::g4l_draft_rope_table_len(
        crate::verified::G4LaneDrafter::G4LdAssist,
        lmax,
        0,
    )
    .expect("assist rope table length overflow");
    let global = (
        gb.get_or_add_persistent_tensor("rope_c", f32t, &[d.rope_width(true), rope_len]),
        gb.get_or_add_persistent_tensor("rope_s", f32t, &[d.rope_width(true), rope_len]),
    );
    let sliding = ring.is_some().then(|| {
        (
            gb.get_or_add_persistent_tensor("rope_sc", f32t, &[d.rope_width(false), rope_len]),
            gb.get_or_add_persistent_tensor("rope_ss", f32t, &[d.rope_width(false), rope_len]),
        )
    });
    AssistKv {
        ring,
        cache,
        rope: G4Rope { global, sliding },
    }
}

/// Appends one drafter pass: `(tok {1}, h {backbone, 1})` at position `cursor` (keys below it are
/// in view) -> `(draft {1}, h' {backbone, 1})`. `pre`: name prefix of the pass's activations.
#[allow(clippy::too_many_arguments)]
fn append_assist_pass(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    a: &G4Assist,
    kv: &AssistKv,
    pre: &str,
    tok: TensorId,
    h: TensorId,
    cursor: TensorId,
    nch: u64,
) -> (TensorId, TensorId) {
    let bf = SynDataType::Bf16;
    let f32t = SynDataType::Float;
    let i32t = SynDataType::Int32;
    let (hd, bh) = (a.hid, a.backbone);
    let norm = |gb: &mut GraphBuilder, x: TensorId, w: &str, y: &str| {
        g4_norm(gb, x, w, &format!("{pre}{y}"), hd, 1, false)
    };

    // input: the target's scaled embedding of the token beside the hidden state
    let table = gb.get_or_add_persistent_tensor("embed_table", bf, &[bh, a.vocab]);
    let sc = gb.get_or_add_persistent_tensor("embed_scale", bf, &[1, 1]);
    let e0 = gb.add_persistent_tensor(format!("{pre}e0"), bf, &[bh, 1]);
    let e = gb.add_persistent_tensor(format!("{pre}e"), bf, &[bh, 1]);
    gb.op_gather_bf16(format!("{pre}embed"), table, tok, e0, 1);
    gb.op_mult_bf16(format!("{pre}embed_scale"), e0, sc, e);
    let xin = gb.add_persistent_tensor(format!("{pre}xin"), bf, &[2 * bh, 1]);
    gb.op_concat(format!("{pre}xin_cat"), &[e, h], xin, 0);
    let mut x = g4_linear(gb, xin, "gd_pre", 2 * bh, hd, 1, &format!("{pre}x0"));

    for (l, &glob) in a.glob.iter().enumerate() {
        let w = format!("gd{l}_");
        let p = format!("l{l}_");
        let (nkv, dh) = d.heads(glob);
        let gq = a.nh / nkv;
        let (c, nchl) = if glob { (G4_CHUNK, nch) } else { (d.ring, 1) };
        let b = nkv * nchl;
        let (kc, vc) = if glob {
            kv.cache
        } else {
            kv.ring.expect("checked in check_target")
        };
        let (rc, rs) = if glob {
            kv.rope.global
        } else {
            kv.rope.sliding.expect("sliding tables declared")
        };
        let hn = norm(gb, x, &format!("{w}w_in"), &format!("{p}h"));
        let q = g4_linear(
            gb,
            hn,
            &format!("{w}W_qg"),
            hd,
            a.nh * dh,
            1,
            &format!("{pre}{p}q"),
        );
        let qn_w = gb.get_or_add_persistent_tensor(format!("{w}qn_w"), f32t, &[dh]);
        let qb = gb.add_persistent_tensor(format!("{pre}{p}qb"), bf, &[dh, gq, b]);
        // node params: coff = 0, same = 1 (every row at the cursor's position)
        gb.add_node(
            "gaudium_ga_qprep",
            format!("{pre}{p}qprep"),
            &[q, qn_w, rc, rs, cursor],
            &[qb],
            &u32_params(&[0, 1]),
        );
        let scores = gb.add_persistent_tensor(format!("{pre}{p}scores"), f32t, &[c, gq, b]);
        gb.op_batch_gemm(format!("{pre}{p}qk"), qb, kc, scores, false, true);
        let pm = gb.add_persistent_tensor(format!("{pre}{p}P"), bf, &[c, gq, b]);
        let stats = gb.add_persistent_tensor(format!("{pre}{p}stats"), f32t, &[64, 2, gq, b]);
        if glob {
            // node params: T, nch, coff, mode 1 (positions below the cursor)
            gb.add_node(
                "gaudium_attn_softmax_chunk",
                format!("{pre}{p}softmax"),
                &[scores, cursor],
                &[pm, stats],
                &u32_params(&[1, nch as u32, 0, 1]),
            );
        } else {
            // node params: T, coff, W, mode 1 (the W + 1 most recent validated positions)
            gb.add_node(
                "gaudium_ga_softmax_ring",
                format!("{pre}{p}softmax"),
                &[scores, cursor],
                &[pm, stats],
                &u32_params(&[1, 0, d.window as u32 + 1, 1]),
            );
        }
        let aop = gb.add_persistent_tensor(format!("{pre}{p}ao_part"), f32t, &[dh, gq, b]);
        gb.op_batch_gemm(format!("{pre}{p}pv"), pm, vc, aop, false, false);
        let ao = gb.add_persistent_tensor(format!("{pre}{p}ao"), f32t, &[dh, gq, nkv]);
        gb.add_node(
            "gaudium_ga_combine",
            format!("{pre}{p}combine"),
            &[aop, stats],
            &[ao],
            &u32_params(&[nchl as u32]),
        );
        let core = gb.add_persistent_tensor(format!("{pre}{p}core"), bf, &[a.nh * dh, 1]);
        gb.add_node(
            "gaudium_ga_post",
            format!("{pre}{p}attn_post"),
            &[ao],
            &[core],
            &[],
        );
        let attn = g4_linear(
            gb,
            core,
            &format!("{w}W_o"),
            a.nh * dh,
            hd,
            1,
            &format!("{pre}{p}attn"),
        );
        let pa = norm(gb, attn, &format!("{w}w_pa"), &format!("{p}pa"));
        let x2 = gb.add_persistent_tensor(format!("{pre}{p}x2"), bf, &[hd, 1]);
        gb.op_add_bf16(format!("{pre}{p}x2_add"), x, pa, x2);
        let h2 = norm(gb, x2, &format!("{w}w_post"), &format!("{p}h2"));
        let gate = g4_linear(
            gb,
            h2,
            &format!("{w}W_gate"),
            hd,
            a.inter,
            1,
            &format!("{pre}{p}gate"),
        );
        let up = g4_linear(
            gb,
            h2,
            &format!("{w}W_up"),
            hd,
            a.inter,
            1,
            &format!("{pre}{p}up"),
        );
        let m = gb.add_persistent_tensor(format!("{pre}{p}m"), bf, &[a.inter, 1]);
        gb.add_node(
            "gaudium_ga_gelu",
            format!("{pre}{p}gelu"),
            &[gate, up],
            &[m],
            &[],
        );
        let mo = g4_linear(
            gb,
            m,
            &format!("{w}W_down"),
            a.inter,
            hd,
            1,
            &format!("{pre}{p}mlp"),
        );
        let pf = norm(gb, mo, &format!("{w}w_pf"), &format!("{p}pf"));
        let xs = gb.add_persistent_tensor(format!("{pre}{p}xs"), bf, &[hd, 1]);
        gb.op_add_bf16(format!("{pre}{p}xs_add"), x2, pf, xs);
        let ls = gb.get_or_add_persistent_tensor(format!("{w}ls"), bf, &[1, 1]);
        let out = gb.add_persistent_tensor(format!("{pre}{p}out"), bf, &[hd, 1]);
        gb.op_mult_bf16(format!("{pre}{p}lscale"), xs, ls, out);
        x = out;
    }

    let y = norm(gb, x, "gd_w_final", "y");
    let tok_out = gb.add_persistent_tensor(format!("{pre}tok"), i32t, &[1, 1]);
    match a.ordered {
        None => {
            // the drafter's own tied table over the whole vocabulary (no soft cap)
            let logits = g4_linear(gb, y, "gd_table", hd, a.vocab, 1, &format!("{pre}logits"));
            gb.add_node(
                "gaudium_ga_argmax",
                format!("{pre}argmax"),
                &[logits],
                &[tok_out],
                &[],
            );
        }
        Some((nc, tk, vpc)) => {
            // ordered embeddings: the `tk` clusters whose centroid scores highest, then the best
            // of their `vpc` tokens each
            let ncand = tk * vpc;
            let gp = GatherParams { axis: 1 };
            let cl = g4_linear(gb, y, "gd_centroids", hd, nc, 1, &format!("{pre}cl"));
            let tv = gb.add_persistent_tensor(format!("{pre}ctop_v"), bf, &[tk, 1]);
            let ti = gb.add_persistent_tensor(format!("{pre}ctop_i"), i32t, &[tk, 1]);
            let tp = TopkParams {
                bsw: tk as u32,
                axis: 0,
                bottom_k: 0,
            };
            gb.add_node(
                "topk",
                format!("{pre}ctop"),
                &[cl],
                &[tv, ti],
                as_param_bytes(&tp),
            );
            let ti1 = g4_view(gb, ti, &format!("{pre}ctop_i1"), i32t, &[tk]);
            let ord = gb.get_or_add_persistent_tensor("gd_order", i32t, &[vpc, nc]);
            let sel = gb.add_persistent_tensor(format!("{pre}csel"), i32t, &[vpc, tk]);
            gb.add_node(
                "gather_fwd_i32",
                format!("{pre}csel_gather"),
                &[ord, ti1],
                &[sel],
                as_param_bytes(&gp),
            );
            let sel_flat = g4_view(gb, sel, &format!("{pre}csel_flat"), i32t, &[ncand]);
            let tab = gb.get_or_add_persistent_tensor("gd_table", bf, &[hd, a.vocab]);
            let emb = gb.add_persistent_tensor(format!("{pre}cemb"), bf, &[hd, ncand]);
            gb.op_gather_bf16(format!("{pre}cemb_gather"), tab, sel_flat, emb, 1);
            let lg = gb.add_persistent_tensor(format!("{pre}clogits"), bf, &[ncand, 1]);
            gb.op_gemm(format!("{pre}clogits_gemm"), y, emb, lg, false, true);
            let am = gb.add_persistent_tensor(format!("{pre}cbest"), i32t, &[1, 1]);
            gb.add_node(
                "gaudium_ga_argmax",
                format!("{pre}cargmax"),
                &[lg],
                &[am],
                &[],
            );
            let sel_row = g4_view(gb, sel, &format!("{pre}csel_row"), i32t, &[1, ncand]);
            let am1 = g4_view(gb, am, &format!("{pre}cbest1"), i32t, &[1]);
            gb.add_node(
                "gather_fwd_i32",
                format!("{pre}ctok_gather"),
                &[sel_row, am1],
                &[tok_out],
                as_param_bytes(&gp),
            );
        }
    }
    let tok1 = g4_view(gb, tok_out, &format!("{pre}tok1"), i32t, &[1]);
    let h_out = g4_linear(gb, y, "gd_post", hd, bh, 1, &format!("{pre}hout"));
    (tok1, h_out)
}

/// Appends `kd` chained drafter passes from `(tok, h)` and returns `[tok, draft 1, .., draft kd]`
/// as the `{1}` id tensors of a concatenation.
#[allow(clippy::too_many_arguments)]
fn append_assist_chain(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    a: &G4Assist,
    kv: &AssistKv,
    tok: TensorId,
    h: TensorId,
    cursor: TensorId,
    nch: u64,
    kd: u64,
) -> Vec<TensorId> {
    let mut parts = vec![tok];
    let (mut tok, mut h) = (tok, h);
    for j in 1..=kd {
        let (t1, h1) = append_assist_pass(gb, d, a, kv, &format!("gp{j}_"), tok, h, cursor, nch);
        parts.push(t1);
        tok = t1;
        h = h1;
    }
    parts
}

/// Speculative step `g_g4v_T{t}_D{kd}_C{nch}`: verify `t` rows, accept on the card, draft `kd`
/// tokens for the next step (module docs). `kd = 0`: `next_ids` is the accepted token alone.
pub fn build_spec_step_graph(
    d: &G4Dims,
    sc: &G4SpecCfg,
    lmax: u64,
    nch: u64,
    t: u64,
    kd: u64,
) -> GraphBuilder {
    let i32t = SynDataType::Int32;
    let tag = match sc.drafter {
        G4Drafter::Assist(_) => "v",
        G4Drafter::DFlash(_) => "df",
    };
    let mut gb = g4_graph(d, format!("g_g4{tag}_T{t}_D{kd}_C{nch}"), &sc.elf_hashes);
    let ids = gb.add_persistent_tensor("ids", i32t, &[t]);
    let cursor = gb.add_persistent_tensor("cursor", i32t, &[1]);
    let (h_final, _) = append_g4_trunk(&mut gb, d, ids, cursor, lmax, nch, t);
    let (_, tokens) = append_g4_head(&mut gb, d, h_final, t);

    // chain tables: parent[t] = t - 1, depth[t] = t (the shared iota buffers)
    let parent = gb.get_or_add_persistent_tensor("sp_parent", i32t, &[t]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32t, &[t]);
    let a_out = gb.add_persistent_tensor("a_out", i32t, &[1]);
    let cursor_out = gb.add_persistent_tensor("cursor_out", i32t, &[1]);
    let emitted = gb.add_persistent_tensor("emitted", i32t, &[t]);
    let fix_out = gb.add_persistent_tensor("fix_out", i32t, &[2]);
    gb.add_node(
        "gaudium_accept_t",
        "accept",
        &[ids, tokens, cursor, parent, depth],
        &[a_out, cursor_out, emitted, fix_out],
        &[],
    );

    let next_ids = gb.add_persistent_tensor("next_ids", i32t, &[kd + 1]);
    let a = match &sc.drafter {
        G4Drafter::Assist(a) => a,
        G4Drafter::DFlash(c) => {
            dflash::append_step(
                &mut gb,
                d,
                c,
                t,
                kd,
                cursor,
                depth,
                tokens,
                a_out,
                cursor_out,
                next_ids,
                lmax,
                sc.df_ring(),
            );
            return gb;
        }
    };
    if kd == 0 {
        gb.add_node(
            "gaudium_sel",
            "next_ids",
            &[tokens, a_out],
            &[next_ids],
            &[],
        );
        return gb;
    }
    // the drafter starts from the accepted row: its arg-max and its final-norm state
    let tok0 = gb.add_persistent_tensor("g4_tok0", i32t, &[1]);
    gb.add_node("gaudium_sel", "g4_tok0_sel", &[tokens, a_out], &[tok0], &[]);
    let h0 = gb.add_persistent_tensor("g4_h0", SynDataType::Bf16, &[d.hid, 1]);
    gb.op_gather_bf16("g4_h0_pick", h_final, a_out, h0, 1);
    let kv = assist_kv(&mut gb, d, lmax, nch);
    let parts = append_assist_chain(&mut gb, d, a, &kv, tok0, h0, cursor_out, nch, kd);
    gb.op_concat("next_ids", &parts, next_ids, 0);
    gb
}

/// First block after a prefill `g_g4v_blk0_D{kd}_C{nch}`: `kd` drafter passes from the last
/// prompt row (`b0_tok`: the prefill's token, `b0_h`: that row's final-norm state, `b0_cur`: the
/// token's position) -> `b0_ids = [b0_tok, kd drafts]`, the first step's ids.
pub fn build_block0_graph(
    d: &G4Dims,
    sc: &G4SpecCfg,
    lmax: u64,
    nch: u64,
    kd: u64,
) -> GraphBuilder {
    let i32t = SynDataType::Int32;
    let a = match &sc.drafter {
        G4Drafter::Assist(a) => a,
        G4Drafter::DFlash(c) => {
            // a block drafter reads its own context state: one recipe for every chunk count
            let mut gb = g4_graph(d, format!("g_g4df_blk0_D{kd}"), &sc.elf_hashes);
            dflash::append_block0(&mut gb, c, kd, lmax, sc.df_ring());
            return gb;
        }
    };
    let mut gb = g4_graph(d, format!("g_g4v_blk0_D{kd}_C{nch}"), &sc.elf_hashes);
    let tok = gb.add_persistent_tensor("b0_tok", i32t, &[1]);
    let h = gb.add_persistent_tensor("b0_h", SynDataType::Bf16, &[d.hid, 1]);
    let cur = gb.add_persistent_tensor("b0_cur", i32t, &[1]);
    let kv = assist_kv(&mut gb, d, lmax, nch);
    let parts = append_assist_chain(&mut gb, d, a, &kv, tok, h, cur, nch, kd);
    let ids = gb.add_persistent_tensor("b0_ids", i32t, &[kd + 1]);
    gb.op_concat("b0_ids", &parts, ids, 0);
    gb
}

/// Name of a batched speculative Gemma 4 step recipe.
pub(super) fn batched_spec_step_name(
    sc: &G4SpecCfg,
    b: u64,
    t: u64,
    kd: u64,
    nch: u64,
    sampled: bool,
) -> String {
    let tag = match sc.drafter {
        G4Drafter::Assist(_) => "v",
        G4Drafter::DFlash(_) => "df",
    };
    let s = if sampled { "s" } else { "" };
    format!("g_g4{tag}_{s}B{b}_T{t}_D{kd}_C{nch}")
}

/// Declares (or finds) and marks kept each slot's target K / V cache and sliding ring read by
/// the assistant drafter, plus the shared RoPE tables.
fn assist_slot_kv(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    lmax: u64,
    nch: u64,
    b: usize,
) -> (Vec<(TensorId, TensorId)>, Vec<Option<(TensorId, TensorId)>>, G4Rope) {
    let bf = SynDataType::Bf16;
    let f32t = SynDataType::Float;
    let lg = d
        .src_g
        .expect("a global layer with keys (checked in from_spec)");
    let mut caches = Vec::with_capacity(b);
    let mut rings = Vec::with_capacity(b);
    for j in 0..b {
        let sp = format!("s{j}_");
        let kc = gb.get_or_add_persistent_tensor(
            format!("{sp}L{lg}_kcache"),
            bf,
            &[d.g_dh, G4_CHUNK, d.g_nkv * nch],
        );
        let vc = gb.get_or_add_persistent_tensor(
            format!("{sp}L{lg}_vcache"),
            bf,
            &[d.g_dh, G4_CHUNK, d.g_nkv * nch],
        );
        gb.mark_kept(kc);
        gb.mark_kept(vc);
        caches.push((kc, vc));
        let ring = d.src_s.map(|ls| {
            let kr = gb.get_or_add_persistent_tensor(
                format!("{sp}L{ls}_kring"),
                bf,
                &[d.s_dh, d.ring, d.s_nkv],
            );
            let vr = gb.get_or_add_persistent_tensor(
                format!("{sp}L{ls}_vring"),
                bf,
                &[d.s_dh, d.ring, d.s_nkv],
            );
            gb.mark_kept(kr);
            gb.mark_kept(vr);
            (kr, vr)
        });
        rings.push(ring);
    }
    let rope_len = crate::verified::g4l_draft_rope_table_len(
        crate::verified::G4LaneDrafter::G4LdAssist,
        lmax,
        0,
    )
    .expect("assist rope table length overflow");
    let global = (
        gb.get_or_add_persistent_tensor("rope_c", f32t, &[d.rope_width(true), rope_len]),
        gb.get_or_add_persistent_tensor("rope_s", f32t, &[d.rope_width(true), rope_len]),
    );
    let sliding = d.src_s.map(|_| {
        (
            gb.get_or_add_persistent_tensor("rope_sc", f32t, &[d.rope_width(false), rope_len]),
            gb.get_or_add_persistent_tensor("rope_ss", f32t, &[d.rope_width(false), rope_len]),
        )
    });
    (caches, rings, G4Rope { global, sliding })
}

/// One batched assistant drafter pass across `b` slots: batches `embed`, `gd_pre`, every
/// drafter layer's norms/GEMMs, `gd_w_final`, and logit head / ordered-centroid topk over `b`
/// columns in workspace intermediates; splits only per-slot `gaudium_ga_qprep`/attention (and
/// per-slot ordered candidate gather/GEMM when `a.ordered.is_some()`). Returns `(tok1[j],
/// h_out)` (`h_out` is `None` on the last pass).
#[allow(clippy::too_many_arguments)]
fn append_batched_assist_pass(
    gb: &mut GraphBuilder,
    d: &G4Dims,
    a: &G4Assist,
    caches: &[(TensorId, TensorId)],
    rings: &[Option<(TensorId, TensorId)>],
    rope: &G4Rope,
    pre: &str,
    tok_batch: TensorId,
    h_batch: TensorId,
    cursors: &[TensorId],
    nch: u64,
    emit_h_out: bool,
) -> (Vec<TensorId>, Option<TensorId>) {
    let bf = SynDataType::Bf16;
    let f32t = SynDataType::Float;
    let i32t = SynDataType::Int32;
    let b = cursors.len();
    let bu = b as u64;
    let (hd, bh) = (a.hid, a.backbone);
    let row = d.norm.row_norm(false);
    let norm = |gb: &mut GraphBuilder, x: TensorId, w: &str, y: &str| {
        g4_norm_as(gb, x, w, &format!("{pre}{y}"), hd, bu, row, true)
    };

    let table = gb.get_or_add_persistent_tensor("embed_table", bf, &[bh, a.vocab]);
    let sc = gb.get_or_add_persistent_tensor("embed_scale", bf, &[1, 1]);
    let e0 = gb.add_intermediate(format!("{pre}e0"), bf, &[bh, bu]);
    let e = gb.add_intermediate(format!("{pre}e"), bf, &[bh, bu]);
    gb.op_gather_bf16(format!("{pre}embed"), table, tok_batch, e0, 1);
    gb.op_mult_bf16(format!("{pre}embed_scale"), e0, sc, e);
    let xin = gb.add_intermediate(format!("{pre}xin"), bf, &[2 * bh, bu]);
    gb.op_concat(format!("{pre}xin_cat"), &[e, h_batch], xin, 0);
    let mut x = g4_linear_as(gb, xin, "gd_pre", 2 * bh, hd, bu, &format!("{pre}x0"), true);

    for (l, &glob) in a.glob.iter().enumerate() {
        let w = format!("gd{l}_");
        let p = format!("l{l}_");
        let (nkv, dh) = d.heads(glob);
        let gq = a.nh / nkv;
        let (c, nchl) = if glob { (G4_CHUNK, nch) } else { (d.ring, 1) };
        let b_kv = nkv * nchl;
        let (rc, rs) = if glob {
            rope.global
        } else {
            rope.sliding.expect("sliding tables declared")
        };
        let hn = norm(gb, x, &format!("{w}w_in"), &format!("{p}h"));
        let q = g4_linear_as(
            gb,
            hn,
            &format!("{w}W_qg"),
            hd,
            a.nh * dh,
            bu,
            &format!("{pre}{p}q"),
            true,
        );
        let q_slots = split_cols(gb, q, bf, a.nh * dh, bu, &format!("{pre}{p}q"));
        let qn_w = gb.get_or_add_persistent_tensor(format!("{w}qn_w"), f32t, &[dh]);

        let mut cores = Vec::with_capacity(b);
        for j in 0..b {
            let sp = format!("{pre}s{j}_{p}");
            let (kc, vc) = if glob {
                caches[j]
            } else {
                rings[j].expect("checked in check_target")
            };
            let qb = gb.add_intermediate(format!("{sp}qb"), bf, &[dh, gq, b_kv]);
            gb.add_node(
                "gaudium_ga_qprep",
                format!("{sp}qprep"),
                &[q_slots[j], qn_w, rc, rs, cursors[j]],
                &[qb],
                &u32_params(&[0, 1]),
            );
            let scores = gb.add_intermediate(format!("{sp}scores"), f32t, &[c, gq, b_kv]);
            gb.op_batch_gemm(format!("{sp}qk"), qb, kc, scores, false, true);
            let pm = gb.add_intermediate(format!("{sp}P"), bf, &[c, gq, b_kv]);
            let stats = gb.add_intermediate(format!("{sp}stats"), f32t, &[64, 2, gq, b_kv]);
            if glob {
                gb.add_node(
                    "gaudium_attn_softmax_chunk",
                    format!("{sp}softmax"),
                    &[scores, cursors[j]],
                    &[pm, stats],
                    &u32_params(&[1, nch as u32, 0, 1]),
                );
            } else {
                gb.add_node(
                    "gaudium_ga_softmax_ring",
                    format!("{sp}softmax"),
                    &[scores, cursors[j]],
                    &[pm, stats],
                    &u32_params(&[1, 0, d.window as u32 + 1, 1]),
                );
            }
            let aop = gb.add_intermediate(format!("{sp}ao_part"), f32t, &[dh, gq, b_kv]);
            gb.op_batch_gemm(format!("{sp}pv"), pm, vc, aop, false, false);
            let ao = gb.add_intermediate(format!("{sp}ao"), f32t, &[dh, gq, nkv]);
            gb.add_node(
                "gaudium_ga_combine",
                format!("{sp}combine"),
                &[aop, stats],
                &[ao],
                &u32_params(&[nchl as u32]),
            );
            let core_j = gb.add_intermediate(format!("{sp}core"), bf, &[a.nh * dh, 1]);
            gb.add_node(
                "gaudium_ga_post",
                format!("{sp}attn_post"),
                &[ao],
                &[core_j],
                &[],
            );
            cores.push(core_j);
        }

        let core = gb.add_intermediate(format!("{pre}{p}core"), bf, &[a.nh * dh, bu]);
        gb.op_concat(format!("{pre}{p}core_cat"), &cores, core, 1);
        let attn = g4_linear_as(
            gb,
            core,
            &format!("{w}W_o"),
            a.nh * dh,
            hd,
            bu,
            &format!("{pre}{p}attn"),
            true,
        );
        let pa = norm(gb, attn, &format!("{w}w_pa"), &format!("{p}pa"));
        let x2 = gb.add_intermediate(format!("{pre}{p}x2"), bf, &[hd, bu]);
        gb.op_add_bf16(format!("{pre}{p}x2_add"), x, pa, x2);
        let h2 = norm(gb, x2, &format!("{w}w_post"), &format!("{p}h2"));
        let gate = g4_linear_as(
            gb,
            h2,
            &format!("{w}W_gate"),
            hd,
            a.inter,
            bu,
            &format!("{pre}{p}gate"),
            true,
        );
        let up = g4_linear_as(
            gb,
            h2,
            &format!("{w}W_up"),
            hd,
            a.inter,
            bu,
            &format!("{pre}{p}up"),
            true,
        );
        let m = gb.add_intermediate(format!("{pre}{p}m"), bf, &[a.inter, bu]);
        gb.add_node(
            "gaudium_ga_gelu",
            format!("{pre}{p}gelu"),
            &[gate, up],
            &[m],
            &[],
        );
        let mo = g4_linear_as(
            gb,
            m,
            &format!("{w}W_down"),
            a.inter,
            hd,
            bu,
            &format!("{pre}{p}mlp"),
            true,
        );
        let pf = norm(gb, mo, &format!("{w}w_pf"), &format!("{p}pf"));
        let xs = gb.add_intermediate(format!("{pre}{p}xs"), bf, &[hd, bu]);
        gb.op_add_bf16(format!("{pre}{p}xs_add"), x2, pf, xs);
        let ls = gb.get_or_add_persistent_tensor(format!("{w}ls"), bf, &[1, 1]);
        let out = gb.add_intermediate(format!("{pre}{p}out"), bf, &[hd, bu]);
        gb.op_mult_bf16(format!("{pre}{p}lscale"), xs, ls, out);
        x = out;
    }

    let y = norm(gb, x, "gd_w_final", "y");
    let tok1s: Vec<TensorId> = match a.ordered {
        None => {
            let logits = g4_linear_as(gb, y, "gd_table", hd, a.vocab, bu, &format!("{pre}logits"), true);
            let tok_all = gb.add_intermediate(format!("{pre}tok_all"), i32t, &[1, bu]);
            gb.add_node(
                "gaudium_ga_argmax",
                format!("{pre}argmax"),
                &[logits],
                &[tok_all],
                &[],
            );
            let cols = split_cols(gb, tok_all, i32t, 1, bu, &format!("{pre}tok"));
            cols.into_iter()
                .enumerate()
                .map(|(j, col)| g4_view(gb, col, &format!("{pre}s{j}_tok1"), i32t, &[1]))
                .collect()
        }
        Some((nc, tk, vpc)) => {
            let ncand = tk * vpc;
            let gp = GatherParams { axis: 1 };
            let cl = g4_linear_as(gb, y, "gd_centroids", hd, nc, bu, &format!("{pre}cl"), true);
            let tv = gb.add_intermediate(format!("{pre}ctop_v"), bf, &[tk, bu]);
            let ti = gb.add_intermediate(format!("{pre}ctop_i"), i32t, &[tk, bu]);
            let tp = TopkParams {
                bsw: tk as u32,
                axis: 0,
                bottom_k: 0,
            };
            gb.add_node(
                "topk",
                format!("{pre}ctop"),
                &[cl],
                &[tv, ti],
                as_param_bytes(&tp),
            );
            let ti_cols = split_cols(gb, ti, i32t, tk, bu, &format!("{pre}ti"));
            let y_cols = split_cols(gb, y, bf, hd, bu, &format!("{pre}y"));
            let ord = gb.get_or_add_persistent_tensor("gd_order", i32t, &[vpc, nc]);
            let tab = gb.get_or_add_persistent_tensor("gd_table", bf, &[hd, a.vocab]);
            (0..b)
                .map(|j| {
                    let sp = format!("{pre}s{j}_");
                    let ti1 = g4_view(gb, ti_cols[j], &format!("{sp}ctop_i1"), i32t, &[tk]);
                    let sel = gb.add_intermediate(format!("{sp}csel"), i32t, &[vpc, tk]);
                    gb.add_node(
                        "gather_fwd_i32",
                        format!("{sp}csel_gather"),
                        &[ord, ti1],
                        &[sel],
                        as_param_bytes(&gp),
                    );
                    let sel_flat = g4_view(gb, sel, &format!("{sp}csel_flat"), i32t, &[ncand]);
                    let emb = gb.add_intermediate(format!("{sp}cemb"), bf, &[hd, ncand]);
                    gb.op_gather_bf16(format!("{sp}cemb_gather"), tab, sel_flat, emb, 1);
                    let lg = gb.add_intermediate(format!("{sp}clogits"), bf, &[ncand, 1]);
                    gb.op_gemm(format!("{sp}clogits_gemm"), y_cols[j], emb, lg, false, true);
                    let am = gb.add_intermediate(format!("{sp}cbest"), i32t, &[1, 1]);
                    gb.add_node(
                        "gaudium_ga_argmax",
                        format!("{sp}cargmax"),
                        &[lg],
                        &[am],
                        &[],
                    );
                    let tok_out = gb.add_intermediate(format!("{sp}tok"), i32t, &[1, 1]);
                    let sel_row = g4_view(gb, sel, &format!("{sp}csel_row"), i32t, &[1, ncand]);
                    let am1 = g4_view(gb, am, &format!("{sp}cbest1"), i32t, &[1]);
                    gb.add_node(
                        "gather_fwd_i32",
                        format!("{sp}ctok_gather"),
                        &[sel_row, am1],
                        &[tok_out],
                        as_param_bytes(&gp),
                    );
                    g4_view(gb, tok_out, &format!("{sp}tok1"), i32t, &[1])
                })
                .collect()
        }
    };
    let h_out = emit_h_out.then(|| {
        g4_linear_as(gb, y, "gd_post", hd, bh, bu, &format!("{pre}hout"), true)
    });
    (tok1s, h_out)
}

/// Batched Gemma 4 speculative step (`g_g4{v|df}_[s]B{b}_T{t}_D{kd}_C{nch}`) for `b` active
/// lanes of `t` verify rows each, producing `kd` drafts per slot. Keep the target and drafter
/// caches, including DFlash block buffers. Other activations use the intermediate workspace.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_batched_spec_step_graph(
    d: &G4Dims,
    sc: &G4SpecCfg,
    lmax: u64,
    nch: u64,
    b: u64,
    t: u64,
    kd: u64,
    sampled: bool,
    elf_hashes: &[(String, String)],
) -> GraphBuilder {
    let i32t = SynDataType::Int32;
    let bu = b as usize;
    let rows = b * t;
    let ts = vec![t; bu];
    let mut gb = g4_graph(
        d,
        batched_spec_step_name(sc, b, t, kd, nch, sampled),
        elf_hashes,
    );
    gb.set_noreuse(true);

    let ids: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("s{j}_ids"), i32t, &[t]))
        .collect();
    let cursors: Vec<TensorId> = (0..b)
        .map(|j| gb.add_persistent_tensor(format!("s{j}_cursor"), i32t, &[1]))
        .collect();
    let all_ids = gb.add_intermediate("ids_all", i32t, &[rows]);
    gb.op_concat("ids_cat", &ids, all_ids, 0);

    let (h_final, layer_out) =
        append_g4_trunk_batched(&mut gb, d, all_ids, &cursors, &ts, lmax, nch);
    let logits = append_g4_logits_as(&mut gb, d, h_final, rows, true);

    let tokens: Vec<TensorId> = if sampled {
        let cols = split_groups(&mut gb, logits, SynDataType::Bf16, d.vocab, &ts, "logits");
        (0..bu)
            .map(|j| {
                let sp = format!("s{j}_");
                let tok = gb.add_intermediate(format!("{sp}tokens"), i32t, &[1, t]);
                let at = crate::engine::sampler::SamplerAt {
                    base: cursors[j],
                    off: 0,
                    role: 0,
                };
                crate::engine::sampler::append_sampler_as(
                    &mut gb,
                    cols[j],
                    d.vocab,
                    t,
                    &at,
                    &format!("{sp}tokens"),
                    &format!("{sp}samp_f"),
                    &format!("{sp}samp_i"),
                    Some(tok),
                )
            })
            .collect()
    } else {
        let all = gb.add_intermediate("tokens_all", i32t, &[1, rows]);
        gb.add_node("gaudium_ga_argmax", "argmax", &[logits], &[all], &[]);
        split_groups(&mut gb, all, i32t, 1, &ts, "tokens")
    };

    let parent = gb.get_or_add_persistent_tensor("sp_parent", i32t, &[t]);
    let depth = gb.get_or_add_persistent_tensor("sp_depth", i32t, &[t]);
    let mut a_outs = Vec::with_capacity(bu);
    let mut cursor_outs = Vec::with_capacity(bu);
    let mut next_ids = Vec::with_capacity(bu);
    for j in 0..bu {
        let sp = format!("s{j}_");
        let a_out = gb.add_intermediate(format!("{sp}a_out"), i32t, &[1]);
        let cursor_out = gb.add_persistent_tensor(format!("{sp}cursor_out"), i32t, &[1]);
        let emitted = gb.add_persistent_tensor(format!("{sp}emitted"), i32t, &[t]);
        let fix_out = gb.add_intermediate(format!("{sp}fix_out"), i32t, &[2]);
        gb.add_node(
            "gaudium_accept_t",
            format!("{sp}accept"),
            &[ids[j], tokens[j], cursors[j], parent, depth],
            &[a_out, cursor_out, emitted, fix_out],
            &[],
        );
        a_outs.push(a_out);
        cursor_outs.push(cursor_out);
        next_ids.push(gb.add_persistent_tensor(format!("{sp}next_ids"), i32t, &[kd + 1]));
    }

    let a = match &sc.drafter {
        G4Drafter::Assist(a) => a,
        G4Drafter::DFlash(c) => {
            dflash::append_step_batched(
                &mut gb,
                d,
                c,
                bu,
                t,
                kd,
                &layer_out,
                &cursors,
                depth,
                &tokens,
                &a_outs,
                &cursor_outs,
                &next_ids,
                lmax,
                sc.df_ring(),
            );
            return gb;
        }
    };

    if kd == 0 {
        for j in 0..bu {
            gb.add_node(
                "gaudium_sel",
                format!("s{j}_next_ids"),
                &[tokens[j], a_outs[j]],
                &[next_ids[j]],
                &[],
            );
        }
        return gb;
    }

    let h_slots = split_groups(&mut gb, h_final, SynDataType::Bf16, d.hid, &ts, "g4_hf");
    let mut parts: Vec<Vec<TensorId>> = vec![Vec::with_capacity(kd as usize + 1); bu];
    let mut tok0s = Vec::with_capacity(bu);
    let mut h0s = Vec::with_capacity(bu);
    for j in 0..bu {
        let sp = format!("s{j}_");
        let tok0 = gb.add_intermediate(format!("{sp}g4_tok0"), i32t, &[1]);
        gb.add_node("gaudium_sel", format!("{sp}g4_tok0_sel"), &[tokens[j], a_outs[j]], &[tok0], &[]);
        let h0 = gb.add_intermediate(format!("{sp}g4_h0"), SynDataType::Bf16, &[d.hid, 1]);
        gb.op_gather_bf16(format!("{sp}g4_h0_pick"), h_slots[j], a_outs[j], h0, 1);
        parts[j].push(tok0);
        tok0s.push(tok0);
        h0s.push(h0);
    }

    let (caches, rings, rope) = assist_slot_kv(&mut gb, d, lmax, nch, bu);
    let mut tok_batch = gb.add_intermediate("gp_tok0", i32t, &[b]);
    gb.op_concat("gp_tok0_cat", &tok0s, tok_batch, 0);
    let mut h_batch = gb.add_intermediate("gp_h0", SynDataType::Bf16, &[d.hid, b]);
    gb.op_concat("gp_h0_cat", &h0s, h_batch, 1);

    for pass in 1..=kd {
        let emit_h = pass < kd;
        let (tok1s, next_h) = append_batched_assist_pass(
            &mut gb,
            d,
            a,
            &caches,
            &rings,
            &rope,
            &format!("gp{pass}_"),
            tok_batch,
            h_batch,
            &cursor_outs,
            nch,
            emit_h,
        );
        for (j, &tok1) in tok1s.iter().enumerate() {
            parts[j].push(tok1);
        }
        if emit_h {
            tok_batch = gb.add_intermediate(format!("gp{pass}_tok_cat"), i32t, &[b]);
            gb.op_concat(format!("gp{pass}_tok_cat_op"), &tok1s, tok_batch, 0);
            h_batch = next_h.expect("emit_h requested");
        }
    }
    for j in 0..bu {
        gb.op_concat(format!("s{j}_next_ids"), &parts[j], next_ids[j], 0);
    }
    gb
}

// ============================================================================
// Drafter weights
// ============================================================================

/// Device byte image of drafter / table tensor `name` (the forms of the target's packer: `W_qg`
/// rows in lane order inside each 128-row block, `qn_w` as an f32 table in the kernels' view).
pub(crate) fn pack_assist_weight(
    store: &SafetensorsStore,
    a: &G4Assist,
    name: &str,
) -> Result<Vec<u8>, String> {
    use crate::core::gemma4::deinterleave_channel_table;
    use crate::engine::gemma4_packer::lane_order_row;
    use crate::fp8::bf16_to_f32;

    let bytes = |full: &str, dtype: &str, elems: u64, width: u64| -> Result<&[u8], String> {
        let t = store
            .get(full)
            .map_err(|e| format!("drafter tensor '{full}': {e}"))?;
        if t.dtype != dtype || t.nbytes as u64 != elems * width {
            return Err(format!(
                "drafter tensor '{full}' is {} with {} bytes, expected {dtype} with {elems} elements",
                t.dtype, t.nbytes
            ));
        }
        store
            .tensor_bytes(full)
            .map_err(|e| format!("read '{full}': {e}"))?
            .ok_or_else(|| format!("drafter tensor '{full}' is not mapped"))
    };
    let bf = |full: &str, elems: u64| bytes(full, "BF16", elems, 2).map(<[u8]>::to_vec);
    let (h, bh) = (a.hid, a.backbone);
    match name {
        "gd_table" => return bf("model.embed_tokens.weight", a.vocab * h),
        "gd_pre" => return bf("pre_projection.weight", h * 2 * bh),
        "gd_post" => return bf("post_projection.weight", bh * h),
        "gd_w_final" => return bf("model.norm.weight", h),
        "gd_centroids" => {
            let (nc, _, _) = a.ordered.ok_or("gd_centroids on a full-table drafter")?;
            return bf("masked_embedding.centroids.weight", nc * h);
        }
        "gd_order" => {
            // int32 {vpc, clusters}: column c holds the token ids of cluster c, in the
            // checkpoint's order
            let src = bytes("masked_embedding.token_ordering", "I64", a.vocab, 8)?;
            let mut out = Vec::with_capacity(a.vocab as usize * 4);
            for &c in src.as_chunks::<8>().0 {
                let id = i64::from_le_bytes(c);
                if id < 0 || id as u64 >= a.vocab {
                    return Err(format!(
                        "drafter token_ordering holds id {id} outside the vocabulary"
                    ));
                }
                out.extend_from_slice(&(id as i32).to_le_bytes());
            }
            return Ok(out);
        }
        _ => {}
    }
    let rest = name
        .strip_prefix("gd")
        .ok_or_else(|| format!("unknown drafter tensor '{name}'"))?;
    let sep = rest
        .find('_')
        .ok_or_else(|| format!("malformed drafter tensor '{name}'"))?;
    let l: usize = rest[..sep]
        .parse()
        .map_err(|_| format!("invalid layer index in '{name}'"))?;
    if l >= a.glob.len() {
        return Err(format!("layer index out of range in '{name}'"));
    }
    let lp = format!("model.layers.{l}.");
    let qd = a.nh * a.dh(l);
    match &rest[sep + 1..] {
        "w_in" => bf(&format!("{lp}input_layernorm.weight"), h),
        "w_pa" => bf(&format!("{lp}post_attention_layernorm.weight"), h),
        "w_post" => bf(&format!("{lp}pre_feedforward_layernorm.weight"), h),
        "w_pf" => bf(&format!("{lp}post_feedforward_layernorm.weight"), h),
        "ls" => bf(&format!("{lp}layer_scalar"), 1),
        "W_gate" => bf(&format!("{lp}mlp.gate_proj.weight"), a.inter * h),
        "W_up" => bf(&format!("{lp}mlp.up_proj.weight"), a.inter * h),
        "W_down" => bf(&format!("{lp}mlp.down_proj.weight"), h * a.inter),
        "W_o" => bf(&format!("{lp}self_attn.o_proj.weight"), h * qd),
        "W_qg" => {
            let src = bytes(&format!("{lp}self_attn.q_proj.weight"), "BF16", qd * h, 2)?;
            let rb = h as usize * 2;
            let mut dst = vec![0u8; src.len()];
            for r in 0..qd {
                let (s, t) = (r as usize * rb, lane_order_row(r) as usize * rb);
                dst[t..t + rb].copy_from_slice(&src[s..s + rb]);
            }
            Ok(dst)
        }
        "qn_w" => {
            let src = bytes(&format!("{lp}self_attn.q_norm.weight"), "BF16", a.dh(l), 2)?;
            let w: Vec<f32> = src
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| bf16_to_f32(u16::from_le_bytes(c)))
                .collect();
            Ok(deinterleave_channel_table(&w)
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect())
        }
        other => Err(format!("unsupported drafter tensor 'gd{l}_{other}'")),
    }
}

// ============================================================================
// Width policy
// ============================================================================

/// The draft counts of an assistant that drafts alone on one lane. Code, lists and arithmetic are worth more
/// than four, prose fewer.
pub const ASSISTANT_ALONE: [u64; 2] = [6, 3];

// ============================================================================
// Build-cache planning runtime (#895)
// ============================================================================

/// Compiled-recipe summary of a Gemma 4 drafter configuration for `--build-cache`.
pub struct G4SpecRt {
    cfg: G4SpecCfg,
    /// `(rows, drafts, chunks)` keys already compiled in [`G4SpecRt::prepare`].
    steps: HashSet<(u64, u64, u64)>,
    /// `(drafts, chunks)` first-block keys already compiled in [`G4SpecRt::prepare`].
    blk0: HashSet<(u64, u64)>,
    max_ws: u64,
}

impl G4SpecRt {
    pub fn cfg(&self) -> &G4SpecCfg {
        &self.cfg
    }

    pub fn max_ws(&self) -> u64 {
        self.max_ws
    }

    /// Compiles, for the first chunk bucket, every step recipe a request of this width set
    /// launches, plus every reachable first-block recipe across the Assistant chunk buckets.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        cfg: G4SpecCfg,
        d: &G4Dims,
        max_ctx: u64,
        max_chunks: u64,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        verbose: bool,
    ) -> Result<Self, String> {
        let mut rt = Self {
            cfg,
            steps: HashSet::new(),
            blk0: HashSet::new(),
            max_ws: 0,
        };
        let ks = rt.cfg.ks.clone();
        let note = |r: &CompiledRecipe, t0: Instant| {
            if verbose {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    mib(r.ws_size),
                    t0.elapsed().as_secs_f64()
                );
            }
        };
        for &kv in &ks {
            for &kd in &ks {
                let t0 = Instant::now();
                let r = build_spec_step_graph(d, &rt.cfg, max_ctx, 1, kv + 1, kd)
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| format!("compile spec step T={} D={kd}: {e}", kv + 1))?;
                note(&r, t0);
                rt.max_ws = rt.max_ws.max(r.ws_size);
                rt.steps.insert((kv + 1, kd, 1));
            }
        }
        let blk0_widths = Self::blk0_prepare_widths(&ks);
        for nch in Self::blk0_prepare_buckets(&rt.cfg.drafter, max_chunks) {
            for &kd in &blk0_widths {
                let t0 = Instant::now();
                let key = Self::blk0_key(&rt.cfg.drafter, kd, nch);
                let r = build_block0_graph(d, &rt.cfg, max_ctx, key.1, kd)
                    .compile(Arc::clone(api), cache, driver_version)
                    .map_err(|e| format!("compile first block D={kd} C={}: {e}", key.1))?;
                note(&r, t0);
                rt.max_ws = rt.max_ws.max(r.ws_size);
                rt.blk0.insert(key);
            }
        }
        Ok(rt)
    }

    pub(super) fn blk0_key(drafter: &G4Drafter, kd: u64, nch: u64) -> (u64, u64) {
        match drafter {
            G4Drafter::Assist(_) => (kd, nch),
            G4Drafter::DFlash(_) => (kd, 1),
        }
    }

    pub(super) fn blk0_prepare_widths(ks: &[u64]) -> Vec<u64> {
        let kmax = ks.iter().copied().max().unwrap_or(0);
        (1..=kmax).collect()
    }

    pub(super) fn blk0_prepare_buckets(drafter: &G4Drafter, max_chunks: u64) -> Vec<u64> {
        match drafter {
            G4Drafter::Assist(_) => super::recipes::step_buckets(max_chunks),
            G4Drafter::DFlash(_) => vec![1],
        }
    }
}

/// Per-lane speculative state buffer names (alternating by parity `0` and `1`).
pub(super) fn lane_state_specs() -> Vec<(String, u64)> {
    let mut v = Vec::with_capacity(6);
    for p in 0..2 {
        v.push((format!("sp_ids{p}"), SPEC_MAX_ROWS * 4));
        v.push((format!("sp_cur{p}"), 4));
        v.push((format!("sp_emit{p}"), SPEC_MAX_ROWS * 4));
    }
    v
}

pub(super) fn is_bound_or_spec_state(name: &str) -> bool {
    is_bound_tensor(name) || is_spec_state(name)
}

/// `--build-cache`: compiles the drafter's recipes a decode launches at each chunk bucket of
/// `buckets` (the last is the context's top bucket), and a block drafter's context recipes of the
/// prefill tiles of `rows`. Each recipe goes to `note` and is dropped.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_cache_recipes(
    rt: &G4SpecRt,
    d: &G4Dims,
    max_ctx: u64,
    buckets: &[u64],
    rows: &[u64],
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    note: &mut impl FnMut(&CompiledRecipe),
) -> Result<(), String> {
    let compile = |gb: GraphBuilder, what: String| -> Result<CompiledRecipe, String> {
        gb.compile(Arc::clone(api), cache, driver_version)
            .map_err(|e| format!("compile {what}: {e}"))
    };
    for &nch in buckets {
        for job in rt.decode_jobs(nch, buckets.last() == Some(&nch)) {
            let graph = rt.decode_graph(d, max_ctx, &job).expect("Gemma 4 drafter recipe");
            note(&compile(graph, format!("{job:?}"))?);
        }
    }
    if let G4Drafter::DFlash(c) = &rt.cfg.drafter {
        for &t in rows {
            note(&compile(
                dflash::build_ctx_graph(d, c, t, max_ctx, rt.cfg.df_ring(), &rt.cfg.elf_hashes),
                format!("drafter context T={t}"),
            )?);
        }
    }
    Ok(())
}

impl G4SpecRt {
    pub(super) fn decode_jobs(&self, nch: u64, top: bool) -> Vec<crate::engine::DecodeRecipe> {
        use crate::engine::DecodeRecipe::*;
        let kmax = self.cfg.ks.iter().copied().max().unwrap_or(0);
        let steps = build_steps(&self.cfg.ks, top)
            .into_iter()
            .filter(|&(t, kd)| !self.steps.contains(&(t, kd, nch)))
            .map(|(t, kd)| GemmaVerify(t, kd, nch));
        let blocks = (1..=kmax).filter_map(|kd| {
            let key = Self::blk0_key(&self.cfg.drafter, kd, nch);
            if matches!(self.cfg.drafter, G4Drafter::DFlash(_)) && nch != key.1 {
                return None;
            }
            (!self.blk0.contains(&key)).then_some(GemmaDraft(key.0, key.1))
        });
        steps.chain(blocks).collect()
    }

    pub(super) fn decode_graph(
        &self,
        d: &G4Dims,
        max_ctx: u64,
        job: &crate::engine::DecodeRecipe,
    ) -> Option<GraphBuilder> {
        use crate::engine::DecodeRecipe::*;
        match *job {
            GemmaVerify(t, kd, nch) => Some(build_spec_step_graph(d, &self.cfg, max_ctx, nch, t, kd)),
            GemmaDraft(kd, nch) => Some(build_block0_graph(d, &self.cfg, max_ctx, nch, kd)),
            _ => None,
        }
    }
}

/// The `(rows, drafts)` of the steps `build_cache_recipes` compiles at one chunk bucket (`top`:
/// the context's top bucket): the verified `g4c_build_step` picks them. Its laws keep every
/// pick within 1..=widest + 1 rows and 0..=widest drafts, so the candidates below hold all of
/// them.
fn build_steps(ks: &[u64], top: bool) -> Vec<(u64, u64)> {
    let kmax = ks.iter().copied().max().unwrap_or(0);
    (0..=kmax + 1)
        .flat_map(|t| (0..=kmax).map(move |kd| (t, kd)))
        .filter(|&(t, kd)| crate::verified::g4c_build_step(t, kd, kmax, ks.contains(&kd), top))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_build_takes_every_step_a_decode_can_reach() {
        // one width: every verify count up to the widest, the width or no drafts
        let s = build_steps(&[4], false);
        assert_eq!(s.len(), 10);
        for t in 1..=5 {
            assert!(s.contains(&(t, 4)) && s.contains(&(t, 0)), "{t}");
        }
        // at the top bucket also every narrower draft count (a step near the end of the context)
        let s = build_steps(&[4], true);
        assert!(s.contains(&(5, 2)) && s.contains(&(3, 1)));
        assert_eq!(s.len(), 25);
        // two widths
        let s = build_steps(&[7, 3], false);
        assert!(s.contains(&(8, 3)) && s.contains(&(4, 7)) && s.contains(&(1, 0)) && !s.contains(&(8, 5)));
        assert!(build_steps(&[7, 3], true).contains(&(8, 5)));
    }

    fn assist_json(
        hid: u64,
        nh: u64,
        s_nkv: u64,
        g_nkv: &str,
        bh: u64,
        window: u64,
        ordered: bool,
    ) -> String {
        format!(
            r#"{{
              "architectures": ["Gemma4AssistantForCausalLM"],
              "backbone_hidden_size": {bh},
              "centroid_intermediate_top_k": 32,
              "model_type": "gemma4_assistant",
              "num_centroids": 2048,
              "text_config": {{
                "final_logit_softcapping": null,
                "global_head_dim": 512, "head_dim": 256,
                "hidden_activation": "gelu_pytorch_tanh",
                "hidden_size": {hid}, "hidden_size_per_layer_input": 0,
                "intermediate_size": {},
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_attention_heads": {nh},
                "num_global_key_value_heads": {g_nkv},
                "num_hidden_layers": 4,
                "num_key_value_heads": {s_nkv},
                "num_kv_shared_layers": 4,
                "sliding_window": {window},
                "vocab_size": 262144
              }},
              "use_ordered_embeddings": {ordered}
            }}"#,
            hid * 8
        )
    }

    fn target(tc: &str, layers: usize, every: usize) -> ModelSpec {
        let types: Vec<&str> = (0..layers)
            .map(|l| {
                if (l + 1) % every == 0 {
                    "\"full_attention\""
                } else {
                    "\"sliding_attention\""
                }
            })
            .collect();
        ModelSpec::from_config_json(&format!(
            r#"{{
              "architectures": ["Gemma4ForConditionalGeneration"],
              "model_type": "gemma4", "tie_word_embeddings": true, "eos_token_id": [1, 106],
              "text_config": {{
                "model_type": "gemma4_text", "vocab_size": 262144, "num_hidden_layers": {layers},
                "head_dim": 256, "global_head_dim": 512, "final_logit_softcapping": 30.0,
                "rms_norm_eps": 1e-06, "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{"rope_theta": 10000.0, "rope_type": "default"}},
                    "full_attention": {{"rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25}}
                }},
                {tc}
              }}
            }}"#,
            types.join(", ")
        ))
        .unwrap()
    }

    fn b12() -> ModelSpec {
        target(
            r#""hidden_size": 3840, "intermediate_size": 15360, "num_attention_heads": 16,
            "num_key_value_heads": 8, "num_global_key_value_heads": 1, "sliding_window": 1024,
            "attention_k_eq_v": true, "hidden_size_per_layer_input": 0,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 0,
            "use_double_wide_mlp": false"#,
            48,
            6,
        )
    }

    fn e2b() -> ModelSpec {
        target(
            r#""hidden_size": 1536, "intermediate_size": 6144, "num_attention_heads": 8,
            "num_key_value_heads": 1, "num_global_key_value_heads": null, "sliding_window": 512,
            "attention_k_eq_v": false, "hidden_size_per_layer_input": 256,
            "vocab_size_per_layer_input": 262144, "num_kv_shared_layers": 20,
            "use_double_wide_mlp": true"#,
            35,
            5,
        )
    }

    fn names(gb: &GraphBuilder) -> BTreeMap<String, (Vec<u64>, u64)> {
        gb.persistent_tensor_specs()
            .into_iter()
            .map(|(n, _, dims, b)| (n, (dims, b)))
            .collect()
    }

    #[test]
    fn drafter_config_is_checked_against_the_target() {
        let dir = Path::new("drafter");
        let a = G4Assist::from_config_json(dir, &assist_json(1024, 16, 8, "1", 3840, 1024, false))
            .unwrap();
        assert_eq!((a.hid, a.inter, a.backbone, a.nh), (1024, 8192, 3840, 16));
        assert_eq!(a.glob, vec![false, false, false, true]);
        assert!(a.ordered.is_none());
        let d = G4Dims::from_spec(&b12(), 256, G4NormMode::Vendor).unwrap();
        a.check_target(&d, 9).unwrap();
        // another backbone, another window, another kv head count: refused by name
        for (bh, w, nkv) in [(5376u64, 1024u64, 8u64), (3840, 512, 8), (3840, 1024, 4)] {
            let o = G4Assist::from_config_json(dir, &assist_json(1024, 16, nkv, "1", bh, w, false))
                .unwrap();
            assert!(o.check_target(&d, 9).is_err());
        }
        // a checkpoint that is not a drafter of this family
        assert!(G4Assist::from_config_json(dir, r#"{"model_type": "gemma4"}"#).is_err());
        // the small sizes' ordered readout: 2048 clusters of 128 tokens, 32 looked into
        let o = G4Assist::from_config_json(dir, &assist_json(256, 4, 1, "null", 1536, 512, true))
            .unwrap();
        assert_eq!(o.ordered, Some((2048, 32, 128)));
        let de = G4Dims::from_spec(&e2b(), 256, G4NormMode::Tile).unwrap();
        o.check_target(&de, 5).unwrap();
    }

    #[test]
    fn widths_are_validated_and_sorted() {
        let a = G4Assist::from_config_json(
            Path::new("d"),
            &assist_json(1024, 16, 8, "1", 3840, 1024, false),
        )
        .unwrap();
        let c = G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[2, 6, 4, 6]).unwrap();
        assert_eq!(c.ks, vec![6, 4, 2]);
        assert_eq!((c.kmax(), c.max_rows()), (6, 7));
        assert!(G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[]).is_err());
        assert!(G4SpecCfg::new(G4Drafter::Assist(a.clone()), &[0]).is_err());
        assert!(G4SpecCfg::new(G4Drafter::Assist(a), &[SPEC_MAX_ROWS]).is_err());
    }

    #[test]
    fn step_graph_verifies_rows_and_drafts_from_the_target_state() {
        let d = G4Dims::from_spec(&b12(), 256, G4NormMode::Vendor).unwrap();
        let a = G4Assist::from_config_json(
            Path::new("d"),
            &assist_json(1024, 16, 8, "1", 3840, 1024, false),
        )
        .unwrap();
        let sc = G4SpecCfg::new(G4Drafter::Assist(a), &[4]).unwrap();
        let g = build_spec_step_graph(&d, &sc, 8192, 2, 5, 4);
        let n = names(&g);
        // verify rows: every decoder activation has 5 rows; one logits row per verify row
        assert_eq!(n["ids"].0, vec![5]);
        assert_eq!(n["L0_h"].0, vec![3840, 5]);
        assert_eq!(n["logits"].0, vec![262144, 5]);
        assert_eq!(n["emitted"].0, vec![5]);
        assert_eq!(n["next_ids"].0, vec![5]);
        // the drafter reads the target's last sliding ring and last global cache: no K / V of its own
        assert_eq!(n["L46_kring"].0, vec![256, 2048, 8]);
        assert_eq!(n["L47_kcache"].0, vec![512, 4096, 2]);
        assert_eq!(
            n.keys()
                .filter(|k| k.ends_with("ring") || k.ends_with("cache"))
                .count(),
            2 * 48
        );
        // 16 query heads over 8 sliding kv heads / 1 global kv head (two chunks)
        assert_eq!(n["gp1_l0_qb"].0, vec![256, 2, 8]);
        assert_eq!(n["gp4_l3_qb"].0, vec![512, 16, 2]);
        assert_eq!(n["gd_table"].0, vec![1024, 262144]);
        assert_eq!(n["gd_pre"].0, vec![7680, 1024]);
        assert!(n.contains_key("gp4_hout") && !n.contains_key("gp5_hout"));
        // every drafter tensor is a spec weight, no decoder tensor is
        for k in n.keys() {
            assert_eq!(
                is_spec_weight(k),
                k.starts_with("gd") || k.starts_with("sp_"),
                "{k}"
            );
        }
        // a step that drafts nothing has no drafter tensor at all
        let g0 = build_spec_step_graph(&d, &sc, 8192, 2, 1, 0);
        let n0 = names(&g0);
        assert!(!n0
            .keys()
            .any(|k| k.starts_with("gd") || k.starts_with("gp")));
        assert_eq!(n0["next_ids"].0, vec![1]);
        assert_ne!(g.fingerprint("x"), g0.fingerprint("x"));
        // the one-row verify computes exactly the tensors of the non-speculative step
        let k0 = names(&build_step_graph(&d, 8192, 2, &[]));
        for (k, v) in &k0 {
            assert_eq!(n0.get(k), Some(v), "{k}");
        }
    }

    #[test]
    fn sizing_graphs_bound_every_recipe_of_the_width_set() {
        let d = G4Dims::from_spec(&e2b(), 256, G4NormMode::Tile).unwrap();
        let a = G4Assist::from_config_json(
            Path::new("d"),
            &assist_json(256, 4, 1, "null", 1536, 512, true),
        )
        .unwrap();
        let c = G4SpecCfg::new(G4Drafter::Assist(a), &[4, 2]).unwrap();
        let mut bound: BTreeMap<String, u64> = BTreeMap::new();
        for g in c.sizing_graphs(&d, 8192, 2) {
            for (n, _, _, b) in g.persistent_tensor_specs() {
                let e = bound.entry(n).or_insert(0);
                *e = (*e).max(b);
            }
        }
        for (t, kd, nch) in [
            (5, 4, 1),
            (5, 2, 2),
            (3, 4, 2),
            (3, 2, 1),
            (2, 1, 2),
            (1, 3, 1),
        ] {
            for (n, _, _, b) in
                build_spec_step_graph(&d, &c, 8192, nch, t, kd).persistent_tensor_specs()
            {
                assert!(bound.get(&n).is_some_and(|&m| b <= m), "{n} T={t} D={kd}");
            }
        }
        for (n, _, _, b) in build_block0_graph(&d, &c, 8192, 2, 3).persistent_tensor_specs() {
            assert!(bound.get(&n).is_some_and(|&m| b <= m), "{n}");
        }
        // the ordered readout: candidates of 32 clusters x 128 tokens, scored by one GEMM
        let n = names(&build_block0_graph(&d, &c, 8192, 2, 1));
        assert_eq!(n["gd_order"].0, vec![128, 2048]);
        assert_eq!(n["gp1_cemb"].0, vec![256, 4096]);
        assert_eq!(n["gp1_clogits"].0, vec![4096, 1]);
        assert_eq!(n["b0_ids"].0, vec![2]);
        // the small size's drafter attends the layers its own key-less layers read
        assert!(n.contains_key("L13_kring") && n.contains_key("L14_kcache"));
    }

    #[test]
    fn width_policy_tries_every_width_then_follows_acceptance() {
        let mut p = G4Widths::new(&[6, 2]);
        assert_eq!(p.choose(), 6);
        for _ in 0..G4Widths::MIN_TIMED {
            p.observe(6, 0, Some(40.0));
        }
        assert_eq!(p.choose(), 2);
        // an off-width step informs the acceptance only
        p.observe(2, 0, None);
        assert_eq!(p.choose(), 2);
        for _ in 0..G4Widths::MIN_TIMED {
            p.observe(2, 0, Some(32.0));
        }
        // nothing is accepted: the cheaper step wins
        for _ in 0..40 {
            p.observe(
                p.choose(),
                0,
                Some(if p.choose() == 6 { 40.0 } else { 32.0 }),
            );
        }
        assert_eq!(p.choose(), 2);
        // every draft accepted at either width: six drafts at 40 ms beat two at 32 ms
        let mut p = G4Widths::new(&[6, 2]);
        for _ in 0..60 {
            p.observe(6, 6, Some(40.0));
            p.observe(2, 2, Some(32.0));
        }
        assert_eq!(p.choose(), 6);
        // the next request knows the times, not the text
        assert_eq!(p.again().choose(), 6);
        p.observe(6, 0, None);
        assert_eq!((p.again().timed(1), p.anew().timed(1)), (60, 0));
        // one width: no policy
        assert_eq!(G4Widths::new(&[4]).choose(), 4);
    }

    #[test]
    fn block_drafter_step_taps_the_target_and_keeps_bounded_context_state() {
        let d = G4Dims::from_spec(&b12(), 256, G4NormMode::Vendor).unwrap();
        let cfg = r#"{
            "architectures": ["DFlashDraftModel"], "block_size": 16,
            "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 3840, "intermediate_size": 7680,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "full_attention"],
            "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
            "rope_parameters": {"rope_theta": 1000000}, "sliding_window": 2048,
            "vocab_size": 262144
        }"#;
        let c = dflash::G4DFlash::from_config_json(Path::new("d"), cfg).unwrap();
        c.check_target(&d, 8).unwrap();
        assert!(c.check_target(&d, 17).is_err());
        for (asked, left) in [(vec![7, 15], 7), (vec![3, 7], 7), (vec![15], 15)] {
            let mut own = G4SpecCfg::new(G4Drafter::DFlash(c.clone()), &asked).unwrap();
            own.for_graph().unwrap();
            assert_eq!(own.ks, [left], "the graph path has one width");
        }
        let sc = G4SpecCfg::new(G4Drafter::DFlash(c), &[7]).unwrap();
        let n = names(&build_spec_step_graph(&d, &sc, 8192, 2, 8, 7));
        // context of the 8 verified rows from six tapped layer outputs
        assert_eq!(n["ctx_cat"].0, vec![6 * 3840, 8]);
        assert_eq!(n["L45_out"].0, vec![3840, 8]);
        // windowed layers keep rings, the full layer a cache of the context's length
        assert_eq!(n["D0_kring"].0, vec![128, 4096, 8]);
        assert_eq!(n["D4_kcache"].0, vec![128, 8192, 8]);
        assert_eq!(n["D3_sc"].0, vec![4096, 32, 8]);
        assert_eq!(n["D4_sc"].0, vec![8192, 32, 8]);
        // the block: the accepted token and seven masks, one draft per mask row
        assert_eq!(n["df_ids_blk"].0, vec![8]);
        assert_eq!(n["blk_logits"].0, vec![262144, 8]);
        assert_eq!(n["blk_drafts"].0, vec![7]);
        assert_eq!(n["next_ids"].0, vec![8]);
        assert_eq!(n["rope128_c"].0, vec![128, 8192 + 256]);
        for k in n.keys() {
            assert!(!(is_spec_weight(k) && is_spec_state(k)), "{k}");
        }
        // every recipe of the load is bounded by the sizing graphs
        let mut bound: BTreeMap<String, u64> = BTreeMap::new();
        for g in sc.sizing_graphs(&d, 8192, 2) {
            for (name, _, _, b) in g.persistent_tensor_specs() {
                let e = bound.entry(name).or_insert(0);
                *e = (*e).max(b);
            }
        }
        let others = [
            build_spec_step_graph(&d, &sc, 8192, 1, 8, 7),
            build_spec_step_graph(&d, &sc, 8192, 2, 3, 2),
            build_block0_graph(&d, &sc, 8192, 1, 5),
            dflash::build_ctx_graph(&d, sc_dflash(&sc), 52, 8192, 4096, &[]),
        ];
        // The first block and both verify widths need all five pairs of padded buffers.
        for g in &others[..3] {
            let kept = g.kept_names();
            let mut count = 0;
            for (name, _, dims, bytes) in g.persistent_tensor_specs() {
                if dflash::is_block_cache(&name) {
                    assert!(kept.contains(&name), "{}: {name}", g.recipe_name());
                    assert_eq!(dims, [128, 128, 8]);
                    assert_eq!(bytes, 256 * 1024);
                    count += 1;
                }
            }
            assert_eq!(count, 10);
            assert!(g.persistent_reuse_off());
        }
        for g in &others {
            for (name, _, _, b) in g.persistent_tensor_specs() {
                assert!(bound.get(&name).is_some_and(|&m| b <= m), "{name}");
            }
        }
        // the first block starts from host-written ids and writes the first step's ids
        let b0 = names(&build_block0_graph(&d, &sc, 8192, 1, 7));
        assert_eq!(b0["b0_blk"].0, vec![8]);
        assert_eq!(b0["b0_ids"].0, vec![8]);
        assert!(!b0.contains_key("b0_h"));
    }

    fn sc_dflash(sc: &G4SpecCfg) -> &dflash::G4DFlash {
        match &sc.drafter {
            G4Drafter::DFlash(c) => c,
            G4Drafter::Assist(_) => panic!("not a block drafter"),
        }
    }

    #[test]
    fn blk0_prepare_buckets_covers_every_reachable_assistant_bucket() {
        let assist = G4Assist::from_config_json(
            Path::new("d"),
            &assist_json(1024, 16, 8, "1", 3840, 1024, false),
        )
        .unwrap();
        let assist_drafter = G4Drafter::Assist(assist);
        for max_chunks in [1u64, 2, 4, 8, 32, 64] {
            let buckets = G4SpecRt::blk0_prepare_buckets(&assist_drafter, max_chunks);
            for need in 1..=max_chunks {
                let bucket = super::super::step_bucket(need, max_chunks);
                assert!(
                    buckets.contains(&bucket),
                    "Assist blk0 prepare missing bucket {bucket} for need={need}, max_chunks={max_chunks}"
                );
            }
        }
        let cfg = r#"{
            "architectures": ["DFlashDraftModel"], "block_size": 16,
            "dflash_config": {"mask_token_id": 4, "target_layer_ids": [1, 10, 19, 27, 36, 45]},
            "head_dim": 128, "hidden_act": "silu", "hidden_size": 3840, "intermediate_size": 7680,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "full_attention"],
            "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
            "rope_parameters": {"rope_theta": 1000000}, "sliding_window": 2048,
            "vocab_size": 262144
        }"#;
        assert_eq!(G4SpecRt::blk0_prepare_widths(&[2, 4]), vec![1, 2, 3, 4]);
        let df = dflash::G4DFlash::from_config_json(Path::new("df"), cfg).unwrap();
        let df_drafter = G4Drafter::DFlash(df);
        assert_eq!(G4SpecRt::blk0_prepare_buckets(&df_drafter, 64), vec![1]);
        assert_eq!(G4SpecRt::blk0_key(&assist_drafter, 3, 8), (3, 8));
        assert_eq!(G4SpecRt::blk0_key(&df_drafter, 3, 8), (3, 1));
    }
}
