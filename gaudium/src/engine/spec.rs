//! Speculative decoding core for the dense Qwen3 / Qwen3.5 / Qwen3.8 engine: multi-row verify step
//! recipes with per-row Gated DeltaNet checkpoints, on-device acceptance, and the decode loop.
//!
//! This is a child module of `engine::qwen3` (declared there with `#[path]`), so it reuses that
//! module's private graph helpers and engine fields without widening their visibility.
//!
//! One launch of a step recipe `g_spec_*_T{T}_C{nch}` does, for `T = K + 1` rows:
//! - **verify**: row 0 = the last accepted token, rows `1..=K` = drafts; embed -> every trunk
//!   layer over `T` rows (causal attention writing KV rows `cursor .. cursor + T`; Gated DeltaNet
//!   layers starting from checkpoint slot `a_in[0]` of the previous step's state ring and writing
//!   one state checkpoint per row into the other ring) -> final norm -> `lm_head` -> argmax;
//! - **accept** (`gaudium_accept_t`): the longest draft prefix with `ids[i + 1] == tokens[i]` ->
//!   `a_out` (row to resume from), `cursor_out = cursor + a + 1`, `emitted` (accepted drafts, then
//!   the bonus token `tokens[a]`, then `-1`);
//! - **draft** (optional, a device drafter such as DSpine): the drafter's context update for the
//!   verified rows and its next block -> `next_ids` (row 0 = the bonus token).
//!
//! All step state stays on the card and alternates between two buffers by step parity (`ids` /
//! `next_ids`, `cursor` / `cursor_out`, `a_in` / `a_out`, `emitted`, the two DeltaNet state
//! rings), so the host only launches, waits, and reads the `emitted` row. With a device drafter
//! nothing the host launches depends on a device value, so the next step is enqueued while the
//! current one runs.
//!
//! Exactness: tokens are always the verify argmax chain, so the stream equals the engine's own
//! non-speculative `K = 0` stream whatever the drafts are; a wrong draft only shortens the
//! accepted prefix. Rows after the accepted prefix leave KV rows and state checkpoints behind
//! that the next step overwrites (KV) or never selects (checkpoints).
//!
//! Sampled requests run the same loop on a second recipe family (`g_spec_*s_T{T}_C{nch}`): the
//! on-card sampler (`engine::sampler`) replaces the argmax, so verify row `i` at cursor `c`
//! draws the token at sequence index `c + i + 1` with that index's noise. The token at an index
//! is a function of (prefix, seed, index) only, so the accept kernel is unchanged ("draft equals
//! the row's token") and the stream equals the `K = 0` stream of the same seed by construction.
//! Greedy requests never launch that family; their graphs and fingerprints are untouched.

use super::*;
use std::collections::BTreeMap;
use crate::tree::{TreeCost, TreeStats};

pub use crate::engine::shared::drafts::dflash2;
#[path = "spec_dflash2_step.rs"]
pub mod dflash2_step;
#[cfg(test)]
#[path = "spec_dflash2_tests.rs"]
pub(crate) mod dflash2_tests;
#[cfg(test)]
#[path = "spec_dspine_tests.rs"]
pub(crate) mod dspine_tests;
pub use crate::engine::shared::drafts::dspine;
// --- mtptree: the MTP drafter and tree verify ---
#[path = "mtp.rs"]
pub mod mtp;
#[path = "tree_step.rs"]
pub mod tree_step;
// --- step: checkpoint-free DeltaNet verify rows (`--gdn-verify replay`) ---
#[path = "spec_replay.rs"]
pub mod replay;
// --- step: DeltaNet verify rows on the MME (`--gdn-verify mme`, not token-identical) ---
#[path = "spec_vmme.rs"]
pub mod vmme;
// --- readout: runtime description and the step launches' byte model (host-only) ---
// --- lanes: batched speculative steps of several requests (`--parallel`) ---
#[path = "spec_lanes.rs"]
pub mod lanes;
pub mod readout {
    pub use crate::engine::shared::spec::info::SpecInfo;
    #[cfg(test)]
    pub(crate) mod tests {
    pub(crate) const DSPINE_27B: &str = r#"{
      "architectures": ["DFlashDraftModel"], "block_size": 16,
      "code_bridge_second_pass": {"first_exact": 4, "head_topk": 16, "mode": "serial_table"},
      "dflash_config": {
        "draft_block_causal": true, "mask_token_id": 248070,
        "selected_prefix_code_bridge": {"code_size": 1024, "eps": 1e-06, "kappa": 10.0, "rank": 512},
        "selected_prefix_decode_mode": "serial",
        "selected_prefix_feature_layers": [1, 2, 3, 4, 5],
        "selected_prefix_feature_write_mode": "independent",
        "selected_prefix_feature_writes": true,
        "selected_prefix_last_write_refine": {"head_topk": 16, "kind": "exact_sender", "version": 1, "weight": 1.0},
        "selected_prefix_terminal": false,
        "target_layer_ids": [1, 16, 31, 46, 61]
      },
      "head_dim": 128, "hidden_size": 5120, "intermediate_size": 17408,
      "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8,
      "rms_norm_eps": 1e-06, "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
      "sliding_window": 8192, "vocab_size": 248320
    }"#;
    }
}
// --- lookup: prompt-lookup rows of the chain drafters, and the host's own search ---
pub use crate::engine::shared::spec::lookup;
// --- layerskip: training-free layer-skip self-drafting (issue #293) ---
#[path = "layer_skip.rs"]
pub mod layer_skip;
// --- the parts of this file by meaning (each a child module in `spec/`) ---
#[path = "spec/metrics.rs"]
mod metrics;
#[path = "spec/policy.rs"]
mod policy;
#[cfg(test)]
#[path = "spec/tests.rs"]
mod tests;
#[path = "spec/verification.rs"]
mod verification;
pub use self::{metrics::*, policy::*, verification::*};

#[cfg(test)]
#[cfg(test)]
pub(crate) use crate::engine::shared::spec::chain::{host_chain_emit, host_fix};
pub use crate::engine::shared::spec::{
    chain::{chain_accept, chain_emit},
    info::SpecInfo,
    method::{OracleRequest, SpecConfig, SpecMethod, SPEC_MAX_ROWS},
    share::{LaneShare, SharedWidth},
    stats::SpecStats,
    width::WidthPolicy,
};

/// Row recurrence with vector-loaded gate scalars (checkpoint form; served by the step glue).
pub const GDNV_ELF: &str = "GAUDIUM_GDNV_ELF";

/// Kernel ELFs every speculative step needs beyond the trunk's own.
const SPEC_VERIFY_ELFS: &[&str] = &["GAUDIUM_ACCEPTT_ELF"];

/// Speculative decoding state of a loaded engine: step recipes, the drafter, and the HBM it owns.
///
/// Built in three phases around the engine's allocation seal: [`SpecRuntime::prepare`] (graphs,
/// eager recipes, exact byte needs), [`SpecRuntime::allocate`] (arenas, before the seal) and
/// [`SpecRuntime::finish`] (uploads and launch descriptors, after the seal).
pub struct SpecRuntime {
    cfg: SpecConfig,
    /// Verify widths in rows (`K + 1`), widest first; always ends with the 1-row fallback.
    widths: Vec<u64>,
    ns: u64,
    lmax: u64,
    elf_hashes: Vec<(String, String)>,
    drafter: Option<dspine::DSpine>,
    /// The DFlash2 drafter (`SpecMethod::DFlash2`); at most one device drafter is loaded.
    dflash2: Option<dflash2::DFlash2>,
    /// Training-free layer-skip self-drafter (`SpecMethod::LayerSkip`, issue #293).
    layer_skip: Option<layer_skip::LayerSkipRt>,
    /// Step recipes of sampled requests (the on-card sampler in the verify); empty maps and
    /// `sampled_steps == false` when this runtime cannot carry them.
    sampled_steps: bool,
    /// `elf_hashes` plus the sampler kernels (and the coupled walk): the sampled family's.
    samp_elf_hashes: Vec<(String, String)>,
    /// [lanes] Kernels only the batched steps use (beside `elf_hashes`).
    lane_elf_hashes: Vec<(String, String)>,
    weight_specs: BTreeMap<String, u64>,
    /// The readout matrices the verify steps' and the drafter's recipes bind
    /// (`engine/lm_head.rs`): checked by the engine against the load's readout precision.
    bound_head: crate::engine::lm_head::BoundHead,
    kv_specs: BTreeMap<String, u64>,
    act_specs: BTreeMap<String, u64>,
    /// [share] Step buffers that live in the prefill scratch region instead of the step arena
    /// (`--draft-share-scratch`): the attention scores and probabilities of the verify rows,
    /// written and read inside one step launch. A step launch and a prefill tile launch never
    /// run at the same time on the one compute stream, and neither keeps anything in these
    /// buffers from one launch to the next.
    shared_specs: BTreeMap<String, u64>,
    /// Step taps: the tensors bound to a buffer of their own by launch (`nc_tap_slot`)
    /// (`engine/qwen3_insight.rs`).
    /// Step taps: the bytes of each buffer a core reads (placed in its room once allocated)
    max_ws: u64,
    // --- mtptree ---
    mtp: Option<mtp::Mtp>,
    tree: Option<tree_step::TreeRt>,
    /// Prompt of the running request (the MTP prefill feeds each row its next token).
    /// [lookup] The prompt's tokens the lookup may match: -1 at image and video positions.
    /// [step] the step families run the DeltaNet verify rows in the replay form.
    gdn_replay: bool,
    gdn_mme: bool,
    /// [step] MME verify rows: the per-request conversion of the prefill's state blobs.
    /// [step] Launch times of the verify widths measured so far, `[greedy, sampled]` family:
    /// what a request's width policy starts from.
    /// [area] The largest rows x KV chunks of a verify step: the plan holds the steps' buffers
    /// for it (`ds_step_in_area`). Without `--draft-full-rows`: the widest step at the full
    /// context, so every listed width runs at every chunk count.
    row_area: u64,
}

fn align256(n: u64) -> u64 {
    align_up(n.max(256), 256)
}

/// Step-recipe key of an MTP chain step that verifies `t` rows and drafts `kd` tokens for the
/// next step. The MTP drafts of a step are verified by the NEXT step, so with several verify
/// widths a step's draft count is chosen apart from its own rows. `kd == t - 1` (the fixed-width
/// step) is the plain row count, as for every other method.
fn mtp_step_key(t: u64, kd: u64) -> u64 {
    if kd + 1 == t {
        t
    } else {
        t | ((kd + 1) << 8)
    }
}

/// Drafts an MTP step that verifies `k` drafts produces when the width policy wants `want` next:
/// `want` itself when it is not wider than `k`, else the next listed width above `k` (a wider
/// choice is reached one listed width per step). So the step recipes of a width set are its
/// fixed-width steps plus one "widen" step per width, all compiled when the engine loads.
/// `ks` = the listed widths; `k == 0` is the 1-row fallback, which drafts nothing.
fn mtp_next_drafts(ks: &[u64], k: u64, want: u64) -> u64 {
    if k == 0 {
        0
    } else if want <= k {
        want
    } else {
        ks.iter()
            .copied()
            .filter(|&w| w > k && w <= want)
            .min()
            .unwrap_or(want)
    }
}

/// `(verify rows, drafts for the next step)` of a step-recipe key ([`mtp_step_key`]).
fn mtp_key_parts(key: u64) -> (u64, u64) {
    let t = key & 0xff;
    match key >> 8 {
        0 => (t, t.saturating_sub(1)),
        e => (t, e - 1),
    }
}

/// Step tensors bound by step parity or to engine-owned buffers rather than by their own name.
/// [share] Is `name` a step buffer that nothing reads after the launch that wrote it, large
/// enough to be worth sharing: the scores or the probabilities of a trunk attention layer's
/// verify rows (`L<layer>_scores`, `L<layer>_P`)?
fn is_step_transient(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('L') else {
        return false;
    };
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    digits > 0 && matches!(&rest[digits..], "_scores" | "_P")
}

fn is_parity_tensor(name: &str) -> bool {
    matches!(
        name,
        "ids" | "next_ids" | "cursor" | "cursor_out" | "a_in" | "a_out" | "emitted"
    ) || name == dspine::LOOKUP_HIST_IN
        || name == dspine::LOOKUP_HIST_OUT
        || name.ends_with("_S_in")
        || name.ends_with("_S_ckpt")
        || name.ends_with("_cs_in")
        || name.ends_with("_cs_ckpt")
        || replay::is_parity_name(name)
        || vmme::is_parity_name(name)
}

impl SpecRuntime {
    /// [lanes] Verify rows of a lane at its narrow and its wide width: the narrowest and the
    /// widest of this runtime's widths (a lanes load gives it the wide one only when the lanes'
    /// rings hold its rows).
    pub fn lane_rows(&self) -> (u64, u64) {
        // (the single-row width is every runtime's fallback, not a width asked for)
        let asked = || self.widths.iter().copied().filter(|&t| t > 1);
        let narrow = crate::core::lanes::lane_width(asked()).unwrap_or(1);
        (narrow, crate::core::lanes::lane_width_wide(asked()).unwrap_or(narrow))
    }

    /// Is this runtime's DeltaNet verify form the replay form (no per-row state copies)?
    pub fn replay_form(&self) -> bool {
        self.gdn_replay
    }

    /// [lanes] The buffers a lane owns, `(name, bytes)`: the step buffers of both parities, the
    /// drafter's context caches and its context bound.
    pub(super) fn lane_buffers(&self) -> Vec<(String, u64)> {
        let mut v = Vec::new();
        for p in 0..2 {
            for n in ["sp_ids", "sp_cur", "sp_a", "sp_emit"] {
                let name = format!("{n}{p}");
                if let Some(&b) = self.act_specs.get(&name) {
                    v.push((name, b));
                }
            }
        }
        for (n, &b) in &self.kv_specs {
            v.push((n.clone(), b));
        }
        if let Some(&b) = self.weight_specs.get("df_nofix") {
            v.push(("df_nofix".to_string(), b));
        }
        // the replay form: the update buffers of both parities and the first-step cursor
        if self.gdn_replay {
            for (n, &b) in &self.act_specs {
                if n.starts_with("sp_rp") {
                    v.push((n.clone(), b));
                }
            }
        }
        v
    }

    /// [lanes] Names the runtime binds as weights or tables (never a lane's).
    pub(super) fn is_weight(&self, name: &str) -> bool {
        self.weight_specs.contains_key(name)
    }

    /// The readout matrices this runtime's recipes bind (`engine/lm_head.rs`).
    pub(super) fn bound_head(&self) -> crate::engine::lm_head::BoundHead {
        self.bound_head
    }

    /// [lanes] What the batched steps at the lanes' width are built from.
    pub(super) fn lane_graph(&self, per_lane_rope: bool) -> lanes::SpecLaneGraph {
        let with = |h: &[(String, String)]| [h, &self.lane_elf_hashes].concat();
        lanes::SpecLaneGraph {
            lmax: self.lmax,
            ns: self.ns,
            narrow: self.lane_rows().0,
            wide: self.lane_rows().1,
            draft: match (&self.drafter, &self.dflash2) {
                // (gated rows are single-stream: the lanes' steps keep the plain walk)
                (Some(d), _) => lanes::LaneDraft::DSpine(dspine::DSpineCfg {
                    gate: None,
                    gate_cut: dspine::GATE_CUT,
                    gate_width: false,
                    lookup: 0,
                    lookup_match: 0,
                    lookup_branch: crate::verified::LookupMode::LookTail,
                    gate_fresh: false,
                    lookup_check: false,
                    ..d.cfg.clone()
                }),
                (None, Some(d)) => lanes::LaneDraft::DFlash2(dflash2::DFlash2Cfg {
                    lookup: Default::default(),
                    ..d.cfg.clone()
                }),
                (None, None) => {
                    let m = self.mtp.as_ref().expect("speculative lanes have a drafter");
                    lanes::LaneDraft::Mtp {
                        kd: self.lane_rows().1 - 1,
                        nvd: m.nvd,
                    }
                }
            },
            per_lane_rope,
            hashes: with(&self.elf_hashes),
            samp_hashes: with(&self.samp_elf_hashes),
        }
    }

    pub fn gdn_slots(&self) -> u64 {
        self.ns
    }

    /// Slots of the DeltaNet recurrent-state buffers: one per verify row in the checkpoint form,
    /// a single state in the replay form (the conv-state rings keep [`Self::gdn_slots`]).
    pub fn gdn_state_slots(&self) -> u64 {
        if self.gdn_replay || self.gdn_mme {
            1
        } else {
            self.ns
        }
    }

    /// Can a request of this runtime resume its prefill from held state (prefix reuse)? What each
    /// drafter keeps is stated here; the rule is the verified one. Every drafter's prefill rows are
    /// positional and written with the tile of their position: a block drafter's (DSpine, DFlash2)
    /// from the tile's rows, the MTP head's from those and the token after each, which a resumed
    /// prompt shares because a resume point lies strictly inside the shared rows
    /// (`pfx_reuse_within_common_prefix`). A draft tree is not validated for it.
    pub fn prefix_reuse_ok(&self) -> bool {
        let rows_by_tile = true;
        let other_state = self.tree.is_some();
        crate::verified::pc_draft_may_resume(rows_by_tile, other_state)
    }

    /// Does a prompt's rows copied from elsewhere (a tier's entry, another lane's rows) leave this
    /// runtime's drafter a context it may read? Rings travel with the copy, or the drafter starts
    /// at the floor it is given. DFlash2's linear context and the MTP head's rows (one per
    /// position, in no copy) have no floor: the drafter would draft from rows of another prompt
    /// (verification keeps the output exact, the drafts would be of no use).
    pub fn copied_rows_ok(&self) -> bool {
        self.mtp.is_none() && self.dflash2.as_ref().is_none_or(|d| d.cfg.ring > 0)
    }

    /// Rows of the drafter's context caches: a ring's rows, or one per context position; 0
    /// without a drafter that keeps context rows.
    pub fn context_rows(&self) -> u64 {
        match (&self.drafter, &self.dflash2) {
            (Some(d), _) => d.cfg.ctx_rows(self.lmax),
            (None, Some(d)) => d.cfg.ctx_rows(self.lmax),
            (None, None) => 0,
        }
    }

    pub fn max_ws(&self) -> u64 {
        self.max_ws
    }
    /// The step graph of `t` rows over `nch` chunks for the MTP and tree methods (None: the
    /// chain graph of `build_spec_step_graph`).
    fn own_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        t: u64,
        sampled: bool,
    ) -> Option<GraphBuilder> {
        // an MTP chain step's key may carry its draft count ([`mtp_step_key`])
        let (t, kd) = mtp_key_parts(t);
        let kd = |m: &mtp::Mtp| m.step_drafts(kd);
        if sampled {
            // tree steps are greedy-only; a sampled request of an MTP chain runs its own family
            return self.mtp.as_ref().filter(|_| self.tree.is_none()).map(|m| {
                mtp::build_chain_step_graph_kd(
                    spec,
                    self.lmax,
                    nch,
                    t,
                    kd(m),
                    self.ns,
                    m.nvd,
                    &self.samp_elf_hashes,
                    true,
                    &m.lookup,
                )
            });
        }
        if let Some(tr) = &self.tree {
            return Some(tree_step::build_step_graph(
                spec,
                self.lmax,
                nch,
                tr.shape_of(t),
                self.ns,
                self.mtp.as_ref().filter(|_| tr.mtp).map(|m| m.nvd),
                &self.elf_hashes,
            ));
        }
        self.mtp.as_ref().map(|m| {
            mtp::build_chain_step_graph_kd(
                spec,
                self.lmax,
                nch,
                t,
                kd(m),
                self.ns,
                m.nvd,
                &self.elf_hashes,
                false,
                &m.lookup,
            )
        })
    }

    /// The step graph of `t` rows over `nch` chunks, of the greedy or the sampled family.
    fn family_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        t: u64,
        dcfg: Option<&dspine::DSpineCfg>,
        df2cfg: Option<&dflash2::DFlash2Cfg>,
        sampled: bool,
    ) -> GraphBuilder {
        let hashes = if sampled {
            &self.samp_elf_hashes
        } else {
            &self.elf_hashes
        };
        self.own_step_graph(spec, nch, t, sampled)
            .unwrap_or_else(|| {
                build_step_graph_for(
                    spec, self.lmax, nch, t, self.ns, dcfg, df2cfg, hashes, sampled,
                )
            })
    }

    /// The step graph `ensure_step_as` compiles on first use of a key (device-less
    /// pre-compilation of a context's later chunk counts).
    pub(super) fn lazy_step_graph(
        &self,
        spec: &ModelSpec,
        nch: u64,
        key: u64,
        sampled: bool,
    ) -> GraphBuilder {
        let dcfg = self.drafter.as_ref().map(|d| &d.cfg);
        let df2cfg = self.dflash2.as_ref().map(|d| &d.cfg);
        self.family_step_graph(spec, nch, key, dcfg, df2cfg, sampled)
    }

    /// The drafter's own recipes of KV chunk count `nch` that a request compiles on first use
    /// (device-less pre-compilation; `image`: the engine takes image input). Empty for drafters
    /// whose recipes do not depend on it here.
    pub(super) fn lazy_drafter_graphs(
        &self,
        spec: &ModelSpec,
        prefill_tile: u64,
        nch: u64,
        image: bool,
    ) -> Vec<GraphBuilder> {
        match &self.mtp {
            Some(m) => m.lazy_graphs(spec, self.lmax, prefill_tile, nch, image, &self.elf_hashes),
            None => Vec::new(),
        }
    }

    /// The drafter's context recipes a prefill tile `t` rows wide that reads `nch` chunks launches
    /// (`prefill_tile_hook`): the MTP head's at `(t, nch)` (and its image form), a block drafter's
    /// at `t` when it is narrower than the full tile (a tile that ends within one full tile of the
    /// context runs the pass at its own width). `--build-cache` compiles them for every tile key.
    pub(super) fn prefill_ctx_graphs(
        &self,
        spec: &ModelSpec,
        full_tile: u64,
        t: u64,
        nch: u64,
        image: bool,
    ) -> Vec<GraphBuilder> {
        let mut v = Vec::new();
        if self.mtp.is_some() {
            v.push(mtp::build_ctx_graph(spec, t, self.lmax, nch, &self.elf_hashes));
            if image {
                v.push(mtp::build_ctx_graph_image(spec, t, self.lmax, nch, &self.elf_hashes));
            }
        } else if t < full_tile {
            if let Some(d) = &self.dflash2 {
                v.push(dflash2::build_ctx_graph(spec, &d.cfg, t, self.lmax, &self.elf_hashes));
            } else if let Some(d) = &self.drafter {
                v.push(dspine::build_ctx_graph(spec, &d.cfg, t, self.lmax, &self.elf_hashes));
            }
        }
        v
    }
    fn step_keys(&self) -> Vec<u64> {
        // An MTP chain with several widths also runs its "widen" steps (`mtp_next_drafts`).
        let mut step_keys: Vec<u64> = self.widths.clone();
        if self.mtp.is_some() && self.tree.is_none() && self.lookup_rows() == 0 && self.widths.len() > 2 {
            let ks: Vec<u64> = self
                .widths
                .iter()
                .filter(|&&t| t > 1)
                .map(|t| t - 1)
                .collect();
            let kmax = ks.iter().copied().max().unwrap_or(0);
            for &k in &ks {
                let kd = mtp_next_drafts(&ks, k, kmax);
                if kd != k {
                    step_keys.push(mtp_step_key(k + 1, kd));
                }
            }
        }
        step_keys
    }

    pub(super) fn needs_draft_graph(&self, nch: u64) -> bool {
        self.mtp.as_ref().is_some_and(|m| m.needs_first_graph(nch))
    }

    pub(super) fn draft_graph(&self, spec: &ModelSpec, nch: u64) -> Option<GraphBuilder> {
        self.mtp.as_ref().map(|m| m.first_graph(spec, self.lmax, nch, &self.elf_hashes))
    }

    /// Keys of the step recipes a load compiled (greedy family) and whether the sampled family
    /// exists.
    pub(super) fn loaded_step_keys(&self) -> (Vec<u64>, bool) {
        (self.step_keys(), self.sampled_steps)
    }
    /// Step taps: plans the further buffers of every tapped tensor of the verify steps (before the
    /// plan is summed).
    pub(super) fn add_tap_buffers(&mut self, w: &crate::engine::insight::Want) -> Result<(), String> {
        let _ = crate::engine::insight::plan_alternates(&w.tensors, &mut self.act_specs)
            .map_err(|e| format!("verify steps: {e}"))?;
        if self.layer_skip.is_some() {
            // the drafter's passes run the trunk's layers too: their rows of a tapped tensor go to
            // scratch of their own, never to a buffer a core may be reading
            for t in &w.tensors {
                let bytes = self.act_specs[t];
                self.act_specs.insert(layer_skip::draft_tap_name(t), bytes);
            }
        }
        Ok(())
    }

    /// Sorts a graph's persistent tensors into this module's weight / KV / scratch needs. Tensors
    /// owned by the engine (trunk weights, trunk KV, the DeltaNet rings) and the parity-bound
    /// names are skipped.
    fn absorb_specs(&mut self, gb: &GraphBuilder) {
        let is_ls = self.layer_skip.is_some();
        for (name, _dt, _dims, bytes) in gb.persistent_tensor_specs() {
            self.bound_head.note(&name);
            if is_parity_tensor(&name)
                || (is_ls && layer_skip::is_bound_tensor(&name))
                || is_weight_or_table(&name)
                || crate::engine::sampler::is_sampler_param(&name)
                || (is_kv_tensor(&name) && name.starts_with('L'))
            {
                continue;
            }
            let map = if dspine::is_drafter_kv(&name) {
                &mut self.kv_specs
            } else if dspine::is_drafter_weight(&name)
                || dflash2::is_drafter_weight(&name)
                || name == dflash2::DV_HEAD
                || name == dflash2::DV_IDS
                || name == "sp_parent"
                || name == "sp_depth"
            {
                &mut self.weight_specs
            } else {
                &mut self.act_specs
            };
            let e = map.entry(name).or_insert(0);
            *e = (*e).max(bytes);
        }
    }

    /// Target layers a block drafter's context reads (none without one).
    fn tap_layers(&self) -> &[usize] {
        match (&self.drafter, &self.dflash2) {
            (Some(d), _) => &d.cfg.taps,
            (None, Some(d)) => &d.cfg.taps,
            (None, None) => &[],
        }
    }

    /// Drafter tap rows a prefill tile carries when two tiles are in flight (the wavefront keeps
    /// a second set of them); `None`: this drafter's prefill hook reads buffers the two-tile
    /// loop does not duplicate, so its prompts stay with the single-tile loop.
    pub(super) fn wave_taps(&self) -> Option<usize> {
        if self.mtp.is_some() {
            return None;
        }
        Some(self.tap_layers().len())
    }

}
