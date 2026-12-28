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

#[path = "spec_dfusion.rs"]
mod dfusion_wave;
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
#[path = "spec_readout.rs"]
pub mod readout;
// --- lookup: prompt-lookup rows of the chain drafters, and the host's own search ---
pub use crate::engine::shared::spec::lookup;
// --- layerskip: training-free layer-skip self-drafting (issue #293) ---
#[path = "layer_skip.rs"]
pub mod layer_skip;
// --- the parts of this file by meaning (each a child module in `spec/`) ---
#[path = "spec/acceptance.rs"]
mod acceptance;
#[path = "spec/metrics.rs"]
mod metrics;
#[path = "spec/policy.rs"]
mod policy;
#[cfg(test)]
#[path = "spec/tests.rs"]
mod tests;
#[path = "spec/verification.rs"]
mod verification;
pub(in crate::engine::qwen3) use self::acceptance::*;
pub use self::{metrics::*, policy::*, verification::*};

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

struct StepRecipe {
    recipe: CompiledRecipe,
    launches: [PreparedLaunch; 2],
    /// [taps] the launches of the second pair of four (`None` without step taps): the same
    /// bindings, with the tapped tensors' third and fourth buffers.
    launches_b: Option<[PreparedLaunch; 2]>,
}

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
    steps: HashMap<(u64, u64), StepRecipe>,
    pending_steps: HashMap<(u64, u64), CompiledRecipe>,
    /// Step recipes of sampled requests (the on-card sampler in the verify); empty maps and
    /// `sampled_steps == false` when this runtime cannot carry them.
    ssteps: HashMap<(u64, u64), StepRecipe>,
    pending_ssteps: HashMap<(u64, u64), CompiledRecipe>,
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
    addr: BTreeMap<String, u64>,
    /// Step taps: the tensors bound to a buffer of their own by launch (`nc_tap_slot`)
    /// (`engine/qwen3_insight.rs`).
    tap_names: Vec<String>,
    /// Step taps: the bytes of each buffer a core reads (placed in its room once allocated)
    tap_lens: ins_rt::CoreRead,
    kv_addr: Vec<(u64, u64)>,
    max_ws: u64,
    request_idx: usize,
    verbose: bool,
    pub last_stats: SpecStats,
    // --- mtptree ---
    mtp: Option<mtp::Mtp>,
    tree: Option<tree_step::TreeRt>,
    /// Prompt of the running request (the MTP prefill feeds each row its next token).
    prompt: Vec<i32>,
    /// [lookup] The prompt's tokens the lookup may match: -1 at image and video positions.
    history: Vec<i32>,
    /// [step] the step families run the DeltaNet verify rows in the replay form.
    gdn_replay: bool,
    /// [step] MME verify rows: the per-request conversion of the prefill's state blobs.
    vmconv: Option<vmme::VmConv>,
    /// [step] Launch times of the verify widths measured so far, `[greedy, sampled]` family:
    /// what a request's width policy starts from.
    width_cost: [TreeCost; 2],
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

/// [lanes] What one lane owns of the speculative runtime: its step buffers of both parities and
/// the drafter's context caches and context bound, by name.
#[derive(Debug, Clone, Default)]
pub struct SpecLane {
    pub addr: BTreeMap<String, u64>,
    pub ds: dspine::DSpineLane,
}

impl SpecRuntime {
    /// Rows of the widest verify launch (`sp_ids0` holds one `i32` id per row; 0: none).
    pub(super) fn verify_rows(&self) -> u64 {
        self.act_specs.get("sp_ids0").map_or(0, |b| b / 4)
    }

    /// Rows of the widest launch whose logits the readout copies: the widest verify, or a draft
    /// tree's full shape.
    pub(super) fn readout_rows(&self) -> u64 {
        let tree = self.tree.as_ref().map_or(0, |t| t.shape.n_nodes() as u64);
        self.verify_rows().max(tree)
    }

    /// Bytes of the verify launches' device logits buffer (0: none).
    pub(super) fn verify_logits_bytes(&self) -> u64 {
        self.act_specs.get("logits").copied().unwrap_or(0)
    }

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

    /// [lanes] A lane's share of this runtime at the addresses `addr` (by the names of
    /// [`Self::lane_buffers`]); its context bound starts as loaded (none).
    pub(super) fn lane_at(&self, addr: BTreeMap<String, u64>) -> SpecLane {
        let names = match (&self.drafter, &self.dflash2) {
            (Some(d), _) => d.lane_pool_names(),
            (None, Some(d)) => d.lane_pool_names(),
            (None, None) => self.mtp.as_ref().map_or_else(Vec::new, |m| m.lane_pool_names()),
        };
        let pool = names
            .into_iter()
            .filter_map(|n| addr.get(&n).map(|&a| (n, a)))
            .collect();
        SpecLane {
            addr,
            ds: dspine::DSpineLane {
                pool,
                ctx_floor: -1,
            },
        }
    }

    /// [lanes] Exchanges the active lane's buffers with `lane`'s.
    pub(super) fn swap_lane(&mut self, lane: &mut SpecLane) {
        for (name, a) in lane.addr.iter_mut() {
            if let Some(x) = self.addr.get_mut(name) {
                std::mem::swap(x, a);
            }
        }
        self.kv_addr = self
            .kv_specs
            .iter()
            .map(|(n, &b)| (self.addr[n], b))
            .collect();
        match (self.drafter.as_mut(), self.dflash2.as_mut()) {
            (Some(d), _) => d.swap_lane(&mut lane.ds),
            (None, Some(d)) => d.swap_lane(&mut lane.ds),
            (None, None) => {
                if let Some(m) = self.mtp.as_mut() {
                    m.swap_lane(&mut lane.ds);
                }
            }
        }
    }

    /// [lanes] The active lane's first-step cursor of the replay form (`None` in the checkpoint
    /// form).
    pub(super) fn lane_rp_first(&self) -> Option<u64> {
        self.gdn_replay
            .then(|| self.addr.get("sp_rp_first").copied())
            .flatten()
    }

    /// [lanes] Address of a step buffer of the active lane (`sp_ids0`, ...).
    pub(super) fn step_addr(&self, name: &str) -> u64 {
        self.addr[name]
    }

    /// [lanes] Keeps the active drafter pool's decoder RoPE tables aligned with `weights_addr`.
    pub(super) fn sync_rope(&mut self, weights: &BTreeMap<String, u64>) {
        if let Some(m) = self.mtp.as_mut() {
            m.sync_rope(weights);
        }
    }

    /// [lanes] Everything a batched step binds the same way for every slot: the runtime's own
    /// weights and buffers.
    pub(super) fn shared_addrs(&self) -> &BTreeMap<String, u64> {
        &self.addr
    }

    /// [lanes] Names the runtime binds as weights or tables (never a lane's).
    pub(super) fn is_weight(&self, name: &str) -> bool {
        self.weight_specs.contains_key(name)
    }

    /// The readout matrices this runtime's recipes bind (`engine/lm_head.rs`).
    pub(super) fn bound_head(&self) -> crate::engine::lm_head::BoundHead {
        self.bound_head
    }

    /// [lanes] The runtime's weights and tables (drafter weights, the step tables), which every
    /// slot of a batched step binds the same way.
    pub(super) fn weight_addrs(&self) -> Vec<(String, u64)> {
        self.addr
            .iter()
            .filter(|(n, _)| self.is_weight(n) && n.as_str() != "df_nofix")
            .map(|(n, &a)| (n.clone(), a))
            .collect()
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
        if self.gdn_replay || self.vmconv.is_some() {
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

    /// The verification graphs that a normal load leaves on disk or for first use.
    pub(super) fn deferred_steps(&self, max_chunks: u64) -> Vec<crate::engine::DecodeRecipe> {
        let keys = self.step_keys();
        let families: &[bool] = if self.sampled_steps { &[false, true] } else { &[false] };
        let mut jobs = Vec::new();
        for nch in crate::core::chunks::recipe_chunk_counts(max_chunks) {
            for &key in &keys {
                for &sampled in families {
                    let loaded = if sampled { &self.ssteps } else { &self.steps };
                    if self.step_runs_at(key, nch) && !loaded.contains_key(&(key, nch)) {
                        jobs.push(crate::engine::DecodeRecipe::Verify(key, nch, sampled));
                    }
                }
            }
        }
        jobs
    }

    /// Keys of the step recipes a load compiled (greedy family) and whether the sampled family
    /// exists.
    pub(super) fn loaded_step_keys(&self) -> (Vec<u64>, bool) {
        let mut keys: Vec<u64> = self.pending_steps.keys().map(|k| k.0).collect();
        keys.sort_unstable();
        keys.dedup();
        (keys, self.sampled_steps)
    }
    /// Step taps: plans the further buffers of every tapped tensor of the verify steps (before the
    /// plan is summed).
    pub(super) fn add_tap_buffers(&mut self, w: &crate::engine::insight::Want) -> Result<(), String> {
        self.tap_lens = crate::engine::insight::plan_alternates(&w.tensors, &mut self.act_specs)
            .map_err(|e| format!("verify steps: {e}"))?;
        self.tap_names = w.tensors.clone();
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

    /// Step taps: the verify steps' buffers by name.
    pub(super) fn tap_addr(&self) -> &BTreeMap<String, u64> {
        &self.addr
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

    /// Phase 2 (before the allocation seal): allocates exactly the planned arenas.
    /// `shared` = the base and size of the prefill scratch region, where the shared step
    /// buffers ([`Self::shared_bytes`]) are laid out.
    pub(super) fn allocate(&mut self, dev: &mut HpuDevice, shared: (u64, u64)) -> Result<(), String> {
        let [wb, kb, ab] = self.planned_bytes();
        let mut place = |specs: &BTreeMap<String, u64>,
                         bytes: u64,
                         cat: HbmCat,
                         label: &str,
                         addr: &mut BTreeMap<String, u64>|
         -> Result<(), String> {
            if bytes == 0 {
                return Ok(());
            }
            let mut arena = dev
                .alloc_arena(bytes, cat, label)
                .map_err(|e| format!("alloc {label}: {e}"))?;
            for (name, &b) in specs {
                let (a, _off) = arena
                    .suballoc(b.max(256), 256)
                    .map_err(|e| format!("{label} suballoc '{name}': {e}"))?;
                addr.insert(name.clone(), a);
            }
            Ok(())
        };
        let mut addr = BTreeMap::new();
        place(
            &self.weight_specs,
            wb,
            HbmCat::CatWeights,
            "spec_weights_arena",
            &mut addr,
        )?;
        place(
            &self.kv_specs,
            kb,
            HbmCat::CatKv,
            "spec_kv_arena",
            &mut addr,
        )?;
        place(
            &self.act_specs,
            ab,
            HbmCat::CatScratch,
            "spec_act_arena",
            &mut addr,
        )?;
        // [share] the shared buffers, one after the other from the region's base: where each
        // starts and ends, and whether they fit, are the verified core's (`ds_shared_at`,
        // `ds_shared_end`, `ds_shared_fits`). The need that is checked is the end of the same
        // layout the addresses are taken from.
        let (shared_at, shared_need) = self.shared_layout();
        if !crate::verified::ds_shared_fits(shared_need, shared.1) {
            return Err(format!(
                "the shared verify buffers need {} bytes, the prefill scratch region has {}",
                shared_need, shared.1
            ));
        }
        for (name, at) in self.shared_specs.keys().zip(shared_at) {
            addr.insert(name.clone(), shared.0 + at);
        }
        self.kv_addr = self.kv_specs.iter().map(|(n, &b)| (addr[n], b)).collect();
        // step taps: each buffer a core reads is placed in its room, in one window
        ins_rt::place(&self.tap_lens, &mut addr).map_err(|e| format!("verify steps: {e}"))?;
        self.addr = addr;
        Ok(())
    }

    /// The two parities' pools of a step launch, and with step taps the pools of the second pair
    /// of four launches (the tapped tensors' third and fourth buffers).
    #[allow(clippy::type_complexity)]
    fn step_pools(
        &self,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
    ) -> ([BTreeMap<String, u64>; 2], Option<[BTreeMap<String, u64>; 2]>) {
        let a = [self.step_pool(0, weights_addr, kv_addr, gdn_state), self.step_pool(1, weights_addr, kv_addr, gdn_state)];
        let b = (!self.tap_names.is_empty()).then(|| {
            let mut b = a.clone();
            for (p, pool) in b.iter_mut().enumerate() {
                ins_rt::bind(&self.tap_names, &self.addr, p, true, pool);
            }
            b
        });
        (a, b)
    }

    /// Binding pool of a step launch for step parity `p` (reads buffers `p`, writes `1 - p`).
    fn step_pool(
        &self,
        p: usize,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
    ) -> BTreeMap<String, u64> {
        let mut pool: BTreeMap<String, u64> = weights_addr.clone();
        for (k, &(v, _)) in kv_addr {
            pool.insert(k.clone(), v);
        }
        for (k, &v) in &self.addr {
            pool.insert(k.clone(), v);
        }
        let q = crate::verified::ln_lane_parity_next(p as u64) as usize;
        pool.insert("ids".into(), self.addr[&format!("sp_ids{p}")]);
        pool.insert("next_ids".into(), self.addr[&format!("sp_ids{q}")]);
        pool.insert("cursor".into(), self.addr[&format!("sp_cur{p}")]);
        pool.insert("cursor_out".into(), self.addr[&format!("sp_cur{q}")]);
        pool.insert("a_in".into(), self.addr[&format!("sp_a{p}")]);
        pool.insert("a_out".into(), self.addr[&format!("sp_a{q}")]);
        pool.insert("emitted".into(), self.addr[&format!("sp_emit{p}")]);
        if self.layer_skip.is_some() {
            pool.insert("tokens".into(), self.addr[&format!("sp_tok{q}")]);
        }
        // prompt-lookup rows: the token history alternates like the other step state
        if let (Some(&hi), Some(&ho)) = (
            self.addr.get(&format!("sp_hist{p}")),
            self.addr.get(&format!("sp_hist{q}")),
        ) {
            pool.insert(dspine::LOOKUP_HIST_IN.into(), hi);
            pool.insert(dspine::LOOKUP_HIST_OUT.into(), ho);
        }
        // --- mtptree: the tree steps' pending path move alternates like the other step state ---
        if let (Some(&fi), Some(&fo)) = (
            self.addr.get(&format!("sp_fix{p}")),
            self.addr.get(&format!("sp_fix{q}")),
        ) {
            pool.insert("tfix_in".into(), fi);
            pool.insert("tfix_out".into(), fo);
        }
        for (&l, st) in gdn_state {
            pool.insert(format!("L{l}_S_in"), st.s[p]);
            pool.insert(format!("L{l}_S_ckpt"), st.s[q]);
            pool.insert(format!("L{l}_cs_in"), st.cs[p]);
            pool.insert(format!("L{l}_cs_ckpt"), st.cs[q]);
        }
        ins_rt::bind(&self.tap_names, &self.addr, p, false, &mut pool);
        if self.gdn_replay {
            replay::bind(&mut pool, &self.addr, gdn_state, p);
        }
        if self.vmconv.is_some() {
            // The request's conversion wrote the matrix states into the buffer the prefill did
            // NOT leave its blobs in, so the matrix states alternate opposite to the step
            // parity (which the conv-state rings and the step scalars keep following).
            for (&l, st) in gdn_state {
                pool.insert(format!("L{l}_mS_in"), st.s[q]);
                pool.insert(format!("L{l}_mS_out"), st.s[p]);
            }
        }
        pool
    }

    /// Binds a compiled step recipe (greedy or sampled family) and prepares its two parity
    /// launches. `pools` = the binding pools of step parity 0 and 1 (`step_pool`): the same for
    /// every step recipe, so a caller installing many builds them once.
    fn install_step(
        &mut self,
        sampled: bool,
        key: (u64, u64),
        mut recipe: CompiledRecipe,
        dev: &HpuDevice,
        pools: &([BTreeMap<String, u64>; 2], Option<[BTreeMap<String, u64>; 2]>),
    ) -> Result<(), String> {
        recipe
            .bind_shared_workspace(dev)
            .map_err(|e| format!("bind {} ws: {e}", recipe.name))?;
        let prep_from = |pool: &BTreeMap<String, u64>, p: usize| -> Result<PreparedLaunch, String> {
            let exact = select_exact_bindings(&recipe, pool)?;
            recipe
                .prepare_launch(&exact)
                .map_err(|e| format!("prepare {} (parity {p}): {e}", recipe.name))
        };
        let launches = [prep_from(&pools.0[0], 0)?, prep_from(&pools.0[1], 1)?];
        let launches_b = match &pools.1 {
            Some(b) => Some([prep_from(&b[0], 0)?, prep_from(&b[1], 1)?]),
            None => None,
        };
        let map = if sampled {
            &mut self.ssteps
        } else {
            &mut self.steps
        };
        map.insert(key, StepRecipe { recipe, launches, launches_b });
        Ok(())
    }

    /// The trunk weight whose upload should keep chunk heads for [`Self::finish`] (a block
    /// drafter's cache keys hash samples of the checkpoint's BF16 `lm_head`), with their grid.
    pub(super) fn lm_heads_wanted(&self, spec: &ModelSpec) -> Option<(&'static str, usize, usize)> {
        self.drafter.as_ref().map(|_| {
            (
                dspine::lm_heads_source(spec),
                dspine::LM_HEADS_STEP,
                dspine::LM_HEADS_WIDTH,
            )
        })
    }

    /// Phase 3 (after the seal and the trunk upload): binds workspaces, uploads the tables and the
    /// drafter, and pre-validates the launches of the eager recipes. `lm_heads`: the samples
    /// [`Self::lm_heads_wanted`] asked the trunk upload for, when it took them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish(
        &mut self,
        dev: &HpuDevice,
        spec: &ModelSpec,
        packer: &WeightPacker<'_>,
        stage: &mut PinnedBuf,
        cache_dir: Option<&std::path::Path>,
        weights_addr: &BTreeMap<String, u64>,
        kv_addr: &BTreeMap<String, (u64, u64)>,
        gdn_state: &BTreeMap<usize, GdnLayerState>,
        pf_cursor: u64,
        lm_heads: Option<&crate::synapse::upload::ChunkHeads>,
    ) -> Result<(), String> {
        let n = (self.weight_specs["sp_depth"] / 4) as i32;
        let depth: Vec<u8> = (0..n).flat_map(|i| i.to_le_bytes()).collect();
        let parent: Vec<u8> = (0..n).flat_map(|i| (i - 1).to_le_bytes()).collect();
        dev.upload_h2d_chunked(&depth, self.addr["sp_depth"], stage)
            .map_err(|e| format!("upload sp_depth: {e}"))?;
        dev.upload_h2d_chunked(&parent, self.addr["sp_parent"], stage)
            .map_err(|e| format!("upload sp_parent: {e}"))?;

        if let Some(mut d) = self.drafter.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            d.finish(
                dev,
                spec,
                packer,
                stage,
                cache_dir,
                &self.weight_specs,
                &self.addr,
                &pool,
                self.lmax,
                self.verbose,
                lm_heads,
            )?;
            self.drafter = Some(d);
        }
        if let Some(mut d) = self.dflash2.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            d.upload_draft_vocab(dev, spec, packer, stage, &self.addr)?;
            d.finish(
                dev,
                spec,
                stage,
                &self.weight_specs,
                &self.addr,
                &pool,
                self.lmax,
                self.verbose,
            )?;
            self.dflash2 = Some(d);
        }

        // --- mtptree: shape tables and the MTP head ---
        if let Some(tr) = &self.tree {
            for (name, vals) in tr.tables() {
                let Some(&a) = self.addr.get(&name) else {
                    continue;
                };
                let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
                dev.upload_h2d_chunked(&bytes, a, stage)
                    .map_err(|e| format!("upload {name}: {e}"))?;
            }
        }
        if let Some(mut m) = self.mtp.take() {
            let mut pool: BTreeMap<String, u64> = weights_addr.clone();
            for (k, &(v, _)) in kv_addr {
                pool.insert(k.clone(), v);
            }
            for (k, &v) in &self.addr {
                pool.insert(k.clone(), v);
            }
            pool.insert("ctx_cursor".into(), pf_cursor);
            m.finish(
                dev,
                spec,
                packer,
                stage,
                &self.weight_specs,
                &self.addr,
                pool,
                self.verbose,
            )?;
            self.mtp = Some(m);
        }

        if let Some(vc) = self.vmconv.as_mut() {
            vc.finish(dev, gdn_state)?;
        }
        if let Some(mut ls) = self.layer_skip.take() {
            ls.finish(dev, stage, weights_addr, kv_addr, gdn_state, &self.addr)?;
            self.layer_skip = Some(ls);
        }
        let pending: Vec<((u64, u64), CompiledRecipe)> = self.pending_steps.drain().collect();
        let pools = self.step_pools(weights_addr, kv_addr, gdn_state);
        for (key, r) in pending {
            self.install_step(false, key, r, dev, &pools)?;
        }
        let pending: Vec<((u64, u64), CompiledRecipe)> = self.pending_ssteps.drain().collect();
        for (key, r) in pending {
            self.install_step(true, key, r, dev, &pools)?;
        }
        Ok(())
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

    /// [`Self::prefill_io`] for a tile on the wavefront's second buffer set: `taps` are that
    /// set's tap rows, in tap order.
    pub(super) fn prefill_io_set1(&self, l: usize, xin: u64, xout: u64, taps: &[u64]) -> (u64, u64) {
        let layers = self.tap_layers();
        let tap = |layer: usize| {
            layers
                .iter()
                .position(|&t| t == layer)
                .and_then(|i| taps.get(i).copied())
        };
        let xin = if l > 0 {
            tap(l - 1).unwrap_or(xin)
        } else {
            xin
        };
        (xin, tap(l).unwrap_or(xout))
    }

    /// Prefill routing for the drafter's target-layer taps: a tapped layer writes its output to
    /// the tap buffer and the next layer reads it from there.
    pub(super) fn prefill_io(&self, l: usize, xin: u64, xout: u64) -> (u64, u64) {
        if let Some(d) = &self.dflash2 {
            return d.prefill_io(&self.addr, l, xin, xout);
        }
        let Some(d) = &self.drafter else {
            return (xin, xout);
        };
        let tap = |layer: usize| {
            d.cfg
                .taps
                .iter()
                .position(|&t| t == layer)
                .map(|i| self.addr[&format!("df_tap{i}")])
        };
        let xin = if l > 0 {
            tap(l - 1).unwrap_or(xin)
        } else {
            xin
        };
        (xin, tap(l).unwrap_or(xout))
    }
}

// ============================================================================
// Engine hooks (the engine's private fields are visible here)
// ============================================================================

/// After a prefill tile's layers: zeroes the tap rows past the tile's own that may be undefined (the
/// padded rows of the routed-experts recipe), in the order of the compute stream. A context pass
/// may read every row of the tap buffers, of this tile or of a later one, and writes the K / V of
/// each into the context caches. A masked cache row must still be a finite number (0 x NaN in the
/// P x V GEMM), so no row with undefined contents stays in a tap buffer.
fn zero_padded_taps(eng: &Qwen3Engine, tile_len: u64) -> Result<(), String> {
    use crate::verified::{dt_pad_bytes, dt_pad_from};
    // an error below returns with zeroing launches queued: the request's error path drains every
    // stream before anything is freed or reused (`generate_cancellable`)
    let written = eng.moe_rx.undefined_end(tile_len, eng.prefill_tile);
    let row = eng.spec.hidden * 2;
    let bytes = dt_pad_bytes(tile_len, written, row);
    let Some(rt) = eng.specdec.as_ref().filter(|_| bytes > 0) else {
        return Ok(());
    };
    let taps = match (&rt.dflash2, &rt.drafter) {
        (Some(d), _) => d.cfg.taps.len(),
        (None, Some(d)) => d.cfg.taps.len(),
        (None, None) => 0,
    };
    for i in 0..taps {
        let addr = rt.addr[&format!("df_tap{i}")] + dt_pad_from(tile_len, written, row);
        eng.dev
            .zero_hbm_compute(addr, bytes)
            .map_err(|e| format!("zero the padded rows of drafter tap {i}: {e}"))?;
    }
    Ok(())
}

/// After the trunk layers of one prefill tile: the drafter's context K/V for the tile's rows.
pub(super) fn prefill_tile_hook(
    eng: &mut Qwen3Engine,
    pos: u64,
    tile_len: u64,
) -> Result<(), String> {
    // --- mtptree ---
    if eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_some()) {
        return mtp::prefill_tile(eng, pos, tile_len);
    }
    zero_padded_taps(eng, tile_len)?;
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    if let Some(d) = rt.dflash2.as_mut() {
        return d.launch_ctx(
            dev,
            spec,
            cache,
            driver_version,
            &rt.elf_hashes,
            rt.lmax,
            pos,
            tile_len,
            None,
        );
    }
    let Some(d) = rt.drafter.as_mut() else {
        return Ok(());
    };
    d.launch_ctx(
        dev,
        spec,
        cache,
        driver_version,
        &rt.elf_hashes,
        rt.lmax,
        pos,
        tile_len,
    )
}

/// [`prefill_tile_hook`] for a tile on the wavefront's second buffer set: the drafter's context
/// pass reads that set's tap rows and cursor (`over` = tensor name -> address).
pub(super) fn prefill_tile_hook_set1(
    eng: &mut Qwen3Engine,
    pos: u64,
    tile_len: u64,
    over: &BTreeMap<String, u64>,
) -> Result<(), String> {
    let Qwen3Engine {
        specdec,
        dev,
        spec,
        cache,
        driver_version,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    if let Some(d) = rt.dflash2.as_mut() {
        return d.launch_ctx(
            dev,
            spec,
            cache,
            driver_version,
            &rt.elf_hashes,
            rt.lmax,
            pos,
            tile_len,
            Some(over),
        );
    }
    if rt.mtp.is_some() {
        return Err("the wavefront has no second buffer set for this drafter".into());
    }
    let Some(d) = rt.drafter.as_mut() else {
        return Ok(());
    };
    d.launch_ctx_over(
        dev,
        spec,
        cache,
        driver_version,
        &rt.elf_hashes,
        rt.lmax,
        pos,
        tile_len,
        Some(over),
    )
}

/// Start of a request: the prompt, for drafters whose prefill needs more than the tile's rows.
pub(super) fn begin_request(eng: &mut Qwen3Engine, prompt_ids: &[i32]) {
    // prompt-lookup rows: image and video positions carry -1 in the history, so no n-gram
    // matches inside an image span and none is ever proposed (the kernels cut a tail there)
    // (which prompt tokens are hidden is the verified core's rule, `ds_lookup_masks`; an id
    // below 0 in the tower's description means "this model has none" and equals no token)
    let pads: Option<(u64, u64)> = eng.vision.as_ref().map(|v| {
        let id = |t: i32| u64::try_from(t).unwrap_or(u64::MAX);
        (id(v.spec().image_token_id), id(v.spec().video_token_id))
    });
    let hidden = |t: i32| -> bool {
        match (pads, u64::try_from(t)) {
            (Some((image, video)), Ok(tok)) => crate::verified::ds_lookup_masks(tok, image, video),
            _ => false,
        }
    };
    if let Some(rt) = eng.specdec.as_mut() {
        if rt.mtp.is_some() {
            rt.prompt.clear();
            rt.prompt.extend_from_slice(prompt_ids);
        }
        if rt.keeps_history() {
            rt.history.clear();
            rt.history.extend(
                prompt_ids
                    .iter()
                    .map(|&t| if hidden(t) { -1 } else { t }),
            );
        }
    }
}

/// [lanes] A drafter's context or K/V cache (a lane's own).
pub(super) fn is_drafter_cache(name: &str) -> bool {
    dspine::is_drafter_kv(name) || mtp::is_mtp_kv(name)
}

/// [lanes] The first drafts of a lane's request (anchor = the prefill's token at `cursor`, right
/// after that prefill): at most `t - 1`.
pub(super) fn lane_block0(
    eng: &mut Qwen3Engine,
    first: i32,
    cursor: u64,
    t: usize,
    sampled: bool,
) -> Result<Vec<i32>, String> {
    let Qwen3Engine {
        specdec,
        dev,
        stage_io,
        ..
    } = eng;
    let rt = specdec.as_mut().expect("spec runtime");
    match (rt.drafter.as_mut(), rt.dflash2.as_mut()) {
        (Some(d), _) => d.launch_block0(dev, stage_io, first, cursor as i32, sampled),
        (None, Some(d)) => d.launch_block0(dev, stage_io, first, cursor as i32),
        (None, None) => Ok(mtp::first_block(eng, first, cursor, t)?.split_off(1)),
    }
}

/// Start of a request, after its prefix plan: tells a drafter that keeps its context in rings
/// the first position whose ring row is valid for this request (`floor`, from the verified
/// `pc_ring_flo`). A cold request reads from position 0.
pub(super) fn set_context_floor(eng: &mut Qwen3Engine, floor: u64) -> Result<(), String> {
    let Qwen3Engine {
        specdec,
        dev,
        stage_io,
        ..
    } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    match (rt.drafter.as_mut(), rt.dflash2.as_mut()) {
        (Some(d), _) => d.set_context_floor(dev, stage_io, floor),
        (None, Some(d)) => d.set_context_floor(dev, stage_io, floor),
        (None, None) => Ok(()),
    }
}

/// The drafter's context caches as `(row layout, address, bytes)`, for the request reset.
pub(super) fn request_caches(eng: &Qwen3Engine) -> Vec<(request_reset::CacheLayout, u64, u64)> {
    let Some(rt) = eng.specdec.as_ref() else {
        return Vec::new();
    };
    rt.kv_specs
        .keys()
        .zip(&rt.kv_addr)
        .map(|(name, &(addr, bytes))| (rt.cache_layout(name, bytes, eng.max_chunks), addr, bytes))
        .collect()
}

fn ensure_step(eng: &mut Qwen3Engine, t: u64, nch: u64) -> Result<(), String> {
    ensure_step_as(eng, false, t, nch)
}

/// Makes the step of `t` rows over `nch` chunks launchable (greedy or sampled family); a first
/// use of a chunk count that was not compiled at load compiles into the shared workspace.
fn ensure_step_as(eng: &mut Qwen3Engine, sampled: bool, t: u64, nch: u64) -> Result<(), String> {
    let rt = eng.specdec.as_ref().expect("spec runtime");
    let have = if sampled { &rt.ssteps } else { &rt.steps };
    if have.contains_key(&(t, nch)) {
        return Ok(());
    }
    // [area] the plan holds no buffers for a chain step outside the verify area
    if !rt.step_runs_at(t, nch) {
        return Err(format!(
            "spec step T={t} C={nch}: {} rows x chunks exceed the {} the plan holds verify buffers for",
            t * nch,
            rt.row_area
        ));
    }
    let t0 = Instant::now();
    let gb = eng.describe_decode_recipe(&crate::engine::DecodeRecipe::Verify(t, nch, sampled))?;
    let recipe = gb
        .compile(Arc::clone(eng.dev.api()), &eng.cache, &eng.driver_version)
        .map_err(|e| format!("compile spec step T={t} C={nch}: {e}"))?;
    let (name, from_cache) = (recipe.name.clone(), recipe.from_cache);
    let Qwen3Engine {
        specdec,
        dev,
        weights_addr,
        kv_addr,
        gdn_state,
        ..
    } = eng;
    let rt = specdec.as_mut().expect("spec runtime");
    let pools = rt.step_pools(weights_addr, kv_addr, gdn_state);
    rt.install_step(sampled, (t, nch), recipe, dev, &pools)?;
    if eng.verbose {
        eprintln!(
            "[gaudium] recipe {name} was not ready: the request waited {:.1} ms for it ({})",
            t0.elapsed().as_secs_f64() * 1000.0,
            if from_cache {
                "loaded from the recipe cache"
            } else {
                "compiled"
            }
        );
    }
    Ok(())
}
