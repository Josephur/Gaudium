//! Options of the decode step recipes that are not part of a model's or a drafter's contract:
//! how the verify rows of the Gated DeltaNet layers keep their state, the precision and the
//! readout width of an on-card drafter, and the device trace of chosen launches.
//!
//! Defaults come from [`StepOpts::from_env`], so a process that builds its engine configuration
//! without knowing these options (the server) can still be steered through the environment; the
//! command line overrides them.

use std::path::PathBuf;

use crate::synapse::profiler::ProfileWindow;

/// Draft-vocabulary rows of an on-card block drafter's readout when nothing else is asked for:
/// the lowest token ids (BPE merge order, most frequent first) plus the control-token block.
pub const DEFAULT_DRAFT_VOCAB: u64 = 98_304;

/// Drafter environment variables read by [`StepOpts::from_env`]. Stripped when spawning a
/// target-only BF16 calibration child so parent drafter settings never leak into `--fp8-calibrate`.
pub(crate) const DRAFTER_ENV_VARS: &[&str] = &[
    "GAUDIUM_DRAFT_FP8",
    "GAUDIUM_DRAFT_HEAD_FP8",
    "GAUDIUM_DRAFT_FP8_ACT",
    "GAUDIUM_DRAFT_VOCAB",
    "GAUDIUM_DRAFT_RING",
    "GAUDIUM_MTP_GATE",
];

/// How a speculative step carries the Gated DeltaNet recurrent state across its verify rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GdnVerify {
    /// One state checkpoint per verify row; the next step starts from the accepted row's
    /// checkpoint. Token-identical to `K = 0`.
    #[default]
    Checkpoint,
    /// No per-row checkpoints: every row keeps its rank-1 update, and the next step applies the
    /// accepted rows' updates to its start state again, with the row kernel's own arithmetic in
    /// the row kernel's own order. Token-identical to `K = 0`.
    Replay,
    /// The rows read the step's start state through batched GEMMs on the MME and the accepted
    /// rows are committed in one closed form. Faster per verify row, but NOT token-identical to
    /// `K = 0`: another fp32 summation order, so a stream may fork at a near-tie of the logits.
    /// Opt-in only.
    Mme,
}

impl GdnVerify {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "checkpoint" | "ckpt" => Some(Self::Checkpoint),
            "replay" => Some(Self::Replay),
            "mme" => Some(Self::Mme),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Checkpoint => "checkpoint",
            Self::Replay => "replay",
            Self::Mme => "mme",
        }
    }
}

#[derive(Debug, Clone)]
pub struct StepOpts {
    /// Device traces of decode launches (`--profile-steps`); recipes compile fresh when set.
    pub profile: Vec<ProfileWindow>,
    /// Rows of the block drafter's readout (DSpine, DFlash2): `None` = [`DEFAULT_DRAFT_VOCAB`]
    /// when the vocabulary is larger, `Some(0)` = the full vocabulary.
    pub draft_vocab: Option<u64>,
    /// FP8 weight GEMMs in the DSpine / Inkling 2 MTP drafter's layers: `None` = on when the
    /// drafter's activation-scale table exists, `Some(false)` = BF16.
    pub draft_fp8: Option<bool>,
    /// FP8 vs 16-bit BF16 readout head (`W_head`) when the Inkling 2 MTP drafter runs in FP8:
    /// `None` = default (`bf16`), `Some(false)` = 16-bit BF16 `W_head`, `Some(true)` = FP8 `mtw_W_head`.
    pub draft_head_fp8: Option<bool>,
    /// The drafter's activation-scale table (default `<draft dir>-gaudium-pc/act_scales_ds.txt`).
    pub draft_fp8_act: Option<PathBuf>,
    /// Calibration run: the drafter stays BF16, its GEMM input sites are read back after every
    /// launch, and the table is written here when the process ends.
    pub draft_fp8_calibrate: Option<PathBuf>,
    /// Context caches of a block drafter with a sliding window as rings of that window instead
    /// of one row per context position (drafts only; the step then costs the same at every
    /// context size). `None`: when the ring kernels and their glue library are installed.
    pub draft_ring: Option<bool>,
    /// Experiment: the DSpine walk also says how many of its drafts are worth a verify row
    /// (those whose chain it believes right with more than this probability), and the next
    /// step skips the recurrent rows past them. `None` = every row of the step's width runs.
    /// Greedy requests of a hybrid model in the checkpoint verify form. Drafts only.
    pub draft_gate: Option<f32>,
    /// Drafts the gate always keeps (default 1).
    pub draft_gate_min: Option<u64>,
    /// With `draft_gate`: the chain probability above which the walk trusts a draft
    /// (`--draft-gate-cut`; default `dspine::GATE_CUT`).
    pub draft_gate_cut: Option<f32>,
    /// Rows of the widest verify step that runs at every chunk count of the context
    /// (`--draft-full-rows`); wider `--draft-k` steps run while rows x chunks stay within it.
    pub draft_full_rows: Option<u64>,
    /// The verify rows' attention scores and probabilities live in the prefill scratch region
    /// (`--draft-share-scratch`).
    pub draft_share_scratch: Option<bool>,
    /// With `draft_gate` and several `--draft-k` widths: the step's width follows the valid
    /// rows the walk last reported (the narrowest listed width that verifies them) instead of
    /// the acceptance statistics of the width policy. `None` = on.
    pub draft_gate_width: Option<bool>,
    /// Experiment: rows of a DSpine block (the anchor plus the drafts) instead of the
    /// checkpoint's `block_size`. The block pass is the same per row at any length, so a
    /// checkpoint can be run past the length it was trained with. Drafts only.
    pub draft_block: Option<u64>,
    /// Experiment: prompt-lookup rows after a drafter's block (DSpine, DFlash2, an MTP chain). Every step searches the token
    /// history on the card for the most recent earlier occurrence of the block's last tokens and
    /// appends the tokens that followed it as this many further drafts (0 / `None` = off).
    pub draft_lookup: Option<u64>,
    /// Experiment: tokens of the longest match the lookup counts (2..=16; the classic search
    /// counts 4). `None` = the classic search, unless a branch is asked for.
    pub draft_lookup_match: Option<u64>,
    /// Experiment: where the lookup rows start when the gated walk cut its chain: after the
    /// drafts it kept (`LookCut`) or at the verified token (`LookRoot`). `None` / `LookTail` =
    /// only after a whole block.
    pub draft_lookup_branch: Option<crate::verified::LookupMode>,
    /// Tokens a match needs before lookup rows replace the drafts of a cut chain (default 4).
    pub draft_lookup_branch_min: Option<u64>,
    /// Most lookup rows laid out at a cut chain (0 / `None` = as many as the step has rows).
    pub draft_lookup_branch_rows: Option<u64>,
    /// The lookup branch's threshold while its rows are being accepted
    /// (`--draft-lookup-branch-low`; default `dspine::LOOKUP_BRANCH_LOW`).
    pub draft_lookup_branch_low: Option<u64>,
    /// Experiment: with gate-driven widths, a step is launched only after the step before it
    /// completed, so its width follows that step's own valid rows instead of the count one step
    /// older. `None` = off (two launches in flight).
    pub draft_gate_fresh: Option<bool>,
    /// Debug: after every step the host recomputes the lookup rows and the valid rows from the
    /// request's tokens and fails the request when the card's differ.
    pub draft_lookup_check: bool,
    /// DeltaNet state handling of the verify rows.
    pub gdn_verify: GdnVerify,
    /// `gdn_verify` was named (`--gdn-verify`, `GAUDIUM_GDN_VERIFY`); otherwise a load of several
    /// lanes takes the replay form (`engine::lane_verify`).
    pub gdn_verify_asked: bool,
    /// Checkpoint form: run the rows with the kernel build that takes its per-row gate scalars as
    /// vector loads (bit-identical, fewer slow scalar loads from device memory). `None`: when
    /// that kernel and its glue library are installed.
    pub gdn_fast_rows: Option<bool>,
    /// Opt-in Qwen4-MoE DFlash2 verify-width gate: also runs a 1-row native MTP head and verifies
    /// wide when MTP agrees with DFlash2's first draft, narrow when it disagrees (`--mtp-gate` or
    /// `GAUDIUM_MTP_GATE=1`).
    pub mtp_gate: bool,
    /// `K = 0` requests whose tokens the card picks (greedy, or sampled with the on-card sampler)
    /// decode enqueue-ahead: the next step is queued while the current one runs, its token fed
    /// back on the card (same recipes, same tokens).
    pub k0_pipeline: bool,
    /// Tokens a sampled or MoE request of that loop produces before a step is enqueued behind
    /// another: an answer shorter than this ends with nothing queued behind its last step.
    pub k0_hold: u64,
}

/// `StepOpts::k0_hold` when nothing names one. A step enqueued behind the end of an answer costs
/// about one step, and a step enqueued ahead saves about 0.3 ms: the hold keeps answers of a
/// few dozen tokens, which that saving cannot pay for, as they were.
pub const DEFAULT_K0_HOLD: u64 = 64;

impl Default for StepOpts {
    fn default() -> Self {
        Self {
            profile: Vec::new(),
            draft_vocab: None,
            draft_fp8: None,
            draft_head_fp8: None,
            draft_fp8_act: None,
            draft_fp8_calibrate: None,
            draft_ring: None,
            draft_gate: None,
            draft_gate_min: None,
            draft_gate_cut: None,
            draft_full_rows: None,
            draft_share_scratch: None,
            draft_gate_width: None,
            draft_block: None,
            draft_lookup: None,
            draft_lookup_match: None,
            draft_lookup_branch: None,
            draft_lookup_branch_min: None,
            draft_lookup_branch_rows: None,
            draft_lookup_branch_low: None,
            draft_gate_fresh: None,
            draft_lookup_check: false,
            gdn_verify: GdnVerify::default(),
            gdn_verify_asked: false,
            gdn_fast_rows: None,
            mtp_gate: false,
            k0_pipeline: true,
            k0_hold: DEFAULT_K0_HOLD,
        }
    }
}

impl StepOpts {
    /// Sets the DSpine draft option a server's command line names (`flag`, its value `v`), with
    /// the range checks of the one-shot command line; `Ok(false)` for any other flag.
    pub fn set_draft_option(&mut self, flag: &str, v: &str) -> Result<bool, String> {
        let num = || v.parse::<u64>().map_err(|_| format!("invalid {flag} '{v}'"));
        let prob = || match v.parse::<f32>() {
            Ok(p) if p > 0.0 && p < 1.0 => Ok(p),
            _ => Err(format!("{flag}: a probability above 0 and below 1")),
        };
        let within = |n: u64, lo: u64, hi: u64| {
            if (lo..=hi).contains(&n) {
                Ok(n)
            } else {
                Err(format!("{flag} {n}: {lo}..={hi}"))
            }
        };
        match flag {
            "--draft-gate" => self.draft_gate = Some(prob()?),
            "--draft-gate-cut" => self.draft_gate_cut = Some(prob()?),
            "--draft-block" => self.draft_block = Some(within(num()?, 2, 32)?),
            "--draft-lookup" => self.draft_lookup = Some(within(num()?, 0, 30)?),
            "--draft-lookup-match" => self.draft_lookup_match = Some(within(num()?, 2, 16)?),
            "--draft-lookup-branch-min" => {
                self.draft_lookup_branch_min = Some(within(num()?, 1, 16)?)
            }
            "--draft-lookup-branch-low" => {
                self.draft_lookup_branch_low = Some(within(num()?, 1, 16)?)
            }
            "--draft-lookup-branch" => {
                use crate::verified::LookupMode;
                self.draft_lookup_branch = Some(match v {
                    "off" => LookupMode::LookTail,
                    "cut" => LookupMode::LookCut,
                    "root" => LookupMode::LookRoot,
                    _ => return Err(format!("{flag}: off, cut or root")),
                })
            }
            "--draft-full-rows" => self.draft_full_rows = Some(within(num()?, 1, 32)?),
            "--draft-share-scratch" => {
                self.draft_share_scratch = Some(match v {
                    "0" => false,
                    "1" => true,
                    _ => return Err(format!("{flag}: 0 or 1")),
                })
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Copies the DSpine draft options of a server's command line (`self`) into one model's
    /// options, leaving out what that model cannot take. A model served on several lanes
    /// (`single` false) takes none of them: its batched steps keep the plain walk and the
    /// checkpoint's block, and the gate does not run in the verify form the lanes use. The gate
    /// and the lookup rows it places need a hybrid model (`hybrid`: the valid rows go to the
    /// recurrent kernels). A server loads several models with one command line, so an option a
    /// model cannot take is dropped for that model instead of refusing its load. Returns
    /// whether the options were applied (`false`: the model keeps plain DSpine steps, whose
    /// widths must stay within the checkpoint's block).
    pub fn apply_draft_options(&self, to: &mut StepOpts, hybrid: bool, single: bool) -> bool {
        if !single {
            return false;
        }
        to.draft_block = self.draft_block;
        to.draft_lookup = self.draft_lookup;
        to.draft_lookup_match = self.draft_lookup_match;
        if hybrid && self.draft_gate.is_some() {
            to.draft_gate = self.draft_gate;
            to.draft_gate_cut = self.draft_gate_cut;
            to.draft_lookup_branch = self.draft_lookup_branch;
            to.draft_lookup_branch_min = self.draft_lookup_branch_min;
            to.draft_lookup_branch_low = self.draft_lookup_branch_low;
        }
        to.draft_full_rows = self.draft_full_rows;
        to.draft_share_scratch = self.draft_share_scratch;
        true
    }

    /// [`Self::apply_draft_options`] for a chain drafter without a gate (DFlash2, an MTP chain):
    /// the lookup rows alone, on one stream, when a step has room for them after a block of
    /// `widest` drafts. Returns the rows applied (0 = none; a drop for want of room is logged).
    pub fn apply_lookup_options(&self, to: &mut StepOpts, single: bool, widest: u64) -> u64 {
        let max = crate::engine::qwen3::spec::SPEC_MAX_ROWS;
        let rows = self
            .draft_lookup
            .filter(|&r| single && crate::verified::ds_step_rows_fit(widest.saturating_add(1), r, max))
            .unwrap_or(0);
        if let Some(asked) = self.draft_lookup.filter(|&r| single && r > 0 && rows == 0) {
            eprintln!(
                "[server] --draft-lookup {asked} dropped: no room beside a block of {widest} drafts in a step of {max} rows"
            );
        }
        if rows > 0 {
            to.draft_lookup = Some(rows);
            to.draft_lookup_match = self.draft_lookup_match;
        }
        rows
    }

    /// Clears drafter fields populated from ambient environment variables for target-only
    /// `--fp8-calibrate` runs that load no drafter.
    pub fn clear_drafter_env(&mut self) {
        self.draft_vocab = None;
        self.draft_fp8 = None;
        self.draft_head_fp8 = None;
        self.draft_fp8_act = None;
        self.draft_fp8_calibrate = None;
        self.draft_ring = None;
        self.mtp_gate = false;
    }

    /// Clears SynapseAI-only drafter steering experiment fields copied from a mixed server's
    /// shared command line so a Direct alias served beside SynapseAI models keeps only its own
    /// supported block behavior (explicit per-model `--draft-lookup <id=L>` is checked separately).
    pub(crate) fn clear_server_draft_steering(&mut self) {
        self.draft_block = None;
        self.draft_gate = None;
        self.draft_gate_min = None;
        self.draft_gate_cut = None;
        self.draft_gate_width = None;
        self.draft_gate_fresh = None;
        self.draft_full_rows = None;
        self.draft_share_scratch = None;
        self.draft_lookup = None;
        self.draft_lookup_match = None;
        self.draft_lookup_branch = None;
        self.draft_lookup_branch_min = None;
        self.draft_lookup_branch_rows = None;
        self.draft_lookup_branch_low = None;
        self.draft_lookup_check = false;
    }

    /// Lists every SynapseAI-only drafter steering or decode-step flag set in `self` (excluding
    /// defaults and explicit `--draft-lookup 0` opt-out). Destructures `Self` exhaustively so any
    /// new `StepOpts` field must be classified for Direct.
    // TODO(rusty-bends-overhaul): every non-default StepOpts field is either honoured by the
    // selected Direct engine (and forwarded to any worker) or reported here for upfront refusal.
    pub(crate) fn direct_unsupported_flags(&self) -> Vec<&'static str> {
        let Self {
            // Checked by `option_support::LoadOption` across all Direct engines:
            profile: _,
            draft_vocab: _,
            draft_ring: _,
            mtp_gate: _,
            // Checked by each Direct family's precision / activation-table / calibration admission:
            draft_fp8: _,
            draft_head_fp8: _,
            draft_fp8_act: _,
            draft_fp8_calibrate: _,
            // SynapseAI-only drafter steering & experiment fields:
            draft_block,
            draft_gate,
            draft_gate_min,
            draft_gate_cut,
            draft_gate_width,
            draft_gate_fresh,
            draft_full_rows,
            draft_share_scratch,
            draft_lookup,
            draft_lookup_match,
            draft_lookup_branch,
            draft_lookup_branch_min,
            draft_lookup_branch_rows,
            draft_lookup_branch_low,
            draft_lookup_check,
            // SynapseAI-only DeltaNet verify & K=0 decode-loop fields:
            gdn_verify,
            gdn_verify_asked,
            gdn_fast_rows,
            k0_pipeline,
            k0_hold,
        } = self;

        [
            (draft_block.is_some(), "--draft-block"),
            (draft_gate.is_some(), "--draft-gate"),
            (draft_gate_min.is_some(), "--draft-gate-min"),
            (draft_gate_cut.is_some(), "--draft-gate-cut"),
            (draft_gate_width.is_some(), "--draft-gate-width"),
            (draft_gate_fresh.is_some(), "--draft-gate-fresh"),
            (draft_full_rows.is_some(), "--draft-full-rows"),
            (draft_share_scratch.is_some(), "--draft-share-scratch"),
            (draft_lookup.is_some_and(|n| n > 0), "--draft-lookup"),
            (draft_lookup_match.is_some(), "--draft-lookup-match"),
            (draft_lookup_branch.is_some(), "--draft-lookup-branch"),
            (draft_lookup_branch_min.is_some(), "--draft-lookup-branch-min"),
            (draft_lookup_branch_rows.is_some(), "--draft-lookup-branch-rows"),
            (draft_lookup_branch_low.is_some(), "--draft-lookup-branch-low"),
            (*draft_lookup_check, "--draft-lookup-check"),
            (*gdn_verify_asked || *gdn_verify != GdnVerify::default(), "--gdn-verify"),
            (gdn_fast_rows.is_some(), "--gdn-fast-rows"),
            (!*k0_pipeline, "--k0-pipeline"),
            (*k0_hold != DEFAULT_K0_HOLD, "--k0-hold"),
        ]
        .into_iter()
        .filter_map(|(asked, flag)| asked.then_some(flag))
        .collect()
    }

    /// Refuses SynapseAI-only drafter steering and decode-step flags that Direct engines do not
    /// implement, without rejecting defaults (including explicit `--draft-lookup 0` opt-out).
    pub(crate) fn check_direct_step_flags(&self, engine: &str) -> Result<(), String> {
        if let Some(flag) = self.direct_unsupported_flags().into_iter().next() {
            return Err(format!(
                "{engine} does not support {flag} (SynapseAI-only decode/drafter steering option)"
            ));
        }
        Ok(())
    }

    /// Defaults, with the environment's overrides: `GAUDIUM_DRAFT_VOCAB` (rows, 0 = full),
    /// `GAUDIUM_DRAFT_FP8` (0 / 1), `GAUDIUM_DRAFT_FP8_ACT` (table path), `GAUDIUM_DRAFT_RING`
    /// (0 / 1), `GAUDIUM_GDN_VERIFY` (`checkpoint` / `replay` / `mme`), `GAUDIUM_GDN_FAST_ROWS`
    /// (0 / 1), `GAUDIUM_K0_PIPELINE` (0 / 1), `GAUDIUM_K0_HOLD` (tokens). A value that does not
    /// parse is ignored.
    pub fn from_env() -> Self {
        let var = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
        let switch = |k: &str| {
            var(k).and_then(|v| match v.trim() {
                "0" => Some(false),
                "1" => Some(true),
                _ => None,
            })
        };
        Self {
            profile: Vec::new(),
            draft_vocab: var("GAUDIUM_DRAFT_VOCAB").and_then(|v| v.trim().parse().ok()),
            draft_fp8: var("GAUDIUM_DRAFT_FP8").and_then(|v| match v.trim() {
                "0" => Some(false),
                "1" => Some(true),
                _ => None,
            }),
            draft_head_fp8: var("GAUDIUM_DRAFT_HEAD_FP8").and_then(|v| parse_draft_head_fp8(&v)),
            draft_fp8_act: var("GAUDIUM_DRAFT_FP8_ACT").map(PathBuf::from),
            draft_fp8_calibrate: None,
            draft_ring: switch("GAUDIUM_DRAFT_RING"),
            draft_gate: None,
            draft_gate_min: None,
            draft_gate_cut: None,
            draft_full_rows: None,
            draft_share_scratch: None,
            draft_gate_width: None,
            draft_block: None,
            draft_lookup: None,
            draft_lookup_match: None,
            draft_lookup_branch: None,
            draft_lookup_branch_min: None,
            draft_lookup_branch_rows: None,
            draft_lookup_branch_low: None,
            draft_gate_fresh: None,
            draft_lookup_check: false,
            gdn_verify: var("GAUDIUM_GDN_VERIFY")
                .and_then(|v| GdnVerify::parse(v.trim()))
                .unwrap_or_default(),
            gdn_verify_asked: var("GAUDIUM_GDN_VERIFY").is_some_and(|v| GdnVerify::parse(v.trim()).is_some()),
            gdn_fast_rows: var("GAUDIUM_GDN_FAST_ROWS").and_then(|v| match v.trim() {
                "0" => Some(false),
                "1" => Some(true),
                _ => None,
            }),
            mtp_gate: switch("GAUDIUM_MTP_GATE").unwrap_or(false),
            k0_pipeline: var("GAUDIUM_K0_PIPELINE").is_none_or(|v| v.trim() != "0"),
            k0_hold: var("GAUDIUM_K0_HOLD")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(DEFAULT_K0_HOLD),
        }
    }

    /// Readout rows of a block drafter over a vocabulary of `vocab` ids with `n_ctl` control
    /// tokens that must stay reachable: 0 = the full vocabulary.
    pub fn draft_rows(&self, vocab: u64, n_ctl: u64) -> Result<u64, String> {
        let n = self.draft_vocab.unwrap_or(DEFAULT_DRAFT_VOCAB);
        if n == 0 || n >= vocab {
            return Ok(0);
        }
        if !n.is_multiple_of(128) || n < 1024 || n <= n_ctl {
            return Err(format!(
                "draft vocabulary {n}: need 0 or a multiple of 128 in [1024, {vocab}) above the {n_ctl} control tokens"
            ));
        }
        Ok(n)
    }
}

fn parse_draft_head_fp8(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "bf16" => Some(false),
        "1" | "true" | "on" | "fp8" => Some(true),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_head_fp8_parses_modes() {
        for v in ["0", "false", "off", "bf16", " BF16 "] {
            assert_eq!(parse_draft_head_fp8(v), Some(false), "{v}");
        }
        for v in ["1", "true", "on", "fp8", " FP8 "] {
            assert_eq!(parse_draft_head_fp8(v), Some(true), "{v}");
        }
        assert_eq!(parse_draft_head_fp8("int8"), None);
        assert_eq!(parse_draft_head_fp8(""), None);
    }

    #[test]
    fn draft_rows_default_and_bounds() {
        let o = StepOpts::default();
        assert_eq!(o.draft_rows(248_320, 33), Ok(DEFAULT_DRAFT_VOCAB));
        // a vocabulary no larger than the default keeps the full readout
        assert_eq!(o.draft_rows(65_536, 33), Ok(0));
        let full = StepOpts {
            draft_vocab: Some(0),
            ..StepOpts::default()
        };
        assert_eq!(full.draft_rows(248_320, 33), Ok(0));
        let odd = StepOpts {
            draft_vocab: Some(1000),
            ..StepOpts::default()
        };
        assert!(odd.draft_rows(248_320, 33).is_err());
        let small = StepOpts {
            draft_vocab: Some(65_536),
            ..StepOpts::default()
        };
        assert_eq!(small.draft_rows(248_320, 33), Ok(65_536));
    }

    #[test]
    fn a_servers_draft_options_are_checked_and_given_to_the_models_that_can_take_them() {
        let mut o = StepOpts::default();
        for (f, v) in [
            ("--draft-gate", "0.05"),
            ("--draft-gate-cut", "0.5"),
            ("--draft-lookup", "16"),
            ("--draft-lookup-match", "16"),
            ("--draft-lookup-branch", "root"),
            ("--draft-lookup-branch-min", "8"),
            ("--draft-full-rows", "22"),
            ("--draft-share-scratch", "1"),
        ] {
            assert_eq!(o.set_draft_option(f, v), Ok(true), "{f}");
        }
        assert_eq!(o.set_draft_option("--draft-k", "7"), Ok(false));
        for (f, v) in [
            ("--draft-gate", "1"),
            ("--draft-gate-cut", "0"),
            ("--draft-lookup", "31"),
            ("--draft-lookup-match", "1"),
            ("--draft-lookup-branch", "leaf"),
            ("--draft-full-rows", "0"),
            ("--draft-share-scratch", "yes"),
            ("--draft-block", "33"),
        ] {
            assert!(o.set_draft_option(f, v).is_err(), "{f} {v}");
        }
        // a hybrid model on one stream takes everything
        let mut all = StepOpts::default();
        o.apply_draft_options(&mut all, true, true);
        assert_eq!(all.draft_gate, Some(0.05));
        assert_eq!(all.draft_lookup_branch, Some(crate::verified::LookupMode::LookRoot));
        assert_eq!((all.draft_full_rows, all.draft_share_scratch), (Some(22), Some(true)));
        // an attention-only model: the lookup rows without the gate and what needs it
        let mut plain = StepOpts::default();
        o.apply_draft_options(&mut plain, false, true);
        assert_eq!((plain.draft_lookup, plain.draft_lookup_match), (Some(16), Some(16)));
        assert_eq!((plain.draft_gate, plain.draft_gate_cut), (None, None));
        assert_eq!((plain.draft_lookup_branch, plain.draft_lookup_branch_min), (None, None));
        // lanes: none of the options (the batched steps keep the plain walk and block, and the
        // gate does not run in the verify form the lanes use)
        let mut lanes = StepOpts::default();
        assert!(!o.apply_draft_options(&mut lanes, true, false));
        assert_eq!((lanes.draft_full_rows, lanes.draft_share_scratch), (None, None));
        assert_eq!((lanes.draft_gate, lanes.draft_lookup, lanes.draft_lookup_branch), (None, None, None));
        assert!(o.apply_draft_options(&mut StepOpts::default(), true, true));
    }

    #[test]
    fn gdn_verify_names_round_trip() {
        for m in [GdnVerify::Checkpoint, GdnVerify::Replay, GdnVerify::Mme] {
            assert_eq!(GdnVerify::parse(m.name()), Some(m));
        }
        assert_eq!(GdnVerify::parse("fast"), None);
        assert_eq!(GdnVerify::default(), GdnVerify::Checkpoint);
    }

    #[test]
    fn direct_step_flags_accept_defaults_and_reject_every_synapse_only_option() {
        use crate::verified::LookupMode;
        assert!(StepOpts::default().check_direct_step_flags("Direct Qwen3").is_ok());

        // Explicit `--draft-lookup 0` opt-out stays accepted.
        let opt_out = StepOpts {
            draft_lookup: Some(0),
            ..Default::default()
        };
        assert!(opt_out.check_direct_step_flags("Direct Qwen3").is_ok());

        let cases: [(&str, fn(&mut StepOpts)); 22] = [
            ("--draft-block", |s| s.draft_block = Some(8)),
            ("--draft-gate", |s| s.draft_gate = Some(0.5)),
            ("--draft-gate-min", |s| s.draft_gate_min = Some(2)),
            ("--draft-gate-cut", |s| s.draft_gate_cut = Some(0.6)),
            ("--draft-gate-width", |s| s.draft_gate_width = Some(false)),
            ("--draft-gate-fresh", |s| s.draft_gate_fresh = Some(true)),
            ("--draft-full-rows", |s| s.draft_full_rows = Some(8)),
            ("--draft-share-scratch", |s| s.draft_share_scratch = Some(true)),
            ("--draft-lookup", |s| s.draft_lookup = Some(4)),
            ("--draft-lookup-match", |s| s.draft_lookup_match = Some(8)),
            ("--draft-lookup-branch", |s| s.draft_lookup_branch = Some(LookupMode::LookCut)),
            ("--draft-lookup-branch-min", |s| s.draft_lookup_branch_min = Some(8)),
            ("--draft-lookup-branch-rows", |s| s.draft_lookup_branch_rows = Some(4)),
            ("--draft-lookup-branch-low", |s| s.draft_lookup_branch_low = Some(4)),
            ("--draft-lookup-check", |s| s.draft_lookup_check = true),
            ("--gdn-verify", |s| {
                s.gdn_verify = GdnVerify::Mme;
                s.gdn_verify_asked = true;
            }),
            // Public Rust callers setting the enum directly without `gdn_verify_asked`:
            ("--gdn-verify", |s| {
                s.gdn_verify = GdnVerify::Mme;
                assert!(!s.gdn_verify_asked);
            }),
            ("--gdn-verify", |s| {
                s.gdn_verify = GdnVerify::Replay;
                assert!(!s.gdn_verify_asked);
            }),
            ("--gdn-verify", |s| {
                s.gdn_verify = GdnVerify::Checkpoint;
                s.gdn_verify_asked = true;
            }),
            ("--gdn-fast-rows", |s| s.gdn_fast_rows = Some(true)),
            ("--k0-pipeline", |s| s.k0_pipeline = false),
            ("--k0-hold", |s| s.k0_hold = 16),
        ];
        for (flag, mutate) in cases {
            let mut s = StepOpts::default();
            mutate(&mut s);
            let err = s.check_direct_step_flags("Direct Qwen3").unwrap_err();
            assert!(err.contains(flag), "missing {flag:?}: {err}");
        }

        // Mixed-server steering clear removes all 15 drafter steering options.
        let mut all_steering = StepOpts::default();
        for (_, mutate) in &cases[..15] {
            mutate(&mut all_steering);
        }
        assert!(all_steering.check_direct_step_flags("Direct Qwen3").is_err());
        all_steering.clear_server_draft_steering();
        assert!(all_steering.check_direct_step_flags("Direct Qwen3").is_ok());
    }
}
