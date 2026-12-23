//! One model and one workspace shared by all synchronous target steps.
//! A single lane advances consecutive real rows. With multiple lanes each
//! physical row is a different sequence with its own cursor.
use super::super::{
    super::decode::{COMPACT, SETUP},
    live::{reset, Part},
    proof, route_batches, route_bytes, widen,
};
use super::*;
use g2cf_exec::runtime::dag::MAX_SHARED_BYTES;

/// The runner's own headroom in the data arena.
const HEADROOM: u64 = 16 << 20;
// TODO(rusty-bends-overhaul): charge the data and shared arenas and the SDK's
// private regions exactly once. Compact routes live in the latter.
const SESSION: u64 = HEADROOM + MAX_SHARED_BYTES + SETUP + H6_BYTES + COMPACT;
use super::super::hbm_limit;
use crate::engine::direct_hbm::gib;
/// SDK private Compact MME route arena budget (`COMPACT_ROUTE_BYTES = 1 MiB`).
pub(super) const COMPACT_ROUTE_LIMIT: u64 = 1 << 20;
/// SDK private Compact MME run-table pool budget (`COMPACT_TABLE_PAGES = 128`).
pub(super) const COMPACT_TABLE_PAGE_LIMIT: usize = 128;
/// Maximum context capacity admitted for the first opt-in `T = 256` candidate
/// (`49,152 = 12 * 4096` covers 4K, 8K+reply=12K, 16K, 32K, and 32K+reply=36,864..49,152
/// while keeping every `qsa_dot` `Fp32Gemm` at `<= 3` tiles so command pages stay safely
/// inside the 16,384-page Compact MME shared pool).
// TODO(rusty-bends-overhaul): Prove command-page and completion-window fit before raising.
pub(super) const WIDE_256_MAX_CTX: u64 = 49_152;

/// Opt-in committed prompt-only width for single-lane Direct-SCAL Qwen4 batch mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum WidePrompt {
    #[default]
    Off,
    Rows128,
    Rows256,
}

impl WidePrompt {
    pub(super) const fn rows(self) -> Option<u64> {
        match self {
            Self::Off => None,
            Self::Rows128 => Some(128),
            Self::Rows256 => Some(256),
        }
    }

    pub(super) const fn flag(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::Rows128 => "--q4-prompt-128",
            Self::Rows256 => "--q4-prompt-256",
        }
    }
}

/// Upper bound on 4 KiB Compact MME run-table pages required by one panel across
/// one parity (64 runs per page; each layer has `2 * route_batches(t)` routed runs
/// plus 1 interleaved passthrough run, plus 1 trailing passthrough run per section).
// TODO(rusty-bends-overhaul): sum of per-section table pages across all loaded
// panels fits within SDK COMPACT_TABLE_PAGES (128) even without table sharing.
pub(super) fn compact_table_pages_per_parity(rows: u64, prompt_only: bool) -> usize {
    let sections: usize = if prompt_only {
        super::super::super::planner::prompt_sections(rows)
    } else if rows == 64 {
        2
    } else {
        1
    };
    let runs_per_layer = (2 * route_batches(rows) + 1) as usize;
    let step_l = 40usize.div_ceil(sections);
    let mut pages = 0usize;
    let mut l = 0usize;
    while l < 40 {
        let layers = (40 - l).min(step_l);
        let max_runs = layers * runs_per_layer + 1;
        pages += max_runs.div_ceil(64);
        l += layers;
    }
    pages
}

#[cfg(test)]
use super::super::super::planner::indexer_fits;

pub(super) struct Plans {
    pub steps: Vec<RowsPlan>,
    pub scratch: u64,
    pub ids: u64,
    pub bytes: u64,
    pub reset: u64,
}

impl Plans {
    // TODO(rusty-bends-overhaul): every parity and width owns the same
    // persistent regions. Only one DAG uses the shared workspace at a time.
    pub fn build(spec: &ModelSpec, lanes: u32, ctx: u64) -> std::result::Result<Self, String> {
        Self::build_with_wide_prompt(spec, lanes, ctx, WidePrompt::Off)
    }

    pub(super) fn build_with_wide_prompt(
        spec: &ModelSpec,
        lanes: u32,
        ctx: u64,
        wide_prompt: WidePrompt,
    ) -> std::result::Result<Self, String> {
        if let Some(wide_rows) = wide_prompt.rows() {
            let flag = wide_prompt.flag();
            if lanes != 1 {
                return Err(format!(
                    "{flag} only supports single-lane (lanes=1) Direct-SCAL Qwen4, got lanes={lanes}"
                ));
            }
            if wide_rows == 256 && ctx > WIDE_256_MAX_CTX {
                return Err(format!(
                    "{flag} currently supports max_ctx <= {WIDE_256_MAX_CTX} (8-32K candidate; got max_ctx={ctx}): \
                     multi-tile qsa_dot command pages are unproven above {WIDE_256_MAX_CTX}"
                ));
            }
        }
        let t = step_width_for_lanes(lanes)?;
        let base = if lanes == 1 {
            RowsPlan::build_replay_ctx(spec, 1, ctx)?
        } else {
            RowsPlan::build_batched_ctx(spec, t, ctx)?
        };
        let reset = if lanes == 1 { reset::BYTES } else { 0 };
        let mut plans = Plans {
            scratch: base.scratch_bytes,
            ids: line_bytes(t),
            steps: vec![base],
            bytes: 0,
            reset,
        };
        let layout = &plans.steps[0].layout;
        let model = layout.bytes();
        plans.bytes = size(model, plans.scratch, plans.ids, reset)?;
        let limit = hbm_limit()?;
        if plans.reserved() > limit {
            return Err(format!(
                "q4 direct batch (lanes={lanes}, width={t}, max_ctx={ctx}) needs {:.2} GiB including reserve, exceeds the card's {:.2} GiB budget",
                gib(plans.reserved()), gib(limit)));
        }
        if lanes == 1 {
            let banks = packed::catalog(&plans.steps[0]).map_err(|e| e.to_string())?;
            // Load only the chosen wide program pair alongside T1 and T8 for exact
            // prompt tails (omitting T64/T32 to preserve command pages for both
            // parities of the committed wide panel).
            let tiers: &[&[u64]] = match wide_prompt {
                WidePrompt::Off => &[&[8], &[64, 32]],
                WidePrompt::Rows128 | WidePrompt::Rows256 => &[&[8]],
            };
            widen(spec, ctx, &mut plans.steps, tiers, |steps| {
                Ok(total(steps_bytes(model, steps, reset)?)? <= limit)
            })
            .map_err(|e| e.to_string())?;
            plans.scratch = plans.steps.iter().map(|p| p.scratch_bytes).max().unwrap_or(0);
            plans.ids = plans.steps.iter().map(|p| line_bytes(p.rows)).max().unwrap_or(0);
            plans.bytes = size(model, plans.scratch, plans.ids, reset)?;
            if let Some(wide_rows) = wide_prompt.rows() {
                let flag = wide_prompt.flag();
                let p = RowsPlan::build_wide_prompt_ctx(spec, wide_rows, ctx)?;
                if p.layout != plans.steps[0].layout
                    || packed::catalog(&p).map_err(|e| e.to_string())? != banks
                {
                    return Err("incompatible Qwen4 Direct wide prompt and decode layouts".into());
                }
                let scratch = plans.scratch.max(p.scratch_bytes);
                let ids = plans.ids.max(line_bytes(p.rows));
                let bytes = size(model, scratch, ids, reset)?;
                let needed = total(bytes)?;
                if needed > limit {
                    return Err(format!(
                        "{flag} at max_ctx={ctx} needs {:.2} GiB including reserve, exceeds the card's {:.2} GiB budget",
                        gib(needed), gib(limit)
                    ));
                }
                let total_routes: u64 = plans
                    .steps
                    .iter()
                    .map(|s| route_bytes(s.rows))
                    .chain(std::iter::once(route_bytes(p.rows)))
                    .sum();
                if total_routes > COMPACT_ROUTE_LIMIT {
                    return Err(format!(
                        "{flag} route arena {total_routes} B exceeds 1 MiB SDK limit"
                    ));
                }
                let pages_per_parity: usize = plans
                    .steps
                    .iter()
                    .map(|s| compact_table_pages_per_parity(s.rows, s.prompt_only))
                    .chain(std::iter::once(compact_table_pages_per_parity(
                        p.rows,
                        p.prompt_only,
                    )))
                    .sum();
                if pages_per_parity * 2 > COMPACT_TABLE_PAGE_LIMIT {
                    return Err(format!(
                        "{flag} table pages ({pages_per_parity}/parity) exceed SDK 128-page limit"
                    ));
                }
                plans.steps.push(p);
                plans.scratch = scratch;
                plans.ids = ids;
                plans.bytes = bytes;
            }
        }
        Ok(plans)
    }

    /// Every byte the session takes: this data, the runner's headroom and the SDK's own pools.
    pub fn reserved(&self) -> u64 {
        self.bytes + SESSION
    }

    pub fn dag(&self) -> std::result::Result<DagConfig, String> {
        DagConfig {
            hbm_bytes: self.bytes + HEADROOM,
            shared_bytes: MAX_SHARED_BYTES,
        }
        .validate_compact()
        .map_err(|e| e.to_string())
    }

    pub fn libraries(&self, dir: &Path) -> Result<Vec<Library>> {
        self.steps.iter().map(|p| proof(p, dir, false)).collect()
    }
}

/// [`size`] of a model with `steps`: their largest workspace and token staging.
fn steps_bytes(model: u64, steps: &[RowsPlan], reset: u64) -> std::result::Result<u64, String> {
    let scratch = steps.iter().map(|p| p.scratch_bytes).max().unwrap_or(0);
    let ids = steps.iter().map(|p| line_bytes(p.rows)).max().unwrap_or(0);
    size(model, scratch, ids, reset)
}

// Compact route storage is provisioned in the SDK's private reserve.
fn size(model: u64, scratch: u64, ids: u64, reset: u64) -> std::result::Result<u64, String> {
    [model, scratch, ids, reset]
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .and_then(|v| v.checked_next_multiple_of(4096))
        .filter(|&v| v.checked_add(SESSION).is_some())
        .ok_or_else(|| "q4 batch HBM overflow".into())
}

fn total(bytes: u64) -> std::result::Result<u64, String> {
    bytes
        .checked_add(SESSION)
        .ok_or_else(|| "q4 batch reservation overflow".into())
}

pub(super) struct Panel {
    pub plan: RowsPlan,
    pub programs: [Vec<Part>; 2],
    _routes: ResidentBuffer,
    pub widths: rows::Rows,
}

impl Panel {
    pub fn build(
        s: &mut DagSession,
        lease: &Lease,
        buf: Buffers,
        plan: RowsPlan,
        lib: &Library,
    ) -> Result<Self> {
        let widths = rows::Rows::new(plan.rows.min(8) as u32)?;
        let auth = lib.authenticate(widths)?;
        let Pair {
            programs, storage, ..
        } = Pair::build(s, lease, buf, &plan, &auth, false)?;
        Ok(Self {
            plan,
            programs,
            _routes: storage,
            widths,
        })
    }
}

// TODO(rusty-bends-overhaul): a prompt tile contains no padding, and
// predictions after the prompt always use the one-row target.
#[cfg(test)]
pub(super) fn select(widths: impl Iterator<Item = u64>, remaining: usize) -> usize {
    widths
        .enumerate()
        .filter(|&(_, t)| t <= remaining as u64)
        .max_by_key(|&(_, t)| t)
        .map_or(0, |(i, _)| i)
}

/// Select the widest eligible panel for `remaining` unconsumed prompt tokens.
/// Committed `prompt_only` panels (e.g. `T = 128` or `T = 256`) are only eligible
/// while `allow_prompt_only` is true (`pos == replay_first`, zero pending replay rows).
// TODO(rusty-bends-overhaul): a committed prompt-only panel never runs after an
// uncommitted replay step, and decode (`remaining == 0`) always picks panel 0 (`T = 1`).
pub(super) fn select_panel(
    panels: &[(u64, bool)],
    remaining: usize,
    allow_prompt_only: bool,
) -> usize {
    panels
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, (t, prompt_only))| {
            t <= remaining as u64 && (!prompt_only || allow_prompt_only)
        })
        .max_by_key(|&(_, (t, _))| t)
        .map_or(0, |(i, _)| i)
}

/// Pure single-lane cursor/replay-gate state machine checked by host tests and
/// used by `Q4BatchLaneServer::run_step` to hand off cleanly from committed
/// wide prompt panels (`T = 128` / `T = 256`, `gdn_f32v`) to replay panels (`T <= 64`, `gdn_f32r`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ReplayGateStep {
    pub cursor: usize,
    pub a_in: usize,
    pub sp_rp_first: usize,
    pub gdn_replayed_rows: usize,
    pub next_pos: usize,
    pub next_previous_slot: usize,
    pub next_replay_first: usize,
}

// TODO(rusty-bends-overhaul): committed prompt panels advance `replay_first` to
// `pos + t` with `previous_slot = 0` so the first replay step sees `cursor == sp_rp_first`
// (`NR = 0`) and reads committed slot 0 of `S_in`, `cs_in`, `ps_in`.
pub(super) fn check_and_step_replay_gate(
    pos: usize,
    previous_slot: usize,
    replay_first: usize,
    prompt_len: usize,
    advance: usize,
    prompt_only: bool,
) -> std::result::Result<ReplayGateStep, String> {
    if advance == 0 {
        return Err("zero advance width".into());
    }
    if prompt_only {
        if pos != replay_first {
            return Err(format!(
                "committed wide prompt panel cannot run after replay (pos={pos}, replay_first={replay_first})"
            ));
        }
        if previous_slot != 0 {
            return Err(format!(
                "committed wide prompt panel requires slot 0, got {previous_slot}"
            ));
        }
        if pos.checked_add(advance).is_none_or(|end| end > prompt_len) {
            return Err(format!(
                "committed wide prompt panel overruns prompt (pos={pos}, advance={advance}, prompt_len={prompt_len})"
            ));
        }
        let next_pos = pos + advance;
        Ok(ReplayGateStep {
            cursor: pos,
            a_in: 0,
            sp_rp_first: replay_first,
            gdn_replayed_rows: 0,
            next_pos,
            next_previous_slot: 0,
            next_replay_first: next_pos,
        })
    } else {
        if pos < replay_first {
            return Err(format!(
                "replay cursor {pos} precedes committed boundary {replay_first}"
            ));
        }
        if pos == replay_first && previous_slot != 0 {
            return Err(format!(
                "first replay step at committed boundary {replay_first} must read slot 0, got {previous_slot}"
            ));
        }
        let gdn_replayed_rows = if pos == replay_first {
            0
        } else {
            previous_slot + 1
        };
        Ok(ReplayGateStep {
            cursor: pos,
            a_in: previous_slot,
            sp_rp_first: replay_first,
            gdn_replayed_rows,
            next_pos: pos + advance,
            next_previous_slot: advance - 1,
            next_replay_first: replay_first,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_lanes_only_bind_the_lists_used_by_the_publisher() {
        use super::super::super::{route_batches, LAYERS};
        use g2cf_exec::arena::{Arena, CACHE_LINE};
        let spec = crate::engine::qwen4::tests::spec_35b();
        for (lanes, lists) in [(32, 4), (64, 5)] {
            let plans = Plans::build(&spec, lanes, KV_CHUNK).unwrap();
            assert_eq!(plans.steps.len(), 1);
            let p = &plans.steps[0];
            assert_eq!(p.rows, u64::from(lanes));
            assert_eq!(route_batches(p.rows), lists);
            assert!(p.scratch_bytes < 2 << 30 && plans.reserved() <= hbm_limit().unwrap());
            let (report, total) = ledger(&plans);
            assert!(report.matches_plan(total) && report.unclassified().is_empty());
            assert_eq!(total, plans.reserved());
            let mut arena = Arena::hbm(0x1001_6000_0000_0000, hbm_limit().unwrap()).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let b = p.bind(model, scratch).unwrap();
            let mut ranges = Vec::new();
            for layer in 0..LAYERS {
                let mut plane = |field: &str, bytes| {
                    let key = format!("L{layer}_mw_{field}");
                    let span = b.tensor(&key, false).unwrap();
                    assert_eq!(b.tensor(&key, true).unwrap(), span);
                    assert!(span.overlaps(scratch) && !span.overlaps(model));
                    assert_eq!(span.bytes(), bytes);
                    assert!(span.address().is_multiple_of(CACHE_LINE));
                    ranges.push((span.address(), span.address() + span.bytes()));
                };
                plane("pos", p.rows * 8 * 4);
                plane("scnt", lists * 64 * 4);
                for field in ["xg2", "yb2"] {
                    plane(field, lists * 64 * 8 * 2048 * 2);
                }
                for i in 0..lists {
                    plane(&format!("w{i}_GU"), 64 * 8 * 1024 * 2);
                    plane(&format!("w{i}_ACT"), 64 * 8 * 512 * 2);
                }
                for field in ["GU", "ACT"] {
                    let name = format!("L{layer}_mw_w{lists}_{field}");
                    assert!(b.tensor(&name, false).is_err());
                }
            }
            ranges.sort_unstable();
            assert!(ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0));
        }
    }

    #[test]
    #[ignore = "authenticates all real kernel files and both batched parities"]
    fn grouped_lanes_lower_with_the_release_images_and_checked_route_storage() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let dir = std::env::var("GAUDIUM_KERNELS").unwrap();
        for lanes in [32, 64] {
            let plans = Plans::build(&spec, lanes, KV_CHUNK).unwrap();
            assert_eq!(plans.libraries(Path::new(&dir)).unwrap().len(), 1);
        }
        assert!(Plans::build(&spec, 64, 4 * KV_CHUNK).is_err());
    }

    #[test]
    fn prompt_width_leaves_space_for_an_indexer_signal() {
        use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};
        let base = 0x1001_6000_0000_0000;
        for rows in [1, 8, 32, 64] {
            for chunks in 1..=256 {
                let ctx = chunks * 4096;
                let m = (4 * rows) as u32;
                let n = (ctx / 4) as u32;
                let product = Fp32Gemm::new(
                    m,
                    128,
                    n,
                    BLayout::Nk,
                    Bf16Matrix::new(base, u64::from(m) * 256, 128),
                    Bf16Matrix::new(base + (1 << 24), u64::from(n) * 256, 128),
                    Fp32Matrix::new(base + (1 << 28), u64::from(m) * u64::from(n) * 4, n),
                )
                .unwrap();
                assert_eq!(indexer_fits(rows, ctx), product.tile_count() + 1 < 128);
            }
        }
        assert!(indexer_fits(64, 507_904));
        assert!(!indexer_fits(64, 512_000));
        assert!(indexer_fits(32, 1_032_192));
        assert!(!indexer_fits(32, 1_036_288));
        assert!(indexer_fits(8, 1_048_576));
        assert!(!indexer_fits(u64::MAX, u64::MAX));
    }

    #[test]
    fn prompt_tiles_end_at_exact_cursor_without_padding() {
        for widths in [&[1][..], &[1, 8], &[1, 8, 32], &[1, 8, 64]] {
            for len in 1..=257 {
                let mut left = len;
                while left > 0 {
                    let i = select(widths.iter().copied(), left);
                    let t = widths[i] as usize;
                    assert!((1..=left).contains(&t));
                    assert!(widths.iter().all(|&w| w as usize > left || w as usize <= t));
                    left -= t;
                }
                assert_eq!(select(widths.iter().copied(), 0), 0);
            }
        }
    }

    #[test]
    fn batch_bounds_account_for_reset_and_rounding() {
        assert_eq!(size(1, 1, 1, reset::BYTES).unwrap(), reset::BYTES + 4096);
        assert!(size(u64::MAX, 1, 1, 0).is_err());
        assert!(size(u64::MAX - 4096, 1, 1, 0).is_err());
        for lanes in 1..=64u32 {
            let expected = match lanes {
                1 => 1,
                2 => 2,
                3..=4 => 4,
                5..=8 => 8,
                9..=16 => 16,
                17..=32 => 32,
                33..=64 => 64,
                _ => unreachable!(),
            };
            assert_eq!(step_width_for_lanes(lanes).unwrap(), expected, "lanes={lanes}");
        }
        assert!(step_width_for_lanes(0).is_err());
        assert!(step_width_for_lanes(65).is_err());
        assert!(step_width_for_lanes(128).is_err());
    }

    #[test]
    fn native_context_fits_the_striped_replay_panel() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let plans = Plans::build(&spec, 1, 1_048_576).unwrap();
        assert_eq!(plans.steps.iter().map(|p| p.rows).collect::<Vec<_>>(), [1, 8, 64]);
        assert!(plans.reserved() <= hbm_limit().unwrap());
        let (report, total) = ledger(&plans);
        assert!(report.matches_plan(total));
        assert!(report.unclassified().is_empty());
        for p in &plans.steps {
            assert_eq!(p.layout.gather_offset, p.layout.bytes());
            assert_eq!(p.striped_indexer, p.rows == 64);
            if !p.striped_indexer {
                assert!(p.scratch_bytes >= p.gather_bytes);
            }
            let mut arena = g2cf_exec::arena::Arena::hbm(0x1001_6000_0000_0000, hbm_limit().unwrap()).unwrap();
            let model = arena.persistent(p.layout.bytes(), CACHE_LINE).unwrap();
            let scratch = arena.persistent(p.scratch_bytes, CACHE_LINE).unwrap();
            let b = p.bind(model, scratch).unwrap();
            let mut spans = Vec::new();
            for layer in (3..40).step_by(4) {
                for suffix in ["kg", "vg"] {
                    let name = format!("L{layer}_{suffix}");
                    let plane = b.tensor(&name, false).unwrap();
                    assert_eq!(plane, b.tensor(&name, true).unwrap());
                    assert!(plane.overlaps(scratch) && !plane.overlaps(model));
                    // Striped steps may reuse a plane only in a later drained section.
                    let section = p.drained_sections().map_or(0, |n| layer / 40usize.div_ceil(n));
                    assert!(spans.iter().all(|&(part, s)| section != part || !plane.overlaps(s)));
                    spans.push((section, plane));
                }
            }
            assert_eq!(spans.iter().map(|(_, s)| s.bytes()).sum::<u64>(), p.gather_bytes);
        }
    }

    #[test]
    fn wide_prompt_rejects_multiple_lanes() {
        let args = ["--q4-prompt-128", "--lanes", "2"].map(str::to_owned);
        assert!(run_cli(&args).unwrap_err().contains("--lanes 1"));
        let args256 = ["--q4-prompt-256", "--lanes", "2"].map(str::to_owned);
        assert!(run_cli(&args256).unwrap_err().contains("--lanes 1"));
        let both = ["--q4-prompt-128", "--q4-prompt-256", "--lanes", "1"].map(str::to_owned);
        assert!(run_cli(&both).unwrap_err().contains("cannot combine"));
        let over_ctx = ["--q4-prompt-256", "--lanes", "1", "--max-ctx", "65536"].map(str::to_owned);
        assert!(run_cli(&over_ctx).unwrap_err().contains("49152"));
        let spec = crate::engine::qwen4::tests::spec_35b();
        for lanes in [2u32, 4, 8, 32, 64] {
            assert!(Plans::build_with_wide_prompt(&spec, lanes, 4096, WidePrompt::Rows128).is_err());
            assert!(Plans::build_with_wide_prompt(&spec, lanes, 4096, WidePrompt::Rows256).is_err());
        }
    }

    #[test]
    fn wide_prompt_256_plans_fit_8k_to_32k_and_fail_closed_above_cap() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        for ctx in [4096u64, 8192, 12_288, 16_384, 32_768, 36_864, 49_152] {
            let plans = Plans::build_with_wide_prompt(&spec, 1, ctx, WidePrompt::Rows256).unwrap();
            assert_eq!(
                plans
                    .steps
                    .iter()
                    .map(|s| (s.rows, s.prompt_only))
                    .collect::<Vec<_>>(),
                vec![(1, false), (8, false), (256, true)]
            );
            assert!(plans.reserved() <= hbm_limit().unwrap(), "ctx={ctx}");
            let total_routes: u64 = plans.steps.iter().map(|s| route_bytes(s.rows)).sum();
            assert_eq!(total_routes, 512 << 10);
            assert!(total_routes <= COMPACT_ROUTE_LIMIT);
            let pages_per_parity: usize = plans
                .steps
                .iter()
                .map(|s| compact_table_pages_per_parity(s.rows, s.prompt_only))
                .sum();
            assert_eq!(pages_per_parity, 14);
            assert!(pages_per_parity * 2 <= COMPACT_TABLE_PAGE_LIMIT);
            let (report, total) = ledger(&plans);
            assert!(report.matches_plan(total));
            assert!(report.unclassified().is_empty());
        }
        // Contexts above the proven 8-32K candidate cap fail closed instead of silently falling back.
        for bad_ctx in [53_248u64, 65_536, 135_168, 266_240, 1_048_576] {
            assert!(
                Plans::build_with_wide_prompt(&spec, 1, bad_ctx, WidePrompt::Rows256).is_err(),
                "expected fail-closed at ctx={bad_ctx}"
            );
        }
    }

    #[test]
    fn committed_wide_prompt_256_to_replay_handoff_preserves_exact_cursor_and_gate() {
        for panels in [
            &[(1u64, false), (8, false), (256, true)][..],
            &[(1u64, false), (256, true)][..],
        ] {
            for len in [
                1usize, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 255, 256, 257, 263, 264, 265, 511,
                512, 513, 1723, 8192, 8195, 32_768, 32_769,
            ] {
                let mut pos = 0usize;
                let mut prev_slot = 0usize;
                let mut replay_first = 0usize;
                let mut saw_replay = false;
                let mut wide_steps = 0usize;
                while pos < len {
                    let remaining = len - pos;
                    let allow_wide = pos == replay_first && prev_slot == 0;
                    let idx = select_panel(panels, remaining, allow_wide);
                    let (w, prompt_only) = panels[idx];
                    let step = check_and_step_replay_gate(
                        pos,
                        prev_slot,
                        replay_first,
                        len,
                        w as usize,
                        prompt_only,
                    )
                    .unwrap();
                    if prompt_only {
                        assert!(!saw_replay, "len={len}: prompt_only ran after replay");
                        assert_eq!(w, 256);
                        assert_eq!(step.gdn_replayed_rows, 0);
                        assert_eq!(step.next_previous_slot, 0);
                        assert_eq!(step.next_replay_first, pos + 256);
                        wide_steps += 1;
                    } else {
                        if !saw_replay {
                            assert_eq!(step.cursor, step.sp_rp_first);
                            assert_eq!(step.a_in, 0);
                            assert_eq!(step.gdn_replayed_rows, 0);
                        } else {
                            assert!(step.cursor > step.sp_rp_first);
                            assert_eq!(step.gdn_replayed_rows, prev_slot + 1);
                        }
                        saw_replay = true;
                    }
                    pos = step.next_pos;
                    prev_slot = step.next_previous_slot;
                    replay_first = step.next_replay_first;
                }
                assert_eq!(pos, len);
                assert_eq!(wide_steps, len / 256);
                assert_eq!(replay_first, (len / 256) * 256);

                for d in 0..4 {
                    let idx = select_panel(panels, 0, pos == replay_first && prev_slot == 0);
                    assert_eq!(idx, 0);
                    let (w, prompt_only) = panels[idx];
                    assert!(!prompt_only);
                    let step = check_and_step_replay_gate(
                        pos,
                        prev_slot,
                        replay_first,
                        len,
                        w as usize,
                        prompt_only,
                    )
                    .unwrap();
                    if d == 0 && len % 256 == 0 {
                        assert_eq!(step.cursor, len);
                        assert_eq!(step.sp_rp_first, len);
                        assert_eq!(step.a_in, 0);
                        assert_eq!(step.gdn_replayed_rows, 0);
                    } else {
                        assert!(step.cursor > step.sp_rp_first);
                        assert_eq!(step.gdn_replayed_rows, prev_slot + 1);
                    }
                    pos = step.next_pos;
                    prev_slot = step.next_previous_slot;
                    replay_first = step.next_replay_first;
                }
            }
        }
        assert!(check_and_step_replay_gate(264, 7, 256, 1024, 256, true).is_err());
        assert!(check_and_step_replay_gate(256, 1, 256, 1024, 256, true).is_err());
        assert!(check_and_step_replay_gate(0, 0, 0, 255, 256, true).is_err());
    }

    #[test]
    fn wide_prompt_plans_fit_hbm_route_and_table_budgets_through_256k() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        // Default off matches [1, 8, 64] with no prompt_only panels.
        let def = Plans::build(&spec, 1, 32768).unwrap();
        assert_eq!(
            def.steps
                .iter()
                .map(|s| (s.rows, s.prompt_only))
                .collect::<Vec<_>>(),
            vec![(1, false), (8, false), (64, false)]
        );
        for ctx in [4096u64, 135_168, 266_240] {
            let plans = Plans::build_with_wide_prompt(&spec, 1, ctx, WidePrompt::Rows128).unwrap();
            assert_eq!(
                plans
                    .steps
                    .iter()
                    .map(|s| (s.rows, s.prompt_only))
                    .collect::<Vec<_>>(),
                vec![(1, false), (8, false), (128, true)]
            );
            assert!(plans.reserved() <= hbm_limit().unwrap(), "ctx={ctx}");
            let total_routes: u64 = plans.steps.iter().map(|s| route_bytes(s.rows)).sum();
            assert_eq!(total_routes, 512 << 10);
            assert!(total_routes <= COMPACT_ROUTE_LIMIT);
            let pages_per_parity: usize = plans
                .steps
                .iter()
                .map(|s| compact_table_pages_per_parity(s.rows, s.prompt_only))
                .sum();
            assert_eq!(pages_per_parity, 12);
            assert!(pages_per_parity * 2 <= COMPACT_TABLE_PAGE_LIMIT);
            let (report, total) = ledger(&plans);
            assert!(report.matches_plan(total));
            assert!(report.unclassified().is_empty());
        }
        // The card's own budget holds the 128-row prompt panel at 1M (it did not fit 93 GiB).
        let p = Plans::build_with_wide_prompt(&spec, 1, 1_048_576, WidePrompt::Rows128).unwrap();
        assert_eq!(p.steps.last().map(|s| (s.rows, s.prompt_only)), Some((128, true)));
        assert!(p.reserved() <= hbm_limit().unwrap() && p.reserved() > 93 << 30);
    }

    #[test]
    fn committed_wide_prompt_to_replay_handoff_preserves_exact_cursor_and_gate() {
        let panels = [(1u64, false), (8, false), (128, true)];
        for len in [
            1usize, 2, 7, 8, 9, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 384, 512,
            513, 8192, 8195,
        ] {
            let mut pos = 0usize;
            let mut prev_slot = 0usize;
            let mut replay_first = 0usize;
            let mut saw_replay = false;
            let mut wide_steps = 0usize;
            // Prefill until pos == len.
            while pos < len {
                let remaining = len - pos;
                let allow_wide = pos == replay_first && prev_slot == 0;
                let idx = select_panel(&panels, remaining, allow_wide);
                let (w, prompt_only) = panels[idx];
                let step = check_and_step_replay_gate(
                    pos,
                    prev_slot,
                    replay_first,
                    len,
                    w as usize,
                    prompt_only,
                )
                .unwrap();
                if prompt_only {
                    assert!(!saw_replay, "len={len}: prompt_only ran after replay");
                    assert_eq!(step.gdn_replayed_rows, 0);
                    assert_eq!(step.next_previous_slot, 0);
                    assert_eq!(step.next_replay_first, pos + 128);
                    wide_steps += 1;
                } else {
                    if !saw_replay {
                        // First replay step after committed wide prompt skips replay (NR = 0).
                        assert_eq!(step.cursor, step.sp_rp_first);
                        assert_eq!(step.a_in, 0);
                        assert_eq!(step.gdn_replayed_rows, 0);
                    } else {
                        assert!(step.cursor > step.sp_rp_first);
                        assert_eq!(step.gdn_replayed_rows, prev_slot + 1);
                    }
                    saw_replay = true;
                }
                pos = step.next_pos;
                prev_slot = step.next_previous_slot;
                replay_first = step.next_replay_first;
            }
            assert_eq!(pos, len);
            assert_eq!(wide_steps, len / 128);
            assert_eq!(replay_first, (len / 128) * 128);

            // Simulate 4 T=1 decode steps after prefill (critical when len % 128 == 0!).
            for d in 0..4 {
                let idx = select_panel(&panels, 0, pos == replay_first && prev_slot == 0);
                assert_eq!(idx, 0);
                let (w, prompt_only) = panels[idx];
                assert!(!prompt_only);
                let step = check_and_step_replay_gate(
                    pos,
                    prev_slot,
                    replay_first,
                    len,
                    w as usize,
                    prompt_only,
                )
                .unwrap();
                if d == 0 && len % 128 == 0 {
                    // Exact multiple of 128: first decode step is the first replay step -> NR = 0!
                    assert_eq!(step.cursor, len);
                    assert_eq!(step.sp_rp_first, len);
                    assert_eq!(step.a_in, 0);
                    assert_eq!(step.gdn_replayed_rows, 0);
                } else {
                    assert!(step.cursor > step.sp_rp_first);
                    assert_eq!(step.gdn_replayed_rows, prev_slot + 1);
                }
                pos = step.next_pos;
                prev_slot = step.next_previous_slot;
                replay_first = step.next_replay_first;
            }
        }

        // Negative fail-closed cases on check_and_step_replay_gate:
        assert!(check_and_step_replay_gate(192, 63, 128, 512, 128, true).is_err());
        assert!(check_and_step_replay_gate(128, 1, 128, 512, 128, true).is_err());
        assert!(check_and_step_replay_gate(0, 0, 0, 127, 128, true).is_err());
        assert!(check_and_step_replay_gate(64, 0, 128, 512, 1, false).is_err());
        assert!(check_and_step_replay_gate(128, 7, 128, 512, 1, false).is_err());
        assert!(check_and_step_replay_gate(0, 0, 0, 128, 0, false).is_err());
    }

    #[test]
    fn sixteen_lane_geometry_fits_32k_with_exact_ledger_and_refuses_over_budget() {
        let mut spec = crate::engine::qwen4::tests::spec_35b();
        spec.moe_routed = true;
        // All tail lane counts 9..=15 share the exact width-16 plan and ledger with 16 lanes.
        let p16 = Plans::build(&spec, 16, 32_768).unwrap();
        assert_eq!(p16.steps.len(), 1);
        assert_eq!(p16.steps[0].rows, 16);
        assert_eq!(p16.steps[0].max_ctx, 32_768);
        assert_eq!(p16.reset, 0);
        assert!(p16.reserved() <= hbm_limit().unwrap(), "reserved {} > {}", p16.reserved(), hbm_limit().unwrap());
        let (rep16, tot16) = plan_report_batch(&spec, 16, 32_768).unwrap();
        assert_eq!(tot16, p16.reserved());
        assert_eq!(serving_bytes_batch(&spec, 16, 32_768).unwrap(), p16.reserved());
        assert!(rep16.matches_plan(tot16));
        assert!(rep16.unclassified().is_empty());
        assert_eq!(rep16.totals().iter().sum::<u64>(), tot16);
        for tail in [9u32, 10, 12, 15] {
            let pt = Plans::build(&spec, tail, 32_768).unwrap();
            assert_eq!(pt.steps[0].rows, 16);
            assert_eq!(pt.bytes, p16.bytes);
            assert_eq!(pt.reserved(), p16.reserved());
            let (rt, tt) = plan_report_batch(&spec, tail, 32_768).unwrap();
            assert_eq!(tt, tot16);
            assert_eq!(rt.totals(), rep16.totals());
        }
        // 4K also fits and uses strictly less HBM than 32K; 17 lanes (width 32) still fits 4K.
        let p4k = Plans::build(&spec, 16, 4_096).unwrap();
        assert_eq!(p4k.steps[0].rows, 16);
        assert!(p4k.bytes < p16.bytes);
        let (rep4k, tot4k) = plan_report_batch(&spec, 16, 4_096).unwrap();
        assert!(rep4k.matches_plan(tot4k));
        assert!(rep4k.unclassified().is_empty());
        let p32_4k = Plans::build(&spec, 17, 4_096).unwrap();
        assert_eq!(p32_4k.steps[0].rows, 32);
        assert!(p4k.bytes < p32_4k.bytes);
        let (rep32, tot32) = plan_report_batch(&spec, 17, 4_096).unwrap();
        assert!(rep32.matches_plan(tot32));
        assert!(rep32.unclassified().is_empty());
        for (tag, p) in [("T16 4K", &p4k), ("T16 32K", &p16), ("T32 4K", &p32_4k)] {
            let l = &p.steps[0].layout;
            eprintln!(
                "q4-batch {tag}: weights={} kv={} rec={} step_io={} scratch={} ids={} plan={} ({:.2} GiB) reserved={} ({:.2} GiB)",
                l.weights,
                l.kv,
                l.recurrent,
                l.step_io,
                p.scratch,
                p.ids,
                p.bytes,
                p.bytes as f64 / (1u64 << 30) as f64,
                p.reserved(),
                p.reserved() as f64 / (1u64 << 30) as f64,
            );
        }
        // 17 lanes still rounds to 32 and must refuse 32K (> 93 GiB).
        assert!(Plans::build(&spec, 17, 32_768).is_err());
        // Over-budget context at 16 lanes (e.g. 128K) must be explicitly refused.
        assert!(Plans::build(&spec, 16, 131_072).is_err());
        // Invalid contexts and lane counts must be explicitly refused.
        assert!(Plans::build(&spec, 16, 4095).is_err());
        assert!(Plans::build(&spec, 0, 4096).is_err());
        assert!(Plans::build(&spec, 65, 4096).is_err());
    }
}
