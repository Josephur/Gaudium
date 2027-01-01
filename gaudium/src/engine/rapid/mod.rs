//! The Rapid runner of the NemoChonk models: a resident load that replays candidate programs.
//!
//! The private Rapid binary uses the engine's normal Direct worker per rank.
mod group;
mod live;
mod live_wire;
mod rank;
use super::super::placement::{arena_budget, check_chain_scratch, plan_direct, CardStagePlan};
use crate::engine::nemochonk::cards::prefill_cache::PrefillOptions;
use crate::engine::nemochonk::cards::stage_loader::MeasuredLoad;
use crate::engine::nemochonk::runtime::engine::{arena_tile_rows, resolve_prefill_tile_policy};
use crate::engine::nemochonk::runtime::scheduler::SchedulerConfig;
use crate::engine::nemochonk::spec::StatePlanOpts;
pub(super) use rank::{install, opened, picked, scored, worker};
mod plan;
mod program;
mod replay;
use crate::engine::direct_schedule::priority;

use super::*;
use plan::{Trial, MAX_ROWS, STEP_ROWS};
pub(crate) use program::issue;
pub(in crate::engine::nemochonk::cards) use program::{
    active_kernel_pin, has_active_replacements, note_reused_kernels,
};
pub(super) use program::{
    bound_kernel, note_retained_kernels, pinned_kernel, record_kernels,
};
use program::{hex, Pool};
use std::cell::RefCell;
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) fn read_limit(path: &Path, max: usize) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(max as u64 + 1).read_to_end(&mut bytes))
        .map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() > max {
        return Err(format!("{} must contain 1..{max} bytes", path.display()));
    }
    Ok(bytes)
}

pub(super) fn text(path: &Path, max: usize) -> Result<String, String> {
    String::from_utf8(read_limit(path, max)?).map_err(|e| format!("{}: {e}", path.display()))
}

pub(super) const MAX_BASELINE: usize = 4096;

/// Extra scratch to try, in MiB, until programs with chained experts fit.
const CHAIN_MIB: [u64; 5] = [512, 1024, 1536, 2048, 3072];

/// A file a round may leave out. Anything but its absence must read well.
fn optional(path: &Path, max: usize) -> Result<Option<String>, String> {
    match path.symlink_metadata() {
        Ok(_) => text(path, max).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("read {}: {e}", path.display())),
    }
}

pub(super) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

/// How the engine cuts prompts into tiles on this load, from its own resolvers.
pub(super) fn tile_rule(
    spec: &NemoChonkSpec,
    cards: usize,
    context: u64,
) -> Result<SchedulerConfig, String> {
    let policy = resolve_prefill_tile_policy()?;
    let options = PrefillOptions::from_env()?;
    let rows = arena_tile_rows(policy, spec, cards, context, 1, options)?;
    Ok(SchedulerConfig::for_cluster(1, context, rows, cards)
        .with_adaptive_tile(policy.is_auto())
        .with_tiles(options.tiles))
}

/// Whether programs with chained experts fit a stage. The engine plans for them only when its own
/// setting chains.
// TODO(proof #1217): no program with chained experts runs in a stage without the scratch the engine requires for it.
fn chain_room(spec: &NemoChonkSpec, a: &StageArenaPlan) -> Result<(), String> {
    if prefill_chain_from_env(a.formats.v2_experts)? {
        return Ok(());
    }
    check_v2_overlap(false).map_err(|_| "overlapped expert chunks exclude chaining")?;
    check_chain_scratch(spec, a)
}

/// One round as read from its slot: what it measures and against which control.
struct Batch {
    control: Trial,
    trials: Vec<Trial>,
    samples: usize,
    plan: String,
    baseline: Option<String>,
    /// The engine settings its captured orders were made with.
    capture: Option<String>,
}

pub(super) struct Session {
    pub(super) root: PathBuf,
    pub(super) cards: usize,
    pub(super) rounds: usize,
    pub(super) samples: usize,
    pub(super) wait: u64,
    pub(super) reserve: Option<u64>,
    pub(super) context: u64,
    pub(super) kv: KvCacheFormat,
    pub(super) deadline: u64,
    pub(super) tokens: Vec<i32>,
    pool: Pool,
    pub(super) references: group::References,
    pub(super) queue: PathBuf,
    pub(super) tiles: SchedulerConfig,
    /// Why this load cannot chain experts, once its arenas are planned.
    pub(super) chain: Result<(), String>,
    /// The settings line of the loaded engine, empty before.
    pub(super) settings: String,
}

impl Session {
    pub(super) fn read(
        dir: &Path,
        prompt: &Path,
        model: &Path,
        spec: &NemoChonkSpec,
    ) -> Result<Self, String> {
        let args = text(&dir.join("session"), 256)?;
        let fields: Vec<_> = args.split_whitespace().collect();
        let ["rapid2", rounds, samples, wait, reserve, context, kv, cards] = fields.as_slice()
        else {
            return Err("invalid session. Regenerate with tools/rapid plan".into());
        };
        let parse = |s: &str| {
            s.parse::<u64>()
                .map_err(|_| format!("invalid setting {s:?}"))
        };
        let kv = match *kv {
            "bf16" => KvCacheFormat::Bf16,
            "fp8" => KvCacheFormat::Fp8Group128F32Scale,
            _ => return Err("KV format must be bf16 or fp8".into()),
        };
        let cards = parse(cards)? as usize;
        let rounds = parse(rounds)? as usize;
        let samples = parse(samples)? as usize;
        let wait = parse(wait)?;
        let context = parse(context)?;
        let reserve = if *reserve == "auto" {
            None
        } else {
            Some(parse(reserve)?)
        };
        let live_mode = rounds == 0;
        let wait_max = if live_mode { 900 } else { 120 };
        if !(1..=group::MAX_CARDS).contains(&cards)
            || (!live_mode && !(1..=group::MAX_ROUNDS).contains(&rounds))
            || !(2..=20).contains(&samples)
            || (live_mode && wait == 0)
            || wait > wait_max
            || !(1024..=plan::MAX_CONTEXT as u64).contains(&context)
            || !context.is_multiple_of(1024)
        {
            return Err("invalid session bounds".into());
        }
        let tokenizer =
            crate::tokenizer::Tokenizer::from_model_dir(model).map_err(|e| e.to_string())?;
        let tokens = tokenizer.encode(&text(prompt, 16 << 20)?, false);
        if tokens.is_empty()
            || tokens
                .iter()
                .any(|&i| i < 0 || i as u64 >= spec.vocab_size as u64)
        {
            return Err("empty prompt or out-of-vocabulary token".into());
        }
        let bytes: Vec<_> = tokens.iter().flat_map(|i| i.to_le_bytes()).collect();
        println!(
            "RAPID\tinput\t{}\t{}\t{samples}\t{rounds}\t{context}",
            tokens.len(),
            hex(&g2cf_proto::crypto::sha384(&bytes))
        );
        Ok(Self {
            root: dir.into(),
            cards,
            rounds,
            samples,
            wait,
            reserve,
            context,
            kv,
            deadline: u64::MAX,
            tokens,
            pool: Pool::default(),
            references: group::References::default(),
            queue: PathBuf::new(),
            tiles: tile_rule(spec, cards, context)?,
            chain: Ok(()),
            settings: String::new(),
        })
    }

    // TODO(proof #1217): every selected token and replacement object belongs to the checked batch and fits the loaded context.
    fn read_batch(&mut self, i: usize) -> Result<Batch, String> {
        let dir = group::slot(&self.root, i);
        let pin = |raw: &str| hex(&g2cf_proto::crypto::sha384(raw.as_bytes()));
        let own = |e| format!("round {i} {e}");
        let raw = text(&dir.join("plan"), 262144)?;
        let base = optional(&dir.join("baseline"), MAX_BASELINE)?;
        let program = base.as_deref().map(group::baseline).transpose();
        let (control, trials) = group::batch(&raw, program.map_err(own)?, self.cards)?;
        let samples = match optional(&dir.join("samples"), 16)? {
            Some(raw) => plan::samples(&raw).map_err(own)?,
            None => self.samples,
        };
        control
            .check_input(self.tokens.len(), self.context)
            .map_err(own)?;
        for t in &trials {
            t.depth(self.cards)?;
            if let Some(hash) = &t.orders {
                self.pool.load_orders(&dir, hash)?;
            }
            for k in &t.kernels {
                self.pool.check(&dir, k)?;
            }
        }
        // A token replay reads the stream in the tiles the engine chooses for it.
        if base.is_none() && control.inherit.is_some() && control.replay.is_none() {
            let end = control.prefix + control.rows;
            let engine = self.tiles.rows_per_tile(end, control.prefix) as usize;
            group::check_width(&control, engine).map_err(own)?;
        }
        let batch = Batch {
            control,
            trials,
            samples,
            plan: pin(&raw),
            baseline: base.as_deref().map(pin),
            capture: optional(&dir.join("capture"), MAX_BASELINE)?,
        };
        self.admits(i, &batch)?;
        Ok(batch)
    }

    /// Whether the load can run a batch, as far as it is known by now.
    fn admits(&self, i: usize, batch: &Batch) -> Result<(), String> {
        let mut programs = std::iter::once(&batch.control).chain(&batch.trials);
        if let (Some(t), Err(e)) = (programs.find(|t| t.chain), &self.chain) {
            return Err(format!(
                "round {i} {} chains experts, which this load has no room for: {e}. Raise --reserve-mib or leave chain out",
                t.id
            ));
        }
        match &batch.capture {
            Some(old) if !self.settings.is_empty() => {
                group::check_capture(old, &self.settings).map_err(|e| format!("round {i} has {e}"))
            }
            _ => Ok(()),
        }
    }

    // TODO(proof #1217): a refused or expired queue grant cannot start another experiment.
    pub(super) fn gate_code(&self, event: &str) -> Result<i32, String> {
        let status = gaudium_base::process::Command::new(&self.queue)
            .arg(event)
            .status()
            .map_err(|e| format!("queue {event}: {e}"))?;
        Ok(status.code().unwrap_or(-1))
    }

    pub(super) fn gate(&self, event: &str) -> Result<(), String> {
        match self.gate_code(event)? {
            0 => Ok(()),
            code => Err(format!("queue {event} returned exit {code}. Draining")),
        }
    }

    pub(super) fn attempt<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        self.available()?;
        self.gate("begin")?;
        let result = f(self);
        let end = self.gate("end");
        match (result, end) {
            (Err(first), Err(last)) => Err(format!("{first}. {last}")),
            (Err(e), _) | (_, Err(e)) => Err(e),
            (Ok(value), Ok(())) => Ok(value),
        }
    }

    pub(super) fn available(&self) -> Result<(), String> {
        if crate::signals::term_requested()
            || now() >= self.deadline
            || self.root.join("STOP").exists()
        {
            return Err("stop requested or session budget exhausted. Draining the card".into());
        }
        Ok(())
    }

    /// End the session on an error, with no slot left that a later batch could take.
    fn refuse(&self, e: String) -> String {
        match group::close_free(&self.root, 1) {
            Ok(()) => e,
            Err(last) => format!("{e}. {last}"),
        }
    }
}

struct Replay<'a> {
    s: &'a mut Session,
    b: &'a mut replay::Cluster,
}

impl group::Rounds for Replay<'_> {
    type Batch = Batch;

    fn read(&mut self, n: usize) -> Result<Batch, String> {
        self.s.read_batch(n)
    }

    fn run(&mut self, n: usize, batch: &Batch) -> Result<bool, String> {
        replay::round(self.s, self.b, n, batch)
    }

    fn idle(&mut self, n: usize) -> Result<Option<&'static str>, String> {
        let s = &*self.s;
        if s.wait == 0 {
            return Ok(Some("done"));
        }
        s.available()?;
        self.b.barrier("wait")?;
        println!("RAPID\twaiting\t{n}\t{}", s.wait);
        let start = Instant::now();
        while !group::slot(&s.root, n).is_dir() {
            if s.root.join("DONE").exists() {
                return Ok(Some("finish"));
            }
            if start.elapsed().as_secs() >= s.wait {
                return Ok(Some("idle"));
            }
            s.available()?;
            s.gate("check")?;
            std::thread::sleep(Duration::from_millis(500));
        }
        Ok(None)
    }
}

thread_local! {
    pub(super) static HANDED: RefCell<Option<(String, u64)>> = const { RefCell::new(None) };
}

/// What the start of a worker group passes to every worker: the bundle and the session reserve.
// TODO(proof #1217): no worker of this binary is spawned without the bundle and reserve of one coordinator call.
pub(super) fn handed() -> Result<(String, u64), String> {
    HANDED
        .take()
        .ok_or_else(|| {
            "this build carries the Rapid runner (feature rapid-stage): only its coordinator starts stage workers. \
             Serve with a build without the feature"
                .into()
        })
}

/// Best effort: a closed log must not keep the cards from draining.
pub(super) fn event(line: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "RAPID\t{line}").and_then(|()| out.flush());
}

/// The transport banks a stage opens beside its arena, counted as the worker counts them.
fn border_banks(a: &StageArenaPlan) -> Result<u64, String> {
    let buffers = border_buffers_from_env()?;
    Ok(BorderBanksLayout::plan(a, buffers)?.map_or(0, |x| x.total_bytes))
}

// TODO(proof #1217): extra scratch belongs to the original per-card arena, after fixed state, border banks and the session reserve.
pub(super) fn stage_arena(
    spec: &NemoChonkSpec,
    placement: &PlacementPlan,
    original: &CardStagePlan,
    state: StatePlanOpts,
    reserve: Option<u64>,
    formats: &StageFormats,
) -> Result<(StageArenaPlan, [u64; 9]), String> {
    let stage = original;
    let plan = |stage: &CardStagePlan| {
        StageArenaPlan::plan_with_formats(
            spec,
            placement,
            stage,
            state,
            MAX_ROWS as u32,
            2,
            STEP_ROWS,
            formats,
        )
    };
    let base = plan(stage)?;
    if !base.formats.v2_experts || base.step_mem.is_some() || base.mtp.is_some() {
        return Err(
            "requires V2 experts on one lane with shared step scratch and no drafter".into(),
        );
    }
    let banks = border_banks(&base)?;
    let overhead = stage
        .session_reserve_bytes
        .checked_add(banks)
        .ok_or("border bank overflow")?;
    let used = base
        .total_hbm_bytes
        .checked_add(overhead)
        .ok_or("arena overflow")?;
    let spare = stage
        .usable_hbm_bytes
        .checked_sub(used)
        .ok_or_else(|| format!("rank {} arena exceeds usable HBM", stage.rank))?;
    let roomy = |extra: u64| {
        let mut stage = stage.clone();
        stage.scratch_bytes = base
            .scratch_bytes
            .checked_add(extra)
            .ok_or("scratch overflow")?;
        plan(&stage)
    };
    let own = |e| format!("rank {}: {e}", stage.rank);
    let mut extra = plan::extra_scratch(spare, reserve).map_err(own)?;
    let mut a = roomy(extra)?;
    if reserve.is_none() && chain_room(spec, &a).is_err() {
        // An engine that does not chain plans no scratch for it. Make chaining a candidate anyway.
        for mib in CHAIN_MIB {
            let Ok(more) = plan::extra_scratch(spare, Some(mib)) else {
                break;
            };
            let wider = roomy(more)?;
            if chain_room(spec, &wider).is_ok() {
                (extra, a) = (more, wider);
                break;
            }
        }
    }
    for g in &a.lane_state.gdp_blocks {
        plan::check_ring(g.slots, g.conv_total_bytes, g.conv_slot_bytes)?;
    }
    if a.total_hbm_bytes != base.total_hbm_bytes + extra
        || a.scratch_bytes != base.scratch_bytes + extra
        || a.formats != base.formats
        || a.state_bytes != base.state_bytes
        || a.weight_bytes != base.weight_bytes
        || border_banks(&a)? != banks
    {
        return Err("cannot reserve the requested scratch without changing the workload".into());
    }
    let sizes = [
        stage.usable_hbm_bytes,
        used,
        extra,
        spare - extra,
        a.weight_bytes,
        a.state_bytes,
        a.scratch_bytes,
        overhead,
        a.total_hbm_bytes,
    ];
    Ok((a, sizes))
}

/// The weight formats of a load, in the words of the settings line. The off-card check prints
/// them, so nobody has to open a card to learn what the engine chose.
// TODO(proof #1217): the off-card check and the loaded stage name the weight formats from this one list.
fn format_words(f: &StageFormats, vocab: u64) -> Vec<(&'static str, String)> {
    let on = |x: bool| u8::from(x).to_string();
    let mut all = vec![("fp8", on(f.fp8_mode)), ("full-fp8", on(f.full_fp8))];
    for (name, format) in f.parts(vocab) {
        let key = match name {
            "dense+shared" => "dense",
            "experts" | "recurrent" | "attention" | "latent" | "target-head" => name,
            _ => continue,
        };
        all.push((key, format));
    }
    all
}

// TODO(proof #1217): every rank agrees on the same complete block partition and meets its own budget before the first open.
pub(super) fn preflight(
    spec: &NemoChonkSpec,
    formats: &StageFormats,
    run: &Session,
    budgets: Vec<CardBudget>,
) -> Result<(Vec<u64>, Result<(), String>), String> {
    let state = spec
        .default_state_opts(run.context, 1)
        .with_cache_formats(Some(run.kv), None);
    let placement = plan_direct(
        spec,
        SpecPlacementOpts {
            state,
            max_step_rows: STEP_ROWS,
            tile_rows: MAX_ROWS as u32,
            prefix_slots: 0,
            include_vision: false,
            include_mtp: false,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
        None,
        0,
        formats,
        PrefillOptions::from_env()?.tiles,
    )?;
    let ranges: Vec<_> = placement
        .stages
        .iter()
        .map(|a| (a.block_start, a.block_end))
        .collect();
    group::coverage(run.cards, spec.blocks.len(), &ranges)?;
    println!("RAPID\tgroup\t{}\t{}", run.cards, spec.blocks.len());
    let words: Vec<_> = format_words(formats, spec.vocab_size)
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect();
    // On one card (`wide_tiles_measured`), the engine serves this exact non-MTP K=0 load from its
    // wide command area (`served=wide-tiles`). On four-card Flash, Rapid runs the K=0 trunk without
    // MTP (which the engine itself also runs in the 128 MiB common command area), while served
    // single-lane Flash with active built-in MTP and a full FP8 draft head uses the wide command
    // area (`served=flash-mtp-wide-tiles`); the report distinguishes both explicitly.
    // TODO(proof #1217): `served=wide-tiles` is emitted only when this exact non-MTP load would
    // itself be served from the wide command area; four-card Flash notes its MTP+FP8-head wide route separately.
    let one_card_wide = run.cards == 1
        && formats.wide_tiles_measured(
            run.kv == KvCacheFormat::Bf16,
            MeasuredLoad {
                max_ctx: run.context,
                checkpoints: false,
            },
        );
    let flash_mtp_wide = run.cards == 4
        && run.kv == KvCacheFormat::Bf16
        && run.context <= crate::engine::nemochonk::runtime::engine::NEMOCHONK_MAX_CTX
        && spec.mtp.is_some()
        && [state.indexer_format, state.mtp_indexer_format]
            == [crate::engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128; 2]
        && formats.flash_v2_hybrid_measured(spec, false);
    let served_tag = if one_card_wide {
        "\tserved=wide-tiles"
    } else if flash_mtp_wide {
        "\tserved=flash-mtp-wide-tiles"
    } else {
        ""
    };
    println!(
        "RAPID\tformats\t{}\tkv={}{served_tag}",
        words.join("\t"),
        run.kv.label(),
    );
    let mut expected = Vec::new();
    let mut chain = Ok(());
    for stage in &placement.stages {
        let (a, sizes) = stage_arena(
            spec,
            &placement,
            &arena_budget(stage, 0)?,
            state,
            run.reserve,
            formats,
        )?;
        println!(
            "RAPID\tbudget\t{}\t{}",
            stage.rank,
            sizes.map(|x| x.to_string()).join("\t")
        );
        expected.push(
            a.total_hbm_bytes
                .checked_add(border_banks(&a)?)
                .ok_or("border overflow")?,
        );
        chain = chain.and_then(|()| chain_room(spec, &a));
        eprintln!(
            "Rapid rank {} blocks {}..{} formats {:?}, KV {:?}, one lane, K=0",
            a.rank, a.block_start, a.block_end, a.formats, state.kv_format
        );
    }
    Ok((expected, chain))
}

// TODO(proof #1217): one card process receives precisely its assigned PCI device, block slice, step layout and border shape.
pub(super) fn check_worker(open: &WorkerOpenSpec, a: &StageArenaPlan) -> Result<(), String> {
    let pci = std::env::var("GAUDI_CARD_PCI").map_err(|_| "no worker PCI")?;
    if !(1..=group::MAX_CARDS).contains(&open.world_size)
        || open.rank >= open.world_size
        || open.pci.canonical() != pci
        || open.rank != a.rank
        || open.world_size != a.world_size
        || open.block_start != a.block_start
        || open.block_end != a.block_end
        || open.lanes != 1
        || open.max_ctx != a.max_ctx
        || open.tile_rows != a.border_rows
        || open.max_step_rows != STEP_ROWS
        || open.has_drafter
        || open.has_vision
        || open.border_token_bytes != a.border_token_bytes
        || open.has_embedding != (open.rank == 0)
        || open.has_final_head != (open.rank + 1 == open.world_size)
    {
        return Err(format!(
            "worker stage {} differs from the coordinator placement",
            open.rank
        ));
    }
    Ok(())
}

pub(super) fn check_kernels(dir: &Path) -> Result<(), String> {
    for (file, pin) in program::pins() {
        let raw = read_limit(&dir.join(file), 2 << 20)?;
        let image = Object::elf(&raw, ".text").map_err(|e| e.to_string())?;
        if g2cf_proto::crypto::sha384(image.text()) != pin {
            return Err(format!(
                "control pin mismatch for {file}. Rebuild the selected engine's kernel bundle"
            ));
        }
    }
    for def in &DEFS {
        let raw = read_limit(&dir.join(def.file), 2 << 20)?;
        let image = Object::elf(&raw, ".text").map_err(|e| e.to_string())?;
        KernelSpec {
            text_sha384: def.pin,
            operands: def.operands,
            scalar_words: def.scalars,
            validate: def.validate,
        }
        .authenticate(image)
        .map_err(|e| format!("control {}: {e}", def.file))?;
    }
    Ok(())
}

/// The formats that Rapid measures NemoChonk in: FP8 experts and BF16 elsewhere, as its guide lists them, for every
/// layout alike. Each part that the settings name runs in the format they give it.
pub(super) fn formats_of(spec: &NemoChonkSpec) -> Result<(StageFormats, FormatSettings), String> {
    use crate::engine::{fp8_graph::WeightPrecision, nemochonk::cards::stage_loader::BF16_JOIN_ENV};
    let join = std::env::var_os(BF16_JOIN_ENV).is_some_and(|v| v == "1");
    StageFormats::of_load(spec, WeightPrecision::Auto, with_measured_experts(FormatSettings::from_env(), join))
}

/// `settings` with the FP8 experts of the guide, unless one of them names the experts or joined BF16 experts were asked
/// for (`join`). No other setting decides about the experts.
fn with_measured_experts(mut settings: FormatSettings, join: bool) -> FormatSettings {
    let named = settings.moe_v2.is_some() || settings.fp8.is_some() || settings.full_fp8.is_some();
    if !named && !join {
        settings.moe_v2 = Some("1".into());
    }
    settings
}

pub(super) fn probe_card_budgets(
    cards: usize,
    pci: &str,
) -> Result<(Vec<String>, Vec<CardBudget>), String> {
    let pcis = parse_pci_list(pci)?;
    group::check_cards(
        cards,
        &pcis.iter().map(|p| p.canonical()).collect::<Vec<_>>(),
    )?;
    let resolved = resolve_pci_cards(&pcis)?;
    let actual = resolved
        .iter()
        .map(|p| p.pci.canonical())
        .collect::<Vec<_>>();
    group::check_cards(cards, &actual)?;
    let mut dram = u64::MAX;
    for info in &resolved {
        dram = info
            .probe_hw()
            .map(|p| p.dram_size_bytes)
            .filter(|&x| x > 0)
            .ok_or("HBM probe failed")?
            .min(dram);
    }
    // The engine cuts the stages for the smallest card of the group, so the preflight does too.
    // TODO(proof #1217): coordinator and workers plan from one capacity, so their stage boundaries agree.
    let budgets = resolved
        .iter()
        .map(|info| CardBudget::from_dram_bytes(info.pci.clone(), dram, false))
        .collect();
    Ok((actual, budgets))
}

fn command(args: &[String]) -> Result<(), String> {
    if args == ["kernels"] {
        for (file, pin) in program::pins() {
            println!("{}\t{}", file, hex(&pin));
        }
        return Ok(());
    }
    let [mode, root, model, kernels, prompt, rest @ ..] = args else {
        return Err("use tools/rapid. The private runner expects check DIR MODEL KERNELS PROMPT or run DIR MODEL KERNELS PROMPT PCI DEADLINE QUEUE_HOOK H6".into());
    };
    let (model, kernels) = (Path::new(model), Path::new(kernels));
    let spec = NemoChonkSpec::from_dir(model).map_err(|e| e.to_string())?;
    // (coordinator and workers resolve one set of formats)
    let (formats, settings) = formats_of(&spec)?;
    let spec = spec.with_scan(&formats, true)?;
    check_kernels(kernels)?;
    let mut run = Session::read(Path::new(root), Path::new(prompt), model, &spec)?;
    let admitted =
        |run: &Session, rounds: &[Batch]| (1..).zip(rounds).try_for_each(|(i, b)| run.admits(i, b));
    let rounds: Vec<_> = (1..=run.rounds)
        .map(|i| run.read_batch(i))
        .collect::<Result<_, _>>()?;
    if mode == "check" && rest.is_empty() {
        let budgets = (0..run.cards)
            .map(|i| {
                CardBudget::test_hl225(super::super::pci::PciAddr {
                    domain: 0,
                    bus: i as u8,
                    device: 0,
                    function: 0,
                })
            })
            .collect();
        (_, run.chain) = preflight(&spec, &formats, &run, budgets)?;
        admitted(&run, &rounds)?;
        println!(
            "RAPID\tchecked\t{}",
            rounds.iter().map(|r| r.trials.len()).sum::<usize>()
        );
        return Ok(());
    }
    let [pci, end, hook, coefficients] = rest else {
        return Err("missing grant or deadline".into());
    };
    if mode != "run"
        || run.rounds == 0
        || std::env::var("GAUDI_CARD_OWNER")
            .unwrap_or_default()
            .is_empty()
    {
        return Err("no queued grant (or live session passed to run). Use tools/rapid run or live".into());
    }
    run.deadline = end.parse().map_err(|_| "invalid grant deadline")?;
    run.queue = PathBuf::from(hook);
    run.available()?;
    run.gate("check")?;
    let (actual, budgets) = probe_card_budgets(run.cards, pci)?;
    let (expected, room) = preflight(&spec, &formats, &run, budgets)?;
    run.chain = room;
    admitted(&run, &rounds)?;
    let launch = LiveClusterLaunch {
        model_dir: model.into(),
        kernels_dir: kernels.into(),
        h6_bytes: read_limit(Path::new(coefficients), 16 << 20)?,
        raw_pcis: pci.clone(),
        max_ctx: run.context,
        lanes: 1,
        max_step_rows: STEP_ROWS,
        tile_rows: MAX_ROWS as u32,
        include_mtp: false,
        verify_transport: false,
        transport_kind: if run.cards == 1 {
            TransportKind::SingleCard
        } else {
            TransportKind::HostMemory
        },
        allow_network_firmware: false,
        tap_cfg: None,
        live_tag_prefix: std::env::var("GAUDI_LIVE_TAG").map_err(|_| "no group grant tag")?,
        kv_format: Some(run.kv),
        indexer_format: None,
        vision_max_patches: 0,
        settings,
        // Every load of this runner stays in the common command area, on the profile of its job.
        wide_profile: None,
        preserve_sram_b: false,
        flash_single_wide: false,
    };
    let clock = Instant::now();
    let root = run.root.canonicalize().map_err(|e| e.to_string())?;
    let opened = run.attempt(|s| {
        let root = root.to_str().ok_or("non-UTF8 bundle path")?.to_owned();
        HANDED.set(Some((root, s.reserve.unwrap_or(u64::MAX))));
        live_worker::spawn_with_readers(&launch, &spec, None, None, None)
    });
    let (cluster, _) = opened.map_err(|e| run.refuse(e))?;
    let mut b = replay::Cluster::new(cluster, spec.vocab_size as usize);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run.settings = b.verify(&actual, &expected, clock)?;
        admitted(&run, &rounds)?;
        let (s, b) = (&mut run, &mut b);
        let root = s.root.clone();
        group::session(&mut Replay { s, b }, &root, rounds)
    }))
    .unwrap_or_else(|_| Err("panic during replay".into()))
    .map_err(|e| run.refuse(e));
    let why = match &result {
        Ok(why) => *why,
        Err(_) if run.available().is_err() => "stop",
        Err(_) => "error",
    };
    event(&format!("closing\t{why}"));
    if result.is_err() {
        b.cards.abort_rings();
    }
    let close = b.cards.close_all();
    match (result, close) {
        (Ok(_), Ok(())) => {
            println!("RAPID\tclosed");
            Ok(())
        }
        (Err(e), Ok(())) => {
            event("drained");
            Err(e)
        }
        (Err(e), Err(close)) => Err(format!("{e}. Drain also failed: {close}")),
        (Ok(_), Err(e)) => Err(format!("drain failed: {e}")),
    }
}

fn finish_card_worker(
    result: Result<(), String>,
    restore: Result<(), &'static str>,
) -> Result<(), String> {
    if let Err(error) = restore {
        return Err(match result {
            Ok(()) => error.to_owned(),
            Err(first) => format!("{first} ({error})"),
        });
    }
    result
}

/// Runs the card worker subprocess with signal handlers and SDK signal restoration, without
/// treating a cgroup `SIGTERM` received during an otherwise clean `WorkerCmd::Close` drain as a
/// worker failure (#1347).
fn run_card_worker(run: impl FnOnce() -> Result<(), String>) -> Result<(), String> {
    crate::signals::register_direct()?;
    crate::signals::install();
    let result = run();
    finish_card_worker(result, g2cf_exec::runtime::signal_restore_status())
}

pub fn run() -> Result<(), String> {
    // (this runner's own binary starts its card workers from itself)
    crate::child_program::serves_children();
    // As serving does, ahead of the first thread. Every worker inherits it.
    crate::host_clock::ask();
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some(CARD_WORKER_FLAG) => {
            if std::env::var("GAUDI_CARD_OWNER")
                .unwrap_or_default()
                .is_empty()
            {
                return Err("no grant for a card worker".into());
            }
            // The coordinator tells a worker that failed from one that still closes by this.
            run_card_worker(|| serve_live_card_worker(&args[1..]))
                .inspect_err(|_| crate::engine::direct_left::tell_fault())
        }
        Some("run") => crate::signals::run_direct_command(|| command(&args)),
        Some("live") => crate::signals::run_direct_command(|| live::run(&args)),
        _ => command(&args),
    }
}

#[cfg(test)]
mod tests {
    use super::finish_card_worker;
    use crate::engine::multi_card::worker::{read_cmd, read_reply, write_cmd, write_reply, WorkerCmd, WorkerReply};

    #[test]
    fn every_shared_rapid_entry_point_is_feature_gated() {
        // scored, picked, pinned_kernel, bound_kernel, handed, stage_arena, check_worker,
        // install and worker each have one caller. The dead-code check catches their loss.
        // Add them here if they gain a second caller.
        // Identify each call by the start of its argument. Plain and Compact
        // programs issue separately, so checking just the count can miss a
        // duplicated hook in one branch and a missing hook in the other.
        let issue = "rapid::issue(";
        let sites = [
            (
                "prefill cache",
                include_str!("../nemochonk/cards/prefill_cache/compile.rs"),
                issue,
                &["order.issue("][..],
            ),
            (
                "joined decode",
                include_str!("../nemochonk/cards/decode_stage_join/compile.rs"),
                issue,
                &["nodes)"][..],
            ),
            (
                "wide MoE decode",
                include_str!("../nemochonk/cards/decode_cache/wide_moe.rs"),
                issue,
                &["if sched.is_v2()", "wired)"][..],
            ),
            (
                "chained prefill",
                include_str!("../nemochonk/cards/direct_stage/prefill_chain.rs"),
                issue,
                &["wired)", "match priority"][..],
            ),
            (
                "stage open",
                include_str!("../nemochonk/cards/direct_stage/backend/open.rs"),
                "rapid::opened(",
                &["\"schedule\",", "\"prewarm\","][..],
            ),
        ];
        for (site, source, hook, expected) in sites {
            let calls: Vec<_> = source.match_indices(hook).collect();
            assert_eq!(calls.len(), expected.len(), "{site}: {hook}");
            for ((at, _), &prefix) in calls.into_iter().zip(expected) {
                let (previous, statement) = source[..at].rsplit_once('\n').unwrap();
                assert!(
                    !statement.trim_start().starts_with("//"),
                    "{site}: {hook} is commented out"
                );
                assert_eq!(
                    previous.lines().next_back().map(str::trim),
                    Some(r#"#[cfg(feature = "rapid-stage")]"#),
                    "{site}: {hook} needs its feature gate"
                );
                let args = source[at + hook.len()..].trim_start();
                assert!(args.starts_with(prefix), "{site}: expected {hook}{prefix}");
            }
        }
    }

    /// Rapid cannot replace a kernel its file's list leaves out: it would not know the pin.
    #[test]
    fn the_pin_lists_name_every_pinned_kernel_of_their_file() {
        for source in [
            include_str!("../nemochonk/recurrent/mod.rs"),
            include_str!("../nemochonk/sparse/kernels.rs"),
        ] {
            let mut declared: Vec<&str> = source
                .match_indices(": Kernel =")
                .map(|(at, _)| source[..at].split_whitespace().next_back().unwrap())
                .collect();
            let list = source.split_once("fn rapid_pins()").expect("the list").1;
            let list = list.split_once('{').unwrap().1.split_once(".into_iter()").unwrap().0;
            let mut listed: Vec<&str> = list
                .split(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
                .filter(|name| !name.is_empty())
                .collect();
            declared.sort_unstable();
            listed.sort_unstable();
            assert!(!declared.is_empty());
            assert_eq!(listed, declared);
        }
    }

    #[test]
    fn a_rapid_operation_and_its_answer_cross_the_worker_socket_unchanged() {
        let mut wire = Vec::new();
        write_cmd(&mut wire, &WorkerCmd::Rapid("prefill 3".into())).unwrap();
        write_cmd(&mut wire, &WorkerCmd::Close).unwrap();
        let mut read = wire.as_slice();
        assert!(matches!(read_cmd(&mut read).unwrap(), WorkerCmd::Rapid(op) if op == "prefill 3"));
        assert!(matches!(read_cmd(&mut read).unwrap(), WorkerCmd::Close));
        assert!(read.is_empty());

        let mut wire = Vec::new();
        write_reply(&mut wire, &WorkerReply::Rapid("done".into(), vec![1.5, -2.0])).unwrap();
        write_reply(&mut wire, &WorkerReply::Ack).unwrap();
        let mut read = wire.as_slice();
        assert!(matches!(read_reply(&mut read).unwrap(), WorkerReply::Rapid(msg, scores) if msg == "done" && scores == [1.5, -2.0]));
        assert!(matches!(read_reply(&mut read).unwrap(), WorkerReply::Ack));
        assert!(read.is_empty());
    }

    /// Of all settings of a load, the three that name the experts decide about them. Each other one, on or off, is kept
    /// and leaves the FP8 experts of the guide alone.
    #[test]
    fn only_a_setting_that_names_the_experts_decides_about_them() {
        use super::{with_measured_experts, FormatSettings, StageFormats};
        use crate::engine::nemochonk::cards::stage_loader::{FP8_MODE_ENV, FULL_FP8_ENV, MOE_V2_ENV};
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        let set = |name: &str, value: &str| FormatSettings::from_fields(FormatSettings::NAMES.map(|n| if n == name { value.to_owned() } else { String::new() }));
        let experts = |s: &FormatSettings| StageFormats::resolve(&spec, s.vars()).map(|f| f.v2_experts);
        let measured = with_measured_experts(FormatSettings::default(), false);
        assert_eq!((measured.clone(), experts(&measured)), (set(MOE_V2_ENV, "1"), Ok(true)));
        assert_eq!(with_measured_experts(FormatSettings::default(), true), FormatSettings::default(), "joined BF16 experts");
        for name in FormatSettings::NAMES {
            for value in ["0", "1", "bf16", "fp8"] {
                let own = set(name, value);
                let with = with_measured_experts(own.clone(), false);
                if [MOE_V2_ENV, FP8_MODE_ENV, FULL_FP8_ENV].contains(&name) {
                    assert_eq!(with, own, "{name}={value} names the experts");
                    continue;
                }
                assert_eq!(with, FormatSettings { moe_v2: Some("1".into()), ..own }, "{name}={value}");
                // (a value that this setting does not take, or packed weights beside FP8 experts, is refused with a reason)
                if let Ok(fp8) = experts(&with) {
                    assert!(fp8, "{name}={value}");
                }
            }
        }
        for (name, value) in [("GAUDIUM_NEMO_LBF16_DRAFTER", "0"), ("GAUDIUM_DRAFT_SHORTLIST", "0"), ("GAUDIUM_NEMO_DRAFTER_LAYERS", "bf16"), ("GAUDIUM_NEMO_MTP_MOE_V2", "0"), ("GAUDIUM_NEMO_DENSE", "bf16")] {
            assert_eq!(experts(&with_measured_experts(set(name, value), false)), Ok(true), "{name}={value}");
        }
    }

    #[test]
    fn card_worker_exit_keeps_clean_drain_after_sigterm() {
        assert_eq!(finish_card_worker(Ok(()), Ok(())), Ok(()));
        assert_eq!(
            finish_card_worker(Ok(()), Err("signal restore failed")),
            Err("signal restore failed".into())
        );
        assert_eq!(
            finish_card_worker(Err("drain failed".into()), Ok(())),
            Err("drain failed".into())
        );
        assert_eq!(
            finish_card_worker(Err("drain failed".into()), Err("signal restore failed")),
            Err("drain failed (signal restore failed)".into())
        );
    }
}
