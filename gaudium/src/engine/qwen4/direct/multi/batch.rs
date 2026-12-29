//! Standalone Qwen4 JSONL. Both the one-lane block verifier and the shared
//! lanes use the same attention plans and programs as their HTTP counterparts.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod spec;
use super::{Lease, Result};
use crate::engine::{
    direct_owner::command::batch::Batch,
    fp8_graph::WeightPrecision,
    insight::direct::VerifiedArcs,
    qwen4::{HostPle, KV_CHUNK},
    EngineConfig, GenParams,
};
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
use g2cf_exec::{
    runtime::dag::{DagConfig, DagSession},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

const BENCH: [i32; 7] = [3838, 374, 279, 6722, 315, 9625, 30];
const VOCAB: usize = 248_320;
const HIDDEN: usize = 2048;
pub(super) const METHOD: &str = "q4-direct-batch";

// TODO(rusty-bends-overhaul): map 1..=64 lanes to the smallest audited step width >= lanes
// in {1, 2, 4, 8, 16, 32, 64}, refusing 0 and > 64.
pub fn step_width_for_lanes(lanes: u32) -> std::result::Result<u64, String> {
    if !(1..=64).contains(&lanes) {
        return Err(format!("q4 direct batch lanes must be 1..=64, got {lanes}"));
    }
    let w = [1u64, 2, 4, 8, 16, 32, 64]
        .into_iter()
        .find(|&w| w >= u64::from(lanes))
        .unwrap_or(64);
    Ok(w)
}

/// Maximum context capacity admitted for the first opt-in `T = 256` candidate
/// (`49,152 = 12 * 4096` covers 4K, 8K+reply=12K, 16K, 32K, and 32K+reply=36,864..49,152
/// while keeping every `qsa_dot` `Fp32Gemm` at `<= 3` tiles so command pages stay safely
/// inside the 16,384-page Compact MME shared pool).
// TODO(rusty-bends-overhaul): Prove command-page and completion-window fit before raising.
pub(super) const WIDE_256_MAX_CTX: u64 = 49_152;

/// Opt-in committed prompt-only width for single-lane Direct-SCAL Qwen4 batch mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::engine) enum WidePrompt {
    #[default]
    Off,
    Rows128,
    Rows256,
}

impl WidePrompt {
    pub(in crate::engine::qwen4::direct) const fn rows(self) -> Option<u64> {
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

pub(super) fn load_h6(h6: &Path) -> std::result::Result<Vec<u8>, String> {
    let mut h6_bytes = Vec::new();
    File::open(h6)
        .and_then(|f| f.take(H6_BYTES + 1).read_to_end(&mut h6_bytes))
        .map_err(|e| format!("read H6: {e}"))?;
    if h6_bytes.len() as u64 != H6_BYTES {
        return Err(format!("H6 size {}, expected {H6_BYTES}", h6_bytes.len()));
    }
    Ok(h6_bytes)
}

pub(super) fn verify_h6(bytes: &[u8]) -> std::result::Result<Coefficients<'_>, String> {
    Coefficients::verify(H6_VERSION, bytes).map_err(|e| e.to_string())
}

pub(in crate::engine::qwen4::direct) fn open_ple(
    model_dir: &Path,
    store: &SafetensorsStore,
    spec: &ModelSpec,
) -> std::result::Result<HostPle, String> {
    let cfg_text = std::fs::read_to_string(model_dir.join("config.json"))
        .map_err(|e| format!("read config.json: {e}"))?;
    let root = crate::json::parse_json(&cfg_text)
        .map_err(|e| format!("parse config.json: {e}"))?;
    let ple = HostPle::open(
        model_dir,
        store,
        root.get("text_config").unwrap_or(&root),
        &[1],
        spec.n_layers,
    )?
    .ok_or_else(|| "missing Direct-SCAL PLE table".to_string())?;
    if ple.dim != HIDDEN || ple.tables.len() != 1 || ple.tables[0].0 != 1 {
        return Err("unexpected Direct-SCAL PLE layout".into());
    }
    Ok(ple)
}

/// The firmware several lanes open the card with.
pub(in crate::engine::qwen4::direct) enum Firmware {
    /// The staged profile of the alias, which the open verifies.
    Staged(PathBuf),
    Reports,
    Compact,
}

/// Chooses the firmware from this process's environment. The card is not touched.
// TODO(rusty-bends-overhaul): Choose the firmware offline. Never attempt
// a second device open after an authentication or initialization failure.
pub(in crate::engine::qwen4::direct) fn firmware() -> std::result::Result<Firmware, String> {
    if let Some(root) = crate::engine::direct_owner::staged_profile() {
        return Ok(Firmware::Staged(root));
    }
    let Err(reports) = g2cf_exec::runtime::dag_report_preflight() else { return Ok(Firmware::Reports) };
    g2cf_exec::runtime::dag_compact_preflight().map(|()| Firmware::Compact).map_err(|compact| {
        format!("Qwen4 Direct batch needs --q4-direct-nic <profile directory>: unverified batch firmware (Reports: {reports}, Compact: {compact})")
    })
}

/// `verified`: takes the NIC cores that a staged profile runs, for their readers.
pub(super) fn open_compact_session(
    firmware: Firmware,
    dcfg: DagConfig,
    lease: &Lease,
    verified: &VerifiedArcs,
) -> std::result::Result<DagSession, String> {
    lease.before_program().map_err(|e| e.to_string())?;
    if !matches!(firmware, Firmware::Staged(_)) {
        super::super::decode::check_before_open(dcfg)?;
    }
    use crate::engine::direct_experts::routes::opened;
    let mut session = match firmware {
        Firmware::Staged(root) => super::super::nic_profile::open(&root, super::super::options::Reader::G2r1Reports, dcfg, lease, verified),
        Firmware::Reports => DagSession::open_compact_mme_reports(dcfg).and_then(opened),
        Firmware::Compact => DagSession::open_compact_mme(dcfg).and_then(opened),
    }.map_err(|e| format!("open batch SCAL session: {e}"))?;
    if std::thread::available_parallelism().map_or(false, |n| n.get() >= 3) {
        let _ = session.set_completion_spin_limit(std::time::Duration::from_millis(10));
    }
    Ok(session)
}

// TODO(rusty-bends-overhaul): Every admitted row is a real vocabulary ID and
// the prompt cursor stays inside the lane, including the first prediction.
pub(super) fn validate_request(prompt: &[i32], p: &GenParams, max_ctx: usize) -> Result<()> {
    if p.spec_k.is_some() || p.force_draft_k.is_some() {
        return Err("Qwen4 Direct batch only supports K=0".into());
    }
    validate_lane(prompt, p, max_ctx)
}

/// [`validate_request`] for lanes that may draft.
pub(super) fn validate_lane(prompt: &[i32], p: &GenParams, max_ctx: usize) -> Result<()> {
    super::super::validate_sampler(p)?;
    let invalid = |id: &i32| !(0..VOCAB as i32).contains(id);
    if prompt.is_empty() || prompt.len() > max_ctx || p.max_new == 0 {
        return Err("Qwen4 batch needs a nonempty prompt within context and a reply budget".into());
    }
    if p.extra_eos_ids.len() > VOCAB || p.extra_eos_ids.iter().any(invalid)
        || prompt.iter().any(invalid) || p.force_tokens.iter().flatten().any(invalid)
    {
        return Err("Qwen4 batch token outside vocabulary".into());
    }
    Ok(())
}

pub fn run_cli(args: &[String]) -> std::result::Result<(), String> {
    // The standalone process must drain at a program boundary on SIGINT or
    // SIGTERM. Check the SDK restore status after every owner has dropped.
    crate::signals::run_direct_command(|| run_guarded(args))
}

fn run_guarded(args: &[String]) -> std::result::Result<(), String> {
    let (mut draft_model, mut draft_k) = (None, None);
    let mut wide_prompt = WidePrompt::Off;
    let mut batch = Batch::new("q4", 8, 128);
    batch.precision = WeightPrecision::Bf16;
    let mut batch = batch.parse(args, |b, flag, value| {
        match flag {
            "--draft-model" => draft_model = Some(value()?.into()),
            "--draft-k" => draft_k = Some(value()?),
            "--input" => b.prompts = Some(value()?.into()),
            "--output" => b.out = Some(value()?.into()),
            "--q4-prompt-128" => {
                if wide_prompt == WidePrompt::Rows256 {
                    return Err("cannot combine --q4-prompt-128 and --q4-prompt-256".into());
                }
                wide_prompt = WidePrompt::Rows128;
            }
            "--q4-prompt-256" => {
                if wide_prompt == WidePrompt::Rows128 {
                    return Err("cannot combine --q4-prompt-128 and --q4-prompt-256".into());
                }
                wide_prompt = WidePrompt::Rows256;
            }
            _ => return Err(b.unknown(flag)),
        }
        Ok(())
    })?;
    let (lanes, max_ctx) = (batch.lanes, batch.max_ctx);
    if !(KV_CHUNK..=1_048_576).contains(&max_ctx) || !max_ctx.is_multiple_of(KV_CHUNK) {
        return Err(format!("--q4-direct-batch --max-ctx must be 4096..=1048576 (mult 4096), got {max_ctx}"));
    }
    if draft_model.is_some() || draft_k.is_some() {
        if wide_prompt != WidePrompt::Off || batch.dfusion.is_some() {
            return Err("paired Qwen4 DFlash2 refuses --q4-prompt-128/256 and --dfusion-* options".into());
        }
        return spec::run_cli(spec::SpecCliArgs { batch, draft_model, draft_k });
    }
    // The lane count is an option like the others: refuse it before any file or the card.
    step_width_for_lanes(lanes)?;
    if wide_prompt != WidePrompt::Off && lanes != 1 {
        return Err(format!("{} requires --q4-direct-batch --lanes 1", wide_prompt.flag()));
    }
    if wide_prompt == WidePrompt::Rows256 && max_ctx > WIDE_256_MAX_CTX {
        return Err(format!(
            "--q4-prompt-256 currently supports --max-ctx <= {} (8-32K candidate; got --max-ctx {max_ctx})",
            WIDE_256_MAX_CTX
        ));
    }
    let (cfg, _) = batch.config()?;
    if lanes == 1 {
        add_terminator(&mut batch, &cfg)?;
        return batch.serial(&cfg, VOCAB as u64, &BENCH, |ids, p| check_room(ids, p, max_ctx), |cfg, h6| {
            use super::super::{decode, Options};
            decode::load_with_transport(cfg, h6, None, Options::TOKEN, None, None, decode::Client::Batch(wide_prompt))
        });
    }
    let requests = batch.tokens(VOCAB as u64, &BENCH)?;
    for (_, prompt, n) in &requests {
        validate_request(prompt, &GenParams { max_new: *n, ..Default::default() }, max_ctx as usize)
            .map_err(|e| e.to_string())?;
    }
    run_lanes(batch, cfg, requests)
}

// TODO(rusty-bends-overhaul): the verifier admits the entire requested reply or the row is refused before loading.
fn check_room(ids: &[i32], p: &GenParams, ctx: u64) -> std::result::Result<(), String> {
    if p.max_new == 0 {
        return Err("Qwen4 batch needs a positive reply budget".into());
    }
    let budget = super::super::decode::step::admit_at(ids, p, ctx)?;
    if budget.max_new() != p.max_new {
        return Err(format!("{} prompt tokens leave room for {} new tokens, requested {}", ids.len(), budget.room(), p.max_new));
    }
    Ok(())
}

fn add_terminator(batch: &mut Batch, cfg: &EngineConfig) -> std::result::Result<(), String> {
    // Match --generate on model snapshots with a separate chat terminator.
    if batch.params.stop_on_eos {
        let im_end = crate::model_text::ModelText::open(&cfg.model_dir)?.tokenizer()?.token_id("<|im_end|>");
        batch.params.extra_eos_ids.extend(im_end);
    }
    Ok(())
}

fn run_lanes(
    mut batch: Batch,
    cfg: EngineConfig,
    requests: Vec<(String, Vec<i32>, u64)>,
) -> std::result::Result<(), String> {
    add_terminator(&mut batch, &cfg)?;
    batch.run(&cfg, requests, |o, serve| super::live::lanes::serve(o.cfg, o.h6, o.parent, serve))
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    struct MockOwner { cancel: bool }

    impl crate::engine::GenEngine for MockOwner {
        fn spec(&self) -> &ModelSpec { unreachable!() }
        fn max_ctx(&self) -> u64 { KV_CHUNK }
        fn hbm_bytes(&self) -> [u64; 5] { [1; 5] }
        fn teardown_status(&self) -> Option<crate::engine::direct_close::Teardown> {
            Some(Default::default())
        }
        fn generate_cancellable(
            &mut self,
            prompt: &[i32],
            params: &GenParams,
            _: Option<&std::sync::atomic::AtomicBool>,
            _: &mut dyn FnMut(i32),
        ) -> std::result::Result<crate::engine::GenReport, String> {
            assert_eq!(params.seed, 42 ^ ((prompt[0] as u64) << 16));
            Ok(crate::engine::GenReport {
                prompt_tokens: prompt.len(),
                generated_tokens: vec![7],
                stopped_by_cancel: self.cancel,
                ..Default::default()
            })
        }
    }

    #[test]
    fn a_cancelled_reply_is_never_published_and_a_refusal_keeps_the_other_seeds() {
        let path = std::env::temp_dir().join(format!("q4-batch-check-{}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        let run = |rows: &[(usize, usize)], cancel: bool, load: bool| {
            let input = path.join("questions");
            let out = path.join("answers");
            let mut b = Batch::new("q4", 1, 2);
            b.h6 = Some("mock".into());
            b.model = Some("mock".into());
            b.kernels = Some("mock".into());
            b.prompts = Some(input.clone());
            b.out = Some(out.clone());
            let lines = rows.iter().enumerate().map(|(i, &(n, k))| {
                format!(r#"{{"id":"{i}","prompt_ids":{:?},"max_new":{k}}}"#, vec![i; n])
            }).collect::<Vec<_>>();
            std::fs::write(&input, lines.join("\n")).unwrap();
            let (cfg, _) = b.config().unwrap();
            let reason = b.serial(&cfg, VOCAB as u64, &BENCH, |p, params| check_room(p, params, KV_CHUNK), |_, _| {
                assert!(load, "all rows were refused");
                Ok(Box::new(MockOwner { cancel }))
            }).unwrap_err();
            (reason, std::fs::read_to_string(out).unwrap_or_default())
        };
        assert!(check_room(&[1], &GenParams { max_new: 0, ..Default::default() }, KV_CHUNK).is_err());
        let bad = [(3968, 1), (3967, 2), (4097, 1)];
        let (reason, text) = run(&bad, false, false);
        assert!(reason.contains("3 batch request(s) refused") && text.is_empty());
        let (reason, text) = run(&[(1, 2)], true, true);
        assert!(reason.contains("stop requested") && text.is_empty());
        let (reason, text) = run(&[(1, 1), bad[0], bad[1], bad[2], (3967, 1)], false, true);
        assert!(reason.contains("3 batch request(s) refused"));
        assert_eq!(text.lines().count(), 2);
        assert!(text.contains(r#""id":"0""#) && text.contains(r#""id":"4""#));
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn prompt_and_teacher_forced_ids_fit_every_lane() {
        let mut p = GenParams { max_new: 1, ..Default::default() };
        assert!(validate_request(&[0, VOCAB as i32 - 1], &p, 2).is_ok());
        for bad in [&[][..], &[-1], &[VOCAB as i32], &[1, 2, 3]] {
            assert!(validate_request(bad, &p, 2).is_err());
        }
        p.force_tokens = Some(vec![-1]);
        assert!(validate_request(&[1], &p, 2).is_err());
        p.force_tokens = None;
        p.max_new = 0;
        assert!(validate_request(&[1], &p, 2).is_err());
    }

    #[test]
    fn the_lane_count_is_refused_with_the_other_options() {
        // No model, kernels or H6 are named: a bad lane count must be the first refusal, so it
        // comes before any file is read or the card is opened.
        let run = |extra: &[&str]| {
            let args: Vec<String> = extra.iter().map(|s| s.to_string()).collect();
            run_guarded(&args).unwrap_err()
        };
        for lanes in ["0", "65"] {
            let err = run(&["--lanes", lanes]);
            assert!(err.contains("lanes must be 1..=64"), "{err}");
            let err = run(&["--lanes", lanes, "--q4-prompt-128"]);
            assert!(err.contains("lanes must be 1..=64"), "{err}");
        }
        assert!(run(&["--lanes", "1", "--q4-prompt-256", "--max-ctx", "53248"]).contains("49152"));
        assert!(run(&["--lanes", "1", "--q4-prompt-128", "--q4-prompt-256"]).contains("cannot combine"));
        assert!(run(&["--lanes", "two"]).contains("bad lanes"));
        // A valid count moves on to the next missing option.
        assert!(run(&["--lanes", "64"]).contains("requires --model"));
        assert!(run(&["--lanes", "2", "--q4-prompt-128"]).contains("requires --q4-direct-batch --lanes 1"));
        assert!(run(&["--lanes", "2", "--q4-prompt-256"]).contains("requires --q4-direct-batch --lanes 1"));
        // Paired DFlash2 holds its own fixed lane count, also checked before the card.
        let err = run(&["--draft-model", "d", "--draft-k", "3", "--lanes", "3"]);
        assert!(err.contains("requires --lanes 2"), "{err}");
    }

}
