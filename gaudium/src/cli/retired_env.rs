//! Environment variables that no longer do anything. A server or a generation started with one says so
//! once, with what replaced it: a tool that waits for its effect would otherwise wait without a word.

const HALFPROBE: &str = "tools/rapid times the parts of a Direct prompt tile (docs/rapid.md)";

const IK2_CHECK: &str = "--ik2-direct-batch --draft-check checks the drafts of a prompt";
const RUNTIME: &str = "it was a setting of the vendor's runtime, which the engine no longer uses";
const GRAPH: &str = "it steered the old graph engine, and nothing replaces it";

/// Each retired variable and what to use now. A line of `--help` names it too.
const RETIRED: &[(&str, &str)] = &[
    ("GAUDIUM_Q4_CAPTURE_HOT", "no build records these files any more (issue #1074), --q4-direct-hot and --q4-direct-hc still replay an existing one"),
    (
        "GAUDIUM_Q4_CAPTURE_W12",
        "no build records these files any more (issue #1074), --q4-direct-w12, -experts and -dag and --q4-v5-experts still replay an existing one",
    ),
    (
        "GAUDIUM_PREFILL_LOGITS_DUMP",
        "start the server with --tap-capture <dir> --tap-capture-tensors prompt_logits and ask each request for logprobs",
    ),
    (
        "GAUDIUM_STEER_ROWS_DUMP",
        "start the server with --steer <patch> --tap-capture <dir> --tap-capture-tensors steer_prompt and ask each request for steering mode auto",
    ),
    ("GAUDIUM_HALFPROBE_CHUNK", HALFPROBE),
    ("GAUDIUM_HALFPROBE_GC", HALFPROBE),
    ("GAUDIUM_HALFPROBE_NCH", HALFPROBE),
    ("GAUDIUM_HALFPROBE_SEQS_ATTN", HALFPROBE),
    ("GAUDIUM_HALFPROBE_SEQS_LIN", HALFPROBE),
    ("GAUDIUM_PREFILL", "a Direct engine chooses its prompt tiles by itself; tools/rapid times other programs for them (docs/rapid.md)"),
    ("GAUDIUM_IK_STEP_PREFILL", "--ik2-direct-batch --step-prompt runs a prompt through the decode step"),
    ("GAUDIUM_IK_VERIFY_CHECK", IK2_CHECK),
    ("GAUDIUM_IK_MTP_DUMP", IK2_CHECK),
    ("GAUDIUM_IKV_DUMP", GRAPH),
    ("GAUDIUM_IK_AMAX_BF16", GRAPH),
    ("GAUDIUM_G4_NORM", GRAPH),
    ("GAUDIUM_REQUEST_RESET", "a Direct engine clears the state a request starts from by itself"),
    ("GAUDIUM_CIRCUIT_BREAKER_TEST_NAN", "it tested --circuit-breaker, which is retired; the logits of every request are checked for NaN and infinity"),
    ("GAUDIUM_SPEC_DEFER", "a Direct engine orders its steps by itself; there is no setting"),
    ("GAUDIUM_SYNAPSE_LIB", RUNTIME),
    ("GAUDIUM_ACQUIRE_RETRIES", RUNTIME),
    ("GAUDIUM_PIN_STALL_S", RUNTIME),
    ("GAUDIUM_RECIPE_CACHE", "no engine compiles recipes; --cache-dir names the folder of edited weights and draft tables"),
    ("GAUDIUM_GC_SET", RUNTIME),
    ("GAUDIUM_GC_ONLY", RUNTIME),
    ("GAUDIUM_GC_TRACE", RUNTIME),
    ("GAUDIUM_VDEC_LIB", "the vendor decoder library is removed; --vdec auto/gaudi2 drives the card's decoder cores directly"),
    (
        "GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS",
        "the hoisted prefill mixer split was removed after losing on speed and startup (#1333, #1389); unset it to use GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1",
    ),
    (
        "GAUDIUM_NEMO_PREFILL_ZERO_EDMA",
        "the hoisted prefill mixer split was removed after losing on speed and startup (#1333, #1389); unset it to use GAUDIUM_NEMO_PREFILL_SPLIT_MIXER=1",
    ),
];

/// The notice of every retired variable that `set` finds.
// TODO(proof #1217): a retired variable that is set is always named, one that is not never is.
fn notices(set: impl Fn(&str) -> bool) -> Vec<String> {
    RETIRED.iter().filter(|(name, _)| set(name)).map(|(name, now)| format!("[gaudium] {name} is retired and has no effect: {now}")).collect()
}

pub(super) fn tell() {
    for line in notices(|name| std::env::var_os(name).is_some_and(|v| !v.is_empty())) {
        eprintln!("{line}");
    }
}

#[test]
fn a_retired_variable_is_named_only_when_it_is_set() {
    assert!(notices(|_| false).is_empty());
    assert_eq!(notices(|_| true).len(), RETIRED.len());
    let one = notices(|name| name == "GAUDIUM_STEER_ROWS_DUMP");
    assert!(matches!(&one[..], [line] if line.contains("GAUDIUM_STEER_ROWS_DUMP is retired") && line.contains("steer_prompt")), "{one:?}");
}
