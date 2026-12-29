//! Environment variables that no longer do anything. A server or a generation started with one says so
//! once, with what replaced it: a tool that waits for its effect would otherwise wait without a word.

const HALFPROBE: &str = "tools/rapid times the parts of a Direct prompt tile (docs/rapid.md)";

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
    ("GAUDIUM_REQUEST_RESET", "a Direct engine clears the state a request starts from by itself"),
    ("GAUDIUM_SPEC_DEFER", "a Direct engine orders its steps by itself; there is no setting"),
];

/// The notice of every retired variable that `set` finds.
// TODO(rusty-bends-overhaul): a retired variable that is set is always named, one that is not never is.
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
