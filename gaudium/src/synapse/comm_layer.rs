//! `--no-comm-layer`: start the SynapseAI runtime without its collective-communication layer.
//!
//! The runtime initialises its collective-communication (multi-card) layer at every device
//! acquire, and that layer holds device memory for its own use. The default transports do not require it.
//! The flag switches it off: before the runtime is loaded, the process environment gets
//! `ENABLE_EXPERIMENTAL_FLAGS=true` and `INIT_HCCL_ON_ACQUIRE=false` (the runtime refuses the
//! second setting without the first). The flag is opt-in and off by default.
//!
//! Without the flag the environment is not touched. With it, the flag wins over values already in
//! the environment, and the start log names each value it replaced.

/// The command-line flag.
pub const FLAG: &str = "--no-comm-layer";

/// The runtime settings the flag puts in the environment, in the order they are set.
pub const SETTINGS: [(&str, &str); 2] = [
    ("ENABLE_EXPERIMENTAL_FLAGS", "true"),
    ("INIT_HCCL_ON_ACQUIRE", "false"),
];

/// Takes [`FLAG`] from the front of `args`, right after the program name and before the mode
/// (`gaudium --no-comm-layer --serve ...`), and returns whether it was there. Repeats there are
/// taken too. Every later argument is left alone, so a prompt, a file name or an option value
/// that happens to read `--no-comm-layer` stays the data it is. `args[0]` (the program) is kept.
pub fn take_flag(args: &mut Vec<String>) -> bool {
    let n = args.iter().skip(1).take_while(|a| *a == FLAG).count();
    args.drain(1..1 + n);
    n > 0
}

/// The start-log lines for switching the layer off, given the value each of [`SETTINGS`] had
/// in the environment before (`None`: unset).
pub fn log_lines(previous: &[Option<String>; 2]) -> Vec<String> {
    let set: Vec<String> = SETTINGS.iter().map(|(k, v)| format!("{k}={v}")).collect();
    let mut out = vec![format!(
        "[gaudium] communication layer off ({FLAG}): {}",
        set.join(" ")
    )];
    for ((name, value), prev) in SETTINGS.iter().zip(previous) {
        if let Some(p) = prev {
            if p != value {
                out.push(format!(
                    "[gaudium] {FLAG}: {name} was '{p}' in the environment, replaced by '{value}'"
                ));
            }
        }
    }
    out
}

/// Puts [`SETTINGS`] into the process environment and prints the start-log lines to stderr.
///
/// Must run before the SynapseAI library is loaded, while the process is single-threaded.
pub fn switch_off() {
    let previous =
        SETTINGS.map(|(k, _)| std::env::var_os(k).map(|v| v.to_string_lossy().into_owned()));
    for (k, v) in SETTINGS {
        // SAFETY: called first thing in `main`, before any other thread exists and before the
        // runtime library is loaded.
        unsafe { std::env::set_var(k, v) };
    }
    for line in log_lines(&previous) {
        eprintln!("{line}");
    }
}

/// Resolve the experimental transport before opening a communicator. The CLI
/// switch also writes this SDK setting, so service environment and CLI use the
/// same fallback.
pub fn prefix_edma_enabled() -> bool {
    let requested = std::env::var("GAUDIUM_PREFIX_EDMA").as_deref() == Ok("1");
    let comm_disabled = std::env::var("INIT_HCCL_ON_ACQUIRE")
        .is_ok_and(|value| value.eq_ignore_ascii_case("false"));
    if requested && comm_disabled {
        static WARN: std::sync::Once = std::sync::Once::new();
        WARN.call_once(|| {
            eprintln!(
                "[gaudium] warning: GAUDIUM_PREFIX_EDMA=1 ignored because communication is disabled; using ordinary HBM D2D for lane prefix copies"
            );
        });
        return false;
    }
    requested
}

#[cfg(test)]
mod tests {
    use super::*;

    fn v(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn take_flag_takes_it_before_the_mode() {
        let mut a = v(&["gaudium", FLAG, FLAG, "--serve", "--port", "1"]);
        assert!(take_flag(&mut a));
        assert_eq!(a, v(&["gaudium", "--serve", "--port", "1"]));
    }

    #[test]
    fn take_flag_leaves_other_args_alone() {
        let mut a = v(&["gaudium", "--hpu-smoke"]);
        assert!(!take_flag(&mut a));
        assert_eq!(a, v(&["gaudium", "--hpu-smoke"]));
        // a mode that matches on the argument count still sees its own count
        let mut b = v(&["gaudium", FLAG, "--hpu-smoke"]);
        assert!(take_flag(&mut b));
        assert_eq!(b, v(&["gaudium", "--hpu-smoke"]));
    }

    #[test]
    fn take_flag_keeps_values_that_read_like_it() {
        // a positional text and an option value are data, not the flag
        let mut a = v(&["gaudium", "--tokenize", "model", FLAG]);
        assert!(!take_flag(&mut a));
        assert_eq!(a, v(&["gaudium", "--tokenize", "model", FLAG]));
        let mut b = v(&["gaudium", FLAG, "--generate", "--prompt", FLAG]);
        assert!(take_flag(&mut b));
        assert_eq!(b, v(&["gaudium", "--generate", "--prompt", FLAG]));
    }

    #[test]
    fn take_flag_keeps_the_program_name() {
        let mut a = v(&[FLAG]);
        assert!(!take_flag(&mut a));
        assert_eq!(a, v(&[FLAG]));
    }

    #[test]
    fn settings_enable_experimental_first() {
        assert_eq!(
            SETTINGS,
            [
                ("ENABLE_EXPERIMENTAL_FLAGS", "true"),
                ("INIT_HCCL_ON_ACQUIRE", "false")
            ]
        );
    }

    #[test]
    fn log_names_replaced_values_only() {
        let l = log_lines(&[None, None]);
        assert_eq!(l.len(), 1);
        assert!(l[0].contains("communication layer off"));
        assert!(l[0].contains("ENABLE_EXPERIMENTAL_FLAGS=true INIT_HCCL_ON_ACQUIRE=false"));

        let same = log_lines(&[Some("true".into()), Some("false".into())]);
        assert_eq!(same.len(), 1);

        let l = log_lines(&[Some("false".into()), Some("true".into())]);
        assert_eq!(l.len(), 3);
        assert!(l[1].contains("ENABLE_EXPERIMENTAL_FLAGS was 'false'"));
        assert!(l[2].contains("INIT_HCCL_ON_ACQUIRE was 'true'"));
    }
}
