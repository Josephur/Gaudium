//! Preserve the first error and still attempt every remaining release.
use super::Result;

/// In the text of an error behind which something was not released either.
pub(super) const ALSO: &str = "also failed, ";

pub(super) fn finish<T>(result: Result<T>, stage: &str, cleanup: Result<()>) -> Result<T> {
    match (result, cleanup) {
        (outcome, Ok(())) => outcome,
        (Ok(_), Err(e)) => Err(format!("{stage}: {e}").into()),
        (Err(e), Err(other)) => Err(format!("{e} ({ALSO}{stage}: {other})").into()),
    }
}

// TODO(rusty-bends-overhaul): a failed release consumes its handle. Each
// remaining program still belongs to this session and is released once.
pub(super) fn release_all<T>(
    items: impl IntoIterator<Item = T>,
    mut release: impl FnMut(T) -> Result<()>,
) -> Result<()> {
    let mut result = Ok(());
    for item in items {
        result = finish(result, "release program", release(item));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_keeps_first_error_and_attempts_every_release_and_close() {
        for failure_mask in 0u8..16 {
            let mut calls = Vec::new();
            let release = release_all(0..4, |i| {
                calls.push(i);
                if failure_mask & (1 << i) != 0 {
                    return Err(format!("program-{i}").into());
                }
                Ok(())
            });
            assert_eq!(calls, [0, 1, 2, 3]);
            assert_eq!(release.is_ok(), failure_mask == 0);
            let work: Result<()> = Err("upload failed".into());
            let error = finish(
                finish(work, "panels", release),
                "close",
                Err("restore failed".into()),
            ).unwrap_err().to_string();
            assert!(error.starts_with("upload failed"));
            assert!(error.ends_with("(also failed, close: restore failed)"));
            for i in 0..4 {
                assert_eq!(error.contains(&format!("program-{i}")), failure_mask & (1 << i) != 0);
            }
        }
    }

    #[test]
    fn cleanup_failure_turns_success_into_error_even_without_programs() {
        let empty = release_all::<()>([], |_| panic!("no handles"));
        let result = finish(Ok(42), "panels", empty);
        assert_eq!(result.unwrap(), 42);
        let error = finish(Ok(42), "close", Err("restore failed".into()));
        assert_eq!(error.unwrap_err().to_string(), "close: restore failed");
    }
}
