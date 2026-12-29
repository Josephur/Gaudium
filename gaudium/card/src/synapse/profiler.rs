//! The launch windows `--profile-steps` names. A Direct engine traces them from its own reports.

/// Launches `[first, last]` (0-based) of request number `request` (0-based count of the engine's
/// generate calls) to trace: decode launches, or with `prefill` the launches of the prefill tile
/// loop in their order (the embedding, then one per layer, tile after tile).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileWindow {
    pub first: u64,
    pub last: u64,
    pub request: u64,
    /// The window counts prefill launches instead of decode launches (`pA-B`).
    pub prefill: bool,
    /// Where the raw events go as tab-separated text (None: summary only).
    pub dump: Option<std::path::PathBuf>,
}

impl ProfileWindow {
    /// `A-B`, `A-B@R`, each optionally followed by `:<events file>`; a leading `p` counts the
    /// launches of the prefill tile loop instead of the decode launches.
    pub fn parse(s: &str) -> Result<Self, String> {
        let (head, dump) = match s.split_once(':') {
            Some((r, f)) => (r, Some(std::path::PathBuf::from(f))),
            None => (s, None),
        };
        let (head, prefill) = match head.strip_prefix('p') {
            Some(rest) => (rest, true),
            None => (head, false),
        };
        let bad = || format!("--profile-steps '{s}': expected [p]A-B[@request][:<events file>]");
        let (range, request) = match head.split_once('@') {
            Some((r, q)) => (r, q.trim().parse::<u64>().map_err(|_| bad())?),
            None => (head, 0),
        };
        let (a, b) = range.split_once('-').ok_or_else(bad)?;
        let first: u64 = a.trim().parse().map_err(|_| bad())?;
        let last: u64 = b.trim().parse().map_err(|_| bad())?;
        if last < first || last - first > 63 {
            return Err(format!(
                "--profile-steps '{s}': need first <= last and at most 64 launches"
            ));
        }
        Ok(Self {
            first,
            last,
            request,
            prefill,
            dump,
        })
    }

    pub fn launches(&self) -> u64 {
        self.last - self.first + 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_spec_parses_and_bounds() {
        let w = ProfileWindow::parse("24-27").unwrap();
        assert_eq!((w.first, w.last, w.request, w.launches()), (24, 27, 0, 4));
        assert!(w.dump.is_none());
        let w = ProfileWindow::parse("3-3@2:/x/ev.tsv").unwrap();
        assert_eq!((w.first, w.request), (3, 2));
        assert_eq!(w.dump.as_deref(), Some(std::path::Path::new("/x/ev.tsv")));
        assert!(ProfileWindow::parse("3-4@x").is_err());
        assert!(ProfileWindow::parse("5-2").is_err());
        assert!(ProfileWindow::parse("0-100").is_err());
        assert!(ProfileWindow::parse("abc").is_err());
        // a leading p counts the prefill tile loop's launches
        assert!(!ProfileWindow::parse("24-27").unwrap().prefill);
        let w = ProfileWindow::parse("p66-129@1:ev.tsv").unwrap();
        assert!(w.prefill);
        assert_eq!((w.first, w.last, w.request, w.launches()), (66, 129, 1, 64));
        assert!(ProfileWindow::parse("p").is_err());
        assert!(ProfileWindow::parse("q1-2").is_err());
    }
}
