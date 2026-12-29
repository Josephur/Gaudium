//! The launch windows `--profile-steps` names. A Direct engine traces them from its own reports.
//! Also the node names of a recorded graph trace, which `examples/q4_direct_plan` compares a plan with.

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

/// Graph node of an event name: compiler suffixes (`_bundle_<n>/op_<k>`, `_complex/...`) removed.
pub fn node_of_event(ev: &str) -> &str {
    let mut end = ev.len();
    for m in ["_bundle_", "_complex/", "/"] {
        if let Some(k) = ev.find(m) {
            end = end.min(k);
        }
    }
    &ev[..end]
}

/// Node family: the layer number after a leading `L` / `D` folded to `#` (`L12_qkvz_gemm` ->
/// `L#_qkvz_gemm`), and the slot of a batched lane step too (`s3_L12_gdn` -> `s#_L#_gdn`).
pub fn family_of(node: &str) -> String {
    // a slot's node of a batched lane step (`s<j>_...`) folds with the other slots'
    if let Some(rest) = node.strip_prefix('s') {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        if digits > 0 && rest.as_bytes().get(digits) == Some(&b'_') {
            return format!("s#_{}", family_of(&rest[digits + 1..]));
        }
    }
    let b = node.as_bytes();
    if b.len() > 1 && (b[0] == b'L' || b[0] == b'D') && b[1].is_ascii_digit() {
        let rest = node[1..].trim_start_matches(|c: char| c.is_ascii_digit());
        return format!("{}#{rest}", &node[..1]);
    }
    node.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_fold_to_families() {
        assert_eq!(node_of_event("L3_qkvz_gemm_bundle_32/op_1"), "L3_qkvz_gemm");
        assert_eq!(
            node_of_event("L0_x2_add_complex/add_fwd_bf16_0"),
            "L0_x2_add"
        );
        assert_eq!(node_of_event("accept"), "accept");
        assert_eq!(family_of("L12_qkvz_gemm"), "L#_qkvz_gemm");
        assert_eq!(family_of("D4_softmax"), "D#_softmax");
        assert_eq!(family_of("logits_gemm"), "logits_gemm");
        assert_eq!(family_of("Lx"), "Lx");
        assert_eq!(family_of("s3_L12_gdn"), "s#_L#_gdn");
        assert_eq!(family_of("s12_accept"), "s#_accept");
        assert_eq!(family_of("samp_init"), "samp_init");
        assert_eq!(family_of("s_x"), "s_x");
    }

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
