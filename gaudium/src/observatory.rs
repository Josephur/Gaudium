//! The bounded, process-local Direct observation stream. An owner publishes
//! complete records. Neither readers nor export requests can touch the card.
mod report;
use crate::nic::options;
pub use report::report_file;
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

pub(crate) const SCHEMA: &str = "gaudium.observatory.v1";
/// Records kept: some seconds of the steps of several lanes, each of which writes its own.
const CAPACITY: usize = 1024;
const MAX_RECORD: usize = 16 * 1024;

/// `targets`: for each Direct backend, whether it is selected and whether it
/// was given a staged NIC profile.
pub fn validate_targets(targets: &[(bool, bool)]) -> Result<(), String> {
    if options::get().observatory
        && (!targets.iter().any(|t| t.0) || targets.iter().any(|&(model, profile)| model != profile))
    {
        return Err("Observatory requires Direct and its staged observer profile for every Direct model (--direct-nic or --q4-direct-nic).".into());
    }
    Ok(())
}

/// Which stock-firmware Direct backends get the staged profile: `--direct-nic`
/// serves every one that is selected, `--q3-direct-nic` is its older
/// spelling for Qwen 3.8 alone. `rest`: whether each of the other such backends
/// is selected. Returns the Qwen 3.8 profile and those of the rest, in order.
pub fn stock_profiles(
    shared: Option<std::path::PathBuf>,
    q3_only: Option<std::path::PathBuf>,
    q3: bool,
    rest: [bool; 2],
) -> Result<(Option<std::path::PathBuf>, [Option<std::path::PathBuf>; 2]), String> {
    if shared.is_some() && q3_only.is_some() {
        return Err("give the Direct NIC profile once: --direct-nic or --q3-direct-nic".into());
    }
    if q3_only.is_some() && !q3 {
        return Err("--q3-direct-nic requires --q3-direct".into());
    }
    if shared.is_some() && !q3 && rest == [false; 2] {
        return Err("--direct-nic requires --q3-direct, --mg-direct or --g4-direct".into());
    }
    Ok((
        q3_only.or_else(|| shared.clone().filter(|_| q3)),
        rest.map(|on| shared.clone().filter(|_| on)),
    ))
}

#[derive(Default)]
struct Ring {
    frames: VecDeque<Arc<str>>,
    latest: u64,
}

fn hub() -> &'static Mutex<Ring> {
    static HUB: OnceLock<Mutex<Ring>> = OnceLock::new();
    HUB.get_or_init(Mutex::default)
}

pub(crate) fn new_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{ns:x}-{:x}", COUNT.fetch_add(1, Ordering::Relaxed))
}

impl Ring {
    fn push(&mut self, frame: Arc<str>) {
        if self.frames.len() == CAPACITY {
            self.frames.pop_front();
        }
        self.frames.push_back(frame);
        self.latest += 1;
    }

    // A missing cursor means the newest page. A specified cursor advances
    // from its exclusive lower bound, even if the ring wrapped since polling.
    fn read(&self, since: Option<u64>, limit: usize, reset: bool) -> Page {
        let before = self.latest - self.frames.len() as u64;
        let reset = reset || since.is_some_and(|n| n > self.latest);
        let since = if reset { None } else { since };
        let from = since
            .unwrap_or_else(|| self.latest.saturating_sub(limit as u64))
            .max(before);
        let frames = self
            .frames
            .iter()
            .skip((from - before) as usize)
            .take(limit)
            .cloned()
            .collect();
        Page {
            latest: self.latest,
            from,
            lost: since.map_or(0, |n| before.saturating_sub(n)),
            reset,
            frames,
        }
    }
}

fn valid_run(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 80
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
}

// Both internal publishers use Step::json. Check the fixed prefix once
// before accepting a record, so agents can filter a page by run without
// re-parsing a full matrix for each unrelated record.
fn run_id(record: &str) -> Option<&str> {
    let rest = record.strip_prefix("{\"schema\":\"gaudium.observatory.v1\",\"run\":\"")?;
    let (id, _) = rest.split_once("\",")?;
    valid_run(id).then_some(id)
}

pub(crate) fn publish(record: String) -> Result<(), &'static str> {
    if record.len() > MAX_RECORD
        || run_id(&record).is_none()
        || !record.ends_with('}')
        || record.contains(['\r', '\n'])
    {
        return Err("invalid Direct observation record");
    }
    hub()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(record.into());
    Ok(())
}

/// Used only in an isolated alias worker. Send completed records ahead of
/// the next ordinary token response and at request end on its private link.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) fn forward() -> VecDeque<Arc<str>> {
    std::mem::take(&mut hub().lock().unwrap_or_else(|e| e.into_inner()).frames)
}

struct Page {
    latest: u64,
    from: u64,
    lost: u64,
    reset: bool,
    frames: Vec<Arc<str>>,
}

impl Page {
    fn cursor(&self, stream: &str, enabled: bool) -> String {
        format!(
            "\"enabled\":{enabled},\"stream\":\"{stream}\",\"capacity\":{CAPACITY},\"latest\":{},\"next\":{},\"lost\":{},\"reset\":{},",
            self.latest, self.from + self.frames.len() as u64, self.lost, self.reset
        )
    }
    fn select(&mut self, run: Option<&str>) -> Result<(), &'static str> {
        let id = match run {
            None => return Ok(()),
            Some("latest") => match self.frames.last() {
                Some(last) => run_id(last).ok_or("Invalid stored frame")?.to_owned(),
                None => return Ok(()),
            },
            Some(id) if valid_run(id) => id.to_owned(),
            Some(_) => return Err("Invalid run identifier"),
        };
        self.frames.retain(|frame| run_id(frame) == Some(&id));
        Ok(())
    }
    fn json(self, cursor: &str) -> String {
        let mut body = format!("{{\"schema\":\"{SCHEMA}\",{cursor}\"frames\":[");
        for (i, frame) in self.frames.iter().enumerate() {
            if i != 0 {
                body.push(',');
            }
            body.push_str(frame);
        }
        body.push_str("]}");
        body
    }
}

pub(crate) fn snapshot(
    since: Option<&str>,
    limit: Option<&str>,
    stream: Option<&str>,
    view: Option<&str>,
    layer: Option<&str>,
    run: Option<&str>,
) -> Result<String, &'static str> {
    static STREAM: OnceLock<String> = OnceLock::new();
    let id = STREAM.get_or_init(new_id);
    let since = since
        .map(str::parse::<u64>)
        .transpose()
        .map_err(|_| "Invalid since cursor")?;
    let limit = limit
        .unwrap_or("128")
        .parse::<usize>()
        .ok()
        .filter(|n| (1..=CAPACITY).contains(n))
        .ok_or("Expected limit in 1..1024")?;
    let mut page = hub().lock().unwrap_or_else(|e| e.into_inner()).read(
        since,
        limit,
        stream.is_some_and(|s| s != id),
    );
    // All potentially large string copies happen after releasing the writer.
    // The cursor counts scanned records even if a filter matches none.
    let cursor = page.cursor(id, options::get().observatory);
    page.select(run)?;
    match view.unwrap_or("frames") {
        "frames" if layer.is_none() => Ok(page.json(&cursor)),
        "report" => {
            let mut report = report::Report::new(layer)?;
            for f in &page.frames {
                report.line(f)?;
            }
            Ok(report.json(&cursor))
        }
        _ => Err("Expected view=frames or view=report with optional layer"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::json::parse_json;

    #[test]
    fn run_filter_uses_scanned_cursor_across_mixed_windows() {
        let mut ring = Ring::default();
        for run in ["first", "second", "second"] {
            ring.push(format!(r#"{{"schema":"{SCHEMA}","run":"{run}","step":1}}"#).into());
        }
        for (filter, count) in [("latest", 2), ("first", 1), ("absent", 0)] {
            let mut page = ring.read(None, CAPACITY, false);
            let cursor = page.cursor("test", true);
            page.select(Some(filter)).unwrap();
            let v = parse_json(&page.json(&cursor)).unwrap();
            assert_eq!(v.get("next").unwrap().as_u64(), Some(3));
            assert_eq!(v.get("frames").unwrap().as_array().unwrap().len(), count);
        }
        assert!(ring.read(None, 1, false).select(Some("bad id")).is_err());
        assert!(publish(format!(
            r#"{{"schema":"{SCHEMA}","run":"bad id","step":0}}"#
        ))
        .is_err());
    }

    #[test]
    fn cursor_counts_lost_records_and_pages_without_duplicates() {
        let mut ring = Ring::default();
        for i in 1..=CAPACITY + 10 {
            ring.push(i.to_string().into());
        }
        let p = ring.read(Some(3), 4, false);
        assert_eq!((p.lost, p.from, p.frames.len()), (7, 10, 4));
        let cursor = p.cursor("test", true);
        let v = parse_json(&p.json(&cursor)).unwrap();
        assert_eq!(v.get("next").unwrap().as_u64(), Some(14));
        assert_eq!(v.get("frames").unwrap().dump(), "[11,12,13,14]");
        let p = ring.read(Some(14), 2, false);
        assert_eq!(&*p.frames[0], "15");
        assert!(ring.read(Some(ring.latest), 1, false).frames.is_empty());
        for p in [ring.read(Some(4), 1, true), ring.read(Some(ring.latest + 1), 1, false)] {
            assert!(p.reset);
            assert_eq!(p.from + 1, ring.latest);
        }
        assert!(snapshot(Some("-3"), None, None, None, None, None).is_err());
        assert!(snapshot(None, Some("1024"), None, None, None, None).is_ok());
        assert!(snapshot(None, Some("1025"), None, None, None, None).is_err());
        assert!(snapshot(None, Some("0"), None, None, None, None).is_err());
    }
}
