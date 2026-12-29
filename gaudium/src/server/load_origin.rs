//! Which model load runs, since when, and who asked for it. The engine record carries it as
//! `load`, so a page can tell a load it started from one that a chat, another page or another
//! program started. Of the
//! server's own decisions only one looks at it: a load of the start gives way to a later ask.
use super::jq;
use std::time::Instant;

/// A page names itself with a random tag (`client` of the `load` action). Anything else is
/// dropped, and the load then counts as another program's.
pub(super) fn client_tag(tag: Option<&str>) -> Option<&str> {
    tag.filter(|t| (1..=64).contains(&t.len()) && t.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum By {
    /// The model screen of a page.
    Screen,
    /// An engine action or `/models/load` without a page's tag.
    Program,
    /// A chat or another request that needs the model.
    Request,
    /// The server's own start.
    Start,
}

impl By {
    fn as_str(self) -> &'static str {
        match self {
            Self::Screen => "screen",
            Self::Program => "program",
            Self::Request => "request",
            Self::Start => "start",
        }
    }

    /// For the server log.
    pub(super) fn words(self) -> &'static str {
        match self {
            Self::Screen => "the model screen of a page",
            Self::Program => "an engine action",
            Self::Request => "a request that needs it",
            Self::Start => "the server's start",
        }
    }
}

#[derive(Clone, Debug)]
struct Load {
    model: usize,
    by: By,
    client: String,
    /// The start, and once `active` is false the end.
    since: Instant,
    active: bool,
    error: String,
    /// The server's start asked for it.
    start: bool,
}

#[derive(Default)]
pub(super) struct Loads {
    /// Asked for by an engine action, not started yet.
    asked: Option<Load>,
    /// The load that runs, or the last one.
    last: Option<Load>,
    /// Counts what was asked of the card by hand: engine actions, `/models/load`, the start, unloads and parks. A
    /// load of the start gives way to everything after its own number.
    asks: u64,
}

// TODO(rusty-bends-overhaul): at most one load is active, and it is the one of the model the
// slot is loading.
impl Loads {
    pub(super) fn ask(&mut self, model: usize, by: By, client: Option<&str>) {
        let client = client.unwrap_or_default().to_string();
        self.asked = Some(Load { model, by, client, since: Instant::now(), active: true, error: String::new(), start: false });
        self.asks += 1;
    }

    /// The start asks for `model`. The number is for [`Loads::stands`].
    pub(super) fn ask_at_start(&mut self, model: usize, by: By, client: Option<&str>) -> u64 {
        self.ask(model, by, client);
        self.asked = self.asked.take().map(|a| Load { start: true, ..a });
        self.asks
    }

    /// Whether nobody asked for anything else since ask `number`.
    pub(super) fn stands(&self, number: u64) -> bool {
        self.asks == number
    }

    /// The card is to be released: the start does not load any more.
    pub(super) fn withdraw_start(&mut self) {
        self.asks += 1;
        self.asked.take_if(|a| a.start);
    }

    /// Whether an engine action or the start waits for its load.
    pub(super) fn is_asked(&self) -> bool {
        self.asked.is_some()
    }

    /// The load of `model` starts. `admin`: an engine action or `/models/load`, not a request.
    pub(super) fn begin(&mut self, model: usize, admin: bool) -> By {
        let asked = self.asked.take_if(|a| a.model == model);
        // (`/models/load` notes no ask)
        self.asks += u64::from(admin && asked.is_none());
        let load = asked.unwrap_or_else(|| Load {
            model,
            by: if admin { By::Program } else { By::Request },
            client: String::new(),
            since: Instant::now(),
            active: true,
            error: String::new(),
            start: false,
        });
        let by = load.by;
        self.last = Some(load);
        by
    }

    /// The load that ran is over; `error` is empty when the model is ready.
    pub(super) fn end(&mut self, error: &str) {
        if let Some(l) = self.last.as_mut().filter(|l| l.active) {
            (l.active, l.since, l.error) = (false, Instant::now(), error.to_string());
        }
    }

    /// The engine action for `model` returned. An ask that never became a load ends with its
    /// error, or without a trace when the model ran already.
    pub(super) fn answered(&mut self, model: usize, result: &Result<(), String>) {
        let Some(mut ask) = self.asked.take_if(|a| a.model == model) else { return };
        if let (Err(e), false) = (result, self.last.as_ref().is_some_and(|l| l.active)) {
            (ask.active, ask.since, ask.error) = (false, Instant::now(), e.clone());
            self.last = Some(ask);
        }
    }

    /// The load that runs, else the one asked for, else the last one.
    pub(super) fn json(&self, name: impl Fn(usize) -> String) -> String {
        let running = self.last.as_ref().filter(|l| l.active);
        let Some(l) = running.or(self.asked.as_ref()).or(self.last.as_ref()) else { return "null".into() };
        format!(
            r#"{{"model":{},"by":"{}","client":{},"active":{},"for_s":{},"error":{}}}"#,
            jq(&name(l.model)),
            l.by.as_str(),
            jq(&l.client),
            l.active,
            l.since.elapsed().as_secs(),
            jq(&l.error)
        )
    }
}

#[test]
fn a_load_is_credited_to_who_asked_for_it() {
    let mut l = Loads::default();
    let show = |l: &Loads| l.json(|i| format!("m{i}"));
    assert_eq!(show(&l), "null");
    // a page asks: shown at once, kept through the load and after it
    l.ask(1, By::Screen, client_tag(Some("tab-1")));
    assert!(show(&l).contains(r#""model":"m1","by":"screen","client":"tab-1","active":true"#), "{}", show(&l));
    assert_eq!(l.begin(1, true), By::Screen);
    l.answered(1, &Ok(()));
    l.end("");
    assert!(show(&l).contains(r#""by":"screen","client":"tab-1","active":false"#), "{}", show(&l));
    // a request's load is no page's, also while a page waits for another model
    l.ask(2, By::Screen, Some("tab-1"));
    assert_eq!(l.begin(0, false), By::Request);
    assert!(show(&l).contains(r#""model":"m0","by":"request","client":"","active":true"#), "{}", show(&l));
    l.answered(2, &Err("busy".into()));
    assert!(show(&l).contains(r#""model":"m0""#), "a running load is not replaced by a refused one");
    l.end("no memory");
    l.end("");
    assert!(show(&l).contains(r#""active":false"#) && show(&l).contains("no memory"), "{}", show(&l));
    // an ask that never became a load
    l.ask(1, By::Program, None);
    l.answered(1, &Err("a request is active".into()));
    assert!(show(&l).contains(r#""model":"m1","by":"program""#) && show(&l).contains("a request is active"));
    for bad in ["", "a b", "a\"b", &"x".repeat(65)] {
        assert_eq!(client_tag(Some(bad)), None, "{bad}");
    }
}
