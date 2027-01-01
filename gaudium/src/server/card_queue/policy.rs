//! Read-only queue state parsing (`QueueView`, `History`), wait-time estimation (`Eta`),
//! idle-yield policy evaluation, and engine-endpoint status formatting for [`CardQueue`].

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::core::card_share::{idle_releases, max_wait_due, state_name, ticket_known, Closing, IdleFacts};
use crate::decisions::CsState;

use super::{CardQueue, Inner};

// ---------------------------------------------------------------------------------------------
// The queue's files (read-only)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Holder {
    pub owner: String,
    pub note: String,
    pub since: u64,
    pub lease_until: u64,
    pub lane: String,
    pub stuck: bool,
    pub yields: bool,
    pub progress: String,
    pub pid: u32,
}

impl Holder {
    /// Parse a holder record written by the queue tool.
    ///
    /// `owner`, `pid`, `since` and `lease_until` stand above `note`, so their first line is the
    /// real one even if a multiline `note` contains `key=value` lines. `load_at_lock` marks the
    /// end of `note`, with `lane`, `yields`, `stuck` and `progress` written behind it.
    // TODO(proof #1217): fields above `note` come from their first line and fields behind `load_at_lock` come from after the last `load_at_lock`/`lane` boundary.
    pub(super) fn read(text: &str) -> Self {
        let lines: Vec<&str> = text.lines().collect();
        let first = |key: &str| lines.iter().find_map(|l| l.strip_prefix(key));
        let tail = match lines
            .windows(2)
            .rposition(|w| w[0].starts_with("load_at_lock=") && w[1].starts_with("lane="))
            .or_else(|| lines.iter().rposition(|l| l.starts_with("load_at_lock=")))
        {
            Some(i) => &lines[i + 1..],
            None => &lines,
        };
        let last = |key: &str| tail.iter().rev().find_map(|l| l.strip_prefix(key));
        let num = |v: Option<&str>| v.and_then(|s| s.trim().parse::<u64>().ok());
        Self {
            owner: first("owner=").unwrap_or_default().to_string(),
            note: first("note=").unwrap_or_default().to_string(),
            since: num(first("since=")).unwrap_or(0),
            lease_until: num(first("lease_until=")).unwrap_or(0),
            lane: last("lane=").unwrap_or("normal").to_string(),
            stuck: last("stuck=").is_some_and(|v| !v.is_empty()),
            yields: last("yields=").is_some_and(|v| v == "1"),
            progress: last("progress=").unwrap_or_default().to_string(),
            pid: num(first("pid=")).unwrap_or(0) as u32,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ticket {
    pub name: String,
    pub owner: String,
    pub note: String,
    pub lane: String,
    pub enqueued: u64,
    pub lease_min: u64,
    /// `None`: the text of the note or the group leaves it open.
    pub pid: Option<u32>,
}

impl Ticket {
    /// The ticket in the file `name`, or `None` while its waiter has not written who it is. The queue tool makes the
    /// file first and writes it after, so a reader can find it empty or cut anywhere.
    ///
    /// The note and the group are free text of any number of lines, so a line that looks like a field proves nothing
    /// by itself. From version 2 on (`v2`) the waiter's own number stands behind both, and the file's name has it too:
    /// the note and the group were given before that process was there. Everything is read from above that line. An
    /// older tool has no such line. There the time in the name has to do, and a ticket parked behind another is whole:
    /// that tool renames a ticket it has written and never writes one again.
    ///
    /// A whole copy of a ticket's fields in the note or the group can't be told from the ticket's own. The waiter
    /// counts all the same, and what the copies say differently is not known.
    // TODO(proof #1217): with `v2`, nothing is read before the line with the waiter's number from the name is whole.
    // TODO(proof #1217): the ticket's own fields are among those found, so where all agree the value is the ticket's.
    pub(super) fn read(name: String, text: &str, v2: bool) -> Option<Self> {
        let known = TicketName::read(&name)?;
        let closed = through_last(text, &format!("wpid={}\n", known.waiter));
        let written = closed.or((!v2).then_some(text));
        let lines = written.unwrap_or_default();
        let whole: Vec<&str> = lines.split_inclusive('\n').filter_map(|l| l.strip_suffix('\n')).collect();
        let found: Vec<Queued> = (0..whole.len())
            .filter_map(|at| Queued::read(&whole, at, v2))
            .filter(|q| known.enqueued.is_none_or(|time| q.enqueued == time))
            .collect();
        let first = |key: &str| whole.iter().find_map(|l| l.strip_prefix(key)).unwrap_or_default().to_string();
        let owner = first("owner=");
        if !ticket_known(written.is_some(), &owner, found.first().map(|q| q.pid)) {
            return None;
        }
        Some(Self {
            note: first("note="),
            lane: agreed(&found, |q| q.lane).unwrap_or("normal").to_string(),
            // (a ticket whose time is not known counts as just queued: it shortens no pause)
            enqueued: agreed(&found, |q| q.enqueued).unwrap_or_else(now_unix),
            lease_min: agreed(&found, |q| q.lease_min).unwrap_or(30),
            pid: agreed(&found, |q| q.pid),
            name,
            owner,
        })
    }
}

/// What all of `found` say, if they say the same.
fn agreed<'a, T: PartialEq>(found: &[Queued<'a>], field: impl Fn(&Queued<'a>) -> T) -> Option<T> {
    let one = field(found.first()?);
    found.iter().all(|q| field(q) == one).then_some(one)
}

/// The fields of a ticket between its note and its group.
struct Queued<'a> {
    pid: u32,
    lease_min: u64,
    lane: &'a str,
    enqueued: u64,
}

impl<'a> Queued<'a> {
    /// The fields whose process number is line `at`, where they stand as the queue tool writes them: `where` and, in
    /// newer tools, `pidns` directly above, and the group directly behind. The oldest tools end with the time.
    fn read(lines: &[&'a str], at: usize, v2: bool) -> Option<Self> {
        let [pid, lease, lane, enqueued] = lines.get(at..at + 4)? else { return None };
        let mut above = lines[..at].iter().rev();
        let mut place = above.next()?;
        if place.starts_with("pidns=") {
            place = above.next()?;
        }
        if !place.starts_with("where=") || !lines.get(at + 4).map_or(!v2, |l| l.starts_with("group=")) {
            return None;
        }
        Some(Self {
            pid: pid.strip_prefix("pid=")?.trim().parse().ok()?,
            lease_min: lease.strip_prefix("lease=")?.trim().parse().unwrap_or(30),
            lane: lane.strip_prefix("lane=")?,
            enqueued: enqueued.strip_prefix("enqueued=")?.trim().parse().ok()?,
        })
    }
}

/// What the name of a ticket file says. The queue tool makes `<enqueued>.<waiter>.<number>`, with `0.` before it in the
/// express lane and `0.0.` in the user's, and `0.<enqueued>.<waiter>.r<number>` for an express ticket that is back in
/// its line. An express ticket parked behind another has that one's name and `.x<waiter>`.
struct TicketName<'a> {
    /// When its waiter queued. A parked ticket's name has the time of the other one.
    enqueued: Option<u64>,
    /// The waiter's process number as the name has it.
    waiter: &'a str,
}

impl<'a> TicketName<'a> {
    fn read(name: &'a str) -> Option<Self> {
        let number = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
        let (express, own) = match (name.strip_prefix("0.0."), name.strip_prefix("0.")) {
            (Some(user), _) => (false, user),
            (_, Some(express)) => (true, express),
            _ => (false, name),
        };
        let mut parts = own.split('.');
        let (enqueued, waiter, last) = (parts.next()?, parts.next()?, parts.next()?);
        let last = last.strip_prefix('r').filter(|_| express).unwrap_or(last);
        if ![enqueued, waiter, last].into_iter().all(number) {
            return None;
        }
        let mut read = Self { enqueued: Some(enqueued.parse().ok()?), waiter };
        for parked in parts {
            let waiter = parked.strip_prefix('x').filter(|w| number(w))?;
            read = Self { enqueued: None, waiter };
        }
        Some(read)
    }
}

/// `text` through its last `line`, which has its newline: one that is cut is none.
fn through_last<'a>(text: &'a str, line: &str) -> Option<&'a str> {
    let (mut at, mut end) = (0, None);
    for l in text.split_inclusive('\n') {
        at += l.len();
        if l == line {
            end = Some(at);
        }
    }
    Some(&text[..end?])
}

/// The queue as its files say, the tickets in the order they get the card.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct QueueView {
    pub holder: Option<Holder>,
    pub tickets: Vec<Ticket>,
}

impl QueueView {
    /// The files in `dir`, as a queue tool of version 2 or later writes them (`v2`), or an older one.
    pub fn read(dir: &Path, v2: bool) -> Self {
        let holder = fs::read_to_string(dir.join("holder"))
            .ok()
            .map(|t| Holder::read(&t));
        let mut tickets: Vec<Ticket> = fs::read_dir(dir.join("queue"))
            .map(|rd| {
                rd.flatten()
                    .filter_map(|e| {
                        let name = e.file_name().to_str()?.to_string();
                        Ticket::read(name, &fs::read_to_string(e.path()).ok()?, v2)
                    })
                    .collect()
            })
            .unwrap_or_default();
        // bytewise ticket order, then the queue's own run order where it wrote one
        tickets.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
        if let Ok(order) = fs::read_to_string(dir.join("order")) {
            let rank: HashMap<&str, usize> =
                order.lines().enumerate().map(|(i, n)| (n, i)).collect();
            tickets.sort_by_key(|t| rank.get(t.name.as_str()).copied().unwrap_or(usize::MAX));
        }
        Self { holder, tickets }
    }

    /// The holder record is this server's.
    pub(super) fn held_by(&self, owner: &str, pid: u32) -> bool {
        self.holder
            .as_ref()
            .is_some_and(|h| h.owner == owner && h.pid == pid)
    }

    /// Index of this server's ticket (its waiter's parent is this process).
    pub fn position_of(&self, owner: &str, pid: u32) -> Option<usize> {
        self.tickets
            .iter()
            .position(|t| t.owner == owner && t.pid == Some(pid))
    }

    /// Tickets of others, and how long the oldest of them has waited (seconds).
    pub fn others(&self, owner: &str, pid: u32, now: u64) -> (u64, u64) {
        let mut n = 0;
        let mut oldest = 0;
        for t in &self.tickets {
            if t.owner == owner && t.pid == Some(pid) {
                continue;
            }
            n += 1;
            oldest = oldest.max(now.saturating_sub(t.enqueued));
        }
        (n, oldest)
    }
}

/// Past holds per owner (`acct`: `end=.. owner=.. held_s=..` lines).
#[derive(Debug, Clone, Default)]
pub struct History {
    held: HashMap<String, Vec<u64>>,
}

impl History {
    pub fn read(dir: &Path) -> Self {
        let mut held: HashMap<String, Vec<u64>> = HashMap::new();
        if let Ok(t) = fs::read_to_string(dir.join("acct")) {
            for line in t.lines() {
                let m: HashMap<&str, &str> =
                    line.split(' ').filter_map(|f| f.split_once('=')).collect();
                if m.get("how").is_some_and(|h| *h == "unlocked-open") {
                    continue;
                }
                if let (Some(o), Some(h)) =
                    (m.get("owner"), m.get("held_s").and_then(|v| v.parse().ok()))
                {
                    held.entry((*o).to_string()).or_default().push(h);
                }
            }
        }
        Self { held }
    }

    /// The median of the owner's last eight holds (else of its agent's, the part before `/`).
    pub fn expected(&self, owner: &str) -> Option<u64> {
        let pick = |v: &Vec<u64>| -> u64 {
            let mut last: Vec<u64> = v.iter().rev().take(8).copied().collect();
            last.sort_unstable();
            last[last.len() / 2]
        };
        if let Some(v) = self.held.get(owner).filter(|v| !v.is_empty()) {
            return Some(pick(v));
        }
        let agent = owner.split('/').next().unwrap_or(owner);
        let all: Vec<u64> = self
            .held
            .iter()
            .filter(|(o, _)| o.split('/').next() == Some(agent))
            .flat_map(|(_, v)| v.iter().rev().take(8).copied())
            .collect();
        (!all.is_empty()).then(|| pick(&all))
    }
}

/// An estimate of when this server starts serving: seconds, and whether every part of it came
/// from past jobs (`history`) or at least one part from a lease (`lease`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eta {
    pub secs: u64,
    pub from_history: bool,
}

/// The start time an estimate assumes before this process measured one.
const ASSUMED_START_S: u64 = 30;

/// The wait for the card: the holder's expected remaining time, every job ahead of `mine`, and
/// the server's own start (`start_s`: the last one measured). `None` while the card is STUCK.
pub fn estimate(
    view: &QueueView,
    hist: &History,
    mine: Option<usize>,
    now: u64,
    start_s: Option<f64>,
) -> Option<Eta> {
    let mut secs = start_s.map_or(ASSUMED_START_S, |s| s.max(0.0).round() as u64);
    let mut from_history = start_s.is_some();
    if let Some(h) = &view.holder {
        if h.stuck {
            return None;
        }
        let elapsed = now.saturating_sub(h.since);
        let lease_left = h.lease_until.saturating_sub(now);
        let short = (h.lane == "express" || h.lane == "priority") && !h.yields;
        let left = match hist.expected(&h.owner) {
            // a short lane is hard-capped at its lease
            Some(e) if short => e.saturating_sub(elapsed).min(lease_left),
            Some(e) => e.saturating_sub(elapsed),
            None if short => lease_left,
            None => {
                from_history = false;
                lease_left
            }
        };
        secs += left;
    }
    let ahead = mine.unwrap_or(view.tickets.len());
    for t in view.tickets.iter().take(ahead) {
        match hist.expected(&t.owner) {
            Some(e) => secs += e,
            None => {
                from_history = false;
                secs += t.lease_min * 60;
            }
        }
    }
    Some(Eta { secs, from_history })
}

pub(super) fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------------------------
// Status and idle policy
// ---------------------------------------------------------------------------------------------

/// [`CardQueue::status`].
pub struct QueueStatus {
    /// The `card_queue` object of the engine endpoint.
    pub json: String,
    /// The state and the detail to show instead of the engine's own.
    pub show: Option<(&'static str, String)>,
    /// The queue's holder when it is not this server.
    pub other_holder: Option<String>,
    /// The place of this server's ticket in the line (1: next).
    pub position: Option<usize>,
    /// This server has the queue's lock.
    pub holds: bool,
    /// Other tickets in the queue.
    pub waiters: u64,
}

pub(super) fn closing_text(c: Closing) -> &'static str {
    if c.lost {
        "the card queue no longer lists this server as the holder"
    } else if c.stopping {
        "the server stops"
    } else {
        "the engine is parked"
    }
}

impl CardQueue {
    /// What the idle rules see: `active` requests run, `queued` wait for their turn.
    fn idle_facts(&self, g: &mut Inner, active: u64, queued: u64, hold: bool, idle_s: u64) -> IdleFacts {
        self.refresh_view(g, Duration::from_secs(2));
        let (waiters, waited_s) = g
            .view
            .others(&self.cfg.owner, std::process::id(), now_unix());
        IdleFacts {
            // a load that has begun or waits (a model switch from the engine endpoint included)
            // counts like a request
            active: active.saturating_add(g.wanted),
            queued,
            hold,
            // a lock that was broken from outside goes like an explicit park
            park: g.lost,
            waiters,
            idle_s,
            waited_s,
        }
    }

    /// The oldest waiting job has waited `--card-fair-max-wait`: no request may start until
    /// the card has gone back ([`max_wait_due`]).
    pub fn max_wait_due(&self, hold: bool) -> bool {
        let mut g = self.lock();
        let facts = self.idle_facts(&mut g, 0, 0, hold, 0);
        max_wait_due(g.member.state(), &facts, &self.cfg.limits)
    }

    /// What the idle rules see now, and their verdict: `active` requests run, `queued` wait for
    /// their turn.
    pub fn idle_verdict(&self, active: u64, queued: u64, hold: bool, idle_s: u64) -> Option<String> {
        let mut g = self.lock();
        let facts = self.idle_facts(&mut g, active, queued, hold, idle_s);
        if !idle_releases(g.member.state(), &facts, &self.cfg.limits) {
            return None;
        }
        let between = max_wait_due(g.member.state(), &facts, &self.cfg.limits);
        let (waiters, waited_s) = (facts.waiters, facts.waited_s);
        if g.lost {
            return Some("the queue no longer lists this server as the holder".into());
        }
        Some(
            match g.view.tickets.iter().find(|t| t.owner != self.cfg.owner) {
                Some(t) if waiters > 0 && between => format!(
                    "yielded the card to {} between two requests: it had waited {} s, the most --card-fair-max-wait allows",
                    t.owner, waited_s
                ),
                Some(t) if waiters > 0 => format!(
                    "yielded the card to {} (waiting {} s) after {idle_s} s idle",
                    t.owner, waited_s
                ),
                _ => format!("idle release after {idle_s} s with nobody waiting"),
            },
        )
    }

    pub(super) fn refresh_view(&self, g: &mut Inner, max_age: Duration) {
        if g.view_at.is_some_and(|t| t.elapsed() < max_age) {
            return;
        }
        g.view = QueueView::read(&self.cfg.dir, self.tool_v2);
        g.history = History::read(&self.cfg.dir);
        g.view_at = Some(Instant::now());
    }

    /// Where the server stands, for the engine endpoint and the clients that wait.
    pub fn status(&self, start_s: Option<f64>) -> QueueStatus {
        let mut g = self.lock();
        self.refresh_view(&mut g, Duration::from_secs(1));
        let pid = std::process::id();
        let now = now_unix();
        let mine = g.view.position_of(&self.cfg.owner, pid);
        let st = g.member.state();
        let eta = estimate(&g.view, &g.history, mine, now, start_s);
        let (waiters, waited) = g.view.others(&self.cfg.owner, pid, now);
        let holder = g.view.holder.as_ref().filter(|h| h.owner != self.cfg.owner);
        let jq = crate::json::quote_json;
        let mut out = format!(
            "{{\"enabled\":true,\"member\":{},\"owner\":{},\"lane\":{},\"waiters\":{waiters},\"oldest_wait_s\":{waited}",
            jq(state_name(st)),
            jq(&self.cfg.owner),
            jq(self.effective_lane().name()),
        );
        out.push_str(&format!(
            ",\"position\":{},\"eta_s\":{},\"eta_basis\":{}",
            mine.map_or("null".into(), |p| (p + 1).to_string()),
            eta.map_or("null".into(), |e| e.secs.to_string()),
            eta.map_or("null".into(), |e| jq(if e.from_history {
                "history"
            } else {
                "lease"
            })),
        ));
        match holder {
            Some(h) => out.push_str(&format!(
                ",\"holder\":{{\"owner\":{},\"note\":{},\"for_s\":{},\"lease_left_s\":{},\"lane\":{},\"stuck\":{},\"progress\":{}}}",
                jq(&h.owner),
                jq(&h.note),
                now.saturating_sub(h.since),
                h.lease_until.saturating_sub(now),
                jq(&h.lane),
                h.stuck,
                jq(&h.progress)
            )),
            None => out.push_str(",\"holder\":null"),
        }
        out.push_str(&format!(
            ",\"limits\":{{\"idle_yield_s\":{},\"fair_wait_s\":{},\"fair_pause_s\":{},\"idle_release_s\":{},\"fair_max_wait_s\":{}}}",
            self.cfg.limits.yield_s,
            self.cfg.limits.fair_s,
            self.cfg.limits.pause_s,
            self.cfg.limits.release_s,
            self.cfg.limits.max_wait_s
        ));
        if let Some(e) = &g.error {
            out.push_str(&format!(",\"last_error\":{}", jq(e)));
        }
        if let Some(r) = &g.stuck_reason {
            out.push_str(&format!(",\"stuck\":{}", jq(r)));
        }
        out.push('}');
        let show = match st {
            CsState::CsQueued => {
                let pos = mine.map_or("in the queue".to_string(), |p| {
                    format!("position {}", p + 1)
                });
                let about = match eta {
                    Some(e) if e.from_history => format!(", about {} s", e.secs),
                    Some(e) => format!(", at most about {} s (from leases)", e.secs),
                    None => String::from(", the card is STUCK: a person decides"),
                };
                let who = holder.map_or(String::new(), |h| format!("; {} has it", h.owner));
                Some(("queued", format!("waiting for the card, {pos}{about}{who}")))
            }
            CsState::CsStuck => Some((
                "stuck",
                format!(
                    "the engine was dropped but {}; the lock is kept and the release tried again",
                    g.stuck_reason.clone().unwrap_or_default()
                ),
            )),
            _ => None,
        };
        QueueStatus {
            json: out,
            show,
            other_holder: holder.map(|h| h.owner.clone()),
            position: mine.map(|p| p + 1),
            holds: g.member.holds_lock(),
            waiters,
        }
    }

    /// What a client is shown of the line: the position, the tickets and the holder.
    pub(super) fn line_of(&self, g: &Inner) -> (Option<usize>, usize, Option<String>) {
        (
            g.view.position_of(&self.cfg.owner, std::process::id()),
            g.view.tickets.len(),
            g.view.holder.as_ref().map(|h| h.owner.clone()),
        )
    }
}
