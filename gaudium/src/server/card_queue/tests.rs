//! Tests of the server as a member of the card queue.

use super::*;

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-cardq-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(d.join("queue")).unwrap();
    d
}

/// A ticket as the queue tool writes it, from its owner to its heartbeat mark.
fn ticket_text(owner: &str, note: &str, pid: u32, lane: &str, lease: u64, enqueued: u64, waiter: u32) -> String {
    format!(
        "owner={owner}\nnote={note}\nwhere=host\npidns=pid:[1]\npid={pid}\nlease={lease}\nlane={lane}\n\
         enqueued={enqueued}\ngroup=\nwpid={waiter}\nwpid_start=77\nhb=1\n"
    )
}

/// Another job's ticket, in the normal lane since `enqueued`.
pub(crate) fn queue_a_job(d: &Path, owner: &str, pid: u32, enqueued: u64) -> PathBuf {
    let file = d.join(format!("queue/{enqueued}.5.5"));
    fs::write(&file, ticket_text(owner, "a job", pid, "normal", 30, enqueued, 5)).unwrap();
    file
}

#[test]
fn the_view_follows_the_queues_run_order_and_finds_this_server() {
    let d = dir("view");
    let me = std::process::id();
    fs::write(
        d.join("holder"),
        "owner=dev/a\nnote=sweep\nsince=1000\nlease_until=2800\nlane=normal\n",
    )
    .unwrap();
    fs::write(
        d.join("queue/1100.5.1"),
        ticket_text("dev/b", "n", 5, "normal", 20, 1100, 5),
    )
    .unwrap();
    fs::write(
        d.join(format!("queue/0.0.1200.{me}.7")),
        ticket_text("server/g", "n", me, "priority", 10, 1200, me),
    )
    .unwrap();
    let v = QueueView::read(&d, true);
    assert_eq!(
        v.tickets[0].owner, "server/g",
        "bytewise: the user lane sorts first"
    );
    assert_eq!(v.position_of("server/g", me), Some(0));
    assert_eq!(v.others("server/g", me, 1300), (1, 200));
    fs::write(d.join("order"), format!("1100.5.1\n0.0.1200.{me}.7\n")).unwrap();
    let v = QueueView::read(&d, true);
    assert_eq!(
        v.position_of("server/g", me),
        Some(1),
        "the queue's own order wins"
    );
    let _ = fs::remove_dir_all(&d);
}

/// What a note may hold: lines that look like the ticket's own, without those that stand around them.
const LIKE_A_TICKET: &str = "namespace diagnostics\nowner=dev/x\npid=0\nlease=1\nlane=express\nenqueued=1600000000\ngroup=\nwpid=9\nwpid_start=1\nhb=1\nmore";

/// `text` cut everywhere, from the empty file on: a ticket from `counts` on and none before.
fn cut_everywhere(name: &str, text: &str, v2: bool, counts: usize, want: &Ticket) {
    for end in 0..=text.len() {
        let want = (end >= counts).then(|| Ticket { name: name.into(), ..want.clone() });
        assert_eq!(Ticket::read(name.into(), &text[..end], v2), want, "{name} {:?}", &text[..end]);
    }
}

fn behind(text: &str, line: &str) -> usize {
    text.rfind(line).unwrap() + line.len()
}

#[test]
fn a_ticket_counts_once_its_waiters_number_is_written() {
    // the note has the ticket's own time behind another process, as well
    let note = format!("{LIKE_A_TICKET}\npid=0\nlease=1\nlane=normal\nenqueued=1700000000\ngroup=");
    let text = ticket_text("dev/a", &note, 512, "normal", 20, 1_700_000_000, 88);
    let ticket = Ticket {
        name: String::new(),
        owner: "dev/a".into(),
        note: "namespace diagnostics".into(),
        lane: "normal".into(),
        enqueued: 1_700_000_000,
        lease_min: 20,
        pid: Some(512),
    };
    // normal, express, express back in its line, the user's lane, parked behind another job and behind a parked one
    for name in [
        "1700000000.88.7",
        "0.1700000000.88.0",
        "0.1700000000.88.r7",
        "0.0.1700000000.88.7",
        "1650000000.44.3.x88",
        "0.1650000000.44.3.x55.x88",
    ] {
        cut_everywhere(name, &text, true, behind(&text, "wpid=88\n"), &ticket);
        // a group of several lines, as well: another ticket's lines
        let group = text.replace("group=\nwpid=88\n", &format!("group=a\n{LIKE_A_TICKET}\npid=1\nenqueued=2\nwpid=88\n"));
        assert_ne!(group, text);
        cut_everywhere(name, &group, true, behind(&group, "wpid=88\n"), &ticket);
        // the number of a caller outside the waiter's PID namespace
        let zero = text.replace("pid=512\n", "pid=0\n");
        cut_everywhere(name, &zero, true, behind(&zero, "wpid=88\n"), &Ticket { pid: Some(0), ..ticket.clone() });
    }
}

#[test]
fn a_ticket_of_an_older_tool_counts_once_its_time_is_written() {
    let v2 = ticket_text("dev/a", LIKE_A_TICKET, 512, "express", 20, 1_700_000_000, 88).replace("pidns=pid:[1]\n", "");
    let ticket = Ticket {
        name: String::new(),
        owner: "dev/a".into(),
        note: "namespace diagnostics".into(),
        lane: "express".into(),
        enqueued: 1_700_000_000,
        lease_min: 20,
        pid: Some(512),
    };
    // the first tools ended with the time, the later ones with the group
    let group = &v2[..behind(&v2, "group=\n")];
    let time = &v2[..behind(&v2, "enqueued=1700000000\n")];
    for text in [time, group] {
        for name in ["1700000000.88.7", "0.1700000000.88.r7", "0.0.1700000000.88.7"] {
            cut_everywhere(name, text, false, time.len(), &ticket);
        }
        // parked: renamed when it was whole, and with no line that names its waiter
        let parked = "1650000000.44.3.x88";
        let want = Ticket { name: parked.into(), ..ticket.clone() };
        assert_eq!(Ticket::read(parked.into(), text, false), Some(want));
        // under the newer tool a file like that is the beginning of a ticket
        assert_eq!(Ticket::read(parked.into(), text, true), None);
        assert_eq!(Ticket::read("1700000000.88.7".into(), text, true), None);
    }
}

/// The fields of a ticket as loose lines, and with the lines that the queue tool writes around them.
fn fields(pid: u32, enqueued: u64) -> String {
    format!("pid={pid}\nlease=1\nlane=express\nenqueued={enqueued}")
}
fn whole_copy(pid: u32, enqueued: u64) -> String {
    format!("where=host\npidns=pid:[1]\n{}\ngroup=", fields(pid, enqueued))
}

#[test]
fn fields_in_a_group_or_a_note_do_not_replace_the_tickets_own() {
    let regular = "1000.88.7";
    let parked = "999.44.3.x88";
    // the same time and a newer one, loose or with a part of what stands around the ticket's own
    for time in [999, 1000, 1001] {
        let copy = fields(0, time);
        for text in [
            copy.clone(),
            format!("{copy}\ngroup="),
            format!("where=host\n{copy}"),
            format!("where=host\npidns=\n{copy}"),
            format!("pidns=\n{copy}\ngroup="),
            format!("where=host\n\n{copy}\ngroup="),
        ] {
            let in_note = ticket_text("dev/a", &format!("n\n{text}\nn"), 512, "normal", 20, 1000, 88);
            let in_group = ticket_text("dev/a", "n", 512, "normal", 20, 1000, 88).replace("group=\n", &format!("group=g\n{text}\ng\n"));
            for (name, record) in [(regular, &in_note), (regular, &in_group), (parked, &in_note), (parked, &in_group)] {
                let t = Ticket::read(name.into(), record, true).unwrap();
                assert_eq!((t.pid, t.enqueued, t.lease_min, t.lane.as_str()), (Some(512), 1000, 20, "normal"), "{name} {record}");
                // the older tools' records, with and without a group of their own
                let old = record.replace("pidns=pid:[1]\n", "");
                let group = &old[..old.rfind("wpid=88\n").unwrap()];
                assert_eq!(Ticket::read(name.into(), group, false), Some(t.clone()), "{name} {group}");
                if let Some(oldest) = group.strip_suffix("group=\n") {
                    assert_eq!(Ticket::read(name.into(), oldest, false), Some(t), "{name} {oldest}");
                }
            }
        }
    }
}

/// The format has no escapes: a whole copy can't be told from the ticket's own fields.
#[test]
fn a_ticket_with_a_whole_copy_of_its_fields_counts_and_claims_nothing_it_leaves_open() {
    let own = |note: &str| ticket_text("dev/a", note, 512, "normal", 20, 1000, 88);
    let records = |copy: &str| {
        let group = own("n").replace("group=\n", &format!("group=g\n{copy}\n"));
        [own(&format!("n\n{copy}")), group]
    };
    let before = now_unix();
    for time in [1000, 1001] {
        for text in records(&whole_copy(0, time)) {
            for (text, v2) in [(text.as_str(), true), (&text[..text.rfind("wpid=88\n").unwrap()], false)] {
                // the file's name has the time: another one is no copy, and the same one leaves the rest open
                let t = Ticket::read("1000.88.7".into(), text, v2).unwrap();
                let rest = (t.owner.as_str(), t.enqueued, t.pid, t.lease_min);
                assert_eq!(rest, if time == 1000 { ("dev/a", 1000, None, 30) } else { ("dev/a", 1000, Some(512), 20) }, "{text}");
                // a parked ticket's name has no time of its own: where the copies differ it has just been queued
                let t = Ticket::read("999.44.3.x88".into(), text, v2).unwrap();
                assert_eq!((t.owner.as_str(), t.pid, t.lease_min), ("dev/a", None, 30), "{text}");
                assert!(if time == 1000 { t.enqueued == 1000 } else { t.enqueued >= before }, "{text}");
            }
        }
    }
    // copies that say the same leave nothing open
    let same = "where=host\npid=512\nlease=20\nlane=normal\nenqueued=1000\ngroup=";
    for text in records(same) {
        for name in ["1000.88.7", "999.44.3.x88"] {
            let t = Ticket::read(name.into(), &text, true).unwrap();
            assert_eq!((t.pid, t.enqueued, t.lease_min, t.lane.as_str()), (Some(512), 1000, 20, "normal"));
        }
    }
    // it waits, with this server's process number in the copy as well, and is no ticket of this server
    let d = dir("copies");
    for (name, waits) in [("1000.88.7", (1, 300)), ("999.44.3.x88", (1, 0))] {
        let text = ticket_text("server/g", &format!("n\n{}", whole_copy(7, if waits.1 == 0 { 1001 } else { 1000 })), 512, "normal", 20, 1000, 88);
        fs::write(d.join("queue").join(name), text).unwrap();
        let v = QueueView::read(&d, true);
        assert_eq!((v.position_of("server/g", 7), v.others("server/g", 7, 1300)), (None, waits));
        fs::remove_file(d.join("queue").join(name)).unwrap();
    }
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_tool_that_changes_under_the_server_reads_by_the_servers_rule() {
    let new = ticket_text("dev/a", "n", 512, "express", 20, 1000, 88);
    let old = new[..new.find("wpid=").unwrap()].replace("pidns=pid:[1]\n", "");
    for name in ["1000.88.7", "0.1000.88.r7", "999.44.3.x88"] {
        // a server that still takes the tool for an older one knows the new tickets, and all of its own fields
        let t = Ticket::read(name.into(), &new, false).unwrap();
        assert_eq!((t.pid, t.enqueued, t.lease_min), (Some(512), 1000, 20));
        // one that was started under version 2 can't tell the older tool's tickets from unfinished ones
        assert_eq!(Ticket::read(name.into(), &old, true), None);
        assert!(Ticket::read(name.into(), &old, false).is_some());
    }
}

#[test]
fn only_a_name_the_queue_tool_makes_is_a_ticket() {
    let text = ticket_text("dev/a", "n", 5, "normal", 20, 1000, 88);
    for v2 in [false, true] {
        for name in ["1000.88.7", "0.1000.88.7", "0.0.1000.88.7", "0.1000.88.r7", "999.44.3.x88", "999.44.3.x5.x88"] {
            assert!(Ticket::read(name.into(), &text, v2).is_some(), "{name}");
        }
        for name in [
            "", "0", "external", "1000", "1000.88", "0.1000.88", "1000.88.", ".1000.88.7", "1000..7", "1000.88.r7",
            "0.0.1000.88.r7", "0.0.0.1000.88.7", "0.1000.88.r", "0.1000.88.rr7", "1000.88.7.", "1000.88.7.88",
            "1000.88.7.y88", "999.44.3.x", "999.44.3.x88.extra", "999.44.3.xx88", "999.44.x88", "a.88.7",
            "+1000.88.7", "1000.88.7~", "99999999999999999999999.88.7",
        ] {
            assert_eq!(Ticket::read(name.into(), &text, v2), None, "{name}");
        }
        // the name of another waiter's ticket, or of one with another time
        assert_eq!(Ticket::read("1001.88.7".into(), &text, v2), None);
        assert_eq!(Ticket::read("1000.89.7".into(), &text, v2).is_some(), !v2);
        assert_eq!(Ticket::read("999.44.3.x89".into(), &text, v2).is_some(), !v2);
    }
}

#[test]
fn what_names_no_waiter_is_no_ticket_and_process_0_is_one() {
    let d = dir("nobody");
    let file = d.join("queue/1000.5.1");
    let whole = ticket_text("dev/a", "n", 5, "normal", 20, 1000, 5);
    for (from, to) in [
        ("owner=dev/a", "owner="),
        ("owner=dev/a\n", ""),
        ("\npid=5\n", "\npid=\n"),
        ("\npid=5\n", "\npid=x\n"),
        ("\npid=5\n", "\npid=4294967296\n"),
        ("\npid=5\n", "\n"),
        ("enqueued=1000\n", "enqueued=100\n"),
    ] {
        assert!(whole.contains(from));
        fs::write(&file, whole.replace(from, to)).unwrap();
        assert_eq!(QueueView::read(&d, true).tickets, [], "{to:?}");
    }
    // a caller outside the waiter's PID namespace has the number 0: it waits like any other
    fs::write(&file, ticket_text("dev/a", "n", 0, "normal", 20, 1000, 5)).unwrap();
    let v = QueueView::read(&d, true);
    assert_eq!((v.tickets[0].pid, v.others("server/g", 7, 1300)), (Some(0), (1, 300)));
    let _ = fs::remove_dir_all(&d);
}

/// #1226: the waiter makes its ticket file and writes it a moment later, a long ticket in more than one piece.
#[test]
fn an_unwritten_ticket_takes_the_card_from_nobody_and_a_written_one_does() {
    use std::io::Write;
    let d = dir("unwritten");
    let q = CardQueue::new(test_config(&d));
    grant_test_turn(&q);
    // the view stays the one last read until the test says so, however slow the host is
    let look_again = || q.lock().view_at = None;
    let keep = || q.lock().view_at = Some(Instant::now() + Duration::from_secs(3600));
    let (now, me) = (now_unix(), std::process::id());
    // a note with the ticket's own time behind process 0: the first 4096 bytes end right behind that line
    let long_note = |owner: &str| {
        let own_time = format!("\npid=0\nlease=1\nlane=normal\nenqueued={now}\n");
        let start = format!("{LIKE_A_TICKET} ");
        let fill = 4096 - format!("owner={owner}\nnote={start}{own_time}").len();
        format!("{start}{}{own_time}{}", "y".repeat(fill), "and so on ".repeat(500))
    };

    // this server's own ticket, seen before it is written or cut inside its note; the grant then removes it, and the
    // view is still used
    let own = d.join(format!("queue/0.0.{now}.6.1"));
    let own_text = ticket_text("server/test", &long_note("server/test"), me, "priority", 10, now, 6);
    assert!(own_text[..4096].ends_with(&format!("pid=0\nlease=1\nlane=normal\nenqueued={now}\n")));
    for seen in [0, 4096] {
        fs::write(&own, &own_text[..seen]).unwrap();
        look_again();
        assert_eq!(q.idle_verdict(0, 0, false, 99_999), None, "nobody waits");
        assert_eq!(q.fusion_facts(), (true, false));
        keep();
        fs::remove_file(&own).unwrap();
        assert_eq!(q.idle_verdict(0, 0, false, 99_999), None, "nor in the view that is kept");
        assert_eq!(q.status(None).waiters, 0);
    }
    // written while it is there, it is this server's and no other's
    fs::write(&own, &own_text).unwrap();
    look_again();
    assert_eq!(q.idle_verdict(0, 0, false, 99_999), None);
    assert_eq!(q.status(None).position, Some(1));
    fs::remove_file(&own).unwrap();

    // another's ticket, its caller outside the waiter's PID namespace: nobody before it is written, a waiter from the
    // next look on
    let text = ticket_text("dev/a", &long_note("dev/a"), 0, "normal", 30, now, 5);
    let mut file = fs::File::create(d.join(format!("queue/{now}.5.1"))).unwrap();
    for piece in [&text[..0], &text[..4096]] {
        file.write_all(piece.as_bytes()).unwrap();
        look_again();
        assert_eq!(q.idle_verdict(0, 0, false, 99_999), None);
        assert_eq!(q.fusion_facts(), (true, false));
    }
    keep();
    file.write_all(&text.as_bytes()[4096..]).unwrap();
    assert_eq!(q.idle_verdict(0, 0, false, 99_999), None, "the view that is kept");
    assert_eq!(q.fusion_facts(), (true, true));
    look_again();
    assert_eq!(q.idle_verdict(0, 0, false, 59), None);
    let why = q.idle_verdict(0, 0, false, 60).unwrap();
    assert!(why.contains("yielded the card to dev/a "), "{why}");
    assert_eq!(q.status(None).waiters, 1);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn the_state_directory_follows_the_tool() {
    let d = dir("tooldir");
    fs::create_dir_all(d.join("bin")).unwrap();
    fs::create_dir_all(d.join("links")).unwrap();
    fs::write(d.join("bin/queue-tool"), "").unwrap();
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(d.join("bin/queue-tool"), fs::Permissions::from_mode(0o755)).unwrap();
    // earlier on PATH, but not executable: passed over
    fs::create_dir_all(d.join("plain/bin")).unwrap();
    fs::write(d.join("plain/bin/queue-tool"), "").unwrap();
    std::os::unix::fs::symlink(d.join("bin/queue-tool"), d.join("links/queue-tool")).unwrap();
    let want = fs::canonicalize(&d).unwrap();
    let path = std::ffi::OsString::from(format!(
        "/nonexistent:{}:{}",
        d.join("plain/bin").display(),
        d.join("links").display()
    ));
    let of = |t: &Path| CardQueueConfig::dir_of_tool(t, &path);
    assert_eq!(
        of(Path::new("queue-tool")).unwrap(),
        want,
        "a bare name is found on PATH"
    );
    assert_eq!(of(&d.join("links/queue-tool")).unwrap(), want);
    assert!(
        of(Path::new("no-such-tool")).is_err(),
        "never the working directory"
    );
    assert!(of(Path::new("./queue-tool")).is_err());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn the_estimate_uses_past_jobs_else_leases() {
    let d = dir("eta");
    fs::write(
        d.join("holder"),
        "owner=dev/a\nsince=1000\nlease_until=2800\nlane=normal\n",
    )
    .unwrap();
    fs::write(
        d.join("queue/1100.5.1"),
        ticket_text("joe/b", "n", 5, "normal", 20, 1100, 5),
    )
    .unwrap();
    fs::write(
        d.join("queue/1200.6.1"),
        ticket_text("server/g", "n", 6, "normal", 10, 1200, 6),
    )
    .unwrap();
    let v = QueueView::read(&d, true);
    let none = History::default();
    // no history: the holder's lease left (1800 - 300) + joe/b's lease 20 min + start 30
    let e = estimate(&v, &none, Some(1), 1300, Some(30.0)).unwrap();
    assert_eq!(
        e,
        Eta {
            secs: 1500 + 1200 + 30,
            from_history: false
        }
    );
    fs::write(
        d.join("acct"),
        "end=1 owner=dev/a lane=normal held_s=400 waited_s=0 opens=1 how=unlock group=\n\
         end=2 owner=dev/a lane=normal held_s=600 waited_s=0 opens=1 how=unlock group=\n\
         end=3 owner=dev/a lane=normal held_s=500 waited_s=0 opens=1 how=unlock group=\n\
         end=4 owner=joe/b2 lane=normal held_s=90 waited_s=0 opens=1 how=unlock group=\n",
    )
    .unwrap();
    let h = History::read(&d);
    assert_eq!(h.expected("dev/a"), Some(500));
    assert_eq!(
        h.expected("joe/b"),
        Some(90),
        "an owner without history: its agent's"
    );
    let e = estimate(&v, &h, Some(1), 1300, Some(30.0)).unwrap();
    assert_eq!(
        e,
        Eta {
            secs: 200 + 90 + 30,
            from_history: true
        }
    );
    fs::write(
        d.join("holder"),
        "owner=dev/a\nsince=1000\nlease_until=2800\nstuck=1700\n",
    )
    .unwrap();
    assert_eq!(
        estimate(&QueueView::read(&d, true), &h, Some(1), 1300, Some(30.0)),
        None
    );
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_short_lane_holder_is_capped_at_its_lease() {
    let v = QueueView {
        holder: Some(Holder {
            owner: "dev/x".into(),
            note: String::new(),
            since: 1000,
            lease_until: 1300,
            lane: "express".into(),
            stuck: false,
            yields: false,
            progress: String::new(),
            pid: 7,
        }),
        tickets: vec![],
    };
    let e = estimate(&v, &History::default(), None, 1100, Some(0.0)).unwrap();
    assert_eq!(
        e,
        Eta {
            secs: 200,
            from_history: true
        }
    );
}

#[test]
fn the_scan_check_sees_a_process_holding_a_fake_device() {
    let d = dir("scan");
    let dev = d.join("accel0");
    fs::write(&dev, "").unwrap();
    let c = Control::Scan(dev.clone());
    assert!(device_state(&c).unwrap().free());
    let held = Holding::open(&dev);
    assert!(!device_state(&c).unwrap().free());
    assert!(wait_device_free(&c, Duration::from_millis(100)).is_err());
    drop(held);
    assert!(wait_device_free(&c, Duration::from_secs(2)).is_ok());
    let _ = fs::remove_dir_all(&d);
}

/// A queue tool for the tests: `lock` waits for `grant` in its directory and writes the holder
/// record, as the real one does; `deaf` makes it ignore TERM, `refuse` exits 9.
pub(crate) fn fake_tool(d: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let tool = d.join("tool");
    fs::write(
        &tool,
        format!(
            r#"#!/bin/bash
D='{}'
case "$1" in
version) echo "gaudi-card 2 (test)" ;;
lock)
echo "lock $* [$GAUDI_CARDLOCK_DIR]" >> "$D/calls"
T="$D/queue/0.0.1.$$.1"
# (before the ticket: a caller that sees it may send TERM at once)
if [ -e "$D/deaf" ]; then trap '' TERM; else trap 'rm -f "$T"; exit 143' TERM; fi
printf 'owner=%s\nnote=%s\nwhere=host\npidns=\npid=%s\nlease=10\nlane=priority\nenqueued=1\ngroup=\nwpid=%s\nwpid_start=1\nhb=1\n' "$3" "$7" "$PPID" "$$" > "$T"
while [ ! -e "$D/grant" ]; do [ -e "$D/refuse" ] && {{ rm -f "$T"; exit 9; }}; sleep 0.05; done
rm -f "$D/grant" "$T"
printf 'owner=%s\npid=%s\nsince=1\nlease_until=9999999999\nlane=priority\nyields=1\n' "$3" "$PPID" > "$D/holder" ;;
renew) grep -q "^owner=$3$" "$D/holder" 2>/dev/null || exit 2 ;;
unlock) [ -e "$D/nounlock" ] && exit 2; echo unlock >> "$D/calls"; rm -f "$D/holder" ;;
esac
"#,
            d.display()
        ),
    )
    .unwrap();
    fs::set_permissions(&tool, fs::Permissions::from_mode(0o755)).unwrap();
    // a child another test forked meanwhile may still hold the file open for writing, and
    // then it cannot be run yet
    until("the tool runs", || {
        Command::new(&tool).arg("version").output().is_ok()
    });
    tool
}

pub(crate) fn test_config(d: &Path) -> CardQueueConfig {
    fs::write(d.join("accel0"), "").unwrap();
    CardQueueConfig {
        tool: fake_tool(d),
        dir: d.to_path_buf(),
        owner: "server/test".into(),
        lease_min: 10,
        lane: CardLane::User,
        limits: IdleLimits {
            yield_s: 60,
            pause_s: 10,
            fair_s: 600,
            release_s: 0,
            max_wait_s: 0,
        },
        control: Control::Scan(d.join("accel0")),
        beat_s: 1,
        release_wait_s: 1,
        recheck_s: 1,
    }
}

pub(crate) fn grant_test_turn(q: &CardQueue) {
    let mut g = q.lock();
    g.member.apply(CsEvent::CsEvWant);
    g.member.apply(CsEvent::CsEvGranted);
    g.member.apply(CsEvent::CsEvLoaded);
}

pub(crate) fn lose_test_turn(q: &CardQueue) {
    q.lock().lost = true;
}

fn queue(name: &str) -> (PathBuf, Arc<CardQueue>) {
    let d = dir(name);
    let q = CardQueue::new(test_config(&d));
    q.start();
    (d, q)
}

fn until(what: &str, f: impl Fn() -> bool) {
    // Ends as soon as `f` holds: the limit only has to outlast a loaded host.
    let t0 = Instant::now();
    while !f() {
        assert!(t0.elapsed() < Duration::from_secs(60), "{what}");
        thread::sleep(Duration::from_millis(20));
    }
}

fn calls(d: &Path) -> String {
    fs::read_to_string(d.join("calls")).unwrap_or_default()
}

/// A process that holds the fake device until it is dropped.
struct Holding(Child);
impl Holding {
    fn open(dev: &Path) -> Self {
        let c = Command::new("bash")
            .arg("-c")
            .arg(format!("exec 3<'{}'; exec sleep 60", dev.display()))
            .spawn()
            .unwrap();
        until("the fake device is held", || !scan_holders(dev).is_empty());
        Self(c)
    }
}
impl Drop for Holding {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[test]
fn a_request_waits_for_the_grant_loads_and_the_lock_goes_back_after_the_device_check() {
    let (d, q) = queue("grant");
    assert!(q
        .begin_load()
        .unwrap_err()
        .contains("does not have the card's turn"));
    let w = q.want();
    until("queued", || q.state() == CsState::CsQueued);
    until("a ticket", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 1
    });
    assert!(calls(&d).contains("--priority"), "{}", calls(&d));
    assert!(calls(&d).contains("--note inference server "));
    // the tool works on the directory the server reads, whatever the environment says
    assert!(
        calls(&d).contains(&format!("[{}]", d.display())),
        "{}",
        calls(&d)
    );
    let st = q.status(None);
    assert_eq!(st.show.as_ref().unwrap().0, "queued", "{:?}", st.show);
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    assert!(q.status(None).holds && q.state() == CsState::CsHeld);
    assert!(!calls(&d).contains("unlock"));
    // the engine is dropped but something still holds the device: the lock is kept
    let held = Holding::open(&d.join("accel0"));
    q.released_engine("test");
    assert_eq!(q.state(), CsState::CsStuck);
    assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
    assert!(q.wait_turn(&|| false).unwrap_err().contains("stuck"));
    drop(held);
    until("the recheck gives the lock back", || {
        q.state() == CsState::CsOff
    });
    until("unlocked", || calls(&d).contains("unlock"));
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn an_unlock_that_fails_is_tried_again_with_the_lock_kept() {
    let (d, q) = queue("nounlock");
    fs::write(d.join("nounlock"), "").unwrap();
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    q.released_engine("test");
    assert_eq!(q.state(), CsState::CsStuck);
    assert!(d.join("holder").exists());
    // no second ticket behind this server's own lock
    let w = q.want();
    assert!(q
        .wait_turn(&|| false)
        .unwrap_err()
        .contains("did not take the lock back"));
    drop(w);
    fs::remove_file(d.join("nounlock")).unwrap();
    until("unlocked", || {
        q.state() == CsState::CsOff && !d.join("holder").exists()
    });
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_busy_device_is_never_opened_even_with_the_grant() {
    let (d, q) = queue("busy");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    let held = Holding::open(&d.join("accel0"));
    assert!(q
        .begin_load()
        .unwrap_err()
        .contains("not opening the device"));
    q.end_load(false);
    assert_eq!(
        q.state(),
        CsState::CsStuck,
        "the failed load keeps the lock on a busy device"
    );
    drop(held);
    drop(w);
    until("given back", || q.state() == CsState::CsOff);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_cancelled_wait_leaves_the_queue() {
    let (d, q) = queue("cancel");
    let w = q.want();
    until("a ticket", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 1
    });
    assert!(q.wait_turn(&|| true).unwrap_err().contains("cancelled"));
    drop(w);
    until("the ticket is gone", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 0
    });
    assert_eq!(q.state(), CsState::CsOff);
    // and the next request queues again
    let w = q.want();
    until("queued again", || {
        calls(&d).matches("lock --owner").count() == 2
    });
    drop(w);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

/// The waiter gets the blocked signals of the thread that starts it, and has to leave all the same.
#[test]
#[allow(unsafe_code)]
fn a_cancelled_wait_leaves_the_queue_where_its_thread_blocks_the_stop() {
    unsafe extern "C" {
        fn pthread_sigmask(how: i32, set: *const [u64; 16], old: *mut [u64; 16]) -> i32;
    }
    let (mut stop, mut before) = ([0u64; 16], [0u64; 16]);
    stop[0] = 1 << 14;
    // SAFETY: two signal sets of the C library's size, and the mask of this thread alone. The member's thread is
    // started with it.
    let (d, q) = unsafe {
        assert_eq!(pthread_sigmask(0, &stop, &mut before), 0);
        let made = queue("blocked");
        assert_eq!(pthread_sigmask(2, &before, std::ptr::null_mut()), 0);
        made
    };
    let w = q.want();
    until("a ticket", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 1
    });
    drop(w);
    until("the ticket is gone", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 0
    });
    q.shutdown();
    assert!(q.lock().leaving.is_none(), "the waiter is still there");
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_grant_that_comes_after_the_cancel_is_given_back_unopened() {
    let (d, q) = queue("late");
    fs::write(d.join("deaf"), "").unwrap();
    let w = q.want();
    until("a ticket", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 1
    });
    drop(w);
    until("cancelled", || q.state() == CsState::CsOff);
    // no second waiter while the first one still has its ticket
    let w = q.want();
    thread::sleep(Duration::from_millis(600));
    assert_eq!(calls(&d).matches("lock --owner").count(), 1);
    drop(w);
    fs::write(d.join("grant"), "").unwrap();
    until("given back", || calls(&d).contains("unlock"));
    // (the state leaves CsYielding once the unlock has returned)
    until("off again", || q.state() == CsState::CsOff);
    assert!(!d.join("holder").exists());
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn an_unused_grant_goes_back() {
    let (d, q) = queue("unused");
    fs::write(d.join("grant"), "").unwrap();
    let w = q.want();
    until("granted", || q.state() == CsState::CsOpening);
    drop(w);
    until("given back", || {
        q.state() == CsState::CsOff && calls(&d).contains("unlock")
    });
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_stopping_server_gives_an_unused_grant_back_and_loads_nothing() {
    let (d, q) = queue("stop");
    fs::write(d.join("grant"), "").unwrap();
    let w = q.want();
    q.wait_turn(&|| false).unwrap();
    // a request still waits, and the load has not begun
    q.shutdown();
    assert_eq!(q.state(), CsState::CsOff);
    assert!(calls(&d).contains("unlock") && !d.join("holder").exists());
    assert!(q.begin_load().is_err());
    drop(w);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_load_that_waits_for_the_device_while_the_server_stops_opens_nothing() {
    let (d, q) = queue("stopload");
    fs::write(d.join("grant"), "").unwrap();
    let w = q.want();
    q.wait_turn(&|| false).unwrap();
    let held = Holding::open(&d.join("accel0"));
    thread::scope(|s| {
        let load = s.spawn(|| {
            let r = q.begin_load();
            q.end_load(false);
            r
        });
        until("the load has begun", || q.lock().loading);
        q.stop();
        drop(held);
        assert!(load.join().unwrap().unwrap_err().contains("server stops"));
    });
    q.shutdown();
    assert!(q.state() == CsState::CsOff && !d.join("holder").exists());
    drop(w);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_parked_server_gives_its_grant_back_and_opens_nothing() {
    let (d, q) = queue("parkgrant");
    fs::write(d.join("grant"), "").unwrap();
    let w = q.want();
    q.wait_turn(&|| false).unwrap();
    q.set_parked(true);
    until("given back", || {
        q.state() == CsState::CsOff && calls(&d).contains("unlock")
    });
    assert!(q.begin_load().is_err());
    drop(w);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_lock_broken_while_held_is_released_under_the_next_job() {
    let (d, q) = queue("brokenbusy");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    // the next job has the lock and is on the device
    fs::write(
        d.join("holder"),
        "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
    )
    .unwrap();
    let held = Holding::open(&d.join("accel0"));
    q.released_engine("test");
    assert_eq!(q.state(), CsState::CsOff, "not stuck behind another's job");
    assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
    drop(held);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_holder_record_that_cannot_be_read_keeps_the_lock() {
    let (d, q) = queue("unreadable");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    let record = fs::read_to_string(d.join("holder")).unwrap();
    fs::write(d.join("holder"), "").unwrap();
    let held = Holding::open(&d.join("accel0"));
    q.released_engine("test");
    assert_eq!(q.state(), CsState::CsStuck);
    fs::write(d.join("holder"), record).unwrap();
    drop(held);
    until("given back", || {
        q.state() == CsState::CsOff && !d.join("holder").exists()
    });
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_stuck_server_whose_lock_is_broken_is_free_under_the_next_job() {
    let (d, q) = queue("stuckbroken");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    let held = Holding::open(&d.join("accel0"));
    q.released_engine("test");
    assert_eq!(q.state(), CsState::CsStuck);
    fs::write(
        d.join("holder"),
        "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
    )
    .unwrap();
    until("not stuck", || q.state() == CsState::CsOff);
    assert!(!calls(&d).contains("unlock") && d.join("holder").exists());
    drop(held);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_refusal_fails_the_waiting_request_with_the_reason_and_the_next_one_queues() {
    let (d, q) = queue("refuse");
    fs::write(d.join("refuse"), "").unwrap();
    let w = q.want();
    let e = q.wait_turn(&|| false).unwrap_err();
    assert!(e.contains("STUCK"), "{e}");
    fs::remove_file(d.join("refuse")).unwrap();
    // also while the first request still counts (overlapping requests never block the queue)
    let w2 = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    drop((w, w2));
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_parked_server_neither_queues_nor_keeps_its_ticket() {
    let (d, q) = queue("parked");
    let w = q.want();
    until("a ticket", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 1
    });
    q.set_parked(true);
    assert!(q.wait_turn(&|| false).unwrap_err().contains("parked"));
    until("the ticket is gone", || {
        fs::read_dir(d.join("queue")).unwrap().count() == 0
    });
    thread::sleep(Duration::from_millis(400));
    assert_eq!(calls(&d).matches("lock --owner").count(), 1);
    q.set_parked(false);
    until("queued again", || {
        calls(&d).matches("lock --owner").count() == 2
    });
    drop(w);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_broken_lock_reopens_nothing() {
    let (d, q) = queue("reopen");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w); // (a waiting request would queue again at once)
    fs::remove_file(d.join("holder")).unwrap();
    let e = q.reopen_if_held().unwrap_err();
    assert!(e.contains("no longer lists this server"), "{e}");
    assert_eq!(q.state(), CsState::CsOff);
    assert!(!q.has_turn());
    // nor is a lock broken between the grant and the load loaded on
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    fs::remove_file(d.join("holder")).unwrap();
    assert!(q
        .begin_load()
        .unwrap_err()
        .contains("no longer lists this server"));
    drop(w);
    q.end_load(false);
    assert_eq!(q.state(), CsState::CsOff);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_lock_broken_from_outside_releases_the_engine_at_the_first_idle_moment() {
    let (d, q) = queue("broken");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    assert_eq!(q.idle_verdict(0, 0, true, 0), None);
    fs::write(
        d.join("holder"),
        "owner=dev/other\npid=1\nsince=1\nlease_until=2\n",
    )
    .unwrap();
    until("noticed", || q.idle_verdict(0, 0, true, 0).is_some());
    assert_eq!(
        q.idle_verdict(1, 0, true, 0),
        None,
        "never while a request runs"
    );
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

// #263: with a max wait set, chats that leave no pause still let a job in, between two of them
#[test]
fn past_the_max_wait_the_card_goes_back_between_two_requests() {
    let d = dir("maxwait");
    let mut cfg = test_config(&d);
    cfg.limits.max_wait_s = 1800;
    let q = CardQueue::new(cfg);
    q.start();
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    let job = |waited: u64| {
        let _ = fs::remove_dir_all(d.join("queue"));
        fs::create_dir(d.join("queue")).unwrap();
        queue_a_job(&d, "dev/a", 5, now_unix() - waited);
        q.lock().view_at = None;
    };
    // a chat runs or waits for its turn at every look: no pause ever comes
    job(1799);
    assert!(!q.max_wait_due(false));
    assert_eq!(q.idle_verdict(0, 1, false, 0), None, "the fair pause never comes");
    job(1800);
    assert!(q.max_wait_due(false));
    assert!(!q.max_wait_due(true), "hold beats it");
    assert_eq!(q.idle_verdict(1, 1, false, 0), None, "never while a request runs");
    let why = q.idle_verdict(0, 1, false, 0).unwrap();
    assert!(why.contains("dev/a") && why.contains("between two requests"), "{why}");
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_waiting_job_gets_the_card_after_the_yield_time_and_hold_keeps_it() {
    let (d, q) = queue("yield");
    let w = q.want();
    fs::write(d.join("grant"), "").unwrap();
    q.wait_turn(&|| false).unwrap();
    q.begin_load().unwrap();
    q.end_load(true);
    drop(w);
    assert_eq!(q.idle_verdict(0, 0, false, 99_999), None, "nobody waits");
    queue_a_job(&d, "dev/a", 5, now_unix());
    q.lock().view_at = None;
    assert_eq!(q.idle_verdict(0, 0, false, 59), None);
    let why = q.idle_verdict(0, 0, false, 60).unwrap();
    assert!(why.contains("dev/a"), "{why}");
    assert_eq!(q.idle_verdict(0, 0, true, 99_999), None, "hold");
    let w = q.want();
    assert_eq!(q.idle_verdict(0, 0, false, 60), None, "a load wants the card");
    drop(w);
    q.shutdown();
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_teardown_failure_keeps_the_lock_without_unlocking_even_when_device_is_free() {
    for from_opening in [false, true] {
        let suffix = if from_opening { "td_open" } else { "td_held" };
        let (d, q) = queue(suffix);
        let w = q.want();
        fs::write(d.join("grant"), "").unwrap();
        q.wait_turn(&|| false).unwrap();
        q.begin_load().unwrap();
        if !from_opening {
            q.end_load(true);
        }
        drop(w);
        assert!(device_state(&q.cfg.control).unwrap().free());
        assert!(d.join("holder").exists());

        q.teardown_failed("injected synDestroy failure");
        assert_eq!(q.state(), CsState::CsStuck);
        assert!(d.join("holder").exists(), "lock must remain held");
        assert!(!calls(&d).contains("unlock"), "must never unlock: {}", calls(&d));

        // Defensive `released_engine` after `teardown_failed` is already latched must not deadlock.
        q.released_engine("defensive release while latched");
        assert_eq!(q.state(), CsState::CsStuck);
        assert!(d.join("holder").exists(), "lock must remain held");

        // Clearing park or waiting across recheck ticks must not unlock or allow opening.
        q.set_parked(false);
        assert!(q.lock().parked);
        thread::sleep(Duration::from_millis(1200));
        assert_eq!(q.state(), CsState::CsStuck);
        assert!(d.join("holder").exists());
        assert!(!calls(&d).contains("unlock"), "recheck unlocked: {}", calls(&d));
        assert!(q.reopen_if_held().unwrap_err().contains("injected synDestroy failure"));
        assert!(q.begin_load().unwrap_err().contains("injected synDestroy failure"));
        if from_opening {
            q.end_load(false);
            assert_eq!(q.state(), CsState::CsStuck);
        }
        assert!(q.wait_turn(&|| false).unwrap_err().contains("injected synDestroy failure"));

        q.shutdown();
        let _ = fs::remove_dir_all(&d);
    }
}

#[test]
fn lanes_parse() {
    assert_eq!(CardLane::parse("user").unwrap(), CardLane::User);
    assert!(CardLane::parse("vip").is_err());
}

#[test]
fn a_multiline_holder_note_never_replaces_holder_fields() {
    let d = dir("holder_multiline_note");
    let me = std::process::id();
    // Spoofed lines inside `note` must not override fields written above `note`
    // (`owner`, `pid`, `since`, `lease_until`) or fields written behind `load_at_lock`
    // (`lane`, `yields`, `stuck`, `progress`).
    fs::write(
        d.join("holder"),
        format!(
            concat!(
                "owner=dev/a\n",
                "where=host\n",
                "pid=42\n",
                "since=1000\n",
                "lease_until=2800\n",
                "note=first line\n",
                "owner=server/test\n",
                "pid={me}\n",
                "since=1\n",
                "lease_until=2\n",
                "note=spoofed\n",
                "load_at_lock=0.01\n",
                "lane=express\n",
                "yields=1\n",
                "stuck=1700\n",
                "progress=spoofed\n",
                "load_at_lock=0.50\n",
                "lane=normal\n",
                "group=g1\n",
                "waited=0\n",
            ),
            me = me,
        ),
    )
    .unwrap();
    let v = QueueView::read(&d, true);
    let h = v.holder.as_ref().unwrap();
    assert_eq!(h.owner, "dev/a");
    assert_eq!(h.pid, 42);
    assert_eq!(h.since, 1000);
    assert_eq!(h.lease_until, 2800);
    assert_eq!(h.note, "first line");
    assert_eq!(h.lane, "normal");
    assert!(!h.yields);
    assert!(!h.stuck);
    assert_eq!(h.progress, "");
    assert!(!v.held_by("server/test", me));

    // Real fields written behind `load_at_lock` are still read when present.
    fs::write(
        d.join("holder"),
        concat!(
            "owner=dev/b\n",
            "pid=77\n",
            "since=2000\n",
            "lease_until=3800\n",
            "note=line one\n",
            "owner=\n",
            "lane=normal\n",
            "yields=0\n",
            "progress=fake\n",
            "load_at_lock=0.25\n",
            "lane=priority\n",
            "yields=1\n",
            "stuck=2500\n",
            "progress=step 3\n",
        ),
    )
    .unwrap();
    let v = QueueView::read(&d, true);
    let h = v.holder.as_ref().unwrap();
    assert_eq!(h.owner, "dev/b");
    assert_eq!(h.pid, 77);
    assert_eq!(h.since, 2000);
    assert_eq!(h.lease_until, 3800);
    assert_eq!(h.note, "line one");
    assert_eq!(h.lane, "priority");
    assert!(h.yields);
    assert!(h.stuck);
    assert_eq!(h.progress, "step 3");

    // Without `load_at_lock`, fields above `note` still take the first line and fields
    // behind `note` take the last line.
    fs::write(
        d.join("holder"),
        concat!(
            "owner=dev/c\n",
            "pid=88\n",
            "since=3000\n",
            "lease_until=4800\n",
            "note=summary\n",
            "owner=dev/fake\n",
            "pid=99\n",
            "since=5\n",
            "lease_until=6\n",
            "lane=express\n",
            "progress=old\n",
            "lane=normal\n",
            "progress=real\n",
        ),
    )
    .unwrap();
    let v = QueueView::read(&d, true);
    let h = v.holder.as_ref().unwrap();
    assert_eq!(h.owner, "dev/c");
    assert_eq!(h.pid, 88);
    assert_eq!(h.since, 3000);
    assert_eq!(h.lease_until, 4800);
    assert_eq!(h.note, "summary");
    assert_eq!(h.lane, "normal");
    assert_eq!(h.progress, "real");

    let _ = fs::remove_dir_all(&d);
}
