//! Tests of the card lock of a machine without a queue.

use super::*;
use crate::engine::test_dir::TestDir;
use std::process::{Command, Stdio};

const ACTIVE: CardState = CardState { active: true, in_release: false, opens: None };
const RELEASED: CardState = CardState { active: false, in_release: true, opens: None };
const FREE: CardState = CardState { active: false, in_release: false, opens: None };

#[test]
fn every_variable_of_a_queue_and_every_installed_link_is_a_sign_of_one() {
    let dir = TestDir::new("queue-signs");
    let site = dir.join("site");
    let none = |_: &str| None;
    assert_eq!(queue_sign(none, &site), None);
    for name in QUEUE {
        for value in ["", "x"] {
            let sign = queue_sign(|asked| (asked == name).then(|| value.into()), &site);
            assert_eq!(sign, Some(format!("{name} is set")));
        }
    }
    // a link counts, also one that leads nowhere; so does what cannot be looked at
    std::os::unix::fs::symlink(dir.join("gone"), &site).unwrap();
    assert!(queue_sign(none, &site).unwrap().ends_with("is installed"));
    std::fs::write(dir.join("file"), "").unwrap();
    assert!(queue_sign(none, &dir.join("file/site")).unwrap().contains("cannot be read"));
}

#[test]
fn a_card_that_is_open_or_does_not_answer_is_never_taken() {
    let run = |states: &[Result<CardState, String>], wait: u64| {
        let (mut next, mut pauses) = (states.iter().cloned().chain(std::iter::repeat(states.last().unwrap().clone())), 0);
        (free(|| next.next().unwrap(), |_| pauses += 1, Duration::from_secs(wait)), pauses)
    };
    assert_eq!(run(&[Ok(FREE)], 60), (Ok(()), 0));
    assert_eq!(run(&[Ok(RELEASED), Ok(RELEASED), Ok(FREE)], 60), (Ok(()), 2));
    // an open card is not waited for, neither at once nor behind one that was being given back
    assert_eq!(run(&[Ok(ACTIVE), Ok(FREE)], 60), (Err("another program has the card open".into()), 0));
    assert_eq!(run(&[Ok(RELEASED), Ok(ACTIVE)], 60).0, Err("another program has the card open".into()));
    assert_eq!(run(&[Ok(CardState { active: true, ..RELEASED })], 60).1, 0);
    let (late, pauses) = run(&[Ok(RELEASED)], 1);
    assert!(late.unwrap_err().contains("after 1 s") && pauses == 4);
    assert_eq!(run(&[Err("no answer".into()), Ok(FREE)], 60), (Err("no answer".into()), 0));
}

#[test]
fn the_grant_is_one_that_a_lease_takes() {
    let dir = TestDir::new("own-grant");
    write_grant(&dir, "own/7").unwrap();
    let (_one, lease) = crate::engine::shared::lease::Lease::acquire_at(Some(std::process::id()), "own/7".into(), &dir).unwrap();
    lease.before_program().unwrap();
}

#[test]
fn an_unknown_driver_library_is_explained_with_its_digest() {
    let digest = "0123456789abcdef".repeat(4);
    let thunk = unknown_library(&format!(
        "unverified libhl-thunk.so build (SHA-256 {digest}, version text \"1.24.2-\"): digest is not listed and not accepted by the caller"
    ))
    .unwrap();
    assert!(
        thunk.contains(&digest)
            && thunk.contains(&format!("{ACCEPT_THUNK_FLAG} {digest}"))
            && thunk.contains(&format!("{ACCEPT_THUNK_ENV}={digest}")),
        "{thunk}"
    );
    let bad_version = unknown_library(&format!(
        "unverified libhl-thunk.so build (SHA-256 {digest}, version text \"1.24.3-\"): digest was accepted by the caller, but version text \"1.24.3-\" does not start with \"1.24.2-\""
    ))
    .unwrap();
    assert!(
        bad_version.contains("version text or exported functions do not match")
            && !bad_version.contains(&format!("{ACCEPT_THUNK_FLAG} {digest}")),
        "{bad_version}"
    );
    let scal = unknown_library(&format!("unverified libscal.so build (SHA-256 {digest})")).unwrap();
    assert!(scal.contains(&digest) && scal.contains("another release"), "{scal}");
    assert_eq!(unknown_library("libscal.so: cannot open shared object file"), None);
}

#[test]
fn accepted_thunk_digests_are_validated_and_merged() {
    let a = "0123456789abcdef".repeat(4);
    let b = "fedcba9876543210".repeat(4);
    assert_eq!(parse_thunk_digests(&[], None).unwrap(), Vec::<String>::new());
    assert_eq!(parse_thunk_digests(&[], Some(OsStr::new(""))).unwrap(), Vec::<String>::new());
    assert_eq!(
        parse_thunk_digests(&[a.clone(), format!("{b},{a}")], Some(OsStr::new(&b))).unwrap(),
        vec![a.clone(), b.clone()]
    );
    for bad in ["", "short", &"0123456789ABCDEF".repeat(4), &format!("{a},"), &format!(",{a}"), &format!("{a}0")] {
        assert!(parse_thunk_digests(&[bad.to_string()], None).is_err(), "CLI should reject {bad:?}");
    }
    for bad in ["short", &"0123456789ABCDEF".repeat(4), &format!("{a},")] {
        assert!(parse_thunk_digests(&[], Some(OsStr::new(bad))).is_err(), "env should reject {bad:?}");
    }
}

const ROLE: &str = "GAUDIUM_TEST_OWN_CARD";

/// This test program again as `role`, with the card `file` stands for and `vars`, and nothing else in its environment.
fn start(role: &str, file: &Path, vars: &[(&str, &str)]) -> std::process::Child {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["--exact", "own_card::tests::one_process_at_a_time_has_the_card", "--nocapture"]).env_clear();
    cmd.env(ROLE, role).env(probe::CARD_CONTROL_ENV, format!("scan:{}", file.display())).env("TMPDIR", file.parent().unwrap());
    cmd.envs(vars.iter().copied()).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap()
}

fn said(child: std::process::Child) -> String {
    let out = child.wait_with_output().unwrap();
    String::from_utf8_lossy(&out.stdout).into_owned() + &String::from_utf8_lossy(&out.stderr)
}

/// Reads the lines of a child up to the one that has `mark`, and returns what follows the mark.
fn wait_for(out: &mut impl std::io::BufRead, mark: &str) -> String {
    let mut all = String::new();
    loop {
        let from = all.len();
        assert_ne!(out.read_line(&mut all).unwrap(), 0, "no {mark}: {all}");
        if let Some((_, rest)) = all[from..].split_once(mark) {
            return rest.trim().to_string();
        }
    }
}

/// Whole processes: the holder, a second one beside it, a child that lives longer, a kill, and what is refused.
#[test]
fn one_process_at_a_time_has_the_card() {
    if let Ok(role) = std::env::var(ROLE) {
        let CardControl::Scan(card) = CardControl::from_env() else { panic!("test expects scan control") };
        match take_at(&card.with_file_name("site")) {
            Err(e) => return println!("REFUSED {e}"),
            Ok(()) => println!("\nTAKEN {}", std::env::var(LOCK_DIR).unwrap()),
        }
        let grant = crate::engine::shared::lease::Lease::acquire().map(drop);
        println!("GRANT {grant:?}");
        if role == "holder" {
            // a child that is left behind must not keep the lock
            let child = Command::new("sleep").arg("60").stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap();
            println!("CHILD {}", child.id());
            std::io::Read::read(&mut std::io::stdin(), &mut [0]).unwrap();
        }
        return;
    }
    let dir = TestDir::new("own-card");
    let card = dir.join("card");
    std::fs::write(&card, "").unwrap();

    let mut holder = start("holder", &card, &[]);
    let mut out = std::io::BufReader::new(holder.stdout.take().unwrap());
    let place = PathBuf::from(wait_for(&mut out, "TAKEN "));
    assert_eq!(wait_for(&mut out, "GRANT "), "Ok(())");
    let left = wait_for(&mut out, "CHILD ");
    use std::os::unix::fs::PermissionsExt;
    assert_eq!(place.metadata().unwrap().permissions().mode() & 0o777, 0o700);
    assert!(said(start("second", &card, &[])).contains("another program that was started with --own-card-lock has the card"));
    // however the holder ends, the lock is free, and the next one takes away what it left
    holder.kill().unwrap();
    holder.wait().unwrap();
    assert!(place.exists());
    let after = said(start("second", &card, &[]));
    assert!(after.contains("TAKEN ") && after.contains("GRANT Ok(())"), "{after}");
    assert!(!place.exists());
    Command::new("kill").arg(left).status().unwrap();

    // nothing is taken where a queue or several cards are named, or while a program that knows no lock has the card
    for (name, why) in [(OWNER, "has a card queue"), (LOCK_DIR, "has a card queue"), ("GAUDIUM_CARDS", "holds one card"), ("IG_PCI", "holds one card")] {
        let text = said(start("second", &card, &[(name, "x")]));
        assert!(text.contains("REFUSED ") && text.contains(why) && text.contains(name), "{text}");
    }
    let open = std::fs::File::open(&card).unwrap();
    assert!(said(start("second", &card, &[])).contains("REFUSED --own-card-lock: another program has the card open"));
    drop(open);
    assert!(said(start("second", &card, &[])).contains("TAKEN "));
    let site = card.with_file_name("site");
    std::os::unix::fs::symlink(dir.join("live"), &site).unwrap();
    let installed = said(start("second", &card, &[]));
    assert!(installed.contains("REFUSED --own-card-lock: this machine has a card queue") && installed.contains("is installed"), "{installed}");
}
