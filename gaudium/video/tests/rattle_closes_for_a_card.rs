//! Before a process takes a card it leaves Rattle for good: no call begins there any more, one that runs is waited
//! for, and behind a panic no card is taken. Closing holds for the whole process, so each case has a process of its
//! own: this test program again, with the case in its environment.
#![cfg(feature = "rattle-trial")]
use gaudium_base::both::{self, Part};
use gaudium_base::{base64, before_a_card, json, panic_guard, safetensors::SafetensorsStore, signals};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::time::{Duration, Instant};

const CASE: &str = "GAUDIUM_TEST_CLOSE_CASE";

/// Not a test of its own: does nothing without a case.
#[test]
fn child() {
    static IN: AtomicBool = AtomicBool::new(false);
    static OUT: AtomicBool = AtomicBool::new(false);
    let Ok(case) = std::env::var(CASE) else { return };
    signals::install();
    panic_guard::install().unwrap();
    let wait = || while !IN.load(SeqCst) { std::thread::yield_now() };
    match case.as_str() {
        "calls" => {
            let count = || both::calls_behind_the_close();
            // the language of the answer: what is asked first runs in Rattle, and what comes behind the close does not
            let language = || both::run(Part::Json, 0, || "rust".to_string(), || "rattle".to_string());
            assert_eq!((language().as_str(), both::closed(), count().len()), ("rattle", false, 0));
            before_a_card().unwrap();
            before_a_card().unwrap();
            assert_eq!((language().as_str(), both::closed()), ("rust", true));
            for _ in 0..3 {
                assert_eq!(json::parse_json("[1]").unwrap().as_array().unwrap().len(), 1);
            }
            assert_eq!(base64::decode(&base64::encode(b"card")).unwrap(), b"card");
            // (each step of a card's worker asks this: Rust answers, and nothing is said or counted)
            use gaudium_base::rattle_bounds::{checked_hbm, HBM_SAFE_LOW};
            assert!(checked_hbm(HBM_SAFE_LOW, 0, 1) && !checked_hbm(HBM_SAFE_LOW - 1, 0, 1));
            let dir = std::env::temp_dir().join(format!("gaudium-close-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            // a header that is wrong is refused in the same words
            let malformed_header = [&3u64.to_le_bytes()[..], b"[1,"].concat();
            std::fs::write(dir.join("model.safetensors"), &malformed_header).unwrap();
            std::fs::write(dir.join("encoder.safetensors"), &malformed_header).unwrap();
            println!("header: {}", SafetensorsStore::open(&dir).err().unwrap());
            println!("component: {}", SafetensorsStore::open_component(&dir, "encoder").err().unwrap());
            std::fs::remove_dir_all(&dir).unwrap();
            count().iter().for_each(|(place, calls)| println!("{calls} x {place}"));
            print!("{}", both::report());
        }
        "running" => {
            let run = std::thread::spawn(|| {
                both::run(Part::Json, 0, String::new, || {
                    IN.store(true, SeqCst);
                    std::thread::sleep(Duration::from_millis(300));
                    OUT.store(true, SeqCst);
                    "rattle".to_string()
                })
            });
            wait();
            before_a_card().unwrap();
            assert!(OUT.load(SeqCst), "a card is taken while a call is in Rattle");
            assert_eq!(run.join().unwrap(), "rattle");
        }
        "panicked" => {
            std::thread::spawn(|| {
                both::run(Part::Json, 0, String::new, || {
                    IN.store(true, SeqCst);
                    gaudium_rattle::trial_panic(0);
                    String::new()
                })
            });
            wait();
            println!("card: {}", before_a_card().unwrap_err());
        }
        // the server's own case: it copies the card of its worker to decode a video on it
        "borrowed" | "borrowed-late" => {
            use gaudium_video::native::loan;
            let mut worker = Command::new("sleep").arg("30").spawn().unwrap();
            if case == "borrowed-late" {
                std::thread::spawn(|| both::run(Part::Json, 0, String::new, || {
                    IN.store(true, SeqCst);
                    gaudium_rattle::trial_panic(0);
                    String::new()
                }));
                wait();
            }
            loan::offer(worker.id());
            assert!(!both::closed());
            println!("borrow: {}", loan::borrow(1).unwrap_err());
            assert!(both::closed());
            loan::withdraw(worker.id());
            worker.kill().unwrap();
            worker.wait().unwrap();
        }
        other => panic!("{other}"),
    }
    println!("through");
}

fn case(case: &str, language: &str) -> (Option<i32>, String, String) {
    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "child", "--nocapture", "--test-threads=1"])
        .env(CASE, case)
        .env("GAUDIUM_RATTLE", language)
        .output()
        .unwrap();
    let [out_, err] = [out.stdout, out.stderr].map(|b| String::from_utf8(b).unwrap());
    (out.status.code(), out_, err)
}

/// Each call behind the close is answered by Rust, and none silently: the place in the source is said once and counted.
#[test]
fn a_process_with_a_card_runs_rust_and_says_so() {
    let (code, out, err) = case("calls", "rattle");
    assert_eq!(code, Some(0), "{out}{err}");
    let here = "tests/rattle_closes_for_a_card.rs:";
    let said: Vec<_> = err.lines().filter(|l| l.contains("runs in Rust and not in Rattle: this process holds a card")).collect();
    // the language itself, JSON, encode, decode and the two header calls, each from this file
    assert!(said.len() == 6 && said.iter().all(|l| l.contains(here)), "{err}");
    assert!(out.lines().any(|l| l.starts_with("3 x Json for ") && l.contains(here)), "{out}");
    assert_eq!(said.iter().filter(|l| l.contains("SafetensorsHeader")).count(), 2, "{err}");
    assert!(out.contains("header: safetensors json"), "{out}{err}");
    assert!(out.contains("component: safetensors json"), "{out}{err}");
    assert_eq!(out.matches("with a card, in Rust alone:").count(), 6, "{out}");
}

/// A thread parked with the copy of a worker's card would keep the card open for good, so none is made while a call may
/// be in Rattle, nor behind a panic.
#[test]
fn a_server_that_borrows_its_workers_card_runs_rust() {
    for (how, why, ends) in [("borrowed", "no card open", 0), ("borrowed-late", "a panic ends this process", panic_guard::EXIT_CODE)] {
        let (code, out, err) = case(how, "rattle");
        assert!(code == Some(ends) && out.contains("borrow: ") && out.contains(why), "{how}: {out}{err}");
    }
}

#[test]
fn a_card_waits_for_the_calls_that_run_and_is_refused_behind_a_panic() {
    let (code, out, err) = case("running", "rattle");
    assert!(code == Some(0) && out.contains("through"), "{out}{err}");
    let start = Instant::now();
    let (code, out, err) = case("panicked", "rattle");
    assert_eq!(code, Some(panic_guard::EXIT_CODE), "{out}{err}");
    assert!(out.contains("card: a panic ends this process: it takes no card") && start.elapsed() < Duration::from_secs(8), "{out}{err}");
}
