//! Tests of the live record: its file, its fields and what a stop leaves behind.

use super::*;
use crate::json;

#[test]
fn writes_schema_v1_json_and_unlinks_on_drop() {
    let root = env::temp_dir().join(format!("gaudium_live_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    let holder_path = root.join("holder");
    let log_path = root.join("log");
    let last_release_path = root.join("last_release");
    hold(&root, OWNER);

    let record_path;
    let writer;
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        assert!(rep.is_enabled());
        record_path = rep.path().unwrap().to_path_buf();
        writer = writer_of(&rep);
        rep.flush_for_test();
        assert!(record_path.exists());

        rep.set_model("Qwen3.8-27B");
        rep.set_hbm_bytes(
            50_000_000_000,
            500_000_000,
            100_000_000,
            400_000_000,
            256_000_000,
        );
        rep.set_hbm_detail("{\"other_gb\":{\"workspace\":0.256}}");
        rep.set_hbm_kinds("{\"weights_gb\":{\"target\":[[\"W_up\",30.5,64]]}}");
        rep.set_sram_mib(36.4, 48.0);
        rep.begin_request(39, "K=0 BF16", "code");
        rep.first_token(Some(35.2), 1);
        thread::sleep(Duration::from_millis(5));
        rep.step(1, 0, 0);
        rep.end_request();

        rep.flush_for_test();
        let raw = fs::read_to_string(&record_path).unwrap();
        let v = json::parse_json(&raw).expect("valid JSON output");
        assert_eq!(v.get("schema").and_then(|x| x.as_u64()), Some(1));
        assert_eq!(
            v.get("engine").and_then(|x| x.as_str()),
            Some("gaudium-rust")
        );
        assert_eq!(v.get("model").and_then(|x| x.as_str()), Some("Qwen3.8-27B"));
        assert_eq!(v.get("method").and_then(|x| x.as_str()), Some("K=0 BF16"));
        assert_eq!(v.get("phase").and_then(|x| x.as_str()), Some("idle"));
        assert_eq!(v.get("prompt_tokens").and_then(|x| x.as_u64()), Some(39));
        assert_eq!(
            v.get("hbm_detail")
                .and_then(|d| d.get("other_gb"))
                .and_then(|o| o.get("workspace"))
                .and_then(|x| x.as_f64()),
            Some(0.256)
        );
        let kinds = v
            .get("hbm_kinds")
            .and_then(|d| d.get("weights_gb"))
            .and_then(|o| o.get("target"))
            .and_then(|a| a.as_array())
            .expect("hbm_kinds is written beside hbm_detail");
        assert_eq!(kinds[0].as_array().unwrap()[0].as_str(), Some("W_up"));
        assert_eq!(v.get("gen_tokens").and_then(|x| x.as_u64()), Some(2));
        assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(41));
        let hbm = v.get("hbm").expect("hbm object present");
        assert!((hbm.get("weights_gb").unwrap().as_f64().unwrap() - 50.0).abs() < 1e-3);
        assert!((hbm.get("kv_gb").unwrap().as_f64().unwrap() - 0.5).abs() < 1e-3);
        let sram = v.get("sram").expect("sram object present");
        assert!((sram.get("used_mib").unwrap().as_f64().unwrap() - 36.4).abs() < 1e-6);
        assert!((sram.get("capacity_mib").unwrap().as_f64().unwrap() - 48.0).abs() < 1e-6);
        rep.set_sram_mib(0.0, 48.0);
        rep.flush_for_test();
        let raw = fs::read_to_string(&record_path).unwrap();
        let v = json::parse_json(&raw).expect("valid JSON output");
        assert!(v.get("sram").is_none(), "an empty session clears the SRAM report");

        // the job's own record gets the engine's note; the tool's keys stay as they were
        let holder_txt = fs::read_to_string(&holder_path).unwrap();
        assert!(holder_txt.contains(&format!("owner={OWNER}\n")));
        assert!(holder_txt.contains("note=Qwen3.8-27B"), "{holder_txt}");
        assert!(holder_txt.contains("since=1\nlease_until=2\n"), "{holder_txt}");
    }

    writer.wait_retired_for_test();
    assert!(!record_path.exists(), "live writer did not remove its record");
    // the lock is the tool's: an engine that ends leaves the record, the stamp and the log alone
    assert!(holder_path.exists(), "the holder record stays when the engine ends");
    assert!(!last_release_path.exists());
    assert!(!log_path.exists(), "an engine writes no lock log line");
    let _ = fs::remove_dir_all(&root);
}

fn writer_of(rep: &LiveReporter) -> Arc<writer::Writer> {
    Arc::clone(rep.shared.as_ref().unwrap().writer.as_ref().unwrap())
}

fn drop_and_retire(rep: LiveReporter) {
    let writer = writer_of(&rep);
    drop(rep);
    writer.wait_retired_for_test();
}

struct ReleaseFlush(Arc<writer::Writer>);

impl Drop for ReleaseFlush {
    fn drop(&mut self) {
        self.0.release_flush_for_test();
    }
}

fn read_record(rep: &LiveReporter, path: &Path) -> json::JsonValue {
    rep.flush_for_test();
    json::parse_json(&fs::read_to_string(path).unwrap()).expect("valid JSON record")
}

/// (other tests of this process may hold some too)
#[test]
fn the_record_names_what_pictures_take_of_the_hosts_memory() {
    let dir = env::temp_dir().join(format!("gaudium_media_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let live = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
    let mut held = crate::hostmem::MediaHeld::default();
    held.set(1 << 20);
    held.set(3_000_000_000);
    assert!(crate::hostmem::media_held() >= 3_000_000_000);
    live.set_phase("loading", "a picture");
    let r = read_record(&live, live.path().unwrap());
    let part = r.get("host_ram").unwrap().get("parts").unwrap().get("pictures and clips of the requests").unwrap();
    assert!(part.get("gb").unwrap().as_f64().unwrap() >= 3.0);
    let path = live.path().unwrap().to_owned();
    drop(held);
    drop_and_retire(live);
    assert!(!path.exists());
    fs::remove_dir(dir).unwrap();
}

#[test]
fn device_owner_reports_completed_weight_chunks_and_retires_its_record() {
    let dir = env::temp_dir().join(format!("gaudium_upload_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let live = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
    let path = live.path().unwrap().to_owned();
    live.set_phase("loading", "opening Direct-SCAL");
    let mut progress = live.weight_upload();
    progress.completed(0);
    progress.completed((1 << 30) - 1);
    let r = read_record(&live, &path);
    assert_eq!(r.get("source").unwrap().as_str(), Some("engine"));
    assert_eq!(r.get("pid").unwrap().as_f64(), Some(std::process::id() as f64));
    assert_eq!(r.get("notes").unwrap().as_str(), Some("opening Direct-SCAL"));
    progress.completed(1);
    let r = read_record(&live, &path);
    assert_eq!(r.get("phase").unwrap().as_str(), Some("loading"));
    assert_eq!(r.get("notes").unwrap().as_str(), Some("uploaded 1 GiB of weights"));
    progress.completed_through((1 << 30) - 1);
    assert_eq!(progress.confirmed_bytes(), 1 << 30);
    progress.completed(2 << 30);
    let r = read_record(&live, &path);
    assert_eq!(r.get("notes").unwrap().as_str(), Some("uploaded 3 GiB of weights"));
    drop_and_retire(live);
    assert!(!path.exists());
    fs::remove_dir(dir).unwrap();
}

#[test]
fn record_carries_progress_and_the_oldest_running_operation() {
    let root = env::temp_dir().join(format!("gaudium_live_progress_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
    let path = rep.path().unwrap().to_path_buf();
    let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
    let st = |v: &json::JsonValue, k: &str| {
        v.get(k).and_then(|x| x.as_str()).map(str::to_string)
    };

    // a new reporter's first record already has the field
    let p0 = f(&read_record(&rep, &path), "progress_at").expect("progress_at from the start");
    let now = wall_now_s();
    assert!(p0 <= now + 1.0 && p0 > now - 60.0, "progress_at {p0} is wall-clock seconds");

    // a status change moves it forward
    thread::sleep(Duration::from_millis(20));
    rep.set_phase("loading", "compiling recipes");
    let p1 = f(&read_record(&rep, &path), "progress_at").unwrap();
    assert!(p1 > p0, "a phase change is progress ({p1} > {p0})");

    // while operations run, the record names the oldest one; its end is progress
    let hook_hits = Arc::new(AtomicU64::new(0));
    let hook_hits_c = Arc::clone(&hook_hits);
    set_busy_on_change(Some(Arc::new(move || {
        hook_hits_c.fetch_add(1, Ordering::Relaxed);
    })));
    let outer = busy("compile recipe g_live_test_outer");
    assert_eq!(current_busy().map(|(_, w)| w).as_deref(), Some("compile recipe g_live_test_outer"));
    thread::sleep(Duration::from_millis(20));
    let inner = busy("compile recipe g_live_test_inner");
    rep.set_notes("x"); // no write of its own: the next forced write shows the busy fields
    rep.set_model("m");
    let v = read_record(&rep, &path);
    let since = f(&v, "busy_since").expect("busy_since while an operation runs");
    assert_eq!(
        st(&v, "busy").as_deref(),
        Some("compile recipe g_live_test_outer"),
        "the oldest operation is shown"
    );
    drop(outer);
    assert_eq!(current_busy().map(|(_, w)| w).as_deref(), Some("compile recipe g_live_test_inner"));
    rep.set_model("m");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "busy").as_deref(), Some("compile recipe g_live_test_inner"));
    assert!(f(&v, "busy_since").unwrap() > since);
    let before_end = f(&v, "progress_at").unwrap();
    thread::sleep(Duration::from_millis(20));
    drop(inner);
    assert!(current_busy().is_none());
    set_busy_on_change(None);
    assert!(hook_hits.load(Ordering::Relaxed) >= 4, "busy hook fires on start and drop");
    rep.set_model("m");
    let v = read_record(&rep, &path);
    assert!(v.get("busy_since").is_none() && v.get("busy").is_none(), "nothing runs");
    assert!(f(&v, "progress_at").unwrap() > before_end, "an operation's end is progress");

    // every decode launch is progress, also when no record write is due
    thread::sleep(Duration::from_millis(20));
    let t_step = wall_now_s() - 0.002;
    rep.step(1, 0, 0);
    assert!(progress_at_s().unwrap() >= t_step, "a decode launch is progress");
    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

/// The owner the tests' reporters are given (passed explicitly: the tests read no
/// GAUDI_CARD_OWNER or GAUDI_CARDLOCK_DIR, so they never touch a real card lock).
const OWNER: &str = "dev/test";

/// The lock tool's files as its grant leaves them: the meta lock file and a holder record.
fn hold(root: &Path, owner: &str) {
    fs::write(root.join(".meta"), "").unwrap();
    fs::write(
        root.join("holder"),
        format!("owner={owner}\nwhere=host\npid=1\nsince=1\nlease_until=2\nnote=granted\nlane=normal\n"),
    )
    .unwrap();
}

fn lock_root(name: &str) -> (PathBuf, PathBuf) {
    let root = env::temp_dir().join(format!("gaudium_live_{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    (root, dir)
}

// the card lock held by another job: a second engine's reporter (another owner) neither
// notes in its record nor removes it, writes no lock log line, and its engine may not open
// the device; the job's own engine may
#[test]
fn a_holder_record_of_another_owner_is_left_alone_and_refuses_the_device() {
    let (root, dir) = lock_root("foreign");
    hold(&root, "dev/first");
    let before = fs::read_to_string(root.join("holder")).unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
        rep.set_model("Qwen3.8-27B");
        rep.set_phase("loading", "opening device");
        rep.flush_for_test();
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
        let why = lock_refusal_in(&root, Some(OWNER)).expect("another owner holds the card");
        assert!(why.contains("dev/first"), "{why}");
        assert_eq!(lock_refusal_in(&root, Some("dev/first")), None);
        drop_and_retire(rep);
    }
    assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
    assert!(!root.join("log").exists() && !root.join("last_release").exists());
    let _ = fs::remove_dir_all(&root);
}

// two reporters of one owner: the first to end leaves the record for the other
#[test]
fn an_engine_that_ends_leaves_the_record_to_the_lock() {
    let (root, dir) = lock_root("two");
    hold(&root, OWNER);
    let a = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
    a.flush_for_test();
    let b_writer;
    {
        let b = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        b_writer = writer_of(&b);
        b.set_model("Qwen3-8B");
    }
    assert!(root.join("holder").exists());
    a.set_model("Qwen3.8-27B");
    a.flush_for_test();
    assert!(fs::read_to_string(root.join("holder")).unwrap().contains("note=Qwen3.8-27B"));
    drop_and_retire(a);
    b_writer.wait_retired_for_test();
    assert!(root.join("holder").exists());
    let _ = fs::remove_dir_all(&root);
}

// no record: the reporter never creates one, and the device may open (the tool logs an
// unlocked open); a STUCK record of its own owner is the tool's alone
#[test]
fn a_missing_or_stuck_record_is_never_written() {
    let (root, dir) = lock_root("stuck");
    fs::write(root.join(".meta"), "").unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    assert!(!root.join("holder").exists());
    assert_eq!(lock_refusal_in(&root, Some(OWNER)), None);
    hold(&root, OWNER);
    let stuck = format!("{}stuck=1\nprogress=STUCK: a person decides\n", fs::read_to_string(root.join("holder")).unwrap());
    fs::write(root.join("holder"), &stuck).unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), stuck);
    let _ = fs::remove_dir_all(&root);
}

// a record that exists but is not valid text (the tool cuts a STUCK reason's command lines at
// 160 bytes, which can split a character) is nobody's own: the open is refused whoever the
// owner is, and it is never rewritten
#[test]
fn a_damaged_record_refuses_the_open_and_is_never_noted() {
    let (root, dir) = lock_root("damaged");
    hold(&root, OWNER);
    let mut bytes = fs::read(root.join("holder")).unwrap();
    bytes.extend_from_slice(b"stuck_reason=pid 7: gaudium \xe2\x82\n");
    fs::write(root.join("holder"), &bytes).unwrap();
    assert!(lock_refusal_in(&root, Some(OWNER)).unwrap().contains("cannot be read cleanly"));
    assert!(lock_refusal_in(&root, Some("dev/other")).is_some());
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    assert_eq!(fs::read(root.join("holder")).unwrap(), bytes);
    let _ = fs::remove_dir_all(&root);
}

// the engine's own record marked STUCK: the device stays closed until a person has looked
#[test]
fn an_own_stuck_record_refuses_the_open() {
    let (root, _dir) = lock_root("ownstuck");
    hold(&root, OWNER);
    assert_eq!(lock_refusal_in(&root, Some(OWNER)), None);
    let mut h = fs::read_to_string(root.join("holder")).unwrap();
    h.push_str("stuck=1\n");
    fs::write(root.join("holder"), h).unwrap();
    assert!(lock_refusal_in(&root, Some(OWNER)).unwrap().contains("STUCK"));
    let _ = fs::remove_dir_all(&root);
}

// a process that was given no owner name matches no record, not even one under the default
// name the live record shows: it never notes, and any record refuses its open
#[test]
fn a_process_without_an_owner_owns_no_record() {
    let (root, dir) = lock_root("noowner");
    fs::write(root.join(".meta"), "").unwrap();
    assert_eq!(lock_refusal_in(&root, None), None, "no record: nothing to refuse");
    hold(&root, OWNER);
    let before = fs::read_to_string(root.join("holder")).unwrap();
    assert!(lock_refusal_in(&root, None).is_some());
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, None, false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
    let _ = fs::remove_dir_all(&root);
}

// turning the live records off (GAUDI_LIVE=0, or a GAUDI_LIVE_DIR that does not exist) turns
// the reporter off, never the device-open check: the lock directory is still found from the
// named live directory, and another owner's record still refuses the open
#[test]
fn records_off_still_check_the_card_lock() {
    let (root, dir) = lock_root("recoff");
    hold(&root, "dev/first");
    let live = dir.clone().into_os_string();
    let env_of = |live_off: bool, owner: &'static str| {
        let live = live.clone();
        move |k: &str| match k {
            "GAUDI_LIVE" if live_off => Some(OsString::from("0")),
            "GAUDI_LIVE_DIR" => Some(live.clone()),
            "GAUDI_CARD_OWNER" => Some(OsString::from(owner)),
            _ => None,
        }
    };

    let refusal = |get: &dyn Fn(&str) -> Option<OsString>| lock_refusal_in(&card_lock_dir_in(get)?, owner_in(get).as_deref());

    // GAUDI_LIVE=0: no records, the lock still checked
    let off = env_of(true, "dev/second");
    assert_eq!(live_dir_in(&off), None, "GAUDI_LIVE=0 turns the records off");
    assert_eq!(card_lock_dir_in(&off), Some(root.clone()));
    let why = refusal(&off).expect("another owner's record refuses the open");
    assert!(why.contains("dev/first"), "{why}");
    assert_eq!(refusal(&env_of(true, "dev/first")), None, "the record's owner opens");

    // a live directory that does not exist: no records, the lock still checked
    fs::remove_dir_all(&dir).unwrap();
    let gone = env_of(false, "dev/second");
    assert_eq!(live_dir_in(&gone), None, "a missing live directory turns the records off");
    assert_eq!(card_lock_dir_in(&gone), Some(root.clone()));
    assert!(refusal(&gone).is_some());
    assert_eq!(refusal(&env_of(false, "dev/first")), None);

    // no lock directory named at all: nothing to check
    assert_eq!(refusal(&|_: &str| None), None);
    let _ = fs::remove_dir_all(&root);
}

// every line the note does not own stays as written, a line without '=' too
#[test]
fn the_note_keeps_every_other_line() {
    let (root, dir) = lock_root("lines");
    hold(&root, OWNER);
    let mut h = fs::read_to_string(root.join("holder")).unwrap();
    h.push_str("a continued value\nbeat=17\n");
    fs::write(root.join("holder"), &h).unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    let after = fs::read_to_string(root.join("holder")).unwrap();
    let kept = |t: &str| t.lines().filter(|l| !l.starts_with("note=") && !l.starts_with("progress=")).map(str::to_string).collect::<Vec<_>>();
    assert_eq!(kept(&after), kept(&h));
    assert!(after.contains("note=Qwen3.8-27B"));
    let _ = fs::remove_dir_all(&root);
}

// the note waits for the tool's meta lock and is never written without it (or without the
// tool's files: no meta lock file, no note)
#[test]
fn the_note_is_written_only_under_the_tools_meta_lock() {
    let (root, dir) = lock_root("meta");
    hold(&root, OWNER);
    let before = fs::read_to_string(root.join("holder")).unwrap();
    let meta = fs::OpenOptions::new().write(true).open(root.join(".meta")).unwrap();
    meta.lock().unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
        meta.unlock().unwrap();
        rep.set_model("Qwen3-8B");
        rep.flush_for_test();
        assert!(fs::read_to_string(root.join("holder")).unwrap().contains("note=Qwen3-8B"));
        drop_and_retire(rep);
    }
    fs::remove_file(root.join(".meta")).unwrap();
    hold(&root, OWNER);
    fs::remove_file(root.join(".meta")).unwrap();
    let before = fs::read_to_string(root.join("holder")).unwrap();
    {
        let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
        rep.set_model("Qwen3.8-27B");
        rep.flush_for_test();
        drop_and_retire(rep);
    }
    assert_eq!(fs::read_to_string(root.join("holder")).unwrap(), before);
    let _ = fs::remove_dir_all(&root);
}

fn holder_progress(root: &Path) -> String {
    fs::read_to_string(root.join("holder"))
        .unwrap()
        .lines()
        .find_map(|l| l.strip_prefix("progress=").map(str::to_string))
        .unwrap_or_default()
}

fn tiny_traffic(bytes: f64) -> Traffic {
    let mut tr = Traffic::default();
    tr.bytes[0][0] = bytes * 0.75;
    tr.bytes[2][0] = bytes * 0.25;
    tr.read = bytes;
    tr.flops[0] = 1e9;
    tr.nodes = 2;
    tr
}

/// Rewinds the once-per-second write gate so the next non-forced write goes out.
fn open_write_gate(rep: &LiveReporter) {
    let mut st = rep.shared.as_ref().unwrap().state.lock().unwrap();
    st.last_write_s = -1e9;
    st.timeline.invalidate();
}

#[test]
fn device_destination_survives_job_overrides_and_missing_environment() {
    // Isolate real environment changes from all other tests. Neither directory
    // is the system link, even on a configured test host.
    let root = env::temp_dir().join(format!("gaudium_dest_{}", std::process::id()));
    let site = root.join("site");
    let job = root.join("job");
    fs::create_dir_all(&site).unwrap();
    fs::create_dir_all(&job).unwrap();
    for (live, tag) in [("1", "override"), ("0", ".hidden"), ("", "")] {
        let mut cmd = gaudium_base::process::Command::new(env::current_exe().unwrap());
        cmd.args(["--ignored", "--exact", "live_report::tests::device_child"])
            .env("GAUDIUM_TEST_DEST_ROOT", &root).env_remove("GAUDIUM_LIVE_ROOT")
            .env_remove("GAUDI_LIVE").env_remove("GAUDI_LIVE_DIR").env_remove("GAUDI_LIVE_TAG");
        if !live.is_empty() {
            cmd.env("GAUDI_LIVE_DIR", &job).env("GAUDI_LIVE", live).env("GAUDI_LIVE_TAG", tag);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
        assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
        assert_eq!(fs::read_dir(&site).unwrap().count(), 0);
        assert_eq!(fs::read_dir(&job).unwrap().count(), 0);
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "invoked in a subprocess with private destination directories"]
fn device_child() {
    let Some(root) = env::var_os("GAUDIUM_TEST_DEST_ROOT").map(PathBuf::from) else { return; };
    let site = root.join("site");
    let job = root.join("job");
    if !site.is_dir() || !job.is_dir() { return; }
    let rep = LiveReporter::device_in(&site, live_dir_from_env(), false);
    rep.set_model("example");
    let path = rep.path().unwrap();
    assert!(!path.file_name().unwrap().to_string_lossy().starts_with('.'));
    assert_eq!(read_record(&rep, path).get("model").unwrap().as_str(), Some("example"));
    let copy = job.join(path.file_name().unwrap());
    assert_eq!(copy.exists(), env::var("GAUDI_LIVE").as_deref() == Ok("1"));
    if copy.exists() { assert_eq!(fs::read(path).unwrap(), fs::read(&copy).unwrap()); }
    let path = path.to_owned();
    drop_and_retire(rep);
    assert!(!path.exists() && !copy.exists());
}

#[test]
fn joining_lanes_keep_decode_samples_count_all_first_tokens_and_model_the_batch() {
            let root = env::temp_dir().join(format!("gaudium_lanes_{}", std::process::id()));
    fs::create_dir_all(&root).unwrap();
    let rep = LiveReporter::in_dir(&root, "engine", "test", "engine", false);
    let mut view = vec![LaneView::default(); 4];
    for i in 0..4 {
        view[i] = LaneView { state: "prefill", busy: true, prompt_tokens: 32, ..Default::default() };
        rep.lane_view(&view);
        rep.begin_lane(i, 32, "draft K=3", i + 1);
        let record = read_record(&rep, rep.path().unwrap());
        assert_eq!(record.get("requests_running").unwrap().as_u64(), Some((i + 1) as u64));
        thread::sleep(Duration::from_millis(2));
        rep.prefill_tile(32, 1, 9, || tiny_traffic(1e6));
        rep.lane_first(5.0);
        view[i].state = "decode";
        view[i].generated = 1;
        rep.lane_view(&view);
        thread::sleep(Duration::from_millis(2));
        let n = (i + 1) as u64;
        rep.step_with(2*n, 3*n, n, lane_key(&n), || tiny_traffic(2e6));
        for v in &mut view[..=i] { v.generated += 2; }
        rep.lane_view(&view);
    }
    let v = read_record(&rep, rep.path().unwrap());
    let val = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap();
    assert_eq!((val("requests_running"), val("gen_tokens"), val("context_pos")), (4, 24, 41));
    assert_eq!(v.get("tok_per_launch").unwrap().as_f64(), Some(5.0));
    assert_eq!(v.get("accept_rate").unwrap().as_f64(), Some(0.333));
    let pr = v.get("profile").unwrap();
    assert!(pr.get("hbm").unwrap().get("gbps").unwrap().as_f64().unwrap() > 0.0);
    assert_eq!(pr.get("prefill").unwrap().get("launches").unwrap().as_u64(), Some(1));
    drop_and_retire(rep);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn interleaved_prompt_cursors_charge_each_lane_once() {
    let rep = LiveReporter::in_memory("engine", "test", "engine");
    rep.begin_lane(0, 32, "greedy", 1);
    rep.prefill_progress(8);
    rep.begin_lane(1, 16, "greedy", 2);
    rep.prefill_progress(8);
    rep.select_prefill_lane(0);
    rep.prefill_progress(24);
    rep.prefill_progress(24);
    assert_eq!(rep.shared.as_ref().unwrap().state.lock().unwrap().prefill_done, 32);
    rep.select_prefill_lane(1);
    rep.prefill_progress(16);
    rep.lane_first(7.0);
    rep.select_prefill_lane(0);
    rep.prefill_progress(32);
    rep.lane_first(9.0);
    let st = rep.shared.as_ref().unwrap().state.lock().unwrap();
    assert_eq!((st.prompt_tokens, st.prefill_done), (Some(48), 48));
    assert_eq!((st.gen_tokens, st.first_n, st.ttft_ms), (2, 2, Some(9.0)));
}

#[test]
fn request_lifecycle_reports_prefill_progress_decode_rates_and_idle() {
    let root = env::temp_dir().join(format!("gaudium_live_lifecycle_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    hold(&root, OWNER);
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
    let path = rep.path().unwrap().to_path_buf();
    let u = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_u64());
    let f = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64());
    let st =
        |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_str()).map(str::to_string);

    // ---- load -> idle
    rep.set_model("Qwen3-8B");
    rep.set_phase("loading", "uploading weights to HBM");
    assert_eq!(st(&read_record(&rep, &path), "phase").as_deref(), Some("loading"));
    rep.set_phase("idle", "ready");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
    assert_eq!(u(&v, "requests_running"), Some(0));
    assert_eq!(u(&v, "request_seq"), Some(0));
    assert!(
        v.get("prefill_pos").is_none(),
        "no prefill fields before a request"
    );

    // ---- request 1: prefill of 1000 tokens in tiles of 256
    rep.begin_request(1000, "K=0 BF16 greedy", "");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
    assert_eq!(u(&v, "request_seq"), Some(1));
    assert_eq!(u(&v, "gen_tokens"), Some(0));
    assert_eq!(
        st(&v, "notes").as_deref(),
        Some(""),
        "the load status note is not the request's note"
    );
    assert!(v.get("profile").is_none());

    let mut builds = 0u32;
    for done in [256u64, 512, 768, 1000] {
        thread::sleep(Duration::from_millis(4));
        open_write_gate(&rep);
        rep.prefill_tile(done, 37, (256 << 16) | 1, || {
            builds += 1;
            tiny_traffic(1e9)
        });
        let v = read_record(&rep, &path);
        assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
        assert_eq!(u(&v, "prefill_pos"), Some(done));
        assert_eq!(
            u(&v, "context_pos"),
            Some(done),
            "context follows the prefill cursor"
        );
        assert_eq!(u(&v, "prompt_tokens"), Some(1000));
        let run = f(&v, "prefill_tok_s_run").expect("running prefill rate");
        let win = f(&v, "prefill_tok_s").expect("windowed prefill rate");
        assert!(run > 0.0 && win > 0.0);
        assert!(v.get("decode_tok_s").unwrap().as_f64().is_none());
        assert!(v.get("ttft_ms").unwrap().as_f64().is_none());
        if done < 1000 {
            assert!(f(&v, "prefill_eta_s").is_some(), "an ETA while prefilling");
        }
        let pf = v
            .get("profile")
            .and_then(|p| p.get("prefill"))
            .expect("running entry");
        assert!(f(pf, "gb").unwrap() >= 1.0 && f(pf, "gbps").unwrap() > 0.0);
        let win = pf.get("hbm").expect("the prefill window from the first tile on");
        assert!(f(win, "gbps").unwrap() > 0.0 && f(win, "window_ms").unwrap() > 0.0);
        assert!(f(win, "peak_gbps").is_some());
        assert!(v.get("profile").unwrap().get("busy_pct").is_none());
    }
    assert_eq!(builds, 1, "the tile byte model is built once per key");
    let p = holder_progress(&root);
    assert!(
        p.starts_with("prefill 1000/1000 tok (100.0%)"),
        "progress line: {p}"
    );

    // ---- first token: prefill -> decode
    rep.first_token(Some(500.0), 1);
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("decode"));
    assert_eq!(f(&v, "ttft_ms"), Some(500.0));
    assert_eq!(u(&v, "gen_tokens"), Some(1));
    assert_eq!(u(&v, "context_pos"), Some(1001));
    assert_eq!(
        f(&v, "prefill_tok_s_run"),
        Some(2000.0),
        "1000 tokens / 0.5 s"
    );
    assert!(v.get("prefill_eta_s").unwrap().as_f64().is_none());
    let pf = v
        .get("profile")
        .and_then(|p| p.get("prefill"))
        .expect("prefill entry");
    assert_eq!(u(pf, "launches"), Some(4 * 37));
    assert_eq!(f(pf, "gb"), Some(4.0));
    assert_eq!(f(pf, "gbps"), Some(8.0));

    // ---- decode: 40 greedy launches
    let mut step_builds = 0u32;
    for _ in 0..40 {
        rep.launch_begin_with(1, || {
            step_builds += 1;
            tiny_traffic(2e9)
        });
        thread::sleep(Duration::from_micros(200));
        rep.launch_submitted();
        thread::sleep(Duration::from_millis(2));
        rep.step(1, 0, 0);
        thread::sleep(Duration::from_micros(300));
    }
    assert_eq!(step_builds, 1, "the step byte model is built once per key");
    open_write_gate(&rep);
    rep.launch_begin_with(1, || tiny_traffic(2e9));
    rep.launch_submitted();
    thread::sleep(Duration::from_millis(2));
    rep.step(1, 0, 0);
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("decode"));
    assert_eq!(u(&v, "gen_tokens"), Some(42));
    assert_eq!(u(&v, "context_pos"), Some(1042));
    let rate = f(&v, "decode_tok_s").unwrap();
    let rate_run = f(&v, "decode_tok_s_run").unwrap();
    assert!(rate > 50.0 && rate < 500.0, "decode rate {rate}");
    assert!(
        (rate - rate_run).abs() / rate < 0.01,
        "a young request: window = whole run"
    );
    assert_eq!(f(&v, "tok_per_launch"), Some(1.0));
    let ms = f(&v, "ms_per_launch").unwrap();
    assert!(
        (ms * rate / 1000.0 - 1.0).abs() < 0.01,
        "ms/launch x tok/s = tok/launch"
    );
    assert!(
        v.get("accept_rate").unwrap().as_f64().is_none(),
        "greedy: no acceptance"
    );
    let pr = v.get("profile").expect("profile block");
    let step_ms = f(pr, "step_ms").unwrap();
    let dev_ms = f(pr, "dev_ms").unwrap();
    assert!(
        dev_ms > 2.0 && dev_ms <= step_ms,
        "dev {dev_ms} step {step_ms}"
    );
    let busy = f(pr, "busy_pct").unwrap();
    assert!((busy + f(pr, "idle_pct").unwrap() - 100.0).abs() < 0.02);
    assert!(f(pr, "gap_ms_mean").unwrap() >= 0.3);
    let host = pr.get("host").unwrap();
    assert!(f(host, "launch_us").unwrap() >= 200.0);
    assert!(f(host, "wait_ms").unwrap() >= 2.0);
    let hbm = pr.get("hbm").unwrap();
    assert_eq!(f(hbm, "gb_per_step"), Some(2.0));
    let gbps = f(hbm, "gbps").unwrap();
    assert!(
        (gbps * step_ms / 1000.0 - 2.0).abs() < 0.05,
        "GB/s x step = GB/step"
    );
    assert!((f(hbm, "weights_gbps").unwrap() - gbps).abs() < 0.11);
    let split = pr.get("split_ms").unwrap();
    assert!((f(split, "verify").unwrap() - 0.75 * dev_ms).abs() < 0.01);
    assert!((f(split, "readout").unwrap() - 0.25 * dev_ms).abs() < 0.01);
    assert_eq!(f(split, "drafts"), Some(0.0));
    assert!(
        pr.get("prefill").is_some(),
        "the prefill entry stays during decode"
    );
    assert!(holder_progress(&root).starts_with("decode 42 tok, "));

    // ---- end: decode -> idle, last numbers kept
    rep.end_request();
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
    assert_eq!(u(&v, "requests_running"), Some(0));
    assert_eq!(st(&v, "outcome").as_deref(), Some("done"));
    assert_eq!(u(&v, "gen_tokens"), Some(42));
    assert!(f(&v, "decode_tok_s_run").is_some());
    assert!(holder_progress(&root).starts_with("idle, last request done: 42 tok at "));

    // ---- request 2: speculative steps, then cancelled
    rep.begin_request(10, "spec-chain K=4", "story");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("prefill"));
    assert_eq!(u(&v, "request_seq"), Some(2));
    assert_eq!(u(&v, "context_pos"), Some(0), "nothing prefilled yet");
    assert!(v.get("outcome").is_none());
    assert!(
        v.get("profile").is_none(),
        "the previous request's profile is gone"
    );
    assert!(v.get("decode_tok_s").unwrap().as_f64().is_none());
    rep.prefill_progress(10);
    rep.first_token(None, 1);
    for accepted in [4u64, 0, 2, 2] {
        thread::sleep(Duration::from_millis(2));
        rep.launch_begin();
        rep.launch_submitted();
        rep.step(accepted + 1, 4, accepted);
    }
    rep.set_method("spec-chain K=2");
    rep.end_request_with("cancelled");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
    assert_eq!(st(&v, "outcome").as_deref(), Some("cancelled"));
    assert_eq!(st(&v, "method").as_deref(), Some("spec-chain K=2"));
    assert_eq!(st(&v, "notes").as_deref(), Some("story"));
    assert_eq!(u(&v, "gen_tokens"), Some(1 + 12));
    assert_eq!(f(&v, "tok_per_launch"), Some(3.0));
    assert_eq!(f(&v, "accept_rate"), Some(0.5), "8 accepted of 16 drafted");
    let pr = v.get("profile").expect("timing without a byte model");
    assert!(pr.get("busy_pct").is_some() && pr.get("hbm").is_none());

    // ---- request 3: cancelled during prefill, straight back to idle
    rep.begin_request(5000, "K=0 BF16 greedy", "");
    rep.prefill_progress(256);
    rep.end_request_with("cancelled");
    let v = read_record(&rep, &path);
    assert_eq!(st(&v, "phase").as_deref(), Some("idle"));
    assert_eq!(u(&v, "prefill_pos"), Some(256));
    assert_eq!(
        u(&v, "context_pos"),
        Some(5000),
        "idle: prompt + generated, as before"
    );
    assert_eq!(u(&v, "gen_tokens"), Some(0));
    assert!(v.get("ttft_ms").unwrap().as_f64().is_none());

    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

struct FixedModel(f64);
impl LaunchModel for FixedModel {
    fn key(&self, drafted: u64, pos: u64) -> Option<u64> {
        (drafted > 0).then_some((drafted << 16) | (pos / 4096))
    }
    fn build(&self, key: u64) -> Traffic {
        tiny_traffic(self.0 * (key >> 16) as f64)
    }
}

#[test]
fn in_memory_reporter_feeds_launches_and_models_unmarked_steps_without_files() {
    let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
    assert!(!rep.is_enabled(), "an in-memory reporter writes no record");
    assert!(rep.path().is_none());
    let h = rep.profile_handle();
    assert!(h.is_live());
    let seen: Arc<Mutex<Vec<LaunchEvent>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = Arc::clone(&seen);
    h.set_launch_sink(Some(Box::new(move |ev| seen2.lock().unwrap().push(*ev))));
    rep.set_launch_model(Some(Box::new(FixedModel(1e9))));

    rep.begin_request(100, "dspine K=15,7 FP8 greedy", "");
    rep.prefill_progress(64);
    rep.first_token(Some(250.0), 1);
    // three speculative launches without launch marks: (emitted, drafted, accepted)
    for (e, d, a) in [(4u64, 7u64, 3u64), (1, 7, 0), (16, 15, 15)] {
        thread::sleep(Duration::from_millis(3));
        rep.step(e, d, a);
    }
    h.set_launch_sink(None);
    rep.step(2, 7, 1); // after the sink is cleared: logged, not delivered

    let evs = seen.lock().unwrap().clone();
    assert_eq!(evs[0].kind, LaunchKind::Prefill);
    assert_eq!((evs[0].prefill_pos, evs[0].gen_tokens), (64, 0));
    let evs = evs[1..].to_vec();
    assert_eq!(evs.len(), 4);
    assert_eq!(
        evs[0].prefill_pos, 100,
        "the whole prompt is in context at the first token"
    );
    assert_eq!(evs[0].kind, LaunchKind::First);
    assert_eq!((evs[0].gen_tokens, evs[0].launches), (1, 0));
    assert!((evs[0].ttft_ms - 250.0).abs() < 1e-9);
    assert_eq!(evs[1].kind, LaunchKind::Step);
    assert_eq!((evs[1].gen_tokens, evs[1].launches), (5, 1));
    assert_eq!((evs[1].launch_emitted, evs[1].launch_accepted), (4, 3));
    assert_eq!((evs[3].gen_tokens, evs[3].launches), (22, 3));
    assert_eq!((evs[3].drafted, evs[3].accepted), (29, 18));
    assert!(evs[3].decode_ms > evs[1].decode_ms && evs[1].decode_ms > 0.0);

    let sum = h.request_summary().unwrap();
    assert_eq!(sum.gen_tokens, 24);
    assert_eq!(sum.launches, 4);
    assert_eq!(
        sum.log.iter().map(|l| l.emitted).collect::<Vec<_>>(),
        vec![4, 1, 16, 2]
    );
    assert_eq!(
        sum.log.iter().map(|l| l.accepted).collect::<Vec<_>>(),
        vec![3, 0, 15, 1]
    );
    assert_eq!(sum.ttft_ms, Some(250.0));
    assert!(sum.accept_rate.is_some() && sum.tok_per_launch.is_some());

    // the unmarked launches still give an HBM flow and a split over the step time
    let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
    assert_eq!(prof.get("window_steps").and_then(|x| x.as_u64()), Some(4));
    assert!(prof.get("dev_ms").is_none() && prof.get("busy_pct").is_none());
    let hbm = prof.get("hbm").expect("modelled HBM flow");
    let gb = hbm.get("gb_per_step").and_then(|x| x.as_f64()).unwrap();
    // launches of 7, 7, 15 and 7 drafts at 1 GB per draft
    assert!((gb - 9.0).abs() < 1e-6, "gb_per_step {gb}");
    assert!(prof.get("split_ms").is_some());

    // a new request starts an empty log
    rep.end_request();
    rep.begin_request(10, "K=0 BF16 greedy", "");
    assert!(h.request_summary().unwrap().log.is_empty());
}

#[test]
fn marked_launches_ignore_the_launch_model() {
    let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
    let h = rep.profile_handle();
    rep.set_launch_model(Some(Box::new(FixedModel(1e9))));
    rep.begin_request(10, "K=0 BF16 greedy", "");
    rep.first_token(Some(20.0), 1);
    for _ in 0..3 {
        rep.launch_begin_with(1, || tiny_traffic(5e9));
        rep.launch_submitted();
        thread::sleep(Duration::from_millis(2));
        rep.step(1, 0, 0);
    }
    let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
    assert!(prof.get("dev_ms").is_some() && prof.get("busy_pct").is_some());
    let gb = prof
        .get("hbm")
        .and_then(|x| x.get("gb_per_step"))
        .and_then(|x| x.as_f64())
        .unwrap();
    assert!((gb - 5.0).abs() < 1e-6);
}

#[test]
fn lane_steps_carry_their_own_byte_model_and_override_a_stale_mark() {
    let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
    let h = rep.profile_handle();
    // a model left armed by a single-stream request must not charge the lane launches
    rep.set_launch_model(Some(Box::new(FixedModel(1e12))));
    rep.begin_request(10, "lanes", "");
    rep.first_token(Some(20.0), 1);
    let (two, one) = (lane_key(&("k0", vec![1u64, 1], 1u64)), lane_key(&("k0", vec![1u64], 1u64)));
    assert_ne!(two, one);
    assert!(two & LANE_KEY_BIT != 0 && two & (MODEL_KEY_BIT | PREFILL_KEY_BIT) == 0);
    // a launch mark nobody consumed (an errored launch) is not this launch's
    rep.launch_begin_with(7, || tiny_traffic(1e12));
    thread::sleep(Duration::from_millis(2));
    // two lanes' launches: 3 GB each, then one lane alone at 2 GB
    for _ in 0..2 {
        thread::sleep(Duration::from_millis(2));
        rep.step_with(2, 0, 0, two, || tiny_traffic(3e9));
    }
    thread::sleep(Duration::from_millis(2));
    rep.step_with(1, 0, 0, one, || tiny_traffic(2e9));
    // the cached model is reused for the key, whatever the second builder says
    thread::sleep(Duration::from_millis(2));
    rep.step_with(2, 0, 0, two, || tiny_traffic(9e12));
    let prof = json::parse_json(&h.final_snapshot().unwrap()).unwrap();
    assert_eq!(prof.get("window_steps").and_then(|x| x.as_u64()), Some(4));
    assert!(prof.get("dev_ms").is_none(), "lane launches are not marked");
    let gb = prof
        .get("hbm")
        .and_then(|x| x.get("gb_per_step"))
        .and_then(|x| x.as_f64())
        .unwrap();
    assert!((gb - 11.0 / 4.0).abs() < 1e-6, "gb_per_step {gb}");
    assert_eq!(h.request_summary().unwrap().gen_tokens, 8);
}

/// The process's one slot for the block that crosses to its server, empty, for one test at a time.
fn slot() -> std::sync::MutexGuard<'static, ()> {
    static SLOT: Mutex<()> = Mutex::new(());
    let slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    forward_profile();
    slot
}

#[test]
fn a_reporter_that_opened_its_card_forwards_a_block_with_what_it_measured_or_why_not() {
    let _slot = slot();
    let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
    rep.begin_request(5, "drafting", "");
    rep.first_token(Some(1.0), 1);
    rep.step(1, 0, 0);
    rep.end_request();
    assert_eq!((forward_profile(), rep.profile_snapshot()), (None, None), "this one did not open a card");
    // (nor did this one, on a test host: its card's place says so)
    rep.count_with(Meter::of_this_card());
    for _ in 0..2 {
        rep.begin_request(5, "drafting", "");
        assert_eq!(forward_profile().as_deref(), Some(""), "the block of the request before is gone");
        rep.prefill_progress(5);
        rep.first_token(Some(1.0), 1);
        live_profile::part(live_profile::Phase::Verify);
        std::thread::sleep(Duration::from_millis(2));
        live_profile::part(live_profile::Phase::Other);
        rep.step(3, 7, 2);
        rep.end_request();
        let block = forward_profile().unwrap();
        assert_eq!((forward_profile(), rep.profile_snapshot().as_ref()), (None, Some(&block)));
        let v = json::parse_json(&block).unwrap();
        assert!(v.get("hbm_why").and_then(|x| x.as_str()).unwrap().contains("one card"));
        let ms = |k: &str| v.get("split_ms").unwrap().get(k).and_then(|x| x.as_f64()).unwrap();
        assert!(ms("verify") >= 2.0 && ms("drafts") == 0.0);
        assert_eq!(v.get("window_steps").and_then(|x| x.as_u64()), Some(1));
    }
}

#[test]
fn a_lane_that_joins_ends_no_step_of_the_others() {
    use live_profile::{part, Phase};
    let _slot = slot();
    let rep = LiveReporter::in_memory("gaudium-rust", "v0.1", "engine");
    rep.count_with(Meter::of_this_card());
    // (a busy machine sleeps longer than it is told to)
    let run = |ms| {
        let began = Instant::now();
        part(Phase::Verify);
        thread::sleep(Duration::from_millis(ms));
        part(Phase::Other);
        began.elapsed().as_secs_f64() * 1e3
    };
    let steps = || {
        let v = json::parse_json(&rep.profile_handle().final_snapshot().unwrap()).unwrap();
        let ms = |v: &json::JsonValue, k: &str| v.get(k).and_then(|x| x.as_f64()).unwrap();
        (ms(&v, "window_steps"), ms(&v, "step_ms"), ms(v.get("split_ms").unwrap(), "verify"))
    };
    rep.begin_lane(0, 8, "draft", 1);
    run(1);
    rep.prefill_progress(8);
    rep.lane_first(1.0);
    rep.no_step();
    // the second lane's prompt is read, and its first token made, in a step of the first
    rep.begin_lane(1, 4, "draft", 2);
    let first = run(20);
    rep.prefill_progress(4);
    rep.lane_first(20.0);
    rep.step(1, 0, 0);
    let (n, step, verify) = steps();
    assert!(n == 1.0 && verify >= 20.0 && step > 0.99 * verify, "{step} {verify}");
    // the first lane has ended: the rows of a third one's prompt are no decode step
    let prompt = run(200);
    rep.no_step();
    let second = run(20);
    rep.step(1, 0, 0);
    let (n, step, verify) = steps();
    let most = (first + second + 0.75 * prompt) / 2.0;
    assert!(n == 2.0 && step < most && verify < most && step > 0.99 * verify, "{step} {verify}: runs of {first}, {prompt}, {second}");
}

#[test]
fn a_reporter_without_a_directory_is_a_no_op_unless_in_memory_is_enabled() {
    let rep = LiveReporter::disabled();
    assert!(!rep.profile_handle().is_live());
    rep.begin_request(1, "x", "");
    rep.first_token(None, 1);
    rep.step(1, 0, 0);
    assert!(rep.profile_handle().request_summary().is_none());
    assert!(rep.profile_handle().final_snapshot().is_none());
}

#[test]
fn engines_without_progress_reports_keep_the_base_protocol_fields() {
    let root = env::temp_dir().join(format!("gaudium_live_legacy_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
    let path = rep.path().unwrap().to_path_buf();
    rep.begin_request(300, "greedy", "explain");
    let v = read_record(&rep, &path);
    assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(300));
    assert!(v.get("prefill_pos").is_none());
    rep.first_token(Some(100.0), 1);
    rep.step(1, 0, 0);
    rep.end_request();
    let v = read_record(&rep, &path);
    assert_eq!(v.get("context_pos").and_then(|x| x.as_u64()), Some(302));
    assert!(
        v.get("profile").is_none(),
        "no launch marks, no profile block"
    );
    assert!(rep.profile_snapshot().is_none());
    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

/// A dashboard looks at the record every few seconds. These replies start and end between two looks.
#[test]
fn a_decode_between_two_looks_is_named_by_the_next_record() {
    let dir = env::temp_dir().join(format!("gaudium_published_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
    let path = rep.path().unwrap().to_path_buf();
    let phase = |r: &json::JsonValue| r.get("phase").unwrap().as_str().unwrap().to_string();
    let decode = |r: &json::JsonValue| {
        let p = r.get("published")?.get("decode")?;
        Some((p.get("ts")?.as_f64()?, p.get("request_seq")?.as_u64()?, p.get("gen_tokens")?.as_u64()?))
    };

    rep.set_phase("loading", "weights");
    read_record(&rep, &path);
    rep.begin_request(8192, "greedy", "");
    let first = read_record(&rep, &path);
    assert_eq!(phase(&first), "prefill");
    assert!(first.get("published").unwrap().get("loading").is_some());
    assert_eq!(decode(&first), None, "nothing decoded yet");

    // the reply is published while no one looks
    rep.first_token(Some(1.0), 1);
    rep.step(255, 0, 0);
    rep.flush_for_test();
    rep.end_request();
    rep.begin_request(131072, "greedy", "");
    let second = read_record(&rep, &path);
    assert_eq!(phase(&second), "prefill", "the look itself misses the decode");
    assert_eq!(second.get("pid").unwrap().as_u64(), first.get("pid").unwrap().as_u64());
    let ts = |r: &json::JsonValue| r.get("ts").unwrap().as_f64().unwrap();
    let (at, seq, tokens) = decode(&second).expect("the record names the published decode");
    assert!(ts(&first) <= at && at <= ts(&second), "{} {at} {}", ts(&first), ts(&second));
    assert_eq!((seq, tokens), (1, 256));

    // a decode whose record never reached the directory is not claimed
    fs::remove_file(&path).unwrap();
    fs::create_dir(&path).unwrap();
    rep.first_token(Some(1.0), 1);
    rep.flush_for_test();
    rep.end_request();
    rep.flush_for_test();
    fs::remove_dir(&path).unwrap();
    assert_eq!(decode(&read_record(&rep, &path)), Some((at, 1, 256)));

    drop_and_retire(rep);
    // another opener starts with no history
    let next = LiveReporter::in_dir(&dir, "gaudium-rust", "test", "engine", false);
    next.begin_request(1, "greedy", "");
    let r = read_record(&next, next.path().unwrap());
    assert_eq!(decode(&r), None);
    drop_and_retire(next);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn startup_and_request_updates_are_written_by_the_worker() {
    let (root, dir) = lock_root("writer");
    let me = thread::current().id();
    hold(&root, OWNER);

    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_path_buf();
    let writer = writer_of(&rep);
    writer.wait_flushes_for_test(1);
    assert!(path.is_file(), "the worker publishes the first record");
    assert_ne!(writer.last_writer(), Some(me));

    // one whole request, every call of it on this thread
    rep.set_model("Qwen3.8-27B");
    rep.begin_request(39, "K=0 BF16", "");
    rep.prefill_progress(0);
    rep.prefill_progress(39);
    rep.first_token(Some(35.2), 1);
    rep.step(1, 0, 0);
    rep.end_request();

    // the newest state reaches the file, and it was not this thread that wrote it
    let target = writer.requested_for_test();
    writer.wait_completed_for_test(target);
    let raw = fs::read_to_string(&path).unwrap();
    let v = json::parse_json(&raw).expect("valid JSON record");
    assert_eq!(v.get("model").and_then(|x| x.as_str()), Some("Qwen3.8-27B"));
    assert_eq!(v.get("phase").and_then(|x| x.as_str()), Some("idle"));
    assert_eq!(v.get("request_seq").and_then(|x| x.as_u64()), Some(1));
    assert_eq!(v.get("outcome").and_then(|x| x.as_str()), Some("done"));
    assert_ne!(writer.last_writer(), Some(me), "a request's thread does no file write");

    drop(rep);
    writer.wait_retired_for_test();
    assert!(!path.exists(), "the writer removed the record on drop");
    let _ = fs::remove_dir_all(&root);
}

// A FIFO with no reader makes the writer's open of the holder metadata block inside the
// filesystem. Opening a reader resumes it. No sleeps are needed to keep the disk blocked.
fn stalled_metadata(name: &str) -> (PathBuf, PathBuf) {
    let (root, dir) = lock_root(name);
    hold(&root, OWNER);
    block_metadata(&root);
    (root, dir)
}

fn block_metadata(root: &Path) {
    let meta = root.join(".meta");
    fs::remove_file(&meta).unwrap();
    assert!(gaudium_base::process::Command::new("mkfifo").arg(&meta).status().unwrap().success());
}

fn read_metadata_fifo(root: &Path) -> fs::File {
    use std::os::unix::fs::OpenOptionsExt;
    const O_NONBLOCK: i32 = 0o4000;
    fs::OpenOptions::new().read(true).custom_flags(O_NONBLOCK).open(root.join(".meta")).unwrap()
}

#[test]
fn a_stall_is_charged_to_its_part_and_to_the_update_that_waited() {
    let (root, dir) = lock_root("stall-parts");
    hold(&root, OWNER);
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), false);
    let writer = writer_of(&rep);
    rep.flush_for_test();
    let before = writer.path_writes_for_test();
    block_metadata(&root);
    rep.set_phase("prefill", "holds the writer");
    writer.wait_path_writes_for_test(before + 1); // its record is in place, the holder note blocks
    rep.set_phase("decode", "waits for the writer");
    let stall = Duration::from_millis(60);
    thread::sleep(stall);
    let _reader = read_metadata_fifo(&root);
    rep.flush_for_test();

    let tally = writer.tally_for_test.lock().unwrap().clone();
    let (longest, _) = tally.longest.unwrap();
    assert!(tally.slow >= 1 && longest.of(timing::Part::Holder) >= stall, "{tally:?}");
    assert!(longest.of(timing::Part::Rename) < longest.of(timing::Part::Holder), "{tally:?}");
    assert!(tally.forced_longest >= stall, "{tally:?}");
    assert!(tally.oldest >= stall, "{tally:?}");
    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_slow_wake_before_a_fast_publication_is_told() {
    let (root, dir) = lock_root("slow-wake");
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
    let writer = writer_of(&rep);
    rep.flush_for_test();
    let delay = Duration::from_millis(60);
    writer.request_with_slow_wake_for_test(delay);
    rep.flush_for_test();
    let tally = writer.tally_for_test.lock().unwrap().clone();
    assert!(tally.wake_longest >= delay / 2 && tally.forced_longest >= delay, "{tally:?}");
    drop_and_retire(rep);
    writer.wait_closed_for_test();
    let line = writer.closing_for_test.lock().unwrap().clone();
    assert!(line.contains("writer awake after"), "{line}");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn an_update_asked_for_before_the_state_is_read_counts_for_that_record() {
    let (root, dir) = lock_root("early-update");
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
    let writer = writer_of(&rep);
    rep.flush_for_test();
    let before = writer.tally_for_test.lock().unwrap().clone();
    let shared = Arc::clone(rep.shared.as_ref().unwrap());
    let target;
    {
        let mut st = shared.state.lock().unwrap();
        st.phase = "prefill".into();
        writer::request_write(&shared, true);
        let start = Instant::now();
        while writer.pending_for_test() > 0 {
            assert!(start.elapsed() < writer::TEST_WATCHDOG, "the writer did not take the update");
            thread::sleep(Duration::from_millis(1));
        }
        // taken, and the writer waits for the state: this one is in the same record
        writer::request_write(&shared, true);
        target = writer.requested_for_test();
    }
    writer.wait_completed_for_test(target);
    let after = writer.tally_for_test.lock().unwrap().clone();
    assert_eq!(after.publications, before.publications + 2, "{after:?}");
    assert_eq!(after.forced, before.forced + 1, "the second write held no new update: {after:?}");
    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_stalled_destination_does_not_block_a_request_and_publishes_the_newest_state() {
    use std::sync::mpsc;

    let (root, dir) = stalled_metadata("stall-request");
    let (opened, path_and_writer) = mpsc::channel();
    let (begin, wait) = mpsc::channel();
    let (answered, answer) = mpsc::channel();
    let (stop, retire) = mpsc::channel();
    let writer_root = root.clone();
    let caller = thread::spawn(move || {
        let rep = LiveReporter::in_dir_as(&dir, &writer_root, Some(OWNER), false);
        let msg = (rep.path().unwrap().to_owned(), writer_of(&rep));
        if opened.send(msg).is_err() || wait.recv().is_err() {
            return;
        }
        rep.begin_request(39, "K=0 BF16", "superseded");
        rep.first_token(Some(10.0), 1);
        rep.step(1, 0, 0);
        rep.end_request_with("done");
        let _ = answered.send(());
        let _ = retire.recv();
    });

    let started = path_and_writer.recv_timeout(writer::TEST_WATCHDOG);
    let Ok((path, writer)) = started else {
        drop(begin);
        let _reader = read_metadata_fifo(&root);
        caller.join().unwrap();
        panic!("reporter construction waited for the destination");
    };
    writer.wait_path_writes_for_test(1);
    begin.send(()).unwrap();
    let result = answer.recv_timeout(writer::TEST_WATCHDOG);
    let old = fs::read_to_string(&path).unwrap();
    let target = writer.requested_for_test();
    let _reader = read_metadata_fifo(&root);
    assert!(result.is_ok(), "the reporting caller waited for the destination");
    assert!(!old.contains(r#""request_seq":1"#), "the writer was still in its first write");

    writer.wait_completed_for_test(target);
    let final_raw = fs::read_to_string(&path).unwrap();
    assert!(
        final_raw.contains(r#""outcome":"done""#) && final_raw.contains(r#""gen_tokens":2"#),
        "the final state was stranded after the destination recovered: {final_raw}"
    );
    stop.send(()).unwrap();
    caller.join().unwrap();
    writer.wait_retired_for_test();
    assert!(!path.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_stalled_destination_does_not_block_reporter_teardown() {
    use std::sync::mpsc;

    let (root, dir) = stalled_metadata("stall-drop");
    let (opened, path_and_writer) = mpsc::channel();
    let (stop, retire) = mpsc::channel();
    let (closed, done) = mpsc::channel();
    let writer_root = root.clone();
    let caller = thread::spawn(move || {
        let rep = LiveReporter::in_dir_as(&dir, &writer_root, Some(OWNER), true);
        let msg = (rep.path().unwrap().to_owned(), writer_of(&rep));
        if opened.send(msg).is_ok() && retire.recv().is_ok() {
            rep.set_phase("closing", "device released");
            drop(rep);
            let _ = closed.send(());
        }
    });

    let started = path_and_writer.recv_timeout(writer::TEST_WATCHDOG);
    let result = if let Ok((_, writer)) = &started {
        writer.wait_path_writes_for_test(1);
        stop.send(()).unwrap();
        // The FIFO has no reader yet, so the writer stays blocked until `read_metadata_fifo`
        // below; returning before then proves teardown detached rather than waiting for I/O.
        done.recv_timeout(writer::TEST_WATCHDOG)
    } else {
        drop(stop);
        Err(mpsc::RecvTimeoutError::Timeout)
    };
    let _reader = read_metadata_fifo(&root);
    caller.join().unwrap();
    assert!(result.is_ok(), "reporter teardown waited for the blocked writer");
    let (path, writer) = started.unwrap();
    writer.wait_retired_for_test();
    assert!(!path.exists(), "the writer never removed the closed record");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_detached_writer_removes_the_hbm_sidecar_before_releasing_the_owner() {
    let (root, dir) = lock_root("shm-detach");
    hold(&root, OWNER);
    let shm = root.join("mem_usage");
    let path = dir.join("status.json");
    let state = Arc::new(Mutex::new(State::new("test".into(), "v1".into(), "engine".into(), OWNER.into())));
    let w = Arc::new(writer::Writer::new(
        Arc::clone(&state), true, path.clone(), dir.join(".status.tmp"), None, Some(root.clone()),
        Some(root.join("holder")), Some(root.join(".holder.tmp")), Some(OWNER.into()), Some(shm.clone()),
    ));
    let run = Arc::clone(&w);
    let rep = LiveReporter {
        worker: Some(gaudium_base::threads::spawn(move || run.run())),
        shared: Some(Arc::new(Shared {
            state, writer: Some(Arc::clone(&w)), sink: Mutex::new(None), model: Mutex::new(None), meter: Mutex::new(None),
        })),
    };
    rep.set_hbm_bytes(5, 0, 0, 0, 0);
    rep.flush_for_test();
    assert!(shm.is_file());
    let before = w.path_writes_for_test();
    block_metadata(&root);
    rep.set_phase("closing", "test cleanup");
    w.wait_path_writes_for_test(before + 1);
    assert!(fs::read_to_string(&path).unwrap().contains("test cleanup"));
    drop(rep);
    let removed_at_drop = !shm.exists();
    let _reader = read_metadata_fifo(&root);
    w.wait_retired_for_test();
    assert!(!path.exists());
    assert!(removed_at_drop && !shm.exists(), "the old sidecar outlived its opener");
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn the_writer_recovers_a_poisoned_state_and_removes_the_record() {
    let (root, dir) = lock_root("poison-state");
    let rep = LiveReporter::in_dir(&dir, "engine", "test", "engine", true);
    rep.flush_for_test();
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    let before = writer.flushes_for_test();
    let state = Arc::clone(&rep.shared.as_ref().unwrap().state);
    assert!(thread::spawn(move || {
        let mut s = state.lock().unwrap();
        s.model = "poisoned state".into();
        panic!("made-up state owner panic");
    }).join().is_err());
    writer.wait_flushes_for_test(before + 1);
    assert!(fs::read_to_string(&path).unwrap().contains("poisoned state"));
    drop(rep);
    writer.wait_retired_for_test();
    assert!(!path.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_panicked_writer_removes_its_record_and_the_replacement_can_publish() {
    let (root, dir) = lock_root("poison-writer");
    let mut rep = LiveReporter::in_dir(&dir, "engine", "test", "engine", true);
    rep.flush_for_test();
    let path = rep.path().unwrap().to_owned();
    // Keep the first writer's gate alive and poisoned for the replacement to take.
    let _gate = writer::record_gate(&path);
    let w = writer_of(&rep);
    let w_poison = Arc::clone(&w);
    assert!(thread::spawn(move || {
        let _last = w_poison.last_writer.lock().unwrap();
        panic!("made-up writer failure");
    }).join().is_err());
    rep.set_model("wake panicking writer");
    w.wait_retired_for_test();
    assert!(threads::wait(rep.worker.take().unwrap()).is_err());
    assert!(!path.exists(), "the panicked writer left its record");

    let next = LiveReporter::in_dir(&dir, "engine", "test", "engine", true);
    next.set_model("replacement");
    assert_eq!(read_record(&next, &path).get("model").unwrap().as_str(), Some("replacement"));
    drop(rep);
    drop_and_retire(next);
    assert!(!path.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
#[ignore = "invoked in a subprocess with a blocked private destination"]
fn stalled_exit_child() {
    let Some(root) = env::var_os("GAUDIUM_TEST_STALLED_EXIT").map(PathBuf::from) else { return };
    let rep = LiveReporter::in_dir_as(&root.join("live"), &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    rep.flush_for_test();
    let before = writer.path_writes_for_test();
    block_metadata(&root);
    rep.set_phase("closing", "blocked child");
    writer.wait_path_writes_for_test(before + 1);
    assert!(fs::read_to_string(&path).unwrap().contains("blocked child"));
    drop(rep);
}

#[test]
fn a_blocked_writer_does_not_hold_the_process_open() {
    let (root, dir) = lock_root("stalled-exit");
    hold(&root, OWNER);
    let mut child = gaudium_base::process::Command::new(env::current_exe().unwrap())
        .args(["--ignored", "--exact", "live_report::tests::stalled_exit_child"])
        .env("GAUDIUM_TEST_STALLED_EXIT", &root)
        .stdout(gaudium_base::process::Stdio::piped())
        .spawn().unwrap();
    let start = Instant::now();
    let exited = loop {
        if child.try_wait().unwrap().is_some() {
            break true;
        }
        if start.elapsed() >= writer::TEST_WATCHDOG {
            break false;
        }
        thread::sleep(Duration::from_millis(5));
    };
    if !exited {
        let _ = child.kill();
        let _ = child.wait();
        panic!("the child waited for the blocked writer");
    }
    // A nested libtest result would also be counted by the sharded suite.
    let pid = child.id();
    let output = child.wait_with_output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stdout));
    // The writer could be killed by process exit before it has a chance to unlink.
    // If a record is left, it names the retired child rather than another opener.
    for record in fs::read_dir(dir).unwrap().flatten().filter(|f| f.path().extension().is_some_and(|e| e == "json")) {
        let raw = fs::read_to_string(record.path()).unwrap();
        let json = json::parse_json(&raw).unwrap();
        assert_eq!(json.get("pid").and_then(|v| v.as_u64()), Some(u64::from(pid)));
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn a_forced_write_still_waiting_at_drop_is_written_first() {
    use writer::{configure_next_writer_for_test, TestDropMode, TestEvent, TestWriterConfig};

    let (root, dir) = lock_root("drop");

    // 1. Healthy (non-detached) drop: hold the worker after its initial flush, queue a forced
    //    update, confirm stop is requested while that write is still pending, then release and
    //    verify from events that both the JSON record and the holder note are published strictly
    //    before cleanup unlinks the record. Neither the pause nor Drop uses a clock to choose
    //    the branch.
    hold(&root, OWNER);
    let model = "Qwen3.8-27B-pending";
    configure_next_writer_for_test(TestWriterConfig {
        hold_after_flush: true,
        drop_mode: TestDropMode::WaitForWorker,
    });
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    let _release = ReleaseFlush(Arc::clone(&writer));

    writer.wait_until_held_after_flush_for_test();
    assert!(
        !fs::read_to_string(root.join("holder")).unwrap().contains(model),
        "initial flush unexpectedly saw the later model"
    );

    rep.set_model(model);
    assert_eq!(writer.pending_for_test(), 1, "forced write must be pending before drop");

    let dropper = thread::spawn(move || drop(rep));
    writer.wait_until_stop_requested_for_test();
    assert_eq!(writer.pending_for_test(), 1, "forced write must still be pending when stop is requested");

    writer.release_flush_for_test();
    dropper.join().unwrap();
    writer.wait_retired_for_test();

    let events = writer.events_for_test();
    let published_at = events.iter().position(|ev| {
        matches!(
            ev,
            TestEvent::Published {
                record_json: Some(json),
                holder_text: Some(holder),
                detached: false,
            } if json.contains(model) && holder.contains(&format!("note={model} "))
        )
    });
    let cleaned_at = events.iter().position(|ev| {
        matches!(ev, TestEvent::CleaningUp { record_existed: true })
    });
    assert!(
        matches!((published_at, cleaned_at), (Some(p), Some(c)) if p < c),
        "expected pending forced write and holder note to publish before cleanup: {events:?}"
    );
    assert!(
        fs::read_to_string(root.join("holder")).unwrap().contains(&format!("note={model} ")),
        "holder record missed the pending note"
    );
    assert!(!path.exists(), "cleanup must unlink the record after publishing");

    // 2. Detached drop (selected by event while the worker is paused): Drop detaches without
    //    waiting on a clock, and once released the worker still publishes the pending JSON
    //    record before cleanup while leaving the holder file untouched after detach.
    hold(&root, OWNER);
    let detached_model = "Qwen3.8-27B-detached";
    configure_next_writer_for_test(TestWriterConfig {
        hold_after_flush: true,
        drop_mode: TestDropMode::DetachWhileRunning,
    });
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    let _release_detached = ReleaseFlush(Arc::clone(&writer));

    writer.wait_until_held_after_flush_for_test();
    rep.set_model(detached_model);
    assert_eq!(writer.pending_for_test(), 1, "forced write must be pending before detached drop");

    drop(rep);
    assert!(writer.is_detached_for_test(), "drop must have detached while the worker was paused");
    assert_eq!(writer.pending_for_test(), 1, "forced write must still be pending after detach");

    writer.release_flush_for_test();
    writer.wait_retired_for_test();

    let events = writer.events_for_test();
    let published_at = events.iter().position(|ev| {
        matches!(
            ev,
            TestEvent::Published {
                record_json: Some(json),
                detached: true,
                ..
            } if json.contains(detached_model)
        )
    });
    let cleaned_at = events.iter().position(|ev| {
        matches!(ev, TestEvent::CleaningUp { record_existed: true })
    });
    assert!(
        matches!((published_at, cleaned_at), (Some(p), Some(c)) if p < c),
        "expected detached worker to still publish pending JSON before cleanup: {events:?}"
    );
    assert!(
        !fs::read_to_string(root.join("holder")).unwrap().contains(detached_model),
        "detached worker must not touch the holder record after detach"
    );
    assert!(!path.exists(), "detached worker must still unlink its record");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn the_writer_recovers_a_poisoned_mailbox_and_publishes_the_pending_write() {
    use writer::{configure_next_writer_for_test, TestDropMode, TestEvent, TestWriterConfig};

    let (root, dir) = lock_root("poison-mailbox");

    // 1. Poison `wake` while the worker is paused right before reacquiring it after a flush,
    //    then queue a forced update and drop: stop, request, and run must all recover the
    //    poisoned mailbox, publish the pending update before cleanup, and unlink the record.
    hold(&root, OWNER);
    let model = "Qwen3.8-27B-poison-mailbox";
    configure_next_writer_for_test(TestWriterConfig {
        hold_after_flush: true,
        drop_mode: TestDropMode::WaitForWorker,
    });
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    let _release = ReleaseFlush(Arc::clone(&writer));

    writer.wait_until_held_after_flush_for_test();
    writer.poison_wake_for_test();

    rep.set_model(model);
    assert_eq!(writer.pending_for_test(), 1, "forced write must be queued on poisoned mailbox");

    let dropper = thread::spawn(move || drop(rep));
    writer.wait_until_stop_requested_for_test();
    assert_eq!(writer.pending_for_test(), 1, "forced write must stay pending until worker resumes");

    writer.release_flush_for_test();
    dropper.join().unwrap();
    writer.wait_retired_for_test();

    let events = writer.events_for_test();
    let published_at = events.iter().position(|ev| {
        matches!(
            ev,
            TestEvent::Published {
                record_json: Some(json),
                holder_text: Some(holder),
                detached: false,
            } if json.contains(model) && holder.contains(&format!("note={model} "))
        )
    });
    let cleaned_at = events.iter().position(|ev| {
        matches!(ev, TestEvent::CleaningUp { record_existed: true })
    });
    assert!(
        matches!((published_at, cleaned_at), (Some(p), Some(c)) if p < c),
        "expected poisoned mailbox writer to publish pending update before cleanup: {events:?}"
    );
    assert!(
        fs::read_to_string(root.join("holder")).unwrap().contains(&format!("note={model} ")),
        "holder record missed the update after mailbox poison"
    );
    assert!(!path.exists(), "cleanup must unlink the record after mailbox poison");

    // 2. Poison `wake` while the worker is already waiting in `changed.wait_timeout`, then queue
    //    a forced update and retire cleanly.
    hold(&root, OWNER);
    let idle_model = "Qwen3.8-27B-poison-idle";
    configure_next_writer_for_test(TestWriterConfig {
        hold_after_flush: false,
        drop_mode: TestDropMode::WaitForWorker,
    });
    let rep = LiveReporter::in_dir_as(&dir, &root, Some(OWNER), true);
    let path = rep.path().unwrap().to_owned();
    let writer = writer_of(&rep);
    rep.flush_for_test();
    writer.poison_wake_for_test();

    rep.set_model(idle_model);
    let target = writer.requested_for_test();
    writer.wait_completed_for_test(target);
    assert!(fs::read_to_string(&path).unwrap().contains(idle_model));
    assert!(fs::read_to_string(root.join("holder")).unwrap().contains(&format!("note={idle_model} ")));
    drop_and_retire(rep);
    assert!(!path.exists(), "idle poisoned-mailbox writer must unlink its record");

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn step_timed_with_records_busy_pct_and_clamps_queue_ahead() {
    let root = env::temp_dir().join(format!("gaudium_live_timed_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let dir = root.join("live");
    fs::create_dir_all(&dir).unwrap();
    let rep = LiveReporter::in_dir(&dir, "gaudium-rust", "v0.1", "engine", false);
    let path = rep.path().unwrap().to_path_buf();
    rep.begin_request(16, "dflash2 K=1,3,7 FP8 greedy", "");
    rep.first_token(Some(10.0), 1);

    let mk_tr = || {
        let mut tr = Traffic::default();
        tr.read = 6_000_000_000.0;
        tr.bytes[0][0] = 6_000_000_000.0;
        tr
    };

    // Step 1: non-overlapped launch (host gap before begin).
    thread::sleep(Duration::from_millis(5));
    let t0_a = Instant::now();
    let sub_a = Instant::now();
    thread::sleep(Duration::from_millis(10));
    // Pretend Step 2 was queued ahead while Step 1 was still running.
    let t0_b = Instant::now();
    let sub_b = Instant::now();
    thread::sleep(Duration::from_millis(5));
    rep.step_timed_with(2, 1, 1, t0_a, sub_a, lane_key(&1u64), mk_tr);

    // Step 2 lands after Step 1 even though t0_b < prev.
    thread::sleep(Duration::from_millis(10));
    rep.step_timed_with(2, 1, 1, t0_b, sub_b, lane_key(&1u64), mk_tr);
    rep.end_request();

    let v = read_record(&rep, &path);
    let prof = v.get("profile").expect("profile block present");
    let step_ms = prof.get("step_ms").and_then(|x| x.as_f64()).expect("step_ms");
    let dev_ms = prof.get("dev_ms").and_then(|x| x.as_f64()).expect("dev_ms");
    let busy_pct = prof
        .get("busy_pct")
        .and_then(|x| x.as_f64())
        .expect("busy_pct");
    assert!(dev_ms > 0.0 && dev_ms <= step_ms + 0.05, "dev_ms={dev_ms} step_ms={step_ms}");
    assert!(busy_pct > 0.0 && busy_pct <= 100.0, "busy_pct={busy_pct}");
    drop_and_retire(rep);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_job_tag_wins_over_the_fallback_unless_it_is_empty() {
    use std::os::unix::ffi::OsStrExt;
    let of = |tag: Option<OsString>| {
        job_tag_in(&move |k| (k == "GAUDI_LIVE_TAG").then(|| tag.clone()).flatten(), "tool")
    };
    assert_eq!(of(Some(OsString::from("ig-20261226-1"))), "ig-20261226-1");
    assert_eq!(of(Some(OsString::from(""))), "tool");
    assert_eq!(of(Some(std::ffi::OsStr::from_bytes(b"bad\xff").to_os_string())), "tool");
    assert_eq!(of(None), "tool");
}
