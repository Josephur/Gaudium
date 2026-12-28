//! Unit tests for file store quota, count limits, chunked reservations, ownership, and id recovery.

use super::meta::id_num;
use super::*;

fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("gaudium-files-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    d
}

#[test]
fn files_are_stored_counted_and_kept_across_a_restart() {
    let d = tmp("store");
    let s = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).unwrap();
    let me = Owner::of_key("k1");
    let a = s
        .create(&me, "dir/a.txt", None, "user_data", false, b"hello")
        .unwrap();
    assert!(a.id.starts_with("file-") && a.id.len() == 29, "{}", a.id);
    assert_eq!(
        (a.filename.as_str(), a.bytes, a.mime_type.as_str()),
        ("a.txt", 5, "text/plain")
    );
    let b = s
        .create(
            &me,
            "b.png",
            None,
            "vision",
            false,
            b"\x89PNG\r\n\x1a\nrest",
        )
        .unwrap();
    assert_eq!(b.mime_type, "image/png");
    assert_eq!(s.usage(), (5 + 12, 100 - 17, 100));
    // ownership: another key finds nothing
    let other = Owner::of_key("k2");
    assert!(matches!(s.get(&other, &a.id), Err(FileError::NotFound(_))));
    assert!(s.list(&other).is_empty());
    assert!(matches!(
        s.delete(&other, &a.id),
        Err(FileError::NotFound(_))
    ));
    // per-file cap and quota, refused with their numbers
    assert_eq!(
        s.create(&me, "big", None, "batch", false, &[b'x'; 61]),
        Err(FileError::TooLarge { cap: 60 })
    );
    s.create(&me, "c", None, "batch", false, &[b'x'; 60])
        .unwrap();
    // the upload can reserve only the 23 free bytes: it is refused past them, unread
    match s.create(&me, "d", None, "batch", false, &[b'x'; 30]) {
        Err(FileError::OverQuota {
            size,
            used,
            free,
            quota,
            partial,
        }) => {
            assert_eq!((size, used, free, quota, partial), (24, 77, 23, 100, true))
        }
        r => panic!("{r:?}"),
    }
    assert_eq!(s.usage(), (77, 23, 100));
    // a delete gives the bytes back once
    s.delete(&me, &a.id).unwrap();
    assert_eq!(s.usage().0, 72);
    assert!(matches!(s.delete(&me, &a.id), Err(FileError::NotFound(_))));
    assert_eq!(s.usage().0, 72);
    // a deleted file leaves the index
    assert_eq!(s.lock().files.len(), 2);
    drop(s);
    // a restart reads the files back, and never hands out a deleted id again
    let s = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).unwrap();
    assert_eq!(s.usage().0, 72);
    assert_eq!(s.list(&me).len(), 2);
    assert_eq!(s.get(&me, &b.id).unwrap(), b);
    let e = s.create(&me, "e", None, "batch", false, b"e").unwrap();
    assert!(id_num(&e.id).unwrap() > id_num(&a.id).unwrap().max(id_num(&b.id).unwrap()) + 1);
    let mut content = String::new();
    s.open_content(&me, &b.id)
        .unwrap()
        .1
        .read_to_string(&mut content)
        .ok();
    let (_, bytes) = s.read_limited(&me, &b.id, 100).unwrap().unwrap();
    assert_eq!(bytes, b"\x89PNG\r\n\x1a\nrest");
    assert_eq!(s.read_limited(&me, &b.id, 4).unwrap(), Err(12));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_counter_saved_past_the_last_file_is_kept() {
    let d = tmp("counter");
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let me = Owner::everyone();
    let a = s.create(&me, "a", None, "batch", false, b"a").unwrap();
    let b = s.create(&me, "b", None, "batch", false, b"b").unwrap();
    s.delete(&me, &b.id).unwrap();
    drop(s);
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let c = s.create(&me, "c", None, "batch", false, b"c").unwrap();
    assert!(id_num(&c.id).unwrap() > id_num(&b.id).unwrap());
    assert_eq!(
        s.list(&me).iter().map(|m| m.id.clone()).collect::<Vec<_>>(),
        [a.id, c.id]
    );
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_quota_lowered_below_the_files_kept_is_refused_at_start() {
    // the review's scenario: quota 100, files of 60 + 40 bytes, restart at 50. Before the
    // start check, deleting the 60-byte file freed 60 bytes against the quota of 50 and a
    // 60-byte upload was then stored (100 bytes held against 50).
    let d = tmp("lowered");
    let me = Owner::everyone();
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let big = s
        .create(&me, "a", None, "batch", false, &[b'a'; 60])
        .unwrap();
    s.create(&me, "b", None, "batch", false, &[b'b'; 40])
        .unwrap();
    drop(s);
    let e = FileStore::open(&d, 50, 100, DEFAULT_MAX_FILES).err().expect("refused");
    assert!(
        e.contains("hold 100 bytes") && e.contains("(50 bytes)"),
        "{e}"
    );
    // at the old quota it starts; with the 60-byte file gone the lower quota is kept
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    s.delete(&me, &big.id).unwrap();
    drop(s);
    let s = FileStore::open(&d, 50, 100, DEFAULT_MAX_FILES).unwrap();
    assert_eq!(s.usage(), (40, 10, 50));
    assert!(matches!(
        s.create(&me, "c", None, "batch", false, &[b'c'; 60]),
        Err(FileError::OverQuota { .. })
    ));
    assert_eq!(s.usage(), (40, 10, 50));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn uploads_in_progress_reserve_their_room_and_give_it_back_once() {
    let d = tmp("reserve");
    let me = Owner::everyone();
    let s = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).unwrap();
    // a declared 60 bytes are reserved before any byte is read
    let a = s.stage(Some(60), &mut &[b'a'; 60][..]).unwrap();
    assert_eq!(s.usage(), (60, 40, 100));
    // an upload of unknown size reserves the cap, at most the free bytes: it stages 40
    // bytes and is refused past them
    let b = s.stage(None, &mut &[b'b'; 50][..]).unwrap();
    assert_eq!(s.usage(), (100, 0, 100));
    assert_eq!(b.size(), 41);
    assert!(matches!(
        s.precheck(&b),
        Err(FileError::OverQuota {
            free: 40,
            partial: true,
            ..
        })
    ));
    assert_eq!(fs::metadata(&b.path).unwrap().len(), 40);
    drop(b);
    assert_eq!(s.usage(), (60, 40, 100));
    // a commit gives the reservation back and takes the file's bytes, once
    let m = s.commit(a, &me, "a", None, "batch", false).unwrap();
    assert_eq!((m.bytes, s.usage()), (60, (60, 40, 100)));
    let c = s.stage(None, &mut &b"small"[..]).unwrap();
    assert_eq!(s.usage(), (100, 0, 100));
    s.commit(c, &me, "c", None, "batch", false).unwrap();
    assert_eq!(s.usage(), (65, 35, 100));
    // a refused commit gives the reservation back too
    let e = s.stage(Some(10), &mut &[b'e'; 20][..]).unwrap();
    assert!(s.commit(e, &me, "e", None, "batch", false).is_err());
    assert_eq!(s.usage(), (65, 35, 100));
    let leftovers: Vec<_> = fs::read_dir(&d)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".staging-"))
        .collect();
    assert!(leftovers.is_empty());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn files_of_no_bytes_are_bounded_by_the_file_count() {
    // the review's scenario: with no free bytes, uploads of no bytes were each stored, so
    // the index and the directory grew without bound; the file count refuses them
    let d = tmp("count");
    let me = Owner::everyone();
    let s = FileStore::open(&d, 10, 10, 50).unwrap();
    s.create(&me, "full", None, "batch", false, &[b'f'; 10])
        .unwrap();
    assert_eq!(s.usage(), (10, 0, 10));
    let mut ids = Vec::new();
    for i in 0..49 {
        ids.push(s.create(&me, &format!("e{i}"), None, "batch", false, b"").unwrap().id);
    }
    assert_eq!(s.file_count(), (50, 50));
    for _ in 0..200 {
        assert_eq!(
            s.create(&me, "more", None, "batch", false, b""),
            Err(FileError::TooManyFiles { live: 50, max: 50 })
        );
    }
    // a refusal leaves the count, the bytes and the directory as they were
    assert_eq!((s.file_count(), s.usage()), ((50, 50), (10, 0, 10)));
    assert_eq!(fs::read_dir(&d).unwrap().count(), 2 * 50 + 1);
    // an upload in progress holds a slot; dropped, it gives it back
    s.delete(&me, &ids.pop().unwrap()).unwrap();
    assert_eq!(s.file_count(), (49, 50));
    let staged = s.stage(Some(0), &mut &b""[..]).unwrap();
    assert_eq!(s.file_count(), (50, 50));
    assert!(matches!(
        s.stage(Some(0), &mut &b""[..]),
        Err(FileError::TooManyFiles { .. })
    ));
    drop(staged);
    assert_eq!(s.file_count(), (49, 50));
    // a refused commit gives its slot back (once, at its drop)
    let big = s.stage(Some(5), &mut &[b'b'; 5][..]).unwrap();
    assert!(matches!(
        s.commit(big, &me, "b", None, "batch", false),
        Err(FileError::OverQuota { .. })
    ));
    assert_eq!(s.file_count(), (49, 50));
    s.create(&me, "last", None, "batch", false, b"").unwrap();
    assert_eq!(s.file_count(), (50, 50));
    drop(s);
    // a restart counts every file found, and refuses more than the bound
    let s = FileStore::open(&d, 10, 10, 50).unwrap();
    assert_eq!(s.file_count(), (50, 50));
    assert!(matches!(
        s.create(&me, "more", None, "batch", false, b""),
        Err(FileError::TooManyFiles { .. })
    ));
    drop(s);
    let e = FileStore::open(&d, 10, 10, 49).err().expect("refused");
    assert!(e.contains("holds 50 files") && e.contains("(49)"), "{e}");
    // files whose metadata cannot be read are counted too
    fs::write(d.join(format!("{}.json", ids[0])), b"not json").unwrap();
    let s = FileStore::open(&d, 10, 10, 50).unwrap();
    assert_eq!(s.file_count(), (50, 50));
    assert_eq!(s.unreachable(&me), (1, 0));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn the_default_file_count() {
    assert_eq!(DEFAULT_MAX_FILES, 10_000);
    assert_eq!(FileStoreOptions::default().max_files, DEFAULT_MAX_FILES);
}

#[test]
fn no_upload_is_stored_once_the_ids_run_out() {
    let d = tmp("ids");
    fs::create_dir_all(&d).unwrap();
    fs::write(d.join(NEXT_FILE), format!("{}\n", ID_LIMIT - 2)).unwrap();
    let me = Owner::everyone();
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let last = s.create(&me, "a", None, "batch", false, b"a").unwrap();
    assert_eq!(id_num(&last.id), Some(ID_LIMIT - 2));
    assert_eq!(
        s.create(&me, "b", None, "batch", false, b"b"),
        Err(FileError::IdsExhausted)
    );
    assert_eq!(s.usage(), (1, 99, 100));
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn files_of_another_key_are_hidden_and_reported() {
    let d = tmp("foreign");
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let old = Owner::of_key("old");
    let f = s.create(&old, "a", None, "batch", false, b"abc").unwrap();
    drop(s);
    // the key changed: the file is not served to the new one, and counted at start
    let s = FileStore::open(&d, 100, 100, DEFAULT_MAX_FILES).unwrap();
    let new = Owner::of_config(Some("new"));
    assert!(s.list(&new).is_empty());
    assert!(matches!(s.get(&new, &f.id), Err(FileError::NotFound(_))));
    assert!(matches!(s.delete(&new, &f.id), Err(FileError::NotFound(_))));
    assert_eq!(s.unreachable(&new), (1, 3));
    assert_eq!(s.unreachable(&old), (0, 0));
    assert_eq!(s.get(&old, &f.id).unwrap().id, f.id);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn names_and_media_types() {
    assert_eq!(
        detect_mime(Some("text/html\n\n<script>alert(1)</script>"), "a", b"x"),
        "text/plain"
    );
    assert_eq!(
        detect_mime(Some("text/html\r\nX-Other: 1"), "a.png", b"x"),
        "image/png"
    );
    assert!(is_media_type("application/vnd.api+json"));
    assert!(!is_media_type("text/html x"));
    assert!(!is_media_type("text/"));
    assert!(!is_media_type("text/a/b"));
    assert_eq!(clean_filename("C:\\x\\y.pdf"), "y.pdf");
    assert_eq!(clean_filename("../"), "unnamed");
    assert_eq!(clean_filename("a\u{0}b"), "ab");
    assert_eq!(
        detect_mime(Some("image/x-portable-pixmap"), "a", b"P6\n"),
        "image/x-portable-pixmap"
    );
    assert_eq!(
        detect_mime(Some("text/plain"), "a", b"%PDF-1.7"),
        "application/pdf"
    );
    assert_eq!(detect_mime(None, "in.jsonl", b"{}"), "application/jsonl");
    assert_eq!(
        detect_mime(Some("application/octet-stream"), "x", b"plain words"),
        "text/plain"
    );
    assert_eq!(
        detect_mime(None, "x", b"\x00\x01\x02"),
        "application/octet-stream"
    );
    assert_eq!(detect_mime(None, "x", "caf\u{e9}".as_bytes()), "text/plain");
    assert_eq!(id_num("file-00000000002a0123456789ab"), Some(42));
    assert_eq!(id_num("file-xyz"), None);
    assert_eq!(id_num("file_00000000002a0123456789ab"), None);
}

/// A chunked body that sends `first` bytes, then waits until its channel closes.
struct Trickle {
    first: usize,
    rx: std::sync::mpsc::Receiver<()>,
}

impl Read for Trickle {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.first > 0 {
            let n = self.first.min(buf.len());
            buf[..n].fill(b'x');
            self.first -= n;
            return Ok(n);
        }
        let _ = self.rx.recv();
        Ok(0)
    }
}

#[test]
fn slow_chunked_uploads_hold_what_they_sent_and_a_sized_upload_still_fits() {
    let d = tmp("slow-chunked");
    let quota = 16 << 20;
    let s = FileStore::open(&d, quota, quota, DEFAULT_MAX_FILES).unwrap();
    let me = Owner::of_key("k");
    std::thread::scope(|scope| {
        let mut senders = Vec::new();
        let mut slow = Vec::new();
        for _ in 0..2 {
            let (tx, rx) = std::sync::mpsc::channel();
            senders.push(tx);
            let s = &s;
            slow.push(scope.spawn(move || {
                s.stage(None, &mut Trickle { first: 1024, rx }).map(|st| st.size())
            }));
        }
        let t0 = std::time::Instant::now();
        while s.usage().0 < 2 * UPLOAD_STEP_BYTES {
            assert!(t0.elapsed().as_secs() < 10, "{:?}", s.usage());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        // each slow upload holds its first step, not the per-file cap (the whole quota)
        assert_eq!(s.usage().0, 2 * UPLOAD_STEP_BYTES);
        let sized = vec![b'y'; (quota - 2 * UPLOAD_STEP_BYTES) as usize];
        let m = s.create(&me, "sized", None, "batch", false, &sized).unwrap();
        assert_eq!(m.bytes, sized.len() as u64);
        drop(senders);
        for t in slow {
            assert_eq!(t.join().unwrap().unwrap(), 1024);
        }
    });
    // the slow uploads' reservations are given back when they drop
    assert_eq!(s.usage().0, quota - 2 * UPLOAD_STEP_BYTES);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_chunked_upload_grows_to_its_size_and_stops_at_the_cap_or_the_free_bytes() {
    let d = tmp("grow");
    let cap = 3 * UPLOAD_STEP_BYTES;
    let s = FileStore::open(&d, 8 * UPLOAD_STEP_BYTES, cap, DEFAULT_MAX_FILES).unwrap();
    let me = Owner::of_key("k");
    let body: Vec<u8> = (0..cap as usize - 5).map(|i| (i % 251) as u8).collect();
    let st = s.stage(None, &mut &body[..]).unwrap();
    assert_eq!(st.size(), body.len() as u64);
    let m = s.commit(st, &me, "grown", None, "batch", false).unwrap();
    let (_, mut f) = s.open_content(&me, &m.id).unwrap();
    let mut back = Vec::new();
    f.read_to_end(&mut back).unwrap();
    assert!(back == body, "content differs");
    assert_eq!(s.usage().0, body.len() as u64);
    // past the cap: refused as too large, read one byte past it
    let big = vec![0u8; cap as usize + 100];
    let st = s.stage(None, &mut &big[..]).unwrap();
    assert_eq!(st.size(), cap + 1);
    assert_eq!(s.precheck(&st), Err(FileError::TooLarge { cap }));
    drop(st);
    // past the free bytes (fewer than the cap now): refused over quota, partial
    let fill = vec![0u8; 2 * UPLOAD_STEP_BYTES as usize];
    for _ in 0..2 {
        s.create(&me, "fill", None, "batch", false, &fill).unwrap();
    }
    let free = s.usage().1;
    assert!(free < cap);
    let st = s.stage(None, &mut &big[..free as usize + 10]).unwrap();
    assert_eq!(st.size(), free + 1);
    assert!(matches!(s.precheck(&st), Err(FileError::OverQuota { partial: true, .. })));
    drop(st);
    assert_eq!(s.usage().0, (body.len() + 2 * fill.len()) as u64);
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn uploads_in_progress_are_bounded_and_given_back_once() {
    let d = tmp("uploads");
    let s = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).unwrap();
    let a = s.begin_upload(2).unwrap();
    let b = s.begin_upload(2).unwrap();
    assert!(s.begin_upload(2).is_none());
    drop(a);
    let c = s.begin_upload(2).unwrap();
    assert!(s.begin_upload(2).is_none());
    drop((b, c));
    assert!(s.begin_upload(1).is_some());
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn the_id_counter_on_disk_never_goes_back() {
    let d = tmp("next");
    let s = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).unwrap();
    let read = || fs::read_to_string(d.join(NEXT_FILE)).unwrap();
    s.persist_next(7).unwrap();
    s.persist_next(5).unwrap();
    assert_eq!(read(), "7\n");
    s.persist_next(9).unwrap();
    assert_eq!(read(), "9\n");
    let _ = fs::remove_dir_all(&d);
}

#[test]
fn a_file_with_an_id_at_the_limit_refuses_the_start() {
    let d = tmp("id-limit");
    fs::create_dir_all(&d).unwrap();
    let id = format!("file-{:012x}{:012x}", ID_LIMIT - 1, 0);
    fs::write(d.join(format!("{id}.data")), b"abc").unwrap();
    fs::write(d.join(format!("{id}.json")), b"{}").unwrap();
    let e = FileStore::open(&d, 100, 60, DEFAULT_MAX_FILES).err().expect("refused");
    assert!(e.contains("id limit") && e.contains(&id), "{e}");
    let _ = fs::remove_dir_all(&d);
}
