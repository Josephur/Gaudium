//! Tests of the flight recorder's options, file format and polling schedule.

use super::recorder::Schedule;
use super::storage::RecordFile;
use super::*;


fn v(a: &[&str]) -> Vec<String> {
    a.iter().map(|s| s.to_string()).collect()
}

fn take_all(args: &mut Vec<String>) -> Result<Option<Config>, String> {
    let mut o = FrontOptions::default();
    while o.take_one(args)? {}
    o.finish()
}

#[test]
fn flags_are_taken_from_the_front_in_any_order() {
    let mut a = v(&["gaudium", MIB_FLAG, "64", FLAG, "/x/fr.bin", SLEEP_FLAG, "0", "--serve"]);
    let c = take_all(&mut a).unwrap().unwrap();
    assert_eq!(a, v(&["gaudium", "--serve"]));
    assert_eq!(c, Config { path: "/x/fr.bin".into(), sleep_us: 0, mib: 64 });
}

#[test]
fn defaults_and_absence() {
    let mut a = v(&["gaudium", FLAG, "fr.bin", "--generate"]);
    let c = take_all(&mut a).unwrap().unwrap();
    assert_eq!((c.sleep_us, c.mib), (DEFAULT_SLEEP_US, DEFAULT_MIB));
    assert_eq!((DEFAULT_SLEEP_US, DEFAULT_MIB), (200, 256));
    let mut b = v(&["gaudium", "--generate", "--prompt", FLAG]);
    assert_eq!(take_all(&mut b).unwrap(), None);
    assert_eq!(b, v(&["gaudium", "--generate", "--prompt", FLAG]));
}

#[test]
fn bad_values_are_refused() {
    for bad in [
        v(&["gaudium", FLAG]),
        v(&["gaudium", FLAG, "--serve"]),
        v(&["gaudium", SLEEP_FLAG, "x", FLAG, "f"]),
        v(&["gaudium", SLEEP_FLAG, "1000001", FLAG, "f"]),
        v(&["gaudium", MIB_FLAG, "0", FLAG, "f"]),
        v(&["gaudium", MIB_FLAG, "16385", FLAG, "f"]),
        v(&["gaudium", SLEEP_FLAG, "10", "--serve"]),
    ] {
        let mut a = bad.clone();
        assert!(take_all(&mut a).is_err(), "{bad:?}");
    }
}

#[test]
fn device_file_names() {
    assert!(is_accel_device("/dev/accel/accel0"));
    assert!(is_accel_device("/dev/accel/accel12"));
    assert!(!is_accel_device("/dev/accel/accel_controlD0"));
    assert!(!is_accel_device("/dev/accel/accel"));
    assert!(!is_accel_device("/dev/null"));
}

#[test]
fn plan_reads_only_inside_the_block() {
    let objs = pool_objects();
    assert_eq!(objs.len(), 896 + 2063);
    // the driver's block on the card: 81920 bytes
    let off = plan_offsets(&objs, 81920).unwrap();
    assert_eq!(off[0], 1024 * 4);
    assert_eq!(*off.last().unwrap(), 4110 * 4);
    // a block one byte short of the last object's word is refused at that object
    assert_eq!(plan_offsets(&objs, 4110 * 4 + 3), Err(4110));
    assert_eq!(plan_offsets(&objs, 4110 * 4 + 4).map(|o| o.len()), Ok(objs.len()));
}

#[test]
fn ring_wraps_inside_the_file() {
    let dir = std::env::temp_dir().join(format!("gdm-fr-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("ring.bin");
    let mut rf = RecordFile::create(&path, 1, 0).unwrap();
    let cap = rf.capacity;
    assert_eq!(cap, (1 << 20) / 16);
    for i in 0..cap + 5 {
        rf.put(i, KIND_CHANGE | 3, (i % 4096) as u16, i as u32);
    }
    rf.set_state(STATE_STOPPED);
    drop(rf);
    let b = std::fs::read(&path).unwrap();
    assert_eq!(b.len() as u64, HEADER_BYTES + (1 << 20));
    assert_eq!(&b[..8], &MAGIC);
    let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    assert_eq!(u64_at(24), cap); // capacity
    assert_eq!(u64_at(32), cap + 5); // count
    // slot 0 holds record number cap (the ring wrapped), slot 5 the oldest one kept
    assert_eq!(u64_at(4096), cap);
    assert_eq!(u64_at(4096 + 5 * 16), 5);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_later_session_continues_the_file() {
    let dir = std::env::temp_dir().join(format!("gdm-fr-sess-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("s.bin");
    let mut rf = RecordFile::create(&path, 1, 200).unwrap();
    rf.begin_session(0);
    rf.put(5, KIND_MARK, MARK_SESSION, 0);
    rf.set_u64(|h| unsafe { std::ptr::addr_of_mut!((*h).t_end_ns) }, 9);
    rf.set_state(STATE_STOPPED);
    rf.begin_session(1);
    rf.put(10, KIND_MARK, MARK_SESSION, 1);
    // SAFETY: header of the mapping just made
    let (state, session, t_end, count) = unsafe {
        let h = rf.header();
        ((*h).state, (*h).session, (*h).t_end_ns, (*h).count)
    };
    assert_eq!((state, session, t_end, count), (STATE_STARTING, 1, 0, 2));
    drop(rf);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn header_layout() {
    // the analyser reads these offsets
    let h = std::mem::MaybeUninit::<Header>::uninit();
    let base = h.as_ptr() as usize;
    let off = |p: *const u8| p as usize - base;
    unsafe {
        let p = h.as_ptr();
        assert_eq!(off(std::ptr::addr_of!((*p).state) as *const u8), 20);
        assert_eq!(off(std::ptr::addr_of!((*p).capacity) as *const u8), 24);
        assert_eq!(off(std::ptr::addr_of!((*p).count) as *const u8), 32);
        assert_eq!(off(std::ptr::addr_of!((*p).max_read_ns) as *const u8), 88);
        assert_eq!(off(std::ptr::addr_of!((*p).pid) as *const u8), 96);
        assert_eq!(off(std::ptr::addr_of!((*p).block_addr) as *const u8), 120);
        assert_eq!(off(std::ptr::addr_of!((*p).note) as *const u8), 136);
    }
    assert_eq!(std::mem::size_of::<Header>(), 392);
}

#[test]
fn schedule_hot_and_cold() {
    let mut s = Schedule::new(5);
    assert_eq!(s.next_cold(3).collect::<Vec<_>>(), vec![0, 1, 2]);
    s.changed(3, 10);
    // hot objects are skipped by the cold sweep and count against its quota
    assert_eq!(s.next_cold(3).collect::<Vec<_>>(), vec![4, 0]);
    assert_eq!(s.hot, vec![3]);
    s.cool(10 + HOT_NS);
    assert_eq!(s.hot, vec![3]);
    s.cool(11 + HOT_NS);
    assert!(s.hot.is_empty() && !s.is_hot[3]);
}
