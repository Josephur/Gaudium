//! Tests of the bulk copies on a scripted device.

use super::*;
use std::cell::{Cell, RefCell};

const MIB: usize = 1 << 20;
const BASE: u64 = 0x4000_0000;

/// `bytes` bytes that differ from place to place (built once, copied for each test).
fn pattern(bytes: usize) -> Vec<u8> {
    static PATTERN: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let p = PATTERN.get_or_init(|| {
        (0..16 * MIB)
            .map(|i| ((i * 2654435761) >> 7) as u8)
            .collect()
    });
    p[..bytes].to_vec()
}

/// One queued command of the made-up link.
struct Cmd {
    serial: usize,
    to_host: bool,
    dev: u64,
    host: *mut u8,
    len: usize,
}

/// A device made of host memory behind a [`Link`]. As on the card, a command only moves
/// its bytes once it is waited for (by the mark of its ring buffer, or by a drain): a copy
/// loop that read a ring buffer before waiting for it, or filled one again before its
/// transfers ran, moves the wrong bytes here too. `fail_at`: the enqueue with this serial
/// number fails.
struct FakeLink {
    mem: RefCell<Vec<u8>>,
    queue: RefCell<Vec<Cmd>>,
    marks: RefCell<Vec<(usize, bool)>>,
    serial: Cell<usize>,
    fail_at: Cell<Option<usize>>,
    ran: Cell<usize>,
}

impl FakeLink {
    fn new(bytes: usize, bufs: usize) -> Self {
        Self {
            mem: RefCell::new(pattern(bytes)),
            queue: RefCell::new(Vec::new()),
            marks: RefCell::new(vec![(0, true); bufs]),
            serial: Cell::new(0),
            fail_at: Cell::new(None),
            ran: Cell::new(0),
        }
    }

    fn enqueue(
        &self,
        to_host: bool,
        dev: u64,
        host: *mut u8,
        len: usize,
    ) -> Result<(), SynapseError> {
        let serial = self.serial.get();
        self.serial.set(serial + 1);
        if self.fail_at.get() == Some(serial) {
            return Err(SynapseError::Guard(format!(
                "made-up failure of command {serial}"
            )));
        }
        self.queue.borrow_mut().push(Cmd {
            serial,
            to_host,
            dev,
            host,
            len,
        });
        Ok(())
    }

    /// Runs the queued commands of one direction that `keep` does not hold back.
    fn run(&self, to_host: bool, before: usize) {
        let mut queue = self.queue.borrow_mut();
        let mut mem = self.mem.borrow_mut();
        queue.retain(|c| {
            if c.to_host != to_host || c.serial >= before {
                return true;
            }
            let at = (c.dev - BASE) as usize;
            // SAFETY: the ring and the tests keep `host` valid for `len` bytes.
            unsafe {
                if c.to_host {
                    std::ptr::copy_nonoverlapping(mem[at..at + c.len].as_ptr(), c.host, c.len);
                } else {
                    std::ptr::copy_nonoverlapping(
                        c.host,
                        mem[at..at + c.len].as_mut_ptr(),
                        c.len,
                    );
                }
            }
            self.ran.set(self.ran.get() + 1);
            false
        });
    }

    fn queued(&self) -> usize {
        self.queue.borrow().len()
    }
}

impl Link for FakeLink {
    unsafe fn enqueue_d2h(
        &self,
        dev_addr: u64,
        bytes: u64,
        host: *mut u8,
    ) -> Result<(), SynapseError> {
        self.enqueue(true, dev_addr, host, bytes as usize)
    }

    unsafe fn enqueue_h2d(
        &self,
        host: *const u8,
        bytes: u64,
        dev_addr: u64,
    ) -> Result<(), SynapseError> {
        self.enqueue(false, dev_addr, host as *mut u8, bytes as usize)
    }

    fn mark(&self, buf: usize, to_host: bool) -> Result<(), SynapseError> {
        self.marks.borrow_mut()[buf] = (self.serial.get(), to_host);
        Ok(())
    }

    fn wait(&self, buf: usize) -> Result<(), SynapseError> {
        let (before, to_host) = self.marks.borrow()[buf];
        self.run(to_host, before);
        Ok(())
    }

    fn drain(&self, to_host: bool) -> Result<(), SynapseError> {
        self.run(to_host, usize::MAX);
        Ok(())
    }
}

/// Pieces of uneven sizes over 15 MiB of device memory, some following each other on the
/// device (they become one command), some not, one larger than two ring buffers; their host
/// places are in another order, with gaps.
fn pieces(host: &mut [u8]) -> Vec<Piece> {
    let lens = [
        3 * MIB + 17,
        4096,
        1,
        2 * MIB,
        5 * MIB + 3,
        123_456,
        2 * MIB - 4097,
        700_000,
    ];
    // device: the first four follow each other; then a gap before each of the others
    let mut dev = Vec::new();
    let mut at = 0usize;
    for (i, &len) in lens.iter().enumerate() {
        if i >= 4 {
            at += 8192 + i;
        }
        dev.push(at);
        at += len;
    }
    assert!(at <= 15 * MIB);
    // host: back to front, 64 bytes apart
    let mut out = Vec::new();
    let mut end = host.len();
    for (i, &len) in lens.iter().enumerate() {
        end -= len + 64;
        out.push(Piece {
            dev: BASE + dev[i] as u64,
            // SAFETY: inside `host`.
            host: unsafe { host.as_mut_ptr().add(end) },
            len,
        });
    }
    out
}

fn host_of(p: &Piece) -> &[u8] {
    // SAFETY: the piece's host range is live for the test.
    unsafe { std::slice::from_raw_parts(p.host, p.len) }
}

fn dev_of(link: &FakeLink, p: &Piece) -> Vec<u8> {
    let at = (p.dev - BASE) as usize;
    link.mem.borrow()[at..at + p.len].to_vec()
}

#[test]
fn a_copy_to_the_host_brings_every_piece_through_a_ring_smaller_than_the_copy() {
    for threads in [1usize, 2, 3] {
        // three buffers of 2 MiB for 13 MiB of pieces: the ring goes round twice
        let ring = XferRing::on_host_memory(3, 2 * MIB, threads);
        let link = FakeLink::new(15 * MIB, 3);
        let mut host = vec![0u8; 16 * MIB];
        let ps = pieces(&mut host);
        let (done, st) = unsafe { ring.d2h_on(&link, &ps, &mut || false) }.unwrap();
        assert_eq!(done, ps.len());
        for (i, p) in ps.iter().enumerate() {
            assert!(
                host_of(p) == dev_of(&link, p),
                "piece {i}, {threads} thread(s)"
            );
        }
        let total: usize = ps.iter().map(|p| p.len).sum();
        assert_eq!(st.bytes, total as u64);
        // nothing is left queued, and pieces that follow each other on the device and in
        // the ring went as one command
        assert_eq!(link.queued(), 0);
        assert_eq!(st.commands as usize, link.ran.get());
        let slices = total.div_ceil(2 * MIB) + ps.len();
        assert!(
            (st.commands as usize) < slices - 3,
            "{} commands",
            st.commands
        );
    }
}

#[test]
fn a_copy_to_the_device_brings_every_piece_through_a_ring_smaller_than_the_copy() {
    for threads in [1usize, 2] {
        let ring = XferRing::on_host_memory(3, 2 * MIB, threads);
        let link = FakeLink::new(15 * MIB, 3);
        let mut host: Vec<u8> = (0..16 * MIB).map(|i| ((i * 40503) >> 5) as u8).collect();
        let ps = pieces(&mut host);
        let before = link.mem.borrow().clone();
        let st = unsafe { ring.h2d_on(&link, &ps) }.unwrap();
        for (i, p) in ps.iter().enumerate() {
            assert!(
                host_of(p) == dev_of(&link, p),
                "piece {i}, {threads} thread(s)"
            );
        }
        assert_eq!(link.queued(), 0);
        assert_eq!(st.bytes, ps.iter().map(|p| p.len as u64).sum::<u64>());
        // device bytes outside the pieces are as they were
        let mut expect = before;
        for p in &ps {
            let at = (p.dev - BASE) as usize;
            expect[at..at + p.len].copy_from_slice(host_of(p));
        }
        assert!(*link.mem.borrow() == expect);
    }
}

#[test]
fn a_copy_that_is_stopped_reports_only_whole_pieces_and_leaves_nothing_queued() {
    // how often an unstopped copy asks
    let asks = {
        let ring = XferRing::on_host_memory(3, 2 * MIB, 2);
        let link = FakeLink::new(15 * MIB, 3);
        let mut host = vec![0u8; 16 * MIB];
        let ps = pieces(&mut host);
        let mut n = 0usize;
        unsafe {
            ring.d2h_on(&link, &ps, &mut || {
                n += 1;
                false
            })
        }
        .unwrap();
        n
    };
    assert!(asks > 8);
    let mut seen = std::collections::BTreeSet::new();
    for stop_at in 0..=asks {
        let ring = XferRing::on_host_memory(3, 2 * MIB, 2);
        let link = FakeLink::new(15 * MIB, 3);
        let mut host = vec![0xEEu8; 16 * MIB];
        let ps = pieces(&mut host);
        let mut n = 0usize;
        let (done, _) = unsafe {
            ring.d2h_on(&link, &ps, &mut || {
                n += 1;
                n > stop_at
            })
        }
        .unwrap();
        // every piece counted as done is whole in host memory
        for (i, p) in ps.iter().take(done).enumerate() {
            assert!(
                host_of(p) == dev_of(&link, p),
                "stop at {stop_at}: piece {i}"
            );
        }
        // whatever was queued when it stopped was waited for before it returned
        assert_eq!(link.queued(), 0, "stop at {stop_at}");
        seen.insert(done);
    }
    // it stopped at the start, in the middle and not at all
    assert!(
        seen.contains(&0) && seen.contains(&8) && seen.len() > 3,
        "{seen:?}"
    );
}

#[test]
fn a_failed_command_leaves_nothing_queued_in_either_direction_or_in_the_probe() {
    // which commands an unfailed run queues
    let count = |run: &dyn Fn(&XferRing, &FakeLink, &[Piece]) -> bool| {
        let ring = XferRing::on_host_memory(3, 2 * MIB, 2);
        let link = FakeLink::new(15 * MIB, 3);
        let mut host = vec![0u8; 16 * MIB];
        let ps = pieces(&mut host);
        assert!(run(&ring, &link, &ps));
        link.serial.get()
    };
    let to_host: &dyn Fn(&XferRing, &FakeLink, &[Piece]) -> bool =
        &|ring, link, ps| unsafe { ring.d2h_on(link, ps, &mut || false) }.is_ok();
    let to_dev: &dyn Fn(&XferRing, &FakeLink, &[Piece]) -> bool =
        &|ring, link, ps| unsafe { ring.h2d_on(link, ps) }.is_ok();
    let probe: &dyn Fn(&XferRing, &FakeLink, &[Piece]) -> bool = &|ring, link, _| {
        ring.link_rates_on(link, BASE, 15 * MIB as u64, 12 * MIB as u64, MIB)
            .is_ok()
    };
    for (name, run) in [
        ("to host", to_host),
        ("to device", to_dev),
        ("probe", probe),
    ] {
        let n = count(run);
        assert!(n >= 6, "{name}: {n} commands");
        for fail_at in 0..n {
            let ring = XferRing::on_host_memory(3, 2 * MIB, 2);
            let link = FakeLink::new(15 * MIB, 3);
            let mut host = vec![0u8; 16 * MIB];
            let ps = pieces(&mut host);
            link.fail_at.set(Some(fail_at));
            assert!(
                !run(&ring, &link, &ps),
                "{name}: command {fail_at} failed unnoticed"
            );
            // every command queued before the one that failed has run: none can touch
            // the ring or the caller's memory after the error is returned
            assert_eq!(link.queued(), 0, "{name}: failure of command {fail_at}");
            assert_eq!(
                link.ran.get(),
                fail_at,
                "{name}: failure of command {fail_at}"
            );
        }
    }
}

#[test]
fn the_link_probe_stays_inside_the_device_bytes_it_is_given() {
    let ring = XferRing::on_host_memory(3, 2 * MIB, 1);
    let link = FakeLink::new(15 * MIB, 3);
    let before = link.mem.borrow().clone();
    // a round of three buffers of 2 MiB in commands of 512 KiB: 12 commands a round
    let (down, up) = ring
        .link_rates_on(&link, BASE, 15 * MIB as u64, 12 * MIB as u64, 512 * 1024)
        .unwrap();
    assert!(down > 0 && up > 0);
    assert_eq!(link.ran.get(), 2 * 2 * 12);
    // what the device holds was read and written back unchanged
    assert!(*link.mem.borrow() == before);
    // a device range smaller than one round is refused before anything is queued
    let small = FakeLink::new(15 * MIB, 3);
    assert!(ring
        .link_rates_on(
            &small,
            BASE,
            6 * MIB as u64 - 1,
            12 * MIB as u64,
            512 * 1024
        )
        .is_err());
    assert_eq!(small.serial.get(), 0);
}

#[test]
fn the_probe_is_refused_when_the_host_cannot_hold_its_buffers() {
    use crate::hostmem::{Group, HostMemory};
    let gib = 1u64 << 30;
    let ring = XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES);
    assert_eq!(ring, 256 << 20);
    // the default probe: 2 GiB of device bytes, a host-copy test of two 1 GiB buffers
    let host = |bytes: u64| HostMemory::of_host(bytes);
    assert!(probe_admission(2 * gib, gib, ring, &host(2 * gib + ring)).is_ok());
    let e = probe_admission(2 * gib, gib, ring, &host(2 * gib + ring - 1)).unwrap_err();
    assert!(
        e.contains("needs 2.25 GiB") && e.contains("2.25 GiB are available"),
        "{e}"
    );
    // a probe of 1 GiB holds more in its host-copy test (two buffers) than in its copies
    assert!(probe_admission(gib, gib, ring, &host(2 * gib + ring)).is_ok());
    assert!(probe_admission(gib, gib, ring, &host(2 * gib)).is_err());
    // a control group above the process bounds it, whatever the host has
    let limited = HostMemory {
        host_available: 64 * gib,
        groups: vec![
            Group {
                limit: None,
                high: None,
                in_use: Some(gib),
            },
            Group {
                limit: Some(3 * gib),
                high: None,
                in_use: Some(gib),
            },
        ],
        unread: None,
    };
    let e = probe_admission(2 * gib, gib, ring, &limited).unwrap_err();
    assert!(
        e.contains("2.00 GiB are available") && e.contains("the group above"),
        "{e}"
    );
    assert!(probe_admission(gib, 256 << 20, ring, &limited).is_ok());
}

#[test]
fn the_drain_runs_whatever_the_enqueue_returned_and_the_first_error_wins() {
    let drained = Cell::new(0);
    let sync = |r: Result<(), &'static str>| {
        let d = &drained;
        move || {
            d.set(d.get() + 1);
            r
        }
    };
    assert_eq!(then_drained(|| Ok::<_, &str>(7), sync(Ok(()))), Ok(7));
    assert_eq!(
        then_drained(|| Err::<u8, _>("enqueue"), sync(Ok(()))),
        Err("enqueue")
    );
    assert_eq!(
        then_drained(|| Err::<u8, _>("enqueue"), sync(Err("sync"))),
        Err("enqueue")
    );
    assert_eq!(
        then_drained(|| Ok::<_, &str>(7), sync(Err("sync"))),
        Err("sync")
    );
    assert_eq!(drained.get(), 4);
}

#[test]
fn host_copies_are_exact_for_every_thread_count_and_cut() {
    let n = 5 * 1024 * 1024 + 123;
    let src: Vec<u8> = (0..n).map(|i| (i * 131 % 251) as u8).collect();
    for threads in [1usize, 2, 3, 4, 7] {
        // several jobs of uneven sizes, one of them larger than a thread's share
        let cuts = [0usize, 17, 4096, 1_000_000, 1_000_001, 4_500_000, n];
        let mut ring = src.clone();
        let mut host = vec![0u8; n];
        let jobs: Vec<Job> = cuts
            .windows(2)
            .map(|w| Job {
                ring: unsafe { ring.as_mut_ptr().add(w[0]) },
                host: unsafe { host.as_mut_ptr().add(w[0]) },
                len: w[1] - w[0],
            })
            .collect();
        unsafe { run_jobs(&jobs, threads, true) };
        assert!(host == src, "to host, threads {threads}");
        ring.iter_mut().for_each(|b| *b = 0);
        unsafe { run_jobs(&jobs, threads, false) };
        assert!(ring == src, "to ring, threads {threads}");
    }
}

#[test]
fn stream_copy_equals_a_plain_copy_at_every_alignment_and_length() {
    let n = 300_000usize;
    let src: Vec<u8> = (0..n + 200).map(|i| (i * 7 % 253) as u8).collect();
    for (so, d_off, len) in [
        (0usize, 0usize, n),
        (1, 3, n - 5),
        (63, 1, STREAM_MIN_BYTES),
        (5, 64, STREAM_MIN_BYTES + 1),
        (0, 7, STREAM_MIN_BYTES - 1),
        (9, 9, 0),
        (2, 61, 70_001),
    ] {
        let mut dst = vec![0xEEu8; n + 200];
        unsafe { stream_copy(src.as_ptr().add(so), dst.as_mut_ptr().add(d_off), len) };
        assert!(
            dst[d_off..d_off + len] == src[so..so + len],
            "{so} {d_off} {len}"
        );
        // nothing outside the range is written
        assert!(dst[..d_off].iter().all(|&b| b == 0xEE));
        assert!(dst[d_off + len..].iter().all(|&b| b == 0xEE));
    }
}

/// Host copy rates of this machine (`cargo test --release -- --ignored host_copy_rates
/// --nocapture`): pieces of a K/V tile's size and one large copy, plain and streamed.
#[test]
#[ignore]
fn host_copy_rates() {
    let n = 1usize << 30;
    // each buffer is asked for against what this machine has when it is mapped
    let map = || {
        let mut leave = crate::hostmem::HostMemory::read()
            .admit("a buffer of the copy test", n as u64)
            .unwrap();
        AnonMap::new(n as u64, &mut leave).unwrap()
    };
    let mut a = map();
    a.as_mut_slice().fill(3);
    let gib = |s: f64| n as f64 / s / (1u64 << 30) as f64;
    for piece in [256usize << 10, 2 << 20, 32 << 20] {
        for fresh in [true, false] {
            let mut b = map();
            if !fresh {
                b.as_mut_slice().fill(1);
            }
            let t0 = Instant::now();
            for i in 0..n / piece {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        a.as_ptr().add(i * piece),
                        b.as_mut_ptr().add(i * piece),
                        piece,
                    )
                };
            }
            let plain = t0.elapsed().as_secs_f64();
            let mut c = map();
            if !fresh {
                c.as_mut_slice().fill(1);
            }
            let t1 = Instant::now();
            for i in 0..n / piece {
                unsafe {
                    stream_copy(
                        a.as_ptr().add(i * piece),
                        c.as_mut_ptr().add(i * piece),
                        piece,
                    )
                };
            }
            let streamed = t1.elapsed().as_secs_f64();
            assert!(b.as_slice() == c.as_slice());
            println!(
                "pieces of {:>6} KiB into {} memory: plain {:.2} GiB/s, streamed {:.2} GiB/s",
                piece >> 10,
                if fresh { "fresh  " } else { "written" },
                gib(plain),
                gib(streamed)
            );
        }
    }
}

#[test]
fn planned_ring_bytes_are_whole_huge_pages() {
    assert_eq!(
        XferRing::planned_bytes(RING_BUFS, RING_BUF_BYTES),
        (RING_BUFS * RING_BUF_BYTES) as u64
    );
    assert_eq!(XferRing::planned_bytes(1, 1), 2 * crate::hostmem::HUGE_PAGE);
}

#[test]
fn stats_give_the_rate_of_the_whole_copy() {
    let s = XferStats {
        bytes: 1 << 30,
        wall_s: 0.5,
        ..XferStats::default()
    };
    assert_eq!(s.rate(), 2 << 30);
    assert_eq!(XferStats::default().rate(), 0);
}

#[test]
fn xfer_ring_drain_failure_preserves_buffers_events_and_poisons_reuse() {
    use crate::synapse::device::tests::{mock_api, mock_device, MockLog, MOCK};

    let api = mock_api();
    let leave_all = || Admitted::ask(XferRing::planned_bytes(2, 4096) * 4, u64::MAX).unwrap();

    // 1. `XferRing::drop` with `RingKind::Malloc`: H2D sync failure marks device undrained and
    // skips `synHostFree` and `synEventDestroy`.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, -1)];
        *m.borrow_mut() = st;
    });
    let dev1 = mock_device(Arc::clone(&api), 0);
    let ring1 = XferRing::new(&dev1, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    drop(ring1);
    assert!(dev1.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev1);

    // 2. `XferRing::drop` with `RingKind::MappedHuge`: D2H sync failure marks device
    // undrained and skips `synHostUnmap` and `synEventDestroy`.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(4, -1)];
        *m.borrow_mut() = st;
    });
    let dev2 = mock_device(Arc::clone(&api), 0);
    let ring2 = XferRing::new(&dev2, 2, 4096, RingKind::MappedHuge, 1, leave_all()).unwrap();
    drop(ring2);
    assert!(dev2.is_undrained());
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_unmaps, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev2);

    // 3. `XferRing::h2d`: end-of-copy H2D drain failure preserves ring, refuses reuse, and
    // marks device undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(3, -1)];
        *m.borrow_mut() = st;
    });
    let dev3 = mock_device(Arc::clone(&api), 0);
    let mut ring3 = XferRing::new(&dev3, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    let src3 = [1u8; 64];
    let pieces3 = [Piece {
        dev: 0x1000,
        host: src3.as_ptr() as *mut u8,
        len: src3.len(),
    }];
    assert!(unsafe { ring3.h2d(&dev3, &pieces3) }.is_err());
    assert!(dev3.is_undrained());
    assert!(matches!(
        unsafe { ring3.h2d(&dev3, &pieces3) },
        Err(SynapseError::Guard(_))
    ));
    drop(ring3);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev3);

    // 4. `XferRing::d2h`: error + D2H drain failure preserves ring, refuses reuse, and marks
    // device undrained.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_mem_copy = Some(-1);
        st.fail_stream_sync = vec![(4, -1)];
        *m.borrow_mut() = st;
    });
    let dev4 = mock_device(Arc::clone(&api), 0);
    let mut ring4 = XferRing::new(&dev4, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    let mut dst4 = [0u8; 64];
    let pieces4 = [Piece {
        dev: 0x2000,
        host: dst4.as_mut_ptr(),
        len: dst4.len(),
    }];
    let mut never_stop = || false;
    assert!(unsafe { ring4.d2h(&dev4, &pieces4, &mut never_stop) }.is_err());
    assert!(dev4.is_undrained());
    assert!(matches!(
        unsafe { ring4.d2h(&dev4, &pieces4, &mut never_stop) },
        Err(SynapseError::Guard(_))
    ));
    drop(ring4);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev4);

    // 5. `XferRing::link_rates`: D2H drain failure preserves buffers/events and refuses reuse.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(4, -1)];
        *m.borrow_mut() = st;
    });
    let dev5 = mock_device(Arc::clone(&api), 0);
    let mut ring5 = XferRing::new(&dev5, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    assert!(ring5.link_rates(&dev5, 0x3000, 8 * 1024 * 1024, 8 * 1024 * 1024, 4096).is_err());
    assert!(dev5.is_undrained());
    assert!(matches!(
        ring5.link_rates(&dev5, 0x3000, 8 * 1024 * 1024, 8 * 1024 * 1024, 4096),
        Err(SynapseError::Guard(_))
    ));
    drop(ring5);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev5);

    // 6. `XferRing::d2h` unwind via `stop` panic:
    // 6a. Clean D2H drain before unwind completes allows reuse and normal drop.
    MOCK.with(|m| *m.borrow_mut() = MockLog::default());
    let dev6 = mock_device(Arc::clone(&api), 0);
    let mut ring6 = XferRing::new(&dev6, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    let mut dst6 = vec![0u8; 8192];
    let pieces6 = [Piece {
        dev: 0x4000,
        host: dst6.as_mut_ptr(),
        len: dst6.len(),
    }];
    let mut calls6 = 0usize;
    let unwind6 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = unsafe {
            ring6.d2h(&dev6, &pieces6, &mut || {
                calls6 += 1;
                if calls6 >= 2 {
                    panic!("stop callback unwind");
                }
                false
            })
        };
    }));
    assert!(unwind6.is_err());
    assert!(!dev6.is_undrained());
    MOCK.with(|m| assert!(m.borrow().synced_streams.contains(&4)));
    let mut stop_ok = || false;
    assert!(unsafe { ring6.d2h(&dev6, &pieces6, &mut stop_ok) }.is_ok());
    drop(ring6);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 2);
        assert_eq!(st.event_destroys, 2);
    });
    drop(dev6);

    // 6b. Failed D2H drain during unwind poisons ring, marks device undrained, and skips frees.
    MOCK.with(|m| {
        let mut st = MockLog::default();
        st.fail_stream_sync = vec![(4, -1)];
        *m.borrow_mut() = st;
    });
    let dev7 = mock_device(api, 0);
    let mut ring7 = XferRing::new(&dev7, 2, 4096, RingKind::Malloc, 1, leave_all()).unwrap();
    let mut dst7 = vec![0u8; 8192];
    let pieces7 = [Piece {
        dev: 0x5000,
        host: dst7.as_mut_ptr(),
        len: dst7.len(),
    }];
    let mut calls7 = 0usize;
    let unwind7 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = unsafe {
            ring7.d2h(&dev7, &pieces7, &mut || {
                calls7 += 1;
                if calls7 >= 2 {
                    panic!("stop callback unwind with bad d2h");
                }
                false
            })
        };
    }));
    assert!(unwind7.is_err());
    assert!(dev7.is_undrained());
    assert!(matches!(
        unsafe { ring7.d2h(&dev7, &pieces7, &mut stop_ok) },
        Err(SynapseError::Guard(_))
    ));
    drop(ring7);
    MOCK.with(|m| {
        let st = m.borrow();
        assert_eq!(st.host_frees, 0);
        assert_eq!(st.event_destroys, 0);
    });
    drop(dev7);
}
