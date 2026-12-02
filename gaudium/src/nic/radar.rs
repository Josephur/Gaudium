//! Context radar: the thread that keeps a NIC core's summaries of the context up to date and
//! asks it for the scores of each decode step.
//!
//! The core keeps one summary per chunk of `chunk_tokens` context positions: the sum of the
//! positions' keys of one full-attention layer, per kv head. For a decode step it sums the
//! step's queries (every query head of each kv head, every accepted row) and forms the dot
//! product with each summary. A dot product of a sum is the sum of the dot products, so a
//! chunk's score is exactly the sum, over the step's accepted tokens and the layer's heads, of
//! the pre-softmax attention scores of the chunk's positions (in the core's fixed-point
//! rounding). It is a similarity of the queries to the chunk as a whole; it is not the
//! attention the model pays (the softmax weighs single positions, and a sum does not).
//!
//! Which rows of the key cache a chunk is (`rd_per`, `rd_kv_chunk`, `rd_row0`, `kv_batch_off`,
//! `kv_range_inside`), how they are cut at address-window ends (`nc_piece_len`) and whether a
//! step's query block is still that step's when the core has read it (`nc_fresh`) are the
//! verified core's. What is summarised when, and which of several queued steps is scored, is
//! scheduling of a readout and lives here.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use super::cores::CoreLink;
use super::insight::{InsightTap, Item, RadarFrame, RadarShadow};
use super::selftest::CORE_HZ;
use super::twin::RadarShape;
use super::wire::{self, Piece, RadarSetup};
use crate::verified as v;

/// Where the radar's data is.
#[derive(Debug, Clone)]
pub struct RadarGeometry {
    pub layer: u64,
    pub setup: RadarSetup,
    /// Context positions per chunk, and per cache chunk.
    pub chunk_tokens: u64,
    pub kv_chunk: u64,
    /// The layer's key cache: device address and bytes.
    pub kcache: (u64, u64),
}

impl RadarGeometry {
    fn shape(&self) -> &RadarShape {
        &self.setup.shape
    }

    /// Bytes of one kv head's row, and of one kv head's batch of a cache chunk.
    fn row1(&self) -> u64 {
        (self.shape().dh * self.shape().elem) as u64
    }

    fn head_bytes(&self) -> u64 {
        v::nc_rows_bytes(self.kv_chunk, self.row1())
    }

    /// The pieces of chunk `c`: for each kv head one run of `chunk_tokens` key rows, cut at
    /// address-window ends. `None`: the chunk does not lie inside the cache (it is never asked
    /// for: the chunk size was accepted by `rd_chunk_ok` for the cache's context).
    pub fn chunk_pieces(&self, c: u64) -> Option<Vec<Piece>> {
        let s = self.shape();
        let per = v::rd_per(self.kv_chunk, self.chunk_tokens);
        let (ch, row0) = (v::rd_kv_chunk(c, per), v::rd_row0(c, per, self.chunk_tokens));
        let len = v::nc_rows_bytes(self.chunk_tokens, self.row1());
        let mut out = Vec::new();
        for g in 0..s.nkv as u64 {
            let off = v::kv_batch_off(ch, g, s.nkv as u64, self.head_bytes()) + v::nc_row_off(row0, self.row1());
            if !v::kv_range_inside(off, len, self.kcache.1) || !wire::in_device_range(self.kcache.0 + off, len) {
                return None;
            }
            out.extend(wire::pieces(self.kcache.0 + off, len, g, s.dh as u64, s.elem as u64)?);
        }
        Some(out)
    }
}

/// One decode step's report.
#[derive(Debug, Clone)]
pub struct StepJob {
    /// The step's launch number and the ring of buffers its loop writes in turn (`nc_fresh`).
    pub launch: u64,
    pub ring: u64,
    /// The step's number in its request (what the readout shows).
    pub step: u64,
    /// The step's query block (the buffer its launch wrote) and its rows per query head.
    pub qb_addr: u64,
    pub trows: u64,
    /// The accepted rows, and the reply tokens they are.
    pub rows: Vec<u32>,
    pub gen_from: u64,
    /// Reply tokens preceding this run (used only for the client readout).
    pub client_base: u64,
    /// Context positions that hold final keys after this step.
    pub valid: u64,
}

enum Job {
    /// A request begins: `keep` summaries stay, `valid` positions hold final keys.
    Begin { tap: Option<InsightTap>, shadow: Option<RadarShadow>, keep: u64, valid: u64 },
    Valid(u64),
    Step(StepJob),
    End,
    Quit,
}

/// The radar of an engine: its thread and what the engine needs to report to it.
pub struct Radar {
    pub geo: RadarGeometry,
    tx: Sender<Job>,
    thread: Option<JoinHandle<()>>,
    /// Chunks summarised so far (of the context the thread last heard of).
    summarised: Arc<AtomicU64>,
}

impl Radar {
    /// Starts the radar's thread on `core`. `launched` counts the decode-step launches the
    /// engine has made (the clock of `nc_fresh`).
    pub fn start(geo: RadarGeometry, core: Arc<Mutex<CoreLink>>, launched: Arc<AtomicU64>) -> Result<Self, String> {
        let (tx, rx) = channel();
        let summarised = Arc::new(AtomicU64::new(0));
        let (g2, s2) = (geo.clone(), Arc::clone(&summarised));
        let thread = std::thread::Builder::new()
            .name("gdm-radar".into())
            .spawn(move || run(g2, core, rx, launched, s2))
            .map_err(|e| format!("start the radar thread: {e}"))?;
        Ok(Self { geo, tx, thread: Some(thread), summarised })
    }

    pub fn summarised(&self) -> u64 {
        self.summarised.load(Ordering::Acquire)
    }

    pub(crate) fn begin(&self, tap: Option<InsightTap>, shadow: Option<RadarShadow>, keep: u64, valid: u64) {
        let _ = self.tx.send(Job::Begin { tap, shadow, keep, valid });
    }

    pub fn valid(&self, positions: u64) {
        let _ = self.tx.send(Job::Valid(positions));
    }

    pub fn step(&self, tap: Option<&InsightTap>, job: StepJob) {
        if let Some(t) = tap { t.sent(); }
        if self.tx.send(Job::Step(job)).is_err() {
            if let Some(t) = tap { t.done(); }
        }
    }

    pub fn end(&self) {
        let _ = self.tx.send(Job::End);
    }
}

impl Drop for Radar {
    fn drop(&mut self) {
        let _ = self.tx.send(Job::Quit);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn run(geo: RadarGeometry, core: Arc<Mutex<CoreLink>>, rx: Receiver<Job>, launched: Arc<AtomicU64>, shared: Arc<AtomicU64>) {
    let (mut summarised, mut valid, mut tap): (u64, u64, Option<InsightTap>) = (0, 0, None);
    let mut shadow = None;
    // whether the core takes work, as its link said when this thread last held it (the link's
    // session state decides; this is only what the thread waits by)
    let mut dead = false;
    loop {
        // every queued report; of several steps only the newest is scored
        let mut step: Option<StepJob> = None;
        let behind = !dead && summarised < v::rd_cap(v::rd_ready(valid, geo.chunk_tokens), geo.setup.cap);
        let mut next = if behind { rx.try_recv() } else { rx.recv().map_err(|_| TryRecvError::Disconnected) };
        loop {
            match next {
                Ok(Job::Begin { tap: t, shadow: next_shadow, keep, valid: n }) => {
                    if let (Some(old), Some(t)) = (step.take(), tap.as_ref()) {
                        let _ = old;
                        t.note_superseded();
                        t.done();
                    }
                    tap = t;
                    shadow = next_shadow;
                    summarised = summarised.min(keep);
                    valid = n;
                }
                Ok(Job::Valid(n)) => valid = n,
                Ok(Job::Step(s)) => {
                    valid = s.valid;
                    if step.replace(s).is_some() {
                        if let Some(t) = tap.as_ref() {
                            t.note_superseded();
                            t.done();
                        }
                    }
                }
                Ok(Job::End) => {}
                Ok(Job::Quit) | Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => break,
            }
            next = rx.try_recv();
        }
        shared.store(summarised, Ordering::Release);
        let Ok(mut c) = core.lock() else { return };
        // a verified core that has not accepted this radar's configuration yet is given it once
        if c.usable() && !c.may_work() {
            let _ = geo.setup.configure(&mut c);
        }
        dead = !c.may_work();
        if let Some(s) = step {
            if !dead && summarised > 0 {
                match wire::radar_score(&mut c, s.qb_addr, s.trows, &s.rows, summarised) {
                    Ok((scores, exp, ack)) => {
                        // A query block whose next writer was launched while the core read it
                        // must be discarded by both consumers.
                        if v::nc_fresh(s.launch, launched.load(Ordering::Acquire), s.ring) {
                            publish_frame(tap.as_ref(), shadow.as_ref(), s.client_base, RadarFrame {
                                step: s.step,
                                gen_from: s.gen_from,
                                gen_to: s.gen_from + s.rows.len() as u64,
                                chunk_tokens: geo.chunk_tokens,
                                scores,
                                exp,
                                core_us: (f64::from(ack.value) / CORE_HZ * 1e6) as f32,
                            });
                        } else if let Some(t) = tap.as_ref() {
                            t.note_stale();
                        }
                    }
                    Err(_) => dead = !c.may_work(),
                }
            }
            if let Some(t) = tap.as_ref() {
                t.done();
            }
            continue;
        }
        if !dead && summarised < v::rd_cap(v::rd_ready(valid, geo.chunk_tokens), geo.setup.cap) {
            match geo.chunk_pieces(summarised).map(|p| wire::radar_chunk(&mut c, summarised, &p)) {
                Some(Ok(_)) => summarised += 1,
                // a chunk that does not lie in the cache is never asked for; a core that refused
                // or missed the answer is out of use by its link
                _ => dead = true,
            }
            shared.store(summarised, Ordering::Release);
        }
    }
}

/// Shadow positions are local to the generation run. Client positions include the
/// tokens from prior runs of a resumed reply. Only duplicate scores when both read them.
fn publish_frame(tap: Option<&InsightTap>, shadow: Option<&RadarShadow>, client_base: u64, mut frame: RadarFrame) {
    match (shadow, tap) {
        (Some(shadow), None) => shadow.publish(frame),
        (shadow, Some(tap)) => {
            if let Some(shadow) = shadow {
                shadow.publish(frame.clone());
            }
            frame.gen_from += client_base;
            frame.gen_to += client_base;
            tap.push(Item::Radar(frame));
        }
        (None, None) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(step: u64) -> RadarFrame {
        RadarFrame { step, gen_from: 2, gen_to: 5, chunk_tokens: 32, scores: vec![3, 1], exp: 0, core_us: 1.0 }
    }

    #[test]
    fn reading_a_resumed_client_stream_preserves_the_run_local_shadow_frames() {
        let shadow = RadarShadow::default();
        let client = InsightTap::new();
        for step in [0, 3, 5] {
            publish_frame(Some(&client), Some(&shadow), 20, scored(step));
        }
        let frames = client.drain();
        assert_eq!(frames.len(), 3);
        let Item::Radar(last) = &frames[2] else { panic!("expected radar frame") };
        assert_eq!((last.gen_from, last.gen_to, last.step), (22, 25, 5));
        let (previous, latest) = shadow.snapshot().unwrap();
        assert_eq!(*latest, scored(5));
        assert_eq!(*previous.unwrap(), scored(3));

        // A late report to this handle cannot repopulate a newer request's frames,
        // even when both requests have the same client (a resumed reply).
        let next_run = RadarShadow::default();
        publish_frame(None, Some(&shadow), 0, scored(6));
        assert!(next_run.snapshot().is_none());
        publish_frame(None, Some(&next_run), 0, scored(0));
        let (previous, latest) = next_run.snapshot().unwrap();
        assert!(previous.is_none());
        assert_eq!(*latest, scored(0));
        assert!(client.drain().is_empty());
    }

    #[test]
    fn launches_made_ahead_write_four_buffers_in_turn() {
        // today's ring of the loops that keep two launches in flight (the laws bound it; this pins it)
        let ring = v::nc_tap_ring(true);
        assert_eq!((ring, v::nc_tap_ring(false)), (4, 2));
        for first_odd in [false, true] {
            // a request's launches: the parity alternates, the turn advances
            let (mut turn, mut slots) = (v::NcTurn::NcTurn0, Vec::new());
            for l in 0..16u64 {
                slots.push(v::nc_tap_slot((l % 2 == 1) != first_odd, v::nc_turn_second(turn)));
                turn = v::nc_turn_next(turn);
            }
            for l in 0..8usize {
                // the next writer of a launch's buffer is the launch a whole ring later, none before
                for d in 1..ring as usize {
                    assert_ne!(slots[l], slots[l + d], "launch {l} and {}", l + d);
                }
                assert_eq!(slots[l], slots[l + ring as usize]);
                assert!(slots[l] < ring);
            }
        }
        // without launches ahead: the parity's two buffers
        assert_eq!((v::nc_tap_slot(false, false), v::nc_tap_slot(true, false)), (0, 1));
    }

    #[test]
    fn a_buffer_is_fresh_until_the_launch_that_writes_it_again_is_made() {
        for ring in [2u64, 4] {
            for l in [0u64, 1, 7, 1000] {
                // launches 0 ..= l + ring - 1 made (a count of l + ring): the next writer is not among them
                assert!(v::nc_fresh(l, l + 1, ring));
                assert!(v::nc_fresh(l, l + ring, ring));
                // launch l + ring is made: whatever the card has finished, the buffer no longer counts
                assert!(!v::nc_fresh(l, l + ring + 1, ring));
                assert!(!v::nc_fresh(l, l + ring + 100, ring));
            }
        }
    }
    use crate::nic::layout as fw;

    fn geo(elem: usize, kaddr: u64) -> RadarGeometry {
        RadarGeometry {
            layer: 35,
            setup: RadarSetup {
                shape: RadarShape { nkv: 4, dh: 256, elem, gq: 6, k_base: 122, hx: vec![0; 4], lut: vec![0; 256] },
                cap: 1024,
                sum_addr: 0x1001_6005_0000_0000,
            },
            chunk_tokens: 256,
            kv_chunk: 4096,
            kcache: (kaddr, 64 * 4 * 4096 * 256 * elem as u64),
        }
    }

    #[test]
    fn a_chunk_is_one_run_of_rows_per_head() {
        let g = geo(2, 0x1001_6010_0000_0000);
        let p = g.chunk_pieces(0).unwrap();
        assert_eq!(p.len(), 4);
        let head = 4096 * 512u64;
        for (h, q) in p.iter().enumerate() {
            assert_eq!((q.addr, q.elems, q.head, q.chan), (0x1001_6010_0000_0000 + h as u64 * head, 256 * 256, h as u64, 0));
        }
        // chunk 17 = cache chunk 1, radar chunk 1 of it: rows 256.. of batch 4 + head
        let p = g.chunk_pieces(17).unwrap();
        assert_eq!(p[2].addr, 0x1001_6010_0000_0000 + (4 + 2) * head + 256 * 512);
        // one-byte elements: half the bytes, the same rows
        let g1 = geo(1, 0x1001_6010_0000_0000);
        let p1 = g1.chunk_pieces(17).unwrap();
        assert_eq!(p1[2].addr, 0x1001_6010_0000_0000 + (4 + 2) * (head / 2) + 256 * 256);
        assert_eq!(p1[2].elems, 256 * 256);
    }

    #[test]
    fn chunks_tile_the_cache_without_overlap() {
        let g = geo(1, 0x1001_6010_0000_0000);
        let mut seen = std::collections::BTreeSet::new();
        for c in 0..1024 {
            for q in g.chunk_pieces(c).unwrap() {
                assert!(seen.insert(q.addr), "chunk {c} repeats a run");
                assert!(q.addr + q.elems <= g.kcache.0 + g.kcache.1);
            }
        }
        assert_eq!(seen.len(), 4096);
    }

    #[test]
    fn a_chunk_across_a_window_end_is_cut() {
        // the cache starts 100 rows before a window end
        let kaddr = 0x1001_6010_1000_0000 - 100 * 512;
        let g = geo(2, kaddr);
        let p = g.chunk_pieces(0).unwrap();
        assert_eq!(p.len(), 5);
        assert_eq!((p[0].elems, p[1].elems, p[1].chan), (100 * 256, 156 * 256, 0));
        for q in &p {
            assert!(q.addr % fw::WIN_SPAN + q.elems * 2 <= fw::WIN_SPAN);
        }
    }

    #[test]
    fn a_chunk_past_the_cache_is_refused() {
        let mut g = geo(2, 0x1001_6010_0000_0000);
        g.kcache.1 = 4 * 4096 * 512; // one cache chunk
        assert!(g.chunk_pieces(15).is_some());
        assert!(g.chunk_pieces(16).is_none());
    }
}
