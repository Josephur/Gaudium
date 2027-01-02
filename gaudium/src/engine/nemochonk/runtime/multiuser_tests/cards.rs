//! Four host cards for the tests of several users: each keeps the text of every lane and refuses
//! what a real card would get wrong in silence.

use crate::engine::direct_close::Teardown;
use crate::engine::multi_card::describe::{LaneStepSlice, TileArgs};
use crate::engine::multi_card::lane_spread::LaneSpread;
use crate::engine::multi_card::pci::parse_pci_list;
use crate::engine::multi_card::transport::{
    CardMemoryIo, CardRank, CardSpan, HostMemoryTransport, TransportKind, HBM_BASE, HBM_GUARD_BYTES,
};
use crate::engine::multi_card::worker::{
    build_chain_rings, read_open_spec, serve_card_worker_with, CardCluster, CardStageBackend, DraftRequest, DraftSampleSpec,
    PrefixPart, PrefixOp, PrefixData, PREFIX_CHUNK, WorkerHandle, WorkerOpenSpec, CACHE_FMT_BF16, CACHE_FMT_FP8,
};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub(super) const CARDS: &str = "43:00.0,44:00.0,19:00.0,1a:00.0";
pub(super) const TILE_ROWS: u32 = 16;
const STEP_ROWS: u32 = 16;
pub(super) const MAX_CTX: u64 = super::super::engine::NEMOCHONK_MAX_CTX;
pub(super) const VOCAB: u64 = 64;
/// One row of a residual stream: lane, position, token, and the sender's digest of the lane's text.
const ROW: usize = 32;
/// Where the rows of steps begin in a card's border buffers, behind those of a tile.
const STEP_AT: usize = 1024 * ROW;

fn mix(before: u64, token: i32, pos: u64) -> u64 {
    let mut x = before ^ u64::from(token as u32).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pos.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^ (x >> 32)
}

/// The token that follows a text with this digest.
fn token_after(digest: u64) -> i32 {
    2 + (digest % (VOCAB - 2)) as i32
}

/// The digest fixes the greedy winner, with a second plausible token for seeded picks.
fn scores(winner: i32) -> Vec<f32> {
    let mut row = vec![-50.0; VOCAB as usize];
    row[winner as usize] = 1.0;
    row[(winner as usize + 1) % VOCAB as usize] = 0.9;
    row
}

/// The text of one lane on one card, with the digest of every beginning of it.
#[derive(Default)]
struct LaneText {
    soft: std::collections::BTreeMap<u64, u16>,
    digests: Vec<u64>,
}

impl LaneText {
    fn len(&self) -> u64 {
        self.digests.len() as u64
    }
    fn digest(&self) -> u64 {
        self.digests.last().copied().unwrap_or(0x5EED)
    }
    fn push(&mut self, token: i32) {
        self.digests.push(mix(self.digest(), token, self.len()));
    }
}

/// The reply a user gets alone: `n` tokens behind `prompt`.
pub(super) fn reply_alone(prompt: &[i32], n: usize) -> Vec<i32> {
    reply_alone_until(prompt, n, &[])
}

/// The reply a user gets alone up to `n` tokens, stopping inclusively on any token in `eos`.
pub(super) fn reply_alone_until(prompt: &[i32], n: usize, eos: &[i32]) -> Vec<i32> {
    let mut text = LaneText::default();
    prompt.iter().for_each(|&t| text.push(t));
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let t = token_after(text.digest());
        text.push(t);
        out.push(t);
        if eos.contains(&t) {
            break;
        }
    }
    out
}

type Buf = Arc<Mutex<Vec<u8>>>;

struct Io {
    rx: Buf,
    tx: Buf,
}

impl CardMemoryIo for Io {
    fn read_from_card(&mut self, src: CardSpan, dst_host: &mut [u8]) -> Result<(), String> {
        dst_host.copy_from_slice(&self.tx.lock().unwrap()[src.offset as usize..(src.offset + src.bytes) as usize]);
        Ok(())
    }
    fn write_to_card(&mut self, dst: CardSpan, src_host: &[u8]) -> Result<(), String> {
        self.rx.lock().unwrap()[dst.offset as usize..(dst.offset + dst.bytes) as usize].copy_from_slice(src_host);
        Ok(())
    }
}

/// What the cards of one run left behind for the test.
#[derive(Default)]
pub(super) struct Seen {
    pub(super) encoded: Mutex<Vec<(usize, u16)>>,
    pub(super) staged: Mutex<Vec<(usize, Vec<u16>)>>,
    vision_dim: usize,
    pub(super) observation_run: Mutex<Option<String>>,
    pub(super) reader: std::sync::OnceLock<usize>,
    pub(super) http_vocab: std::sync::OnceLock<usize>,
    pub(super) radar_only: std::sync::OnceLock<bool>,
    pub(super) observed: Mutex<Vec<(usize,usize,u64,crate::engine::multi_card::worker::Observation)>>,
    /// Rank-zero execution order. True marks a prompt tile, false a decode slice.
    pub(super) order: Mutex<Vec<(usize, bool)>>,
    pub(super) primes: Mutex<Vec<(u64, Vec<i32>)>>,
    pub(super) copies: Mutex<Vec<(usize, u64, u64)>>,
    pub(super) downloads: Mutex<Vec<(usize, u64, usize)>>,
    /// Fail or cancel immediately before this rank acknowledges a prefix frame.
    pub(super) prefix_fault: Mutex<Option<PrefixFault>>,
    pub(super) cancel_tile: Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>,
    pub(super) checkpoints: Mutex<Vec<(usize, u64)>>,
    /// Shorten the parent after the writer requests compact frames.
    pub(super) truncate_parent: Mutex<Option<std::path::PathBuf>>,
    pub(super) packed: Mutex<[usize; 4]>,
    pub(super) waves: Mutex<[Vec<Vec<usize>>; 4]>,
    pub(super) rollbacks: Mutex<[usize; 4]>,
    pub(super) fail_step: Mutex<Option<usize>>,
    pub(super) batched: Mutex<usize>,
    pub(super) draft_groups: Mutex<Vec<Vec<usize>>>,
    pub(super) neural: Mutex<Vec<(usize, u64, usize, Vec<i32>)>>,
    pub(super) empty_draft_lanes: Mutex<u64>,
    pub(super) empty_drafts: Mutex<usize>,
    /// Per card, per lane: how long its text was at the end, and its digest.
    pub(super) at_close: Mutex<Vec<Vec<(u64, u64)>>>,
    /// The most bytes a lane held on any card.
    pub(super) peak_lane_bytes: Mutex<u64>,
}

pub(super) struct PrefixFault {
    pub rank: usize,
    pub upload: bool,
    pub cancel: Option<Arc<std::sync::atomic::AtomicBool>>,
    pub short_frame: bool,
}

struct Stage {
    rank: usize,
    world: usize,
    /// Of one token of a lane's caches in the format the card was opened with.
    token_bytes: u64,
    rx: Buf,
    tx: Buf,
    lanes: Vec<LaneText>,
    step_time: Duration,
    draft_time: Duration,
    /// Steps and drafts take the times measured on the real cards instead.
    measured: bool,
    seen: Arc<Seen>,
}

/// Medians measured on the four cards with one user, in ms: a step of 1 to 5 rows on each card
/// (2 rows: between 1 and 3), and three drafts on the last card.
const MEASURED_STEP_MS: [[f64; 4]; 5] = [
    [5.51, 4.97, 5.27, 6.34],
    [6.54, 6.03, 6.39, 7.30],
    [7.57, 7.09, 7.51, 8.26],
    [8.51, 8.09, 8.62, 9.12],
    [9.77, 9.44, 10.24, 10.41],
];
const MEASURED_DRAFT_MS: f64 = 6.10;

impl Stage {
    fn span(base: u64, which: u32, at: usize, rows: u32) -> Result<CardSpan, String> {
        CardSpan::checked_hbm(HBM_BASE + HBM_GUARD_BYTES + base + at as u64, which, at as u64, u64::from(rows) * ROW as u64)
    }

    /// Takes `rows` rows of `lane` from `at` in the buffer of the card before (the tokens
    /// themselves on the first card), and returns the token behind each.
    // TODO(proof #1217): a card appends to a lane only at the lane's end, only rows of
    // that lane, and never beyond the lane's slot.
    fn take_rows(&mut self, at: usize, lane: usize, start: u64, rows: usize, tokens: &[i32]) -> Result<Vec<i32>, String> {
        let rank = self.rank;
        let text = self.lanes.get_mut(lane).ok_or(format!("card {rank}: no lane {lane}"))?;
        if start != text.len() {
            return Err(format!("card {rank}: lane {lane} holds {} tokens, rows for position {start} came", text.len()));
        }
        if start + rows as u64 > MAX_CTX {
            return Err(format!("card {rank}: lane {lane} leaves its slot of {MAX_CTX} tokens"));
        }
        let (rx, mut tx) = (self.rx.lock().unwrap(), self.tx.lock().unwrap());
        let mut behind = Vec::with_capacity(rows);
        for r in 0..rows {
            let (o, pos) = (at + r * ROW, start + r as u64);
            let word = |b: &[u8], i: usize| u64::from_le_bytes(b[o + 8 * i..o + 8 * i + 8].try_into().unwrap());
            let token = if rank == 0 {
                *tokens.get(r).ok_or(format!("card 0: {} tokens for {rows} rows", tokens.len()))?
            } else {
                if (word(&rx[..], 0), word(&rx[..], 1)) != (lane as u64, pos) {
                    return Err(format!(
                        "card {rank}: a row of lane {} position {} where lane {lane} position {pos} belongs",
                        word(&rx[..], 0),
                        word(&rx[..], 1)
                    ));
                }
                word(&rx[..], 2) as i32
            };
            // Replace each image marker with the staged pixel fingerprint before the
            // first hop. Every downstream rank must agree on the resulting lane digest.
            let token = if rank == 0 && self.seen.vision_dim > 0 {
                match (token, text.soft.remove(&pos)) {
                    (10, Some(value)) => 0x10000 + i32::from(value),
                    (10, None) | (_, Some(_)) => return Err(format!("wrong image row at {lane}/{pos}")),
                    _ => token,
                }
            } else { token };
            text.push(token);
            if rank > 0 && word(&rx[..], 3) != text.digest() {
                return Err(format!("card {rank}: lane {lane} differs from the card before at position {pos}"));
            }
            for (i, v) in [lane as u64, pos, token as u32 as u64, text.digest()].into_iter().enumerate() {
                tx[o + 8 * i..o + 8 * i + 8].copy_from_slice(&v.to_le_bytes());
            }
            // The byte-level HTTP tokenizer reserves 40 specials. Prefer digit two.
            behind.push(if self.seen.vision_dim > 0 {
                image_winner(text.digest())
            } else if self.seen.http_vocab.get().is_some() { 40 + b'2' as i32 } else { token_after(text.digest()) });
        }
        let mut peak = self.seen.peak_lane_bytes.lock().unwrap();
        *peak = (*peak).max(text.len() * self.token_bytes);
        Ok(behind)
    }

    fn logits(&self, winner: i32) -> Vec<f32> {
        if let Some(&vocab) = self.seen.http_vocab.get() {
            let mut row = vec![-8.0; vocab];
            row[winner as usize] = 8.0;
            row[40 + b'1' as usize] = 6.0;
            row
        } else {
            scores(winner)
        }
    }

    fn cut(&mut self, lane: usize, len: u64, why: &str) -> Result<(), String> {
        let text = &mut self.lanes[lane];
        if len > text.len() {
            return Err(format!("card {}: {why} of lane {lane} to {len}, it holds {}", self.rank, text.len()));
        }
        text.digests.truncate(len as usize);
        Ok(())
    }
}

fn image_winner(digest: u64) -> i32 {
    40 + i32::from(b'A') + (digest % 26) as i32
}

impl CardStageBackend for Stage {
    fn encode_images(&mut self, images: &[crate::vision::PreparedImage]) -> Result<Vec<Vec<u16>>, String> {
        assert!(self.seen.vision_dim > 0);
        Ok(images.iter().map(|im| {
            let digest = crate::engine::shared::prefix_cache::pixel_digest(&im.pixels, (im.grid_h, im.grid_w));
            let tag = digest[0] as u16;
            self.seen.encoded.lock().unwrap().push((self.rank, tag));
            vec![tag; im.n_tokens() * self.seen.vision_dim]
        }).collect())
    }

    fn stage_soft_embeddings(&mut self, lane: usize, positions: &[u64], rows: &[u16]) -> Result<(), String> {
        assert_eq!(self.rank, 0);
        let dim = self.seen.vision_dim;
        assert_eq!(positions.len() * dim, rows.len());
        for (&p, row) in positions.iter().zip(rows.chunks_exact(dim)) {
            assert!(row.iter().all(|&v| v == row[0]));
            assert!(self.lanes[lane].soft.insert(p, row[0]).is_none());
        }
        self.seen.staged.lock().unwrap().push((lane, rows.iter().step_by(dim).copied().collect()));
        Ok(())
    }

    fn observe(&mut self,lane:usize,id:u64,event:crate::engine::multi_card::worker::Observation)->Result<Vec<u8>,String>{
        use crate::engine::multi_card::worker::Observation;
        use crate::nic::insight::{Item, ProbeFrame, RadarFrame};
        let mut trace = self.seen.observed.lock().unwrap();
        let mut bytes = vec![];
        let reader = self.seen.reader.get().copied();
        if let Observation::Commit { pos, inputs, layers, .. } = &event {
            if let Some(owner) = reader {
                let share = crate::engine::nemochonk::cards::direct_stage::insight::LayerShare::fixture(self.rank, self.world);
                let plane = |unit: usize| {
                    let mut bytes = Vec::new();
                    for (i, &token) in inputs.iter().enumerate() {
                        bytes.extend(id.to_le_bytes());
                        bytes.extend([lane as u8, unit as u8, i as u8, self.world as u8]);
                        bytes.extend(token.to_le_bytes());
                    }
                    bytes
                };
                let mut hidden = (self.rank * 12..(self.rank + 1) * 12).map(|u| (u, plane(u))).collect();
                bytes = share.exchange(inputs.len(), &mut hidden, layers)?;
                if self.rank == owner {
                    assert!(bytes.is_empty());
                    assert_eq!(hidden.len(), self.world * 12);
                    for (u, row) in hidden { assert_eq!(row, plane(u)); }
                }
            }
            if reader.unwrap_or(0) != self.rank || (reader.is_none() && self.world > 1) {
                trace.push((self.rank, lane, id, event));
                return Ok(bytes);
            }
            let start = trace.iter().rev().find(|(_,l,job,e)| *l == lane && *job == id && matches!(e, Observation::Begin {..}));
            if let Some((_, _, _, Observation::Begin { prompt, base: Some(base), .. })) = start {
                for i in 0..inputs.len() {
                    let step = pos - prompt.len() as u64 + i as u64;
                    let gen_from = *base + step;
                    if let Some(run) = self.seen.observation_run.lock().unwrap().as_ref() {
                        let record = format!(r#"{{"schema":"gaudium.observatory.v1","run":"{run}-{id}","job":{id},"lane":{lane},"step":{step},"input":{}}}"#, inputs[i]);
                        crate::engine::insight::direct::link::write_record(&mut bytes, 0, &record)
                            .map_err(|e| e.to_string())?;
                    }
                    let mut frames = vec![Item::Radar(RadarFrame { step, gen_from, gen_to: gen_from + 1, chunk_tokens: 128,
                        exp: 0, scores: vec![id as i32], core_us: 1.0 })];
                    if self.seen.radar_only.get() != Some(&true) {
                        frames.push(Item::Probes(ProbeFrame { step, base: *base, gen_from, values: vec![vec![id as f32]], core_us: 1.0 }));
                    }
                    crate::engine::nemochonk::cards::direct_stage::insight::write_frames(&mut bytes, frames)?;
                }
            }
        }
        trace.push((self.rank, lane, id, event));
        Ok(bytes)
    }

    fn prewarm_compiled_entries(&self) -> u64 { self.rank as u64 + 1 }
    fn prefix_part(&mut self, part: PrefixPart) -> Result<PrefixData, String> {
        let text = &mut self.lanes[part.lane];
        let mut data = PrefixData { total: part.pos * 8, rows_bytes: part.pos * 8, bytes: Vec::new() };
        let upload = matches!(&part.op, PrefixOp::Write { .. });
        let base = match &part.op { PrefixOp::Delta { base, .. } => *base, _ => 0 };
        let copying = upload || matches!(&part.op, PrefixOp::Read { .. } | PrefixOp::Delta { offset: Some(_), .. });
        match part.op {
            PrefixOp::Layout | PrefixOp::Measure => {}
            PrefixOp::Delta { base, offset, .. } => {
                data.total -= base * 8;
                data.rows_bytes = data.total;
                if let Some(offset) = offset {
                    if let Some(path) = self.seen.truncate_parent.lock().unwrap().take() {
                        let file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
                        file.set_len(file.metadata().unwrap().len() - 11).unwrap();
                    }
                    let end = (offset + PREFIX_CHUNK as u64).min(data.total);
                    data.bytes = text.digests[(base + offset / 8) as usize..(base + end / 8) as usize]
                        .iter().flat_map(|d| (d ^ self.rank as u64).to_le_bytes()).collect();
                } else {
                    data.bytes = [0, 0, base * 8, part.pos * 8].into_iter().flat_map(u64::to_le_bytes).collect();
                }
            }
            PrefixOp::Read { offset } => {
                let end = (offset + PREFIX_CHUNK as u64).min(data.total);
                data.bytes = text.digests[offset as usize / 8..end as usize / 8].iter()
                    .flat_map(|d| (d ^ self.rank as u64).to_le_bytes()).collect();
            }
            PrefixOp::Write { offset, total, bytes } => {
                assert_eq!(total, data.total);
                assert_eq!(bytes.len() as u64, (total - offset).min(PREFIX_CHUNK as u64));
                if offset == 0 {
                    text.digests.clear();
                }
                assert_eq!(text.len() * 8, offset);
                text.digests.extend(bytes.chunks_exact(8)
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()) ^ self.rank as u64));
                if text.len() == part.pos {
                    self.seen.copies.lock().unwrap().push((self.rank, part.pos, part.valid));
                }
            }
        }
        if copying && !upload {
            self.seen.downloads.lock().unwrap().push((self.rank, base, data.bytes.len()));
        }
        let mut fault = self.seen.prefix_fault.lock().unwrap();
        if copying && fault.as_ref().is_some_and(|f| f.rank == self.rank && f.upload == upload) {
            let fault = fault.take().unwrap();
            match fault.cancel {
                Some(cancel) => cancel.store(true, std::sync::atomic::Ordering::Release),
                None => return Err("injected prefix copy failure".into()),
            }
            if fault.short_frame {
                let _ = data.bytes.pop();
            }
        }
        Ok(data)
    }

    fn hbm_used_bytes(&self) -> u64 {
        self.lanes.len() as u64 * MAX_CTX * self.token_bytes
    }
    fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(4096, 0, 0, rows)
    }
    fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(64 << 20, 1, 0, rows)
    }
    fn step_rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(4096, 0, STEP_AT, rows)
    }
    fn step_tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        Self::span(64 << 20, 1, STEP_AT, rows)
    }
    fn exec_step(&mut self, tokens: &[i32], slices: &[LaneStepSlice], _snapshot: bool) -> Result<Vec<i32>, String> {
        self.seen.waves.lock().unwrap()[self.rank].push(slices.iter().map(|s| s.lane).collect());
        if *self.seen.fail_step.lock().unwrap() == Some(self.rank) {
            return Err("injected wave failure".into());
        }
        let all_rows: usize = slices.iter().map(|s| s.row_count as usize).sum();
        std::thread::sleep(match MEASURED_STEP_MS.get(all_rows.wrapping_sub(1)) {
            Some(ms) if self.measured => Duration::from_secs_f64(ms[self.rank] / 1e3),
            _ => self.step_time,
        });
        if slices.len() > 1 {
            assert!(slices.len() <= all_rows && all_rows <= STEP_ROWS as usize);
            self.seen.packed.lock().unwrap()[self.rank] += 1;
        }
        let mut behind = Vec::new();
        let mut row = 0usize;
        for s in slices {
            if self.rank == 0 {
                self.seen.order.lock().unwrap().push((s.lane, false));
            }
            assert_eq!(s.row_offset as usize, row);
            let rows = s.row_count as usize;
            let of_slice = tokens.get(row..row + rows).unwrap_or(&[]);
            behind.extend(self.take_rows(STEP_AT + row * ROW, s.lane, s.start_pos, rows, of_slice)?);
            row += rows;
        }
        Ok(if self.rank + 1 == self.world { behind } else { Vec::new() })
    }
    fn exec_tile(&mut self, tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
        std::thread::sleep(self.step_time);
        if self.rank == 0 {
            self.seen.order.lock().unwrap().push((tile.lane, true));
            if let Some(stop) = self.seen.cancel_tile.lock().unwrap().take() {
                stop.store(true, std::sync::atomic::Ordering::Release);
            }
        }
        let behind = self.take_rows(0, tile.lane, tile.start_pos, tile.active_rows as usize, tokens)?;
        Ok(behind.last().copied().filter(|_| self.rank + 1 == self.world))
    }
    fn exec_step_with_logits(
        &mut self, tokens: &[i32], slices: &[LaneStepSlice], snapshot: bool, want: bool,
    ) -> Result<(Vec<i32>, Vec<f32>), String> {
        let out = self.exec_step(tokens, slices, snapshot)?;
        let logits = if want { out.iter().copied().flat_map(|t| self.logits(t)).collect() } else { Vec::new() };
        Ok((out, logits))
    }

    fn exec_tile_with_logits(
        &mut self, tokens: &[i32], tile: TileArgs, want: bool,
    ) -> Result<(Option<i32>, Vec<f32>), String> {
        let out = self.exec_tile(tokens, tile)?;
        let logits = if want { out.map(|t| self.logits(t)).unwrap_or_default() } else { Vec::new() };
        Ok((out, logits))
    }

    fn mtp_draft_batch(&mut self, requests: &[DraftRequest]) -> Result<Vec<Vec<i32>>, String> {
        assert_eq!(self.rank, self.world - 1);
        *self.seen.batched.lock().unwrap() += 1;
        self.seen.draft_groups.lock().unwrap().push(requests.iter().map(|r| r.lane).collect());
        requests.iter().map(|r| self.mtp_draft(
            r.lane, &r.prime_tokens, r.anchor_pos, r.anchor_token, r.depth, &r.eos_tokens, r.sample,
        )).collect()
    }

    /// Drafts from the lane's text alone. About one in three is wrong, so that drafts are both kept
    /// and thrown away all the way through a reply.
    fn mtp_draft(
        &mut self,
        lane: usize,
        _prime_tokens: &[i32],
        anchor_pos: u64,
        anchor_token: i32,
        depth: usize,
        _eos_tokens: &[i32],
        _sample: Option<DraftSampleSpec>,
    ) -> Result<Vec<i32>, String> {
        std::thread::sleep(if self.measured { Duration::from_secs_f64(MEASURED_DRAFT_MS / 1e3) } else { self.draft_time });
        let text = &self.lanes[lane];
        if self.rank + 1 != self.world || anchor_pos != text.len() {
            return Err(format!(
                "card {}: drafts for position {anchor_pos} of lane {lane}, which holds {} tokens",
                self.rank,
                text.len()
            ));
        }
        if depth == 0 {
            self.seen.primes.lock().unwrap().push((anchor_pos, _prime_tokens.to_vec()));
        } else {
            self.seen.neural.lock().unwrap().push((lane, anchor_pos, depth, _prime_tokens.to_vec()));
        }
        if depth > 0 && (*self.seen.empty_draft_lanes.lock().unwrap() >> lane) & 1 != 0 {
            *self.seen.empty_drafts.lock().unwrap() += 1;
            return Ok(Vec::new());
        }
        let mut digest = mix(text.digest(), anchor_token, anchor_pos);
        let mut drafts = Vec::with_capacity(depth);
        for d in 0..depth as u64 {
            let right = if self.seen.vision_dim > 0 {
                image_winner(digest)
            } else if self.seen.http_vocab.get().is_some() {
                40 + i32::from(b'2')
            } else {
                token_after(digest)
            };
            let draft = if (digest >> 7) % 3 == 0 { 2 + (right - 1) % (VOCAB as i32 - 2) } else { right };
            if _eos_tokens.contains(&draft) {
                if d == 0 {
                    *self.seen.empty_drafts.lock().unwrap() += 1;
                }
                break;
            }
            drafts.push(draft);
            digest = mix(digest, draft, anchor_pos + 1 + d);
        }
        Ok(drafts)
    }
    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        self.lanes[lane].soft.clear();
        self.cut(lane, 0, "reset")
    }
    fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
        self.seen.rollbacks.lock().unwrap()[self.rank] += 1;
        self.cut(lane, accepted_pos, "rollback")
    }
    fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        self.seen.checkpoints.lock().unwrap().push((lane, pos));
        Ok(())
    }
    fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        self.lanes[lane].soft.clear();
        self.cut(lane, pos, "restore")
    }
    fn drain_and_close(&mut self) -> Result<(), String> {
        let state = self.lanes.iter().map(|t| (t.len(), t.digest())).collect();
        self.seen.at_close.lock().unwrap()[self.rank] = state;
        Ok(())
    }
}

/// How one run is set up.
#[derive(Clone, Copy, Debug)]
pub(super) struct Setup {
    pub(super) lanes: usize,
    /// Three drafts a step from the last card; none without.
    pub(super) drafts: bool,
    pub(super) packed: bool,
    pub(super) wave_pack: bool,
    pub(super) synchronize_first_decode: bool,
    pub(super) batched: bool,
    pub(super) sampled: bool,
    pub(super) tile_rows: u32,
    pub(super) spread: LaneSpread,
    /// `CACHE_FMT_BF16` or `CACHE_FMT_FP8`: the format of the lanes' caches.
    pub(super) kv_tag: u8,
    pub(super) step_time: Duration,
    pub(super) draft_time: Duration,
    pub(super) measured: bool,
}

pub(super) fn four_cards(setup: Setup) -> (CardCluster, Arc<Seen>) {
    cards(setup, 4)
}

pub(super) fn cards(setup: Setup, n: usize) -> (CardCluster, Arc<Seen>) {
    cards_with_vision(setup, n, 0, 0)
}

pub(super) fn cards_with_vision(setup: Setup, n: usize, vision_dim: usize, patches: u64) -> (CardCluster, Arc<Seen>) {
    let mut addrs = parse_pci_list(CARDS).unwrap();
    addrs.truncate(n);
    let buf_bytes = STEP_AT + STEP_ROWS as usize * ROW;
    let (mut rings, tiles) = build_chain_rings(n, 2, buf_bytes).unwrap();
    let (step_rings, steps) = build_chain_rings(n, 2, buf_bytes).unwrap();
    rings.extend(step_rings);
    let seen = Arc::new(Seen { vision_dim, at_close: Mutex::new(vec![Vec::new(); n]), ..Seen::default() });
    let mut launched = Vec::new();
    for (rank, (((tx_map, rx_map), (step_tx, step_rx)), pci)) in tiles.into_iter().zip(steps).zip(addrs).enumerate() {
        let (parent, mut child) = UnixStream::pair().unwrap();
        let spec = WorkerOpenSpec {
            rank,
            world_size: n,
            pci,
            accel_index: rank as u32,
            module_id: Some(rank as u8),
            block_start: rank * 12,
            block_end: (rank + 1) * 12,
            has_embedding: rank == 0,
            has_vision: patches > 0,
            has_final_head: rank + 1 == n,
            has_drafter: rank + 1 == n,
            max_ctx: MAX_CTX,
            lanes: setup.lanes,
            max_step_rows: STEP_ROWS,
            tile_rows: setup.tile_rows,
            border_token_bytes: ROW as u64,
            planned_hbm_bytes: 64 << 30,
            transport_kind: TransportKind::HostMemory,
            allow_network_firmware: false,
            ring_slots: 2,
            max_slot_bytes: buf_bytes,
            kv_format_tag: setup.kv_tag,
            indexer_format_tag: setup.kv_tag,
            vision_max_patches: patches,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let seen = Arc::clone(&seen);
        let card = std::thread::spawn(move || {
            let open = read_open_spec(&mut child).map_err(|e| e.to_string())?;
            let token_bytes = match open.kv_format_tag {
                CACHE_FMT_BF16 => 1_024,
                CACHE_FMT_FP8 => 528,
                other => return Err(format!("no cache format {other}")),
            };
            let (rx, tx) = (Arc::new(Mutex::new(vec![0u8; buf_bytes])), Arc::new(Mutex::new(vec![0u8; buf_bytes])));
            let io = Io { rx: Arc::clone(&rx), tx: Arc::clone(&tx) };
            let stage = Stage {
                rank,
                world: n,
                token_bytes,
                rx,
                tx,
                lanes: (0..open.lanes).map(|_| LaneText::default()).collect(),
                step_time: setup.step_time,
                draft_time: setup.draft_time,
                measured: setup.measured,
                seen,
            };
            let transport = HostMemoryTransport::new(CardRank(rank), n, Duration::from_secs(10), io, tx_map, rx_map)
                .with_step_rings(step_tx, step_rx);
            serve_card_worker_with(&mut child, &open, &open.live_tag("users"), stage, transport, setup.spread)
        });
        launched.push((spec, parent, WorkerHandle::Thread(Some(card))));
    }
    let cluster = CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(10)).unwrap();
    (cluster, seen)
}
