//! The commands and answers between the coordinator and a card worker, as bytes.

use super::{PrefixData, PrefixOp, PrefixPart, PREFIX_CHUNK};
use super::wire_io::{TAG_PREFIX, RTAG_PREFIX};
use super::super::describe::{LaneStepSlice, TileArgs};
use super::wire_io::{
    get_bytes, get_counts, get_f32_vec, get_f64, get_hop, get_i32, get_str, get_u32, get_u64,
    get_u8, put_bytes, put_counts, put_f32_slice, put_f64, put_hop, put_i32, put_str, put_u32,
    put_u64, put_u8, RTAG_ACK, RTAG_CLOSED, RTAG_DRAFT_DONE, RTAG_ERROR, RTAG_IMAGES_ENCODED,
    RTAG_LANE_NOTED, RTAG_READY, RTAG_SCORES_READ, RTAG_STEP_DONE, RTAG_TILE_DONE, TAG_CLOSE,
    TAG_ENCODE_IMAGES, TAG_LANE_NOTE, TAG_MTP_DRAFT, TAG_READ_SCORES, TAG_RESET_LANE,
    TAG_RESTORE_LANE_CHECKPOINT, TAG_ROLLBACK_LANE, TAG_RUN_STEP, TAG_RUN_TILE,
    TAG_SAVE_LANE_CHECKPOINT, TAG_SET_DECODE_CACHE, TAG_STAGE_SOFT_EMBEDDINGS,
};
use super::wire_io::{TAG_MTP_DRAFT_BATCH, RTAG_DRAFT_BATCH_DONE};
use super::{Observation, DraftRequest, DraftSampleSpec, LaneNote, Outcome, Scores, WorkerCmd, WorkerReply};
use std::io::{self, Read, Write};

// TODO(proof #1217): the peer cannot request more than one staging window per frame.
fn prefix_len(n: usize) -> io::Result<usize> {
    if n > PREFIX_CHUNK {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "oversize prefix chunk"));
    }
    Ok(n)
}

fn prefix_bytes(r: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut bytes = vec![0; prefix_len(get_u32(r)? as usize)?];
    r.read_exact(&mut bytes)?;
    Ok(bytes)
}

// TODO(proof #1217): reject oversized planes before allocation. Each transfer fits a wire chunk.
fn observation_bytes(r: &mut impl Read) -> io::Result<Vec<u8>> {
    let n = get_u32(r)? as usize;
    if n > super::OBSERVATION_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "observation exceeds limit"));
    }
    let mut bytes = vec![0; n];
    for chunk in bytes.chunks_mut(4096) {
        r.read_exact(chunk)?;
    }
    Ok(bytes)
}

fn put_observation_bytes(w: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > super::OBSERVATION_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "observation exceeds limit"));
    }
    put_u32(w, bytes.len() as u32)?;
    for chunk in bytes.chunks(4096) {
        w.write_all(chunk)?;
    }
    Ok(())
}

const TAG_OBSERVE: u8 = 41;
// TODO(proof #1217): a Rapid frame never shares its number with another frame.
#[cfg(feature = "rapid-stage")]
const TAG_RAPID: u8 = 60;
#[cfg(feature = "rapid-stage")]
const RTAG_RAPID: u8 = 160;
const RTAG_OBSERVED: u8 = 141;

// TODO(proof #1217): prompt and verify payloads are bounded before allocation.
fn observation_len(n: usize, limit: usize) -> io::Result<usize> {
    if (1..=limit).contains(&n) { Ok(n) } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, "invalid observation length"))
    }
}

// TODO(proof #1217): transfer exactly four little-endian bytes per
// validated token without reading into the next event on the control socket.
fn put_observation_tokens<const BYTES: usize>(w: &mut impl Write, ids: &[i32]) -> io::Result<()> {
    let mut buf = [0; BYTES];
    for chunk in ids.chunks(BYTES / 4) {
        for (dst, id) in buf.chunks_exact_mut(4).zip(chunk) {
            dst.copy_from_slice(&id.to_le_bytes());
        }
        w.write_all(&buf[..chunk.len() * 4])?;
    }
    Ok(())
}

fn get_observation_tokens<const BYTES: usize>(r: &mut impl Read, n: usize) -> io::Result<Vec<i32>> {
    let mut buf = [0; BYTES];
    let mut ids = Vec::with_capacity(n);
    while ids.len() < n {
        let bytes = (n - ids.len()).min(BYTES / 4) * 4;
        r.read_exact(&mut buf[..bytes])?;
        ids.extend(buf[..bytes].chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])));
    }
    Ok(ids)
}

pub fn write_cmd(w: &mut impl Write, cmd: &WorkerCmd) -> io::Result<()> {
    match cmd {
        WorkerCmd::Observe { step_seq, lane, request, event } => {
            put_u8(w, TAG_OBSERVE)?;
            put_u64(w, *step_seq)?;
            put_u32(w, *lane as u32)?;
            put_u64(w, *request)?;
            match event {
                Observation::Begin { prompt, cached, base } => {
                    put_u8(w, 0)?;
                    put_u64(w, *cached)?;
                    put_u64(w, base.unwrap_or(u64::MAX))?;
                    put_u32(w, observation_len(prompt.len(), 1 << 20)? as u32)?;
                    put_observation_tokens::<4096>(w, prompt)?;
                }
                Observation::Commit { pos, inputs, outputs, layers } => {
                    put_u8(w, if layers.is_empty() { 1 } else { 3 })?;
                    put_u64(w, *pos)?;
                    put_u32(w, observation_len(inputs.len(), 16)? as u32)?;
                    if inputs.len() != outputs.len() {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "unpaired observation"));
                    }
                    put_observation_tokens::<64>(w, inputs)?;
                    put_observation_tokens::<64>(w, outputs)?;
                    if !layers.is_empty() {
                        put_observation_bytes(w, layers)?;
                    }
                }
                Observation::End => put_u8(w, 2)?,
                Observation::Prefill => put_u8(w, 4)?,
            }
        }
        WorkerCmd::Prefix { step_seq, epoch, part } => {
            put_u8(w, TAG_PREFIX)?;
            put_u64(w, *step_seq)?;
            put_u64(w, *epoch)?;
            put_u32(w, part.lane as u32)?;
            put_u64(w, part.pos)?;
            put_u64(w, part.valid)?;
            match &part.op {
                PrefixOp::Layout => put_u8(w, 3)?,
                PrefixOp::Measure => put_u8(w, 0)?,
                PrefixOp::Delta { base, shifted, offset } => {
                    put_u8(w, if offset.is_some() { 5 } else { 4 })?;
                    put_u64(w, *base)?;
                    put_u64(w, *shifted)?;
                    if let Some(offset) = offset { put_u64(w, *offset)?; }
                }
                PrefixOp::Read { offset } => {
                    put_u8(w, 1)?;
                    put_u64(w, *offset)?;
                }
                PrefixOp::Write { offset, total, bytes } => {
                    prefix_len(bytes.len())?;
                    put_u8(w, 2)?;
                    put_u64(w, *offset)?;
                    put_u64(w, *total)?;
                    put_bytes(w, bytes)?;
                }
            }
        }
        WorkerCmd::ReadScores { step_seq, lane, first, rows } => {
            put_u8(w, TAG_READ_SCORES)?;
            put_u64(w, *step_seq)?;
            put_u32(w, *lane as u32)?;
            put_u32(w, *first)?;
            put_u32(w, *rows)?;
        }
        WorkerCmd::RunStep { step_seq, input_tokens, slices, snapshot_for_rollback, scores } => {
            put_u8(w, TAG_RUN_STEP)?;
            put_u64(w, *step_seq)?;
            put_u8(w, u8::from(*snapshot_for_rollback) | ((*scores as u8) << 1))?;
            put_u32(w, input_tokens.len() as u32)?;
            for &tok in input_tokens {
                put_i32(w, tok)?;
            }
            put_u32(w, slices.len() as u32)?;
            for s in slices {
                put_u32(w, s.lane as u32)?;
                put_u32(w, s.row_offset)?;
                put_u32(w, s.row_count)?;
                put_u64(w, s.start_pos)?;
            }
        }
        WorkerCmd::RunTile { step_seq, input_tokens, tile, want_logits } => {
            put_u8(w, TAG_RUN_TILE)?;
            put_u64(w, *step_seq)?;
            put_u8(w, u8::from(*want_logits))?;
            put_u32(w, tile.lane as u32)?;
            put_u64(w, tile.start_pos)?;
            put_u32(w, tile.active_rows)?;
            put_u32(w, tile.tile_rows)?;
            put_u32(w, input_tokens.len() as u32)?;
            for &tok in input_tokens {
                put_i32(w, tok)?;
            }
        }
        WorkerCmd::MtpDraft { step_seq, request } => {
            put_u8(w, TAG_MTP_DRAFT)?;
            put_u64(w, *step_seq)?;
            put_request(w, request)?;
        }
        WorkerCmd::MtpDraftBatch { step_seq, requests } => {
            put_u8(w, TAG_MTP_DRAFT_BATCH)?;
            put_u64(w, *step_seq)?;
            put_u32(w, batch_len(requests.len())? as u32)?;
            for request in requests {
                put_request(w, request)?;
            }
        }
        WorkerCmd::ResetLane { lane } => {
            put_u8(w, TAG_RESET_LANE)?;
            put_u32(w, *lane as u32)?;
        }
        WorkerCmd::RollbackLane { lane, accepted_pos } => {
            put_u8(w, TAG_ROLLBACK_LANE)?;
            put_u32(w, *lane as u32)?;
            put_u64(w, *accepted_pos)?;
        }
        WorkerCmd::SetDecodeCache { enabled } => {
            put_u8(w, TAG_SET_DECODE_CACHE)?;
            put_u8(w, u8::from(*enabled))?;
        }
        WorkerCmd::StageSoftEmbeddings { lane, positions, hidden_bf16 } => {
            put_u8(w, TAG_STAGE_SOFT_EMBEDDINGS)?;
            put_u32(w, *lane as u32)?;
            put_u32(
                w,
                u32::try_from(positions.len())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many soft positions"))?,
            )?;
            for &pos in positions {
                put_u64(w, pos)?;
            }
            put_u32(
                w,
                u32::try_from(hidden_bf16.len())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "soft embeddings too large"))?,
            )?;
            if !hidden_bf16.is_empty() {
                let mut raw = Vec::with_capacity(hidden_bf16.len() * 2);
                for &x in hidden_bf16 {
                    raw.extend_from_slice(&x.to_le_bytes());
                }
                w.write_all(&raw)?;
            }
        }
        WorkerCmd::SaveLaneCheckpoint { lane, pos } => {
            put_u8(w, TAG_SAVE_LANE_CHECKPOINT)?;
            put_u32(w, *lane as u32)?;
            put_u64(w, *pos)?;
        }
        WorkerCmd::RestoreLaneCheckpoint { lane, pos } => {
            put_u8(w, TAG_RESTORE_LANE_CHECKPOINT)?;
            put_u32(w, *lane as u32)?;
            put_u64(w, *pos)?;
        }
        WorkerCmd::LaneNote { lane, note } => {
            put_u8(w, TAG_LANE_NOTE)?;
            put_u32(w, *lane as u32)?;
            let (kind, a, b) = match *note {
                LaneNote::Begin { prompt, cached } => (0, prompt, cached),
                LaneNote::End(Outcome::Done) => (1, 0, 0),
                LaneNote::End(Outcome::Cancelled) => (2, 0, 0),
                LaneNote::End(Outcome::Error) => (3, 0, 0),
                LaneNote::ExportStart => (4, 0, 0),
                LaneNote::ExportEnd => (5, 0, 0),
            };
            put_u8(w, kind)?;
            put_u64(w, a)?;
            put_u64(w, b)?;
        }
        WorkerCmd::EncodeImages { images } => {
            put_u8(w, TAG_ENCODE_IMAGES)?;
            put_u32(
                w,
                u32::try_from(images.len())
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many images"))?,
            )?;
            for im in images {
                for v in [
                    im.src_width,
                    im.src_height,
                    im.width,
                    im.height,
                    im.grid_h,
                    im.grid_w,
                    im.row_len,
                    im.merge,
                ] {
                    put_u32(
                        w,
                        u32::try_from(v).map_err(|_| {
                            io::Error::new(io::ErrorKind::InvalidInput, "image dim overflows u32")
                        })?,
                    )?;
                }
                put_u32(
                    w,
                    u32::try_from(im.pixels.len()).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "image pixel payload too large")
                    })?,
                )?;
                if !im.pixels.is_empty() {
                    let mut raw = Vec::with_capacity(im.pixels.len() * 2);
                    for &x in &im.pixels {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                    w.write_all(&raw)?;
                }
            }
        }
        #[cfg(feature = "rapid-stage")]
        WorkerCmd::Rapid(cmd) => {
            put_u8(w, TAG_RAPID)?;
            put_str(w, cmd)?;
        }
        WorkerCmd::Close => {
            put_u8(w, TAG_CLOSE)?;
        }
    }
    w.flush()
}

pub fn read_cmd(r: &mut impl Read) -> io::Result<WorkerCmd> {
    match get_u8(r)? {
        TAG_OBSERVE => {
            let (step_seq, lane, request) = (get_u64(r)?, get_u32(r)? as usize, get_u64(r)?);
            let event = match get_u8(r)? {
                0 => {
                    let (cached, base) = (get_u64(r)?, get_u64(r)?);
                    let n = observation_len(get_u32(r)? as usize, 1 << 20)?;
                    let prompt = get_observation_tokens::<4096>(r, n)?;
                    Observation::Begin { prompt, cached, base: (base != u64::MAX).then_some(base) }
                }
                tag @ (1 | 3) => {
                    let pos = get_u64(r)?;
                    let n = observation_len(get_u32(r)? as usize, 16)?;
                    let mut tokens = || get_observation_tokens::<64>(r, n);
                    Observation::Commit {
                        pos, inputs: tokens()?, outputs: tokens()?,
                        layers: if tag == 3 { observation_bytes(r)? } else { vec![] },
                    }
                }
                2 => Observation::End,
                4 => Observation::Prefill,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid observation tag")),
            };
            Ok(WorkerCmd::Observe { step_seq, lane, request, event })
        }
        TAG_RUN_STEP => {
            let step_seq = get_u64(r)?;
            let flags = get_u8(r)?;
            let snapshot_for_rollback = (flags & 1) != 0;
            let scores = match flags >> 1 {
                0 => Scores::None,
                1 => Scores::Lists,
                2 => Scores::Rows,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad step flags")),
            };
            let n_tok = get_u32(r)? as usize;
            if n_tok > 1 << 20 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many step tokens"));
            }
            let mut input_tokens = Vec::with_capacity(n_tok);
            for _ in 0..n_tok {
                input_tokens.push(get_i32(r)?);
            }
            let n_slices = get_u32(r)? as usize;
            if n_slices > 1024 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many lane slices"));
            }
            let mut slices = Vec::with_capacity(n_slices);
            for _ in 0..n_slices {
                slices.push(LaneStepSlice {
                    lane: get_u32(r)? as usize,
                    row_offset: get_u32(r)?,
                    row_count: get_u32(r)?,
                    start_pos: get_u64(r)?,
                });
            }
            Ok(WorkerCmd::RunStep { step_seq, input_tokens, slices, snapshot_for_rollback, scores })
        }
        TAG_READ_SCORES => Ok(WorkerCmd::ReadScores {
            step_seq: get_u64(r)?,
            lane: get_u32(r)? as usize,
            first: get_u32(r)?,
            rows: get_u32(r)?,
        }),
        TAG_RUN_TILE => {
            let step_seq = get_u64(r)?;
            let want_logits = get_u8(r)? != 0;
            let lane = get_u32(r)? as usize;
            let start_pos = get_u64(r)?;
            let active_rows = get_u32(r)?;
            let tile_rows = get_u32(r)?;
            let n_tok = get_u32(r)? as usize;
            if n_tok > 1 << 20 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many tile tokens"));
            }
            let mut input_tokens = Vec::with_capacity(n_tok);
            for _ in 0..n_tok {
                input_tokens.push(get_i32(r)?);
            }
            Ok(WorkerCmd::RunTile {
                step_seq,
                input_tokens,
                tile: TileArgs { lane, start_pos, active_rows, tile_rows },
                want_logits,
            })
        }
        TAG_PREFIX => {
            let step_seq = get_u64(r)?;
            let epoch = get_u64(r)?;
            let lane = get_u32(r)? as usize;
            let pos = get_u64(r)?;
            let valid = get_u64(r)?;
            let op = match get_u8(r)? {
                3 => PrefixOp::Layout,
                tag @ (4 | 5) => PrefixOp::Delta {
                    base: get_u64(r)?, shifted: get_u64(r)?,
                    offset: (tag == 5).then(|| get_u64(r)).transpose()?,
                },
                0 => PrefixOp::Measure,
                1 => PrefixOp::Read { offset: get_u64(r)? },
                2 => PrefixOp::Write {
                    offset: get_u64(r)?, total: get_u64(r)?, bytes: prefix_bytes(r)?.into(),
                },
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown prefix op")),
            };
            Ok(WorkerCmd::Prefix { step_seq, epoch, part: PrefixPart { lane, pos, valid, op } })
        }
        TAG_MTP_DRAFT => Ok(WorkerCmd::MtpDraft {
            step_seq: get_u64(r)?,
            request: get_request(r)?,
        }),
        TAG_MTP_DRAFT_BATCH => {
            let step_seq = get_u64(r)?;
            let n = batch_len(get_u32(r)? as usize)?;
            let requests = (0..n).map(|_| get_request(r)).collect::<io::Result<_>>()?;
            Ok(WorkerCmd::MtpDraftBatch { step_seq, requests })
        }
        TAG_RESET_LANE => Ok(WorkerCmd::ResetLane { lane: get_u32(r)? as usize }),
        TAG_ROLLBACK_LANE => Ok(WorkerCmd::RollbackLane {
            lane: get_u32(r)? as usize,
            accepted_pos: get_u64(r)?,
        }),
        TAG_SET_DECODE_CACHE => Ok(WorkerCmd::SetDecodeCache {
            enabled: get_u8(r)? != 0,
        }),
        TAG_STAGE_SOFT_EMBEDDINGS => {
            let lane = get_u32(r)? as usize;
            let n_pos = get_u32(r)? as usize;
            if n_pos > (1 << 18) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many soft embedding positions"));
            }
            let mut positions = Vec::with_capacity(n_pos);
            for _ in 0..n_pos {
                positions.push(get_u64(r)?);
            }
            let n_bf16 = get_u32(r)? as usize;
            if n_bf16 > (128 << 20) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "soft embeddings payload exceeds 256 MiB"));
            }
            let mut raw = vec![0u8; n_bf16 * 2];
            if !raw.is_empty() {
                r.read_exact(&mut raw)?;
            }
            let hidden_bf16 = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok(WorkerCmd::StageSoftEmbeddings { lane, positions, hidden_bf16 })
        }
        TAG_SAVE_LANE_CHECKPOINT => Ok(WorkerCmd::SaveLaneCheckpoint {
            lane: get_u32(r)? as usize,
            pos: get_u64(r)?,
        }),
        TAG_RESTORE_LANE_CHECKPOINT => Ok(WorkerCmd::RestoreLaneCheckpoint {
            lane: get_u32(r)? as usize,
            pos: get_u64(r)?,
        }),
        TAG_ENCODE_IMAGES => {
            let n_img = get_u32(r)? as usize;
            if n_img > 256 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many images in EncodeImages"));
            }
            let mut images = Vec::with_capacity(n_img);
            for _ in 0..n_img {
                let src_width = get_u32(r)? as usize;
                let src_height = get_u32(r)? as usize;
                let width = get_u32(r)? as usize;
                let height = get_u32(r)? as usize;
                let grid_h = get_u32(r)? as usize;
                let grid_w = get_u32(r)? as usize;
                let row_len = get_u32(r)? as usize;
                let merge = get_u32(r)? as usize;
                let n_pix = get_u32(r)? as usize;
                if n_pix > (1 << 28) {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "image pixel payload exceeds bound"));
                }
                let mut raw = vec![0u8; n_pix * 2];
                if !raw.is_empty() {
                    r.read_exact(&mut raw)?;
                }
                let pixels = raw
                    .chunks_exact(2)
                    .map(|c| u16::from_le_bytes([c[0], c[1]]))
                    .collect();
                images.push(crate::vision::PreparedImage {
                    src_width,
                    src_height,
                    width,
                    height,
                    grid_h,
                    grid_w,
                    row_len,
                    merge,
                    pixels,
                });
            }
            Ok(WorkerCmd::EncodeImages { images })
        }
        TAG_LANE_NOTE => {
            let lane = get_u32(r)? as usize;
            let (kind, prompt, cached) = (get_u8(r)?, get_u64(r)?, get_u64(r)?);
            let note = match kind {
                0 => LaneNote::Begin { prompt, cached },
                1 => LaneNote::End(Outcome::Done),
                2 => LaneNote::End(Outcome::Cancelled),
                3 => LaneNote::End(Outcome::Error),
                4 => LaneNote::ExportStart,
                5 => LaneNote::ExportEnd,
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid lane note")),
            };
            Ok(WorkerCmd::LaneNote { lane, note })
        }
        #[cfg(feature = "rapid-stage")]
        TAG_RAPID => Ok(WorkerCmd::Rapid(get_str(r)?)),
        TAG_CLOSE => Ok(WorkerCmd::Close),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown multi-card worker command tag {other}"),
        )),
    }
}

pub fn write_reply(w: &mut impl Write, rep: &WorkerReply) -> io::Result<()> {
    match rep {
        WorkerReply::Ready { rank, pci, hbm_used_bytes, prewarm_compiled_entries, live_tag } => {
            put_u8(w, RTAG_READY)?;
            put_u32(w, *rank as u32)?;
            put_str(w, pci)?;
            put_u64(w, *hbm_used_bytes)?;
            put_u64(w, *prewarm_compiled_entries)?;
            put_str(w, live_tag)?;
        }
        WorkerReply::Observed { step_seq, lane, request, bytes } => {
            put_u8(w, RTAG_OBSERVED)?;
            put_u64(w, *step_seq)?;
            put_u32(w, *lane as u32)?;
            put_u64(w, *request)?;
            put_observation_bytes(w, bytes)?;
        }
        WorkerReply::Prefix { step_seq, epoch, rank, data } => {
            prefix_len(data.bytes.len())?;
            put_u8(w, RTAG_PREFIX)?;
            put_u64(w, *step_seq)?;
            put_u64(w, *epoch)?;
            put_u32(w, *rank as u32)?;
            put_u64(w, data.total)?;
            put_u64(w, data.rows_bytes)?;
            put_bytes(w, &data.bytes)?;
        }
        WorkerReply::ScoresRead { step_seq, rows_bf16 } => {
            put_u8(w, RTAG_SCORES_READ)?;
            put_u64(w, *step_seq)?;
            put_bytes(w, &rows_bf16.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
        }
        WorkerReply::StepDone { step_seq, output_tokens, logits_f32, lists, compute_us, rx_hop, tx_hop, counts } => {
            put_u8(w, RTAG_STEP_DONE)?;
            put_u64(w, *step_seq)?;
            put_u32(w, output_tokens.len() as u32)?;
            for &t in output_tokens {
                put_i32(w, t)?;
            }
            put_f32_slice(w, logits_f32)?;
            put_bytes(w, lists)?;
            put_f64(w, *compute_us)?;
            put_hop(w, *rx_hop)?;
            put_hop(w, *tx_hop)?;
            put_counts(w, counts)?;
        }
        WorkerReply::TileDone { step_seq, output_token, logits_f32, compute_us, rx_hop, tx_hop, counts } => {
            put_u8(w, RTAG_TILE_DONE)?;
            put_u64(w, *step_seq)?;
            match output_token {
                None => put_u8(w, 0)?,
                Some(t) => {
                    put_u8(w, 1)?;
                    put_i32(w, *t)?;
                }
            }
            put_f32_slice(w, logits_f32)?;
            put_f64(w, *compute_us)?;
            put_hop(w, *rx_hop)?;
            put_hop(w, *tx_hop)?;
            put_counts(w, counts)?;
        }
        WorkerReply::DraftDone { step_seq, draft_tokens, compute_us, counts } => {
            put_u8(w, RTAG_DRAFT_DONE)?;
            put_u64(w, *step_seq)?;
            put_drafts(w, draft_tokens)?;
            put_f64(w, *compute_us)?;
            put_counts(w, counts)?;
        }
        WorkerReply::DraftBatchDone { step_seq, drafts, compute_us, counts } => {
            put_u8(w, RTAG_DRAFT_BATCH_DONE)?;
            put_u64(w, *step_seq)?;
            put_u32(w, batch_len(drafts.len())? as u32)?;
            for tokens in drafts {
                put_drafts(w, tokens)?;
            }
            put_f64(w, *compute_us)?;
            put_counts(w, counts)?;
        }
        WorkerReply::LaneNoted { lane, counts } => {
            put_u8(w, RTAG_LANE_NOTED)?;
            put_u32(w, *lane as u32)?;
            put_counts(w, counts)?;
        }
        WorkerReply::ImagesEncoded { embeddings_bf16, compute_us } => {
            put_u8(w, RTAG_IMAGES_ENCODED)?;
            put_u32(
                w,
                u32::try_from(embeddings_bf16.len()).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "too many encoded image outputs")
                })?,
            )?;
            for emb in embeddings_bf16 {
                put_u32(
                    w,
                    u32::try_from(emb.len()).map_err(|_| {
                        io::Error::new(io::ErrorKind::InvalidInput, "encoded image output too large")
                    })?,
                )?;
                if !emb.is_empty() {
                    let mut raw = Vec::with_capacity(emb.len() * 2);
                    for &x in emb {
                        raw.extend_from_slice(&x.to_le_bytes());
                    }
                    w.write_all(&raw)?;
                }
            }
            put_f64(w, *compute_us)?;
        }
        #[cfg(feature = "rapid-stage")]
        WorkerReply::Rapid(msg, scores) => {
            put_u8(w, RTAG_RAPID)?;
            put_str(w, msg)?;
            put_f32_slice(w, scores)?;
        }
        WorkerReply::Ack => put_u8(w, RTAG_ACK)?,
        WorkerReply::Closed => put_u8(w, RTAG_CLOSED)?,
        WorkerReply::Error(msg) => {
            put_u8(w, RTAG_ERROR)?;
            put_str(w, msg)?;
        }
    }
    w.flush()
}

pub fn read_reply(r: &mut impl Read) -> io::Result<WorkerReply> {
    match get_u8(r)? {
        RTAG_READY => Ok(WorkerReply::Ready {
            rank: get_u32(r)? as usize,
            pci: get_str(r)?,
            hbm_used_bytes: get_u64(r)?,
            prewarm_compiled_entries: get_u64(r)?,
            live_tag: get_str(r)?,
        }),
        RTAG_OBSERVED => Ok(WorkerReply::Observed {
            step_seq: get_u64(r)?, lane: get_u32(r)? as usize, request: get_u64(r)?, bytes: observation_bytes(r)?,
        }),
        RTAG_PREFIX => Ok(WorkerReply::Prefix {
            step_seq: get_u64(r)?, epoch: get_u64(r)?, rank: get_u32(r)? as usize,
            data: PrefixData {
                total: get_u64(r)?, rows_bytes: get_u64(r)?, bytes: prefix_bytes(r)?,
            },
        }),
        RTAG_SCORES_READ => {
            let step_seq = get_u64(r)?;
            let raw = get_bytes(r)?;
            let rows_bf16 = raw.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
            Ok(WorkerReply::ScoresRead { step_seq, rows_bf16 })
        }
        RTAG_STEP_DONE => {
            let step_seq = get_u64(r)?;
            let n = get_u32(r)? as usize;
            if n > 1 << 20 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many output tokens"));
            }
            let mut output_tokens = Vec::with_capacity(n);
            for _ in 0..n {
                output_tokens.push(get_i32(r)?);
            }
            let logits_f32 = get_f32_vec(r)?;
            let lists = get_bytes(r)?;
            Ok(WorkerReply::StepDone {
                step_seq,
                output_tokens,
                logits_f32,
                lists,
                compute_us: get_f64(r)?,
                rx_hop: get_hop(r)?,
                tx_hop: get_hop(r)?,
                counts: get_counts(r)?,
            })
        }
        RTAG_TILE_DONE => {
            let step_seq = get_u64(r)?;
            let output_token = match get_u8(r)? {
                0 => None,
                1 => Some(get_i32(r)?),
                _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "bad optional token")),
            };
            let logits_f32 = get_f32_vec(r)?;
            Ok(WorkerReply::TileDone {
                step_seq,
                output_token,
                logits_f32,
                compute_us: get_f64(r)?,
                rx_hop: get_hop(r)?,
                tx_hop: get_hop(r)?,
                counts: get_counts(r)?,
            })
        }
        RTAG_DRAFT_DONE => {
            let step_seq = get_u64(r)?;
            let draft_tokens = get_drafts(r)?;
            Ok(WorkerReply::DraftDone {
                step_seq,
                draft_tokens,
                compute_us: get_f64(r)?,
                counts: get_counts(r)?,
            })
        }
        RTAG_DRAFT_BATCH_DONE => {
            let step_seq = get_u64(r)?;
            let n = batch_len(get_u32(r)? as usize)?;
            let drafts = (0..n).map(|_| get_drafts(r)).collect::<io::Result<_>>()?;
            Ok(WorkerReply::DraftBatchDone {
                step_seq, drafts, compute_us: get_f64(r)?, counts: get_counts(r)?,
            })
        }
        RTAG_LANE_NOTED => Ok(WorkerReply::LaneNoted { lane: get_u32(r)? as usize, counts: get_counts(r)? }),
        RTAG_IMAGES_ENCODED => {
            let n_img = get_u32(r)? as usize;
            if n_img > 256 {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "too many encoded image outputs"));
            }
            let mut embeddings_bf16 = Vec::with_capacity(n_img);
            for _ in 0..n_img {
                let n_bf16 = get_u32(r)? as usize;
                if n_bf16 > (128 << 20) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "encoded image payload exceeds 256 MiB",
                    ));
                }
                let mut raw = vec![0u8; n_bf16 * 2];
                if !raw.is_empty() {
                    r.read_exact(&mut raw)?;
                }
                embeddings_bf16.push(
                    raw.chunks_exact(2)
                        .map(|c| u16::from_le_bytes([c[0], c[1]]))
                        .collect(),
                );
            }
            Ok(WorkerReply::ImagesEncoded {
                embeddings_bf16,
                compute_us: get_f64(r)?,
            })
        }
        #[cfg(feature = "rapid-stage")]
        RTAG_RAPID => Ok(WorkerReply::Rapid(get_str(r)?, get_f32_vec(r)?)),
        RTAG_ACK => Ok(WorkerReply::Ack),
        RTAG_CLOSED => Ok(WorkerReply::Closed),
        RTAG_ERROR => Ok(WorkerReply::Error(get_str(r)?)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unknown multi-card worker reply tag {other}"),
        )),
    }
}

// TODO(proof #1217): reject out-of-range batch widths before allocating any lane data.
fn batch_len(n: usize) -> io::Result<usize> {
    if !(2..=super::MAX_DRAFT_BATCH).contains(&n) {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad MTP batch width"));
    }
    Ok(n)
}

fn put_request(w: &mut impl Write, request: &DraftRequest) -> io::Result<()> {
    let DraftRequest { lane, prime_tokens, anchor_pos, anchor_token, depth, eos_tokens, sample } = request;
    put_u32(w, *lane as u32)?;
    put_u64(w, *anchor_pos)?;
    put_i32(w, *anchor_token)?;
    put_u32(w, *depth as u32)?;
    put_u32(w, prime_tokens.len() as u32)?;
    for &t in prime_tokens {
        put_i32(w, t)?;
    }
    put_u32(w, eos_tokens.len() as u32)?;
    for &t in eos_tokens {
        put_i32(w, t)?;
    }
    match sample {
        Some(sp) => {
            put_u8(w, 1)?;
            put_u32(w, sp.temperature_bits)?;
            put_u64(w, sp.top_k)?;
            put_u32(w, sp.top_p_bits)?;
            put_u32(w, sp.min_p_bits)?;
            put_u64(w, sp.seed)?;
            put_u8(w, u8::from(sp.coupled) | (u8::from(sp.draft_trunc) << 1))?;
        }
        None => put_u8(w, 0)?,
    }
    Ok(())
}

fn get_request(r: &mut impl Read) -> io::Result<DraftRequest> {
    let lane = get_u32(r)? as usize;
    let anchor_pos = get_u64(r)?;
    let anchor_token = get_i32(r)?;
    let depth = get_u32(r)? as usize;
    let n_prime = get_u32(r)? as usize;
    if n_prime > 1 << 20 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "too many MTP prime tokens"));
    }
    let mut prime_tokens = Vec::with_capacity(n_prime);
    for _ in 0..n_prime {
        prime_tokens.push(get_i32(r)?);
    }
    let n_eos = get_u32(r)? as usize;
    if n_eos > 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "too many EOS tokens"));
    }
    let mut eos_tokens = Vec::with_capacity(n_eos);
    for _ in 0..n_eos {
        eos_tokens.push(get_i32(r)?);
    }
    let sample = if get_u8(r)? != 0 {
        let temperature_bits = get_u32(r)?;
        let top_k = get_u64(r)?;
        let top_p_bits = get_u32(r)?;
        let min_p_bits = get_u32(r)?;
        let seed = get_u64(r)?;
        let flags = get_u8(r)?;
        Some(DraftSampleSpec {
            temperature_bits,
            top_k,
            top_p_bits,
            min_p_bits,
            seed,
            coupled: (flags & 1) != 0,
            draft_trunc: (flags & 2) != 0,
        })
    } else {
        None
    };
    Ok(DraftRequest {
        lane,
        prime_tokens,
        anchor_pos,
        anchor_token,
        depth,
        eos_tokens,
        sample,
    })
}

fn put_drafts(w: &mut impl Write, draft_tokens: &[i32]) -> io::Result<()> {
    put_u32(w, draft_tokens.len() as u32)?;
    for &t in draft_tokens {
        put_i32(w, t)?;
    }
    Ok(())
}

fn get_drafts(r: &mut impl Read) -> io::Result<Vec<i32>> {
    let n = get_u32(r)? as usize;
    if n > 1024 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "too many draft tokens"));
    }
    let mut draft_tokens = Vec::with_capacity(n);
    for _ in 0..n {
        draft_tokens.push(get_i32(r)?);
    }
    Ok(draft_tokens)
}

#[test]
fn observation_tokens_keep_the_wire_format_and_stop_at_the_frame_boundary() {
    #[derive(Default)]
    struct Writes(Vec<u8>, usize);
    impl Write for Writes {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.extend_from_slice(bytes);
            self.1 += 1;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> { Ok(()) }
    }
    for n in [1usize, 16, 1023, 1024, 1025, 1 << 20] {
        let ids: Vec<_> = (0..n).map(|i| (i as i32).wrapping_mul(-1234567)).collect();
        let mut w = Writes::default();
        put_observation_tokens::<4096>(&mut w, &ids).unwrap();
        assert_eq!(w.1, n.div_ceil(1024));
        assert!(w.0.iter().copied().eq(ids.iter().flat_map(|id| id.to_le_bytes())));
        let mut truncated = &w.0[..w.0.len() - 1];
        assert!(get_observation_tokens::<4096>(&mut truncated, n).is_err());
        w.0.push(0xaa);
        let mut input = w.0.as_slice();
        assert_eq!(get_observation_tokens::<4096>(&mut input, n).unwrap(), ids);
        assert_eq!(input, [0xaa]);
    }
}

#[test]
fn key_prefill_is_a_request_scoped_observation_without_a_payload() {
    let cmd = WorkerCmd::Observe {
        step_seq: 7, lane: 0, request: 0x100000002, event: Observation::Prefill,
    };
    let mut frame = vec![];
    write_cmd(&mut frame, &cmd).unwrap();
    let last = frame.len() - 1;
    assert!(read_cmd(&mut &frame[..last]).is_err());
    frame.push(97);
    let mut input = frame.as_slice();
    assert!(matches!(read_cmd(&mut input).unwrap(), WorkerCmd::Observe {
        step_seq: 7, lane: 0, request: 0x100000002, event: Observation::Prefill,
    }));
    assert_eq!(input, [97]);
    frame[last] = 5;
    assert!(read_cmd(&mut &frame[..]).is_err());
}

#[test]
fn joined_observation_layers_are_bounded_and_framed() {
    for n in [0, 4095, 4096, 4097, 17 * 4096 + 1] {
        let layers = vec![0x33; n];
        let cmd = WorkerCmd::Observe {
            step_seq: 13, lane: 3, request: 0x100000007,
            event: Observation::Commit { pos: 32768, inputs: vec![3, 4], outputs: vec![4, 5], layers: layers.clone() },
        };
        let mut frame = vec![];
        write_cmd(&mut frame, &cmd).unwrap();
        assert!(read_cmd(&mut &frame[..frame.len() - 1]).is_err());
        frame.push(42);
        let mut input = frame.as_slice();
        let WorkerCmd::Observe { step_seq: 13, lane: 3, request: 0x100000007,
            event: Observation::Commit { layers: got, .. } } = read_cmd(&mut input).unwrap() else { panic!() };
        assert_eq!(got, layers);
        assert_eq!(input, [42]);
    }
    assert!(observation_bytes(&mut &u32::MAX.to_le_bytes()[..]).is_err());
}
