//! What crosses a Direct worker's private socket for the taps: the features
//! its parent selected for the model, and the readouts it sends back. Every
//! Direct worker uses these, so a model's link carries no tap code of its
//! own beyond the message tags it reserves.
use super::super::CHUNK_SIZES;
use super::DirectPlan;
use crate::nic::{
    insight::{InsightTap, Item, ProbeFrame, RadarFrame, SteerFrame},
    layout as fw, options,
};
use std::{
    ffi::OsString,
    io::{self, Read, Write},
    os::unix::ffi::{OsStrExt, OsStringExt},
    path::{Path, PathBuf},
};

const MAX_TEXT: usize = 48 * 1024;
/// Rows of one readout group: the widest committed block of a step.
pub(crate) const MAX_GROUP: usize = 16;
/// Host steering can score the full speculative block, including the bonus token.
/// Firmware radar and probe groups retain their smaller bound.
const MAX_STEER_ROWS: usize = crate::engine::shared::spec::SPEC_MAX_ROWS as usize;

fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
fn put(out: &mut impl Write, n: u64) -> io::Result<()> {
    out.write_all(&n.to_le_bytes())
}
fn word<const N: usize>(input: &mut impl Read) -> io::Result<[u8; N]> {
    let mut b = [0; N];
    input.read_exact(&mut b)?;
    Ok(b)
}
fn get(input: &mut impl Read) -> io::Result<u64> {
    Ok(u64::from_le_bytes(word(input)?))
}
// TODO(proof #1217): Cap lengths before conversion or allocation.
fn count(input: &mut impl Read, max: usize) -> io::Result<usize> {
    let n = get(input)?;
    if n > max as u64 {
        return Err(bad("worker frame too long"));
    }
    Ok(n as usize)
}
fn flag(input: &mut impl Read) -> io::Result<bool> {
    match word::<1>(input)?[0] {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(bad("invalid worker flag")),
    }
}
fn text(out: &mut impl Write, bytes: &[u8]) -> io::Result<()> {
    if bytes.len() > MAX_TEXT {
        return Err(bad("worker text too long"));
    }
    put(out, bytes.len() as u64)?;
    out.write_all(bytes)
}
fn bytes(input: &mut impl Read) -> io::Result<Vec<u8>> {
    let mut b = vec![0; count(input, MAX_TEXT)?];
    input.read_exact(&mut b)?;
    Ok(b)
}
fn real(input: &mut impl Read) -> io::Result<f64> {
    let n = f64::from_bits(get(input)?);
    if n.is_finite() && n >= 0. {
        Ok(n)
    } else {
        Err(bad("invalid worker timing"))
    }
}

/// The taps a parent selected for one model's worker. Decided in the parent
/// so a decline shows per alias in `/props`. The worker configures exactly
/// these and nothing the process was started with.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Ask {
    pub observatory: bool,
    /// Shared watch-timestamp file created by the parent when `observatory` is on.
    pub observatory_watch: Option<PathBuf>,
    pub radar: bool,
    pub radar_layer: Option<u64>,
    pub probes: Option<PathBuf>,
    pub capture: Option<(PathBuf, Vec<String>)>,
}

impl Ask {
    /// What `plan` runs for a model whose probes are in `probes`.
    pub(crate) fn selected(plan: Option<&DirectPlan>, probes: Option<&Path>) -> io::Result<Self> {
        let o = options::get();
        let observatory = plan.is_some_and(|p| p.observe);
        let radar = plan.is_some_and(|p| p.radar_unit().is_some());
        let probes = if plan.is_some_and(|p| p.probe_unit().is_some()) {
            Some(probes.ok_or_else(|| bad("missing probe file"))?.to_path_buf())
        } else {
            None
        };
        Ok(Self {
            observatory,
            observatory_watch: observatory.then(crate::observatory::watch_path).flatten(),
            radar,
            radar_layer: o.radar_layer.filter(|_| radar),
            probes,
            capture: None,
        })
    }

    pub(crate) fn with_decode_capture(mut self) -> io::Result<Self> {
        let opts = options::get();
        if let Some(dir) = &opts.capture_dir {
            // Resolve relative to the parent. The writer owns any folder creation
            // and handles file errors without failing the generation load.
            self.capture = Some((std::path::absolute(dir)?, opts.capture_tensors.clone()));
        }
        Ok(self)
    }

    pub(crate) fn has_readers(&self) -> bool {
        self.observatory || self.radar || self.probes.is_some()
    }

    pub(crate) fn write(&self, out: &mut impl Write) -> io::Result<()> {
        // Keep ordinary open frames byte-for-byte compatible. Bit 1 marks
        // the trailing capture fields and is refused by older workers.
        let features = u8::from(self.observatory) | (u8::from(self.capture.is_some()) << 1);
        out.write_all(&[features, self.radar as u8])?;
        put(out, self.radar_layer.unwrap_or(u64::MAX))?;
        out.write_all(&[self.probes.is_some() as u8])?;
        if let Some(path) = &self.probes {
            text(out, path.as_os_str().as_bytes())?;
        }
        out.write_all(&[self.observatory_watch.is_some() as u8])?;
        if let Some(path) = &self.observatory_watch {
            text(out, path.as_os_str().as_bytes())?;
        }
        if let Some((dir, tensors)) = &self.capture {
            text(out, dir.as_os_str().as_bytes())?;
            text(out, tensors.join(",").as_bytes())?;
        }
        Ok(())
    }

    pub(crate) fn read(input: &mut impl Read) -> io::Result<Self> {
        let [features] = word::<1>(input)?;
        if features > 3 {
            return Err(bad("invalid worker tap features"));
        }
        let observatory = features & 1 != 0;
        let radar = flag(input)?;
        let layer = get(input)?;
        let probes = flag(input)?
            .then(|| bytes(input).map(|b| OsString::from_vec(b).into()))
            .transpose()?;
        let observatory_watch = flag(input)?
            .then(|| bytes(input).map(|b| OsString::from_vec(b).into()))
            .transpose()?;
        let capture = if features & 2 != 0 {
            let dir = OsString::from_vec(bytes(input)?).into();
            let names = String::from_utf8(bytes(input)?).map_err(|_| bad("invalid capture tensor names"))?;
            Some((dir, names.split(',').map(str::to_owned).collect()))
        } else {
            None
        };
        Ok(Self {
            observatory,
            observatory_watch,
            radar,
            radar_layer: (radar && layer != u64::MAX).then_some(layer),
            probes,
            capture,
        })
    }

    /// The worker's process options: these features and no other.
    pub(crate) fn configure(self) {
        crate::observatory::set_watch_path(self.observatory_watch);
        let (capture_dir, capture_tensors) = match self.capture {
            Some((dir, tensors)) => (Some(dir), tensors),
            None => (None, Vec::new()),
        };
        options::configure(options::Options {
            observatory: self.observatory,
            radar: self.radar,
            radar_layer: self.radar_layer,
            probes_file: self.probes,
            capture_dir,
            capture_tensors,
            ..Default::default()
        });
    }
}

const RECORD: u8 = 0;
const PROFILE: u8 = 1;

/// What this worker observed since the last call, each after `tag`: the newest profile block of its
/// card, and its completed observatory records.
pub(crate) fn write_observations(out: &mut impl Write, tag: u8) -> io::Result<()> {
    if let Some(block) = crate::live_report::forward_profile() {
        out.write_all(&[tag, PROFILE])?;
        text(out, block.as_bytes())?;
    }
    if options::get().observatory {
        for record in crate::observatory::forward() {
            write_record(out, tag, &record)?;
        }
    }
    Ok(())
}

pub(crate) fn write_record(out: &mut impl Write, tag: u8, record: &str) -> io::Result<()> {
    out.write_all(&[tag, RECORD])?;
    text(out, record.as_bytes())
}

/// One forwarded observation: a record is published in the parent's stream, a profile block
/// (empty: the request it was about is over) is returned.
// TODO(proof #1217): a block is empty or one JSON object, so the server's records that
// carry it stay valid.
pub(crate) fn read_observation(input: &mut impl Read) -> io::Result<Option<String>> {
    let [kind] = word(input)?;
    let frame = String::from_utf8(bytes(input)?).map_err(|_| bad("invalid observation"))?;
    match kind {
        PROFILE if frame.is_empty() || crate::json::parse_json(&frame).is_ok_and(|v| v.as_object().is_some()) => Ok(Some(frame)),
        RECORD if options::get().observatory => crate::observatory::publish(frame).map_err(bad).map(|()| None),
        RECORD => Err(bad("unrequested Direct observation")),
        _ => Err(bad("invalid Direct observation")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Radar,
    Probes,
    Steer,
}

/// Every frame the tap holds, each after the link's own tag for its kind.
/// `grouped`: a probe or steering frame may carry several rows (one committed block).
pub(crate) fn write_frames(
    out: &mut impl Write,
    tap: &InsightTap,
    grouped: bool,
    tag: impl Fn(Kind) -> u8,
) -> io::Result<()> {
    write_items(out, tap.drain(), grouped, tag)
}

/// The decode step a readout frame belongs to (`None`: not a step readout).
pub(crate) fn step_of(item: &Item) -> Option<u64> {
    match item {
        Item::Radar(r) => Some(r.step),
        Item::Probes(p) => Some(p.step),
        Item::Steer(s) if !s.prompt => Some(s.step),
        Item::Steer(_) => None,
    }
}

/// The decode step of a readout frame, the first reply token it covers and how many.
pub(crate) fn extent_of(item: &Item) -> Option<(u64, u64, u64)> {
    match item {
        Item::Radar(r) => Some((r.step, r.gen_from, r.gen_to.checked_sub(r.gen_from)?)),
        Item::Probes(p) => Some((p.step, p.gen_from, p.values.len() as u64)),
        Item::Steer(s) if !s.prompt => Some((s.step, s.gen_from, s.dot.len() as u64)),
        Item::Steer(_) => None,
    }
}

fn steer_mode_code(mode: &str) -> io::Result<u8> {
    match mode {
        "off" => Ok(0),
        "auto" => Ok(1),
        "manual" => Ok(2),
        _ => Err(bad("invalid Direct steering mode")),
    }
}

fn steer_mode_name(code: u8) -> io::Result<&'static str> {
    match code {
        0 => Ok("off"),
        1 => Ok("auto"),
        2 => Ok("manual"),
        _ => Err(bad("invalid Direct steering mode")),
    }
}

/// [`write_frames`] for frames a worker took from the tap itself.
pub(crate) fn write_items(
    out: &mut impl Write,
    items: impl IntoIterator<Item = Item>,
    grouped: bool,
    tag: impl Fn(Kind) -> u8,
) -> io::Result<()> {
    for item in items {
        match item {
            Item::Radar(r) => {
                out.write_all(&[tag(Kind::Radar)])?;
                for n in [
                    r.step,
                    r.gen_from,
                    r.gen_to,
                    r.chunk_tokens,
                    r.exp as u64,
                    (r.core_us as f64).to_bits(),
                ] {
                    put(out, n)?;
                }
                put(out, r.scores.len() as u64)?;
                for &score in &r.scores {
                    out.write_all(&score.to_le_bytes())?;
                }
            }
            Item::Probes(p) => {
                let Some(values) = p.values.first() else {
                    return Err(bad("missing Direct probe row"));
                };
                if (!grouped && p.values.len() != 1)
                    || p.values.len() > MAX_GROUP
                    || p.values.iter().any(|r| r.len() != values.len())
                {
                    return Err(bad("invalid Direct probe group"));
                }
                out.write_all(&[tag(Kind::Probes)])?;
                for n in [
                    p.step,
                    p.base,
                    p.gen_from,
                    (p.core_us as f64).to_bits(),
                    values.len() as u64,
                ] {
                    put(out, n)?;
                }
                if grouped {
                    put(out, p.values.len() as u64)?;
                }
                for &v in p.values.iter().flatten() {
                    out.write_all(&v.to_le_bytes())?;
                }
            }
            Item::Steer(s) => {
                if s.prompt || s.reading.is_some() {
                    return Err(bad("prompt steering frame must not cross step readout channel"));
                }
                let rows = s.dot.len();
                let Some(first_row) = s.dot.first() else {
                    return Err(bad("missing Direct steering row"));
                };
                let n_layers = first_row.len();
                if (!grouped && rows != 1)
                    || rows > MAX_STEER_ROWS
                    || n_layers == 0
                    || n_layers > fw::MAX_STEER_LAYERS as usize
                    || s.norm.len() != rows
                    || s.alpha.len() != rows
                    || !s.alpha_in.is_finite()
                    || !s.core_us.is_finite()
                    || s.core_us < 0.0
                    || s.applied.is_some_and(|a| !a.is_finite())
                    || s.alpha.iter().any(|a| !a.is_finite())
                {
                    return Err(bad("invalid Direct steering frame"));
                }
                let read_mask: Vec<u8> = first_row.iter().map(|v| u8::from(v.is_some())).collect();
                for (dr, nr) in s.dot.iter().zip(&s.norm) {
                    if dr.len() != n_layers || nr.len() != n_layers {
                        return Err(bad("inconsistent Direct steering layer count"));
                    }
                    for l in 0..n_layers {
                        let expected = read_mask[l] != 0;
                        match (expected, dr[l], nr[l]) {
                            (true, Some(d), Some(n)) if d.is_finite() && n.is_finite() => {}
                            (false, None, None) => {}
                            _ => return Err(bad("inconsistent Direct steering cell")),
                        }
                    }
                }
                let mode = steer_mode_code(s.mode)?;
                out.write_all(&[tag(Kind::Steer)])?;
                for n in [
                    s.step,
                    s.base,
                    s.gen_from,
                    (s.core_us as f64).to_bits(),
                    n_layers as u64,
                ] {
                    put(out, n)?;
                }
                if grouped {
                    put(out, rows as u64)?;
                }
                out.write_all(&read_mask)?;
                out.write_all(&s.alpha_in.to_le_bytes())?;
                match s.applied {
                    Some(a) => {
                        out.write_all(&[1])?;
                        out.write_all(&a.to_le_bytes())?;
                    }
                    None => out.write_all(&[0])?,
                }
                out.write_all(&[mode, u8::from(s.armed)])?;
                for n in [s.fired, s.fired_all, s.rows_all, s.saturated] {
                    out.write_all(&n.to_le_bytes())?;
                }
                for &a in &s.alpha {
                    out.write_all(&a.to_le_bytes())?;
                }
                for (dr, nr) in s.dot.iter().zip(&s.norm) {
                    for l in 0..n_layers {
                        if let (Some(d), Some(n)) = (dr[l], nr[l]) {
                            out.write_all(&d.to_le_bytes())?;
                            out.write_all(&n.to_le_bytes())?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// What the parent knows of the drain a frame must belong to.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Expect {
    /// The request's first reply token (`InsightTap::base`).
    pub base: u64,
    pub step: u64,
    /// Reply tokens committed before this drain.
    pub offset: u64,
    /// Rows this drain committed.
    pub rows: usize,
    pub grouped: bool,
}

// TODO(proof #1217): every frame belongs to this drain, starting
// at the committed output offset. Radar uses a supported chunk size.
// No rejected proposal owns a readout.
pub(crate) fn read_frame(input: &mut impl Read, kind: Kind, e: Expect) -> io::Result<Item> {
    let (base, step, rows) = (e.base, e.step, e.rows);
    let limit = if kind == Kind::Steer { MAX_STEER_ROWS } else { MAX_GROUP };
    if !(1..=limit).contains(&rows) || get(input)? != step {
        return Err(bad("worker readout step mismatch"));
    }
    let expected = base
        .checked_add(e.offset)
        .ok_or_else(|| bad("worker offset overflow"))?;
    let end = expected
        .checked_add(rows as u64)
        .ok_or_else(|| bad("worker extent overflow"))?;
    match kind {
        Kind::Radar => {
            let (gen_from, gen_to, chunk_tokens, exp) =
                (get(input)?, get(input)?, get(input)?, get(input)? as i32);
            let core_us = real(input)? as f32;
            let scores = (0..count(input, fw::MAX_CHUNKS as usize)?)
                .map(|_| Ok(i32::from_le_bytes(word(input)?)))
                .collect::<io::Result<Vec<_>>>()?;
            if gen_from != expected
                || gen_to != end
                || !CHUNK_SIZES.contains(&chunk_tokens)
                || scores.is_empty()
                || scores.contains(&i32::MIN)
                || !core_us.is_finite()
                || core_us == 0.
            {
                return Err(bad("invalid Direct radar frame"));
            }
            Ok(Item::Radar(RadarFrame {
                step,
                gen_from,
                gen_to,
                chunk_tokens,
                exp,
                scores,
                core_us,
            }))
        }
        Kind::Probes => {
            if get(input)? != base || get(input)? != expected {
                return Err(bad("Direct probe offset mismatch"));
            }
            let core_us = real(input)? as f32;
            let columns = count(input, fw::MAX_PROBES as usize)?;
            if e.grouped && count(input, MAX_GROUP)? != rows {
                return Err(bad("Direct probe count mismatch"));
            }
            let mut values = Vec::with_capacity(rows);
            for _ in 0..rows {
                let mut row = Vec::with_capacity(columns);
                for _ in 0..columns {
                    let v = f32::from_le_bytes(word(input)?);
                    if !v.is_finite() {
                        return Err(bad("nonfinite Direct probe value"));
                    }
                    row.push(v);
                }
                if row.is_empty() || !core_us.is_finite() || core_us == 0. {
                    return Err(bad("empty Direct probe row"));
                }
                values.push(row);
            }
            Ok(Item::Probes(ProbeFrame {
                step,
                base,
                gen_from: expected,
                values,
                core_us,
            }))
        }
        Kind::Steer => {
            if get(input)? != base || get(input)? != expected {
                return Err(bad("Direct steering offset mismatch"));
            }
            let core_us = real(input)? as f32;
            let n_layers = count(input, fw::MAX_STEER_LAYERS as usize)?;
            if n_layers == 0 {
                return Err(bad("empty Direct steering layer count"));
            }
            if e.grouped && count(input, MAX_STEER_ROWS)? != rows {
                return Err(bad("Direct steering row count mismatch"));
            }
            let mut read_mask = vec![0u8; n_layers];
            input.read_exact(&mut read_mask)?;
            if read_mask.iter().any(|&b| b > 1) {
                return Err(bad("invalid Direct steering read mask"));
            }
            let alpha_in = f32::from_le_bytes(word(input)?);
            if !alpha_in.is_finite() {
                return Err(bad("nonfinite Direct steering alpha_in"));
            }
            let applied = if flag(input)? {
                let a = f32::from_le_bytes(word(input)?);
                if !a.is_finite() {
                    return Err(bad("nonfinite Direct steering applied dose"));
                }
                Some(a)
            } else {
                None
            };
            let mode = steer_mode_name(word::<1>(input)?[0])?;
            let armed = flag(input)?;
            let fired = u32::from_le_bytes(word(input)?);
            let fired_all = u32::from_le_bytes(word(input)?);
            let rows_all = u32::from_le_bytes(word(input)?);
            let saturated = u32::from_le_bytes(word(input)?);
            let mut alpha = Vec::with_capacity(rows);
            for _ in 0..rows {
                let a = f32::from_le_bytes(word(input)?);
                if !a.is_finite() {
                    return Err(bad("nonfinite Direct steering alpha"));
                }
                alpha.push(a);
            }
            let mut dot = Vec::with_capacity(rows);
            let mut norm = Vec::with_capacity(rows);
            for _ in 0..rows {
                let mut dr = Vec::with_capacity(n_layers);
                let mut nr = Vec::with_capacity(n_layers);
                for &r in &read_mask {
                    if r != 0 {
                        let d = f32::from_le_bytes(word(input)?);
                        let n = f32::from_le_bytes(word(input)?);
                        if !d.is_finite() || !n.is_finite() {
                            return Err(bad("nonfinite Direct steering reading"));
                        }
                        dr.push(Some(d));
                        nr.push(Some(n));
                    } else {
                        dr.push(None);
                        nr.push(None);
                    }
                }
                dot.push(dr);
                norm.push(nr);
            }
            Ok(Item::Steer(SteerFrame {
                step,
                base,
                gen_from: expected,
                dot,
                norm,
                alpha_in,
                alpha,
                armed,
                fired,
                fired_all,
                rows_all,
                mode,
                saturated,
                core_us,
                applied,
                prompt: false,
                reading: None,
            }))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tap_with(items: Vec<Item>) -> InsightTap {
        let tap = InsightTap::new();
        for item in items {
            tap.push(item);
        }
        tap
    }
    fn probes(rows: usize) -> Item {
        Item::Probes(ProbeFrame {
            step: 3,
            base: 100,
            gen_from: 107,
            values: (0..rows).map(|r| vec![r as f32, -1.5]).collect(),
            core_us: 12.,
        })
    }
    fn radar() -> Item {
        Item::Radar(RadarFrame {
            step: 3,
            gen_from: 107,
            gen_to: 109,
            chunk_tokens: 256,
            exp: -4,
            scores: vec![7, -9, 11],
            core_us: 40.,
        })
    }
    fn expect(rows: usize, grouped: bool) -> Expect {
        Expect {
            base: 100,
            step: 3,
            offset: 7,
            rows,
            grouped,
        }
    }
    fn tag(kind: Kind) -> u8 {
        match kind {
            Kind::Radar => 6,
            Kind::Probes => 7,
            Kind::Steer => 8,
        }
    }

    fn steer(rows: usize) -> Item {
        Item::Steer(SteerFrame {
            step: 3,
            base: 100,
            gen_from: 107,
            dot: (0..rows).map(|r| vec![None, Some(r as f32 + 1.25), Some(0.0)]).collect(),
            norm: (0..rows).map(|r| vec![None, Some(20.0 + r as f32), Some(15.0)]).collect(),
            alpha_in: 0.25,
            alpha: (0..rows).map(|r| 0.5 + r as f32 * 0.25).collect(),
            armed: true,
            fired: 1,
            fired_all: 4,
            rows_all: 9,
            mode: "auto",
            saturated: 0,
            core_us: 0.0,
            applied: Some(1.0),
            prompt: false,
            reading: None,
        })
    }

    #[test]
    fn steering_accepts_a_full_draft_step_including_the_bonus_token() {
        for rows in [17, MAX_STEER_ROWS] {
            let mut wire = Vec::new();
            write_frames(&mut wire, &tap_with(vec![steer(rows)]), true, tag).unwrap();
            let mut input = &wire[1..];
            let Item::Steer(frame) = read_frame(&mut input, Kind::Steer, expect(rows, true)).unwrap() else {
                panic!("expected steering");
            };
            assert_eq!((frame.dot.len(), frame.norm.len(), frame.alpha.len()), (rows, rows, rows));
            assert!(input.is_empty());
            assert!(read_frame(&mut &wire[1..], Kind::Steer, expect(rows - 1, true)).is_err());
        }
        let mut wire = Vec::new();
        assert!(write_frames(&mut wire, &tap_with(vec![steer(MAX_STEER_ROWS + 1)]), true, tag).is_err());
    }

    #[test]
    fn frames_round_trip_and_belong_to_one_drain() {
        let mut wire = Vec::new();
        write_frames(&mut wire, &tap_with(vec![radar(), probes(2), steer(2)]), true, tag).unwrap();
        let mut input = &wire[..];
        assert_eq!(word::<1>(&mut input).unwrap(), [6]);
        match read_frame(&mut input, Kind::Radar, expect(2, true)).unwrap() {
            Item::Radar(r) => assert_eq!((r.scores, r.exp, r.gen_to), (vec![7, -9, 11], -4, 109)),
            _ => panic!("radar"),
        }
        assert_eq!(word::<1>(&mut input).unwrap(), [7]);
        match read_frame(&mut input, Kind::Probes, expect(2, true)).unwrap() {
            Item::Probes(p) => assert_eq!(p.values, vec![vec![0., -1.5], vec![1., -1.5]]),
            _ => panic!("probes"),
        }
        assert_eq!(word::<1>(&mut input).unwrap(), [8]);
        match read_frame(&mut input, Kind::Steer, expect(2, true)).unwrap() {
            Item::Steer(s) => {
                assert_eq!(s.dot, vec![vec![None, Some(1.25), Some(0.0)], vec![None, Some(2.25), Some(0.0)]]);
                assert_eq!(s.norm, vec![vec![None, Some(20.0), Some(15.0)], vec![None, Some(21.0), Some(15.0)]]);
                assert_eq!((s.alpha_in, s.alpha, s.applied, s.mode, s.armed), (0.25, vec![0.5, 0.75], Some(1.0), "auto", true));
                assert!(!s.prompt);
            }
            _ => panic!("steer"),
        }
        assert!(input.is_empty());
        // Another step, offset or row count is another drain's frame.
        for e in [
            Expect { step: 4, ..expect(2, true) },
            Expect { offset: 8, ..expect(2, true) },
            expect(1, true),
        ] {
            assert!(read_frame(&mut &wire[1..], Kind::Radar, e).is_err());
        }
        assert!(read_frame(&mut &wire[1..], Kind::Radar, expect(17, true)).is_err());
    }

    #[test]
    fn radar_frames_round_trip_wide_chunks_and_refuse_unsupported_sizes() {
        use io::ErrorKind::InvalidData;
        for (chunk_tokens, expected) in [
            (2048, Ok(2048)),
            (4096, Ok(4096)),
            (0, Err(InvalidData)),
            (16, Err(InvalidData)),
            (3072, Err(InvalidData)),
            (8192, Err(InvalidData)),
        ] {
            let Item::Radar(mut frame) = radar() else { unreachable!("expected radar fixture") };
            frame.chunk_tokens = chunk_tokens;
            let mut wire = Vec::new();
            write_frames(&mut wire, &tap_with(vec![Item::Radar(frame)]), true, tag).unwrap();
            let mut input = &wire[..];
            assert_eq!(word::<1>(&mut input).unwrap(), [6]);
            let received = read_frame(&mut input, Kind::Radar, expect(2, true))
                .map(|item| match item {
                    Item::Radar(frame) => frame.chunk_tokens,
                    _ => panic!("expected radar"),
                })
                .map_err(|err| err.kind());
            assert_eq!(received, expected, "chunk size {chunk_tokens}");
            assert!(input.is_empty());
        }
    }

    #[test]
    fn an_ungrouped_link_carries_single_rows_only() {
        let mut wire = Vec::new();
        assert!(write_frames(&mut wire, &tap_with(vec![probes(2)]), false, tag).is_err());
        wire.clear();
        write_frames(&mut wire, &tap_with(vec![probes(1)]), false, tag).unwrap();
        assert!(read_frame(&mut &wire[1..], Kind::Probes, expect(1, false)).is_ok());
        assert!(write_frames(&mut wire, &tap_with(vec![probes(17)]), true, tag).is_err());
    }

    #[test]
    fn the_selected_features_cross_unchanged() {
        for ask in [
            Ask::default(),
            Ask {
                observatory: true,
                observatory_watch: Some("/dev/shm/gaudium-obs-watch-42.bin".into()),
                radar: true,
                radar_layer: Some(39),
                probes: Some("/probes/a b.json".into()),
                capture: None,
            },
            Ask {
                radar: true,
                ..Default::default()
            },
            Ask {
                capture: Some(("captures/a b".into(), vec!["L0_out".into(), "L12_out".into()])),
                ..Default::default()
            },
        ] {
            let mut wire = Vec::new();
            ask.write(&mut wire).unwrap();
            let mut input = &wire[..];
            assert_eq!(Ask::read(&mut input).unwrap(), ask);
            assert!(input.is_empty());
        }
        // A layer without the radar is not an option of the worker.
        let mut wire = Vec::new();
        Ask {
            radar_layer: Some(3),
            ..Default::default()
        }
        .write(&mut wire)
        .unwrap();
        assert_eq!(Ask::read(&mut &wire[..]).unwrap(), Ask::default());
        assert!(Ask::read(&mut &[2u8, 0][..]).is_err());
    }
}
