//! Private, same-build Unix socket protocol. No listener or disk payloads.
//! No native layout, addresses or handles cross the process boundary.
use crate::nic::{
    insight::{InsightTap, Item, ProbeFrame, RadarFrame},
    layout as fw,
};
use std::{
    ffi::OsString,
    io::{self, BufReader, BufWriter, Read, Write},
    net::Shutdown,
    os::unix::{
        ffi::{OsStrExt, OsStringExt},
        net::UnixStream,
    },
    path::{Path, PathBuf},
};

pub(super) const OPEN: u8 = 1;
pub(super) const READY: u8 = 2;
pub(super) const GENERATE: u8 = 3;
pub(super) const ROW: u8 = 4;
pub(super) const TOKEN: u8 = 5;
pub(super) const RADAR: u8 = 6;
pub(super) const PROBES: u8 = 7;
pub(super) const CANCEL: u8 = 8;
pub(super) const CONTINUE: u8 = 9;
pub(super) const DONE: u8 = 10;
pub(super) const CLOSE: u8 = 11;
pub(super) const CLOSED: u8 = 12;
pub(super) const REJECTED: u8 = 13;
pub(super) const ERROR: u8 = 14;
pub(super) const PREFILL: u8 = 15;
pub(super) const OPEN_QUEUED: u8 = 16;
pub(super) const OBSERVATION: u8 = 20;
const MAX_TEXT: usize = 16 * 1024;
pub(super) const VOCAB: usize = 248_320;
pub(super) fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
pub(super) struct Link {
    read: BufReader<UnixStream>,
    write: BufWriter<UnixStream>,
}

impl crate::engine::direct_owner::OwnerLink for Link {
    fn put_flag(&mut self, on: bool) -> io::Result<()> {
        self.tag(on as u8)
    }
    fn put_path(&mut self, p: &Path) -> io::Result<()> {
        self.path(p)
    }
    fn get_flag(&mut self) -> io::Result<bool> {
        self.flag()
    }
    fn get_path(&mut self) -> io::Result<PathBuf> {
        self.recv_path()
    }
}

impl Link {
    pub(super) fn new(socket: UnixStream) -> io::Result<Self> {
        socket.peer_addr()?;
        Ok(Self {
            read: BufReader::new(socket.try_clone()?),
            write: BufWriter::new(socket),
        })
    }
    pub(super) fn shutdown(&self) {
        let _ = self.read.get_ref().shutdown(Shutdown::Both);
    }
    pub(super) fn flush(&mut self) -> io::Result<()> {
        self.write.flush()
    }
    pub(super) fn tag(&mut self, code: u8) -> io::Result<()> {
        self.write.write_all(&[code])
    }
    pub(super) fn respond(&mut self, code: u8) -> io::Result<()> {
        self.tag(code)?;
        self.flush()
    }
    pub(super) fn send(&mut self, n: u64) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    pub(super) fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    pub(super) fn recv(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }
    pub(super) fn code(&mut self) -> io::Result<u8> {
        Ok(self.word::<1>()?[0])
    }
    pub(super) fn flag(&mut self) -> io::Result<bool> {
        match self.code()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("invalid worker flag")),
        }
    }
    pub(super) fn cancelled(&mut self) -> io::Result<bool> {
        match self.code()? {
            CONTINUE => Ok(false),
            CANCEL => Ok(true),
            _ => Err(bad("missing worker acknowledgement")),
        }
    }
    pub(super) fn real(&mut self) -> io::Result<f64> {
        let n = f64::from_bits(self.recv()?);
        if n.is_finite() && n >= 0. {
            Ok(n)
        } else {
            Err(bad("invalid worker timing"))
        }
    }
    // TODO(rusty-bends-overhaul): Cap lengths before conversion or allocation.
    pub(super) fn count(&mut self, max: usize) -> io::Result<usize> {
        let n = self.recv()?;
        if n > max as u64 {
            return Err(bad("worker frame too long"));
        }
        Ok(n as usize)
    }
    pub(super) fn observations(&mut self) -> io::Result<()> {
        if crate::nic::options::get().observatory {
            for record in crate::observatory::forward() {
                self.tag(OBSERVATION)?;
                self.text(record.as_bytes())?;
            }
        }
        Ok(())
    }
    pub(super) fn observation(&mut self) -> io::Result<()> {
        if !crate::nic::options::get().observatory {
            return Err(bad("unrequested Direct observation"));
        }
        let frame = String::from_utf8(self.bytes()?).map_err(|_| bad("invalid observation"))?;
        crate::observatory::publish(frame).map_err(bad)
    }
    pub(super) fn text(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() > MAX_TEXT {
            return Err(bad("worker text too long"));
        }
        self.send(bytes.len() as u64)?;
        self.write.write_all(bytes)
    }
    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let mut b = vec![0; self.count(MAX_TEXT)?];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    pub(super) fn path(&mut self, p: &Path) -> io::Result<()> {
        self.text(p.as_os_str().as_bytes())
    }
    pub(super) fn recv_path(&mut self) -> io::Result<PathBuf> {
        Ok(OsString::from_vec(self.bytes()?).into())
    }
    pub(super) fn error(&mut self, code: u8, why: &str) -> io::Result<()> {
        self.tag(code)?;
        self.text(why.as_bytes())?;
        self.flush()
    }
    pub(super) fn reason(&mut self) -> io::Result<String> {
        String::from_utf8(self.bytes()?).map_err(|_| bad("invalid worker error"))
    }
    pub(super) fn ids(&mut self, ids: &[i32]) -> io::Result<()> {
        self.send(ids.len() as u64)?;
        for &id in ids {
            self.write.write_all(&id.to_le_bytes())?;
        }
        Ok(())
    }
    // The sizes are fixed by the agreed DSpine shape, never by the sender.
    pub(super) fn words(&mut self, words: &[u32]) -> io::Result<()> {
        for value in words {
            self.write.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }
    pub(super) fn recv_words(&mut self, len: usize) -> io::Result<Vec<u32>> {
        (0..len).map(|_| Ok(u32::from_le_bytes(self.word()?))).collect()
    }
    pub(super) fn recv_ids(&mut self, max: usize) -> io::Result<Vec<i32>> {
        (0..self.count(max)?)
            .map(|_| Ok(i32::from_le_bytes(self.word()?)))
            .collect()
    }
    pub(super) fn id(&mut self) -> io::Result<i32> {
        let id = self.recv()?;
        if id >= VOCAB as u64 {
            return Err(bad("worker token outside vocabulary"));
        }
        Ok(id as i32)
    }
    pub(super) fn row(&mut self, predicted: i32, row: &[u16]) -> io::Result<()> {
        if row.len() != VOCAB {
            return Err(bad("short Direct sampling row"));
        }
        self.tag(ROW)?;
        self.send(predicted as u64)?;
        let bytes: Vec<u8> = row.iter().copied().flat_map(u16::to_le_bytes).collect();
        self.write.write_all(&bytes)?;
        self.flush()
    }
    pub(super) fn recv_row(&mut self) -> io::Result<Vec<u16>> {
        let mut bytes = vec![0; VOCAB * 2];
        self.read.read_exact(&mut bytes)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect())
    }
    pub(super) fn frames(&mut self, tap: &InsightTap) -> io::Result<()> {
        self.send_frames(tap, false)
    }
    pub(super) fn send_frames(&mut self, tap: &InsightTap, grouped: bool) -> io::Result<()> {
        for item in tap.drain() {
            match item {
                Item::Radar(r) => {
                    self.tag(RADAR)?;
                    for n in [
                        r.step,
                        r.gen_from,
                        r.gen_to,
                        r.chunk_tokens,
                        r.exp as u64,
                        (r.core_us as f64).to_bits(),
                    ] {
                        self.send(n)?;
                    }
                    self.ids(&r.scores)?;
                }
                Item::Probes(p) => {
                    let Some(values) = p.values.first() else {
                        return Err(bad("missing Direct probe row"));
                    };
                    if (!grouped && p.values.len() != 1)
                        || p.values.len() > 16
                        || p.values.iter().any(|r| r.len() != values.len())
                    {
                        return Err(bad("invalid Direct probe group"));
                    }
                    self.tag(PROBES)?;
                    for n in [
                        p.step,
                        p.base,
                        p.gen_from,
                        (p.core_us as f64).to_bits(),
                        values.len() as u64,
                    ] {
                        self.send(n)?;
                    }
                    if grouped {
                        self.send(p.values.len() as u64)?;
                    }
                    for &v in p.values.iter().flatten() {
                        self.write.write_all(&v.to_le_bytes())?;
                    }
                }
                Item::Steer(_) => return Err(bad("unexpected Direct steering")),
            }
        }
        Ok(())
    }
    pub(super) fn recv_frame(&mut self, code: u8, base: u64, pos: usize) -> io::Result<Item> {
        let step = pos
            .checked_sub(1)
            .ok_or_else(|| bad("readout before first token"))? as u64;
        self.receive(code, base, step, step, 1, false)
    }
    // TODO(rusty-bends-overhaul): every frame belongs to this drain, starting
    // at the committed output offset. No rejected proposal owns a readout.
    pub(super) fn receive(
        &mut self,
        code: u8,
        base: u64,
        step: u64,
        offset: u64,
        rows: usize,
        grouped: bool,
    ) -> io::Result<Item> {
        if !(1..=16).contains(&rows) || self.recv()? != step {
            return Err(bad("worker readout step mismatch"));
        }
        let expected = base
            .checked_add(offset)
            .ok_or_else(|| bad("worker offset overflow"))?;
        let end = expected
            .checked_add(rows as u64)
            .ok_or_else(|| bad("worker extent overflow"))?;
        match code {
            RADAR => {
                let (gen_from, gen_to, chunk_tokens, exp) = (
                    self.recv()?,
                    self.recv()?,
                    self.recv()?,
                    self.recv()? as i32,
                );
                let core_us = self.real()? as f32;
                let scores = self.recv_ids(fw::MAX_CHUNKS as usize)?;
                if gen_from != expected
                    || gen_to != end
                    || !matches!(chunk_tokens, 32 | 64 | 128 | 256 | 512 | 1024)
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
            PROBES => {
                if self.recv()? != base || self.recv()? != expected {
                    return Err(bad("Direct probe offset mismatch"));
                }
                let core_us = self.real()? as f32;
                let columns = self.count(fw::MAX_PROBES as usize)?;
                if grouped && self.count(16)? != rows {
                    return Err(bad("Direct probe count mismatch"));
                }
                let mut values = Vec::with_capacity(rows);
                for _ in 0..rows {
                    let mut row = Vec::with_capacity(columns);
                    for _ in 0..columns {
                        let v = f32::from_le_bytes(self.word()?);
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
            _ => Err(bad("unknown Direct readout")),
        }
    }
    pub(super) fn pixels(&mut self, row: &[u16]) -> io::Result<()> {
        let mut data = [0u8; 8192];
        for block in row.chunks(4096) {
            for (bytes, x) in data.chunks_exact_mut(2).zip(block) {
                bytes.copy_from_slice(&x.to_le_bytes())
            }
            self.write.write_all(&data[..block.len() * 2])?;
        }
        Ok(())
    }
    pub(super) fn recv_pixels(&mut self, n: usize) -> io::Result<Vec<u16>> {
        let mut data = [0u8; 8192];
        let mut pixels = vec![0u16; n];
        for block in pixels.chunks_mut(4096) {
            self.read.read_exact(&mut data[..block.len() * 2])?;
            for (bytes, x) in data.chunks_exact(2).zip(block) {
                *x = u16::from_le_bytes([bytes[0], bytes[1]])
            }
        }
        Ok(pixels)
    }
}
