//! Private, same-build Unix socket protocol. No listener or disk payloads.
//! No native layout, addresses or handles cross the process boundary.
use crate::engine::shared::gen_report::Qwen3GenReport as GenReport;
use crate::engine::{direct_row_list, direct_wait::Wait};
use crate::engine::insight::direct::link as shared;
use crate::engine::shared::park::ParkReport;
use crate::engine::shared::prefix_cache::PrefixStats;
use crate::nic::insight::{InsightTap, Item};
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

pub(in crate::engine) const OPEN: u8 = 1;
pub(in crate::engine) const READY: u8 = 2;
pub(in crate::engine) const GENERATE: u8 = 3;
pub(in crate::engine) const ROW: u8 = 4;
pub(in crate::engine) const TOKEN: u8 = 5;
pub(in crate::engine) const RADAR: u8 = 6;
pub(in crate::engine) const PROBES: u8 = 7;
pub(in crate::engine) const CANCEL: u8 = 8;
pub(in crate::engine) const CONTINUE: u8 = 9;
pub(in crate::engine) const DONE: u8 = 10;
pub(in crate::engine) const CLOSE: u8 = 11;
pub(in crate::engine) const CLOSED: u8 = 12;
pub(in crate::engine) const REJECTED: u8 = 13;
pub(in crate::engine) const ERROR: u8 = 14;
pub(in crate::engine) const PREFILL: u8 = 15;
pub(in crate::engine) const OPEN_QUEUED: u8 = 16;
pub(in crate::engine) const OBSERVATION: u8 = 20;
pub(in crate::engine) const SHORTLIST: u8 = 21;
pub(in crate::engine) const NEED_ROW: u8 = 22;
/// The card's list of a row's best scores ([`direct_row_list`]) in place of the row.
pub(in crate::engine) const LIST: u8 = 33;
const MAX_TEXT: usize = 16 * 1024;
pub(in crate::engine) const VOCAB: usize = 248_320;
pub(in crate::engine) fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
pub(in crate::engine) enum CompactReply {
    Token(i32),
    NeedRow(i32),
    Rejected(String),
}

pub(in crate::engine) struct Link {
    pub(in crate::engine) read: BufReader<crate::engine::direct_left::PeerSocket>,
    pub(in crate::engine) write: BufWriter<UnixStream>,
    /// Token ids of the served model, and values of a full row.
    pub(in crate::engine) vocab: usize,
    /// The card holds rows behind those tokens ([`Link::set_vocab`]).
    tail: bool,
    wait: Wait,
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
    pub(in crate::engine) fn new(socket: UnixStream) -> io::Result<Self> {
        socket.peer_addr()?;
        Ok(Self {
            read: BufReader::new(crate::engine::direct_left::PeerSocket::new(socket.try_clone()?)),
            write: BufWriter::new(socket),
            vocab: VOCAB,
            tail: false,
            wait: Wait::default(),
        })
    }
    /// Associates this parent-side link with its worker child so blocking reads fail immediately if
    /// the worker stops behind a fault signal or exits without closing the socket.
    pub(in crate::engine) fn watch_peer(&mut self, child: &crate::engine::direct_left::Launched) {
        self.read.get_mut().watch(child.peer());
    }
    /// Fails immediately if the watched worker has already faulted or exited.
    pub(in crate::engine) fn check_peer(&self) -> io::Result<()> {
        match self.read.get_ref().peer() {
            Some(peer) => peer.check(),
            None => Ok(()),
        }
    }
    /// Whether this side looks for the peer's next message before it sleeps for it ([`Wait`]).
    pub(in crate::engine) fn stay_awake(&mut self, on: bool) {
        self.wait = Wait::new(on);
    }
    /// Both ends of the link serve a model of `tokens` token ids, whose vocabulary matrices have
    /// `rows` rows on the card: an id or a row that crosses the link is of the tokens alone.
    // TODO(proof #1217): both ends take the vocabulary from one checkpoint, before a token
    // or a row crosses the link.
    pub(in crate::engine) fn set_vocab(&mut self, tokens: u64, rows: u64) -> io::Result<()> {
        let tokens = usize::try_from(tokens).ok().filter(|v| (1..=1 << 20).contains(v) && *v as u64 <= rows);
        self.vocab = tokens.ok_or_else(|| bad("invalid worker vocabulary"))?;
        self.tail = (self.vocab as u64) < rows;
        Ok(())
    }
    pub(in crate::engine) fn vocab(&self) -> usize {
        self.vocab
    }
    /// Whether the card holds rows behind the tokens: its sampler weighs them too, so the parent
    /// draws every sampled request of such a model from the tokens' scores.
    pub(in crate::engine) fn tail(&self) -> bool {
        self.tail
    }
    pub(in crate::engine) fn socket(&self) -> &UnixStream {
        self.read.get_ref()
    }
    pub(in crate::engine) fn shutdown(&self) {
        let _ = self.read.get_ref().shutdown(Shutdown::Both);
    }
    /// The next code of the worker `child`, which was `asked` to close or closes. Ends without one as soon as it
    /// has left or told an error, or after the longest wait.
    pub(in crate::engine) fn last_word(&mut self, child: &mut gaudium_base::process::Child, asked: std::time::Instant) -> io::Result<u8> {
        use crate::engine::direct_left::{closes, left_or_told};
        let fd = std::os::fd::AsRawFd::as_raw_fd(self.read.get_ref());
        while self.read.buffer().is_empty() && !crate::signals::wait_readable(fd, 20) {
            // (what it wrote before it left is still read)
            if left_or_told(child) && !crate::signals::wait_readable(fd, 0) || asked.elapsed() >= closes(asked) {
                return Err(io::ErrorKind::TimedOut.into());
            }
        }
        self.code()
    }
    pub(in crate::engine) fn flush(&mut self) -> io::Result<()> {
        self.write.flush()
    }
    pub(in crate::engine) fn tag(&mut self, code: u8) -> io::Result<()> {
        self.write.write_all(&[code])
    }
    pub(in crate::engine) fn respond(&mut self, code: u8) -> io::Result<()> {
        self.tag(code)?;
        self.flush()
    }
    pub(in crate::engine) fn send(&mut self, n: u64) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    pub(in crate::engine) fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    pub(in crate::engine) fn recv(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }
    pub(in crate::engine) fn send_prefix(&mut self, stats: Option<PrefixStats>) -> io::Result<()> {
        self.tag(stats.is_some() as u8)?;
        stats.iter().flat_map(PrefixStats::words).try_for_each(|v| self.send(v))
    }
    pub(in crate::engine) fn recv_prefix(&mut self) -> io::Result<Option<PrefixStats>> {
        if !self.flag()? {
            return Ok(None);
        }
        let mut words = [0; PrefixStats::WORDS];
        for v in &mut words {
            *v = self.recv()?;
        }
        Ok(Some(PrefixStats::of_words(words)))
    }
    /// What prefix parking did for a request (`None`: the load parks nothing).
    pub(in crate::engine) fn send_park(&mut self, park: Option<ParkReport>) -> io::Result<()> {
        self.tag(park.is_some() as u8)?;
        park.iter().flat_map(ParkReport::words).try_for_each(|v| self.send(v))
    }
    pub(in crate::engine) fn recv_park(&mut self) -> io::Result<Option<ParkReport>> {
        if !self.flag()? {
            return Ok(None);
        }
        let mut words = [0; 11];
        for v in &mut words {
            *v = self.recv()?;
        }
        Ok(Some(ParkReport::of_words(words)))
    }
    pub(in crate::engine) fn code(&mut self) -> io::Result<u8> {
        self.wait.socket(&self.read);
        let [code] = self.word()?;
        self.wait.over();
        Ok(code)
    }
    pub(in crate::engine) fn flag(&mut self) -> io::Result<bool> {
        match self.code()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("invalid worker flag")),
        }
    }
    #[cfg(test)]
    pub(in crate::engine) fn cancelled(&mut self) -> io::Result<bool> {
        match self.code()? {
            CONTINUE => Ok(false),
            CANCEL => Ok(true),
            _ => Err(bad("missing worker acknowledgement")),
        }
    }
    pub(in crate::engine) fn real(&mut self) -> io::Result<f64> {
        let n = f64::from_bits(self.recv()?);
        if n.is_finite() && n >= 0. {
            Ok(n)
        } else {
            Err(bad("invalid worker timing"))
        }
    }
    // TODO(proof #1217): Cap lengths before conversion or allocation.
    pub(in crate::engine) fn count(&mut self, max: usize) -> io::Result<usize> {
        let n = self.recv()?;
        if n > max as u64 {
            return Err(bad("worker frame too long"));
        }
        Ok(n as usize)
    }
    pub(in crate::engine) fn observations(&mut self) -> io::Result<()> {
        shared::write_observations(&mut self.write, OBSERVATION)
    }
    /// The profile block among the worker's observations.
    pub(in crate::engine) fn observation(&mut self) -> io::Result<Option<String>> {
        shared::read_observation(&mut self.read)
    }
    /// The taps the parent selected for this worker's model.
    pub(in crate::engine) fn ask(&mut self, ask: &shared::Ask) -> io::Result<()> {
        ask.write(&mut self.write)
    }
    pub(in crate::engine) fn recv_ask(&mut self) -> io::Result<shared::Ask> {
        shared::Ask::read(&mut self.read)
    }
    pub(in crate::engine) fn text(&mut self, bytes: &[u8]) -> io::Result<()> {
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
    pub(in crate::engine) fn path(&mut self, p: &Path) -> io::Result<()> {
        self.text(p.as_os_str().as_bytes())
    }
    pub(in crate::engine) fn recv_path(&mut self) -> io::Result<PathBuf> {
        Ok(OsString::from_vec(self.bytes()?).into())
    }
    pub(in crate::engine) fn error(&mut self, code: u8, why: &str) -> io::Result<()> {
        self.tag(code)?;
        self.text(why.as_bytes())?;
        self.flush()
    }
    pub(in crate::engine) fn reason(&mut self) -> io::Result<String> {
        String::from_utf8(self.bytes()?).map_err(|_| bad("invalid worker error"))
    }
    pub(in crate::engine) fn ids(&mut self, ids: &[i32]) -> io::Result<()> {
        self.send(ids.len() as u64)?;
        for &id in ids {
            self.write.write_all(&id.to_le_bytes())?;
        }
        Ok(())
    }
    // The sizes are fixed by the agreed DSpine shape, never by the sender.
    pub(in crate::engine) fn words(&mut self, words: &[u32]) -> io::Result<()> {
        for value in words {
            self.write.write_all(&value.to_le_bytes())?;
        }
        Ok(())
    }
    pub(in crate::engine) fn recv_words(&mut self, len: usize) -> io::Result<Vec<u32>> {
        (0..len).map(|_| Ok(u32::from_le_bytes(self.word()?))).collect()
    }
    pub(in crate::engine) fn recv_ids(&mut self, max: usize) -> io::Result<Vec<i32>> {
        (0..self.count(max)?)
            .map(|_| Ok(i32::from_le_bytes(self.word()?)))
            .collect()
    }
    pub(in crate::engine) fn id(&mut self) -> io::Result<i32> {
        let id = self.recv()?;
        if id >= self.vocab as u64 {
            return Err(bad("worker token outside vocabulary"));
        }
        Ok(id as i32)
    }
    pub(in crate::engine) fn row(&mut self, predicted: i32, row: &[u16]) -> io::Result<()> {
        if row.len() != self.vocab {
            return Err(bad("short Direct sampling row"));
        }
        self.tag(ROW)?;
        self.send(predicted as u64)?;
        self.write.write_all(crate::logit_row::as_bytes(row))?;
        self.flush()
    }
    // TODO(proof #1217): a request for the still-live logits
    // must resolve before any other prediction or progress message.
    pub(in crate::engine) fn response(&mut self, pending: Option<i32>) -> io::Result<u8> {
        let tag = self.code()?;
        if pending.is_some() && !matches!(tag, OBSERVATION | ROW | REJECTED | ERROR) {
            return Err(bad("missing full Direct row after shortlist fallback"));
        }
        Ok(tag)
    }

    /// The greedy prediction of a full row, which is counted in `report`.
    pub(in crate::engine) fn row_prediction(
        &mut self,
        pending: &mut Option<i32>,
        report: &mut GenReport,
    ) -> io::Result<i32> {
        let id = self.id()?;
        report.full_rows += 1;
        if pending.take().is_some_and(|expected| expected != id) {
            return Err(bad("Direct fallback row changed the greedy prediction"));
        }
        Ok(id)
    }


    pub(in crate::engine) fn recv_row(&mut self) -> io::Result<Vec<u16>> {
        let row = crate::logit_row::read(&mut self.read, self.vocab)?;
        if !crate::logit_row::finite(&row) {
            return Err(bad("nonfinite Direct logits row"));
        }
        Ok(row)
    }
    pub(in crate::engine) fn list(&mut self, predicted: i32, list: &[u8]) -> io::Result<()> {
        if list.len() as u64 != direct_row_list::LIST_BYTES {
            return Err(bad("short Direct row list"));
        }
        self.tag(LIST)?;
        self.send(predicted as u64)?;
        self.write.write_all(list)?;
        self.flush()
    }
    pub(in crate::engine) fn recv_list(&mut self) -> io::Result<[u8; direct_row_list::LIST_BYTES as usize]> {
        self.word()
    }
    pub(in crate::engine) fn send_frames(&mut self, tap: &InsightTap, grouped: bool) -> io::Result<()> {
        shared::write_frames(&mut self.write, tap, grouped, |kind| match kind {
            shared::Kind::Radar => RADAR,
            shared::Kind::Probes => PROBES,
        })
    }
    pub(in crate::engine) fn receive(
        &mut self,
        code: u8,
        base: u64,
        step: u64,
        offset: u64,
        rows: usize,
        grouped: bool,
    ) -> io::Result<Item> {
        let kind = match code {
            RADAR => shared::Kind::Radar,
            PROBES => shared::Kind::Probes,
            _ => return Err(bad("unknown Direct readout")),
        };
        let expect = shared::Expect {
            base,
            step,
            offset,
            rows,
            grouped,
        };
        shared::read_frame(&mut self.read, kind, expect)
    }
    pub(in crate::engine) fn pixels(&mut self, row: &[u16]) -> io::Result<()> {
        let mut data = [0u8; 8192];
        for block in row.chunks(4096) {
            for (bytes, x) in data.chunks_exact_mut(2).zip(block) {
                bytes.copy_from_slice(&x.to_le_bytes())
            }
            self.write.write_all(&data[..block.len() * 2])?;
        }
        Ok(())
    }
    pub(in crate::engine) fn recv_pixels(&mut self, n: usize) -> io::Result<Vec<u16>> {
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
