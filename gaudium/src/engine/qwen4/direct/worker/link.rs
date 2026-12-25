//! Private, same-build Unix socket protocol. No listener or disk payloads.
//! No native layout, addresses or handles cross the process boundary.
use crate::engine::{direct_row_list, direct_wait::Wait};
use crate::engine::insight::direct::link as shared;
use crate::engine::qwen3::{park_tier::ParkReport, prefix_cache::PrefixStats};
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
pub(super) const SHORTLIST: u8 = 21;
pub(super) const NEED_ROW: u8 = 22;
/// The card's list of a row's best scores ([`direct_row_list`]) in place of the row.
pub(super) const LIST: u8 = 33;
const MAX_TEXT: usize = 16 * 1024;
pub(super) const VOCAB: usize = 248_320;
pub(super) fn bad(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why)
}
pub(super) enum CompactReply {
    Token(i32),
    NeedRow(i32),
    Rejected(String),
}

pub(super) struct Link {
    read: BufReader<UnixStream>,
    write: BufWriter<UnixStream>,
    /// Token ids of the served model, and values of a full row.
    vocab: usize,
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
    pub(super) fn new(socket: UnixStream) -> io::Result<Self> {
        socket.peer_addr()?;
        Ok(Self {
            read: BufReader::new(socket.try_clone()?),
            write: BufWriter::new(socket),
            vocab: VOCAB,
            wait: Wait::default(),
        })
    }
    /// Whether this side looks for the peer's next message before it sleeps for it ([`Wait`]).
    pub(super) fn stay_awake(&mut self, on: bool) {
        self.wait = Wait::new(on);
    }
    /// Both ends of the link serve a model of `vocab` token ids.
    // TODO(rusty-bends-overhaul): both ends take the vocabulary from one checkpoint, before a token
    // or a row crosses the link.
    pub(super) fn set_vocab(&mut self, vocab: u64) -> io::Result<()> {
        self.vocab = usize::try_from(vocab).ok().filter(|v| (1..=1 << 20).contains(v)).ok_or_else(|| bad("invalid worker vocabulary"))?;
        Ok(())
    }
    pub(super) fn vocab(&self) -> usize {
        self.vocab
    }
    pub(super) fn socket(&self) -> &UnixStream {
        self.read.get_ref()
    }
    pub(super) fn shutdown(&self) {
        let _ = self.read.get_ref().shutdown(Shutdown::Both);
    }
    /// The next code of the worker `child`, which was `asked` to close or closes. Ends without one as soon as it
    /// has left or told an error, or after the longest wait.
    pub(super) fn last_word(&mut self, child: &mut std::process::Child, asked: std::time::Instant) -> io::Result<u8> {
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
    pub(super) fn send_prefix(&mut self, stats: Option<PrefixStats>) -> io::Result<()> {
        self.tag(stats.is_some() as u8)?;
        stats.iter().flat_map(PrefixStats::words).try_for_each(|v| self.send(v))
    }
    pub(super) fn recv_prefix(&mut self) -> io::Result<Option<PrefixStats>> {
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
    pub(super) fn send_park(&mut self, park: Option<ParkReport>) -> io::Result<()> {
        self.tag(park.is_some() as u8)?;
        park.iter().flat_map(ParkReport::words).try_for_each(|v| self.send(v))
    }
    pub(super) fn recv_park(&mut self) -> io::Result<Option<ParkReport>> {
        if !self.flag()? {
            return Ok(None);
        }
        let mut words = [0; 11];
        for v in &mut words {
            *v = self.recv()?;
        }
        Ok(Some(ParkReport::of_words(words)))
    }
    pub(super) fn code(&mut self) -> io::Result<u8> {
        self.wait.socket(&self.read);
        let [code] = self.word()?;
        self.wait.over();
        Ok(code)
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
    pub(super) fn cancelled_or_dose(
        &mut self,
        dose: &std::sync::atomic::AtomicU32,
        live_override: &std::sync::atomic::AtomicBool,
    ) -> io::Result<bool> {
        match self.code()? {
            CONTINUE => Ok(false),
            CANCEL => Ok(true),
            super::dspine::GO_DOSE => {
                let bits = u32::try_from(self.recv()?).map_err(|_| bad("invalid steer dose"))?;
                dose.store(bits, std::sync::atomic::Ordering::Release);
                live_override.store(true, std::sync::atomic::Ordering::Release);
                Ok(false)
            }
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
        shared::write_observations(&mut self.write, OBSERVATION)
    }
    /// The profile block among the worker's observations.
    pub(super) fn observation(&mut self) -> io::Result<Option<String>> {
        shared::read_observation(&mut self.read)
    }
    /// The taps the parent selected for this worker's model.
    pub(super) fn ask(&mut self, ask: &shared::Ask) -> io::Result<()> {
        ask.write(&mut self.write)
    }
    pub(super) fn recv_ask(&mut self) -> io::Result<shared::Ask> {
        shared::Ask::read(&mut self.read)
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
        if id >= self.vocab as u64 {
            return Err(bad("worker token outside vocabulary"));
        }
        Ok(id as i32)
    }
    pub(super) fn row(&mut self, predicted: i32, row: &[u16]) -> io::Result<()> {
        if row.len() != self.vocab {
            return Err(bad("short Direct sampling row"));
        }
        self.tag(ROW)?;
        self.send(predicted as u64)?;
        self.write.write_all(crate::logit_row::as_bytes(row))?;
        self.flush()
    }
    // TODO(rusty-bends-overhaul): a request for the still-live logits
    // must resolve before any other prediction or progress message.
    pub(super) fn response(&mut self, pending: Option<i32>) -> io::Result<u8> {
        let tag = self.code()?;
        if pending.is_some() && !matches!(tag, OBSERVATION | ROW | REJECTED | ERROR) {
            return Err(bad("missing full Direct row after shortlist fallback"));
        }
        Ok(tag)
    }

    /// The greedy prediction of a full row, which is counted in `report`.
    pub(super) fn row_prediction(
        &mut self,
        pending: &mut Option<i32>,
        report: &mut super::GenReport,
    ) -> io::Result<i32> {
        let id = self.id()?;
        report.full_rows += 1;
        if pending.take().is_some_and(|expected| expected != id) {
            return Err(bad("Direct fallback row changed the greedy prediction"));
        }
        Ok(id)
    }

    pub(super) fn compact_reply(
        &mut self,
        p: &super::GenParams,
        prompt_len: usize,
        index: usize,
        report: &mut super::GenReport,
        picker: &mut super::Picker,
    ) -> io::Result<CompactReply> {
        use super::super::shortlist::{pick_adjusted, pick_from_shortlist, Proof, ShortlistOutcome};
        let vocab = self.vocab;
        let greedy = self.id()?;
        let row = self.recv_shortlist()?;
        let pos = prompt_len.checked_add(index).and_then(|x| x.checked_sub(1))
            .ok_or_else(|| bad("invalid Direct shortlist position"))?;
        let outcome = if p.host_picked() {
            // the request's own picker: penalties, bias and grammar, committed only on a proof
            let input = u32::try_from(pos).map_err(|_| bad("invalid Direct shortlist position"))?;
            let mut nonfinite = false;
            let proven = picker.pick_proven(p, |counts, gate| {
                Ok(match pick_adjusted(p, vocab, &row, counts, gate, input + 1, input)? {
                    Proof::Token(id) => Some(id),
                    Proof::NeedRow => None,
                    Proof::NonFinite => {
                        nonfinite = true;
                        None
                    }
                })
            });
            match proven {
                _ if nonfinite => Ok(ShortlistOutcome::NonFinite),
                Ok(Some(id)) => {
                    let id = super::record_pick(p, vocab as u64, index, id, None, &mut report.forks, false);
                    report.shortlist_rows += 1;
                    self.tag(TOKEN)?;
                    self.send(id as u64)?;
                    self.flush()?;
                    return Ok(CompactReply::Token(id));
                }
                Ok(None) => Ok(ShortlistOutcome::Fallback(super::super::shortlist::FallbackReason::UnsupportedParams)),
                Err(reason) => Err(reason),
            }
        } else {
            pick_from_shortlist(p, vocab, &row, pos as u64)
        };
        match outcome {
            Ok(ShortlistOutcome::Exact(draw)) => {
                let id = super::record_pick(p, vocab as u64, index, draw.token as i32,
                                            None, &mut report.forks, false);
                report.shortlist_rows += 1;
                self.tag(TOKEN)?;
                self.send(id as u64)?;
                self.flush()?;
                Ok(CompactReply::Token(id))
            }
            Ok(ShortlistOutcome::Fallback(_)) => {
                self.respond(NEED_ROW)?;
                Ok(CompactReply::NeedRow(greedy))
            }
            Ok(ShortlistOutcome::NonFinite) => Err(bad("nonfinite Direct shortlist")),
            Err(reason) => {
                self.respond(REJECTED)?;
                Ok(CompactReply::Rejected(reason))
            }
        }
    }

    pub(super) fn recv_row(&mut self) -> io::Result<Vec<u16>> {
        let row = crate::logit_row::read(&mut self.read, self.vocab)?;
        if !crate::logit_row::finite(&row) {
            return Err(bad("nonfinite Direct logits row"));
        }
        Ok(row)
    }
    pub(super) fn shortlist(
        &mut self,
        predicted: i32,
        row: &super::super::shortlist::ShortlistRow,
    ) -> io::Result<()> {
        self.tag(SHORTLIST)?;
        self.send(predicted as u64)?;
        row.write_wire(&mut self.write)?;
        self.flush()
    }
    pub(super) fn list(&mut self, predicted: i32, list: &[u8]) -> io::Result<()> {
        if list.len() as u64 != direct_row_list::LIST_BYTES {
            return Err(bad("short Direct row list"));
        }
        self.tag(LIST)?;
        self.send(predicted as u64)?;
        self.write.write_all(list)?;
        self.flush()
    }
    pub(super) fn recv_list(&mut self) -> io::Result<[u8; direct_row_list::LIST_BYTES as usize]> {
        self.word()
    }
    pub(super) fn recv_shortlist(
        &mut self,
    ) -> io::Result<super::super::shortlist::ShortlistRow> {
        super::super::shortlist::ShortlistRow::read_wire(&mut self.read, self.vocab)
    }
    pub(super) fn send_frames(&mut self, tap: &InsightTap, grouped: bool) -> io::Result<()> {
        shared::write_frames(&mut self.write, tap, grouped, |kind| match kind {
            shared::Kind::Radar => RADAR,
            shared::Kind::Probes => PROBES,
        })
    }
    pub(super) fn receive(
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


#[cfg(test)]
mod shortlist_protocol {
    use super::*;
    use crate::engine::qwen4::direct::shortlist::{extract_shortlist_cpu, SHORTLIST_CH};
    fn pair() -> (Link, Link) {
        let (a, b) = UnixStream::pair().unwrap();
        (Link::new(a).unwrap(), Link::new(b).unwrap())
    }

    #[test]
    fn a_pending_row_excludes_another_result_or_prefill() {
        for tag in [SHORTLIST, TOKEN, PREFILL, DONE, RADAR, PROBES] {
            let (mut parent, mut worker) = pair();
            worker.respond(tag).unwrap();
            assert!(parent.response(Some(12)).is_err());
        }
        for tag in [ROW, OBSERVATION, ERROR, REJECTED] {
            let (mut parent, mut worker) = pair();
            worker.respond(tag).unwrap();
            assert_eq!(parent.response(Some(12)).unwrap(), tag);
        }
        let (mut parent, mut worker) = pair();
        worker.send(8).unwrap();
        worker.flush().unwrap();
        assert!(parent.row_prediction(&mut Some(9), &mut Default::default()).is_err());
    }

    #[test]
    fn corrupt_nonfinite_rows_fail_before_sampling() {
        let mut logits = vec![0x3f80; VOCAB];
        logits[VOCAB - 1] = 0x7fc0;
        let (mut parent, mut worker) = pair();
        let short = extract_shortlist_cpu(&logits, SHORTLIST_CH);
        worker.shortlist(0, &short).unwrap();
        assert_eq!(parent.code().unwrap(), SHORTLIST);
        let p = crate::engine::GenParams { temperature: 0.7, top_k: 32, ..Default::default() };
        let mut picker = crate::engine::qwen4::pick::Picker::begin(&p, 1);
        assert!(parent.compact_reply(&p, 1, 0, &mut Default::default(), &mut picker).is_err());
        let (mut parent, mut worker) = pair();
        let sender = std::thread::spawn(move || worker.row(0, &logits));
        assert_eq!(parent.code().unwrap(), ROW);
        assert_eq!(parent.id().unwrap(), 0);
        assert!(parent.recv_row().is_err());
        sender.join().unwrap().unwrap();
    }
}
