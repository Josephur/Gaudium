//! Shared transport for Direct workers. Model extensions follow the common
//! frame and are decoded by the owner that negotiated them.
use super::direct_wait::Wait;
use super::qwen3::{park_tier::ParkReport, prefix_cache::PrefixStats};
use super::{direct_owner, GenParams, GenReport};
use std::{
    io::{self, BufRead, BufReader, BufWriter, Read, Write},
    os::unix::net::UnixStream,
    path::{Path, PathBuf},
};

pub(super) fn bad(why: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, why.into())
}

/// The drafter of a load with its draft widths, and the format asked for its matrices.
type Drafter = (super::qwen3::spec::SpecConfig, Option<bool>, Option<PathBuf>);

pub(super) struct Link {
    pub(super) read: BufReader<super::direct_left::PeerSocket>,
    pub(super) write: BufWriter<UnixStream>,
    pub(super) wait: Wait,
}

impl Link {
    pub(super) fn new(socket: UnixStream) -> io::Result<Self> {
        Ok(Self {
            read: BufReader::new(super::direct_left::PeerSocket::new(socket.try_clone()?)),
            write: BufWriter::new(socket),
            wait: Wait::default(),
        })
    }
    /// Associates this parent-side link with its worker child so blocking reads fail immediately if
    /// the worker stops behind a fault signal or exits without closing the socket.
    pub(super) fn watch_peer(&mut self, child: &super::direct_left::Launched) {
        self.read.get_mut().watch(child.peer());
    }
    /// Fails immediately if the watched worker has already faulted or exited.
    pub(super) fn check_peer(&self) -> io::Result<()> {
        match self.read.get_ref().peer() {
            Some(peer) => peer.check(),
            None => Ok(()),
        }
    }
    /// Whether this side looks for the peer's next message before it sleeps for it ([`Wait`]).
    pub(super) fn stay_awake(&mut self, on: bool) {
        self.wait = Wait::new(on);
    }
    /// Whether the peer has sent something that is not read yet, or has gone.
    // TODO(rusty-bends-overhaul): no byte is lost, and the socket blocks again afterwards.
    pub(super) fn waiting(&mut self) -> bool {
        if !self.read.buffer().is_empty() || self.read.get_mut().set_nonblocking(true).is_err() {
            return true;
        }
        let quiet = matches!(self.read.fill_buf(), Err(e) if e.kind() == io::ErrorKind::WouldBlock);
        self.read.get_mut().set_nonblocking(false).is_err() || !quiet
    }
    pub(super) fn tag(&mut self, code: u8) -> io::Result<()> {
        self.write.write_all(&[code])
    }
    pub(super) fn send_u64(&mut self, n: u64) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    pub(super) fn send_u32(&mut self, n: u32) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    pub(super) fn send_i32(&mut self, n: i32) -> io::Result<()> {
        self.write.write_all(&n.to_le_bytes())
    }
    pub(super) fn send_f32(&mut self, n: f32) -> io::Result<()> {
        self.send_u32(n.to_bits())
    }
    pub(super) fn send_f64(&mut self, n: f64) -> io::Result<()> {
        self.send_u64(n.to_bits())
    }
    pub(super) fn send_text(&mut self, s: &str) -> io::Result<()> {
        self.send_u64(s.len() as u64)?;
        self.write.write_all(s.as_bytes())
    }
    pub(super) fn send_path(&mut self, p: &Path) -> io::Result<()> {
        self.send_text(&p.to_string_lossy())
    }
    pub(super) fn flush(&mut self) -> io::Result<()> {
        self.write.flush()
    }
    pub(super) fn word<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        let mut b = [0; N];
        self.read.read_exact(&mut b)?;
        Ok(b)
    }
    pub(super) fn recv_u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.word()?))
    }
    pub(super) fn recv_u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.word()?))
    }
    pub(super) fn recv_i32(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.word()?))
    }
    pub(super) fn recv_f32(&mut self) -> io::Result<f32> {
        Ok(f32::from_bits(self.recv_u32()?))
    }
    pub(super) fn recv_f64(&mut self) -> io::Result<f64> {
        Ok(f64::from_bits(self.recv_u64()?))
    }
    pub(super) fn recv_text(&mut self) -> io::Result<String> {
        let n = self.recv_u64()? as usize;
        if n > (1 << 20) {
            return Err(bad("worker text too long"));
        }
        let mut buf = vec![0u8; n];
        self.read.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| bad("worker text not utf-8"))
    }
    /// The first word of the peer's next message.
    fn awaited<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        self.wait.socket(&self.read);
        let word = self.word()?;
        self.wait.over();
        Ok(word)
    }
    pub(super) fn code(&mut self) -> io::Result<u8> {
        Ok(self.awaited::<1>()?[0])
    }
    /// The peer's answer to a row.
    pub(super) fn recv_pick(&mut self) -> io::Result<i32> {
        Ok(i32::from_le_bytes(self.awaited()?))
    }

    pub(super) fn send_params(&mut self, p: &GenParams) -> io::Result<()> {
        self.send_u64(p.max_new)?;
        self.send_f32(p.temperature)?;
        self.send_f32(p.top_p)?;
        self.send_f32(p.min_p)?;
        self.tag(u8::from(p.coupled) | (u8::from(p.draft_trunc) << 1))?;
        self.send_u64(p.top_k)?;
        self.send_u64(p.seed)?;
        self.tag(u8::from(p.stop_on_eos))?;
        self.send_u64(p.extra_eos_ids.len() as u64)?;
        for &t in &p.extra_eos_ids {
            self.send_i32(t)?;
        }
        self.send_u64(p.lookup_extra_tokens.len() as u64)?;
        for &t in &p.lookup_extra_tokens {
            self.send_i32(t)?;
        }
        match &p.force_tokens {
            Some(forced) => {
                self.send_u64(forced.len() as u64 + 1)?;
                for &t in forced {
                    self.send_i32(t)?;
                }
            }
            None => self.send_u64(0)?,
        }
        Ok(())
    }

    pub(super) fn recv_params(&mut self) -> io::Result<GenParams> {
        let max_new = self.recv_u64()?;
        let temperature = self.recv_f32()?;
        let top_p = self.recv_f32()?;
        let min_p = self.recv_f32()?;
        let sampling = self.code()?;
        if sampling > 3 {
            return Err(bad("unknown Direct sampler flags"));
        }
        let top_k = self.recv_u64()?;
        let seed = self.recv_u64()?;
        let stop_on_eos = self.code()? != 0;
        let n_eos = self.recv_u64()? as usize;
        let mut extra_eos_ids = Vec::with_capacity(n_eos);
        for _ in 0..n_eos {
            extra_eos_ids.push(self.recv_i32()?);
        }
        let n_extra = self.recv_u64()? as usize;
        if n_extra > 262_144 {
            return Err(bad("lookup_extra_tokens exceeds wire cap"));
        }
        let mut lookup_extra_tokens = Vec::with_capacity(n_extra);
        for _ in 0..n_extra {
            lookup_extra_tokens.push(self.recv_i32()?);
        }
        let force_len = self.recv_u64()?;
        let force_tokens = if force_len == 0 {
            None
        } else {
            let mut forced = Vec::with_capacity((force_len - 1) as usize);
            for _ in 0..force_len - 1 {
                forced.push(self.recv_i32()?);
            }
            Some(forced)
        };
        let mut params = GenParams::default();
        params.max_new = max_new;
        params.temperature = temperature;
        params.top_p = top_p;
        params.min_p = min_p;
        params.coupled = sampling & 1 != 0;
        params.draft_trunc = sampling & 2 != 0;
        params.top_k = top_k;
        params.seed = seed;
        params.stop_on_eos = stop_on_eos;
        params.extra_eos_ids = extra_eos_ids;
        params.lookup_extra_tokens = lookup_extra_tokens;
        params.force_tokens = force_tokens;
        Ok(params)
    }

    pub(super) fn send_base_report(
        &mut self,
        report: &GenReport,
        include_tokens: bool,
    ) -> io::Result<()> {
        self.send_u64(report.prompt_tokens as u64)?;
        self.send_u64(report.generated_tokens.len() as u64)?;
        if include_tokens {
            for &t in &report.generated_tokens {
                self.send_i32(t)?;
            }
        }
        self.send_f64(report.ttft_ms)?;
        self.send_f64(report.prefill_tok_s)?;
        self.send_f64(report.decode_ms)?;
        self.send_f64(report.decode_tok_s)?;
        self.send_f64(report.ms_per_step)?;
        self.tag(u8::from(report.stopped_by_eos))?;
        self.tag(u8::from(report.stopped_by_cancel))?;
        self.send_u64(report.launches)?;
        self.send_f64(report.tokens_per_launch)?;
        self.send_u64(report.shortlist_rows)?;
        self.send_u64(report.full_rows)?;
        self.send_text(&report.method)?;
        Ok(())
    }

    pub(super) fn recv_base_report(
        &mut self,
        generated: Option<Vec<i32>>,
    ) -> io::Result<GenReport> {
        let mut report = GenReport::default();
        report.prompt_tokens = self.recv_u64()? as usize;
        let n = self.recv_u64()? as usize;
        match generated {
            Some(toks) => {
                if n != toks.len() {
                    return Err(bad("worker token count mismatch"));
                }
                report.generated_tokens = toks;
            }
            None => {
                let mut toks = Vec::with_capacity(n);
                for _ in 0..n {
                    toks.push(self.recv_i32()?);
                }
                report.generated_tokens = toks;
            }
        }
        report.ttft_ms = self.recv_f64()?;
        report.prefill_tok_s = self.recv_f64()?;
        report.decode_ms = self.recv_f64()?;
        report.decode_tok_s = self.recv_f64()?;
        report.ms_per_step = self.recv_f64()?;
        report.stopped_by_eos = self.code()? != 0;
        report.stopped_by_cancel = self.code()? != 0;
        report.launches = self.recv_u64()?;
        report.tokens_per_launch = self.recv_f64()?;
        report.shortlist_rows = self.recv_u64()?;
        report.full_rows = self.recv_u64()?;
        report.method = self.recv_text()?;
        Ok(report)
    }
}

/// Longest per-position acceptance list a report may carry.
const MAX_ACCEPT_ROWS: usize = 64;

/// Drafting: the number of drafts a request names, the width it pins, and what became of its drafts.
impl Link {
    pub(super) fn send_draft_tokens(&mut self, p: &GenParams) -> io::Result<()> {
        self.send_u64(p.draft_tokens.word())
    }

    pub(super) fn recv_draft_tokens(&mut self) -> io::Result<super::shared::spec::DraftTokens> {
        super::shared::spec::DraftTokens::of_word(self.recv_u64()?).ok_or_else(|| bad("an unknown number of draft tokens"))
    }

    pub(super) fn send_width(&mut self, k: Option<u64>) -> io::Result<()> {
        self.send_u64(k.unwrap_or(u64::MAX))
    }

    pub(super) fn recv_width(&mut self) -> io::Result<Option<u64>> {
        Ok(Some(self.recv_u64()?).filter(|&k| k != u64::MAX))
    }

    /// The drafter checkpoint of a load and its draft widths (`None`: it does not draft).
    /// `fp8`: the format the load asks for its matrices (`None`: the family's own choice).
    pub(super) fn send_drafter(&mut self, drafter: Option<(&str, &Path, &[u64])>, fp8: Option<bool>, scales: Option<&Path>) -> io::Result<()> {
        let Some((method, dir, widths)) = drafter else { return self.send_u64(0) };
        self.send_u64(widths.len() as u64)?;
        widths.iter().try_for_each(|&k| self.send_u64(k))?;
        self.send_text(method)?;
        self.send_path(dir)?;
        self.send_u64(fp8.map_or(0, |fp8| 1 + u64::from(fp8)))?;
        self.send_path(scales.unwrap_or(Path::new("")))
    }

    /// (a drafter of the model's own kind, whichever the family has, comes as an assistant)
    // TODO(rusty-bends-overhaul): a block drafter arrives as the kind that was sent, with its format and its table.
    pub(super) fn recv_drafter(&mut self) -> io::Result<Option<Drafter>> {
        use super::qwen3::spec::{SpecConfig, SpecMethod};
        let n = self.recv_u64()? as usize;
        if n > MAX_ACCEPT_ROWS {
            return Err(bad("too many draft widths"));
        }
        let draft_k = (0..n).map(|_| self.recv_u64()).collect::<io::Result<Vec<_>>>()?;
        if n == 0 {
            return Ok(None);
        }
        let (method, draft_model) = (self.recv_text()?, PathBuf::from(self.recv_text()?));
        let method = match method.as_str() {
            "dspine" => SpecMethod::DSpine { draft_model },
            "dflash2" => SpecMethod::DFlash2 { draft_model },
            _ => SpecMethod::Assistant { draft_model },
        };
        let fp8 = match self.recv_u64()? {
            0 => None,
            asked @ 1..=2 => Some(asked == 2),
            _ => return Err(bad("an unknown drafter format")),
        };
        let scales = Some(self.recv_text()?).filter(|file| !file.is_empty()).map(PathBuf::from);
        Ok(Some((SpecConfig { method, draft_k }, fp8, scales)))
    }

    /// The draft widths a worker loaded (`None`: those it was asked for).
    pub(super) fn send_widths(&mut self, widths: Option<&[u64]>) -> io::Result<()> {
        let Some(widths) = widths else { return self.send_u64(0) };
        self.send_u64(widths.len() as u64 + 1)?;
        widths.iter().try_for_each(|&k| self.send_u64(k))
    }

    pub(super) fn recv_widths(&mut self) -> io::Result<Option<Vec<u64>>> {
        let n = self.recv_u64()? as usize;
        if n > MAX_ACCEPT_ROWS {
            return Err(bad("too many draft widths"));
        }
        n.checked_sub(1).map(|n| (0..n).map(|_| self.recv_u64()).collect()).transpose()
    }

    pub(super) fn send_acceptance(&mut self, report: &GenReport) -> io::Result<()> {
        self.send_u64(report.drafted)?;
        self.send_u64(report.draft_accepted)?;
        let rows = report.accept_per_pos.len().min(MAX_ACCEPT_ROWS);
        self.send_u64(rows as u64)?;
        report.accept_per_pos[..rows].iter().try_for_each(|&rate| self.send_f64(rate))
    }

    // TODO(rusty-bends-overhaul): a report never accepts more drafts than were made.
    pub(super) fn recv_acceptance(&mut self, report: &mut GenReport) -> io::Result<()> {
        report.drafted = self.recv_u64()?;
        report.draft_accepted = self.recv_u64()?;
        let rows = self.recv_u64()? as usize;
        if rows > MAX_ACCEPT_ROWS || report.draft_accepted > report.drafted {
            return Err(bad("worker acceptance report out of range"));
        }
        report.accept_per_pos = (0..rows).map(|_| self.recv_f64()).collect::<io::Result<_>>()?;
        Ok(())
    }
}

/// Prompt reuse: what a finished request took over, and the counters of the table behind it.
impl Link {
    pub(super) fn send_reuse(&mut self, report: &GenReport) -> io::Result<()> {
        self.send_u64(report.reused_tokens)?;
        self.send_u64(report.prefix_common)?;
        self.tag(u8::from(report.park.is_some()))?;
        for v in report.park.iter().flat_map(ParkReport::words) {
            self.send_u64(v)?;
        }
        Ok(())
    }

    pub(super) fn recv_reuse(&mut self, report: &mut GenReport) -> io::Result<()> {
        report.reused_tokens = self.recv_u64()?;
        report.prefix_common = self.recv_u64()?;
        if report.reused_tokens > report.prefix_common || report.prefix_common > report.prompt_tokens as u64 {
            return Err(bad("worker prompt reuse out of range"));
        }
        if self.code()? != 0 {
            let mut words = [0; 11];
            for v in &mut words {
                *v = self.recv_u64()?;
            }
            report.park = Some(ParkReport::of_words(words));
        }
        Ok(())
    }

    /// The prompt reuse counters, behind the readiness and every finished request.
    pub(super) fn send_prefix(&mut self, stats: Option<PrefixStats>) -> io::Result<()> {
        self.tag(u8::from(stats.is_some()))?;
        for v in stats.iter().flat_map(PrefixStats::words) {
            self.send_u64(v)?;
        }
        Ok(())
    }

    pub(super) fn recv_prefix(&mut self) -> io::Result<Option<PrefixStats>> {
        if self.code()? == 0 {
            return Ok(None);
        }
        let mut words = [0; PrefixStats::WORDS];
        for v in &mut words {
            *v = self.recv_u64()?;
        }
        Ok(Some(PrefixStats::of_words(words)))
    }
}

impl direct_owner::OwnerLink for Link {
    fn put_flag(&mut self, on: bool) -> io::Result<()> {
        self.tag(on as u8)
    }
    fn put_path(&mut self, p: &Path) -> io::Result<()> {
        self.send_path(p)
    }
    fn get_flag(&mut self) -> io::Result<bool> {
        match self.code()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(bad("invalid worker flag")),
        }
    }
    fn get_path(&mut self) -> io::Result<PathBuf> {
        self.recv_text().map(PathBuf::from)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The files of each worker's protocol, and the tags in them that only ever answer another one.
    const PROTOCOLS: [(&[&str], &[&str]); 4] = [
        (&["direct_batch_worker/protocol.rs", "direct_batch_pick.rs", "direct_owner.rs"], &["GO", "STOP", "GO_DOSE"]),
        (&["muse_glimmer/direct/worker.rs", "direct_owner.rs"], &[]),
        (
            &[
                "direct_worker.rs", "direct_worker/delivery.rs", "direct_worker/dspine.rs", "direct_worker/embed.rs",
                "direct_worker/fusion.rs", "direct_worker/link.rs", "direct_worker/owner.rs", "shared/worker_link.rs",
            ],
            &[],
        ),
        (&["insight/direct/link.rs"], &[]),
    ];

    /// The one-byte numbers a source file names: `const NAME: u8 = n;`.
    fn tags(source: &str) -> Vec<(String, u8)> {
        let of = |line: &str| {
            let (name, value) = line.split_once("const ")?.1.split_once(": u8 = ")?;
            let value = value.split_once(';')?.0;
            let value = value.strip_prefix("0x").map_or_else(|| value.parse(), |hex| u8::from_str_radix(hex, 16));
            Some((name.to_string(), value.unwrap_or_else(|_| panic!("{line}: not a plain number"))))
        };
        // (a constant is an item of its own: a line that names one inside a text is none)
        source.lines().filter(|l| ["const ", "pub"].iter().any(|w| l.trim_start().starts_with(w))).filter_map(of).collect()
    }

    /// The first two of `tags` with one number.
    fn twice(tags: &[(String, u8)]) -> Option<(&str, &str)> {
        tags.iter().enumerate().find_map(|(i, a)| tags[..i].iter().find(|b| b.1 == a.1).map(|b| (b.0.as_str(), a.0.as_str())))
    }

    // TODO(rusty-bends-overhaul): a tag of a worker's protocol says one thing.
    #[test]
    fn every_tag_of_a_workers_protocol_has_a_number_of_its_own() {
        let engine = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/engine");
        for (files, answers) in PROTOCOLS {
            let all: Vec<_> = files.iter().flat_map(|f| tags(&std::fs::read_to_string(engine.join(f)).unwrap())).collect();
            assert!(all.len() > 1, "{files:?}: {all:?}");
            assert!(answers.iter().all(|a| all.iter().any(|t| t.0 == *a)), "{answers:?} in {files:?}");
            let (back, sent): (Vec<_>, Vec<_>) = all.into_iter().partition(|t| answers.contains(&t.0.as_str()));
            assert_eq!((twice(&sent), twice(&back)), (None, None), "{files:?}");
        }
        // a file that names tags of its own and sends them belongs to one of these
        let (mut folders, mut unknown) = (vec![engine.clone()], Vec::new());
        while let Some(folder) = folders.pop() {
            for path in std::fs::read_dir(folder).unwrap().map(|e| e.unwrap().path()) {
                if path.is_dir() {
                    folders.push(path);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    let (name, source) = (path.strip_prefix(&engine).unwrap().to_string_lossy().into_owned(), std::fs::read_to_string(&path).unwrap());
                    if source.contains(".tag(") && !tags(&source).is_empty() && !PROTOCOLS.iter().any(|p| p.0.contains(&name.as_str())) {
                        unknown.push(name);
                    }
                }
            }
        }
        assert!(unknown.is_empty(), "name the protocol of {unknown:?} in PROTOCOLS");
    }

    #[test]
    fn a_drafter_arrives_as_the_kind_and_in_the_format_that_was_sent() {
        let (a, b) = UnixStream::pair().unwrap();
        let (mut a, mut b) = (Link::new(a).unwrap(), Link::new(b).unwrap());
        let mut told = |sent: Option<(&str, &Path, &[u64])>, fp8, scales: Option<&str>| {
            a.send_drafter(sent, fp8, scales.map(Path::new)).unwrap();
            a.flush().unwrap();
            b.recv_drafter().unwrap().map(|(s, fp8, scales)| (s.method_name(), s.draft_model().unwrap().to_path_buf(), s.draft_k, fp8, scales))
        };
        for (sent, comes) in [("dspine", "dspine"), ("dflash2", "dflash2"), ("assistant", "assistant"), ("mtp", "assistant")] {
            for fp8 in [None, Some(false), Some(true)] {
                for scales in [None, Some("elsewhere/scales.txt")] {
                    let got = told(Some((sent, Path::new("d"), &[7, 15])), fp8, scales);
                    assert_eq!(got, Some((comes, "d".into(), vec![7, 15], fp8, scales.map(PathBuf::from))));
                }
            }
        }
        assert_eq!(told(None, Some(true), Some("t")), None);
    }

    #[test]
    fn a_waiting_message_is_noticed_and_still_read_whole() {
        let (a, b) = UnixStream::pair().unwrap();
        let (mut a, mut b) = (Link::new(a).unwrap(), b);
        assert!(!a.waiting());
        b.write_all(b"xy").unwrap();
        assert!(a.waiting() && a.waiting());
        let mut got = [0; 2];
        a.read.read_exact(&mut got).unwrap();
        assert_eq!(&got, b"xy");
        assert!(!a.waiting());
        // the socket blocks again: a later message is waited for
        let late = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(30));
            b.write_all(b"z").unwrap();
            b
        });
        a.read.read_exact(&mut got[..1]).unwrap();
        assert_eq!(got[0], b'z');
        drop(late.join().unwrap());
        assert!(a.waiting(), "a peer that has gone is noticed");
    }
}
