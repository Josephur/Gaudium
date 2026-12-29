//! The rows of best scores a worker sends in place of a whole row: the part of the private socket protocol
//! (`engine::shared::worker_link`) that reads and writes the Qwen 4 shortlist.
pub(super) use crate::engine::shared::worker_link::*;
use std::io;
#[cfg(test)]
use std::os::unix::net::UnixStream;

impl Link {
    pub(super) fn cancelled_or_dose(
        &mut self,
        dose: &std::sync::atomic::AtomicU32,
        mode: &std::sync::atomic::AtomicU8,
        live_override: &std::sync::atomic::AtomicBool,
    ) -> io::Result<bool> {
        match self.code()? {
            CONTINUE => Ok(false),
            CANCEL => Ok(true),
            super::dspine::GO_DOSE => {
                let bits = u32::try_from(self.recv()?).map_err(|_| bad("invalid steer dose"))?;
                let wire_mode = crate::engine::direct_steer::decode_wire_mode(self.code()?)?;
                dose.store(bits, std::sync::atomic::Ordering::Release);
                mode.store(wire_mode, std::sync::atomic::Ordering::Release);
                live_override.store(true, std::sync::atomic::Ordering::Release);
                Ok(false)
            }
            _ => Err(bad("missing worker acknowledgement")),
        }
    }
    pub(super) fn compact_reply(
        &mut self,
        p: &super::GenParams,
        prompt_len: usize,
        index: usize,
        report: &mut super::GenReport,
        picker: &mut super::Picker,
    ) -> io::Result<CompactReply> {
        use crate::engine::qwen4::direct::shortlist::{pick_adjusted, pick_from_shortlist, Proof, ShortlistOutcome};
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
                Ok(None) => Ok(ShortlistOutcome::Fallback(crate::engine::qwen4::direct::shortlist::FallbackReason::UnsupportedParams)),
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
    pub(super) fn shortlist(
        &mut self,
        predicted: i32,
        row: &crate::engine::qwen4::direct::shortlist::ShortlistRow,
    ) -> io::Result<()> {
        self.tag(SHORTLIST)?;
        self.send(predicted as u64)?;
        row.write_wire(&mut self.write)?;
        self.flush()
    }
    pub(super) fn recv_shortlist(
        &mut self,
    ) -> io::Result<crate::engine::qwen4::direct::shortlist::ShortlistRow> {
        crate::engine::qwen4::direct::shortlist::ShortlistRow::read_wire(&mut self.read, self.vocab)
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
        for tag in [SHORTLIST, TOKEN, PREFILL, DONE, RADAR, PROBES, STEER] {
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
        let mut picker = crate::engine::host_pick::Picker::begin(&p, 1);
        assert!(parent.compact_reply(&p, 1, 0, &mut Default::default(), &mut picker).is_err());
        let (mut parent, mut worker) = pair();
        let sender = std::thread::spawn(move || worker.row(0, &logits));
        assert_eq!(parent.code().unwrap(), ROW);
        assert_eq!(parent.id().unwrap(), 0);
        assert!(parent.recv_row().is_err());
        sender.join().unwrap().unwrap();
    }
}
