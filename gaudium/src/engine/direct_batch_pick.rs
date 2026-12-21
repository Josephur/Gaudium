//! The server owns grammar state, token counts and the logprob sink. Only
//! requests using those features send a row across the worker socket.
use super::{
    direct_wire::{bad, Link},
    host_pick::Picker,
    GenParams,
};
use std::io::{self, Read, Write};

pub(super) const ROW: u8 = 15;
pub(super) struct Control {
    picker: Picker,
    pub error: Option<String>,
}

impl Control {
    pub fn new(p: &GenParams, prompt: usize) -> Option<Self> {
        (p.host_picked() || p.logprobs.is_some()).then(|| Self {
            picker: Picker::begin(p, prompt),
            error: None,
        })
    }

    // TODO(rusty-bends-overhaul): accept one complete row per output token;
    // the history index and random draw index differ by the model's offset.
    pub fn answer(
        &mut self,
        link: &mut Link,
        p: &GenParams,
        vocab: u64,
        position: u64,
        predicted: bool,
    ) -> io::Result<()> {
        let n = link.recv_u64()?;
        if n == 0 || n != vocab || self.error.is_some() {
            return Err(bad("invalid batch host readout"));
        }
        let mut bytes = vec![
            0;
            usize::try_from(n)
                .ok()
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| bad("row overflow"))?
        ];
        link.read.read_exact(&mut bytes)?;
        let mut row: Vec<_> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        let pos = u32::try_from(position).map_err(|_| bad("batch position overflow"))?;
        let noise = if predicted {
            pos
        } else {
            pos.checked_sub(1)
                .ok_or_else(|| bad("empty batch prompt"))?
        };
        let choice = if row.iter().any(|x| x & 0x7f80 == 0x7f80) {
            Err("nonfinite batch logit row".to_owned())
        } else {
            self.picker.pick_at(p, &mut row, pos, noise)
        };
        match choice {
            Ok(token) => {
                if let Some(tap) = &p.logprobs {
                    let dev = super::qwen3::samp_rt::dev_params(p, vocab);
                    tap.push(crate::logprobs::row_logprobs_u16(
                        &row, &dev, token, tap.top,
                    ));
                }
                link.send_i32(token)?;
            }
            Err(e) => {
                self.error = Some(e);
                link.send_i32(-1)?;
            }
        }
        link.flush()
    }
}

#[derive(Default)]
pub(crate) struct HostRows<'a> {
    pub(super) mask: u64,
    pub(super) link: Option<&'a mut Link>,
}

impl HostRows<'_> {
    pub fn needs(&self, lane: usize) -> bool {
        lane < 64 && self.mask & (1u64 << lane) != 0
    }

    // TODO(rusty-bends-overhaul): send only this active lane's vocabulary.
    // A rejected pick retires that lane before another input is submitted.
    pub fn pick(&mut self, lane: usize, raw: &[u8], vocab: usize) -> io::Result<Option<i32>> {
        let bytes = vocab
            .checked_mul(2)
            .ok_or_else(|| bad("vocabulary overflow"))?;
        let start = lane
            .checked_mul(bytes)
            .ok_or_else(|| bad("lane overflow"))?;
        let row = raw
            .get(start..)
            .and_then(|r| r.get(..bytes))
            .filter(|_| self.needs(lane))
            .ok_or_else(|| bad("invalid host batch row"))?;
        let w = self
            .link
            .as_deref_mut()
            .ok_or_else(|| bad("missing host link"))?;
        w.tag(ROW)?;
        w.send_u64(lane as u64)?;
        w.send_u64(vocab as u64)?;
        w.write.write_all(row)?;
        w.flush()?;
        match w.recv_i32()? {
            -1 => Ok(None),
            t if (t as usize) < vocab => Ok(Some(t)),
            _ => Err(bad("invalid host batch token")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler_penalty::{Bias, Penalties, TokenMask};
    use std::os::unix::net::UnixStream;

    #[test]
    fn only_the_selected_lane_is_masked_and_scored() {
        let p = GenParams {
            temperature: 0.0,
            penalties: Penalties {
                bias: TokenMask::new(vec![(0, Bias::Ban)]),
                ..Penalties::for_vocab(3)
            },
            logprobs: Some(crate::logprobs::LogprobTap::new(1)),
            ..Default::default()
        };
        let (a, b) = UnixStream::pair().unwrap();
        let mut parent = Link::new(a).unwrap();
        let child = std::thread::spawn(move || {
            let mut link = Link::new(b).unwrap();
            let mut host = HostRows {
                mask: 2,
                link: Some(&mut link),
            };
            let bytes: Vec<_> = [0u16, 0, 0x4040, 0x4040, 0x4000, 0x3f80]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect();
            assert!(host.pick(0, &bytes, 3).is_err());
            assert!(host.pick(1, &bytes[..11], 3).is_err());
            assert_eq!(host.pick(1, &bytes, 3).unwrap(), Some(1));
        });
        assert_eq!(parent.code().unwrap(), ROW);
        assert_eq!(parent.recv_u64().unwrap(), 1);
        Control::new(&p, 2)
            .unwrap()
            .answer(&mut parent, &p, 3, 2, true)
            .unwrap();
        child.join().unwrap();
        assert!(p.logprobs.unwrap().pop().is_some());
    }
}
