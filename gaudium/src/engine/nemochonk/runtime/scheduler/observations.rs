//! Sends the readouts of a step to the readers of its request, up to the accepted token.
//!
//! The scheduler owns the commit decision. A worker may retain a proposed step,
//! but only this request's verified input prefix may reach its readers.
use super::*;
use crate::engine::insight::direct::link::{self, Expect, Kind};
use crate::engine::multi_card::worker::Observation;
use crate::nic::insight::InsightTap;
use std::io::{self, Read};

/// Set only after a worker acknowledges the corresponding command. A
/// prompt-only request can record a completion time without starting readers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Started {
    None,
    Owner,
    All,
}

impl Started {
    pub(super) fn needs_end(self, owner: bool) -> bool {
        crate::decisions::rd_observer_end(self == Self::Owner, self == Self::All, owner)
    }
}

fn readout(mut bytes: &[u8], tap: Option<&InsightTap>, emitted: usize) -> io::Result<()> {
    let bad = || io::Error::new(io::ErrorKind::InvalidData, "unexpected committed readout");
    while let Some((&tag, rest)) = bytes.split_first() {
        bytes = rest;
        if tag == 0 {
            link::read_observation(&mut bytes)?;
            continue;
        }
        let tap = tap.ok_or_else(bad)?;
        if tag == 3 {
            tap.no_readout(std::str::from_utf8(bytes).map_err(|_| bad())?);
            break;
        }
        let kind = match tag {
            1 => Kind::Radar,
            2 => Kind::Probes,
            _ => return Err(bad()),
        };
        let mut header = [0; 16];
        bytes.read_exact(&mut header)?;
        let step = u64::from_le_bytes(header[..8].try_into().unwrap());
        let from = u64::from_le_bytes(header[8..].try_into().unwrap());
        let base = tap.base();
        let offset = from
            .checked_sub(base)
            // The last emitted token has no target row until it becomes an anchor.
            .filter(|&n| n < emitted.saturating_sub(1) as u64)
            .ok_or_else(bad)?;
        let frame = link::read_frame(
            &mut bytes,
            kind,
            Expect {
                base,
                step,
                offset,
                rows: 1,
                grouped: true,
            },
        )?;
        tap.push(frame);
    }
    Ok(())
}

// TODO(proof #1217): every rank drains the matching lane and request before reuse.
pub(super) fn send(
    stages: &[mpsc::Sender<Microbatch>],
    reader: Option<usize>,
    next: &mut u64,
    lane: usize,
    a: &ActiveLane,
    mut event: Observation,
) -> Result<(), String> {
    let request = a.job.id;
    let step_seq = *next;
    *next += 1;
    let emitted = a.emitted_tokens.len()
        + match &event {
            Observation::Commit { outputs, .. } => outputs.len(),
            _ => 0,
        };
    let reader = reader.or_else(|| (stages.len() == 1).then_some(0));
    if reader.is_some_and(|rank| rank >= stages.len()) {
        return Err("reader rank outside cluster".into());
    }
    // A separate channel per stage binds each reply to the sending worker.
    // Receive peers in placement order, even when their replies race.
    let dispatch = |rank: usize, event| {
        let (tx, rx) = mpsc::channel();
        stages[rank]
            .send(Microbatch::Host {
                cmd: Box::new(WorkerCmd::Observe {
                    step_seq,
                    lane,
                    request,
                    event,
                }),
                reply: tx,
            })
            .map_err(|_| "worker stopped before observation")?;
        Ok::<_, String>(rx)
    };
    let receive = |rx: mpsc::Receiver<WorkerReply>| match rx
        .recv_timeout(std::time::Duration::from_secs(120))
    {
        Ok(WorkerReply::Observed {
            step_seq: seq,
            lane: l,
            request: id,
            bytes,
        }) if (seq, l, id) == (step_seq, lane, request) => Ok(bytes),
        Ok(WorkerReply::Error(e)) => Err(e),
        _ => Err("mismatched or missing observation acknowledgement".into()),
    };
    // Before Begin only the owner has heard of the request. A cancelled
    // read must release that owner without ending any peer's observation.
    let owner_only = matches!(event, Observation::Prefill)
        || (matches!(event, Observation::End) && !a.observers.needs_end(false));
    if owner_only {
        let rank = reader.ok_or("no radar owner")?;
        if !receive(dispatch(rank, event)?)?.is_empty() {
            return Err("unexpected readout while reading prompt".into());
        }
        return Ok(());
    }
    let mut peers = Vec::new();
    for rank in 0..stages.len() {
        if Some(rank) != reader {
            peers.push(dispatch(rank, event.clone())?);
        }
    }
    for peer in peers {
        let bytes = receive(peer)?;
        if bytes.is_empty() {
            continue;
        }
        let Observation::Commit { layers, .. } = &mut event else {
            return Err("unexpected observation planes".into());
        };
        if reader.is_none()
            || a.job.params.insight.is_none()
            || bytes.len() > crate::engine::multi_card::worker::OBSERVATION_BYTES - layers.len()
        {
            return Err("invalid observation planes".into());
        }
        layers.extend_from_slice(&bytes);
    }
    if let Some(rank) = reader {
        let bytes = receive(dispatch(rank, event)?)?;
        readout(&bytes, a.job.params.insight.as_ref(), emitted).map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[test]
fn late_readouts_need_the_same_base_and_a_committed_input_row() {
    use crate::engine::nemochonk::cards::direct_stage::insight::write_frames;
    use crate::nic::insight::{Item, ProbeFrame};
    let tap = InsightTap::new();
    tap.set_base(11);
    let mut bytes = vec![];
    write_frames(
        &mut bytes,
        vec![Item::Probes(ProbeFrame {
            step: 0,
            base: 11,
            gen_from: 11,
            values: vec![vec![1.0]],
            core_us: 1.0,
        })],
    )
    .unwrap();
    assert!(readout(&bytes, None, 2).is_err());
    assert!(readout(&bytes, Some(&tap), 1).is_err());
    assert!(readout(&bytes[..bytes.len() - 1], Some(&tap), 2).is_err());
    assert!(tap.drain().is_empty());
    readout(&bytes, Some(&tap), 2).unwrap();
    assert_eq!(tap.drain().len(), 1);
    tap.set_base(12);
    assert!(readout(&bytes, Some(&tap), 3).is_err());
    assert!(tap.drain().is_empty());
}
