//! Combine ready work for one scheduler turn, keeping the original lane sequence numbers
//! for verification. Wave admission is decided before enqueue.
use super::*;
use crate::engine::multi_card::program_cache::ctx_bucket_for;
use crate::engine::multi_card::worker::MAX_DRAFT_BATCH;
use crate::engine::nemochonk::cards::decode_cache::MTP_CACHE_MAX_DEPTH;

#[derive(Default)]
pub(super) struct Ready {
    steps: Vec<Microbatch>,
    rows: usize,
    drafts: Vec<(u64, Vec<DraftRequest>)>,
}

impl Ready {
    // TODO(proof #1217): a ready lane becomes in-flight before the next selection.
    // One step owns a contiguous row interval per distinct lane within every stage's row budget.
    pub fn can_add(&self, item: &Microbatch, limit: usize, max_lanes: usize) -> bool {
        let Microbatch::Decode { lane, drafts, .. } = item else {
            return false;
        };
        self.steps.len() < max_lanes
            && self.rows + 1 + drafts.len() <= limit
            && self.steps.iter().all(|s| {
                matches!(s,
                Microbatch::Decode { lane: other, .. } if lane != other)
            })
    }

    pub fn push(&mut self, item: Microbatch) {
        let Microbatch::Decode { drafts, .. } = &item else {
            unreachable!()
        };
        self.rows += 1 + drafts.len();
        self.steps.push(item);
    }

    pub fn has_work(&self) -> bool {
        !self.steps.is_empty() || !self.drafts.is_empty()
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn take_step(&mut self) -> Option<Microbatch> {
        self.rows = 0;
        match self.steps.len() {
            0 => None,
            1 => self.steps.pop(),
            _ => Some(Microbatch::Packed(std::mem::take(&mut self.steps))),
        }
    }

    pub fn draft(&mut self, seq: u64, request: DraftRequest, max_ctx: u64) {
        if let Some((_, group)) = self.drafts.iter_mut().find(|(_, group)| {
            let depth = batch_depth(group).max(request.depth);
            group.len() < MAX_DRAFT_BATCH
                && group
                    .iter()
                    .chain([&request])
                    .all(|r| can_pad(r, depth, max_ctx))
        }) {
            group.push(request);
        } else {
            self.drafts.push((seq, vec![request]));
        }
    }

    pub fn take_drafts(&mut self) -> impl Iterator<Item = Microbatch> + '_ {
        self.drafts.drain(..).map(|(step_seq, mut requests)| {
            if requests.len() == 1 {
                Microbatch::MtpDraft {
                    step_seq,
                    request: requests.pop().unwrap(),
                }
            } else {
                // A rotation of the same lanes must name the same prepared draft.
                // TODO(proof #1217): move the whole request before wire packing and reply demultiplexing.
                requests.sort_unstable_by_key(|r| r.lane);
                Microbatch::DraftBatch { step_seq, requests }
            }
        })
    }
}

// TODO(proof #1217): only the prime and anchor advance MTP state. At the next
// anchor q, the prime overwrites [p, q-1) and the anchor overwrites q-1 before any
// padded KV row becomes causal. Keep the same attention bucket for the retained prefix.
fn can_pad(r: &DraftRequest, depth: usize, max_ctx: u64) -> bool {
    if r.depth == depth {
        return true;
    }
    if r.depth == 0 || depth > MTP_CACHE_MAX_DEPTH as usize || r.anchor_pos == 0 {
        return false;
    }
    let start = r.anchor_pos - 1;
    let Some(end) = start.checked_add(depth as u64) else {
        return false;
    };
    let capacity = u32::try_from(max_ctx).unwrap_or(u32::MAX);
    end <= max_ctx
        && ctx_bucket_for(end, capacity)
            .is_ok_and(|bucket| ctx_bucket_for(start + r.depth as u64, capacity) == Ok(bucket))
}

pub(super) fn batch_depth(group: &[DraftRequest]) -> usize {
    group.iter().map(|r| r.depth).max().unwrap_or(0)
}

// Keep logical depths in the pending microbatch. Only the wire command is uniform.
pub(super) fn wire_requests(group: &[DraftRequest]) -> Vec<DraftRequest> {
    let depth = batch_depth(group);
    group
        .iter()
        .map(|r| DraftRequest { depth, ..r.clone() })
        .collect()
}

pub(super) fn step_cmd(steps: &[Microbatch], rank: usize) -> WorkerCmd {
    let Microbatch::Decode { step_seq, .. } = steps[0] else {
        unreachable!()
    };
    let mut input_tokens = Vec::new();
    let mut slices = Vec::with_capacity(steps.len());
    let mut scores = Scores::None;
    let mut row_offset = 0;
    let mut snapshot_for_rollback = false;
    for step in steps {
        let Microbatch::Decode {
            lane,
            start_pos,
            anchor_token,
            drafts,
            scores: want,
            ..
        } = step
        else {
            unreachable!()
        };
        // The head always emits greedy picks. Whole rows can satisfy a list request too.
        scores = match (scores, *want) {
            (Scores::Rows, _) | (_, Scores::Rows) => Scores::Rows,
            (Scores::Lists, _) | (_, Scores::Lists) => Scores::Lists,
            _ => Scores::None,
        };
        if rank == 0 {
            input_tokens.push(*anchor_token);
            input_tokens.extend_from_slice(drafts);
        }
        let row_count = 1 + drafts.len() as u32;
        snapshot_for_rollback |= !drafts.is_empty();
        slices.push(LaneStepSlice {
            lane: *lane,
            row_offset,
            row_count,
            start_pos: *start_pos,
        });
        row_offset += row_count;
    }
    WorkerCmd::RunStep {
        step_seq,
        input_tokens,
        slices,
        snapshot_for_rollback,
        scores,
    }
}

type Answer = Result<(usize, WorkerReply, Microbatch), String>;

// TODO(proof #1217): every reply row belongs to exactly one issued slice. Split only
// after validating all payload lengths. Attribute the physical hop and counters just once.
pub(super) fn split_step(
    rank: usize,
    reply: WorkerReply,
    steps: Vec<Microbatch>,
    queue: &mut VecDeque<Answer>,
) -> Result<(), String> {
    let WorkerReply::StepDone {
        mut output_tokens,
        mut logits_f32,
        mut lists,
        compute_us,
        rx_hop,
        tx_hop,
        ..
    } = reply
    else {
        return Err("expected StepDone for packed step".into());
    };
    let rows: usize = steps
        .iter()
        .map(|s| match s {
            Microbatch::Decode { drafts, .. } => 1 + drafts.len(),
            _ => unreachable!(),
        })
        .sum();
    if (!output_tokens.is_empty() && output_tokens.len() != rows)
        || logits_f32.len() % rows != 0
        || (!lists.is_empty()
            && (lists.len() != rows * direct_row_list::LIST_BYTES as usize || !logits_f32.is_empty()))
    {
        return Err(format!("invalid packed reply for {rows} rows on card {rank}"));
    }
    let widths = (output_tokens.len() / rows, logits_f32.len() / rows, lists.len() / rows);
    let mut start = rows;
    for item in steps.into_iter().rev() {
        let Microbatch::Decode {
            step_seq, ref drafts, ..
        } = item
        else {
            unreachable!()
        };
        start -= 1 + drafts.len();
        let reply = WorkerReply::StepDone {
            step_seq,
            output_tokens: output_tokens.split_off(start * widths.0),
            logits_f32: logits_f32.split_off(start * widths.1),
            lists: lists.split_off(start * widths.2),
            compute_us,
            rx_hop: if start == 0 { rx_hop } else { None },
            tx_hop: if start == 0 { tx_hop } else { None },
            counts: None,
        };
        queue.push_front(Ok((rank, reply, item)));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_depth_padding_preserves_logical_requests_and_buckets() {
        let request = |lane, anchor_pos, depth| DraftRequest {
            lane,
            anchor_pos,
            depth,
            prime_tokens: vec![1, 2],
            anchor_token: 3,
            eos_tokens: vec![4],
            sample: None,
        };
        let mut ready = Ready::default();
        for (lane, depth) in [1, 3, 2].into_iter().enumerate() {
            ready.draft(lane as u64, request(lane, 64, depth), 4096);
        }
        let mut groups = ready.take_drafts();
        let Some(Microbatch::DraftBatch { requests, .. }) = groups.next() else {
            panic!()
        };
        assert!(groups.next().is_none());
        let wire = wire_requests(&requests);
        assert!(wire.iter().all(|r| r.depth == 3));
        assert_eq!(
            requests.iter().map(|r| r.depth).collect::<Vec<_>>(),
            [1, 3, 2]
        );
        let mut rotated = Ready::default();
        for lane in [15, 12, 14, 13] {
            rotated.draft(lane as u64, request(lane, 100 + lane as u64, lane % 3 + 1), 4096);
        }
        let Some(Microbatch::DraftBatch { step_seq, requests }) = rotated.take_drafts().next() else {
            panic!("compatible rotated group split");
        };
        assert_eq!(step_seq, 15);
        for (lane, r) in (12..16).zip(requests) {
            assert_eq!((r.lane, r.anchor_pos, r.depth), (lane, 100 + lane as u64, lane % 3 + 1));
        }
        for boundary in [512, 2048, 8192, 32768, 65536, 131072] {
            for reverse in [false, true] {
                let mut ready = Ready::default();
                let mut pair = [request(0, boundary, 1), request(1, 20, 3)];
                if reverse {
                    pair.reverse();
                }
                for r in pair {
                    ready.draft(r.lane as u64, r, 262144);
                }
                assert_eq!(ready.take_drafts().count(), 2);
            }
            assert!(can_pad(&request(0, boundary - 2, 1), 3, boundary));
        }
        assert!(!can_pad(&request(0, 99, 1), 3, 100));
    }

    fn decode(lane: usize, rows: usize, scores: Scores) -> Microbatch {
        Microbatch::Decode {
            step_seq: 700 + lane as u64,
            lane,
            start_pos: if lane % 2 == 0 { 8192 } else { 262_144 },
            anchor_token: 100 + lane as i32,
            drafts: vec![lane as i32; rows - 1],
            scores,
        }
    }

    #[test]
    fn one_step_preserves_offsets_tokens_and_rollback_across_contexts() {
        let mut ready = Ready::default();
        for lane in [3, 0, 2, 1] {
            let item = decode(lane, 4, Scores::None);
            assert!(ready.can_add(&item, 16, 4));
            ready.push(item);
            assert!(!ready.can_add(&decode(lane, 1, Scores::None), 16, 4));
        }
        assert!(!ready.can_add(&decode(4, 1, Scores::None), 16, 4));
        let Some(Microbatch::Packed(steps)) = ready.take_step() else {
            panic!()
        };
        for rank in 0..4 {
            let WorkerCmd::RunStep {
                step_seq,
                input_tokens,
                slices,
                snapshot_for_rollback,
                ..
            } = step_cmd(&steps, rank)
            else {
                panic!()
            };
            assert_eq!(step_seq, 703);
            assert!(snapshot_for_rollback);
            if rank == 0 {
                assert_eq!(input_tokens, [103, 3, 3, 3, 100, 0, 0, 0, 102, 2, 2, 2, 101, 1, 1, 1]);
            } else {
                assert!(input_tokens.is_empty());
            }
            for (i, lane) in [3, 0, 2, 1].into_iter().enumerate() {
                assert_eq!(
                    slices[i],
                    LaneStepSlice {
                        lane,
                        row_offset: 4 * i as u32,
                        row_count: 4,
                        start_pos: if lane % 2 == 0 { 8192 } else { 262_144 },
                    }
                );
            }
        }
        let mixed = [
            decode(0, 1, Scores::None),
            decode(1, 4, Scores::Lists),
            decode(2, 2, Scores::Rows),
        ];
        assert!(matches!(
            step_cmd(&mixed[..2], 0),
            WorkerCmd::RunStep {
                scores: Scores::Lists,
                ..
            }
        ));
        assert!(matches!(
            step_cmd(&mixed, 0),
            WorkerCmd::RunStep {
                scores: Scores::Rows,
                ..
            }
        ));
        ready.push(decode(0, 5, Scores::None));
        assert!(!ready.can_add(&decode(1, 4, Scores::None), 8, 4));
        assert!(ready.can_add(&decode(1, 3, Scores::None), 8, 4));
        assert!(matches!(ready.take_step(), Some(Microbatch::Decode { lane: 0, .. })));

        // K=0 steps pack up to `row_limit` distinct lanes (> 4) without artificial 4-lane caps.
        for lane in 0..16 {
            let item = decode(lane, 1, Scores::None);
            assert!(ready.can_add(&item, 16, 16));
            ready.push(item);
        }
        assert!(!ready.can_add(&decode(16, 1, Scores::None), 16, 16));
        let Some(Microbatch::Packed(wide_steps)) = ready.take_step() else {
            panic!("expected 16-lane packed K=0 step");
        };
        assert_eq!(wide_steps.len(), 16);
    }

    #[test]
    fn reply_rows_and_lists_return_to_original_sequences_in_order() {
        for mode in [Scores::Lists, Scores::Rows] {
            let steps = vec![decode(2, 1, mode), decode(1, 4, mode)];
            let reply = |n| WorkerReply::StepDone {
                step_seq: 702,
                output_tokens: (1..=n).collect(),
                logits_f32: if mode == Scores::Rows {
                    (0..15).map(|x| x as f32).collect()
                } else {
                    vec![]
                },
                lists: if mode == Scores::Lists {
                    (1..=5)
                        .flat_map(|v| vec![v; direct_row_list::LIST_BYTES as usize])
                        .collect()
                } else {
                    vec![]
                },
                compute_us: 5.0,
                rx_hop: None,
                tx_hop: None,
                counts: None,
            };
            let mut queue = VecDeque::new();
            assert!(split_step(3, reply(4), steps.clone(), &mut queue).is_err());
            assert!(queue.is_empty());
            split_step(3, reply(5), steps, &mut queue).unwrap();
            for (lane, first, end) in [(2, 0, 1), (1, 1, 5)] {
                let Ok((
                    3,
                    WorkerReply::StepDone {
                        step_seq,
                        output_tokens,
                        lists,
                        logits_f32,
                        ..
                    },
                    Microbatch::Decode { lane: owner, .. },
                )) = queue.pop_front().unwrap()
                else {
                    panic!()
                };
                assert_eq!((owner, step_seq), (lane, 700 + lane as u64));
                assert_eq!(output_tokens, (first + 1..=end).collect::<Vec<_>>());
                if mode == Scores::Rows {
                    assert_eq!(logits_f32, (first * 3..end * 3).map(|x| x as f32).collect::<Vec<_>>());
                } else {
                    assert_eq!(
                        lists.len(),
                        (end - first) as usize * direct_row_list::LIST_BYTES as usize
                    );
                    assert_eq!((lists[0], *lists.last().unwrap()), ((first + 1) as u8, end as u8));
                }
            }
            assert!(queue.is_empty());
        }
    }
}
