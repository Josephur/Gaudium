//! Replay the loaded verifier through serving's prompt planner and single-row step.
use super::*;
use crate::engine::rapid_family::{self, Config};
use std::time::Duration;
type Reply<T> = std::result::Result<T, String>;

struct Adapter<'a, 's, 'p> {
    owner: &'a mut Resident<'s, 'p>,
    on: &'a mut reports::Counters,
    lane: Lane,
    scores: Option<(usize, bool, usize)>,
    free: Option<usize>,
    wide: Vec<usize>,
}
pub(in crate::engine::qwen4::direct) fn screen(
    c: &Config,
    owner: &mut Resident<'_, '_>,
    on: &mut reports::Counters,
) -> Result<()> {
    let s = &owner.session;
    let wide = s
        .pairs
        .iter()
        .map(|p| p.plan.rows as usize)
        .filter(|&t| t > 8)
        .chain(s.block.as_ref().map(|b| b.rows))
        .collect();
    let lane = Lane::new(s);
    let mut a = Adapter {
        owner,
        on,
        lane,
        scores: None,
        free: None,
        wide,
    };
    rapid_family::screen(c, &mut a)?;
    rapid_family::retire_selected(a.owner.session.s, &mut a.free)?;
    a.owner.verify()
}

impl Adapter<'_, '_, '_> {
    // TODO(rusty-bends-overhaul): prompt padding never contributes to position or to the scored row.
    fn prompt(&mut self, ids: &[i32]) -> Result<()> {
        let s = &mut self.owner.session;
        let lane = &mut self.lane;
        let (edge, near, limit) = (s.in_place, s.near, lane.limit);
        let block = |from, settled| {
            let wide = if from < edge && !near {
                &[][..]
            } else {
                &self.wide
            };
            request::prompt_block(ids, from, limit, wide, settled, None, edge)
        };
        while lane.pos < ids.len() {
            let (input, n) = block(lane.pos, lane.settled())?;
            let end = lane.pos + n;
            let next = if end == ids.len() {
                None
            } else {
                block(end, true).ok().map(|b| b.0)
            };
            let t = input.len();
            let r = if s.block.as_ref().is_some_and(|b| b.rows == t) {
                s.read_block(lane, &input, next, &crate::signals::term_requested)?
                    .ok_or("interrupted Rapid block")?
            } else {
                s.step_with(lane, &input, Some(n), next)?
            };
            s.live.prefill_progress(end as u64);
            if end == ids.len() {
                self.scores = Some((t, lane.odd, n - 1));
            }
            lane.advance(&input, n)?;
            if end < ids.len() {
                s.settle(lane, t)?;
            }
            drop(r);
        }
        Ok(())
    }
    fn restart(&mut self, prefix: &[i32]) -> Result<()> {
        self.owner.before_request(self.on)?;
        let s = &mut self.owner.session;
        s.room.request()?;
        s.soil();
        s.ahead = None;
        s.old_rows.begin();
        if s.old_rows.unsure() {
            self.owner.draft.clear_rows(s)?;
        }
        self.lane = self.owner.draft.fresh(s)?;
        self.lane.edge = s.in_place;
        self.scores = None;
        self.prompt(prefix)
    }
    fn evaluate(&mut self, ids: &[i32], pos: usize, decode: bool) -> Result<()> {
        if !decode {
            return self.prompt(ids);
        }
        if self.lane.pos != pos || ids.len() != 1 {
            return Err("wrong Qwen4 decode position".into());
        }
        let s = &mut self.owner.session;
        let _reply = s.step(&mut self.lane, ids)?;
        self.scores = Some((1, self.lane.odd, 0));
        Ok(())
    }
}

fn row(s: &Session<'_, '_>, t: usize, odd: bool, i: usize) -> Result<Span> {
    let p = s
        .pairs
        .iter()
        .find(|p| p.plan.rows == t as u64)
        .ok_or("missing Qwen4 readout width")?;
    request::logits_row(p.bindings.tensor("logits", odd)?, t, i)
}

impl rapid_family::Resident for Adapter<'_, '_, '_> {
    fn ready(&mut self, c: &Config) -> Reply<()> {
        c.live
            .set_phase("loading", "Rapid Qwen4 PLE table into RAM");
        self.owner
            .session
            .ple
            .start_direct_ram("ram".parse()?, None)
            .map_err(|e| format!("Rapid requires the Qwen4 PLE table in RAM: {e}"))?;
        let mut progress = (0, Instant::now());
        loop {
            c.available()?;
            let stats = self.owner.session.ple.tables[0].1.stats();
            if resident(stats)? {
                return Ok(());
            }
            if stats.loaded_chunks != progress.0 {
                progress = (stats.loaded_chunks, Instant::now());
                c.live.set_phase(
                    "loading",
                    format!(
                        "Qwen4 PLE RAM {}/{} chunks",
                        stats.loaded_chunks, stats.total_chunks
                    ),
                );
            } else if progress.1.elapsed().as_secs() >= 60 {
                return Err(format!(
                    "Qwen4 PLE RAM load stalled at {}/{} chunks",
                    stats.loaded_chunks, stats.total_chunks
                ));
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    fn check_sample(&self) -> Reply<()> {
        if !resident(self.owner.session.ple.tables[0].1.stats())? {
            return Err("Qwen4 PLE table lost RAM residency".into());
        }
        Ok(())
    }

    fn retire(&mut self) -> Reply<()> {
        self.owner
            .verify()
            .and_then(|_| rapid_family::retire_selected(self.owner.session.s, &mut self.free))
            .map_err(|e| e.to_string())
    }
    fn control_pages(&self) -> Option<usize> {
        Some(self.owner.session.s.free_command_pages())
    }
    fn rebind(&mut self, _: usize, _: usize) -> Reply<()> {
        let s = &mut self.owner.session;
        rapid_family::bind_selected(s.s, || Ok(s.lease.before_program()?))
            .map_err(|e| e.to_string())
    }
    fn reset(&mut self, prefix: &[i32]) -> Reply<()> {
        self.restart(prefix).map_err(|e| e.to_string())
    }
    fn forward(&mut self, ids: &[i32], pos: usize, decode: bool) -> Reply<()> {
        rapid_family::measured(|| self.evaluate(ids, pos, decode)).map_err(|e| e.to_string())
    }
    fn scores(&mut self) -> Reply<Vec<f32>> {
        let s = &mut self.owner.session;
        let (t, odd, i) = self.scores.take().ok_or("missing scored row")?;
        let at = row(s, t, odd, i).map_err(|e| e.to_string())?;
        let bytes = s.buf.read(s.s, at).map_err(|e| e.to_string())?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .map(crate::fp8::bf16_to_f32)
            .collect())
    }
}

// TODO(rusty-bends-overhaul): every chunk and byte must be in RAM with no disk fallback or corrupt chunks.
fn resident(s: crate::engine::qwen4_ple::PleLookupStats) -> Reply<bool> {
    if s.total_chunks == 0 || s.total_bytes == 0 || s.corrupt_chunks != 0 || s.disk_rows != 0 {
        return Err(format!(
            "Qwen4 PLE requires an intact RAM table with zero disk lookups: {s:?}"
        ));
    }
    Ok(s.loaded_chunks == s.total_chunks && s.loaded_bytes == s.total_bytes)
}

#[test]
fn rapid_requires_full_ple_residency() {
    use crate::engine::qwen4_ple::PleLookupStats as Stats;
    let full = Stats {
        total_chunks: 2,
        loaded_chunks: 2,
        loaded_bytes: 10,
        total_bytes: 10,
        ..Default::default()
    };
    assert_eq!(resident(full), Ok(true));
    assert_eq!(
        resident(Stats {
            loaded_chunks: 1,
            ..full
        }),
        Ok(false)
    );
    assert_eq!(
        resident(Stats {
            loaded_bytes: 9,
            ..full
        }),
        Ok(false)
    );
    assert!(resident(Stats {
        disk_rows: 1,
        ..full
    })
    .is_err());
    assert!(resident(Stats {
        corrupt_chunks: 1,
        ..full
    })
    .is_err());
    assert!(resident(Stats::default()).is_err());
}

#[test]
fn rapid_control_lowers_serving_prompt_and_step_with_the_same_companions() -> Result<()> {
    let spec = crate::engine::qwen4::tests::spec_35b();
    let (input, n) = request::prompt_block(&[1; 31], 0, 4096, &[32, 64], true, None, 4096)?;
    assert_eq!(n, 31);
    for (t, index) in [(input.len(), n - 1), (1, 0)] {
        let p = RowsPlan::build_replay_ctx(&spec, t as u64, 4096)?;
        let ([model, scratch, id_lines, storage], _) = step_spans(&p, ROUTE_ARENA, false)?;
        for odd in [false, true] {
            let b = Bound {
                p: &p,
                b: p.bind(model, scratch)?,
                odd,
                id_lines,
                prefill_commit: false,
            };
            let scores = b.b.tensor("logits", odd)?;
            let last = request::logits_row(scores, t, index)?;
            assert_eq!(
                last.address() - scores.address(),
                (index * 2 * VOCAB) as u64
            );
            let lower = || b.lower_paired(storage, Reach::whole(&p));
            let native = lower()?;
            let rapid = rapid_family::recording(|| rapid_family::control(n, 0, lower))?;
            assert!(!native.ops.is_empty());
            assert_eq!(rapid.labels, native.labels);
            assert_eq!(rapid.pairs, native.pairs);
            assert_eq!(rapid.published, native.published);
            assert_eq!(rapid.stock, native.stock);
            assert_eq!(rapid.recurrences, native.recurrences);
            assert_eq!(rapid.ops.len(), native.ops.len());
            for (a, b) in rapid.ops.iter().zip(&native.ops) {
                match (a, b) {
                    (Work::Routed(_, n), Work::Routed(_, m)) => assert_eq!(n, m),
                    (Work::Kernel(p, _, x), Work::Kernel(q, _, y)) => {
                        assert_eq!((p.file, x), (q.file, y));
                        assert_eq!(a.operands(), b.operands());
                    }
                    (Work::Matrix(_), Work::Matrix(_)) => {
                        assert_eq!(a.stock(), b.stock());
                        assert_eq!(a.operands(), b.operands());
                    }
                    _ => panic!("different operation in the control"),
                }
            }
        }
    }
    Ok(())
}
