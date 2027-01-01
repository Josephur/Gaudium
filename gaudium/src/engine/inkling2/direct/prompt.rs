//! Prompt tiles on Direct: the family's tile graphs (embedding, one graph per
//! application kind, final mix, one-row head), each bound per use.
//!
//! An application graph names its tensors generically (`x_in`, `S0..S3`, `L_*`, `A_*`, ...).
//! [`slot`] says where each one lives for application `a`: a row buffer of the tile (the
//! wiring's sources, as `source_buffers_keep` assigns them to buffers), one of the stand-in rows
//! for an unused state input, or a persistent buffer of the plan under the layer's and the
//! application's own names. The tensors only one graph reads (scores, dequantised experts and the
//! like) live in the shared scratch area ([`super::plan::prompt_scratch`]).

use super::runtime::PromptKey;
use crate::engine::inkling2::{IkDims, IkKind, IK_MAX_STATES, PF_DUMMIES, SECOND_HALF};
use std::ops::Range;
use std::time::Duration;

/// Where one graph tensor of a prompt tile lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Slot {
    /// A persistent buffer of the plan by its own name.
    Named(String),
    /// The row buffer of wiring source `s` (0: the embedded rows; `a + 1`: application `a`'s
    /// output).
    Src(usize),
    /// Stand-in row `i` for a state input the application leaves unused.
    Dummy(usize),
    /// The final mix's rows.
    Final,
    /// One row of the final mix's rows, the head's input.
    FinalRow(u64),
    /// The tile's token ids.
    Ids,
    /// The tile's first position.
    Cursor,
    /// The first position of its second half.
    SecondHalf,
}

fn index(name: &str, prefix: char) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?;
    (rest.len() == 1).then(|| rest.parse().ok()).flatten()
}

/// The kind of application `a`.
pub(crate) fn kind(d: &IkDims, a: usize) -> IkKind {
    let app = d.apps[a];
    IkKind { sliding: app.sliding, msgs: app.msgs, expert_fmt: d.routed.then(|| d.layer_fmt[app.layer]) }
}

/// Where tensor `name` of application `a`'s graph lives.
// TODO(proof #1217): A_out (source a + 1) never shares a row buffer with a source the
// application reads, and every state input past the wiring's states gets its own stand-in row.
pub(crate) fn slot(d: &IkDims, a: usize, name: &str) -> Result<Slot, String> {
    let w = &d.wires[a];
    let states = IK_MAX_STATES as usize;
    Ok(match name {
        "x_in" => Slot::Src(w.x_in),
        "A_out" => Slot::Src(a + 1),
        "cursor" => Slot::Cursor,
        SECOND_HALF => Slot::SecondHalf,
        "ph" => Slot::Src(w.msg_prev.ok_or_else(|| format!("application {a} has no previous pass"))?),
        n if index(n, 'S').is_some_and(|i| i < states) => {
            let i = index(n, 'S').unwrap_or(0);
            w.attn_states.get(i).map_or(Slot::Dummy(i), |&s| Slot::Src(s))
        }
        n if index(n, 'P').is_some_and(|i| i < states) => {
            let i = index(n, 'P').unwrap_or(0);
            w.msg_states.get(i).map_or(Slot::Dummy(states + i), |&s| Slot::Src(s))
        }
        n if n.starts_with("L_") => Slot::Named(format!("L{}_{}", d.apps[a].layer, &n[2..])),
        n if n.starts_with("A_") => Slot::Named(format!("A{a}_{}", &n[2..])),
        n => Slot::Named(n.to_string()),
    })
}

/// Where tensor `name` of the embedding graph lives.
pub(crate) fn embed_slot(name: &str) -> Slot {
    match name {
        "ids" => Slot::Ids,
        "x0" => Slot::Src(0),
        n => Slot::Named(n.to_string()),
    }
}

/// Where tensor `name` of the final mix lives.
pub(crate) fn final_slot(d: &IkDims, name: &str) -> Slot {
    let fin = d.fin_states();
    match name {
        "x_in" => Slot::Src(d.n_apps),
        "h_final" => Slot::Final,
        n => match index(n, 'S') {
            Some(i) if i < IK_MAX_STATES as usize => fin.get(i).map_or(Slot::Dummy(i), |&s| Slot::Src(s)),
            _ => Slot::Named(n.to_string()),
        },
    }
}

/// Where tensor `name` of the head lives, reading row `row` of the final rows.
pub(crate) fn head_slot(name: &str, row: u64) -> Slot {
    match name {
        "h_in" => Slot::FinalRow(row),
        n => Slot::Named(n.to_string()),
    }
}

/// Which of the `cached` uses (each with when it ran last) to release so that `keys[next]` can be
/// prepared, when `keys[..ran]` ran and `keys[ran..next]` are prepared and wait to run: of those this
/// tile does not use the one that ran longest ago (the tile before it is of the same prompt, and a short
/// prompt has the widths of the last one again), else the
/// latest one that ran (every tile runs the same order, so it is needed last), else, with nothing
/// waiting, the last one of the tile. None: what waits has to run first.
// TODO(proof #1217): the victim is cached and is not in keys[ran..=next].
pub(super) fn victim(cached: &[(PromptKey, u64)], keys: &[PromptKey], ran: usize, next: usize) -> Option<PromptKey> {
    let held = |k: &&PromptKey| cached.iter().any(|c| c.0 == **k);
    let later = keys.get(next + 1..).filter(|_| ran == next).unwrap_or_default();
    let stale = cached.iter().filter(|c| !keys.contains(&c.0)).min_by_key(|c| (c.1, c.0)).map(|c| &c.0);
    stale.or_else(|| keys[..ran].iter().rev().find(held)).or_else(|| later.iter().rev().find(held)).copied()
}

/// Whether the decode step that ran longest ago, at `step`, goes before a program of the prompt, where `stale` is when the
/// oldest program ran that this tile does not use. With several lanes the older of the two goes. One lane keeps its steps
/// for the next reply until the tile has nothing else to give but its own programs: each of those is prepared again in
/// every tile that follows, a step once.
// TODO(proof #1217): a lane alone releases no step while a program is left that its tile does not use.
pub(super) fn step_goes(lanes: usize, step: u64, stale: Option<u64>) -> bool {
    stale.is_none_or(|used| lanes > 1 && step < used)
}

/// Which of the programs `held` (each with when it ran last and the command bytes it takes) to release
/// for one free run of `need` bytes: neighbours with none of `fixed` between them, those that ran
/// longest ago, and the fewest of them. None: no run is that long.
// TODO(proof #1217): the bytes from the first program of the result to the last hold no
// other program of held or fixed, and are at least need.
pub(super) fn neighbours<K: Copy>(held: &[(K, u64, Range<u64>)], fixed: &[Range<u64>], need: u64) -> Option<Vec<K>> {
    let mut at: Vec<(&Range<u64>, Option<(K, u64)>)> = held.iter().map(|(k, used, r)| (r, Some((*k, *used)))).chain(fixed.iter().map(|r| (r, None))).collect();
    at.sort_by_key(|a| a.0.start);
    let runs = at.split(|a| a.1.is_none()).flat_map(|run| {
        (0..run.len()).filter_map(move |i| {
            let j = run[i..].iter().position(|a| a.0.end - run[i].0.start >= need)?;
            Some(&run[i..=i + j])
        })
    });
    let of = |run: &[(&Range<u64>, Option<(K, u64)>)]| run.iter().filter_map(|a| a.1).collect::<Vec<_>>();
    runs.min_by_key(|run| (of(run).iter().map(|a| a.1).max(), run.len())).map(|run| of(run).into_iter().map(|a| a.0).collect())
}

/// What a load, or a part of a request, prepared and released.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Programs {
    /// Graph uses prepared.
    pub made: u64,
    /// Those of them that had been prepared before.
    pub again: u64,
    /// Graph uses released to make room.
    pub gone: u64,
    pub spent: Duration,
}

impl Programs {
    // TODO(proof #1217): again <= made, and the counts of the parts of a load sum up to its own.
    pub fn add(&mut self, more: Self) {
        self.made += more.made;
        self.again += more.again;
        self.gone += more.gone;
        self.spent += more.spent;
    }

    /// What came since `before`, an earlier count of the same load.
    pub fn since(self, before: Self) -> Self {
        Self { made: self.made - before.made, again: self.again - before.again, gone: self.gone - before.gone, spent: self.spent - before.spent }
    }
}

impl std::fmt::Display for Programs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} prepared ({} of them again), {} released, {:.0} ms", self.made, self.again, self.gone, self.spent.as_secs_f64() * 1e3)
    }
}

/// Stand-in rows a tile keeps (attention and message states).
pub(crate) const DUMMIES: usize = PF_DUMMIES;
const _: () = assert!(PF_DUMMIES >= 2 * IK_MAX_STATES as usize);

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt whose tiles do not fit beside the steps of earlier replies takes their place once, and prepares no
    /// program of its own twice. While only steps of its own depth and programs of other tiles are there, those go.
    #[test]
    fn a_tile_takes_the_place_of_old_steps_and_not_its_own() {
        assert!(step_goes(1, 7, None) && !step_goes(1, 1, Some(2)) && !step_goes(1, 2, Some(1)));
        assert!(step_goes(2, 7, None) && step_goes(2, 1, Some(2)) && !step_goes(2, 2, Some(1)));
        // 6 programs a tile, room for 8, 5 held by steps, 4 tiles
        let keys: Vec<PromptKey> = (0..6).map(|a| PromptKey::App(a, 1024, 0)).collect();
        for steps_go in [true, false] {
            let (mut steps, mut held, mut made) = (5usize, Vec::<(PromptKey, u64)>::new(), 0);
            for tile in 0..4u64 {
                let mut ran = 0;
                for next in 0..keys.len() {
                    while !held.iter().any(|h| h.0 == keys[next]) {
                        if steps + held.len() < 8 {
                            held.push((keys[next], tile));
                            made += 1;
                        } else if steps_go && steps > 0 && step_goes(1, 0, None) {
                            steps -= 1;
                        } else if let Some(old) = victim(&held, &keys, ran, next) {
                            held.retain(|h| h.0 != old);
                        } else {
                            ran = next;
                        }
                    }
                }
            }
            assert_eq!((made == keys.len(), steps), if steps_go { (true, 2) } else { (false, 5) });
        }
    }

    #[test]
    fn a_step_takes_the_place_of_the_fewest_neighbours() {
        let key = |a| PromptKey::App(a, 256, 1);
        let held: Vec<_> = [0..10, 10..20, 30..70, 70..80, 90..95].into_iter().enumerate().map(|(i, r)| (key(i), 0, r)).collect();
        let of = |fixed: &[Range<u64>], need| neighbours(&held, fixed, need);
        assert_eq!(of(&[], 40), Some(vec![key(2)]));
        // (what no program holds between two neighbours counts too)
        assert_eq!(of(&[], 60), Some(vec![key(1), key(2)]));
        // a program that stays ends a run
        assert_eq!(of(&[20..25], 60), Some(vec![key(2), key(3), key(4)]));
        assert_eq!((of(&[20..25], 50), of(&[20..25, 80..85], 60), of(&[], 96)), (Some(vec![key(2), key(3)]), None, None));
        // the ones that ran last stay
        let held: Vec<_> = [(0..40, 7), (40..60, 3), (60..80, 5)].into_iter().enumerate().map(|(i, (r, used))| (key(i), used, r)).collect();
        assert_eq!((neighbours(&held, &[], 20), neighbours(&held, &[], 40)), (Some(vec![key(1)]), Some(vec![key(1), key(2)])));
    }

    #[test]
    fn eviction_never_takes_a_program_that_still_has_to_run() {
        let keys: Vec<_> = (0..5).map(|a| PromptKey::App(a, 256, 1)).collect();
        let old = PromptKey::App(9, 256, 1);
        let victim = |cached: &[PromptKey], keys: &[PromptKey], ran, next| super::victim(&cached.iter().map(|&k| (k, 0)).collect::<Vec<_>>(), keys, ran, next);
        assert_eq!(victim(&[keys[0], keys[1], old], &keys, 1, 2), Some(old));
        // The latest that ran goes first; what waits to run stays.
        assert_eq!(victim(&[keys[0], keys[1], keys[2], keys[4]], &keys, 2, 3), Some(keys[1]));
        assert_eq!(victim(&[keys[2], keys[4]], &keys, 2, 3), None);
        // Nothing waits and nothing that ran is left: the tile's last one is prepared again later.
        assert_eq!(victim(&[keys[3], keys[4]], &keys, 2, 2), Some(keys[4]));
        assert_eq!(victim(&[], &keys, 2, 2), None);
        assert_eq!(victim(&[old], &[], 0, 0), Some(old));
    }

    /// Short prompts of two tile widths behind a long chat: they take the room of the chat's programs, not
    /// each other's.
    // TODO(proof #1217): uses that fit together with nothing else are prepared once while only
    // they run.
    #[test]
    fn a_prompt_of_two_widths_is_prepared_once() {
        let tile = |t, nch| -> Vec<_> { (0..12).map(|a| PromptKey::App(a, t, if a % 6 == 5 { nch } else { 0 })).collect() };
        let (wide, tail) = (tile(128, 1), tile(64, 1));
        // (as the runtime does it, one page a use)
        let run = |held: &mut Vec<(PromptKey, u64)>, count: &mut Programs, keys: &[PromptKey], now: u64, room: usize| {
            for i in 0..keys.len() {
                if held.iter().all(|h| h.0 != keys[i]) {
                    if held.len() == room {
                        let old = super::victim(held, keys, 0, i).unwrap();
                        held.retain(|h| h.0 != old);
                        count.gone += 1;
                    }
                    held.push((keys[i], now - 1));
                    count.made += 1;
                }
            }
            held.iter_mut().filter(|h| keys.contains(&h.0)).for_each(|h| h.1 = now);
        };
        let (mut held, mut now) = (vec![], 0);
        let mut request = |tiles: &[&[PromptKey]], room| {
            let mut count = Programs::default();
            for keys in tiles {
                now += 1;
                run(&mut held, &mut count, keys, now, room);
            }
            (count.made, count.gone)
        };
        let chat: Vec<_> = [1, 2, 4, 8].map(|nch| tile(128, nch)).into();
        let chat: Vec<&[PromptKey]> = chat.iter().map(|k| k.as_slice()).collect();
        assert_eq!(request(&chat, 24), (18, 0));
        // (the chat's four longer contexts make room, two of its first one's have to come back)
        let short = [wide.as_slice(), tail.as_slice()];
        assert_eq!(request(&short, 24), (12, 6));
        for _ in 0..3 {
            assert_eq!(request(&short, 24), (0, 0));
        }
    }

    #[test]
    fn the_programs_of_a_part_are_the_difference() {
        let (mut a, b) = (Programs { made: 5, again: 1, gone: 2, spent: Duration::from_millis(30) }, Programs { made: 2, again: 2, gone: 0, spent: Duration::from_millis(12) });
        let before = a;
        a.add(b);
        assert_eq!((a.since(before), a.since(a)), (b, Programs::default()));
        assert_eq!(a.to_string(), "7 prepared (3 of them again), 2 released, 42 ms");
    }
    use crate::engine::inkling2::direct::{lower, plan};
    use crate::engine::inkling2::{
        build_embed_graph, build_final_graph, build_head_graph, packer::IkExpertFmt, tests::mini, try_build_app_graph,
        IK_CHUNK,
    };

    /// Every tensor a prompt graph keeps outside its scratch has a home: a row of the tile or a
    /// buffer the step's plan holds, at least as large as the graph's view; and a weight is read
    /// in one layout by every graph.
    #[test]
    fn every_prompt_tensor_binds_to_the_plan_or_a_row() {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), plan::MAX_TILE).unwrap().with_routed(true, fmts).with_pieces();
        let max_ctx = 4 * IK_CHUNK;
        let p = plan::build(&d, max_ctx, plan::MAX_TILE).unwrap();
        let step = plan::step_lower(&crate::engine::inkling2::try_build_step_graph(&d, max_ctx, 4, 1, &[]).unwrap()).unwrap();
        let row = 2 * d.hid * plan::MAX_TILE;
        let check = |l: &lower::Lowered, at: &dyn Fn(&str) -> Slot| {
            for b in l.buffers.iter().filter(|b| b.persistent) {
                match at(&b.name) {
                    Slot::Named(n) => {
                        let have = *p.buffers.get(&n).unwrap_or_else(|| panic!("{} -> {n}: not in the plan", b.name));
                        assert!(have >= b.bytes, "{} -> {n}: {have} < {}", b.name, b.bytes);
                    }
                    Slot::Src(_) | Slot::Dummy(_) | Slot::Final => assert!(b.bytes <= row, "{}", b.name),
                    Slot::FinalRow(_) => assert_eq!(b.bytes, 2 * d.hid, "{}", b.name),
                    Slot::Ids => assert!(b.bytes <= 4 * plan::MAX_TILE),
                    Slot::Cursor | Slot::SecondHalf => assert_eq!(b.bytes, 4),
                }
            }
            for op in &l.ops {
                if let lower::Work::Matrix(m) = op.work {
                    let w = &l.buffers[op.inputs[1].buffer];
                    if let (g2cf_mme_desc::BLayout::Nk, true, Slot::Named(n)) = (m.b, w.persistent, at(&w.name)) {
                        assert!(!step.transposed.contains_key(&n), "{} -> {n}: read as [N, K] here, stored [K, N]", w.name);
                    }
                }
            }
            for (w, nk) in &l.transposed {
                if let Slot::Named(n) = at(w) {
                    assert_eq!(step.transposed.get(&n), Some(nk), "{w} -> {n} read as [K, N] here only");
                }
            }
        };
        for t in [plan::MAX_TILE, 32, 8] {
            check(&plan::prompt_lower(&build_embed_graph(&d, t, &[])).unwrap(), &embed_slot);
            check(&plan::prompt_lower(&build_final_graph(&d, t, &[])).unwrap(), &|n| final_slot(&d, n));
            for a in 0..d.n_apps {
                let g = try_build_app_graph(&d, kind(&d, a), t, max_ctx, 4, &[]).unwrap();
                check(&plan::prompt_lower(&g).unwrap(), &|n| slot(&d, a, n).unwrap());
            }
        }
        check(&plan::prompt_lower(&build_head_graph(&d, &[])).unwrap(), &|n| head_slot(n, 0));
    }
}
