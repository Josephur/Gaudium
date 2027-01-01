//! The checkpoint's block drafter (`mtp.safetensors`) on Direct: its graphs, as [`mtp`] builds them,
//! and where their tensors live.
//!
//! A drafting step is one submission of three graphs, the last two of them one program. The *block* drafts `block - 1` tokens behind
//! the last one and leaves all of them in the step's `ids`. The *check* is the decode step over those
//! `block` rows: its picks are the tokens a step of one row makes, for as long as the drafts agree
//! with them. The *context* turns four hidden states of the checked rows into the drafter's own keys
//! and values. Rows behind the last kept draft are written too: they lie at or past the next
//! position, which nothing reads before they are written again.
//!
//! A prompt tile ends with the same context graph over its rows, so the drafter is ready behind
//! every prompt, one that starts from kept rows too.

use super::lower::{self, Lowered};
use super::plan::Plan;
use super::prompt::Slot;
use crate::engine::direct_experts::pieces;
use crate::engine::inkling2::{
    ik_graph, ik_linear,
    mtp::{self, MtpConfig, MtpGeom, MtpPacker, MtpTap, StMtp, MTP_FILE},
    IkDims,
};
use crate::engine::shared::spec::length;
use crate::graph::{DataType, GraphBuilder};
use crate::safetensors::SafetensorsStore;
use g2cf_exec::arena::Span;
use std::collections::BTreeMap;
use std::path::Path;

type Result<T> = std::result::Result<T, String>;

/// The draft counts of a load that is asked for none: checks of 8, 4 and 2 rows. A check step reads up
/// to eight experts a row, so one of fewer rows is much cheaper.
pub(super) const COUNTS: [u64; 3] = crate::engine::inkling2::DIRECT_MTP_WIDTHS;

/// The rows of the step that a lane takes alone with `drafts` drafts: those of the narrowest expert pass with one for
/// its token and one for each draft. A step is priced, prepared, run and charged with these rows, so a count between
/// two passes, such as 5, costs what the wider one does (#1534). A count that no pass has room for keeps rows of its
/// own, which no program can be made for.
// `cover` is proved as `draft_tokens.rt` has it.
pub(super) fn step_rows(drafts: u64) -> u64 {
    let rows = drafts.saturating_add(1);
    length::cover(&pieces::WIDTHS, rows).unwrap_or(rows)
}

/// Rows of the unembedding one run of the fold multiplies: its products fit one completion window.
pub(super) const FOLD_ROWS: u64 = 32768;

/// The drafter in the folder of a checkpoint, checked against the model.
pub(super) fn of_checkpoint(dir: &Path, d: &IkDims) -> Result<MtpConfig> {
    if !dir.join(MTP_FILE).is_file() {
        return Err(format!("Inkling 2 Direct drafts with the checkpoint's own drafter, and {} has no {MTP_FILE}", dir.display()));
    }
    let text = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("read config.json: {e}"))?;
    let c = MtpConfig::from_config_json(&text)?;
    c.check_target(d)?;
    if c.block != 8 || c.nkv != d.nkv {
        return Err(format!("Inkling 2 Direct runs drafters of 8-row blocks and the model's {} K/V heads, not {} and {}", d.nkv, c.block, c.nkv));
    }
    Ok(c)
}

/// `d` with its drafter `c`: the prompt tiles keep the rows the drafter reads.
pub(super) fn with(mut d: IkDims, c: MtpConfig) -> Result<IkDims> {
    d.keep_srcs = c.check_target(&d)?.iter().filter_map(|t| if let MtpTap::Source(s) = t { Some(*s) } else { None }).collect();
    d.drafter = Some(c);
    Ok(d)
}

/// The drafter's geometry in a load of `d` at `max_ctx` positions with prompt tiles of `tile` rows.
// TODO(proof #1217): the ring holds the window beside the widest pass that writes it.
pub(super) fn geom(d: &IkDims, max_ctx: u64, tile: u64) -> Result<Option<MtpGeom>> {
    let Some(c) = &d.drafter else { return Ok(None) };
    let mut g = MtpGeom::new(c.clone(), d, max_ctx, tile.max(c.block))?;
    g.checks = true;
    Ok(Some(g))
}

/// Whether `name` is a tensor one drafter graph alone knows. The others are weights, states, what
/// the host writes, and the rows the next block's recurrent head starts from.
fn private(name: &str) -> bool {
    let name = super::plan::of(name).1;
    name.starts_with("mt_") && !matches!(name, "mt_anchor" | "mt_fidx" | "mt_ctl" | "mt_c3")
}

fn lowered(g: &GraphBuilder) -> Result<Lowered> {
    lower::lower_with(g, &private)
}

/// The block over `nch` chunks of the context, for a step that checks `rows` rows of each of `lanes`.
pub(super) fn block(g: &MtpGeom, nch: u64, rows: u64, lanes: usize) -> Result<Lowered> {
    lowered(&mtp::build_short_block_graph(g, nch, rows - 1, lanes))
}

/// The context of `rows` rows.
pub(super) fn context(g: &MtpGeom, rows: u64) -> Result<Lowered> {
    lowered(&mtp::build_ctx_graph(g, rows, &[]))
}

/// The step of `rows` rows that a lane of load `p` takes alone over `nch` chunks, and the context of its rows
/// behind it in the same program: as one of its own the context held up every step by a launch (#716).
pub(super) fn step(g: &MtpGeom, d: &IkDims, p: &Plan, nch: u64, rows: u64) -> Result<Lowered> {
    super::plan::lane_lower(d, p, nch, rows)?.then(context(g, rows)?)
}

/// The fold of `rows` rows of the unembedding with the recurrent head's output map.
pub(super) fn fold(g: &MtpGeom, rows: u64) -> Result<Lowered> {
    let mut gb = ik_graph(format!("g_ikd_fold_T{rows}"), &[]);
    let u = gb.add_persistent_tensor("W_head", DataType::Bf16, &[g.c.hid, rows]);
    let _ = ik_linear(&mut gb, u, "mtw_howT", g.c.hid, g.c.rank, rows, "mtw_fold");
    lowered(&gb)
}

/// The windows of [`fold`] over `total` rows.
// TODO(proof #1217): the windows partition 0..total in order.
pub(super) fn windows(total: u64) -> impl Iterator<Item = std::ops::Range<u64>> {
    (0..total).step_by(FOLD_ROWS as usize).map(move |r| r..(r + FOLD_ROWS).min(total))
}

/// The application behind tap `name` of a context graph.
fn tap(g: &MtpGeom, d: &IkDims, name: &str) -> Option<MtpTap> {
    let j: usize = name.strip_prefix("mti_tap")?.parse().ok()?;
    g.c.check_target(d).ok()?.get(j).copied()
}

/// Where a tensor of the context graph of a prompt tile lives.
pub(super) fn tile_slot(g: &MtpGeom, d: &IkDims, name: &str) -> Slot {
    match tap(g, d, name) {
        Some(MtpTap::Source(s)) => Slot::Src(s),
        Some(MtpTap::Final) => Slot::Final,
        None if name == "mti_ccur" => Slot::Cursor,
        None => Slot::Named(name.to_string()),
    }
}

/// The step buffer that holds tensor `name` of a drafter graph behind a step.
pub(super) fn step_name(g: &MtpGeom, d: &IkDims, name: &str) -> String {
    match tap(g, d, name) {
        Some(t) => t.step_name(),
        None if name == "mti_ccur" => "cursor".into(),
        None => name.to_string(),
    }
}

/// The step's tensors whose rows the drafter's context reads.
pub(super) fn step_taps(d: &IkDims) -> Vec<String> {
    let taps = d.drafter.as_ref().and_then(|c| c.check_target(d).ok());
    taps.into_iter().flatten().map(MtpTap::step_name).collect()
}

/// The buffers of `l` behind a step; those of a context begin at row `row` of the step's.
// TODO(proof #1217): the rows a context of a lane reads are that lane's of the step.
pub(super) fn step_names(g: &MtpGeom, d: &IkDims, l: &Lowered, bufs: &BTreeMap<String, Span>, row: u64) -> Result<BTreeMap<String, Span>> {
    let of = l.buffers.iter().filter(|b| b.persistent);
    of.map(|b| {
        let n = step_name(g, d, &b.name);
        let all = *bufs.get(&n).ok_or_else(|| format!("{}: no buffer {n}", b.name))?;
        let at = if tap(g, d, &b.name).is_some() { all.subspan(row * 2 * d.hid, b.bytes).map_err(|e| e.to_string())? } else { all };
        Ok((b.name.clone(), at))
    })
    .collect()
}

/// `unembed . hidden_out.b`, the part of every bias row that depends on no token: `head` is the
/// unembedding (`[rows, hid]` BF16), `b` the bias. The host adds each row in one order, so every load
/// makes the same bits.
fn head_bias(head: &[u8], b: &[u8]) -> Result<Vec<u8>> {
    let f = |v: &[u8]| -> Vec<f32> { v.as_chunks::<2>().0.iter().map(|&x| crate::fp8::bf16_to_f32(u16::from_le_bytes(x))).collect() };
    let b = f(b);
    let (row, threads) = (2 * b.len(), std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 16));
    let part = (head.len() / row).div_ceil(threads) * row;
    let dot = |r: &[u8]| -> [u8; 2] {
        let mut sums = [0f32; 16];
        for (x, y) in r.chunks_exact(32).zip(b.chunks_exact(16)) {
            for (i, s) in sums.iter_mut().enumerate() {
                *s += crate::fp8::bf16_to_f32(u16::from_le_bytes([x[2 * i], x[2 * i + 1]])) * y[i];
            }
        }
        crate::fp8::f32_to_bf16_rne(sums.iter().sum()).to_le_bytes()
    };
    crate::threads::scope_result(|s| {
        let parts: Vec<_> = head.chunks(part).map(|p| s.spawn(move || p.chunks_exact(row).flat_map(dot).collect::<Vec<u8>>())).collect();
        let mut bytes = Vec::new();
        for part in parts {
            let part = crate::threads::wait_or_unwind(part)?;
            bytes.extend(part);
        }
        Ok(bytes)
    })
}

/// The file of the drafter in the folder of a checkpoint, every header in it checked.
pub(super) fn file(dir: &Path) -> Result<SafetensorsStore> {
    SafetensorsStore::open_file(dir.join(MTP_FILE)).map_err(|e| format!("open the drafter: {MTP_FILE}: {e}"))
}

/// The drafter's weights `names` with their bytes, as the graphs read them. `head`: the packed
/// unembedding. What [`fold`] makes is left out.
pub(super) fn weights(store: &SafetensorsStore, g: &MtpGeom, names: &[&str], head: &[u8], put: &mut dyn FnMut(&str, Vec<u8>) -> Result<()>) -> Result<()> {
    let source = StMtp(store);
    let packer = MtpPacker::new(&source, g);
    for &name in names {
        match packer.pack(name)? {
            Some(v) => put(name, v)?,
            None if name == "mtw_bf" => {
                let b = packer.pack("mtw_hob")?.ok_or("a drafter without the bias of its output map")?;
                put(name, head_bias(head, &b)?)?;
            }
            None => (),
        }
    }
    Ok(())
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::{pace::Pace, plan, reuse};
    use super::*;
    use crate::engine::shared::spec::{DraftBudget, StepClock, Trials};
    use crate::engine::inkling2::{direct::lower::Work, mtp::tests::MTP_JSON, packer::IkExpertFmt, tests::mini, IK_CHUNK};

    /// The Mini with its drafter.
    pub(in crate::engine::inkling2::direct) fn drafting(fp8: bool) -> IkDims {
        windowed(fp8, 1024)
    }

    /// The same with a drafter whose windowed layers see `window` positions.
    pub(in crate::engine::inkling2::direct) fn windowed(fp8: bool, window: u64) -> IkDims {
        let fmts = (0..24).map(|l| if l % 6 == 5 { IkExpertFmt::W8 } else { IkExpertFmt::W4 }).collect();
        let d = IkDims::from_spec(&mini(), plan::MAX_TILE).unwrap().with_routed(true, fmts).with_pieces().with_fp8_banks(fp8);
        with(d, MtpConfig { window, ..MtpConfig::from_config_json(MTP_JSON).unwrap() }).unwrap()
    }

    /// One count is fixed; between several a step may also draft nothing, and does where a plain step
    /// makes more tokens a millisecond.
    #[test]
    fn a_request_chooses_its_drafts_by_acceptance_and_time() {
        assert!(DraftBudget::new(&[]).is_none());
        for nch in [1, 48] {
            for (counts, kept, want) in [(&COUNTS[..], 7, 7), (&COUNTS[..], 0, 0), (&[7][..], 0, 7)] {
                let (mut b, mut pace) = (DraftBudget::new(counts).unwrap(), Pace::default());
                let took = |k: u64| [12.0, 17.0, 21.0, 28.0][(k + 1).ilog2() as usize];
                for _ in 0..40 {
                    let k = pace.drafts(Some(&b), 7, 1000, &|_| (true, nch));
                    assert!(k == 0 || counts.contains(&k));
                    let price = pace.charge(k + 1, [nch; 2], took(k));
                    b.saw(k, kept.min(k as usize), Some(price));
                }
                // (a trial may fall on this very step)
                b.saw(want, kept.min(want as usize), None);
                assert_eq!(pace.drafts(Some(&b), 7, 1000, &|_| (true, nch)), want, "{counts:?}, {kept} kept, {nch} chunks");
                assert_eq!(pace.drafts(Some(&b), 0, 1000, &|_| (true, nch)), 0, "a step without room for a draft");
                // a step that is not prepared must win its preparation back in the tokens left
                if counts.len() > 1 && kept == 7 {
                    assert_eq!([4, 1000].map(|left| Pace::default().drafts(Some(&b), 7, left, &|n| (n == 0, 1))), [0, 7]);
                }
            }
        }
    }

    /// A reply enters a context length where no step is prepared just when its first drafts have failed, and its text
    /// keeps them all from there on. At the true price of a step the balance does not pay for one more try before, and
    /// behind the boundary there was none: code at 65,522 tokens took plain steps to its end (#1534). A trial that may
    /// have its programs prepared finds the drafts again, within the budget.
    #[test]
    fn a_reply_whose_first_drafts_failed_drafts_again_behind_a_boundary() {
        // (as measured: milliseconds of 1 to 8 rows at 16 and 24 chunks. Fourteen tokens are left of the first)
        let ms = |nch: u64, rows: u64| [[9.37, 12.9, 15.5, 22.57], [10.03, 14.0, 17.57, 23.84]][usize::from(nch > 16)][rows.ilog2() as usize];
        // The milliseconds of 256 tokens, and the steps without drafts, where the first steps keep `starts`.
        let reply = |b: DraftBudget, starts: &[usize]| {
            let (mut b, mut pace) = (b, Pace::default());
            // the same prompt was answered without drafts before, and a step of 8 rows ran there
            for (nch, rows) in [(16, 1), (24, 1), (16, 8)] {
                (0..3).for_each(|_| pace.took(1, nch, rows, ms(nch, rows)));
            }
            let mut ready = std::collections::BTreeSet::from([(16, 8)]);
            let (mut made, mut spent, mut charged, mut plain, mut steps) = (1usize, 0.0, 0.0, 0, 0);
            while made < 256 {
                let at = |n: u64| (if made as u64 + step_rows(n) > 15 { 24 } else { 16 }, step_rows(n));
                let here = |n: u64| if at(n).0 == 16 { 16 - made - step_rows(n) as usize } else { usize::MAX };
                let n = if b.tries() { pace.tries(&b, 7, 256 - made, &|n| (ready.contains(&at(n)), at(n).0, here(n))) } else { pace.drafts(Some(&b), 7, 256 - made, &|n| (ready.contains(&at(n)), at(n).0)) };
                let (nch, rows) = at(n);
                let quote = pace.quote(&b, &|n| (true, at(n).0));
                let mut prepared = 0.0;
                if ready.insert((nch, rows)) {
                    pace.prepared(nch, rows, 80.0);
                    prepared = if n > 0 { 80.0 } else { 0.0 };
                }
                let took = pace.charge(rows, [nch, at(0).0], ms(nch, rows));
                let kept = starts.get(steps).copied().unwrap_or(7).min(n as usize).min(255 - made);
                b.saw_by(n, kept, took, quote, StepClock { ms: ms(nch, rows), prepared });
                (made, steps, plain) = (made + kept + 1, steps + 1, plain + usize::from(n == 0));
                (spent, charged) = (spent + ms(nch, rows), charged + took.ms / took.plain);
                assert!(charged - (made - 1) as f64 <= DraftBudget::limit(charged) + b.lent() && b.lent() <= Trials::LOAN, "{charged} for {made}, {} lent", b.lent());
            }
            (spent, plain)
        };
        for (counts, starts, most) in [(&[6, 4][..], &[1, 1, 0][..], 16), (&[5, 2], &[0, 0, 0], 16), (&[5, 2], &[1, 0, 0], 64), (&COUNTS, &[0, 0, 0], 56)] {
            let of = || DraftBudget::new(counts).unwrap();
            let ((stuck, never), (back, plain)) = (reply(of(), starts), reply(of().trying(), starts));
            assert!(never >= 250, "{counts:?} behind {starts:?} without a trial: {never} plain steps, {stuck} ms");
            assert!(plain <= most && back < 0.7 * stuck, "{counts:?} behind {starts:?}: {plain} plain steps, {back} ms against {stuck}");
            // a text that is good from its first step has the same steps, or longer ones
            assert!(reply(of().trying(), &[]).0 <= reply(of(), &[]).0, "{counts:?}");
        }
    }

    // How many of 7 drafts each token of two replies kept that a card wrote behind code of 32,754 and 65,522 tokens, 14
    // before the end of a context length.
    const AT_8K: &str = "321110103210654321432173777777777776577577777777777777777777777777765432321177777767777676654317777777654777777321076543777777777777765432777777777777543543277654321253210433707776573432777777666577777777777777776543777776543777777775432100777777777777654";
    const AT_32K: &str = "010100543210054321035232143254777777777777765770777777777777777777777777777777754476777777765437777777765477777777176543277777777477777654277777654321077776477777654343217776747632321037765432104374777776543210707776543260654321767777654327754343277777776";
    const AT_64K: &str = "010106543210154321065432143214777777777777765770777777777777777777777777777777767476777777765431177777765477777777177653377777777454377654710777654321077776477777654354217777777732132107767477177777777777777777777777654766532277777776654516543210221076543";
    /// Milliseconds of steps of 1, 2, 4 and 8 rows, measured before the end of the context length and behind it.
    type Times = [[f64; 4]; 2];
    const MS_8K: Times = [[8.18, 11.53, 14.5, 20.45], [8.28, 11.58, 14.6, 20.5]];
    const MS_32K: Times = [[8.86, 12.50, 15.5, 21.45], [9.13, 12.96, 15.88, 22.06]];
    const MS_64K: Times = [[9.37, 12.9, 15.5, 22.57], [10.03, 14.0, 17.57, 23.84]];

    /// A host: what a preparation takes of the usual, a step of 8 rows, and a drafter's block in milliseconds.
    #[derive(Clone, Copy, Debug)]
    struct Host {
        load: f64,
        wide: f64,
        block: f64,
    }

    /// The milliseconds of a reply's steps, and those of all its preparations beside them, where token `i` keeps `kept(i)`
    /// drafts and the context length ends `end` tokens behind the prompt. The prompt was answered without drafts before.
    fn replay(mut b: DraftBudget, kept: &dyn Fn(usize) -> usize, [near, far]: [u64; 2], ms: &Times, host: Host, end: usize) -> [f64; 2] {
        let mut pace = Pace::default();
        let chunks = [near, far];
        let prepare = |at: usize, rows: u64| host.load * [50.0, 55.0, 65.0, 85.0][rows.ilog2() as usize] * (1.0 + 0.0125 * (chunks[at] - 1) as f64);
        for at in 0..2 {
            pace.prepared(chunks[at], 1, prepare(at, 1));
            (0..3).for_each(|_| pace.took(1, chunks[at], 1, ms[at][0]));
        }
        let (mut ready, mut made) = (std::collections::BTreeSet::new(), 1usize);
        let (mut steps, mut prepared, mut charged) = (0.0, 0.0, 0.0);
        while made < 256 {
            let at = |rows: u64| usize::from(made + rows as usize > end + 1);
            // (a plain step that follows the drafter's context is another than the one without)
            let here = |rows: u64| if at(rows) == 0 { end + 2 - made - rows as usize } else { usize::MAX };
            let ready_at = |n: u64| ready.contains(&(at(step_rows(n)), step_rows(n)));
            let n = if b.tries() { pace.tries(&b, 7, 256 - made, &|n| (ready_at(n), chunks[at(step_rows(n))], here(step_rows(n)))) } else { pace.drafts(Some(&b), 7, 256 - made, &|n| (n == 0 || ready_at(n), chunks[at(step_rows(n))])) };
            let quote = pace.quote(&b, &|n| (true, chunks[at(step_rows(n))]));
            let (rows, mut own) = (step_rows(n), 0.0);
            if ready.insert((at(rows), rows)) {
                if n > 0 {
                    pace.block_prepared(host.block);
                    prepared += host.block;
                }
                pace.prepared(chunks[at(rows)], rows, prepare(at(rows), rows));
                prepared += prepare(at(rows), rows);
                own = if n > 0 { host.block + prepare(at(rows), rows) } else { 0.0 };
            }
            let step = ms[at(rows)][rows.ilog2() as usize] * if rows == 8 { host.wide } else { 1.0 };
            let took = pace.charge(rows, [chunks[at(rows)], chunks[at(1)]], step);
            let had = kept(made - 1).min(n as usize).min(255 - made);
            b.saw_by(n, had, took, quote, StepClock { ms: step, prepared: own });
            (made, steps, charged) = (made + had + 1, steps + step, charged + took.ms / took.plain);
            assert!(charged - (made - 1) as f64 <= DraftBudget::limit(charged) + b.lent() && b.lent() <= Trials::LOAN, "{charged} for {made}, {} lent", b.lent());
        }
        [steps, prepared]
    }

    /// Hosts that prepare in 0.7 to 2 times the usual time, with steps of 8 rows 1 % faster to 1 % slower.
    fn hosts() -> impl Iterator<Item = Host> {
        (14..=40).flat_map(|x| (0..5).map(move |y| Host { load: f64::from(x) / 20.0, wide: 0.99 + 0.005 * f64::from(y), block: 0.1 * f64::from(x) }))
    }

    /// The two recorded replies find the draft counts that pay on every host. With trials behind 8 plain steps alone, and
    /// none of more drafts, the longer text took 10 plain steps, 84 with 2 drafts and 3 with 5: 154 tokens a second for 206
    /// on the card, 155.6 in this replay (#1534).
    #[test]
    fn recorded_code_finds_its_drafts_however_slow_the_host() {
        // The slowest host's tokens a second without preparations, and the mean milliseconds with them. Main before #1534:
        // 108, 108, 108 and 226 at 32K, 204, 226, 100 and 204 at 64K.
        // (4,1 at 32K took a mean of 1,535 ms at most while the first draft needed a margin too. Without it a reply may prepare one draft
        // before four: 1,575 ms here. On the card 1,442, 1,457 and 1,494 ms for 1,407 to 1,417, and 1,885 in a load whose host
        // stalled, where main took 1,621 to 2,576. What that buys: `the_first_draft_of_code_needs_no_margin`.)
        let floors = [(&[5, 2][..], [[226.0, 1325.0], [204.0, 1465.0]]), (&[6, 4], [[236.0, 1280.0], [223.0, 1365.0]]), (&[4, 1], [[190.0, 1580.0], [179.0, 1640.0]]), (&COUNTS, [[256.0, 1195.0], [238.0, 1295.0]])];
        for (counts, floors) in floors {
            for ((text, chunks, ms), [least, most]) in [(AT_32K, [8, 12], &MS_32K), (AT_64K, [16, 24], &MS_64K)].into_iter().zip(floors) {
                let of = || DraftBudget::new(counts).unwrap().trying();
                let all: Vec<_> = hosts().map(|h| replay(of(), &|i| usize::from(text.as_bytes()[i] - b'0'), chunks, ms, h, 14)).collect();
                let rate = all.iter().map(|[steps, _]| 255e3 / steps).fold(f64::MAX, f64::min);
                let mean = all.iter().flatten().sum::<f64>() / all.len() as f64;
                assert!(rate >= least && mean <= most, "{counts:?}, {chunks:?} chunks: {rate:.1} tokens a second, {mean:.0} ms with preparations");
            }
        }
    }

    /// Code at 8,178 tokens keeps a draft in each of its first steps, 14 tokens before a context length ends. Nothing is
    /// prepared there, so a plain step costs a preparation as well. With 15 % of margin on the first draft the request took
    /// plain steps to the end of that length, and 4,1 wrote 4.1 % slower than main before #1534 on the card, 0.9 % since. The same
    /// choice costs code at 32,754 tokens, whose first drafts fail, up to 5 %: at the first token nothing tells the two apart.
    #[test]
    fn the_first_draft_of_code_needs_no_margin() {
        let kept = |i: usize| usize::from(AT_8K.as_bytes()[i] - b'0');
        for h in hosts() {
            let of = || DraftBudget::new(&[4, 1]).unwrap();
            let [with, without] = [of().trying(), of()].map(|b| replay(b, &kept, [2, 3], &MS_8K, h, 14).iter().sum::<f64>());
            // (with the margin up to 2.7 % longer)
            assert!(with <= 1.01 * without, "{h:?}: {with:.0} ms, {without:.0} without trials");
        }
    }

    /// Code at 65,522 tokens keeps few drafts in its first three steps and most of them from there on. With the most drafts in
    /// every step it is fast, as it was before steps were priced by their rows: at the true price the balance does not pay for
    /// the fourth one. A request that then takes plain steps, or fewer drafts, prepares programs for that: 9, 7 and 6 % longer
    /// on the card for 5,2 / 6,4 / 4,1 with preparations (#1534). Now it takes no longer than with the most drafts alone, however
    /// far the end of the context length is. Two cases are left: 4,1 where one draft looks better behind the three poor steps,
    /// and 6,4 where too few tokens are left at the length to be sure of the preparation.
    #[test]
    fn a_reply_that_begins_badly_prepares_nothing_in_vain() {
        let kept = |i: usize| usize::from(AT_64K.as_bytes()[i] - b'0');
        for (counts, most) in [(&[5, 2][..], 1.01), (&[6, 4], 1.04), (&[4, 1], 1.07)] {
            for end in [8, 14, 20, 40, 120, 1000] {
                let mean = |b: &dyn Fn() -> DraftBudget| hosts().step_by(4).map(|h| replay(b(), &kept, [16, 24], &MS_64K, h, end).iter().sum::<f64>()).sum::<f64>();
                let [with, widest] = [mean(&|| DraftBudget::new(counts).unwrap().trying()), mean(&|| DraftBudget::new(&counts[..1]).unwrap())];
                assert!(with <= most * widest, "{counts:?}, {end} tokens before the end: {:.3} of the widest step alone", with / widest);
            }
        }
    }

    /// What the trials may cost where they are of no use, preparations included: against the same request without them, a
    /// reply whose text keeps the same number of drafts all the time, none, or fails behind a good start or before a good
    /// end, takes at most four preparations of 8 rows longer. That is where
    /// a slow host has used up what may be owed before the text turns good. Elsewhere it is three.
    #[test]
    fn trials_that_bring_nothing_cost_a_few_preparations() {
        let mut worst = (0.0, String::new());
        for counts in [&[5, 2][..], &[6, 4], &[4, 1], &COUNTS, &[7, 6, 5, 4, 3, 2, 1]] {
            for (chunks, ms) in [([8, 12], &MS_32K), ([16, 24], &MS_64K)] {
                for host in hosts().step_by(12) {
                    for text in 0..24usize {
                        // (each of 0 to 7 alone, then 100 tokens of 7 before it, then 100 of it before 7)
                        let kept = |i: usize| if text < 8 || (text < 16) == (i >= 100) { text % 8 } else { 7 };
                        let of = || DraftBudget::new(counts).unwrap();
                        let [with, without] = [of().trying(), of()].map(|b| replay(b, &kept, chunks, ms, host, 14).iter().sum::<f64>());
                        let one = host.load * 85.0 * (1.0 + 0.0125 * (chunks[1] - 1) as f64) + host.block;
                        let more = (with - without) / one;
                        if more > worst.0 {
                            worst = (more, format!("{counts:?}, {chunks:?} chunks, text {text}, {host:?}: {with:.0} ms for {without:.0}"));
                        }
                    }
                }
            }
        }
        assert!(worst.0 <= 4.0, "{worst:?}");
    }

    /// A text that keeps two drafts, on a host that stalls one step of four and prepares for up to 500 ms, with programs that
    /// are gone at any time and a context length that ends every 60 tokens. So the price of a step falls and rises between
    /// the last shorter step and a trial of 5. Counted at the price that the shorter one had when the trial was chosen, the
    /// trials lose no more by the clock than their purse, their preparations no more than may be owed, each and one step or
    /// preparation and 0.7 % of the time. With the price before that one, such a trial could earn and stay.
    #[test]
    fn a_price_that_moves_pays_for_no_trial() {
        let (mut fell, mut rose, mut trials, mut again) = (0, 0, 0, 0);
        for seed in 0..300u64 {
            let mut dice = seed;
            let mut roll = |n: u64| {
                dice = dice.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (dice >> 33) % n
            };
            let (end, longest) = ([300, 3_000][roll(2) as usize], [20, 120, 500][roll(3) as usize]);
            let (mut b, mut pace) = (DraftBudget::new(&[5, 2]).unwrap().trying(), Pace::default());
            let (mut ready, mut was) = (std::collections::BTreeSet::new(), std::collections::BTreeSet::new());
            let (mut made, mut elapsed, mut lost, mut owed, mut charged, mut last) = (0usize, 0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut most, mut one) = ([0f64; 2], [0f64; 2]);
            while made < end {
                if roll(25) == 0 {
                    ready.clear();
                }
                let at = |n: u64| 16 + (made as u64 + step_rows(n)) / 60;
                // (three steps with 2 drafts come first)
                let n = if made < 9 { 2 } else { pace.tries(&b, 7, end - made, &|n| (n == 0 || ready.contains(&(at(n), n)), at(n), 60 - (made + step_rows(n) as usize) % 60)) };
                let quote = pace.quote(&b, &|n| (true, at(n)));
                let [plain, short] = [0, 2].map(|n| pace.own(n, (true, at(n)), 1.0).ms);
                let mut prepared = 0.0;
                if n > 0 && ready.insert((at(n), n)) {
                    prepared = 10.0 + roll(longest) as f64;
                    pace.prepared(at(n), step_rows(n), prepared);
                    again += u32::from(n == 5 && !was.insert(at(n)));
                }
                let usual = MS_64K[1][step_rows(n).ilog2() as usize] + 0.1 * (at(n) - 16) as f64;
                let ms = usual * if roll(4) == 0 { 2.0 } else { 1.0 };
                let took = pace.charge(step_rows(n), [at(n), at(0)], ms);
                b.saw_by(n, n.min(2) as usize, took, quote, StepClock { ms, prepared });
                (made, elapsed, charged) = (made + n.min(2) as usize + 1, elapsed + (ms + prepared) / plain, charged + took.ms / took.plain);
                assert!(charged - made as f64 <= DraftBudget::limit(charged) + b.lent() && b.lent() <= Trials::LOAN, "{charged} for {made}, {} lent", b.lent());
                if n == 5 {
                    // (what the shorter step was charged last, at its context length then)
                    (fell, rose, trials) = (fell + u32::from(last > short), rose + u32::from(last < short), trials + 1);
                    (lost, owed) = (lost + ((ms - short) / plain).max(0.0), owed + prepared / plain);
                    one = [one[0].max((ms - short) / plain), one[1].max(prepared / plain)];
                    let share = DraftBudget::limit(elapsed) - DraftBudget::limit(0.0);
                    most = [most[0].max(lost - share), most[1].max(owed - share)];
                } else if n == 2 {
                    last = took.ms;
                }
            }
            assert!(most[0] <= Trials::PURSE + one[0], "{seed}: {} plain steps lost by trials, {one:?}", most[0]);
            assert!(most[1] <= Trials::OWED_LONGER + one[1], "{seed}: {} plain steps of preparations, {one:?}", most[1]);
        }
        assert!(fell > 100 && rose > 100 && again > 20, "{trials} trials, {fell} behind a price that fell, {rose} behind one that rose, {again} prepared again");
    }

    /// Behind one failed step and eight plain ones, eight tokens into a new context length: near the end of a reply no
    /// step is prepared that could not win its preparation back, though the drafts seen so far let expect many steps.
    #[test]
    fn a_trial_is_not_prepared_for_the_last_tokens() {
        for counts in [&[5, 2][..], &COUNTS] {
            let (mut b, mut pace) = (DraftBudget::new(counts).unwrap().trying(), Pace::default());
            let widest = counts[0];
            let price = pace.charge(step_rows(widest), [16; 2], pace.spent(step_rows(widest), [16; 2]).ms);
            b.saw(widest, 0, Some(price));
            for _ in 0..8 {
                let ms = pace.spent(1, [24; 2]).ms;
                b.saw(0, 0, Some(pace.charge(1, [24; 2], ms)));
            }
            let at = |n: u64| (n == 0, 24);
            let (mut first, mut taken) = (0, 0);
            for left in 1..256usize {
                let n = pace.tries(&b, 7, left, &|n| (n == 0, 24, usize::MAX));
                if n > 0 {
                    let steps = left.div_ceil(n as usize + 1) as f64;
                    let (step, plain) = (pace.own(n, at(n), steps), pace.own(0, at(0), 1.0).ms * left as f64);
                    assert!(step.prepare + steps * step.ms < plain, "{counts:?}: {n} drafts for {left} tokens, {step:?} against {plain} ms");
                    (first, taken) = (if first == 0 { left } else { first }, taken + 1);
                }
            }
            // (9 and 10 tokens take 94 and 105 ms without drafts, one preparation of 8 rows 109)
            assert!(first > 10 && taken > 200, "{counts:?}: from {first} tokens on, {taken} times");
        }
    }

    /// Every count of drafts up to a block's runs in the narrowest pass with room for it and its token, and the
    /// counts of a load that is asked for none fill theirs.
    #[test]
    fn a_step_has_the_rows_of_the_narrowest_pass_with_room() {
        assert_eq!([0, 1, 2, 3, 4, 5, 6, 7].map(step_rows), [1, 2, 4, 4, 8, 8, 8, 8]);
        assert_eq!(COUNTS.map(step_rows), COUNTS.map(|n| n + 1));
        for n in 0..1024 {
            let rows = step_rows(n);
            assert!(pieces::WIDTHS.contains(&rows) && rows > n && pieces::WIDTHS.iter().all(|&w| w <= n || w >= rows), "{n}: {rows}");
        }
        // no pass is that wide, and none is named in its place
        assert_eq!([1024, u64::MAX].map(step_rows), [1025, u64::MAX]);
    }

    /// The plan is made with the step of a whole block: a check of fewer rows has no buffer beyond it.
    #[test]
    fn a_check_of_fewer_rows_fits_the_buffers_of_the_widest() {
        let max_ctx = 4 * IK_CHUNK;
        let d = drafting(true);
        let p = plan::build(&d, max_ctx, plan::MAX_TILE).unwrap();
        for rows in pieces::WIDTHS.into_iter().filter(|&w| w <= 8) {
            let l = plan::lane_lower(&d, &p, 4, rows).unwrap();
            for b in l.buffers.iter().filter(|b| b.persistent) {
                assert!(p.buffers.get(&b.name).is_some_and(|&have| b.bytes <= have), "{rows} rows: {}", b.name);
            }
        }
    }

    /// The states the drafter reads outlive the step and the tile that make them, and its drafts are
    /// the rows of the step that checks them.
    #[test]
    fn the_drafter_reads_and_writes_buffers_of_the_step() {
        let max_ctx = 4 * IK_CHUNK;
        let d = drafting(false);
        assert_eq!(d.keep_srcs, [5, 23, 41]);
        let g = geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
        let p = plan::build(&d, max_ctx, plan::MAX_TILE).unwrap();
        for t in [1, g.c.block] {
            let step = plan::lane_lower(&d, &p, 4, t).unwrap();
            let l = context(&g, t).unwrap();
            for b in l.buffers.iter().filter(|b| b.persistent) {
                let n = step_name(&g, &d, &b.name);
                assert!(p.buffers[&n] >= b.bytes, "{} -> {n}", b.name);
                if b.name.starts_with("mti_") {
                    let written = step.ops.iter().filter(|o| o.outputs.iter().any(|v| step.buffers[v.buffer].name == n)).count();
                    assert_eq!(written, usize::from(n != "cursor"), "{n} in a step of {t} rows");
                }
            }
        }
        let blk = block(&g, 4, 8, 1).unwrap();
        let last = blk.ops.last().unwrap();
        assert_eq!((blk.buffers[last.outputs[0].buffer].name.as_str(), last.outputs[0].bytes), ("ids", 4 * g.c.block));
        for b in blk.buffers.iter().filter(|b| b.persistent) {
            assert!(p.buffers.get(&b.name).is_some_and(|&n| n >= b.bytes), "{}", b.name);
        }
        // a block for fewer rows scores those it drafts from, and drafts from no others
        let ops = |l: &Lowered| l.ops.iter().map(|o| l.buffers[o.outputs[0].buffer].name.clone()).collect::<Vec<_>>();
        for rows in [2, 4, 8] {
            let short = block(&g, 4, rows, 1).unwrap();
            let n = short.ops.len() - 1;
            assert_eq!((&ops(&short)[..n], short.ops[n].outputs[0].bytes), (&ops(&blk)[..n], 4 * g.c.block));
            assert_eq!(ops(&short).iter().filter(|o| o.strip_prefix("mt_d").is_some_and(|i| i.parse::<u64>().is_ok())).count() as u64, rows - 1);
            let of = |l: &Lowered, node: &str| l.ops.iter().find(|o| o.node == node).unwrap().clone();
            let (norm, whole) = (of(&short, "mt_z_norm"), of(&blk, "mt_z_norm"));
            let scored = if rows == 8 { (0, 8) } else { (1, rows - 1) };
            assert_eq!((norm.inputs[0].offset, norm.inputs[0].bytes), (whole.inputs[0].offset + scored.0 * 2 * d.hid, scored.1 * 2 * d.hid));
            for i in 1..rows as u32 {
                let row = |node: String| match of(&short, &node).work { Work::Tpc(call) => call.scalars[0], _ => panic!("{node}") };
                assert_eq!([row(format!("mt_step{i}")), row(format!("mt_argmax{i}"))], [i - scored.0 as u32; 2]);
            }
        }
        // every weight is read as it is packed, not [K, N]
        assert!(blk.transposed.is_empty() && context(&g, 1024).unwrap().transposed.is_empty());
    }

    /// In a block of several lanes each lane does the kernel launches of its own block, on its own rows.
    #[test]
    fn a_lane_of_a_joined_block_does_what_its_own_block_does() {
        let d = drafting(false);
        let g = geom(&d, 4 * IK_CHUNK, plan::MAX_TILE).unwrap().unwrap();
        let own = block(&g, 4, 4, 1).unwrap();
        for lanes in [2, 4] {
            let all = block(&g, 4, 4, lanes).unwrap();
            let named = |j: usize, node: &str| all.ops.iter().find(|o| o.node == format!("s{j}_{node}"));
            let mut seen = 0;
            for op in &own.ops {
                let Work::Tpc(call) = &op.work else { continue };
                for j in 0..lanes {
                    let Some(of) = named(j, &op.node) else { continue };
                    let Work::Tpc(joined) = &of.work else { panic!("{}", of.node) };
                    seen += 1;
                    assert_eq!((joined.kernel, joined.space), (call.kernel, call.space), "{}", of.node);
                    // (two of them name the block row they read)
                    let row = u32::from(op.node.starts_with("mt_step") || op.node.starts_with("mt_argmax")) * j as u32 * 3;
                    assert_eq!((joined.scalars[..].first(), joined.scalars.get(1..)), (call.scalars.first().map(|s| s + row).as_ref(), call.scalars.get(1..)), "{}", of.node);
                    for (v, w) in op.inputs.iter().zip(&of.inputs).chain(op.outputs.iter().zip(&of.outputs)) {
                        let (a, b) = (&own.buffers[v.buffer].name, &all.buffers[w.buffer].name);
                        let whole = w.bytes == v.bytes * lanes as u64;
                        let at = if b == a && !own.buffers[v.buffer].persistent && !whole { v.offset + j as u64 * (all.buffers[w.buffer].bytes / lanes as u64) } else { v.offset };
                        assert!(*b == format!("s{j}_{a}") || b == a, "{}: {a} is {b}", of.node);
                        assert!(whole || (w.bytes, w.offset) == (v.bytes, at), "{}: {b} {w:?} for {v:?}", of.node);
                    }
                }
            }
            assert!(seen >= 26 * lanes, "{seen}");
            // the matrix products take the rows of all in one
            let count = |l: &Lowered, name: &str| l.ops.iter().filter(|o| o.node == name).count();
            assert!(["mt_logits_gemm", "mt_L0_gu_gemm", "mt_bias1_gemm"].iter().all(|n| (count(&own, n), count(&all, n)) == (1, 1)));
        }
    }

    #[test]
    fn the_fold_covers_the_unembedding_once_in_windows_of_one_completion_group() {
        for total in [1, FOLD_ROWS, FOLD_ROWS + 1, 201_088] {
            let w: Vec<_> = windows(total).collect();
            assert_eq!((w[0].start, w.last().unwrap().end), (0, total));
            assert!(w.windows(2).all(|p| p[0].end == p[1].start) && w.iter().all(|r| r.end - r.start <= FOLD_ROWS));
        }
        let g = geom(&drafting(false), IK_CHUNK, plan::MAX_TILE).unwrap().unwrap();
        for rows in windows(g.vocab_pad) {
            let l = fold(&g, rows.end - rows.start).unwrap();
            assert!(matches!(l.ops[..], [super::super::lower::Op { work: Work::Matrix(_), .. }]));
            assert!(super::super::tests::check_lowered(&l).tiles < 128);
        }
    }

    #[test]
    fn the_bias_of_the_head_is_a_sum_of_products() {
        let bf = |v: f32| crate::fp8::f32_to_bf16_rne(v).to_le_bytes();
        let head: Vec<u8> = (0..5).flat_map(|r| (0..32).flat_map(move |c| bf((r + 1) as f32 * if c % 2 == 0 { 1.0 } else { -0.5 }))).collect();
        let b: Vec<u8> = (0..32).flat_map(|_| bf(2.0)).collect();
        let want: Vec<u8> = (0..5).flat_map(|r| bf((r + 1) as f32 * 16.0)).collect();
        assert_eq!(head_bias(&head, &b).unwrap(), want);
    }

    /// A drafter's window may ask for a ring longer than a page of the global caches: every head of that
    /// layer then keeps its own values and has a product of its own, and the global layer shares as before.
    #[test]
    fn a_ring_longer_than_a_page_has_a_product_a_head() {
        for (window, slots) in [(1024, 2048), (3072, 4096), (4096, 8192)] {
            let d = windowed(true, window);
            let (max_ctx, nch) = (4 * IK_CHUNK, 4);
            let g = geom(&d, max_ctx, plan::MAX_TILE).unwrap().unwrap();
            assert_eq!((&g.c.local[..], g.ring), (&[true, false, true][..], slots));
            for lanes in [1, 2] {
                let l = block(&g, nch, 8, lanes).unwrap();
                super::super::tests::check_lowered(&l);
                let shared = l.ops.iter().filter(|o| matches!(o.work, Work::Values(_))).count();
                assert_eq!(shared, lanes * if slots <= IK_CHUNK { 3 } else { 1 }, "a window of {window}");
            }
            // (the context's writer and the block's reader see one order of the rows)
            let dims = |l: &Lowered, name: &str| {
                let all = l.ops.iter().flat_map(|o| o.inputs.iter().chain(&o.outputs)).filter(|v| l.buffers[v.buffer].name == name);
                all.map(|v| v.dims.clone()).collect::<std::collections::BTreeSet<_>>()
            };
            let (blk, ctx) = (block(&g, nch, 8, 1).unwrap(), context(&g, 1024).unwrap());
            for (layer, wide) in [(0, slots <= IK_CHUNK), (1, true), (2, slots <= IK_CHUNK)] {
                let name = format!("mts_L{layer}_v");
                let (read, written) = (dims(&blk, &name), dims(&ctx, &name));
                assert!(!read.is_empty() && read == written, "{name}: {read:?} {written:?}");
                assert!(read.iter().all(|v| v[0] == if wide { 8 * 128 } else { 128 }), "{name}: {read:?}");
            }
            for lanes in [1, 4] {
                let p = plan::build_lanes(&d, max_ctx, plan::MAX_TILE, lanes, Default::default()).unwrap();
                assert!(p.serving_bytes().unwrap() > 0);
            }
        }
    }

    /// The memory a drafter takes, by class, at the contexts a load may ask for.
    #[test]
    fn a_plan_counts_the_drafter() {
        for fp8 in [false, true] {
            for max_ctx in [4, 64, 256].map(|n| n * IK_CHUNK) {
                let d = drafting(fp8);
                let p = plan::build(&d, max_ctx, plan::MAX_TILE).unwrap();
                let plain = IkDims { drafter: None, keep_srcs: vec![], ..d.clone() };
                let q = plan::build(&plain, max_ctx, plan::MAX_TILE).unwrap();
                // One global layer of 8 heads of 128 channels, K and V in BF16.
                assert_eq!(p.kv - q.kv, 2 * 8 * 128 * 2 * max_ctx);
                // Two windowed ones on rings of 2,048 rows.
                assert_eq!(p.rings - q.rings, 2 * 2 * 8 * 128 * 2 * 2048);
                let s = reuse::planned(&d, &p).unwrap();
                assert_eq!(s.each(), p.rings);
                let (r, total) = p.mem_report(&d, &Default::default()).unwrap();
                assert!(r.matches_plan(total) && total == p.serving_bytes().unwrap());
                let more = |a: u64, b: u64| (a - b) as f64 / 1e9;
                eprintln!("fp8 {fp8} at {max_ctx}: total {:.2} GB, drafter weights {:.2} K/V {:.2} rings {:.2} acts {:.2}, scratch {:.2} -> {:.2}",
                    p.serving_bytes().unwrap() as f64 / 1e9, more(p.weights, q.weights), more(p.kv, q.kv), more(p.rings, q.rings), more(p.acts, q.acts), q.scratch as f64 / 1e9, p.scratch as f64 / 1e9);
            }
        }
        let d = drafting(true);
        let p = plan::fit(&d, 256 * IK_CHUNK, 94 << 30).unwrap();
        eprintln!("1M fit with the drafter: tile {} serving {:.2} GB", p.tile, p.serving_bytes().unwrap() as f64 / 1e9);
    }
}
