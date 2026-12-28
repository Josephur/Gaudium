//! Drafting on Gemma 4 Direct with the size's own `-assistant` checkpoint.
//!
//! A drafting step is one submission: `k` passes of the drafter, one token each, then the target
//! over `k + 1` rows, the last chosen token and the drafts. The host reads both back in one
//! transfer, takes the target's choices up to the first draft that differs, and names the row the
//! next step's drafts start from. A pass of the drafter reads the target's caches below the cursor
//! and writes none; a refused draft's rows are overwritten by the next step before a row attends
//! them. So every token is the target's choice, whatever was drafted.
use super::block::BlockDraft;
use super::codes;
use super::plan::{Draft, Layout, STEP_ROWS};
use super::program::{chunks_of, groups, Emit};
use super::runtime::{kv8_table, put, put_mat, spread, set, submit, Prepare, Resident, Result};
use crate::engine::direct_lane_drafts::word_at;
use crate::engine::direct_load::Pool;
use crate::engine::direct_spare::{ByWidth, LeftOut};
use crate::engine::gemma4::spec::{pack_assist_weight, G4Assist, G4Drafter, G4SpecCfg};
use crate::engine::gemma4::G4Dims;
use crate::engine::shared::lease::Lease;
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;
#[cfg(test)]
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::PreparedDag;

/// A load's drafter: the size's own one, a token a pass, or a published one that drafts a block at once.
#[derive(Clone, Debug)]
pub(super) enum Drafter {
    Own(Draft),
    Block(BlockDraft),
}

/// Which of a load's drafters a step takes: the size's own one or the block drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Maker {
    Own,
    Block,
}

impl Maker {
    pub(super) const ALL: [Self; 2] = [Self::Own, Self::Block];
}

/// The draft counts of a load, widest first, by drafter ([`Maker`]); none of a drafter it does not have.
pub(super) type Widths = [Vec<u32>; 2];

impl Drafter {
    /// The drafts of a step.
    pub(super) fn k(&self) -> u32 {
        match self {
            Self::Own(x) => x.k,
            Self::Block(x) => x.k,
        }
    }

    pub(super) fn maker(&self) -> Maker {
        match self {
            Self::Own(_) => Maker::Own,
            Self::Block(_) => Maker::Block,
        }
    }

    /// The two fields of a layout's `Extra` for the drafters of a load.
    pub(super) fn parts(all: impl IntoIterator<Item = Self>) -> (Option<Draft>, Option<BlockDraft>) {
        let mut parts = (None, None);
        for x in all {
            match x {
                Self::Own(x) => parts.0 = Some(x),
                Self::Block(x) => parts.1 = Some(x),
            }
        }
        parts
    }
}

/// The drafter a load runs, checked against the target. One with ordered embeddings is read out over
/// its whole table, like the others: its clusters only narrow the search for the same token. `fp8`: its
/// layers' matrices run in FP8; its own table and projections stay in BF16.
// TODO(rusty-bends-overhaul): an admitted drafter reads caches of the target's own head shapes, and
// has one global layer at most, whose partials no other layer of its pass writes.
pub(super) fn admit(cfg: &G4SpecCfg, d: &G4Dims, fp8: bool) -> std::result::Result<Drafter, String> {
    let a = match &cfg.drafter {
        G4Drafter::Assist(a) => a,
        G4Drafter::DFlash(x) => return BlockDraft::new(x, cfg.kmax(), d).map(Drafter::Block),
    };
    if a.glob.iter().filter(|&&g| g).count() > 1 {
        return Err("Gemma 4 Direct runs a drafter with one global layer at most".into());
    }
    cfg.check_target(d)?;
    Ok(Drafter::Own(Draft { d: G4Dims { fp8, ..a.decoder_dims(d) }, k: u32::try_from(cfg.kmax()).map_err(|_| "a draft width beyond 32 bits")? }))
}

/// What a drafting load runs beside the plain programs.
pub(super) struct DraftPrograms<P> {
    /// The draft counts a step may make, and for each, by chunk count, the target's programs over
    /// the token and its drafts.
    pub(super) ks: Vec<u32>,
    pub(super) verify: Vec<ByWidth<Vec<P>>>,
    /// By chunk count, the drafter's program of every pass. A block drafter has one program, which reads none
    /// of the target's chunks and stands at the widest count.
    pub(super) draft: ByWidth<Vec<P>>,
    /// The positions from a step's own on that a draft pass writes in rings of the drafter's.
    pub(super) reach: u32,
}

/// The rows a step of a load that drafts `ks` tokens may run: a plain step's, and a draft count's
/// with the token before it, each once.
pub(super) fn step_rows(ks: &Widths) -> Vec<u32> {
    let mut rows = vec![STEP_ROWS];
    for n in ks.iter().flatten().map(|k| k + STEP_ROWS) {
        if !rows.contains(&n) {
            rows.push(n);
        }
    }
    rows
}

impl<P> DraftPrograms<P> {
    /// None yet, for a load that drafts `ks` tokens a step.
    pub(super) fn new(ks: &[u32]) -> Self {
        Self { ks: ks.to_vec(), verify: ks.iter().map(|_| ByWidth::default()).collect(), draft: ByWidth::default(), reach: 0 }
    }

    pub(super) fn all(self) -> impl Iterator<Item = P> {
        self.verify.into_iter().flat_map(ByWidth::into_values).chain(self.draft.into_values()).flatten()
    }
}

/// The steps of a load that serves one lane, or of one lane of several alone.
pub(super) struct Steps<P> {
    /// By chunk count, a plain step's programs in order (the last one ends with the readout).
    pub(super) plain: ByWidth<Vec<P>>,
    pub(super) draft: Option<DraftPrograms<P>>,
    /// The same with the block drafter.
    pub(super) block: Option<DraftPrograms<P>>,
}

impl<P> Steps<P> {
    /// None yet. `ks`: the draft counts of a load with drafters.
    pub(super) fn new(ks: Option<&Widths>) -> Self {
        let [draft, block] = [0, 1].map(|i| ks.map(|ks| &ks[i]).filter(|ks| !ks.is_empty()).map(|ks| DraftPrograms::new(ks)));
        Self { plain: ByWidth::default(), draft, block }
    }

    /// The steps that `maker` drafts for.
    pub(super) fn with(&self, maker: Maker) -> Option<&DraftPrograms<P>> {
        match maker {
            Maker::Own => self.draft.as_ref(),
            Maker::Block => self.block.as_ref(),
        }
    }

    /// Makes every kind of step over `nch` chunks; what a `spare` one had no room for goes to `left`,
    /// `of` naming whose it is. A plain step runs beside the drafting ones only at the end of the
    /// context or when a request asks for it.
    pub(super) fn add<M: Prepare<P = P>>(&mut self, e: &Emit<'_>, nch: u32, m: &mut M, left: &mut LeftOut, spare: bool, of: &str) -> Result<()> {
        let mut keep = |into: &mut ByWidth<Vec<P>>, v: Option<Vec<P>>, kind: String| match v {
            Some(v) => into.insert(nch, v),
            None => left.add(kind, nch.to_string()),
        };
        if let Some(dr) = &mut self.draft {
            keep(&mut dr.draft, draft_programs(e, nch, m, spare)?, format!("draft passes{of} over chunks"));
            for (&k, have) in dr.ks.iter().zip(&mut dr.verify) {
                keep(have, step_programs(e, nch, Some((Maker::Own, k)), m, spare)?, format!("steps of {k} drafts{of} over chunks"));
            }
        }
        if let Some(dr) = &mut self.block {
            if dr.draft.widths().is_empty() {
                let made = set(m, false, 1, |_| "draft block".into(), |_, p, b| e.block(p, b))?;
                dr.reach = e.l.block.as_ref().map_or(0, |bl| bl.of.spec.block as u32);
                dr.draft.insert(e.l.chunks(), made.ok_or("a load without its draft pass")?);
            }
            for (&k, have) in dr.ks.iter().zip(&mut dr.verify) {
                keep(have, step_programs(e, nch, Some((Maker::Block, k)), m, spare)?, format!("steps of {k} block drafts{of} over chunks"));
            }
        }
        keep(&mut self.plain, step_programs(e, nch, None, m, spare)?, format!("plain steps{of} over chunks"));
        Ok(())
    }

    /// The largest count of `maker`'s drafts that a step at `pos` of `ctx` positions has room and programs
    /// for, `k` at most.
    // TODO(rusty-bends-overhaul): a step of the returned count and its draft passes write positions below the context.
    pub(super) fn room(&self, ctx: u32, pos: u32, maker: Maker, k: u32) -> Option<u32> {
        let dr = self.with(maker)?;
        dr.draft.serving(chunks_of(pos)).filter(|_| pos + dr.reach <= ctx)?;
        let fits = |&(&x, v): &(&u32, &ByWidth<Vec<P>>)| x <= k && pos + x < ctx && v.serving(chunks_of(pos + x)).is_some();
        dr.ks.iter().zip(&dr.verify).filter(fits).map(|(&x, _)| x).max()
    }

    /// The counts of `maker`'s drafts that have programs, in the order they were asked for.
    // TODO(rusty-bends-overhaul): exactly the counts that `room` returns for some position.
    pub(super) fn drafts(&self, maker: Maker) -> Vec<u64> {
        let Some(dr) = self.with(maker).filter(|dr| !dr.draft.widths().is_empty()) else { return Vec::new() };
        dr.ks.iter().zip(&dr.verify).filter(|x| !x.1.widths().is_empty()).map(|x| u64::from(*x.0)).collect()
    }

    pub(super) fn all(self) -> impl Iterator<Item = P> {
        self.plain.into_values().flatten().chain(self.draft.into_iter().chain(self.block).flat_map(DraftPrograms::all))
    }
}

/// The target's programs of a step over `nch` chunks: of one row, which embeds the token in the first
/// flow's ids and leaves its choice there, or of the token and the drafts of a drafter, which it takes
/// from that drafter's tokens. A `spare` step is made whole or, without room for it, not at all.
pub(super) fn step_programs<M: Prepare>(e: &Emit<'_>, nch: u32, drafts: Option<(Maker, u32)>, m: &mut M, spare: bool) -> Result<Option<Vec<M::P>>> {
    let l = e.l;
    let d = &l.d;
    let n = drafts.map_or(0, |x| x.1) + STEP_ROWS;
    let of = |maker| drafts.is_some_and(|x| x.0 == maker);
    let (drafted, block) = (l.draft.as_ref().filter(|_| of(Maker::Own)), l.block.as_ref().filter(|_| of(Maker::Block)));
    if drafts.is_some() && drafted.is_none() && block.is_none() {
        return Err("a longer step without its drafter".into());
    }
    let layers = groups(d);
    let kind = if block.is_some() { "block " } else { "" };
    set(m, spare, layers.len(), |i| format!("{n}-row {kind}step layers {:?} over {nch} chunks", layers[i]), |i, p, b| {
        #[cfg(feature = "rapid-family")]
        { p.rapid_step = true; }
        let g = &layers[i];
        if g.start == 0 {
            match (drafted, block) {
                (Some(dr), _) => e.embed_drafted(p, b, dr, n)?,
                (_, Some(bl)) => e.embed(p, b, 0, &bl.step(&l.step[0]), n)?,
                _ => e.embed(p, b, 0, &l.step[0], n)?,
            }
        }
        for w in g.clone() {
            let a = &l.step[w];
            e.pre(p, b, w, a, n)?;
            if d.is_global(w) {
                e.chunks(p, b, w, a, n, 0, nch)?;
                e.merge(p, b, w, a, n, nch)?;
            } else {
                e.ring(p, b, w, a, n)?;
            }
            e.post(p, b, w, a, l.step.get(w + 1).map_or(l.fin, |x| x.h), n)?;
        }
        if g.end == d.n_layers {
            let ids = match (drafted, block) {
                (Some(dr), _) => dr.picks(n)?,
                (_, Some(bl)) => bl.picks(n)?,
                _ => l.tile[0].flow.ids,
            };
            e.readout(p, b, n, ids)?;
        }
        Ok(())
    })
}

/// The drafter's passes over `nch` chunks, all of them or none as [`step_programs`].
pub(super) fn draft_programs<M: Prepare>(e: &Emit<'_>, nch: u32, m: &mut M, spare: bool) -> Result<Option<Vec<M::P>>> {
    let dr = e.l.draft.as_ref().ok_or("a load without a drafter")?;
    set(m, spare, dr.k as usize, |i| format!("draft {i} over {nch} chunks"), |i, p, b| e.draft(p, b, dr, i as u32, nch))
}

/// Names the drafter's weights. `kn`: the weights of the K norm of the target's cache its global layer
/// attends, when that cache holds FP8.
pub(super) fn load<'env>(pool: &Pool<'_, 'env>, l: &Layout, a: &'env G4Assist, store: &'env SafetensorsStore, kn: Option<&[u8]>, live: &LiveReporter) -> Result<()> {
    let dr = l.draft.as_ref().ok_or("a layout without its drafter")?;
    let w = |name: &str| pack_assist_weight(store, a, name).map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    live.set_phase("loading", "uploading the Gemma 4 drafter");
    for (m, name) in [(dr.table, "gd_table"), (dr.pre, "gd_pre"), (dr.post, "gd_post")] {
        put_mat(pool, name, m, w(name)?)?;
    }
    put(pool, "gd_w_final", dr.dec.w_final, w("gd_w_final")?)?;
    for (i, lw) in dr.dec.layers.iter().enumerate() {
        let name = |x: &str| format!("gd{i}_{x}");
        for (span, x) in [(lw.w_in, "w_in"), (lw.w_pa, "w_pa"), (lw.w_post, "w_post"), (lw.w_pf, "w_pf"), (lw.qn, "qn_w")] {
            put(pool, &name(x), span, w(&name(x))?)?;
        }
        put(pool, &name("ls"), lw.ls, spread(&w(&name("ls"))?, dr.dec.hp)?)?;
        if let Some(table) = lw.kv8 {
            let kn = kn.ok_or("a drafter on FP8 K/V without the norm of its keys")?;
            put(pool, &name("kv8"), table, kv8_table(&w(&name("qn_w"))?, kn)?)?;
        }
        let mats = [(lw.q, "W_qg"), (lw.o, "W_o"), (lw.gate, "W_gate"), (lw.up, "W_up"), (lw.down, "W_down")];
        if let Some(table) = lw.scales {
            let layer = codes::draft_layer(i, &mats, &|x| pack_assist_weight(store, a, x), &mut |name, m, codes| put_mat(pool, name, m, codes))?;
            put(pool, &name("scales"), table, layer)?;
            continue;
        }
        for (m, x) in mats {
            put_mat(pool, &name(x), m, w(&name(x))?)?;
        }
    }
    Ok(())
}

/// What a drafting step leaves for the host.
pub(super) struct Drafted {
    pub(super) drafts: Vec<u32>,
    /// The target's greedy choice behind the token and behind each draft.
    pub(super) picks: Vec<u32>,
}

impl Resident {
    /// The steps of the load, or of `lane` alone.
    fn steps_of(&self, lane: Option<usize>) -> Option<&Steps<PreparedDag>> {
        let pr = self.progs.as_ref()?;
        lane.map_or(Some(&pr.steps), |i| pr.lanes.as_ref()?.lane(i))
    }

    /// The largest count of `maker`'s drafts that a step at `pos` has room for, `k` at most.
    pub(super) fn draft_room(&self, lane: Option<usize>, pos: u32, maker: Maker, k: u32) -> Option<u32> {
        self.steps_of(lane)?.room(self.layout.ctx, pos, maker, k)
    }

    /// Drafts `k` tokens with `maker` after `token`, which stands at `pos` of the load's caches or of `lane`'s,
    /// and runs the target over all of them. `state`: the row whose choice `token` is, among those
    /// the drafter goes on from.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn speculate(&mut self, lane: Option<usize>, pos: u32, token: u32, state: u32, maker: Maker, k: u32, lease: &Lease) -> Result<Drafted> {
        if self.draft_room(lane, pos, maker, k) != Some(k) {
            return Err(format!("{k} drafts behind position {pos} of a {}-position load", self.layout.ctx).into());
        }
        let n = k + STEP_ROWS;
        let own = match lane {
            Some(i) => &self.lanes.as_ref().and_then(|l| l.1.seats.get(i)).ok_or("a load without this lane")?.own,
            None => &self.layout,
        };
        let cursor = own.step[0].flow.cursor;
        // (a word of `line` bytes is a token, the drafts behind the first)
        let (tokens, picks, line) = if maker == Maker::Block {
            let bl = own.block.as_ref().ok_or("a load without a block drafter")?;
            let (input, words) = (bl.input, bl.words(token));
            let at = (bl.tok, bl.picks(n)?, 4);
            self.put_words(input, &words)?;
            at
        } else {
            let dr = own.draft.as_ref().ok_or("a load without a drafter")?;
            let (first, sel, tokens, picks) = (dr.token(0)?, dr.sel, dr.tok, dr.picks(n)?);
            if state >= dr.state_rows {
                return Err(format!("state {state} of {}", dr.state_rows).into());
            }
            self.put_words(first, &[token])?;
            self.put_words(sel, &[state])?;
            (tokens, picks, (tokens.bytes() / u64::from(self.layout.rows)) as usize)
        };
        self.put_words(cursor, &[pos])?;
        lease.before_program()?;
        let Self { session, progs, taps, .. } = &mut *self;
        if let Some(taps) = &taps {
            taps.rewrite();
        }
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let steps = lane.map_or(Some(&pr.steps), |i| pr.lanes.as_ref()?.lane(i));
        let dp = steps.and_then(|s| s.with(maker)).ok_or("a load without a drafter")?;
        let missing = "a drafting step past the widest programs";
        let at = dp.ks.iter().position(|&x| x == k).ok_or("a draft count without programs")?;
        // (a pass of a block drafter makes them all)
        let mut seq: Vec<&PreparedDag> = dp.draft.serving(chunks_of(pos)).ok_or(missing)?.1.iter().take(k as usize).collect();
        let drafts = seq.len() as u32;
        seq.extend(dp.verify[at].serving(chunks_of(pos + k)).ok_or(missing)?.1);
        submit(session, taps, &seq, drafts, "Gemma 4 drafting step")?;
        // (one transfer, whatever lies between the two)
        let from = (picks.address() - tokens.address()) as usize;
        let raw = self.read(tokens, from as u64 + picks.bytes())?;
        let word = |at: usize| word_at(&raw, at);
        Ok(Drafted {
            drafts: (1..=k as usize).map(|i| word(i * line)).collect::<std::result::Result<_, _>>()?,
            picks: (0..n as usize).map(|i| word(from + i * 4)).collect::<std::result::Result<_, _>>()?,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::super::plan::{dims, Extra, MAX_ROWS};
    use super::*;
    use crate::engine::gemma4::tests::b12;

    /// The own drafter of a size: four layers that read the target's keys.
    pub(in super::super) fn assist(target: &G4Dims) -> G4Assist {
        let ((skv, sdh), (gkv, gdh)) = (target.heads(false), target.heads(true));
        let (own, inter, nh) = if target.ple > 0 { (256, 2048, 4) } else { (1024, 8192, target.nh) };
        let text = format!(
            r#"{{
            "model_type": "gemma4_assistant", "backbone_hidden_size": {hid}, "use_ordered_embeddings": false,
            "text_config": {{
                "hidden_size": {own}, "intermediate_size": {inter}, "num_attention_heads": {nh}, "vocab_size": 262144,
                "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size_per_layer_input": 0,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_key_value_heads": {skv}, "head_dim": {sdh}, "num_global_key_value_heads": {gkv}, "global_head_dim": {gdh},
                "sliding_window": 1024, "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": null
            }}
        }}"#,
            hid = target.hid
        );
        G4Assist::from_config_json(std::path::Path::new("/assist"), &text).unwrap()
    }

    pub(in super::super) fn assist12() -> G4Assist {
        assist(&dims(&b12()).unwrap())
    }

    fn load(ks: &[u64]) -> std::result::Result<(G4Dims, Draft), String> {
        let d = dims(&b12()).unwrap();
        let cfg = G4SpecCfg::new(G4Drafter::Assist(assist12()), ks)?;
        admit(&cfg, &d, false).map(|x| (d, Drafter::parts([x]).0.unwrap()))
    }

    #[test]
    fn a_drafting_step_runs_the_token_and_every_draft() {
        assert_eq!(step_rows(&[vec![4, 2], vec![]]), [1, 5, 3]);
        assert_eq!(step_rows(&[vec![4], vec![15, 7, 4]]), [1, 5, 16, 8]);
        let (d, draft) = load(&[4, 2]).unwrap();
        assert_eq!(draft.k, 4);
        let plain = Layout::plan(&d, 8192, &Extra::default()).unwrap();
        let l = Layout::plan(&d, 8192, &Extra { draft: Some(draft), ..Default::default() }).unwrap();
        let dr = l.draft.as_ref().unwrap();
        assert_eq!((plain.rows, l.rows), (1, 5));
        assert!(plain.draft.is_none() && plain.bytes.draft == 0 && l.bytes.draft > 0);
        assert_eq!(l.bytes.weights, plain.bytes.weights);
        // It reads the target's last ring and last global cache, and owns none.
        assert!(dr.dec.kv.iter().all(Option::is_none));
        let last = |g: bool| l.kv[(0..d.n_layers).rfind(|&x| d.is_global(x) == g).unwrap()].unwrap().k;
        assert!(dr.dec.seen.iter().enumerate().all(|(i, kv)| kv.k == last(dr.dec.d.is_global(i))));
    }

    #[test]
    fn a_load_announces_the_draft_counts_it_has_programs_for() {
        let mut steps = Steps::<u8>::new(Some(&[vec![4, 2], vec![]]));
        assert!(steps.block.is_none());
        let dr = steps.draft.as_mut().unwrap();
        dr.verify[1].insert(2, vec![0]);
        // no draft pass, so nothing is drafted
        assert_eq!((steps.drafts(Maker::Own), steps.room(8192, 5, Maker::Own, 4)), (vec![], None));
        steps.draft.as_mut().unwrap().draft.insert(2, vec![0]);
        assert_eq!((steps.drafts(Maker::Own), steps.room(8192, 5, Maker::Own, 4)), (vec![2], Some(2)));
        steps.draft.as_mut().unwrap().verify[0].insert(1, vec![0]);
        assert_eq!((steps.drafts(Maker::Own), steps.room(8192, 5, Maker::Own, 4)), (vec![4, 2], Some(4)));
        assert!(Steps::<u8>::new(None).drafts(Maker::Own).is_empty() && steps.drafts(Maker::Block).is_empty());
        // a block stands below the context whole
        let mut steps = Steps::<u8>::new(Some(&[vec![], vec![7]]));
        let dr = steps.block.as_mut().unwrap();
        dr.reach = 8;
        dr.draft.insert(2, vec![0]);
        dr.verify[0].insert(2, vec![0]);
        assert_eq!([4088, 4089].map(|pos| steps.room(4096, pos, Maker::Block, 7)), [Some(7), None]);
        assert!(steps.draft.is_none() && steps.room(4096, 5, Maker::Own, 7).is_none());
    }

    #[test]
    fn the_tokens_and_states_of_a_step_never_overlap() {
        let (d, draft) = load(&[4]).unwrap();
        let l = Layout::plan(&d, 4096, &Extra { draft: Some(draft), ..Default::default() }).unwrap();
        let dr = l.draft.as_ref().unwrap();
        let mut spans: Vec<Span> = (0..=dr.k).map(|i| dr.token(i).unwrap()).collect();
        spans.push(dr.picks(l.rows).unwrap());
        spans.extend((0..dr.k).flat_map(|i| dr.input(i).unwrap()));
        spans.sort_by_key(|s| s.address());
        assert!(spans.windows(2).all(|w| w[0].address() + w[0].bytes() <= w[1].address()));
        // The choices lie right behind the token lines: the host reads both at once.
        assert_eq!(dr.picks(l.rows).unwrap().address(), dr.tok.address() + dr.tok.bytes());
        assert_eq!(dr.tok.bytes(), u64::from(l.rows) * dr.token(0).unwrap().bytes());
    }

    #[test]
    fn drafters_this_backend_does_not_run_are_refused() {
        let d = dims(&b12()).unwrap();
        assert!(load(&[u64::from(MAX_ROWS)]).is_err());
        let mut two = assist12();
        two.glob = vec![false, true, false, true];
        let cfg = G4SpecCfg::new(G4Drafter::Assist(two), &[4]).unwrap();
        assert!(admit(&cfg, &d, false).unwrap_err().contains("one global layer"));
    }
}
