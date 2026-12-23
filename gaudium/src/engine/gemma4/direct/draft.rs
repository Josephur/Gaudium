//! Drafting on Gemma 4 Direct with the size's own `-assistant` checkpoint.
//!
//! A drafting step is one submission: `k` passes of the drafter, one token each, then the target
//! over `k + 1` rows, the last chosen token and the drafts. The host reads both back in one
//! transfer, takes the target's choices up to the first draft that differs, and names the row the
//! next step's drafts start from. A pass of the drafter reads the target's caches below the cursor
//! and writes none; a refused draft's rows are overwritten by the next step before a row attends
//! them. So every token is the target's choice, whatever was drafted.
use super::plan::{Draft, Layout, STEP_ROWS};
use super::program::{groups, width_for, Emit};
use super::runtime::{put, put_mat, spread, submit, Prep, Resident, Result};
use crate::engine::gemma4::spec::{pack_assist_weight, G4Assist, G4Drafter, G4SpecCfg};
use crate::engine::gemma4::G4Dims;
use crate::engine::qwen4::direct::device::Lease;
use crate::live_report::LiveReporter;
use crate::safetensors::SafetensorsStore;
#[cfg(test)]
use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, PreparedDag, ResidentBuffer};

/// The drafter a load runs, checked against the target.
// TODO(rusty-bends-overhaul): an admitted drafter reads caches of the target's own head shapes, and
// has one global layer at most, whose partials no other layer of its pass writes.
pub(super) fn admit(cfg: &G4SpecCfg, d: &G4Dims) -> std::result::Result<Draft, String> {
    let G4Drafter::Assist(a) = &cfg.drafter else {
        return Err("Gemma 4 Direct drafts with the size's -assistant checkpoint; block drafters come in a later step".into());
    };
    if a.ordered.is_some() {
        return Err("Gemma 4 Direct does not run a drafter with ordered embeddings yet (the E sizes)".into());
    }
    if a.glob.iter().filter(|&&g| g).count() > 1 {
        return Err("Gemma 4 Direct runs a drafter with one global layer at most".into());
    }
    cfg.check_target(d)?;
    Ok(Draft { d: a.decoder_dims(d), k: u32::try_from(cfg.kmax()).map_err(|_| "a draft width beyond 32 bits")? })
}

/// What a drafting load runs beside the plain programs.
pub(super) struct DraftPrograms<P> {
    /// The draft counts a step may make, and for each, by chunk count, the target's programs over
    /// the token and its drafts.
    ks: Vec<u32>,
    verify: Vec<Vec<Vec<P>>>,
    /// By pass, then by chunk count, the drafter's program.
    draft: Vec<Vec<P>>,
}

/// The rows a step of a load that drafts `ks` tokens may run: a plain step's, and a draft count's
/// with the token before it.
pub(super) fn step_rows(ks: &[u32]) -> Vec<u32> {
    std::iter::once(STEP_ROWS).chain(ks.iter().map(|k| k + STEP_ROWS)).collect()
}

impl<P> DraftPrograms<P> {
    pub(super) fn all(self) -> impl Iterator<Item = P> {
        self.verify.into_iter().flatten().flatten().chain(self.draft.into_iter().flatten())
    }
}

/// The target's programs of a step of `n` rows by chunk count. A step of one row embeds the token
/// in the first flow's ids and leaves its choice there; a longer one takes the drafter's tokens.
pub(super) fn step_programs<P>(e: &Emit<'_>, widths: &[u32], n: u32, prep: &mut Prep<'_, P>) -> Result<Vec<Vec<P>>> {
    let l = e.l;
    let d = &l.d;
    let drafted = if n > STEP_ROWS { Some(l.draft.as_ref().ok_or("a longer step without a drafter")?) } else { None };
    let layers = groups(d);
    let mut step = Vec::with_capacity(widths.len());
    for &nch in widths {
        let mut v = Vec::with_capacity(layers.len());
        for g in &layers {
            v.push(prep(&format!("{n}-row step layers {g:?} over {nch} chunks"), &mut |p, b| {
                if g.start == 0 {
                    match drafted {
                        Some(dr) => e.embed_drafted(p, b, dr, n)?,
                        None => e.embed(p, b, 0, &l.step[0], n)?,
                    }
                }
                for w in g.clone() {
                    let a = &l.step[w];
                    e.pre(p, b, w, a, n)?;
                    if d.is_global(w) {
                        e.chunks(p, b, w, a, n, 0, nch)?;
                        e.merge(p, b, a, n, nch)?;
                    } else {
                        e.ring(p, b, w, a, n)?;
                    }
                    e.post(p, b, w, a, l.step.get(w + 1).map_or(l.fin, |x| x.h), n)?;
                }
                if g.end == d.n_layers {
                    let ids = drafted.map_or(Ok(l.tile[0].flow.ids), |dr| dr.picks(n))?;
                    e.readout(p, b, n, ids)?;
                }
                Ok(())
            })?);
        }
        step.push(v);
    }
    Ok(step)
}

/// The programs of a load that drafts `ks` tokens a step.
pub(super) fn programs<P>(e: &Emit<'_>, widths: &[u32], ks: &[u32], prep: &mut Prep<'_, P>) -> Result<Option<DraftPrograms<P>>> {
    let Some(dr) = &e.l.draft else { return Ok(None) };
    let verify = ks.iter().map(|&k| step_programs(e, widths, k + STEP_ROWS, prep)).collect::<Result<_>>()?;
    let mut draft = Vec::with_capacity(dr.k as usize);
    for i in 0..dr.k {
        let mut pass = |&nch: &u32| prep(&format!("draft {i} over {nch} chunks"), &mut |p, b| e.draft(p, b, dr, i, nch));
        draft.push(widths.iter().map(&mut pass).collect::<Result<_>>()?);
    }
    Ok(Some(DraftPrograms { ks: ks.to_vec(), verify, draft }))
}

/// Uploads the drafter's weights.
pub(super) fn load(s: &mut DagSession, hbm: ResidentBuffer, l: &Layout, a: &G4Assist, live: &LiveReporter, lease: &Lease) -> Result<()> {
    let dr = l.draft.as_ref().ok_or("a layout without its drafter")?;
    let store = SafetensorsStore::open(&a.dir).map_err(|e| format!("open the drafter: {e}"))?;
    let w = |name: &str| pack_assist_weight(&store, a, name).map_err(|e| -> Box<dyn std::error::Error> { e.into() });
    let base = l.base;
    live.set_phase("loading", "uploading the Gemma 4 drafter");
    for (m, name) in [(dr.table, "gd_table"), (dr.pre, "gd_pre"), (dr.post, "gd_post")] {
        put_mat(s, hbm, base, m, &w(name)?).map_err(|e| format!("{name}: {e}"))?;
    }
    put(s, hbm, base, dr.dec.w_final, &w("gd_w_final")?)?;
    for (i, lw) in dr.dec.layers.iter().enumerate() {
        lease.verify()?;
        let name = |x: &str| format!("gd{i}_{x}");
        for (span, x) in [(lw.w_in, "w_in"), (lw.w_pa, "w_pa"), (lw.w_post, "w_post"), (lw.w_pf, "w_pf"), (lw.qn, "qn_w")] {
            put(s, hbm, base, span, &w(&name(x))?)?;
        }
        put(s, hbm, base, lw.ls, &spread(&w(&name("ls"))?, dr.dec.hp)?)?;
        for (m, x) in [(lw.q, "W_qg"), (lw.o, "W_o"), (lw.gate, "W_gate"), (lw.up, "W_up"), (lw.down, "W_down")] {
            put_mat(s, hbm, base, m, &w(&name(x))?).map_err(|e| format!("{}: {e}", name(x)))?;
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
    /// The largest draft count of the load that a step at `pos` has room for, `k` at most.
    // TODO(rusty-bends-overhaul): a step of the returned count writes positions below the context.
    pub(super) fn draft_room(&self, pos: u32, k: u32) -> Option<u32> {
        let ks = &self.progs.as_ref()?.draft.as_ref()?.ks;
        ks.iter().copied().filter(|&x| x <= k && pos + x < self.layout.ctx).max()
    }

    /// Drafts `k` tokens after `token`, which stands at `pos`, and runs the target over all of
    /// them. `state`: the row of the last step whose choice `token` is.
    pub(super) fn speculate(&mut self, pos: u32, token: u32, state: u32, k: u32, lease: &Lease) -> Result<Drafted> {
        if self.draft_room(pos, k) != Some(k) {
            return Err(format!("{k} drafts behind position {pos} of a {}-position load", self.layout.ctx).into());
        }
        let n = k + STEP_ROWS;
        let dr = self.layout.draft.as_ref().ok_or("a load without a drafter")?;
        let (first, sel, all, picks) = (dr.token(0)?, dr.sel, dr.tok, dr.picks(n)?);
        if state >= self.layout.rows {
            return Err(format!("row {state} of a step of {} rows", self.layout.rows).into());
        }
        self.put_words(first, &[token])?;
        self.put_words(sel, &[state])?;
        self.put_words(self.layout.tile[0].flow.cursor, &[pos])?;
        lease.before_program()?;
        let Self { session, progs, taps, .. } = &mut *self;
        if let Some(taps) = &taps {
            taps.rewrite();
        }
        let pr = progs.as_ref().ok_or("Gemma 4 Direct programs were released")?;
        let dp = pr.draft.as_ref().ok_or("a load without a drafter")?;
        let missing = "a drafting step past the widest programs";
        let (behind, last) = (width_for(&pr.widths, pos).ok_or(missing)?, width_for(&pr.widths, pos + k).ok_or(missing)?);
        let at = dp.ks.iter().position(|&x| x == k).ok_or("a draft count without programs")?;
        let mut seq: Vec<&PreparedDag> = dp.draft[..k as usize].iter().map(|pass| &pass[behind]).collect();
        seq.extend(&dp.verify[at][last]);
        submit(session, taps, &seq, "Gemma 4 drafting step")?;
        let raw = self.read(all, all.bytes())?;
        let word = |at: usize| raw.get(at..at + 4).and_then(|b| b.try_into().ok()).map(u32::from_le_bytes).ok_or("a short draft readback");
        let line = (all.bytes() / u64::from(self.layout.rows + 1)) as usize;
        let from = (picks.address() - all.address()) as usize;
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

    /// The own drafter of a size without per-layer inputs: four layers with the target's heads.
    pub(in super::super) fn assist(target: &G4Dims) -> G4Assist {
        let ((skv, sdh), (gkv, gdh)) = (target.heads(false), target.heads(true));
        let text = format!(
            r#"{{
            "model_type": "gemma4_assistant", "backbone_hidden_size": {hid}, "use_ordered_embeddings": false,
            "text_config": {{
                "hidden_size": 1024, "intermediate_size": 8192, "num_attention_heads": {nh}, "vocab_size": 262144,
                "num_hidden_layers": 4, "num_kv_shared_layers": 4, "hidden_size_per_layer_input": 0,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "num_key_value_heads": {skv}, "head_dim": {sdh}, "num_global_key_value_heads": {gkv}, "global_head_dim": {gdh},
                "sliding_window": 1024, "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": null
            }}
        }}"#,
            hid = target.hid,
            nh = target.nh
        );
        G4Assist::from_config_json(std::path::Path::new("/assist"), &text).unwrap()
    }

    pub(in super::super) fn assist12() -> G4Assist {
        assist(&dims(&b12()).unwrap())
    }

    fn load(ks: &[u64]) -> std::result::Result<(G4Dims, Draft), String> {
        let d = dims(&b12()).unwrap();
        let cfg = G4SpecCfg::new(G4Drafter::Assist(assist12()), ks)?;
        admit(&cfg, &d).map(|x| (d, x))
    }

    #[test]
    fn a_drafting_step_runs_the_token_and_every_draft() {
        assert_eq!(step_rows(&[4, 2]), [1, 5, 3]);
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
    fn the_tokens_and_states_of_a_step_never_overlap() {
        let (d, draft) = load(&[4]).unwrap();
        let l = Layout::plan(&d, 4096, &Extra { draft: Some(draft), ..Default::default() }).unwrap();
        let dr = l.draft.as_ref().unwrap();
        let mut spans: Vec<Span> = (0..=dr.k).map(|i| dr.token(i).unwrap()).collect();
        spans.push(dr.picks(l.rows).unwrap());
        spans.extend((0..dr.k).flat_map(|i| dr.input(i).unwrap()));
        spans.sort_by_key(|s| s.address());
        assert!(spans.windows(2).all(|w| w[0].address() + w[0].bytes() <= w[1].address()));
        // Token lines and the choices stay inside the buffer the host reads at once.
        let end = |s: Span| s.address() + s.bytes();
        assert!(end(dr.picks(l.rows).unwrap()) <= end(dr.tok));
    }

    #[test]
    fn drafters_this_backend_does_not_run_are_refused() {
        let d = dims(&b12()).unwrap();
        assert!(load(&[u64::from(MAX_ROWS)]).is_err());
        let mut ordered = assist12();
        ordered.ordered = Some((2048, 32, 128));
        let cfg = G4SpecCfg::new(G4Drafter::Assist(ordered), &[4]).unwrap();
        assert!(admit(&cfg, &d).unwrap_err().contains("ordered"));
        let mut two = assist12();
        two.glob = vec![false, true, false, true];
        let cfg = G4SpecCfg::new(G4Drafter::Assist(two), &[4]).unwrap();
        assert!(admit(&cfg, &d).unwrap_err().contains("one global layer"));
    }
}
