//! What the speculative runtime counts and reports: the statistics of a request, its label, the bytes it plans, and the checks of a drafter at load.

use super::*;

/// What a gated step's walk and lookup tail said about the rows they laid out for the next step
/// (entries 1..=3 of its `a_out`, [`dspine::GATE_WORDS`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GateReport {
    /// Rows the next step computes (the root and its acceptable drafts).
    pub valid: u64,
    /// Rows the walk trusts (the root and the drafts above its cut probability).
    pub trusted: u64,
    /// Prompt-lookup rows laid out (0: none).
    pub lookup: u64,
}

impl SpecRuntime {
    pub fn method_label(&self, temperature: f32) -> String {
        let ks: Vec<String> = self
            .widths
            .iter()
            .filter(|&&t| t > 1)
            .map(|t| (t - 1).to_string())
            .collect();
        let mode = if temperature > 0.0 {
            format!("T={temperature:.2}")
        } else {
            "greedy".to_string()
        };
        if let Some(tr) = &self.tree {
            let dv = self
                .mtp
                .as_ref()
                .filter(|m| m.nvd > 0)
                .map_or(String::new(), |m| format!(" draft-vocab {}", m.nvd));
            return format!(
                "{} {} BF16 {mode}{dv}",
                self.cfg.method_name(),
                tr.shape.name
            );
        }
        if let Some(m) = self.mtp.as_ref().filter(|m| m.nvd > 0) {
            return format!(
                "{} K={} BF16 {mode} draft-vocab {}",
                self.cfg.method_name(),
                ks.join(","),
                m.nvd
            );
        }
        // [step] the opt-in form that may leave K=0 is named in every report of a run
        let form = if self.vmconv.is_some() {
            " mme-verify"
        } else {
            ""
        };
        format!(
            "{} K={} BF16 {mode}{form}",
            self.cfg.method_name(),
            ks.join(",")
        )
    }
    /// `(address, bytes)` of every drafter context cache (valid after [`Self::allocate`]).
    pub(in crate::engine::qwen3) fn cache_regions(&self) -> Vec<(u64, u64)> {
        self.kv_addr.clone()
    }

    /// Row layout of the context cache `name`: the block drafters keep `{128, rows, 8}` bf16
    /// head-major caches (256 bytes per row), the MTP head a chunk-major one like the trunk's.
    pub(super) fn cache_layout(&self, name: &str, bytes: u64, max_chunks: u64) -> request_reset::CacheLayout {
        if name.starts_with('D') {
            let heads = 8;
            request_reset::CacheLayout::HeadMajor {
                heads,
                rows: bytes / (heads * 256),
            }
        } else {
            request_reset::CacheLayout::ChunkMajor { chunks: max_chunks }
        }
    }

    /// The buffers behind `planned_bytes`, by name: `[weights, kv, activations]`.
    pub fn planned_maps(&self) -> [&BTreeMap<String, u64>; 3] {
        [&self.weight_specs, &self.kv_specs, &self.act_specs]
    }

    /// `[weights, kv, scratch]` bytes this module adds to the device plan.
    /// [share] Where each step buffer placed in the prefill scratch region starts (offsets from
    /// the region's base, in the order of `shared_specs`) and the bytes the buffers need: the
    /// verified layout (`ds_shared_at` / `ds_shared_end`) folded over them. The plan's need and
    /// the addresses [`Self::allocate`] gives both come from this one fold.
    pub(super) fn shared_layout(&self) -> (Vec<u64>, u64) {
        use crate::verified::{ds_shared_at, ds_shared_end};
        let mut at = Vec::with_capacity(self.shared_specs.len());
        let mut end = 0u64;
        for &b in self.shared_specs.values() {
            let a = ds_shared_at(end);
            at.push(a);
            end = ds_shared_end(a, b);
        }
        (at, ds_shared_at(end))
    }

    /// [share] Bytes of the step buffers placed in the prefill scratch region (0: none).
    pub fn shared_bytes(&self) -> u64 {
        self.shared_layout().1
    }

    pub fn planned_bytes(&self) -> [u64; 3] {
        let sum = |m: &BTreeMap<String, u64>| m.values().map(|&b| align256(b)).sum::<u64>();
        [
            sum(&self.weight_specs),
            sum(&self.kv_specs),
            sum(&self.act_specs),
        ]
    }
}

/// Drafter calibration run: reads the GEMM input sites of the block the last launch drafted.
pub(super) fn calibrate_drafter(eng: &mut Qwen3Engine) -> Result<(), String> {
    let Qwen3Engine { specdec, dev, .. } = eng;
    let Some(rt) = specdec.as_mut() else {
        return Ok(());
    };
    let SpecRuntime { drafter, addr, .. } = rt;
    match drafter.as_mut() {
        Some(d) if d.calibrating() => d.calibrate_observe(dev, addr),
        _ => Ok(()),
    }
}

/// `sample_check` of a coupled DSpine block: walks the block again on the host from the card's
/// own scores, candidates and row scales (the CPU twin of `gaudium_ds_cwalk`) and compares the
/// drafts. `base` = the block anchor's sequence index. No-op for other drafters.
/// What the lookup check saw over a request.
#[derive(Debug, Default)]
pub(super) struct LookupCheckStat {
    pub(super) steps: u64,
    pub(super) used: u64,
    pub(super) by_n: BTreeMap<u64, u64>,
}

/// Debug (`--draft-lookup-check`): the ids and valid rows a step left for the next one (step
/// parity `q`) against [`dspine::lookup_twin`] on the request's tokens. `gen` = the generated
/// tokens from the first one (the first step's root) to the next step's root.
pub(super) fn check_lookup_rows(
    eng: &mut Qwen3Engine,
    q: usize,
    gen: &[i32],
    gated: bool,
    branch_min: u64,
    stat: &mut LookupCheckStat,
) -> Result<(), String> {
    let (dc, ids_addr, a_addr, chain_addr, walk_addr, mut seq) = {
        let rt = eng.specdec.as_ref().expect("spec runtime");
        let d = rt.drafter.as_ref().expect("the lookup rows are a DSpine drafter's");
        let chain = rt
            .addr
            .get("next_chain")
            .copied()
            .ok_or("lookup check: the step has no next_chain tensor")?;
        (
            d.cfg.clone(),
            rt.addr[&format!("sp_ids{q}")],
            rt.addr[&format!("sp_a{q}")],
            chain,
            rt.addr.get(dspine::GATE_WALK).copied(),
            rt.history.clone(),
        )
    };
    seq.extend_from_slice(gen);
    let w = dc.step_ids() as usize;
    let chain = read_i32s(eng, chain_addr, dc.block as usize)?;
    let got = read_i32s(eng, ids_addr, w)?;
    let (vw, cf, got_valid) = match (gated, walk_addr) {
        (true, Some(wa)) => {
            let walk = read_i32s(eng, wa, dspine::GATE_WORDS as usize)?;
            let next = read_i32s(eng, a_addr, dspine::GATE_WORDS as usize)?;
            if next[2] != walk[2] {
                return Err(format!(
                    "lookup check at token {}: the tail handed on {} trusted rows, the walk wrote {}",
                    seq.len() + gen.len(),
                    next[2],
                    walk[2]
                ));
            }
            (walk[1].max(0) as u64, walk[2].max(0) as u64, Some((next[1], next[3])))
        }
        (true, None) => return Err("lookup check: the gated step has no walk tensor".into()),
        (false, _) => (dc.block, dc.block, None),
    };
    if seq.last() != chain.first() {
        return Err(format!(
            "lookup check at token {}: the block's root {:?} is not the last verified token {:?}",
            seq.len(),
            chain.first(),
            seq.last()
        ));
    }
    let mode = if gated {
        dc.lookup_branch
    } else {
        crate::verified::LookupMode::LookTail
    };
    let want = dspine::lookup_twin(
        &seq,
        &chain,
        vw,
        cf,
        w,
        mode,
        dc.lookup_cap(),
        dc.lookup_nmin(gated),
        // (the threshold on the card when the step that laid these rows out was launched)
        if branch_min > 0 { branch_min } else { dc.lookup_branch_min },
        dc.lookup_branch_rows,
    );
    let want_laid = if want.used {
        want.valid.saturating_sub(1 + crate::verified::ds_lookup_cut(mode, dc.block - 1, cf))
    } else {
        0
    };
    if want.ids != got
        || got_valid.is_some_and(|(v, g)| v as i64 != want.valid as i64 || g as i64 != want_laid as i64)
    {
        // what the scan's members reported, and where the card's two history buffers differ
        // from the request's tokens (the one this step wrote holds all of them, the one it read
        // everything but the last steps' tokens; before the second step one of them is unwritten)
        let mut seen = String::new();
        let (part_addr, hist_addrs) = {
            let rt = eng.specdec.as_ref().expect("spec runtime");
            (
                rt.addr.get("pl_part").copied(),
                [rt.addr.get("sp_hist0").copied(), rt.addr.get("sp_hist1").copied()],
            )
        };
        if let Some(pa) = part_addr {
            let part = read_i32s(eng, pa, 48)?;
            let best: Vec<(i32, i32)> = part.chunks(2).map(|c| (c[0], c[1])).collect();
            seen += &format!("; scan members (tokens, end): {best:?}");
        }
        let settled = seq.len().saturating_sub(80);
        let per = (eng.stage_io.as_slice().len() / 4).max(1);
        for (b, addr) in hist_addrs.iter().enumerate() {
            let Some(addr) = *addr else { continue };
            let (mut bad, mut first, mut last) = (0usize, None, 0usize);
            let mut at = 0usize;
            while at < settled {
                let n = per.min(settled - at);
                let got = read_i32s(eng, addr + (at * 4) as u64, n)?;
                for (i, (g, w)) in got.iter().zip(&seq[at..at + n]).enumerate() {
                    if g != w {
                        bad += 1;
                        first.get_or_insert(at + i);
                        last = at + i;
                    }
                }
                at += n;
            }
            seen += &format!(
                "; history buffer {b}: {bad} of its first {settled} positions differ from the request's tokens{}",
                first.map_or(String::new(), |f| format!(" (first {f}, last {last})"))
            );
        }
        return Err(format!(
            "lookup check at token {}: the card laid out {got:?} (valid rows, lookup rows {got_valid:?}), the host twin {:?} (valid rows {}, lookup rows {want_laid}; match of {} tokens ending at {}, walk rows {vw}, trusted {cf}, chain {chain:?}){seen}",
            seq.len(),
            want.ids,
            want.valid,
            want.n,
            want.p
        ));
    }
    stat.steps += 1;
    stat.used += u64::from(want.used);
    *stat.by_n.entry(want.n).or_insert(0) += 1;
    Ok(())
}

pub(super) fn check_coupled_walk(eng: &mut Qwen3Engine, base: u32) -> Result<(), String> {
    let Some(rt) = eng.specdec.as_ref() else {
        return Ok(());
    };
    let Some(d) = rt.drafter.as_ref().filter(|d| d.has_coupled()) else {
        return Ok(());
    };
    let s_rows = (d.cfg.block - 1) as usize;
    let (a_sc, a_cand, a_cs, a_dr) = (
        rt.addr["blk_scores"],
        rt.addr["blk_cand"],
        rt.addr["blk_cwcs"],
        rt.addr["blk_drafts"],
    );
    let dev_p = eng.samp.as_ref().expect("on-card sampler").dev;
    if (dev_p.i[3] & crate::sampler::F_COUPLED) == 0 {
        return Ok(());
    }
    let f32s = |eng: &mut Qwen3Engine, addr: u64, n: usize| -> Result<Vec<f32>, String> {
        eng.dev
            .copy_d2h_pinned_sync(addr, &mut eng.stage_io, n * 4)
            .map_err(|e| format!("sample-check D2H: {e}"))?;
        Ok(eng.stage_io.as_slice()[..n * 4]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    };
    let scores = f32s(eng, a_sc, 16 * 16 * s_rows)?;
    let cs_all = f32s(eng, a_cs, 64 * s_rows)?;
    let cs: Vec<f32> = (0..s_rows).map(|s| cs_all[s * 64]).collect();
    let cand = read_i32s(eng, a_cand, 16 * (s_rows + 1))?;
    let card = read_i32s(eng, a_dr, s_rows)?;
    let host = crate::sampler::ds_cwalk(&scores, &cand, &cs, s_rows, &dev_p, base);
    let bad = host.iter().zip(&card).filter(|(h, c)| h != c).count() as u64;
    let rt = eng.samp.as_mut().expect("on-card sampler");
    rt.walk_rows += s_rows as u64;
    rt.walk_bad += bad;
    if bad > 0 && rt.walk_bad <= 8 * s_rows as u64 {
        eprintln!(
            "[gaudium] SAMPLE-CHECK coupled walk mismatch at anchor index {base}: card {card:?}, host twin {host:?}"
        );
    }
    Ok(())
}
