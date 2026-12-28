//! Acceptance: the host twins of the accept kernel, the host's own picks, and the decode loop that takes what a step accepted.

use super::*;

pub(in crate::engine::qwen3) fn write_i32s(eng: &mut Qwen3Engine, writes: &[(u64, &[i32])]) -> Result<(), String> {
    crate::engine::graph_shared::write_i32s(&eng.dev, &mut eng.stage_io, writes)
}

/// [lanes] One single-row step of the active lane over `nch` chunks with its step buffers of
/// parity `p` (the narrowest step, which drafts nothing), as a single stream steps near the end
/// of its context. `samp` = the lane's sampler parameters `(samp_f, samp_i)`; `tap_slot`: the
/// buffer of the tapped tensors the step writes (the lanes' turn, `ins_rt::launch_lanes`).
/// Returns the emitted tokens (a negative value ends the list).
pub(in crate::engine::qwen3) fn lane_single_row_step(
    eng: &mut Qwen3Engine,
    sampled: bool,
    p: usize,
    nch: u64,
    samp: (u64, u64),
    tap_slot: u64,
) -> Result<Vec<i32>, String> {
    ensure_step_as(eng, sampled, 1, nch)?;
    {
        let rt = eng.specdec.as_ref().expect("spec runtime");
        let mut pool = rt.step_pool(p, &eng.weights_addr, &eng.kv_addr, &eng.gdn_state);
        ins_rt::bind_slot(&rt.tap_names, &rt.addr, tap_slot, &mut pool);
        pool.insert(crate::engine::sampler::SAMP_F.into(), samp.0);
        pool.insert(crate::engine::sampler::SAMP_I.into(), samp.1);
        let step = if sampled {
            &rt.ssteps[&(1, nch)]
        } else {
            &rt.steps[&(1, nch)]
        };
        let exact = select_exact_bindings(&step.recipe, &pool)?;
        step.recipe
            .launch_checked(&eng.dev, &exact)
            .map_err(|e| format!("launch spec step (lane, T=1, C={nch}): {e}"))?;
    }
    // SAFETY: the compute stream belongs to `eng.dev`.
    unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
        .map_err(|e| format!("sync spec step (lane, T=1): {e}"))?;
    let addr = eng.specdec.as_ref().expect("spec runtime").addr[&format!("sp_emit{p}")];
    read_i32s(eng, addr, 1)
}

pub(in crate::engine::qwen3) fn read_i32s(eng: &mut Qwen3Engine, addr: u64, n: usize) -> Result<Vec<i32>, String> {
    crate::engine::graph_shared::read_i32s(&eng.dev, &mut eng.stage_io, addr, n)
}

/// [host picks] Row `i` of the verify step at `cursor` read back (its logits at `addr_logits`)
/// and picked by `reader` (`Readout::pick`: penalties, `logit_bias` and the grammar's mask, then
/// greedy or the position's sample) as the request's generated token `index0 + i` at sequence
/// index `cursor + i + 1`; with its log-probability entry when the request asks.
pub(super) fn host_pick_row(
    eng: &mut Qwen3Engine,
    reader: &mut super::super::direct::Readout<'_>,
    addr_logits: u64,
    cursor: u64,
    i: usize,
    index0: usize,
) -> Result<(i32, Option<crate::logprobs::TokenLogprob>), String> {
    let rb = eng.spec.vocab as usize * 2;
    if rb > eng.stage_io.len() {
        return Err(format!("host pick: a {rb}-byte row does not fit the {}-byte staging buffer", eng.stage_io.len()));
    }
    let pos = cursor + i as u64 + 1;
    let pos32 = u32::try_from(pos).map_err(|_| format!("host pick: position {pos} exceeds u32"))?;
    eng.dev
        .copy_d2h_pinned_sync(addr_logits + (i * rb) as u64, &mut eng.stage_io, rb)
        .map_err(|e| format!("host pick: read verify row {i} D2H: {e}"))?;
    let mut row: Vec<u16> = eng.stage_io.as_slice()[..rb]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect();
    eng.breaker_logits(&row, pos32)?;
    // (a forced token's fork record belongs to the K = 0 loop, which forced requests run)
    let mut scratch = Qwen3GenReport::default();
    // (`argmax` is read only by a request that is not host-picked)
    let c = reader.pick(&mut scratch, index0 + i, pos32, 0, &mut row)?;
    Ok((c.token, c.probabilities))
}

/// [host picks] The step buffers of one parity a host fix writes: the row the DeltaNet state
/// resumes from (`sp_a`), the cursor (`sp_cur`), the ids (`sp_ids`, row 0) and, with
/// prompt-lookup rows, the history (`sp_hist`: address and bytes).
pub(in crate::engine::qwen3) struct FixBufs {
    pub a: u64,
    pub cur: u64,
    pub ids: u64,
    pub hist: Option<(u64, u64)>,
}

impl FixBufs {
    /// The single stream's buffers of parity `q`.
    pub(super) fn single(rt: &SpecRuntime, q: usize) -> Self {
        let hist = rt
            .addr
            .get(&format!("sp_hist{q}"))
            .map(|&h| (h, rt.act_specs.get(&format!("sp_hist{q}")).copied().unwrap_or(0)));
        Self {
            a: rt.addr[&format!("sp_a{q}")],
            cur: rt.addr[&format!("sp_cur{q}")],
            ids: rt.addr[&format!("sp_ids{q}")],
            hist,
        }
    }
}

/// [host picks] Corrects the inputs the card left for the next step (buffers `bufs`) to the
/// host's tokens `host` of the step at `cursor` (`fix` from [`host_fix`]): the row its DeltaNet
/// state resumes from, its cursor, its row 0, and, with prompt-lookup rows, the history the
/// host's tokens take (the token at sequence index `i` is history element `i`). The drafts the
/// card wrote after row 0 stay: a draft only proposes.
pub(in crate::engine::qwen3) fn write_host_fix(
    eng: &mut Qwen3Engine,
    bufs: FixBufs,
    (a, next_cursor, anchor): (u64, u64, i32),
    cursor: u64,
    host: &[i32],
) -> Result<(), String> {
    let a = [i32::try_from(a).map_err(|_| "host pick: row exceeds i32")?];
    let cur = [i32::try_from(next_cursor).map_err(|_| "host pick: cursor exceeds i32")?];
    let row0 = [anchor];
    let mut writes: Vec<(u64, &[i32])> = vec![(bufs.a, &a), (bufs.cur, &cur), (bufs.ids, &row0)];
    if let Some((h, bytes)) = bufs.hist {
        // TODO(rusty-bends-overhaul): the history write lies inside the history buffer.
        let (off, end) = host_hist_span(cursor, host.len() as u64)?;
        if end > bytes {
            return Err(format!("host pick: history bytes {off}..{end} past its {bytes}-byte buffer"));
        }
        writes.push((h + off, host));
    }
    write_i32s(eng, &writes)
}

/// [host picks] Byte span of the history elements the host's `n` tokens after the token at
/// `cursor` take (elements `cursor + 1 ..= cursor + n`).
pub(super) fn host_hist_span(cursor: u64, n: u64) -> Result<(u64, u64), String> {
    let off = cursor.checked_add(1).and_then(|c| c.checked_mul(4));
    let end = off.and_then(|o| n.checked_mul(4).and_then(|b| o.checked_add(b)));
    off.zip(end).ok_or_else(|| "host pick: history offset overflows".to_string())
}

/// [gate] The drafts a step of width `k` may accept: the gate's bound on its valid rows
/// (`ds_accept_cap`) when the gate is on, else every draft it verifies.
pub(super) fn accept_cap(gate_on: bool, gate_rows: u64, k: u64) -> u64 {
    if gate_on {
        crate::verified::ds_accept_cap(gate_rows, k + 1)
    } else {
        k
    }
}

/// [ghost] Reads the drafts of the step whose block of ids is at `ids_addr` (rows 1 ..= the
/// verified window, `ghost::rows`) and hands them to the request's tap. Observation only: a
/// read on the copy stream of ids no launch writes now.
#[allow(clippy::too_many_arguments)]
pub(super) fn ghost_out(
    eng: &mut Qwen3Engine,
    tap: &crate::ghost::GhostTap,
    ids_addr: u64,
    width: u64,
    cap: u64,
    room: u64,
    blk: usize,
    before_report: bool,
) -> Result<(), String> {
    let rows = crate::ghost::rows(width, cap, room, blk as u64);
    if rows == 0 {
        return Ok(());
    }
    // (rows + 1 <= blk: the window ends inside the block, `ghost_rows_in_block`)
    let ids = read_i32s(eng, ids_addr, rows as usize + 1)?;
    tap.emit(&crate::ghost::GhostDraft {
        ids: ids[1..].to_vec(),
        width,
        before_report,
    });
    Ok(())
}

/// Result of the speculative decode phase, folded into the engine's report by the caller.
pub(in crate::engine::qwen3) struct SpecDecodeOut {
    pub decode_ms: f64,
    pub decode_tokens: usize,
    pub stopped_by_eos: bool,
    pub stopped_by_cancel: bool,
    pub stats: SpecStats,
}

/// Speculative decode phase: continues after the prefill produced `generated[0]` at position
/// `prompt_len`, with the DeltaNet state of the prompt in slot 0 of ring `gdn_parity`.
#[allow(clippy::too_many_arguments)]
pub(in crate::engine::qwen3) fn decode(
    eng: &mut Qwen3Engine,
    prompt_len: usize,
    params: &Qwen3GenParams,
    budget: &mut SequenceBudget,
    is_eos: &impl Fn(i32) -> bool,
    is_cancelled: &impl Fn() -> bool,
    on_token: &mut impl FnMut(i32),
    generated: &mut Vec<i32>,
    gdn_parity: usize,
) -> Result<SpecDecodeOut, String> {
    // A sampled request (only routed here when `handles_sampled`) launches the sampled step
    // family; everything else in this loop is the same.
    let sampled = params.temperature > 0.0;
    let check = sampled && params.sample_check;
    // [host picks] a penalised or constrained request: the host picks every emitted row
    let host_picks = params.host_picked();
    if host_picks && !eng.specdec.as_ref().is_some_and(|rt| rt.verifies_host_picks()) {
        return Err("internal: a host-picked request reached a speculative loop that does not verify host picks".into());
    }
    // --- mtptree: tree steps have their own loop ---
    if eng.specdec.as_ref().is_some_and(|rt| rt.tree.is_some()) {
        return tree_step::decode(
            eng,
            prompt_len,
            params,
            budget,
            is_eos,
            is_cancelled,
            on_token,
            generated,
            gdn_parity,
        );
    }
    if eng.dev.is_undrained() || eng.stage_io.is_empty() {
        return Err("speculative decode: device or staging buffer unavailable after an unconfirmed drain".into());
    }
    let t_decode = Instant::now();
    let first_tok = *generated.last().expect("prefill produced the first token");
    // [host picks] the request's penalty ledger and grammar as the prefill left them (its first
    // token committed), taken over by the shared per-position pick
    let mut reader = host_picks.then(|| {
        super::super::direct::Readout::resume(params, eng.spec.vocab, std::mem::take(&mut eng.pen), eng.gram.take())
    });
    let n0 = generated.len();
    let mut p = gdn_parity;
    let df2_fusion = dfusion_wave::BlockTap::attach(eng, params, first_tok)?;
    // [step] MME verify rows: the prefill left blobs in state buffer `p`; the steps read the
    // matrix layout, converted into the other buffer (see `step_pool`)
    if let Some(vc) = eng.specdec.as_ref().and_then(|rt| rt.vmconv.as_ref()) {
        vc.launch(&eng.dev, p)?;
    }
    let mut cursor = prompt_len as u64;
    let mut stats = SpecStats::default();
    let mut stopped_by_eos = false;
    let mut stopped_by_cancel = false;

    let (widths, blk, addr_tokens, tok_addrs, is_ls, oracle, fusion) = {
        let rt = eng.specdec.as_mut().expect("spec runtime");
        let fusion = if matches!(rt.cfg.method, SpecMethod::DFusion) {
            Some(params.dfusion.as_ref().filter(|tap| tap.active)
                .ok_or("a DFusion verifier needs a promoted head or K=0")?)
        } else {
            None
        };
        let oracle = match &rt.cfg.method {
            SpecMethod::DFusion => None,
            SpecMethod::Oracle { requests } => {
                Some(requests.get(rt.request_idx).cloned().ok_or_else(|| {
                    format!("oracle drafter: no stream for request {}", rt.request_idx)
                })?)
            }
            SpecMethod::DSpine { .. } | SpecMethod::DFlash2 { .. } => None,
            SpecMethod::Mtp { .. } | SpecMethod::OracleTree { .. } => None,
            SpecMethod::Assistant { .. } | SpecMethod::LayerSkip { .. } => None,
        };
        rt.request_idx += 1;
        let is_ls = rt.layer_skip.is_some();
        let addr_tokens = rt.addr.get("tokens").copied().unwrap_or(0);
        let tok_addrs = if is_ls {
            [rt.addr["sp_tok0"], rt.addr["sp_tok1"]]
        } else {
            [addr_tokens, addr_tokens]
        };
        (
            rt.widths.clone(),
            (rt.act_specs["sp_ids0"] / 4) as usize,
            addr_tokens,
            tok_addrs,
            is_ls,
            oracle,
            fusion,
        )
    };
    if lp_rt::wanted(params) {
        // every launch of this loop has at most `blk` rows
        lp_rt::loop_fits(eng, blk as u64)?;
    }
    let addr_logits = eng.specdec.as_ref().unwrap().addr["logits"];
    let logits_bytes = eng.specdec.as_ref().unwrap().verify_logits_bytes();
    let mut ks: Vec<u64> = widths.iter().filter(|&&t| t > 1).map(|t| t - 1).collect();
    // [step] a request may pin one of the engine's widths (width-policy measurements)
    if let Some(k) = params.force_draft_k.filter(|k| ks.contains(k)) {
        ks = vec![k];
    }
    // launch times of the widths measured by earlier requests of this engine (per step family)
    let mut policy = SignalPolicy::new(WidthPolicy::with_cost(
        &ks,
        eng.specdec.as_ref().unwrap().width_cost[usize::from(sampled)].clone(),
    ));
    // [area] rows x KV chunks a step may have
    let (row_area, max_chunks) = (eng.specdec.as_ref().unwrap().row_area, eng.max_chunks);
    let kmax = ks.iter().copied().max().unwrap_or(0) as usize;
    // a request may pin one of the engine's widths (measurement runs)
    let force_k = params.spec_k.filter(|k| ks.contains(k));
    // (the one-row step of an MTP chain runs neither the drafter nor the lookup tail)
    let one_row_tail = eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_none());
    // MTP chain: a step verifies drafts the step before it produced (the first block drafts the
    // widest), and the width chosen at its enqueue is also what IT drafts for the next step
    // (an MTP step's drafts follow the width chosen next; with lookup rows its block is fixed)
    let is_mtp = eng
        .specdec
        .as_ref()
        .is_some_and(|rt| rt.mtp.is_some() && rt.lookup_rows() == 0);
    let mut mtp_avail = kmax as u64;
    stats.accept_hist = vec![0; kmax + 1];
    stats.verified = vec![0; kmax];

    // Oracle drafts for the step whose row 0 is generated token index `n - 1`.
    let oracle_ids = |o: &OracleRequest, gen: &[i32]| -> Vec<i32> {
        let n = gen.len();
        let mut ids = vec![*gen.last().unwrap(); blk];
        for (j, slot) in ids.iter_mut().enumerate().skip(1) {
            let idx = n + j - 1;
            let mut d = o.stream.get(idx).copied().unwrap_or(0);
            if o.corrupt.contains(&idx) {
                d = if d == 0 { 1 } else { d - 1 };
            }
            *slot = d;
        }
        ids
    };

    // Step-parity scalars of the first step, and its ids.
    let (a_addr, cur_addr, ids_addr) = {
        let rt = eng.specdec.as_ref().unwrap();
        (
            rt.addr[&format!("sp_a{p}")],
            rt.addr[&format!("sp_cur{p}")],
            rt.addr[&format!("sp_ids{p}")],
        )
    };
    let mut first_ids: Vec<i32> = if is_ls {
        Vec::new()
    } else if let Some(tap) = fusion {
        tap.seed_chain(generated, blk)?
    } else if let Some(o) = &oracle {
        oracle_ids(o, generated)
    } else if eng.specdec.as_ref().is_some_and(|rt| rt.mtp.is_some()) {
        // --- mtptree: the MTP head's first block ---
        mtp::first_block(eng, first_tok, cursor, blk)?
    } else {
        let drafts = {
            let Qwen3Engine {
                specdec,
                dev,
                stage_io,
                ..
            } = eng;
            let rt = specdec.as_mut().unwrap();
            if let Some(d) = rt.dflash2.as_mut() {
                d.launch_block0(dev, stage_io, first_tok, cursor as i32)?
            } else {
                let d = rt.drafter.as_mut().expect("drafter");
                d.launch_block0(dev, stage_io, first_tok, cursor as i32, sampled)?
            }
        };
        if check {
            check_coupled_walk(eng, cursor as u32)?;
        }
        calibrate_drafter(eng)?;
        if df2_fusion.is_some() && drafts.len() != dfusion_wave::K as usize {
            return Err(format!(
                "DFusion DFlash2: block0 returned {} drafts, expected {}",
                drafts.len(),
                dfusion_wave::K
            ));
        }
        let mut ids = vec![first_tok];
        ids.extend_from_slice(&drafts);
        // (rows past the block: the last draft again, as the lookup kernel fills them when it
        // finds no match)
        let last = *ids.last().expect("the anchor");
        ids.resize(blk, last);
        ids
    };
    let df2_first_k = if let Some(block) = &df2_fusion {
        let cancelled = is_cancelled();
        stopped_by_cancel |= cancelled;
        let width = dfusion_wave::first_step_k(
            budget.remaining(), cancelled, eng.max_ctx, cursor, max_chunks, row_area,
        );
        block.first(&mut first_ids, first_tok, width)?;
        width
    } else {
        None
    };
    // prompt-lookup rows: the request's token history up to the first step's root, on the card
    // (the buffer the first step reads; every step's lookup tail rewrites the whole history
    // into the other one, so the host writes it once)
    let hist_addrs: Vec<u64> = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.addr.get(&format!("sp_hist{p}")).copied())
        .into_iter()
        .collect();
    if !hist_addrs.is_empty() {
        let mut hist: Vec<i32> = eng.specdec.as_ref().unwrap().history.clone();
        if hist.len() != prompt_len {
            return Err(format!(
                "prompt lookup: the history holds {} tokens for a prompt of {prompt_len}",
                hist.len()
            ));
        }
        hist.push(first_tok);
        let per = (eng.stage_io.as_slice().len() / 4).max(1);
        for &hist_addr in &hist_addrs {
            for (c, part) in hist.chunks(per).enumerate() {
                write_i32s(eng, &[(hist_addr + (c * per * 4) as u64, part)])?;
            }
        }
    }
    // [step] replay form: the first step replays nothing (its cursor equals `sp_rp_first`)
    let cur0_addr = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.addr.get("sp_rp_first").copied());
    let cur0 = [cursor as i32];
    // [gate] the first step runs every row: its block came from the ungated first-block recipe
    let gate_on = !sampled
        && eng
            .specdec
            .as_ref()
            .and_then(|rt| rt.drafter.as_ref())
            .is_some_and(|d| d.cfg.gate.is_some());
    let a0: &[i32] = if gate_on {
        &[0, dspine::GATE_ALL_ROWS, dspine::GATE_ALL_ROWS, 0]
    } else {
        &[0]
    };
    let mut ls_avail: u64 = 0;
    if is_ls {
        let tok0_arr = [first_tok];
        write_i32s(
            eng,
            &[(a_addr, &[0]), (cur_addr, &cur0), (tok_addrs[p], &tok0_arr)],
        )?;
        let first_want = force_k.unwrap_or(kmax as u64);
        let first_k = {
            let rt = eng.specdec.as_ref().unwrap();
            rt.layer_skip
                .as_ref()
                .unwrap()
                .cap_next_k(eng.max_ctx.saturating_sub(cursor), 0, first_want)
        };
        let first_nch = chunks_for(cursor + first_k, max_chunks);
        {
            let Qwen3Engine {
                specdec,
                spec,
                dev,
                cache,
                driver_version,
                weights_addr,
                kv_addr,
                gdn_state,
                ..
            } = eng;
            let rt = specdec.as_mut().unwrap();
            let ls = rt.layer_skip.as_mut().unwrap();
            ls.ensure_chunk(
                spec,
                sampled,
                first_nch,
                &rt.elf_hashes,
                &rt.samp_elf_hashes,
                dev,
                cache,
                driver_version,
                weights_addr,
                kv_addr,
                gdn_state,
                &rt.addr,
            )?;
            ls.enqueue_draft(dev, sampled, p, first_k, first_nch)?;
        }
        ls_avail = first_k;
        first_ids = vec![first_tok; blk];
    } else {
        let mut first_writes: Vec<(u64, &[i32])> = vec![(a_addr, a0), (cur_addr, &cur0)];
        if df2_fusion.is_some() {
            if let Some(k0) = df2_first_k {
                let write_len = dfusion_wave::write_len(k0, blk)?;
                first_writes.push((ids_addr, &first_ids[..write_len]));
            }
        } else {
            first_writes.push((ids_addr, &first_ids));
        }
        if let Some(a) = cur0_addr {
            first_writes.push((a, &cur0));
        }
        write_i32s(eng, &first_writes)?;
        drop(first_writes);
    }
    let mut cur_ids = first_ids;

    // A device drafter keeps every step input on the card, so the next step is enqueued while
    // the current one runs (two launches in flight, the host's enqueue and read-back hidden under
    // device time). A host drafter needs each result before it can write the next ids.
    // The sample check reads each step's logits back before the next step overwrites them.
    // A drafter calibration run reads the block's site buffers after every step.
    let calibrating = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .is_some_and(|d| d.calibrating());
    // [gate] `gate_fresh`: a gated step is launched after the step before it completed, so the
    // host reads that step's valid rows before it picks the width. The lookup check reads every
    // step's rows back before the next step overwrites what they were made from.
    let (gate_fresh, lookup_check) = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .map_or((false, false), |d| (d.cfg.gate_fresh && !sampled, d.cfg.lookup_check));
    // TODO(rusty-bends-overhaul): host proposals may be uploaded only after
    // their predecessor has drained and its accepted prefix is known.
    let depth = dfusion_wave::queue_depth(
        fusion.is_some() || df2_fusion.as_ref().is_some_and(|d| d.active()),
        oracle.is_some() || check || calibrating || gate_fresh || lookup_check || host_picks,
    );
    let mut lookup_stat = LookupCheckStat::default();
    let emit_addr = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_emit0"], rt.addr["sp_emit1"]]
    };
    // [ghost] each step's block of ids (row 0 its anchor, then its drafts), read back for a
    // request that asks for ghost drafts once the step that wrote it has completed
    let ghost = params.ghost.clone();
    let ids_addrs = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_ids0"], rt.addr["sp_ids1"]]
    };
    let mut events = if depth > 1 {
        let mk = || {
            eng.dev
                .create_event(false)
                .map_err(|e| format!("create step event: {e}"))
        };
        Some([mk()?, mk()?])
    } else {
        None
    };
    struct Flight {
        k: u64,
        p: usize,
        /// 0-based speculative step index of this launch.
        step: u64,
        /// Capture-only DFlash2 DFusion: true while this step's `sp_ids{p}` is still being
        /// written by its predecessor and must be observed after that predecessor completes.
        df2_pending: bool,
        /// [taps] the launch's number and the tap buffers it writes
        tl: ins_rt::Launch,
        launched: Instant,
        /// [gate] the kind of report its width was chosen under
        class: Option<usize>,
        /// [branch] the lookup branch's threshold on the card when it was launched
        bmin: u64,
    }
    // [gate] valid rows of the step to collect next (each step's walk decides the next one's),
    // and per valid-row count: launches, their time, the drafts they accepted
    let (gate_by_rows, kblk) = eng
        .specdec
        .as_ref()
        .and_then(|rt| rt.drafter.as_ref())
        .map_or((false, 0), |d| (gate_on && d.cfg.gate_width, d.cfg.block - 1));
    // [lookup] the steps keep the request's token history (they have lookup rows): their tail
    // writes one history element past the step's last row
    let keeps_history = eng.specdec.as_ref().is_some_and(|rt| rt.keeps_history());
    let mut host_lookup = (keeps_history
        && eng.specdec.as_ref().is_some_and(|rt| rt.drafter.is_none()))
    .then(|| {
        let mut h = lookup::HostLookup::new_with_corpus(
            &params.lookup_extra_tokens,
            &eng.specdec.as_ref().unwrap().history,
        );
        h.push(first_tok);
        h
    });
    // (with reports to choose from, a wide step is not launched just to be timed)
    policy.lazy_wide = gate_by_rows || host_lookup.is_some();
    let mut gate_rows: u64 = dspine::GATE_ALL_ROWS as u64;
    // the last report read (it describes the rows of the step collected next; the width chosen
    // from it is the step's after that)
    let mut report: Option<GateReport> = None;
    // [branch] the lookup branch's match threshold: reset on the card for this request, then
    // moved as its rows are accepted or not
    let branch_cfg = eng.specdec.as_ref().and_then(|rt| {
        let d = rt.drafter.as_ref()?;
        let (pskip, smin) = d.cfg.gate?;
        let on = gate_on
            && d.cfg.lookup > 0
            && d.cfg.lookup_branch != crate::verified::LookupMode::LookTail;
        let addr = rt.addr.get(dspine::GATE_CFG).copied()?;
        on.then(|| (d.cfg.clone(), pskip, smin, addr))
    });
    let mut branch = branch_cfg
        .as_ref()
        .map(|(dc, ..)| BranchThreshold::new(dc.lookup_branch_min, dc.lookup_branch_low, dc.lookup_branch));
    let write_branch = |eng: &mut Qwen3Engine, bmin: u64| -> Result<(), String> {
        let Some((dc, pskip, smin, addr)) = &branch_cfg else {
            return Ok(());
        };
        let words: Vec<i32> = dc
            .gate_cfg_words(*pskip, *smin, bmin)
            .iter()
            .map(|v| v.to_bits() as i32)
            .collect();
        write_i32s(eng, &[(*addr, &words)])
    };
    if let Some(b) = &branch {
        write_branch(eng, b.now)?;
    }
    let mut gate_stat: BTreeMap<u64, (u64, f64, u64)> = BTreeMap::new();
    let gate_addr = {
        let rt = eng.specdec.as_ref().unwrap();
        [rt.addr["sp_a0"], rt.addr["sp_a1"]]
    };
    let mut flights: std::collections::VecDeque<Flight> = std::collections::VecDeque::new();
    let mut next_step: u64 = 0;
    let mut last_done = Instant::now();
    // [step] completion-interval sums per verify width (verbose report)
    let mut width_ms: BTreeMap<u64, (f64, u64)> = BTreeMap::new();
    // From here on a launch may be queued: every error or unwind drains the device first.
    fn drain_or_preserve_spec(
        eng: &mut Qwen3Engine,
        events: &mut Option<[crate::synapse::device::DeviceEvent; 2]>,
    ) -> Result<(), crate::synapse::ffi::SynapseError> {
        let res = eng.dev.sync_all();
        if res.is_err() || eng.dev.is_undrained() {
            eng.preserve_resources_for_teardown();
            if let Some(evs) = events.as_mut() {
                for ev in evs {
                    ev.leak_for_device_teardown();
                }
            }
        }
        res
    }
    let defer = std::env::var("GAUDIUM_SPEC_DEFER").as_deref() == Ok("1");
    let loop_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
        macro_rules! tryd {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        if let Err(se) = drain_or_preserve_spec(eng, &mut events) {
                            return Err(format!("{e}; stream drain failed ({se})"));
                        }
                        return Err(e);
                    }
                }
            };
        }
        loop {
        // ---- enqueue ----
        while flights.len() < depth
            && crate::verified::spec_submit_ready(defer, !flights.is_empty())
        {
            if stopped_by_cancel || is_cancelled() {
                stopped_by_cancel = true;
                break;
            }
            // Do not enqueue ahead of a step that may already complete the request's budget:
            // the extra launch would run for nothing and hold the card after the last token.
            if budget.remaining() <= flights.iter().map(|f| f.k + 1).sum::<u64>() {
                break;
            }
            // the cursor of the step to launch lies in [cur_lo, cur_hi] until the flights land
            let cur_lo = cursor + flights.len() as u64;
            let cur_hi = cursor + flights.iter().map(|f| f.k + 1).sum::<u64>();
            // the rows a step may have from that cursor on: the context's positions left, less
            // the one the history's last token takes when the steps keep a history
            // (`ds_step_room`)
            let room = crate::verified::ds_step_room(
                eng.max_ctx.saturating_sub(cur_hi),
                keeps_history,
            );
            if room == 0 {
                break;
            }
            // [step] a device-trace window opens / closes on a drained stream only
            if !tryd!(prof_rt::before_launch(
                eng,
                stats.launches + flights.len() as u64,
                flights.len()
            )) {
                break;
            }
            // [area] the widths whose rows x chunks the plan holds buffers for at this cursor
            let in_area = |k: u64| {
                let nch = chunks_for(cur_hi + k + 1, max_chunks);
                crate::verified::ds_step_in_area(k + 1, nch, row_area)
            };
            // [gate] the kind of the last report selects the acceptance record the policy uses
            // [lookup] without a gate, the host's own search of the tokens read back is the signal
            let class = if force_k.is_some() || ks.len() <= 1 {
                None
            } else if let Some(h) = &host_lookup {
                Some(if h.matches() { CLASS_LOOKUP_TAIL } else { CLASS_WHOLE_BLOCK })
            } else if gate_by_rows {
                report.map(|r| signal_class(&r, kblk))
            } else {
                None
            };
            let want = match force_k {
                Some(fk) if fk < room && in_area(fk) => fk,
                Some(_) => 0,
                None if ks.len() > 1 => {
                    let pending: Vec<u64> = flights.iter().map(|f| f.k).collect();
                    policy.choose(class, room, &pending, &in_area)
                }
                None if ks[0] < room && in_area(ks[0]) => ks[0],
                None => 0,
            };
            // `tk` = the step recipe's key: its rows, or an MTP step's rows and draft count
            let (k, tk, drafts_next) = if is_ls {
                let k = ls_avail.min(want);
                let kd = eng
                    .specdec
                    .as_ref()
                    .unwrap()
                    .layer_skip
                    .as_ref()
                    .unwrap()
                    .cap_next_k(room, k + 1, want);
                (k, k + 1, kd)
            } else if is_mtp {
                // verify at most the chosen width of the drafted block (a narrower choice takes
                // effect at once, a wider one a step later); `want == 0` near the end of the
                // context is the 1-row fallback, which drafts nothing
                let k = mtp_avail.min(want);
                let kd = mtp_next_drafts(&ks, k, want);
                (k, mtp_step_key(k + 1, kd), kd)
            } else if keeps_history {
                // (a drafter whose one-row step writes neither drafts nor history leaves none to
                // verify, and stays at one row: the gap in the history is never filled)
                let k = mtp_avail.min(want);
                (k, k + 1, crate::verified::ds_chain_left(k, kmax as u64, one_row_tail))
            } else {
                (want, want + 1, want)
            };
            let t = k + 1;
            let chunks = |cur: u64| chunks_for(cur + t, max_chunks);
            let nch = chunks(cur_hi);
            if chunks(cur_lo) != nch {
                // the chunk count this step needs depends on a result still in flight
                break;
            }
            tryd!(ensure_step_as(eng, sampled, tk, nch));
            let ls_nch_d = if is_ls {
                let nch_d = chunks_for(cur_hi + t + drafts_next, max_chunks);
                let Qwen3Engine {
                    specdec,
                    spec,
                    dev,
                    cache,
                    driver_version,
                    weights_addr,
                    kv_addr,
                    gdn_state,
                    ..
                } = eng;
                let rt = specdec.as_mut().unwrap();
                let ls = rt.layer_skip.as_mut().unwrap();
                tryd!(ls.ensure_chunk(
                    spec,
                    sampled,
                    nch_d,
                    &rt.elf_hashes,
                    &rt.samp_elf_hashes,
                    dev,
                    cache,
                    driver_version,
                    weights_addr,
                    kv_addr,
                    gdn_state,
                    &rt.addr,
                ));
                nch_d
            } else {
                0
            };
            let step = next_step;
            let df2_pending = if let Some(df2_f) = &df2_fusion {
                if step == 0 {
                    if df2_first_k != Some(k) {
                        tryd!(Err::<(), String>(format!(
                            "DFusion DFlash2: step 0 verify width changed ({df2_first_k:?} vs {k})"
                        )));
                    }
                    false
                } else if flights.is_empty() {
                    // Predecessor step has already drained (depth == 1 active, or depth == 2 after
                    // a pipeline stall), so sp_ids{p} is complete and safe to read (and rewrite if
                    // active and changed) before launching this step.
                    let expected_anchor = tryd!(generated
                        .last()
                        .copied()
                        .ok_or_else(|| "DFusion DFlash2: missing last emitted token".to_string()));
                    tryd!(dfusion_wave::handoff(
                        eng,
                        df2_f,
                        ids_addrs[p],
                        k,
                        blk,
                        expected_anchor,
                        step,
                        df2_f.active(),
                    ));
                    false
                } else {
                    if df2_f.active() {
                        tryd!(Err::<(), String>(
                            "DFusion DFlash2: active tap cannot enqueue ahead while a step is in flight"
                                .to_string()
                        ));
                    }
                    // Capture-only pipelined step: its producer is still writing sp_ids{p}.
                    true
                }
            } else {
                false
            };
            let t_launch = Instant::now();
            // [taps] counted before it is submitted; with two launches in flight the second
            // pair of four writes the tapped tensors' other two buffers
            let tl = ins_rt::launch(eng, depth > 1, p);
            {
                let rt = eng.specdec.as_ref().unwrap();
                let step = if sampled {
                    &rt.ssteps[&(tk, nch)]
                } else {
                    &rt.steps[&(tk, nch)]
                };
                let prepared = match &step.launches_b {
                    Some(b) if tl.second => &b[p],
                    _ => &step.launches[p],
                };
                // No host launch marks here: with two launches in flight a mark would be paired
                // with the `live.step` of the older launch. The reporter times these steps by
                // their token arrivals and takes their bytes from the armed launch model
                // (`spec::readout::arm`), which a pending mark would switch off.
                tryd!(step
                    .recipe
                    .launch_prepared(&eng.dev, prepared)
                    .map_err(|e| format!("launch spec step (cursor<={cur_hi}, T={t}): {e}")));
                if let Some(ls) = rt.layer_skip.as_ref() {
                    tryd!(ls.enqueue_draft(&eng.dev, sampled, p ^ 1, drafts_next, ls_nch_d));
                }
            }
            if lp_rt::wanted(params) && !host_picks {
                // the launch's verify rows, before the next launch overwrites them (a host-picked
                // request's entries come from the rows its picks read)
                tryd!(lp_rt::enqueue_rows(eng, addr_logits, logits_bytes, t, p));
            }
            if let Some(ev) = &events {
                tryd!(ev[p]
                    .record_compute(&eng.dev)
                    .map_err(|e| format!("record step event: {e}")));
            }
            stats.host_ms[0] += t_launch.elapsed().as_secs_f64() * 1000.0;
            if let Some(b) = branch.as_mut() {
                b.at_low += u64::from(b.now < b.strict);
            }
            if let (Some(tap), true) = (&ghost, flights.is_empty()) {
                // [ghost] no older step is in flight: this step's block was written by a step
                // that completed (or by the host), and only this launch reads it now
                let cap = accept_cap(gate_on, gate_rows, k);
                tryd!(ghost_out(eng, tap, ids_addrs[p], k, cap, budget.remaining(), blk, false));
            }
            flights.push_back(Flight {
                k,
                p,
                step,
                df2_pending,
                tl,
                launched: t_launch,
                class,
                bmin: branch.as_ref().map_or(0, |b| b.now),
            });
            next_step += 1;
            mtp_avail = drafts_next; // what the step just enqueued leaves for the next one
            ls_avail = drafts_next;
            p ^= 1;
        }
        let Some(f) = flights.pop_front() else {
            break;
        };
        if stopped_by_cancel {
            flights.push_front(f);
            break;
        }

        // ---- collect the oldest step ----
        let (k, t) = (f.k, f.k + 1);
        let t_wait = Instant::now();
        match &events {
            Some(ev) => tryd!(ev[f.p]
                .synchronize()
                .map_err(|e| format!("wait spec step (cursor={cursor}): {e}"))),
            None => tryd!(unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) }
                .map_err(|e| format!("sync spec step (cursor={cursor}): {e}"))),
        }
        stats.host_ms[1] += t_wait.elapsed().as_secs_f64() * 1000.0;
        let t_read = Instant::now();
        let emitted = tryd!(read_i32s(eng, emit_addr[f.p], t as usize));
        let n_emit = emitted.iter().take_while(|&&v| v >= 0).count();
        if n_emit == 0 {
            let drain_note = drain_or_preserve_spec(eng, &mut events)
                .err()
                .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
            return Err(format!(
                "spec step at cursor {cursor}: the accept kernel emitted no token ({emitted:?}){drain_note}"
            ));
        }
        let a = n_emit - 1;
        if oracle.is_some() {
            // test mode: the device accept must equal the host twin on the verify argmaxes
            let tokens = tryd!(read_i32s(eng, addr_tokens, t as usize));
            let want = chain_accept(&cur_ids[..t as usize], &tokens);
            if want != a || emitted[a] != tokens[a] || emitted[..a] != cur_ids[1..=a] {
                let drain_note = drain_or_preserve_spec(eng, &mut events)
                    .err()
                    .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
                return Err(format!(
                    "spec step at cursor {cursor}: device accept {a} / emitted {emitted:?} disagrees with the host twin {want} (ids {:?}, tokens {tokens:?}){drain_note}",
                    &cur_ids[..t as usize]
                ));
            }
        }
        if check {
            // debug: every verify row of this step against the host twin, on the card's logits
            // (row `i` at `cursor` samples sequence index `cursor + i + 1`), then the next
            // block's coupled walk (anchored on the bonus token at `cursor + n_emit`)
            let tok_read_addr = if is_ls { tok_addrs[f.p ^ 1] } else { addr_tokens };
            let tokens = tryd!(read_i32s(eng, tok_read_addr, t as usize));
            let row_bytes = eng.spec.vocab * 2;
            for (i, &tok) in tokens.iter().enumerate() {
                tryd!(samp_rt::check_row(
                    eng,
                    addr_logits + i as u64 * row_bytes,
                    (cursor + i as u64 + 1) as u32,
                    tok
                ));
            }
            if t > 1 {
                tryd!(check_coupled_walk(eng, (cursor + n_emit as u64) as u32));
            }
        }
        if calibrating && t > 1 {
            tryd!(calibrate_drafter(eng));
        }
        // [host picks] the host's tokens replace the card's: the rows the step computed are read
        // back in order and picked with the shared per-position pick, and where the tokens differ
        // the inputs the card left for the next step are corrected (one step in flight: nothing
        // has read them yet)
        let mut host_lps: Option<Vec<crate::logprobs::TokenLogprob>> = None;
        let (emitted, n_emit, a) = if let Some(reader) = reader.as_mut() {
            let cap = accept_cap(gate_on, gate_rows, k);
            let rows = (cap + 1).min(t).min(budget.remaining().max(1)) as usize;
            let ids = tryd!(read_i32s(eng, ids_addrs[f.p], rows));
            let index0 = generated.len();
            let mut lps = Vec::new();
            let host = tryd!(host_chain_emit(
                &ids,
                |tok| params.stop_on_eos && is_eos(tok),
                |i| {
                    let (tok, lp) = host_pick_row(eng, reader, addr_logits, cursor, i, index0)?;
                    lps.extend(lp);
                    Ok(tok)
                }
            ));
            if let Some(fix) = tryd!(host_fix(&emitted[..n_emit], &host, cursor, t)) {
                let bufs = FixBufs::single(eng.specdec.as_ref().expect("spec runtime"), f.p ^ 1);
                tryd!(write_host_fix(eng, bufs, fix, cursor, &host));
            }
            host_lps = Some(lps);
            let n = host.len();
            let mut em = host;
            em.push(-1);
            (em, n, n - 1)
        } else {
            (emitted, n_emit, a)
        };
        stats.host_ms[2] += t_read.elapsed().as_secs_f64() * 1000.0;
        // steady state: one step per completion interval; the first step counts from its launch
        let now = Instant::now();
        let step_ms = now.duration_since(last_done.max(f.launched)).as_secs_f64() * 1000.0;
        last_done = now;

        stats.launches += 1;
        stats.accept_hist[a] += 1;
        // [gate] this step verified only its valid rows; its walk wrote the next step's. The
        // drafts it may have accepted are bounded by the verified core (`ds_accept_cap`): a
        // draft from a row that was not computed would not be the target's token.
        let cap = accept_cap(gate_on, gate_rows, k);
        if a as u64 > cap {
            let drain_note = drain_or_preserve_spec(eng, &mut events)
                .err()
                .map_or(String::new(), |se| format!("; stream drain failed ({se})"));
            return Err(format!(
                "spec step at cursor {cursor}: the card accepted {a} drafts in a step of {t} rows with {gate_rows} valid rows (at most {cap}){drain_note}"
            ));
        }
        let valid = cap + 1;
        // [branch] this step's rows were described by the report read one step ago
        if let (Some(b), Some(rows)) = (branch.as_mut(), report.as_ref()) {
            if let Some(bmin) = b.observe(rows, kblk, k, a) {
                tryd!(write_branch(eng, bmin));
            }
        }
        if gate_on {
            let next = tryd!(read_i32s(eng, gate_addr[f.p ^ 1], dspine::GATE_WORDS as usize));
            gate_rows = (next[1].max(1)) as u64;
            report = Some(GateReport {
                valid: gate_rows,
                trusted: next[2].max(1) as u64,
                lookup: next[3].max(0) as u64,
            });
        }
        for i in 0..cap as usize {
            stats.verified[i] += 1;
        }
        *stats.widths.entry(k).or_insert(0) += 1;
        policy.observe(f.class, k, a, step_ms);
        // the first launches of a request start on an idle card and are not steady-state steps
        if stats.launches > 2 {
            let e = width_ms.entry(k).or_insert((0.0, 0));
            e.0 += step_ms;
            e.1 += 1;
            if gate_on {
                let g = gate_stat.entry(valid).or_insert((0, 0.0, 0));
                g.0 += 1;
                g.1 += step_ms;
                g.2 += a as u64;
            }
        }

        // row `i` of the verify gave emitted token `i` (the accepted drafts, then the bonus)
        let lps = match host_lps.take() {
            Some(v) => v,
            None => tryd!(lp_rt::slot_entries(eng, f.p, t, &emitted[..n_emit], params)),
        };
        // step taps: row 0 read the last token emitted before this step, row i the draft it
        // accepted as emitted token i - 1
        // (reported once the loop below has handed the tokens over)
        let mut toks_in = vec![*generated.last().unwrap_or(&first_tok)];
        toks_in.extend_from_slice(&emitted[..a]);
        let top1: Vec<f32> = lps.iter().map(|e| e.logprob as f32).collect();
        let mut lps = lps.into_iter();
        let mut step_emitted = 0u64;
        for &tok in &emitted[..n_emit] {
            if budget.remaining() == 0 {
                break;
            }
            budget.record_emitted(1);
            generated.push(tok);
            if let Some(h) = host_lookup.as_mut() {
                h.push(tok);
            }
            step_emitted += 1;
            lp_rt::push(params, lps.next());
            on_token(tok);
            if params.stop_on_eos && is_eos(tok) {
                stopped_by_eos = true;
                break;
            }
        }
        // step taps: only the rows whose tokens the loop handed over (the budget, an end-of-text
        // token or the circuit breaker can end the reply inside this step; `t` stays the step's
        // row count: the stride of its buffers). A chain's accepted rows are its first rows, and
        // every one holds final keys.
        {
            let n_out = step_emitted as usize;
            let rows = ins_rt::first_rows(n_out);
            tryd!(ins_rt::step(eng, ins_rt::Path::Verify, f.tl, t, &rows, cursor, n_out as u64, &toks_in, &emitted[..n_out], &top1));
        }
        stats.emitted += step_emitted;
        if let (Some(tap), Some(next), false) =
            (&ghost, flights.front(), stopped_by_eos || budget.remaining() == 0)
        {
            // [ghost] the step in flight reads the block this step's walk wrote (complete now);
            // its drafts go out with this step's report, which follows
            let (nk, np) = (next.k, next.p);
            let cap = accept_cap(gate_on, gate_rows, nk);
            tryd!(ghost_out(eng, tap, ids_addrs[np], nk, cap, budget.remaining(), blk, true));
        }
        // A circuit breaker may have suppressed part of this block inside
        // on_token. The request will fail at settle(). Discard this block
        // before publishing supervision, and let normal teardown drain ahead.
        if params.dfusion.is_some() && eng.breaker.as_ref().is_some_and(|b| b.ended()) {
            stopped_by_cancel = true;
            break;
        }
        if let Some(tap) = fusion {
            tap.seed_progress(generated, k as usize, a);
        }
        if let Some(df2_f) = &df2_fusion {
            if f.df2_pending {
                tryd!(Err::<(), String>(format!(
                    "DFusion DFlash2: step {} completed without observing its proposal block",
                    f.step
                )));
            }
            let delivered = &emitted[..step_emitted as usize];
            tryd!(df2_f.commit(delivered, k as usize, a));
        }
        eng.live.step(step_emitted, k, a as u64);
        if stopped_by_eos || budget.remaining() == 0 {
            break;
        }
        if let Some(df2_f) = &df2_fusion {
            let remaining_flights = flights.len();
            if remaining_flights > 0 {
                let (nk, np, nstep, need_observe) = {
                    let next = flights.front().expect("non-empty flights");
                    let need = tryd!(dfusion_wave::check_pipelined_next(
                        df2_f.active(),
                        remaining_flights,
                        f.step,
                        f.p,
                        next.step,
                        next.p,
                        next.df2_pending,
                    ));
                    (next.k, next.p, next.step, need)
                };
                if need_observe {
                    if is_cancelled() {
                        stopped_by_cancel = true;
                        break;
                    }
                    flights.front_mut().expect("non-empty flights").df2_pending = false;
                    let expected_anchor = tryd!(generated
                        .last()
                        .copied()
                        .ok_or_else(|| "DFusion DFlash2: missing last emitted token".to_string()));
                    // Producer `f` has synchronized and committed, `next` only reads `sp_ids{np}`,
                    // and the step that would overwrite `sp_ids{np}` has not been enqueued yet.
                    tryd!(dfusion_wave::handoff(
                        eng,
                        df2_f,
                        ids_addrs[np],
                        nk,
                        blk,
                        expected_anchor,
                        nstep,
                        false,
                    ));
                }
            }
        }

        cursor += n_emit as u64;
        if lookup_check {
            // debug: the lookup rows and valid rows this step left for the next one, against the
            // host twin on the request's own tokens
            tryd!(check_lookup_rows(
                eng,
                f.p ^ 1,
                &generated[n0 - 1..],
                gate_on,
                f.bmin,
                &mut lookup_stat
            ));
        }
        if let Some(tap) = fusion {
            cur_ids = tryd!(tap.seed_chain(generated, blk));
            let ids_addr = eng.specdec.as_ref().unwrap().addr[&format!("sp_ids{p}")];
            tryd!(write_i32s(eng, &[(ids_addr, &cur_ids)]));
        } else if let Some(o) = &oracle {
            // the next step's row 0 is the bonus token; its drafts are the known continuation
            cur_ids = oracle_ids(o, generated);
            let ids_addr = eng.specdec.as_ref().unwrap().addr[&format!("sp_ids{p}")];
            tryd!(write_i32s(eng, &[(ids_addr, &cur_ids)]));
        }
        }
        Ok(())
    }));
    match loop_res {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return Err(e),
        Err(panic) => {
            let _ = drain_or_preserve_spec(eng, &mut events);
            std::panic::resume_unwind(panic);
        }
    }
    // Decode time ends with the last token; a step enqueued ahead of an EOS / cancel still runs
    // on the card: wait for it and drop its tokens.
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    if !flights.is_empty() {
        let t_drain = Instant::now();
        let sync_res = unsafe { eng.dev.sync_stream(eng.dev.compute_stream()) };
        if sync_res.is_err() || eng.dev.is_undrained() {
            eng.preserve_resources_for_teardown();
            if let Some(evs) = events.as_mut() {
                for ev in evs {
                    ev.leak_for_device_teardown();
                }
            }
            return Err(match sync_res {
                Err(e) => format!("drain spec steps: {e}"),
                Ok(()) => "drain spec steps: device drainage unconfirmed".into(),
            });
        }
        stats.drain_ms = t_drain.elapsed().as_secs_f64() * 1000.0;
    }
    prof_rt::end_request(eng, stats.launches + flights.len() as u64)?;
    if calibrating {
        let rt = eng.specdec.as_ref().unwrap();
        if let Some(d) = rt.drafter.as_ref() {
            d.calibrate_store(rt.verbose)?;
        }
    }

    let decode_tokens = generated.len() - n0;
    if eng.specdec.as_ref().unwrap().verbose && stats.launches > 0 {
        let n = stats.launches as f64;
        eprintln!(
            "[gaudium] spec host split per launch: enqueue {:.3} ms, wait {:.3} ms, read-back {:.3} ms; widths K:launches {:?}; drained after the last token: {:.1} ms",
            stats.host_ms[0] / n,
            stats.host_ms[1] / n,
            stats.host_ms[2] / n,
            stats.widths,
            stats.drain_ms
        );
        let per: Vec<String> = width_ms
            .iter()
            .map(|(k, (ms, c))| format!("K={k}: {:.3} ms x{c}", ms / *c as f64))
            .collect();
        eprintln!(
            "[gaudium] spec step time by verify width (completion interval, first 2 launches excluded): {}",
            per.join(", ")
        );
        if gate_on {
            let per: Vec<String> = gate_stat
                .iter()
                .map(|(v, (n, ms, acc))| {
                    format!("{v}: x{n} {:.2} ms a={:.2}", ms / *n as f64, *acc as f64 / *n as f64)
                })
                .collect();
            let (n, rows): (u64, u64) = gate_stat
                .iter()
                .fold((0, 0), |(n, r), (v, g)| (n + g.0, r + v * g.0));
            eprintln!(
                "[gaudium] spec gate: mean valid rows {:.2} | by valid rows (launches, ms/launch, accepted drafts/launch): {}",
                rows as f64 / n.max(1) as f64,
                per.join(", ")
            );
            let per: Vec<String> = policy
                .seen
                .iter()
                .enumerate()
                .filter(|(_, e)| e.0 > 0)
                .map(|(c, e)| {
                    format!(
                        "{c}: x{} K={:.1} a={:.2}",
                        e.0,
                        e.1 as f64 / e.0 as f64,
                        e.2 as f64 / e.0 as f64
                    )
                })
                .collect();
            if let Some(b) = &branch {
                eprintln!(
                    "[gaudium] spec lookup branch: match threshold {} / {}: {} of {} launches under {}, {} changes",
                    b.strict, b.low, b.at_low, stats.launches, b.low, b.changes
                );
            }
            eprintln!(
                "[gaudium] spec width by report (kind: launches, drafts verified/launch, accepted/launch; kinds 0-3 = the walk trusts up to 1 / 3 / 7 / more drafts, 4 = its whole block, 5 = lookup rows at a cut chain, 6 = lookup rows after the block): {}",
                per.join(", ")
            );
        }
    }
    if lookup_check && eng.specdec.as_ref().unwrap().verbose {
        eprintln!(
            "[gaudium] spec lookup check: {} steps equal to the host twin | lookup rows laid out in {} | match tokens (steps): {}",
            lookup_stat.steps,
            lookup_stat.used,
            lookup_stat
                .by_n
                .iter()
                .map(|(n, c)| format!("{n}: x{c}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    eng.specdec.as_mut().unwrap().last_stats = stats.clone();
    eng.specdec.as_mut().unwrap().width_cost[usize::from(sampled)] = policy.into_cost();
    Ok(SpecDecodeOut {
        decode_ms,
        decode_tokens,
        stopped_by_eos,
        stopped_by_cancel,
        stats,
    })
}
