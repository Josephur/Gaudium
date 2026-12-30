//! Counts the command pages of a load with compressed weights, before a card opens.
//!
//! Offline bindings for command admission. All synthetic addresses and launch records die here.
use super::super::{
    decode_cache::{DecodeProgramKey, ExpertClass, FINE_SCAN_ENV, JoinedNodeGroup, PinnedLauncher, StageDecodeUnit},
    prefill_cache::{PrefillDagKind, PrefillOptions, PrefillProgramKey, plan_cached_stage_prefill},
    stage_loader::{FfnWeightsPlan, MixerWeightsPlan},
};
use super::*;
use crate::engine::{
    direct_abi::{Pinned, host_kernel, host_table},
    lbf16::kernel::{LBF16_4E_SPEC, LBF16_TILE_JOIN_KERNEL_FILE, LBF16_TILE_JOIN_SPEC},
    direct_experts::routes::{ROUTE_ARENA, RouteUser, Routes},
    nemochonk::{
        experts::{
            dense::DenseFfnConfig,
            direct_kernels::{DEFS, HostLauncher, K, KernelLauncher},
            moe::MoeBlockConfig,
            wide::{BankStorage, WideMoeBackend, WideMoeOptions, WideMoeSchedule},
        },
        recurrent::GdpGeometry,
        sparse::{DsaGeometry, IDX_FASTPATH_ENV, parse_idx_fastpath_env},
        spec::FfnSpec,
    },
};
use g2cf_exec::{
    arena::Arena,
    packets::{
        SyncPool,
        dag::{CompactOwner, Dag, Operation},
    },
    tpc::{Cache, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use g2cf_proto::mme_indirect::CAP_ALL;
pub(in crate::engine::nemochonk::cards) struct HostPinnedLauncher<'a> {
    pub(in crate::engine::nemochonk::cards) n2: HostLauncher<'a>,
    pub(in crate::engine::nemochonk::cards) bufs: &'a [Span],
    pub(in crate::engine::nemochonk::cards) n3_code: Span,
}

impl KernelLauncher for HostPinnedLauncher<'_> {
    fn launch(&self, k: K, views: &[(Span, &[u32])], scalars: &[u32], space: IndexSpace) -> Result<Launch, String> {
        self.n2.launch(k, views, scalars, space)
    }
}

impl PinnedLauncher for HostPinnedLauncher<'_> {
    fn launch_pinned(&self, p: &Pinned, tensors: &[Tensor], scalars: &[u32]) -> Result<Launch, String> {
        let auth = host_kernel(p.spec, None, None).map_err(|e| format!("host_kernel {}: {e}", p.file))?;
        let second = self.n3_code.bytes() > KERNEL_BYTES && p.file == LBF16_TILE_JOIN_KERNEL_FILE;
        let window = self.n3_code.subspan(u64::from(second) * KERNEL_BYTES, KERNEL_BYTES)
            .map_err(|e| e.to_string())?;
        auth.launch(self.bufs, window, tensors, scalars, p.space, Cache::Prefetch)
            .map_err(|e| format!("launch {}: {e:?}", p.file))
    }
}

const LIMIT: usize = 32_766;
const DEPTH: u32 = 128;

// TODO(rusty-bends-overhaul): all steps, including every routed program and conditional wave, fit alongside the setup pages.
fn charge(total: &mut usize, pages: usize) -> Result<(), String> {
    *total = total
        .checked_add(pages)
        .filter(|v| *v <= LIMIT)
        .ok_or("exact stage exceeds 32766 command pages")?;
    Ok(())
}

// TODO(rusty-bends-overhaul): the cached tile and the largest simultaneously pinned expert program must fit even after evicting all idle programs.
fn charge_experts(total: &mut usize, rows: u32, peak: usize, all: usize) -> Result<(), String> {
    if peak > all {
        return Err("invalid expert page count".into());
    }
    charge(total, if rows > 1024 { peak } else { all })
}

pub(in crate::engine::nemochonk::cards) fn check(
    spec: &NemoChonkSpec,
    arena: &StageArenaPlan,
    prepared: &Prepared,
    wide: bool,
    join: bool,
    options: PrefillOptions,
) -> Result<(), String> {
    let extended = arena.border_rows > 1024 || arena.formats.balance == super::super::stage_loader::StageBalance::Reads;
    if !arena.formats.checked_tiles(arena.border_rows) {
        return Ok(());
    }
    arena.formats.check_exact(arena.border_rows)?;
    if extended
        && std::env::var("GAUDIUM_NEMO_NO_DECODE_CACHE").is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    {
        return Err("extended prefill and read balance require cached execution".into());
    }
    if (join || extended) && !wide {
        return Err("exact stage admission requires reports firmware".into());
    }
    if options.wave_order != Default::default() || options.dag_order != Default::default() {
        return Err("exact stage requires listed prefill waves".into());
    }
    let mut a = arena.clone();
    let spans = |addr, bytes| Arena::hbm(addr, bytes).map(|a| a.backing()).map_err(|e| e.to_string());
    let base = spans(0x1001_6008_0000_0000, a.total_hbm_bytes)?;
    let sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)
        .map_err(|e| e.to_string())?
        .backing()
        .subspan(0, crate::engine::nemochonk::sparse::DSA_SRAM_ARENA_BYTES)
        .map_err(|e| e.to_string())?;
    if a.formats.lbf16_trunk {
        let workspace = a.packed_join.ok_or("missing trunk workspace")?.bind(base)?;
        bind_manifest(&mut a, spec, base, unpack_banks(sram)?, workspace, |t, dst, n, k| {
            #[cfg(test)]
            if prepared.is_empty() && spec.checkpoint_dir.is_none() {
                return Ok(Lbf16UploadedMatrix::zero_escape_fixture(
                    dst,
                    n,
                    k,
                    tile_width(n, k, t.name == spec.output.name)?,
                ));
            }
            let m = prepared.get(&t.name).ok_or("missing trunk page metadata")?;
            check_mapping(m, n, k, t.name == spec.output.name, indexed_size(spec, t)?)?;
            Lbf16MatrixSpans::mapped_for_page_check(dst, m)
        })?;
        #[cfg(test)]
        {
            let p = a.packed.as_ref().ok_or("trunk page metadata")?;
            use super::super::stage_loader::StepReads;
            let reserved = StepReads::of(arena);
            let active = StepReads::of(&a);
            let reserved_trunk = a.trunk.iter().filter(|e| !e.raw).map(|e| e.dst.bytes).sum::<u64>();
            let saved_trunk = reserved_trunk - p.trunk.iter().sum::<u64>();
            assert_eq!(
                reserved.fixed() - active.fixed(),
                saved_trunk + (reserved.target_head - active.target_head)
            );
            assert_eq!(reserved.routed_per_row, active.routed_per_row);
        }
    }
    let p = a.packed.as_ref();
    let auth = host_table(&DEFS, None).map_err(|e| e.to_string())?;
    let code = spans(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)?;
    let pinned = spans(0x1001_60fa_0000_0000, 2 * KERNEL_BYTES)?;
    let words = spans(0x1001_60f0_0000_0000, ROUTE_ARENA)?;
    let table = spans(0x1001_60f0_0100_0000, 512 << 10)?;
    let commands = spans(0x1001_60fc_5000_0000, 64 << 20)?;
    let pool = SyncPool::new(0x1000_007f_fc10_0000, 512, 8, 640, 24).map_err(|e| e.to_string())?;
    let mut staged = auth
        .iter()
        .enumerate()
        .map(|(i, k)| {
            code.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES)
                .map(|s| (s, k))
                .map_err(|e| e.to_string())
        })
        .collect::<Result<Vec<_>, _>>()?;
    // The mixed owner checks every kernel binding. Mirror the two extra
    // kernels staged at open when packed projections surround Compact runs.
    // TODO(rusty-bends-overhaul): each packed launch uses its own distinct staged window inside the offline code slab.
    let packed_auth = [LBF16_4E_SPEC, LBF16_TILE_JOIN_SPEC]
        .map(|spec| host_kernel(spec, None, None).map_err(|e| e.to_string()));
    if p.is_some() {
        for (i, k) in packed_auth.iter().enumerate() {
            let window = pinned.subspan(i as u64 * KERNEL_BYTES, KERNEL_BYTES).map_err(|e| e.to_string())?;
            staged.push((window, k.as_ref().map_err(Clone::clone)?));
        }
    }
    let buffers = [base, sram, words, code, pinned];
    let l = HostPinnedLauncher {
        n2: HostLauncher {
            buffers: &buffers,
            code_base: code,
            auth: &auth,
        },
        bufs: &buffers,
        n3_code: pinned,
    };
    let lane = a
        .lane_state
        .bind_lane(
            a.lane_state
                .lane_span(a.state_arena.bind(base)?, 0)
                .map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())?;
    let mut dense = BTreeMap::new();
    let mut moe = BTreeMap::new();
    let mut gdps = BTreeMap::new();
    let mut dsa = BTreeMap::new();
    let mut scales = BTreeMap::new();
    for bp in &a.blocks {
        let idx = bp.block_idx;
        let map = match bp.mixer {
            MixerWeightsPlan::Gdp(_) => &mut gdps,
            _ => &mut dsa,
        };
        map.insert(idx, map.len());
        let b = &spec.blocks[idx];
        match &b.ffn {
            Some(FfnSpec::Dense(_)) => {
                dense.insert(
                    idx,
                    DenseFfnConfig::from_block_with_precision(spec, b, a.formats.dense)?,
                );
            }
            Some(FfnSpec::ShortcutMoe(_)) => {
                moe.insert(
                    idx,
                    MoeBlockConfig::from_block_with_precision(spec, b, a.formats.dense)?,
                );
                scales.insert(idx, [true; 2]);
            }
            None => {}
        }
    }
    let geom = GdpGeometry::from_config(&spec.gdp, spec.norm_eps).map_err(|e| e.to_string())?;
    let mut att = DsaGeometry::from_spec(spec, &spec.dsa, a.lane_state.kv_format, a.lane_state.indexer_format)
        .map_err(|e| e.to_string())?;
    let fast = std::env::var_os(IDX_FASTPATH_ENV);
    att = att.with_decode_idx_fastpath(parse_idx_fastpath_env(
        fast.as_ref().map(|v| v.to_string_lossy()).as_deref(),
    )?);
    att.even_batches = std::env::var(FINE_SCAN_ENV).is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    use super::super::decode_stage_join::{STAGE_ORDER_ENV, StageOrder};
    let raw_order = std::env::var_os(STAGE_ORDER_ENV);
    let order = StageOrder::resolve(raw_order.as_ref().map(|v| v.to_string_lossy()).as_deref(), join, &a.formats)?;
    let ctx_bucket = u32::try_from(a.lane_state.capacity_len).map_err(|_| "trunk context")?;
    #[cfg(test)]
    let ledger = std::cell::RefCell::new(Vec::new());
    let pages_in_order = |g: JoinedNodeGroup, order: StageOrder| -> Result<usize, String> {
        #[cfg(test)]
        ledger.borrow_mut().push(g.nodes.len());
        if g.nodes.iter().any(|n| matches!(n.op, Operation::CompactMme(_))) {
            let owner = CompactOwner {
                table,
                depth: DEPTH,
                caps: CAP_ALL,
            };
            return Dag::new_tiled_mixed_routed_reusing(&g.nodes, &buffers[..3], &g.reuse, commands, &staged, &pool, owner)
                .map(|d| d.command_pages())
                .map_err(|e| format!("trunk mixed: {e:?}"));
        }
        let count = g.nodes.len();
        let wired = Dag::with_tiled_reuse(g.nodes, &buffers[..3], &g.reuse)
            .map_err(|e| format!("trunk reuse {count} nodes: {e:?}"))?;
        let wired = order.issue(wired)?;
        Dag::tiled_window_pages(&wired, &g.reuse, DEPTH).map_err(|e| format!("trunk pages: {e:?}"))
    };
    let pages = |g| pages_in_order(g, order);
    // Standalone head programs retain their listed order on the device.
    let head_pages = |g| pages_in_order(g, StageOrder::Listed);
    let mut routes = Routes::new(words);
    routes.hand_to(RouteUser::Between);
    let mut expert = |total: &mut usize, bi: usize, rows, cls, work, io| -> Result<(), String> {
        let blk = &a.blocks[bi];
        let FfnWeightsPlan::ShortcutMoe(m) = &blk.ffn else {
            return Err("trunk experts".into());
        };
        let w = m.bind(blk.ffn_slice.ok_or("trunk expert span")?.bind(base)?)?;
        let cfg = &moe[&blk.block_idx];
        let opts = WideMoeOptions {
            storage: BankStorage::HbmDoubleBuffer,
            scales_normal: [true; 2],
        };
        let backend = WideMoeBackend::Bf16Fallback(None);
        let sched = match cls {
            ExpertClass::Writing => {
                WideMoeSchedule::for_batched_writing(cfg, work, Some(&mut routes), rows, opts, backend)
            }
            ExpertClass::Reading => WideMoeSchedule::for_reading(cfg, work, Some(&mut routes), rows, opts, backend)?.chain_reading(),
        }?;
        // Separate writing experts always compile in their listed order.
        let issue = if cls == ExpertClass::Reading { order } else { StageOrder::Listed };
        let pages = |g| pages_in_order(g, issue);
        for i in 0..sched.program_count() {
            if let Some(p) = p {
                for g in p.wide(&l, base, &sched, i, cfg, &w, io)? {
                    charge(total, pages(g)?)?;
                }
            } else {
                let [x, y, z] = io;
                let nodes = sched.emit_program(i, &l, cfg, &w, x, y, z)?;
                charge(
                    total,
                    pages(JoinedNodeGroup {
                        nodes,
                        reuse: sched.reuse_spans(i).to_vec(),
                        block_count: 0,
                    })?,
                )?;
            }
        }
        Ok(())
    };
    let logical = if a.formats.lbf16_trunk {
        trunk::logical(spec, &a)?
    } else {
        a.clone()
    };
    #[cfg(test)]
    if a.world_size == 1 && a.border_rows == 4096 {
        tail::check_transitions(
            &a, &logical, spec, base, sram, &lane, geom, att, &dense, &moe, &gdps,
            &dsa, &scales, &l, &pages,
        )?;
    }
    let mut step = a.clone();
    if let Some(own) = step.step_mem.take() {
        (step.border_rows, step.border_rx, step.border_tx, step.scratch) =
            (own.border_rows, own.border_rx, own.border_tx, own.scratch);
    }
    let mut report = vec![];
    for rows in [1, 2, 3, 4, 5, 6, 7, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096] {
        if rows <= 8 && rows > step.border_rows {
            continue;
        }
        if rows > a.border_rows {
            continue;
        }
        let mut total = 0;
        if rows <= 8 {
            charge(&mut total, crate::engine::direct_trace::mark_pages())?;
        }
        #[cfg(test)]
        ledger.borrow_mut().clear();
        if rows <= 8 {
            let key = DecodeProgramKey {
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket,
                want_all_logits: true,
                expert_class: ExpertClass::Writing,
            };
            let plan = programs::plan_unified_stage_writing(
                &l,
                spec,
                &step,
                base,
                Some(sram),
                &lane,
                geom,
                att,
                &dense,
                &moe,
                &BTreeMap::new(),
                &gdps,
                &dsa,
                key,
                wide,
                join.then_some(&scales),
                |_| Ok(()),
            )?;
            #[cfg(test)]
            if join && a.formats.lbf16_trunk {
                let counts = plan.units.iter().map(|u| match u {
                    StageDecodeUnit::Plain(g) => g.nodes.len(),
                    StageDecodeUnit::WideMoe { .. } => 0,
                }).collect::<Vec<_>>();
                eprintln!("joined {} {} T={rows} nodes={counts:?}", a.world_size, a.rank);
                assert!(counts.len() <= 4 && counts.iter().all(|&n| n > 0 && n <= 3950));
            }
            // TODO(rusty-bends-overhaul): the page census and device must select the same order, including unjoined longer writing steps.
            let inside = plan.expert_words.is_some() || (join && moe.is_empty());
            let issue = order.of_program(key.expert_class, inside);
            for u in plan.units {
                match u {
                    StageDecodeUnit::Plain(g) => charge(&mut total, pages_in_order(g, issue)?)?,
                    StageDecodeUnit::WideMoe {
                        stage_block_idx,
                        r_block_in,
                        r_post_mixer,
                        r_out,
                        scratch,
                        ..
                    } => expert(
                        &mut total,
                        stage_block_idx,
                        rows,
                        key.expert_class,
                        scratch,
                        [r_block_in, r_post_mixer, r_out],
                    )?,
                }
            }
            for nodes in plan.head_chunks {
                charge(
                    &mut total,
                    head_pages(JoinedNodeGroup {
                        nodes,
                        reuse: vec![],
                        block_count: 0,
                    })?,
                )?;
            }
        } else {
            let key = PrefillProgramKey {
                full_only: false,
                lane: 0,
                sub_rows: rows,
                border_row_offset: 0,
                ctx_bucket,
                state_parity: 0,
                conv_slot_in: 0,
                want_all_hidden: a.head.is_some(),
                want_last_row_head: a.head.is_some() && !a.formats.lbf16_head,
                expert_class: ExpertClass::Reading,
            };
            let plan = programs::waves::build(&l, rows, |launch| plan_cached_stage_prefill(
                launch,
                spec,
                &logical,
                base,
                Some(sram),
                &lane,
                geom,
                att,
                &dense,
                &moe,
                &gdps,
                &dsa,
                key,
                wide,
                options,
                |_| Ok(()),
            ))?;
            // A packed last-row readout executes after the cached prompt tile, using its recycled block work.
            if let Some((s, h)) = a.head.as_ref().filter(|_| a.formats.lbf16_head) {
                let row = 2 * spec.dim;
                let x = plan
                    .all_hidden
                    .ok_or("missing last row")?
                    .subspan(u64::from(rows - 1) * row, row)
                    .map_err(|e| e.to_string())?;
                let y = plan
                    .block_work
                    .subspan(0, spec.vocab_size * if h.unemb_logits_in_fp32 { 4 } else { 2 })
                    .map_err(|e| e.to_string())?;
                let weight = h.output_w.bind(s.bind(base)?)?;
                let p = p.ok_or("missing head")?;
                let nodes = p.head_product(&l, weight, x, y, 1, h.unemb_logits_in_fp32, None)?;
                charge(
                    &mut total,
                    head_pages(JoinedNodeGroup {
                        nodes,
                        reuse: p.banks.reuse_spans().to_vec(),
                        block_count: 0,
                    })?,
                )?;
            }
            let plan = if let Some(p) = p {
                programs::prefill(p, &l, base, plan)?
            } else {
                plan
            };
            // The tile stays pinned. Each routed program is pinned only for its own
            // step, and the cache releases idle entries before retrying a compile.
            let mut peak_expert = 0;
            let mut all_experts = 0usize;
            for d in plan.dags {
                match d.kind {
                    PrefillDagKind::WideMoe(w) => {
                        let mut resident = 0;
                        expert(
                            &mut resident,
                            w.stage_block_idx,
                            rows,
                            key.expert_class,
                            w.work_base,
                            [w.r_block_in, w.r_post_mixer, w.r_out],
                        )?;
                        peak_expert = peak_expert.max(resident);
                        all_experts = all_experts
                            .checked_add(resident)
                            .ok_or("expert command count overflow")?;
                    }
                    PrefillDagKind::Edma => {
                        #[cfg(test)]
                        ledger.borrow_mut().push(d.nodes.len());
                        charge(&mut total, Dag::command_pages_upper_bound(&d.nodes).map_err(|e| e.to_string())?)?;
                    }
                    _ => charge(
                        &mut total,
                        pages(JoinedNodeGroup {
                            nodes: d.nodes,
                            reuse: d.reuse,
                            block_count: 0,
                        })?,
                    )?,
                }
            }
            #[cfg(test)]
            if rows >= 1024 {
                eprintln!(
                    "resident {} {} {rows} base={total} peak={peak_expert} all={all_experts}",
                    a.world_size, a.rank
                );
            }
            charge_experts(&mut total, rows, peak_expert, all_experts)?;
        }
        #[cfg(test)]
        {
            let counts = ledger.take();
            eprintln!(
                "ledger {} {} {} {rows} {total} {} {} {}",
                a.world_size, a.rank, a.formats.lbf16_trunk, counts.len(),
                counts.iter().sum::<usize>(), counts.iter().max().unwrap_or(&0)
            );
        }
        report.push((rows, total));
    }
    eprintln!(
        "[stage {}/{}] exact wide={wide} joined={join} pinned command pages {report:?}",
        a.rank, a.world_size
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::stage_loader::{FormatVars, placed};
    use super::*;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    #[test]
    fn lbf16_wide_stages() {
        wide_stages(flash_spec_for_tests(), 4)
    }
    #[test]
    fn lbf16_wide_nano() {
        wide_stages(nano_spec_for_tests(), 1)
    }
    fn wide_stages(spec: NemoChonkSpec, cards: usize) {
        for packed in [true, false] {
            let flag = packed.then_some("1");
            let f = StageFormats::resolve(
                &spec,
                FormatVars {
                    stage_balance: (cards == 4).then_some("reads"),
                    lbf16_trunk: flag,
                    lbf16_head: flag,
                    lbf16_drafter: flag,
                    ..Default::default()
                },
            )
            .unwrap();
            let (plan, state) = super::super::super::stage_loader::placed_rows(&spec, cards, 1, &f, 4096);
            for s in &plan.stages {
                let a = StageArenaPlan::plan_with_formats(&spec, &plan, s, state, 4096, 2, 8, &f).unwrap();
                eprintln!(
                    "wide {cards}c {}..{} packed={packed} cost={} weights={} headroom={} scratch={}",
                    s.block_start,
                    s.block_end,
                    s.compute_cost,
                    a.weight_bytes,
                    s.headroom_bytes(),
                    a.scratch_bytes
                );
                assert!(s.total_hbm_bytes <= s.usable_hbm_bytes);
                assert!(check(&spec, &a, &Prepared::new(), false, false, PrefillOptions::default()).is_err());
                check(&spec, &a, &Prepared::new(), true, true, PrefillOptions::default()).unwrap();
            }
        }
    }

    #[test]
    fn lbf16_trunk_full_stages() {
        for (spec, cards) in [(nano_spec_for_tests(), 1), (flash_spec_for_tests(), 4)] {
            for combined in [false, true] {
                let flag = combined.then_some("1");
                let mut f = StageFormats::resolve(
                    &spec,
                    FormatVars {
                        lbf16_trunk: Some("1"),
                        lbf16_head: flag,
                        lbf16_drafter: flag,
                        ..Default::default()
                    },
                )
                .unwrap();
                // Preview FFNs whose complete v7 slabs would expand.
                f.raw_ffn.ffn = if cards == 1 { [0, 0x82] } else { [0x1bb8a, 0x3bbbb] };
                let (plan, state) = placed(&spec, cards, 1, &f);
                for s in &plan.stages {
                    let a = StageArenaPlan::plan_with_formats(&spec, &plan, s, state, 1024, 2, 8, &f).unwrap();
                    eprintln!("LBF16 {cards}c {}..{} combined={combined}", s.block_start, s.block_end);
                    eprintln!(
                        "weights={} join={} packed={} full={}",
                        a.weight_bytes,
                        a.packed_join.unwrap().bytes,
                        a.trunk.iter().map(|e| e.dst.bytes).sum::<u64>(),
                        a.trunk.iter().map(|e| e.tensor.bytes().unwrap()).sum::<u64>()
                    );
                    let packed = a.trunk.iter().map(|e| e.dst.bytes).sum::<u64>();
                    let full = a.trunk.iter().map(|e| e.tensor.bytes().unwrap()).sum::<u64>();
                    assert!(packed < full);
                    assert_eq!(a.scratch_bytes, s.scratch_bytes);
                    check(&spec, &a, &Prepared::new(), true, combined, PrefillOptions::default()).unwrap();
                }
            }
        }
    }
    #[test]
    fn lbf16_trunk_page_limit() {
        let mut pinned = LIMIT - 5;
        charge_experts(&mut pinned, 4096, 5, 70).unwrap();
        assert_eq!(pinned, LIMIT);
        assert!(charge_experts(&mut pinned, 2048, 1, 2).is_err());
        assert!(charge_experts(&mut pinned, 4096, 1, 0).is_err());
        assert!(charge_experts(&mut (LIMIT - 5), 1024, 5, 70).is_err());
        let mut total = LIMIT - 1;
        assert!(charge(&mut total, 1).is_ok());
        assert!(charge(&mut total, 1).is_err());
        assert!(charge(&mut total, usize::MAX).is_err());
    }
}

#[cfg(test)]
mod tail;

#[cfg(test)]
mod lanes;
