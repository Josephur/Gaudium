//! Opens the card of a stage and loads its weights and kernels.

use super::*;
use crate::engine::nemochonk::cards::dag_sched::Schedule;
use crate::engine::nemochonk::cards::stage_loader::{DraftReads, StepReads};
use crate::engine::nemochonk::sparse::{
    dsa_contig_kv_from_env, dsa_dense_short_from_env, dsa_fp8_mme_decode_from_env,
    dsa_fp8_mme_from_env, validate_dsa_contig_kv_config,
};

impl DirectStageBackend {
    /// Opens the card's Direct-SCAL session, installs H6, allocates the unified HBM arena,
    /// streams all weights belonging to `arena`, stages N2's 20 kernels, and zeroes lane states.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        spec: NemoChonkSpec,
        arena: StageArenaPlan,
        model_dir: &Path,
        kernels_dir: &Path,
        h6_bytes: &[u8],
        tap_cfg: Option<&TapCaptureConfig>,
        live: LiveReporter,
    ) -> Result<(Self, SharedCardSession, StageUploadReport), String> {
        Self::open_with_vision(spec, arena, model_dir, kernels_dir, h6_bytes, tap_cfg, live, 0)
    }

    /// Like [`Self::open`], additionally loading the local on-card Pixtral vision tower when
    /// `vision_max_patches > 0` and the checkpoint includes `vision_encoder`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_with_vision(
        spec: NemoChonkSpec,
        arena: StageArenaPlan,
        model_dir: &Path,
        kernels_dir: &Path,
        h6_bytes: &[u8],
        tap_cfg: Option<&TapCaptureConfig>,
        live: LiveReporter,
        vision_max_patches: u64,
    ) -> Result<(Self, SharedCardSession, StageUploadReport), String> {
        Self::open_stage(spec, arena, model_dir, kernels_dir, h6_bytes, tap_cfg, live, vision_max_patches, false, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::engine::nemochonk::cards::direct_stage) fn open_stage(
        spec: NemoChonkSpec,
        arena: StageArenaPlan,
        model_dir: &Path,
        kernels_dir: &Path,
        h6_bytes: &[u8],
        tap_cfg: Option<&TapCaptureConfig>,
        live: LiveReporter,
        vision_max_patches: u64,
        committed: bool,
        plan: Option<crate::engine::insight::direct::DirectPlan>,
        queue_parent: Option<u32>,
    ) -> Result<(Self, SharedCardSession, StageUploadReport), String> {
        use crate::engine::nemochonk::runtime::engine;
        engine::wave_pack_from_env()?;
        let rows = arena.step_mem.as_ref().map_or(arena.border_rows, |step| step.border_rows);
        // Each rollback side must hold every writing row, even when tile memory is larger.
        let admitted = arena.lane_state.gdp_blocks.iter().fold(rows, |n, g| {
            let side = g.conv_total_bytes.checked_div(g.conv_slot_bytes).unwrap_or(0) / 2;
            u64::from(n).min(side.max(1)) as u32
        });
        engine::validate_lookup_rows(engine::lookup_max_from_env()?, admitted)?;
        // (the formats the arena was planned in: the upload and every program follow them)
        let requested = std::env::var_os(crate::engine::nemochonk::cards::dag_sched::ENV);
        let schedule = Schedule::parse(requested.as_deref())?;
        let mut prefill_chain = prefill_chain_from_env(arena.formats.v2_experts)?;
        let compact_request =
            crate::engine::nemochonk::experts::wide::v2_compact_mme_from_env()?;
        let formats = arena.formats;
        let want_v2_moe = formats.v2_experts;
        let want_idx_fastpath = {
            let raw = std::env::var_os(IDX_FASTPATH_ENV);
            parse_idx_fastpath_env(raw.as_ref().map(|v| v.to_string_lossy()).as_deref())?
        };
        let want_dsa_dense_short = dsa_dense_short_from_env()?;
        let mut arena = arena;
        arena.moe_sram = crate::engine::nemochonk::experts::activation::for_formats(&formats)?;
        let want_dsa_fp8_mme = dsa_fp8_mme_from_env()?;
        let want_dsa_fp8_mme_decode = dsa_fp8_mme_decode_from_env()?;
        let want_dsa_contig_kv = dsa_contig_kv_from_env()?;
        // Fail closed BEFORE acquiring the card on unsupported KV cache formats (AGENTS.md §3b).
        validate_dsa_contig_kv_config(want_dsa_contig_kv, arena.lane_state.kv_format)?;
        if arena.mtp.is_some() {
            validate_dsa_contig_kv_config(want_dsa_contig_kv, arena.lane_state.mtp_kv_format)?;
        }
        let raw_join = std::env::var_os(BF16_JOIN_ENV);
        let drafting = arena.mtp.is_some().then_some((arena.world_size, arena.lanes));
        let mut bf16_join = formats.bf16_join(raw_join.as_ref().map(|v| v.to_string_lossy()).as_deref(), false, drafting)?;
        schedule.validate(want_v2_moe, prefill_chain)?;
        if schedule.chains() {
            crate::engine::nemochonk::cards::placement::check_chain_scratch(&spec, &arena)?;
        }
        let mixed_join = arena.mixed_join_measured(&spec);
        let stage_order = std::env::var_os(STAGE_ORDER_ENV);
        let explicit = requested.is_some() || stage_order.is_some();
        let bypass_decode_cache = PrefillOptions::bypass_cache();
        let served_route_capture_spec =
            crate::engine::nemochonk::experts::route_census::served_route_capture_from_env()?;
        if let Some(sel) = &served_route_capture_spec {
            if crate::engine::nemochonk::experts::wide::v2_overlap()? {
                return Err("served route capture cannot be combined with GAUDIUM_NEMO_V2_OVERLAP=1".into());
            }
            if sel.rank >= arena.world_size {
                return Err(format!("served route capture rank {} exceeds {} stages", sel.rank, arena.world_size));
            }
            if sel.rank == arena.rank && !arena.blocks.iter().any(|b| b.block_idx == sel.block_idx) {
                return Err(format!("served route capture block {} is not on rank {}", sel.block_idx, sel.rank));
            }
            if sel.rank == arena.rank {
                route_capture::check_destination(sel)?;
            }
        }
        let stage_order = StageOrder::resolve(stage_order.as_ref().map(|v| v.to_string_lossy()).as_deref(), bf16_join, &formats, mixed_join)?;
        check_v2_overlap(want_v2_moe)?;
        let mut prefill_options = PrefillOptions::for_load(
            arena.world_size, arena.lanes, arena.border_rows, &formats,
            (arena.lane_state.kv_format, arena.lane_state.indexer_format), u64::from(arena.lane_state.context_len),
        )?;
        let prefill_buckets = prefill_buckets_from_env()? || prefill_options.mask_tail;
        let h6 = Coefficients::verify(H6_VERSION, h6_bytes)
            .map_err(|e| format!("verify H6 ({} B): {e}", h6_bytes.len()))?;
        let vision_hbm = StageVision::hbm_reserve(&spec, vision_max_patches)?;
        let border_buffers = border_buffers_from_env()?;
        mixer_timing::check()?;
        let border_banks_layout = BorderBanksLayout::plan(&arena, border_buffers)?;
        let border_banks_hbm = border_banks_layout.map_or(0, |l| l.total_bytes);

        // Prefer routed G2R1 Reports MME session whenever the reports firmware is staged
        // (enabling N2's unified `WideMoeSchedule` for all widths `T = 1..=1,024`);
        // otherwise fall back cleanly to `open_stock_sram`.
        let share = plan.as_ref().map(|p| insight::LayerShare::new(p, &arena));
        let plan = plan.filter(|_| share.as_ref().is_some_and(|layout| layout.owner));
        let bytes = insight::bytes(plan.as_ref())?;
        let arcs = crate::engine::insight::direct::VerifiedArcs::default();
        // Every process inherits the routed image. Only the owner issues reader commands.
        let images = if share.is_some() {
            let root = direct_owner::routed_nic_root().ok_or("missing routed NIC images")?;
            Some(routes::Images::checked(Some(root)).map_err(|e| e.to_string())?)
        } else { None };
        let use_compact_reports = images.is_some() || routes::dag_routed_preflight().is_ok();
        let expert_blocks = arena.blocks.iter().filter(|b| matches!(b.ffn, FfnWeightsPlan::ShortcutMoe(_))).count();
        let native = use_compact_reports && expert_blocks > 0
            && crate::engine::nemochonk::cards::placement::auto_order_layout(&spec, &arena, prefill_options.tiles);
        let automatic = native && !explicit && !bypass_decode_cache;
        let default_order = Schedule::automatic(
            &spec, &arena, automatic, prefill_chain || crate::engine::nemochonk::experts::wide::allow_auto_chain()?,
        );
        if default_order != Schedule::Default {
            prefill_chain |= default_order.chains();
            prefill_options.apply_default_schedule(default_order);
        }
        let stage_order = default_order.decode(schedule.decode(stage_order));
        // (Rapid: a named preset, or the one the engine chose for this load by itself)
        #[cfg(feature = "rapid-stage")]
        super::super::rapid::opened(
            "schedule",
            if schedule != Schedule::Default { &schedule } else { &default_order },
        );
        if !use_compact_reports || (schedule != Schedule::Default && expert_blocks == 0) {
            stage_order.require_inside(arena.rank, 0, expert_blocks)?;
        }
        formats.require_v2(arena.rank, expert_blocks, use_compact_reports)?;
        let auto_join = raw_join.is_none() && arena.world_size == 1
            && formats.auto_join(automatic, drafting, mixed_join)?;
        if bf16_join || auto_join {
            if !use_compact_reports {
                return Err(format!("{BF16_JOIN_ENV}=1: stage {} has no routed experts to replace on this firmware", arena.rank));
            }
            let cfgs = spec.blocks.iter()
                .filter(|b| arena.blocks.iter().any(|a| a.block_idx == b.block_idx && matches!(a.ffn, FfnWeightsPlan::ShortcutMoe(_))))
                .map(|b| MoeBlockConfig::from_block_with_precision(&spec, b, formats.dense))
                .collect::<Result<Vec<_>, _>>()?;
            match require_bf16_join(arena.rank, cfgs.iter()) {
                Ok(()) => bf16_join = true,
                Err(reason) if auto_join => eprintln!("[nemochonk] keeping separate BF16 experts ({reason})"),
                Err(reason) => return Err(reason),
            }
        }
        // The burst order of joined BF16 was measured on one card only.
        let stage_order = stage_order.or_automatic(bf16_join, automatic && arena.world_size == 1, &formats, mixed_join);
        if auto_join || default_order != Schedule::Default {
            let _ = emit_auto_schedule(
                &mut std::io::stderr().lock(),
                arena.rank,
                default_order,
                prefill_chain,
                bf16_join,
            );
        }
        let tiles = prefill_options.tiles;
        tiles.check_rows(arena.border_rows)?;
        tiles.check_formats(arena.border_rows, &formats)?;
        if arena.border_rows > MAX_WIDE_MOE_ROWS && !use_compact_reports {
            return Err(format!("stage {}: tiles of {} rows need firmware with compact reports", arena.rank, arena.border_rows));
        }
        // (a worker did this first; the checks that open a stage in their own process come here directly)
        // TODO(proof #1217): no stage opens its card while a call may be in Rattle, whoever opens it.
        crate::engine::nemochonk::cards::lossless::authenticate(&formats, kernels_dir)?;
        let packed = if arena.packed_join.is_some() {
            crate::engine::nemochonk::cards::lossless::prepare_stage(&arena, &spec, model_dir)?
        } else {
            Default::default()
        };
        crate::engine::nemochonk::cards::lossless::admission::check(
            &spec, &arena, &packed, use_compact_reports, bf16_join, prefill_options,
        )?;
        // All that can refuse the load without the card does so before the card opens.
        let gdp_geom =
            GdpGeometry::from_config(&spec.gdp, spec.norm_eps).map_err(|e| e.to_string())?;
        let mut dsa_geom = DsaGeometry::from_spec(
            &spec,
            &spec.dsa,
            arena.lane_state.kv_format,
            arena.lane_state.indexer_format,
        )
        .map_err(|e| e.to_string())?
        .with_decode_idx_fastpath(want_idx_fastpath)
        .with_dsa_dense_short(want_dsa_dense_short)
        .with_dsa_fp8_mme(want_dsa_fp8_mme)
        .with_dsa_fp8_mme_decode(want_dsa_fp8_mme_decode)
        .with_dsa_contig_kv(want_dsa_contig_kv);
        dsa_geom.even_batches = std::env::var(FINE_SCAN_ENV)
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let mtp_dsa_geom = match &spec.mtp {
            Some(mtp) if arena.mtp.is_some() => Some(
                DsaGeometry::from_spec(
                    &spec,
                    &mtp.dsa,
                    arena.lane_state.mtp_kv_format,
                    arena.lane_state.mtp_indexer_format,
                )
                .map_err(|e| e.to_string())?
                .with_decode_idx_fastpath(want_idx_fastpath)
                .with_dsa_fp8_mme_decode(want_dsa_fp8_mme_decode)
                .with_dsa_contig_kv(want_dsa_contig_kv),
            ),
            _ => None,
        };

        let mut dense_cfgs = BTreeMap::new();
        let mut moe_cfgs = BTreeMap::new();
        for blk_plan in &arena.blocks {
            let blk = &spec.blocks[blk_plan.block_idx];
            match &blk.ffn {
                // (in the format of the block's planned weights)
                Some(FfnSpec::Dense(_)) => {
                    dense_cfgs.insert(blk.block_idx, DenseFfnConfig::from_block_with_precision(&spec, blk, formats.dense)?);
                }
                Some(FfnSpec::ShortcutMoe(_)) => {
                    moe_cfgs.insert(
                        blk.block_idx,
                        MoeBlockConfig::from_block_with_precisions(&spec, blk, formats.dense, formats.moe_latent)?,
                    );
                }
                None => {}
            }
        }
        let mut mtp_moe_cfgs = Vec::new();
        if let Some((_, mp)) = &arena.mtp {
            for (_, lp) in &mp.layers {
                mtp_moe_cfgs.push(MtpMoeConfig::from_spec_with_precision(
                    &spec,
                    lp.layer_idx,
                    formats.drafter_layers,
                )?);
            }
        }
        let tap_writer = match tap_cfg.filter(|_| !committed) {
            Some(cfg) => TapCaptureWriter::open_for_stage(
                cfg,
                arena.rank,
                arena.world_size,
                arena.block_start,
                arena.block_end,
            )?,
            None => None,
        };
        let max_oov = match arena.mtp.as_ref().and_then(|(_, mp)| mp.draft_shortlist.as_ref()) {
            Some((_, dp)) if u64::from(dp.shortlist_vocab) < spec.vocab_size => Some(resolve_shortlist_max_oov()?),
            _ => None,
        };
        let packed_step_enabled = engine::packed_for_load(&formats)?;
        let mut arena = arena;
        gaudium_base::before_a_card()?;
        let mut reader_lease = None;
        let wide_commands = prefill_room::session_wide(tiles.wide_commands(), use_compact_reports, images.is_some())
            .map_err(|why| format!("stage {}: {why}", arena.rank))?;
        let (mut session, has_compact_mme, session_config) = if use_compact_reports {
            let cfg = direct_owner::routed_config(
                arena
                    .total_hbm_bytes
                    .saturating_add(vision_hbm)
                    .saturating_add(border_banks_hbm)
                    .checked_add(bytes).ok_or("reader HBM overflow")?,
                wide_commands,
            )?;
            let mut s = if let Some(images) = images {
                let guards = crate::engine::shared::lease::Lease::acquire_for(queue_parent).map_err(|e| e.to_string())?;
                let s = images.open(&[cfg.into()], &guards.1, &arcs).map_err(|e| e.to_string())?;
                reader_lease = Some(guards);
                s
            } else if g2cf_exec::runtime::dag_sram_b_preflight().is_ok() {
                routes::opened(DagSession::open_compact_mme_sram_b(cfg)
                    .map_err(|e| format!("stage {} open_compact_mme_sram_b: {e}", arena.rank))?)
                    .map_err(|e| format!("stage {} routes::opened: {e}", arena.rank))?
            } else {
                routes::opened(DagSession::open_compact_mme_reports(cfg)
                    .map_err(|e| format!("stage {} open_compact_mme_reports: {e}", arena.rank))?)
                    .map_err(|e| format!("stage {} routes::opened: {e}", arena.rank))?
            };
            let policy = CompactSetupPolicy {
                allow_nonzero_initial_cursor: true,
                parallel_setup_readback: true,
                share_identical_tables: true,
                carry_verified_idle_state: true,
                ..CompactSetupPolicy::NONE
            };
            let set = s.set_compact_setup_policy(policy)
                .map_err(|e| format!("stage {} set_compact_setup_policy: {e}", arena.rank))
                .and_then(|_| s.set_mme_report_limit(MME_REPORT_LIMIT)
                    .map_err(|e| format!("stage {} set_mme_report_limit: {e}", arena.rank)))
                .and_then(|_| s.set_mme_completion_reports(true)
                    .map_err(|e| format!("stage {} set_mme_completion_reports: {e}", arena.rank)));
            if let Err(e) = set {
                return Err(direct_owner::load_failed(e, s.close()));
            }
            if std::thread::available_parallelism().map_or(0, |n| n.get()) >= 3 {
                let _ = s.set_completion_spin_limit(Duration::from_millis(10));
            }
            (s, true, cfg)
        } else {
            let cfg = direct_owner::stock_config(
                arena
                    .total_hbm_bytes
                    .saturating_add(vision_hbm)
                    .saturating_add(border_banks_hbm),
            )?;
            let s = DagSession::open_stock_sram(cfg)
                .map_err(|e| format!("stage {} open_stock_sram: {e}", arena.rank))?;
            (s, false, cfg)
        };

        let profile = crate::engine::shared::session_size::profile(has_compact_mme, wide_commands > 0);
        let report = super::stage_hbm_report(&arena, vision_hbm, border_banks_hbm, bytes)
            .and_then(|report| crate::engine::shared::session_size::report_open(
                report, session_config, profile, session.hbm_capacity(), session.shared_bytes(),
            ));
        match report {
            Ok(report) => {
                report.publish_live(&live);
                eprintln!("[gaudium] stage {} SDK HBM allocation: {} bytes", arena.rank, report.total_bytes());
            }
            Err(why) => eprintln!("[gaudium] stage {} HBM allocation report unavailable: {why}", arena.rank),
        }

        let init_res = (|| -> Result<(ResidentBuffer, Option<ResidentBuffer>, ResidentBuffer, KernelBank, Option<Routes>, StageUploadReport, Option<StageVision>), String> {
            session
                .install_h6(&h6)
                .map_err(|e| format!("stage {} install_h6: {e}", arena.rank))?;
            let routes = if has_compact_mme {
                Some(
                    Routes::open(&mut session)
                        .map_err(|e| format!("stage {} Routes::open: {e}", arena.rank))?,
                )
            } else {
                None
            };
            let buf = session
                .alloc_hbm_aligned(arena.total_hbm_bytes, 4096)
                .map_err(|e| {
                    format!(
                        "stage {} alloc_hbm_aligned ({} B): {e}",
                        arena.rank, arena.total_hbm_bytes
                    )
                })?;
            let border_banks_buf = match border_banks_layout {
                Some(layout) => Some(
                    session
                        .alloc_hbm_aligned(layout.total_bytes, 4096)
                        .map_err(|e| {
                            format!(
                                "stage {} alloc_hbm_aligned border_banks ({} B): {e}",
                                arena.rank, layout.total_bytes
                            )
                        })?,
                ),
                None => None,
            };
            let sram_buf = session
                .alloc_sram_aligned(DSA_SRAM_ARENA_BYTES, 4096)
                .map_err(|e| {
                    format!(
                        "stage {} alloc_sram_aligned ({} B, remaining {} B): {e}",
                        arena.rank,
                        DSA_SRAM_ARENA_BYTES,
                        session.sram_remaining()
                    )
                })?;
            let use_v2_fp8 = has_compact_mme && want_v2_moe;
            crate::engine::nemochonk::cards::lossless::upload(&mut arena,&spec,packed,&mut session,buf,sram_buf.span(),&live)?;
            let report = upload_stage_weights_with_v2(
                &mut session,
                buf,
                &arena,
                &spec,
                model_dir,
                &live,
                use_v2_fp8,
            )?;
            // `require_bf16_join` passed: every exact expert block joins.
            let inside = if bf16_join { expert_blocks } else { report.moe_v2_plans.len() };
            if !bf16_join || expert_blocks != 0 {
                stage_order.require_inside(arena.rank, inside, expert_blocks)?;
            }
            let drafter_layers = arena.mtp.as_ref().filter(|_| formats.mtp_v2_experts).map_or(0, |(_, mp)| mp.layers.len());
            // TODO(proof #1217): every uploaded drafter layer has its V2 plan when they were
            // asked for; the drafter never quietly runs in the format of the file.
            if report.mtp_v2_plans.len() != drafter_layers {
                return Err(format!(
                    "stage {}: {} drafter layers have V2 experts, not {drafter_layers}",
                    arena.rank,
                    report.mtp_v2_plans.len(),
                ));
            }
            let mut bank = KernelBank::new(kernels_dir.to_path_buf());
            bank.stage_all_n2_defs(&mut session)?;
            if arena.packed.is_some() {
                use crate::engine::lbf16::kernel::*;
                bank.ensure_staged(&mut session,LBF16_4E_KERNEL_FILE,&LBF16_4E_SPEC)?;
                bank.ensure_staged(&mut session,LBF16_TILE_JOIN_KERNEL_FILE,&LBF16_TILE_JOIN_SPEC)?;
            }
            let vision = StageVision::load(
                &mut session,
                kernels_dir,
                model_dir,
                &spec,
                vision_max_patches,
                &live,
            )?;
            use crate::engine::nemochonk::experts::activation;
            if arena.moe_sram && use_v2_fp8
                && activation::can_extend(session.sram_capacity(), session.sram_remaining())
            {
                arena.moe_extra = Some(session.alloc_sram_aligned(activation::EXTRA, 4096)
                    .map_err(|e| format!("alloc V2 activation SRAM: {e}"))?.span());
            }
            Ok((buf, border_banks_buf, sram_buf, bank, routes, report, vision))
        })();

        let (arena_buf, border_banks_buf, sram_buf, bank, routes, mut report, vision) = match init_res {
            Ok(v) => v,
            Err(e) => {
                return Err(crate::engine::direct_owner::load_failed(e, session.close()));
            }
        };
        let moe_scales_normal = report.moe_scales_normal.clone();
        let moe_v2_plans = report.moe_v2_plans.clone();
        let mtp_scales_normal = report.mtp_scales_normal.clone();
        let mtp_v2_plans = report.mtp_v2_plans.clone();
        // The legacy counter floors losses at zero per layer. Metadata can outweigh compaction.
        let net_weight_bytes = arena.blocks.iter().filter_map(|bp| {
            let packed = moe_v2_plans.get(&bp.block_idx)?;
            let FfnWeightsPlan::ShortcutMoe(base) = &bp.ffn else { return None };
            let original = if let Some(cache) = spec.v2_census() {
                cache.original_bytes[&bp.block_idx]
            } else {
                base.total_bytes
            };
            Some(i128::from(original) - i128::from(packed.total_bytes))
        }).sum::<i128>();
        let n_normal = moe_scales_normal.values().filter(|f| f[0] && f[1]).count();
        let mtp_fmt_note = if arena.mtp.is_some() {
            format!(
                ", mtp_kv={}, mtp_idx={}, mtp_v2_fp8={}/{}",
                arena.lane_state.mtp_kv_format.label(),
                arena.lane_state.mtp_indexer_format.label(),
                mtp_v2_plans.len(),
                mtp_scales_normal.len(),
            )
        } else {
            String::new()
        };
        let raw_mme_pair_caps = if has_compact_mme {
            crate::engine::nemochonk::experts::wide::session_mme_pair_caps(&session)
        } else {
            [0, 0]
        };
        // The parent has already checked the hybrid formats, MTP, both indexers,
        // KV, user overrides, context and command area for this load. Check the
        // resolved tile again after any fallback, then require both verified ARCs.
        let tiles = prefill_options.tiles;
        // An explicit schedule owns expert order even when the caller also requested chaining.
        let auto_read = automatic && tap_cfg.is_none() && prefill_chain;
        let wide_layout = arena.flash_single_wide && arena.world_size == 4 && arena.lanes == 1
            && formats.v2_experts && tiles.two_resident()
            && tiles.wide_commands() == crate::engine::direct_owner::CommandArea::WIDE
            && arena.border_rows == crate::engine::nemochonk::experts::wide::MAX_WIDE_MOE_ROWS
            && tiles.slot_rows(arena.border_rows) == 64;
        let v2_dispatch = crate::engine::nemochonk::experts::wide::V2Dispatch::resolve(
            compact_request, auto_read, wide_layout, arena.border_rows,
            tiles.slot_rows(arena.border_rows), raw_mme_pair_caps,
        );
        let compact_scope = match compact_request {
            Some(true) => "on",
            Some(false) => "off",
            None if auto_read && wide_layout => "auto_wide_read",
            None => "auto_static",
        };
        let has_v2_compact_sram_b = crate::decisions::v2_moe_pair_supports_compact(
            v2_dispatch.ordinary[0], v2_dispatch.ordinary[1],
            crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H,
        );
        let has_v2_compact_rows_128 = crate::decisions::v2_moe_pair_supports_compact(
            v2_dispatch.full_read[0], v2_dispatch.full_read[1], 64,
        );
        let reason = |height| {
            if compact_request.is_none() && (!auto_read || !wide_layout || height != 64) {
                return "static_outside_wide_read";
            }
            crate::engine::nemochonk::experts::wide::v2_compact_route_reason(
                has_compact_mme, compact_request != Some(false), raw_mme_pair_caps, height,
            )
        };
        let v2_compact_route_32 = reason(crate::engine::nemochonk::experts::wide::DEFAULT_PREFILL_SLOT_H);
        let v2_compact_route_64 = reason(64);
        write_stage_stderr_line(&format!(
            "[stage {}] session={} (WideMoeSchedule={has_compact_mme}, v2_compact={has_v2_compact_sram_b}, v2_compact_128={has_v2_compact_rows_128}, mme_caps=[{:#x},{:#x}], v2_compact_route={v2_compact_route_32}, v2_compact_route_128={v2_compact_route_64}, v2_compact_scope={compact_scope}, v2_compact_min_rows={V2_COMPACT_MIN_ROWS}, v2_fp8_sram_b={}/{}, saved={:.2} GiB, moe_normal={n_normal}/{}, kv={}, idx={}{mtp_fmt_note}, border_buffers={}, idx_fastpath={want_idx_fastpath}, dsa_dense_short={want_dsa_dense_short}, dsa_fp8_mme={want_dsa_fp8_mme}, dsa_fp8_mme_decode={want_dsa_fp8_mme_decode}, dsa_contig_kv={want_dsa_contig_kv}, moe_sram={}, moe_extra_bytes={}, v2_weight_positive_bytes={}, v2_weight_net_bytes={net_weight_bytes}, cmd_shared_bytes={}, cmd_pages_free={})\n",
            arena.rank,
            if has_compact_mme { "compact-mme-reports" } else { "stock-sram" },
            raw_mme_pair_caps[0],
            raw_mme_pair_caps[1],
            moe_v2_plans.len(),
            moe_scales_normal.len(),
            report.moe_v2_saved_bytes as f64 / (1u64 << 30) as f64,
            moe_scales_normal.len(),
            arena.lane_state.kv_format.label(),
            arena.lane_state.indexer_format.label(),
            if border_banks_layout.is_some() { 2 } else { 1 },
            arena.moe_sram,
            arena.moe_extra.map_or(0, |sp| sp.bytes()),
            report.moe_v2_saved_bytes,
            session.shared_bytes(),
            session.free_command_pages(),
        ));
        if let Some(p) = &arena.packed {
            write_stage_stderr_line(&format!(
                "[stage {}] formats: lbf16-4e-v7 reserved={} resident={} target_head={} draft_head={} draft_layers={} trunk={} raw_ffn_masks={:x?} speed={} join_workspace={} bytes\n",
                arena.rank,
                p.reserved(),
                p.resident(),
                p.head,
                if arena.mtp.is_some() { p.head } else { 0 },
                p.traffic() - p.head - p.trunk.iter().sum::<u64>(),
                p.trunk.iter().sum::<u64>(),
                arena.formats.raw_ffn.ffn,
                arena.formats.raw_ffn.speed,
                arena.packed_join.map_or(0, |s| s.bytes),
            ));
        }
        let reads = StepReads::of(&arena);
        let saved = StepReads::saved(&arena);
        let gib = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        write_stage_stderr_line(&format!(
            "[stage {}] formats: {}; a writing step reads {:.3} GiB of weights (mixers {:.3}, dense+shared {:.3}, router+latent {:.3}, target head {:.3}) and up to {:.3} GiB of experts a row{}{}\n",
            arena.rank,
            formats.describe(spec.vocab_size),
            gib(reads.fixed()),
            gib(reads.recurrent + reads.attention),
            gib(reads.dense_ffn + reads.shared_expert),
            gib(reads.expert_frame),
            gib(reads.target_head),
            gib(reads.routed_per_row),
            DraftReads::of(&arena).map_or(String::new(), |d| format!(
                "; a draft reads {:.3} GiB of layers{}",
                gib(d.layers()),
                d.head.map_or(String::new(), |h| format!(" and {:.3} GiB of head", gib(h))),
            )),
            if saved.fixed() == 0 {
                String::new()
            } else {
                format!(
                    "; FP8 saves a step {:.3} GiB against BF16 (mixers {:.3}, dense+shared {:.3}, latent {:.3}, target head {:.3})",
                    gib(saved.fixed()),
                    gib(saved.recurrent + saved.attention),
                    gib(saved.dense_ffn + saved.shared_expert),
                    gib(saved.expert_frame),
                    gib(saved.target_head),
                )
            },
        ));

        let observations = if committed && (share.is_some() || tap_cfg.is_some()) {
            match insight::Observations::new(&arena, model_dir, tap_cfg.cloned(), plan, share, &mut session, &arcs) {
                Ok(o) => Some(Box::new(o)),
                Err(e) => {
                    return Err(crate::engine::direct_owner::load_failed(e, session.close()));
                }
            }
        } else { None };
        arena.step_readers = observations.as_deref().and_then(insight::Observations::step_readers);
        let arena_base = arena_buf.span();
        let arena_addr = arena_buf.address();
        let border_banks_base = border_banks_buf.map(|b| b.span());
        let sram_base = sram_buf.span();
        let exact = !formats.fp8_mode && !formats.v2_experts;
        let marks = (exact || formats.v2_experts) && crate::engine::direct_trace::mark_pages() != 0;
        let profile_enabled = marks || std::env::var("GAUDIUM_NEMO_PROFILE")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let trace = crate::engine::multi_card::step_trace::Trace::open(
            "session", arena.rank, !profile_enabled && arena.lanes == 1 && border_buffers == 1,
        );
        let shared = Arc::new(Mutex::new(Some(LiveCardSession {
            timing: (marks || (profile_enabled && exact) || trace.is_some()).then_some(super::super::session::SequenceTiming {
                rank: arena.rank, marks, v2: formats.v2_experts, last_return: None, trace, bucket: 0, prepared: false,
            }),
            session,
            arena_buf,
            arena_base,
            arena_addr,
            border_banks_buf,
            border_banks_base,
            border_banks_layout,
            sram_buf,
            sram_base,
            sram_guard: SramFlightGuard::new(),
        })));

        let mut gdp_index_of_block = BTreeMap::new();
        for (i, g) in arena.lane_state.gdp_blocks.iter().enumerate() {
            gdp_index_of_block.insert(g.block_idx, i);
        }
        let mut sparse_index_of_block = BTreeMap::new();
        for (i, s) in arena.lane_state.sparse_blocks.iter().enumerate() {
            sparse_index_of_block.insert(s.block_idx, i);
        }
        let num_gdp = arena.lane_state.gdp_blocks.len();
        let lane_states = (0..arena.lanes)
            .map(|_| LaneRuntimeState::new(num_gdp))
            .collect();

        let shortlist_is_identity = report.draft_shortlist_is_identity;
        let draft_group_tiles = std::mem::take(&mut report.draft_group_tiles);
        let (shortlist_gate, has_full_fp8_draft) =
            if let Some((_, mp)) = &arena.mtp {
                if let Some((_, dp)) = &mp.draft_shortlist {
                    let full_fp8 = u64::from(dp.resident_vocab) == spec.vocab_size;
                    let gate = max_oov.filter(|_| !report.draft_shortlist_ids.is_empty()).map(|max_oov| {
                        DraftShortlistGate::default_from_ids(spec.vocab_size as usize, &report.draft_shortlist_ids, max_oov)
                    });
                    (gate, full_fp8)
                } else {
                    (None, false)
                }
            } else {
                (None, false)
            };
        let lanes = arena.lanes;
        let default_draft_head_mode = arena.mtp.as_ref().map_or(MtpDraftHeadMode::FullBf16, |(_, mp)| MtpDraftHeadMode::of(mp, spec.vocab_size));

        let (_, packed_pages) = trunk_page_shares(arena.lanes);
        let mtp_capacity = MtpProgramKey::capacity_for_lanes(arena.lanes);
        let served_route_capture = match route_capture::ServedRouteCapture::from_parsed_for_stage(
            served_route_capture_spec,
            &arena,
            model_dir,
            &moe_v2_plans,
        ) {
            Ok(cap) => cap,
            Err(e) => {
                let close_res = {
                    let mut guard = shared.lock().map_err(|_| "SharedCardSession poisoned")?;
                    match guard.take() {
                        Some(live) => live.session.close().map_err(|ce| ce.to_string()),
                        None => Ok(()),
                    }
                };
                return Err(direct_owner::load_failed(e, close_res));
            }
        };
        // Allow one key per expert block for each resident width and the last short
        // read. The session still checks free command pages and runs for every insert.
        // TODO(proof #1217): this host entry limit never reduces existing capacity.
        let wide_capacity = if prefill_buckets { 192usize } else { 64 };
        let wide_capacity = if prefill_options.resident_tail != 0 {
            wide_capacity.max(moe_cfgs.len().saturating_mul(3))
        } else {
            wide_capacity
        };
        let mut backend = Self {
            spec,
            arena,
            border_banks_layout,
            shared: Arc::clone(&shared),
            bank,
            routes,
            has_compact_mme,
            v2_dispatch,
            moe_scales_normal,
            moe_v2_plans,
            mtp_scales_normal,
            mtp_v2_plans,
            gdp_geom,
            dsa_geom,
            mtp_dsa_geom,
            dense_cfgs,
            moe_cfgs,
            mtp_moe_cfgs,
            gdp_index_of_block,
            sparse_index_of_block,
            lane_states,
            tap_writer,
            observations,
            _reader_lease: reader_lease,
            live,
            profile_enabled,
            step_profile: StageStepProfile::default(),
            decode_cache: PreparedProgramCache::new(if prefill_buckets {
                DEFAULT_CACHE_CAPACITY * 2
            } else {
                DEFAULT_CACHE_CAPACITY
            }),
            decode_packed_cache: DecodePackedCache::new(
                DEFAULT_PACKED_CACHE_CAPACITY,
                packed_pages,
            ),
            // (shared programs stay only while each user has a place; so does what every user is
            // given at the start, see `prepared_lengths`)
            prefill_cache: PreparedProgramCache::new(
                if prefill_buckets { 24 } else { DEFAULT_PREFILL_CACHE_CAPACITY }.max(4 * lanes),
            ),
            wide_moe_cache: PreparedProgramCache::new(wide_capacity),
            wide_moe_v2_kinds: BTreeMap::new(),
            v2_moe_selection: V2MoeStageSelection::default(),
            mtp_cache: PreparedProgramCache::new(if prefill_buckets { 48 } else { 0 }.max(mtp_capacity)),
            bypass_decode_cache,
            packed_step_enabled,
            stage_order,
            prefill_chain,
            prepares_ahead: ahead::wanted_by_env(),
            bf16_join,
            prefill_options,
            prefill_buckets,
            prefill_pool_pin: tiles.pool_pin,
            shortlist_gate,
            draft_group_tiles,
            shortlist_is_identity,
            has_full_fp8_draft,
            default_draft_head_mode,
            vision,
            return_head_logits_f32: true,
            take_head_lists: false,
            steps_in_tile: Vec::new(),
            served_route_capture,
            active_served_tile: None,
            #[cfg(feature = "rapid-stage")]
            rapid_prefill_donors: Vec::new(),
            #[cfg(feature = "rapid-stage")]
            rapid_prefill_kernels: BTreeMap::new(),
            #[cfg(feature = "rapid-stage")]
            rapid_wide_moe_kernels: BTreeMap::new(),
            #[cfg(feature = "rapid-stage")]
            rapid_decode_kernels: BTreeMap::new(),
        };

        // TODO(proof #1217): a load that fails behind the open closes its session and tells how that ended.
        if let Err(e) = backend.start() {
            return Err(direct_owner::load_failed(e, backend.drain_and_close()));
        }

        Ok((backend, shared, report))
    }

    /// Stages, clears and prepares all that the first request finds ready.
    fn start(&mut self) -> Result<(), String> {
        // Claim the indexer code windows before prepared programs can own the
        // high pages. Only discovery runs here, including when prewarm is off.
        let exact = !self.arena.formats.fp8_mode && !self.arena.formats.v2_experts;
        if exact && self.arena.lane_state.context_len > DSA_STAGE1_CHUNK {
            let lane = self.bound_lane(0)?;
            let scratch = self.arena.scratch.bind(self.arena_base()?)?;
            for (blocks, geom) in [
                (&lane.sparse, Some(self.dsa_geom)),
                (&lane.mtp, self.mtp_dsa_geom),
            ] {
                if let (Some(block), Some(geom)) = (blocks.iter().find(|b| b.cache.idx_k_cache.is_some()), geom) {
                    self.ensure_dsa_steps_staged(&indexer_pins(geom, block.cache, scratch)?)?;
                }
            }
        }

        // Zero every lane's GDP state on open so fresh lanes start cleanly.
        for lane in 0..self.arena.lanes {
            self.reset_lane(lane)?;
        }

        // Pre-warm hot decode & wide-prefill programs at load time (parallel across all N cards)
        // so both the first prompt tiles (2K/8K/32K) and first user token pay 0 ms compile overhead.
        let prewarm_enabled = !self.bypass_decode_cache && PrefillOptions::prewarm_enabled();
        #[cfg(feature = "rapid-stage")]
        super::super::rapid::opened("prewarm", &u8::from(prewarm_enabled));
        if prewarm_enabled {
            // (a load all in BF16 has room for both, as its admission checked)
            let prompt_first = prefill_room::prompt_first(&self.prefill_options.tiles, self.arena.border_rows) && !self.checked_tiles();
            if prompt_first {
                self.prewarm_hot_prefill_programs()?;
            }
            // A failed optional read can clear the width after decode has
            // already deferred its partial steps. Finish the set in that case.
            let deferred_partial = self.prefill_options.resident_tail != 0;
            self.with_step_memory(Self::prewarm_hot_decode_programs)?;
            if !prompt_first {
                self.prewarm_hot_prefill_programs()?;
            }
            if deferred_partial {
                self.with_step_memory(Self::prewarm_partial_steps)?;
            }
        }
        // The prewarmed load's planned SRAM peak, for the dashboard's SRAM bar.
        // Later requests prepare more programs into the same session; the bar
        // keeps this load-time snapshot, like the observatory's sram footprint.
        if let Ok(guard) = self.shared.lock() {
            if let Some(card) = guard.as_ref() {
                crate::engine::mem_report::note_sram_peak(&self.live, &card.session);
            }
        }
        Ok(())
    }
}

// Discover the merge kernels through the real indexer lowering. This scan is
// never bound or submitted. Two rows cross the first merge boundary, and three
// chunks cover both short and long score modes without sizing work for 1M keys.
// TODO(proof #1217): discovery touches no lane data and only stages authenticated kernels for an owned indexer cache.
fn indexer_pins(
    geom: DsaGeometry,
    cache: DsaLayerCache,
    scratch: Span,
) -> Result<Vec<DsaStep>, String> {
    if cache.max_len <= DSA_STAGE1_CHUNK || cache.idx_k_cache.is_none() {
        return Ok(Vec::new());
    }
    let keys = cache.max_len.min(3 * DSA_STAGE1_CHUNK);
    let rows = 2;
    // Discover the multi-row merge even when the runtime can skip it for
    // a particular bucket. This local copy never selects the execution path.
    let geom = geom.with_decode_idx_fastpath(false);
    let raw = geom.is_fp8_indexer();
    let mut sc = ScratchBump::new(scratch);
    let q = sc.take(DSA_IDX_HEAD_DIM, geom.idx_heads * rows, if raw { 1 } else { 2 })?;
    let weights = sc.take(64, rows, 4)?;
    let cursor = sc.take(1, 1, 4)?;
    let positions = sc.take(geom.topk, rows, 4)?;
    let work = plan_hbm_indexer_scan(geom, keys, rows, raw, &mut sc, &mut Vec::new())?;
    lower_indexer_scan(geom, rows, keys, 0, raw, q, weights, &cache, cursor, &work, positions)
        .map_err(|e| e.to_string())
}

#[test]
fn long_indexer_stages_merge_pins_before_the_first_program() {
    use crate::engine::nemochonk::{
        spec::tests::{flash_spec_for_tests, nano_spec_for_tests},
        state::{LaneStatePlan, StateLayoutConfig},
    };
    use g2cf_exec::arena::Arena;
    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        for fmt in [IndexerCacheFormat::Fp8Group128, IndexerCacheFormat::Bf16] {
            let mut cfg = StateLayoutConfig::from_spec(&spec, 196608, 1, true);
            cfg.indexer_format = fmt;
            let plan = LaneStatePlan::plan(&spec, &cfg).unwrap();
            let arena = Arena::hbm(0x1001_6008_0000_0000, plan.total_lanes_bytes).unwrap();
            let lane = plan.bind_lane(arena.backing()).unwrap();
            let scratch = Arena::hbm(0x1001_6048_0000_0000, 128 << 20).unwrap().backing();
            let geom = DsaGeometry::from_spec(&spec, &spec.dsa, cfg.kv_format, fmt).unwrap();
            let mut cache = lane.sparse.iter().find(|b| b.cache.idx_k_cache.is_some()).unwrap().cache;
            for keys in [32768, 32896, 65536, 196608] {
                cache.max_len = keys;
                let steps = indexer_pins(geom, cache, scratch).unwrap();
                let files: BTreeSet<_> = steps.iter().filter_map(|s| match s {
                    DsaStep::Kernel(p, ..) => Some(p.file),
                    _ => None,
                }).collect();
                if keys == DSA_STAGE1_CHUNK {
                    assert!(files.is_empty());
                    continue;
                }
                assert_eq!(files.len(), 4);
                assert!(files.contains("dsa_idx_pack1_gaudi2.o"));
                assert!(files.contains("dsa_idx_pack2_gaudi2.o"));
                assert!(files.contains("dsa_idx_select_gaudi2.o"));
                assert_eq!(files.contains("dsa_idx_score_raw16_gaudi2.o"), geom.is_fp8_indexer());
            }
            cache.idx_k_cache = None;
            assert!(indexer_pins(geom, cache, scratch).unwrap().is_empty());
        }
    }
}

/// Format and emit a rank's automatic schedule line in a single `write_all` call so concurrent
/// multi-card workers sharing `stderr` do not interleave fragments mid-line (#740).
fn emit_auto_schedule(
    sink: &mut impl std::io::Write,
    rank: usize,
    schedule: Schedule,
    prefill_chain: bool,
    bf16_join: bool,
) -> std::io::Result<()> {
    let line = format!(
        "[stage {rank}] automatic schedule={schedule:?} prefill-chain={prefill_chain} bf16-join={bf16_join}\n"
    );
    sink.write_all(line.as_bytes())
}

#[test]
fn auto_schedule_log_emits_one_intact_line_per_rank_under_concurrency() {
    use std::fs::OpenOptions;
    use std::io::Write;

    struct CallCounter(Vec<Vec<u8>>);
    impl Write for CallCounter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.push(buf.to_vec());
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut counter = CallCounter(Vec::new());
    emit_auto_schedule(&mut counter, 2, Schedule::ChainPolishBurst, true, false).unwrap();
    assert_eq!(counter.0.len(), 1, "must emit the entire line in a single write call");
    assert_eq!(
        String::from_utf8(counter.0.pop().unwrap()).unwrap(),
        "[stage 2] automatic schedule=ChainPolishBurst prefill-chain=true bf16-join=false\n"
    );

    let path = std::env::temp_dir().join(format!(
        "gaudium-auto-sched-log-{}.log",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&path);
    let _ = OpenOptions::new().create(true).write(true).truncate(true).open(&path).unwrap();

    const RANKS: usize = 4;
    const ROUNDS: usize = 32;
    std::thread::scope(|s| {
        for rank in 0..RANKS {
            let path = &path;
            s.spawn(move || {
                let mut f = OpenOptions::new().append(true).open(path).unwrap();
                for _ in 0..ROUNDS {
                    emit_auto_schedule(&mut f, rank, Schedule::ChainPolishBurst, true, false)
                        .unwrap();
                }
            });
        }
    });

    let body = std::fs::read_to_string(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    let lines: Vec<&str> = body.lines().collect();
    assert_eq!(lines.len(), RANKS * ROUNDS);
    for rank in 0..RANKS {
        let want = format!(
            "[stage {rank}] automatic schedule=ChainPolishBurst prefill-chain=true bf16-join=false"
        );
        let seen = lines.iter().filter(|&&l| l == want).count();
        assert_eq!(seen, ROUNDS, "rank {rank} missing or corrupted lines");
    }
}
