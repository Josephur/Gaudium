//! The card worker of a served model and the start of its cluster.

use super::*;
use crate::engine::nemochonk::sparse::{
    dsa_contig_kv_from_env, validate_dsa_contig_kv_config,
};
use crate::engine::nemochonk::cards::stage_loader::{mixed_join_measured, StageFormats};
use crate::engine::nemochonk::cards::placement::{
    arena_budget, plan_direct_for_flash_wide, vision_weights, BlockWorkspace,
};
use crate::engine::nemochonk::runtime::engine::{lookup_max_from_env, validate_lookup_rows};

// TODO(proof #1217): a queue ticket belongs to the one worker's parent,
// whether the routed NIC is reading or idle.
fn grant_parent(tag: u64, cards: usize) -> Result<Option<u32>, String> {
    match (tag, cards) {
        (0, _) => Ok(None),
        (1, 1) => direct_owner::queue_parent().map(Some).map_err(|e| e.to_string()),
        _ => Err("invalid NemoChonk worker grant".into()),
    }
}

/// Entry point for `--nemochonk-card-worker <unix-socket-path>`.
///
/// Opens the card assigned by `WorkerOpenSpec` (pinned to its PCI device by the parent via
/// `spawn_scoped_card_process`), starts `LiveReporter::for_active_device` BEFORE SCAL init,
/// loads this card's contiguous block slice + unified `LaneStatePlan` (including two-sided
/// `gdp_preps` conv rollback rings), and serves `WorkerCmd` frames over `serve_card_worker`.
pub fn serve_live_card_worker(args: &[String]) -> Result<(), String> {
    // Plain stages have no NIC lease. Every deployment still needs the card gate.
    gaudium_base::before_a_card()?;
    mask_tail_from_env()?;
    crate::engine::nemochonk::experts::activation::from_env()?;
    crate::engine::nemochonk::runtime::engine::wave_pack_from_env()?;
    let lookup_max = lookup_max_from_env()?;
    let [sock_path] = args else {
        return Err(format!("usage: {CARD_WORKER_FLAG} <unix-socket-path>"));
    };
    let mut sock = UnixStream::connect(sock_path)
        .map_err(|e| format!("connect card-worker socket {sock_path}: {e}"))?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    crate::panic_guard::this_is_a_worker_on(std::os::fd::AsFd::as_fd(&sock));
    let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(600)));

    let open = read_open_spec(&mut sock).map_err(|e| format!("read WorkerOpenSpec: {e}"))?;
    let h6_bytes = r_bytes(&mut sock)?;
    let card_dram_bytes = r_u64(&mut sock)?;
    let all_pcis_csv = r_str(&mut sock)?;
    #[cfg(feature = "rapid-stage")]
    let rapid_root = PathBuf::from(r_str(&mut sock)?);
    #[cfg(feature = "rapid-stage")]
    let rapid_reserve = r_u64(&mut sock)?;
    let verify_transport = r_u64(&mut sock)? != 0;
    let flash_single_wide = r_u64(&mut sock)? != 0;
    // The settings the parent resolved the load's formats from: this worker resolves the same from
    // them, whatever its own environment holds.
    let mut fields: [String; FormatSettings::NAMES.len()] = Default::default();
    for field in &mut fields {
        *field = r_str(&mut sock)?;
    }
    let settings = FormatSettings::from_fields(fields);
    // Zero and one retain the original disabled and pipeline-check encodings.
    let mode = r_u64(&mut sock)?;
    if !matches!(mode, 0 | 1 | 3 | 6 | 7) {
        return Err("invalid reader configuration for this cluster".into());
    }
    let committed = mode & 2 != 0;
    let tap_raw = if mode & 1 != 0 {
        let tap_path = PathBuf::from(r_str(&mut sock)?);
        let tap_blocks_raw = r_i32_vec(&mut sock)?;
        let blocks: Vec<usize> = tap_blocks_raw.into_iter().map(|b| b as usize).collect();
        Some((tap_path, blocks))
    } else {
        None
    };

    let grant_tag = r_u64(&mut sock)?;
    let (expected, probes) = if mode & 4 != 0 {
        let expected = r_u64(&mut sock)?;
        if expected == 0 { return Err("missing reader reservation".into()); }
        let ask = crate::engine::insight::direct::link::Ask::read(&mut sock).map_err(|e| e.to_string())?;
        let probes = ask.probes.clone();
        ask.configure();
        (expected, probes)
    } else { (0, None) };

    // Per hop one ring for tiles and one for writing steps, in the order the coordinator sends them.
    let step_slot = step_ring_slot(open.max_slot_bytes, open.tile_rows, open.max_step_rows);
    let take_rings = |peer: usize| -> Result<[(CardRank, Arc<ShmRingMapping>); 2], String> {
        let one = |slot_bytes: usize| {
            let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv ring of card {peer}: {e}"))?;
            let ring = ShmRingMapping::attach_memfd(fd.as_raw_fd(), open.ring_slots, slot_bytes)?;
            Ok::<_, String>((CardRank(peer), ring))
        };
        Ok([one(open.max_slot_bytes)?, one(step_slot)?])
    };
    let [rx_rings, step_rx] = match open.rank.checked_sub(1) {
        Some(from) => take_rings(from)?.map(|r| BTreeMap::from([r])),
        None => Default::default(),
    };
    let [tx_rings, step_tx] = if open.rank + 1 < open.world_size {
        take_rings(open.rank + 1)?.map(|r| BTreeMap::from([r]))
    } else {
        Default::default()
    };

    // The parent sends every ring before reading a reply. Refusing earlier
    // can leave it with a broken pipe and hide the worker's explanation.
    let pre_open = (|| -> Result<_, String> {
        let nic = direct_owner::CommandArea::for_nemo_worker(open.lanes)?;
        PrefillOptions::from_env().and_then(|o| o.tiles.check_rows(open.tile_rows))?;
        validate_lookup_rows(lookup_max, open.max_step_rows)?;
        if open.world_size > 1 && open.transport_kind != TransportKind::HostMemory {
            let uverbs = gaudium_card::preflight::scan_uverbs(Path::new("/dev"))
                .accessible
                .len();
            return Err(live_scale_up_roce_refusal(
                open.transport_kind,
                open.allow_network_firmware,
                &vec![open.module_id; open.world_size],
                uverbs,
            ));
        }
        let parent = grant_parent(grant_tag, open.world_size)?;
        Ok((nic, parent))
    })();
    let (nic, parent) = match pre_open {
        Ok(v) => v,
        Err(err) => {
            let _ = write_reply(&mut sock, &WorkerReply::Error(err.clone()));
            return Err(err);
        }
    };

    // A server ticket must be verified before this worker publishes anything.
    // Keep the lease outside both the backend and the transport so the last
    // shared session reference drops before the card can change hands.
    let grant = if parent.is_some() || nic.is_some() {
        match direct_owner::acquire(parent) {
            Ok(guards) => Some(guards),
            Err(err) => {
                let _ = write_reply(&mut sock, &WorkerReply::Error(err.clone()));
                return Err(err);
            }
        }
    } else {
        None
    };
    let live_tag = std::env::var("GAUDI_LIVE_TAG")
        .unwrap_or_else(|_| open.live_tag("nemochonk"));
    let live = LiveReporter::for_active_device(&open.model_dir);
    live.set_phase(
        "loading",
        &format!(
            "stage {}/{} [{}]: opening Direct-SCAL and streaming weights",
            open.rank, open.world_size, open.pci
        ),
    );

    let open_res = (|| -> Result<(DirectStageBackend, SharedCardSession), String> {
        let spec = NemoChonkSpec::from_dir(&open.model_dir).map_err(|e| e.to_string())?;
        let pcis = parse_pci_list(&all_pcis_csv)?;
        let budgets: Vec<CardBudget> = pcis
            .into_iter()
            .map(|p| CardBudget::from_dram_bytes(p, card_dram_bytes, false))
            .collect();
        let plan = if expected != 0 {
            insight::plan(&spec, open.max_ctx, open.lanes, probes.as_deref(), true)?
        } else { None };
        let bytes = insight::bytes(plan.as_ref())?;
        if expected != bytes { return Err("worker Direct reader plan mismatch".into()); }
        let workspace = insight::workspace(plan.as_ref())?;
        if open.has_vision != (open.vision_max_patches > 0) {
            return Err("worker vision configuration mismatch".into());
        }
        let kv_override = match open.kv_format_tag {
            CACHE_FMT_DEFAULT => None,
            CACHE_FMT_BF16 => Some(KvCacheFormat::Bf16),
            CACHE_FMT_FP8 => Some(KvCacheFormat::Fp8Group128F32Scale),
            other => return Err(format!("invalid WorkerOpenSpec kv_format_tag {other}")),
        };
        let idx_override = match open.indexer_format_tag {
            CACHE_FMT_DEFAULT => None,
            CACHE_FMT_BF16 => Some(IndexerCacheFormat::Bf16),
            CACHE_FMT_FP8 => Some(IndexerCacheFormat::Fp8Group128),
            other => return Err(format!("invalid WorkerOpenSpec indexer_format_tag {other}")),
        };
        let state_opts = spec
            .default_state_opts(open.max_ctx, open.lanes as u64)
            .with_cache_formats(kv_override, idx_override);
        let want_dsa_contig_kv = dsa_contig_kv_from_env()?;
        validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.kv_format)?;
        if open.has_drafter || (open.world_size > 1 && spec.mtp.is_some()) {
            validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.mtp_kv_format)?;
        }
        let tap_cfg = tap_raw.as_ref().map(|(dir, block_indices)| TapCaptureConfig {
            dir: dir.clone(),
            block_indices: block_indices.clone(),
            hidden_dim: spec.dim as u32,
            n_kv_heads: spec.n_kv_heads as u32,
            gq: (spec.n_heads / spec.n_kv_heads.max(1)) as u32,
            head_dim: spec.head_dim as u32,
            kv_elem_bytes: match state_opts.kv_format {
                KvCacheFormat::Bf16 => 2,
                KvCacheFormat::Fp8Group128F32Scale | KvCacheFormat::Fp8Group128Ue8m0 => 1,
            },
        });
        #[cfg(not(feature = "rapid-stage"))]
        let include_mtp = open.has_drafter || (open.world_size > 1 && spec.mtp.is_some());
        // (the runner's binary runs the K=0 trunk on every rank)
        #[cfg(feature = "rapid-stage")]
        let include_mtp = false;
        let formats = StageFormats::resolve(&spec, settings.vars())?;
        let spec = spec.with_scan(&formats, false)?;
        let placement = plan_direct_for_flash_wide(
            &spec,
            SpecPlacementOpts {
                state: state_opts,
                max_step_rows: open.max_step_rows.max(4),
                tile_rows: open.tile_rows,
                prefix_slots: 0,
                include_vision: open.has_vision,
                include_mtp,
                kernel_code_bytes_per_card: 16 << 20,
                border_buffers: border_buffers_from_env()?,
            },
            budgets,
            workspace,
            open.vision_max_patches,
            &formats,
            PrefillOptions::from_env()?.tiles,
            flash_single_wide,
        )?;
        if let Some(p) = &plan {
            insight::LayerShare::validate_split(p, &placement)?;
        }
        let stage = placement.stages.get(open.rank).ok_or("unknown worker rank")?;
        let gdp_state_slots = if open.max_step_rows > 1 || include_mtp { 2 } else { 1 };
        let gdp_max_draft_rows = open.max_step_rows.max(4);
        // TODO(proof #1217): the stage this worker loads is the one its parent placed:
        // the same checkpoint, settings and sizes give the same cut and the same formats.
        // The readers and the tower beside them are part of the bytes both count.
        if stage.total_hbm_bytes != open.planned_hbm_bytes {
            return Err(format!(
                "stage {}: this worker would take {} bytes of HBM, its parent planned {}",
                open.rank, stage.total_hbm_bytes, open.planned_hbm_bytes
            ));
        }
        if (stage.block_start, stage.block_end) != (open.block_start, open.block_end) {
            return Err(format!(
                "stage {}: this worker would load blocks {}..{}, its parent placed {}..{}",
                open.rank, stage.block_start, stage.block_end, open.block_start, open.block_end
            ));
        }
        #[cfg(not(feature = "rapid-stage"))]
        let arena = StageArenaPlan::plan_with_formats(
            &spec,
            &placement,
            &arena_budget(stage, vision_weights(&spec, open.has_vision, open.vision_max_patches)?)?,
            state_opts,
            open.tile_rows,
            gdp_state_slots,
            gdp_max_draft_rows,
            &formats,
        )?
        .with_flash_single_wide(flash_single_wide);
        #[cfg(feature = "rapid-stage")]
        let arena = {
            let _ = (gdp_state_slots, gdp_max_draft_rows);
            let (arena, _) = super::rapid::stage_arena(
                &spec,
                &placement,
                &arena_budget(stage, vision_weights(&spec, open.has_vision, open.vision_max_patches)?)?,
                state_opts,
                (rapid_reserve != u64::MAX).then_some(rapid_reserve),
                &formats,
            )?;
            super::rapid::check_worker(&open, &arena)?;
            arena
        };
        let (backend, shared, report) = DirectStageBackend::open_stage(
            spec,
            arena,
            &open.model_dir,
            &open.kernels_dir,
            &h6_bytes,
            tap_cfg.as_ref(),
            live,
            open.vision_max_patches, committed, plan, grant.as_ref().map(|(_, lease)| lease),
            nic.as_ref().map(|(root, area)| (root.as_path(), area.wide())),
        )?;
        backend.live.set_phase(
            "ready",
            &format!(
                "stage {}/{} [{}] ready ({:.2} GiB weights in {:.1}s)",
                open.rank,
                open.world_size,
                open.pci,
                report.uploaded_bytes as f64 / (1u64 << 30) as f64,
                report.elapsed_secs
            ),
        );
        #[cfg(feature = "rapid-stage")]
        super::rapid::install(rapid_root, report.uploaded_bytes, open.world_size);
        Ok((backend, shared))
    })();

    drop(nic);
    let (backend, shared) = match open_res {
        Ok(v) => v,
        Err(e) => {
            let _ = write_reply(&mut sock, &WorkerReply::Error(e.clone()));
            return Err(e);
        }
    };

    if open.world_size == 1 {
        serve_card_worker(&mut sock, &open, &live_tag, backend, SingleCardTransport::new())
    } else {
        let io = SharedCardMemoryIo::new(shared);
        let transport = HostMemoryTransport::new(
            CardRank(open.rank),
            open.world_size,
            Duration::from_secs(120),
            io,
            tx_rings,
            rx_rings,
        )
        .with_step_rings(step_tx, step_rx)
        .with_integrity_check(verify_transport);
        serve_card_worker(&mut sock, &open, &live_tag, backend, transport)
    }
}

/// Slot size of the rings that carry writing steps, derived from the tiles' slot on both ends.
fn step_ring_slot(tile_slot_bytes: usize, tile_rows: u32, step_rows: u32) -> usize {
    (tile_slot_bytes / tile_rows.max(1) as usize + 1)
        .saturating_mul(step_rows.max(1) as usize)
        .clamp(1 << 20, tile_slot_bytes.max(1 << 20))
        .next_multiple_of(4096)
}

/// Configuration for spawning a live 1..=N card [`CardCluster`] backed by [`DirectStageBackend`].
pub struct LiveClusterLaunch {
    pub model_dir: PathBuf,
    pub kernels_dir: PathBuf,
    pub h6_bytes: Vec<u8>,
    pub raw_pcis: String,
    pub max_ctx: u64,
    pub lanes: usize,
    pub max_step_rows: u32,
    pub tile_rows: u32,
    pub include_mtp: bool,
    pub verify_transport: bool,
    /// Requested multi-card inter-stage transport (`HostMemory` default; `NicRawDb`/`NicWtd` opt-in).
    pub transport_kind: TransportKind,
    /// Explicit opt-in flag (`--nemochonk-net-fw`) required before any scale-up RoCEv2 transport.
    pub allow_network_firmware: bool,
    pub tap_cfg: Option<TapCaptureConfig>,
    pub live_tag_prefix: String,
    /// Optional attention K/V cache override (`None` = model default: BF16 attention K/V).
    pub kv_format: Option<KvCacheFormat>,
    /// Optional search/indexer cache override (`None` = model default: FP8 group-128 keys).
    pub indexer_format: Option<IndexerCacheFormat>,
    /// The settings the load's weight formats and stage cut are resolved from, here and in every
    /// card worker ([`FormatSettings::from_env`] for a load that only its environment describes).
    pub settings: FormatSettings,
    /// Maximum patches for the on-card Pixtral vision tower (`0` = text-only, no vision tower).
    pub vision_max_patches: u64,
    /// The profile with the wide command area every stage worker starts on, where the parent chose
    /// that area for the load ([`crate::engine::direct_owner::nemo_area`]); the plan counted on it.
    pub wide_profile: Option<PathBuf>,
    /// Eligible four-card Flash load on an inherited `SramB` profile keeping the common area
    /// (`GAUDIUM_NEMO_WIDE_COMMANDS=0`, common HBM fallback, or inherited wide patch): preserve
    /// the parent's `SramB` environment instead of applying `GAUDIUM_DIRECT_STOCK_CONFIG`.
    pub preserve_sram_b: bool,
    /// Explicit parent admission decision for the measured four-card single-lane Flash wide route
    /// (`#1245`), propagated identically to coordinator placement and every stage worker.
    pub flash_single_wide: bool,
}

/// Validates requested multi-card transport BEFORE opening any card or spawning workers
/// (`AGENTS.md §3b`, `§6.3`). Never silently downgrades `NicRawDb` / `NicWtd` / `VendorNicFw`
/// to `HostMemory`.
// TODO(proof #1217): no live card is opened when an unsupported or unauthenticated
// multi-card transport is requested; every refusal is explicit and pre-open.
pub fn validate_live_transport_launch(
    world_size: usize,
    kind: TransportKind,
    allow_network_firmware: bool,
    module_ids: &[Option<u8>],
    uverbs_accessible: usize,
) -> Result<TransportKind, String> {
    if world_size == 0 {
        return Err("live cluster requires at least 1 card".into());
    }
    if world_size == 1 {
        return Ok(TransportKind::SingleCard);
    }
    let cfg = TransportConfig {
        kind,
        allow_network_firmware,
        ..Default::default()
    };
    let resolved = cfg.validate(world_size)?;
    if resolved == TransportKind::HostMemory {
        return Ok(TransportKind::HostMemory);
    }
    Err(live_scale_up_roce_refusal(
        resolved,
        allow_network_firmware,
        module_ids,
        uverbs_accessible,
    ))
}

/// Spawns `N >= 1` isolated per-card Direct-SCAL worker processes (`--nemochonk-card-worker`),
/// streams verified H6 bytes and inter-card `memfd` rings, waits for all `N` cards to load in
/// parallel, and guarantees clean teardown of all workers if any card fails.
pub fn spawn_live_cluster(
    launch: &LiveClusterLaunch,
) -> Result<(CardCluster, PlacementPlan), String> {
    PrefillOptions::from_env()?;
    let spec = NemoChonkSpec::from_dir(&launch.model_dir).map_err(|e| e.to_string())?;
    let formats = StageFormats::resolve(&spec, launch.settings.vars())?;
    spawn_with_readers(launch, &spec.with_scan(&formats, true)?, None, None, None)
}

fn worker_tiles(lanes: usize, wide: bool) -> impl Iterator<Item = (&'static str, &'static str)> {
    crate::engine::nemochonk::cards::prefill_cache::LANE_TILES.into_iter().filter(move |_| lanes > 1 && wide)
}

/// [`spawn_live_cluster`] of an admitted model, with the readers its admission chose. Keeps the
/// admitted sizing index alive across the coordinator's placement and cache checks; each worker
/// still validates its own mapped checkpoint.
pub(in crate::engine::nemochonk) fn spawn_with_readers(
    launch: &LiveClusterLaunch,
    spec: &NemoChonkSpec,
    ask: Option<&crate::engine::insight::direct::link::Ask>,
    workspace: Option<BlockWorkspace>,
    grant: direct_owner::Grant<'_>,
) -> Result<(CardCluster, PlacementPlan), String> {
    // TODO(proof #1217): reuse only the sizing index for the selected checkpoint.
    if spec.checkpoint_dir.as_ref() != Some(&launch.model_dir) {
        return Err("NemoChonk launch checkpoint changed".into());
    }
    // (no worker of the runner's binary starts without the bundle and the reserve of its coordinator)
    #[cfg(feature = "rapid-stage")]
    let (rapid_root, rapid_reserve, requested_join) = super::rapid::handed()?;
    let _ = prefill_buckets_from_env()?;
    mask_tail_from_env()?;
    let want_dsa_contig_kv = dsa_contig_kv_from_env()?;
    crate::engine::nemochonk::experts::activation::from_env()?;
    crate::engine::nemochonk::runtime::engine::wave_pack_from_env()?;
    validate_lookup_rows(lookup_max_from_env()?, launch.max_step_rows)?;
    let _ = Coefficients::verify(H6_VERSION, &launch.h6_bytes)
        .map_err(|e| format!("verify H6: {e}"))?;
    let requested = parse_pci_list(&launch.raw_pcis)?;
    // TODO(proof #1217): never forward a single-card queue lease to multiple rank workers.
    if requested.len() > 1 && grant.is_some() {
        return Err("a model on several cards (--cards, GAUDIUM_CARDS or IG_PCI) cannot wait in the card queue, which grants one card".into());
    }
    let resolved = resolve_pci_cards(&requested)?;
    let n = resolved.len();

    // Validate requested transport BEFORE opening any card or probing hardware (`AGENTS.md §3b`).
    let module_ids: Vec<Option<u8>> = resolved.iter().map(|c| c.module_id).collect();
    let uverbs_accessible = if n > 1 && launch.transport_kind.requires_network_flag() {
        gaudium_card::preflight::scan_uverbs(Path::new("/dev"))
            .accessible
            .len()
    } else {
        0
    };
    let validated_transport_kind = validate_live_transport_launch(
        n,
        launch.transport_kind,
        launch.allow_network_firmware,
        &module_ids,
        uverbs_accessible,
    )?;

    // Only the host ring leaves the scale-up image available on multiple cards.
    let _ = crate::engine::multi_card::nic_policy::check_and_note_process_nic_policy(
        n,
        validated_transport_kind,
        &launch.live_tag_prefix,
        false,
    )?;

    let mut dram_min = u64::MAX;
    for info in &resolved {
        let total = info
            .probe_hw()
            .map(|p| p.dram_size_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| format!("HBM probe failed on {}", info.pci))?;
        dram_min = dram_min.min(total);
    }
    // TODO(proof #1217): plan with the same minimum capacity sent to every worker so their stage boundaries agree.
    let budgets: Vec<CardBudget> = resolved.iter()
        .map(|info| CardBudget::from_dram_bytes(info.pci.clone(), dram_min, false))
        .collect();

    let state_opts = spec
        .default_state_opts(launch.max_ctx, launch.lanes as u64)
        .with_cache_formats(launch.kv_format, launch.indexer_format);
    validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.kv_format)?;
    if launch.include_mtp && spec.mtp.is_some() {
        validate_dsa_contig_kv_config(want_dsa_contig_kv, state_opts.mtp_kv_format)?;
    }
    let kv_format_tag = match launch.kv_format {
        None => CACHE_FMT_DEFAULT,
        Some(KvCacheFormat::Bf16) => CACHE_FMT_BF16,
        Some(KvCacheFormat::Fp8Group128F32Scale) => CACHE_FMT_FP8,
        Some(KvCacheFormat::Fp8Group128Ue8m0) => {
            return Err("Fp8Group128Ue8m0 attention KV format is not supported on live Direct-SCAL workers; choose Bf16 or Fp8Group128F32Scale".into());
        }
    };
    let indexer_format_tag = match launch.indexer_format {
        None => CACHE_FMT_DEFAULT,
        Some(IndexerCacheFormat::Bf16) => CACHE_FMT_BF16,
        Some(IndexerCacheFormat::Fp8Group128) => CACHE_FMT_FP8,
    };
    let max_step_rows = launch.max_step_rows.max(4);
    let tile_rows = launch.tile_rows.max(16);
    let include_vision = launch.vision_max_patches > 0;
    let vision_max_patches = launch.vision_max_patches;
    let formats = StageFormats::resolve(spec, launch.settings.vars())?;
    let raw_join = std::env::var_os(BF16_JOIN_ENV);
    let env_join = raw_join.as_ref().map(|v| v.to_string_lossy());
    let join = env_join.as_deref();
    #[cfg(feature = "rapid-stage")]
    let join = requested_join.map(super::rapid::join_word).or(join);
    let joined = formats.bf16_join(join, false,
        launch.include_mtp.then_some((budgets.len(), launch.lanes as usize)))?;
    let drafter = launch.include_mtp.then_some((state_opts.mtp_kv_format, state_opts.mtp_indexer_format));
    let mixed = mixed_join_measured(spec, budgets.len(), launch.lanes as usize, (state_opts.kv_format, state_opts.indexer_format), drafter);
    let raw_order = std::env::var_os(STAGE_ORDER_ENV);
    StageOrder::resolve(raw_order.as_ref().map(|v| v.to_string_lossy()).as_deref(), joined, &formats, mixed)?;
    crate::engine::nemochonk::cards::lossless::authenticate(&formats, &launch.kernels_dir)?;
    let placement = plan_direct_for_flash_wide(
        spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows,
            tile_rows,
            prefix_slots: 0,
            include_vision,
            include_mtp: launch.include_mtp,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: border_buffers_from_env()?,
        },
        budgets,
        workspace,
        vision_max_patches,
        &formats,
        PrefillOptions::from_env()?.tiles,
        launch.flash_single_wide,
    )?;
    // Validate the entire manifest before spawning even the first card worker.
    let prepared = crate::engine::nemochonk::cards::lossless::prepare(
        &formats,
        spec,
        &launch.model_dir,
    )?;
    if formats.checked_tiles(tile_rows) {
        let reports = g2cf_exec::runtime::dag_report_preflight().is_ok();
        let options = PrefillOptions::from_env()?;
        let vision = vision_weights(spec, include_vision, vision_max_patches)?;
        // TODO(proof #1217): reject any oversized rank before the first worker can acquire a device.
        let check = |stage: &_| {
            let arena = StageArenaPlan::plan_with_formats(
                spec, &placement, &arena_budget(stage, vision)?, state_opts, tile_rows, 2, max_step_rows, &formats,
            )?
            .with_flash_single_wide(launch.flash_single_wide);
            crate::engine::nemochonk::cards::lossless::admission::check(
                spec, &arena, &prepared, reports, joined, options,
            )
        };
        if formats.lbf16_trunk && placement.stages.len() > 1 {
            crate::threads::scope_result(|scope| {
                let mut jobs = Vec::new();
                for stage in &placement.stages {
                    jobs.push(crate::threads::spawn_scoped_on(std::thread::Builder::new(), scope, || check(stage))
                        .map_err(|e| format!("LBF16 stage check: {e}"))?);
                }
                for job in jobs {
                    crate::threads::wait(job).map_err(|_| "LBF16 stage check panicked")??;
                }
                Ok::<_, String>(())
            })?;
        } else {
            placement.stages.iter().try_for_each(check)?;
        }
    }
    drop(prepared);
    let readers = workspace.map_or(0, |w| w.bytes);
    let ring_slots = 4usize;
    let slot_bytes = (placement.border_token_bytes as usize * tile_rows as usize)
        .max(1 << 20)
        .next_multiple_of(4096);
    let transport_cfg = TransportConfig {
        kind: validated_transport_kind,
        allow_network_firmware: launch.allow_network_firmware,
        verify_integrity: launch.verify_transport,
        ring_slots,
        max_slot_bytes: slot_bytes,
        timeout: Duration::from_secs(120),
    };
    let all_pcis_csv = resolved
        .iter()
        .map(|c| c.pci.canonical())
        .collect::<Vec<_>>()
        .join(",");

    let step_slot = step_ring_slot(slot_bytes, tile_rows, max_step_rows);
    let mut rings = Vec::with_capacity(2 * n.saturating_sub(1));
    let mut ring_fds = Vec::with_capacity(n.saturating_sub(1));
    for hop in 0..n.saturating_sub(1) {
        let mut fds = Vec::with_capacity(2);
        for (kind, bytes) in [("tiles", slot_bytes), ("steps", step_slot)] {
            let (ring, fd) = ShmRingMapping::create_memfd(
                &format!("nc_live_hop_{hop}_{kind}"),
                ring_slots,
                bytes,
            )?;
            rings.push(ring);
            fds.push(fd);
        }
        ring_fds.push(fds);
    }

    let exe = crate::child_program::path()?;
    let sockets = crate::engine::multi_card::worker_sockets::WorkerSockets::new()?;

    let mut listeners = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    for (rank, info) in resolved.iter().enumerate() {
        let (listener, spath) = sockets.bind(rank)?;
        let worker_profile = match launch.wide_profile.as_deref() {
            Some(root) if crate::engine::shared::nic_profile::holds_nic(root) => direct_owner::WorkerProfile::WideNic(root),
            Some(root) => direct_owner::WorkerProfile::Wide(root),
            None if launch.preserve_sram_b => direct_owner::WorkerProfile::InheritedSramB,
            None => direct_owner::WorkerProfile::Default,
        };
        let settings = worker_tiles(launch.lanes, launch.wide_profile.is_some());
        #[cfg(feature = "rapid-stage")]
        let settings = settings.chain(requested_join.map(|join| (BF16_JOIN_ENV, super::rapid::join_word(join))));
        let child = crate::engine::multi_card::live_bench::spawn_with_grant(
            &exe,
            CARD_WORKER_FLAG,
            &spath,
            info,
            rank,
            n,
            &launch.live_tag_prefix,
            grant,
            settings,
            worker_profile,
        )?;
        let child = crate::engine::direct_left::started(child, std::os::fd::AsFd::as_fd(&listener));
        listeners.push(listener);
        children.push(child);
    }

    let open_timeout = Duration::from_secs(600);
    let mut launched = Vec::with_capacity(n);
    let mut setup_err: Option<String> = None;

    for (rank, (listener, mut child)) in listeners.into_iter().zip(children).enumerate() {
        let info = &resolved[rank];
        let wspec = WorkerOpenSpec::from_stage(
            &placement,
            &placement.stages[rank],
            info.accel_index,
            info.module_id,
            max_step_rows,
            &transport_cfg,
            launch.model_dir.clone(),
            launch.kernels_dir.clone(),
        )?
        .with_cache_formats(kv_format_tag, indexer_format_tag)
        .with_vision_max_patches(vision_max_patches);
        match sockets.accept(&listener, rank) {
            Ok(mut sock) => {
                crate::engine::direct_left::connected(&mut child, std::os::fd::AsFd::as_fd(&sock));
                let _ = sock.set_read_timeout(Some(open_timeout));
                let _ = sock.set_write_timeout(Some(open_timeout));
                let res = (|| -> Result<(), String> {
                    write_open_spec(&mut sock, &wspec).map_err(|e| e.to_string())?;
                    w_bytes(&mut sock, &launch.h6_bytes)?;
                    w_u64(&mut sock, dram_min)?;
                    w_str(&mut sock, &all_pcis_csv)?;
                    #[cfg(feature = "rapid-stage")]
                    w_str(&mut sock, &rapid_root)?;
                    #[cfg(feature = "rapid-stage")]
                    w_u64(&mut sock, rapid_reserve)?;
                    w_u64(&mut sock, u64::from(launch.verify_transport))?;
                    w_u64(&mut sock, u64::from(launch.flash_single_wide))?;
                    for field in launch.settings.fields() {
                        w_str(&mut sock, field)?;
                    }
                    let capture = launch.tap_cfg.is_some();
                    let live = ask.is_some() && (capture || readers != 0);
                    let mode = u64::from(capture) | u64::from(live) << 1 | u64::from(readers != 0) << 2;
                    w_u64(&mut sock, mode)?;
                    if let Some(ref tc) = launch.tap_cfg {
                        w_str(&mut sock, &tc.dir.to_string_lossy())?;
                        let blks: Vec<i32> = tc.block_indices.iter().map(|&b| b as i32).collect();
                        w_i32_vec(&mut sock, &blks)?;
                    }
                    w_u64(&mut sock, u64::from(grant.is_some()))?;
                    if readers != 0 {
                        w_u64(&mut sock, readers)?;
                        ask.ok_or("missing reader selection")?.write(&mut sock).map_err(|e| e.to_string())?;
                    }
                    let hops = [rank.checked_sub(1), (rank + 1 < n).then_some(rank)];
                    for fd in hops.into_iter().flatten().flat_map(|hop| &ring_fds[hop]) {
                        fd_pass::send_fd(&sock, fd.as_raw_fd())
                            .map_err(|e| format!("send ring to card {rank}: {e}"))?;
                    }
                    Ok(())
                })();
                launched.push((wspec, sock, WorkerHandle::Process(child)));
                if let Err(e) = res {
                    setup_err = Some(e);
                    break;
                }
            }
            Err(e) => {
                setup_err = Some(format!("accept worker rank {rank}: {e}"));
                // (the worker may have connected already: it ends once nobody can accept it)
                drop(listener);
                let _ = crate::engine::direct_left::wait(&mut child, Instant::now());
                break;
            }
        }
    }

    drop(sockets);

    if let Some(err) = setup_err {
        for r in &rings {
            r.abort();
        }
        for (_, sock, handle) in launched {
            let _ = sock.shutdown(std::net::Shutdown::Both);
            if let WorkerHandle::Process(mut child) = handle {
                let _ = crate::engine::direct_left::wait(&mut child, Instant::now());
            }
        }
        return Err(err);
    }

    // Collect Ready from all N workers concurrently so parallel weight loading is bounded by max stage.
    let mut members = Vec::with_capacity(n);
    let mut first_err: Option<String> = None;
    let load_t0 = Instant::now();
    let ready_replies: Vec<Result<WorkerReply, String>> = crate::threads::scope(|sc| {
        let mut joins = Vec::with_capacity(launched.len());
        for (wspec, sock, handle) in &mut launched {
            let rank = wspec.rank;
            let pci = wspec.pci.canonical();
            let peer = handle.peer();
            joins.push(sc.spawn(move || {
                let mut input = crate::engine::direct_left::PeerStream::new(sock, peer, Some(open_timeout));
                crate::engine::nemochonk::cards::worker::read_reply(&mut input)
                    .map_err(|e| format!("card {rank} [{pci}] read Ready: {e}"))
            }));
        }
        joins
            .into_iter()
            .map(|j| crate::threads::wait(j).unwrap_or_else(|_| Err("ready wait panicked".into())))
            .collect()
    })?;

    for ((wspec, sock, handle), rep) in launched.into_iter().zip(ready_replies) {
        match rep {
            Ok(WorkerReply::Ready { rank, pci, hbm_used_bytes, prewarm_compiled_entries, live_tag }) => {
                if rank != wspec.rank || pci != wspec.pci.canonical() {
                    first_err.get_or_insert_with(|| {
                        format!(
                            "worker identity mismatch: got rank {rank} pci {pci}, expected {} {}",
                            wspec.rank, wspec.pci
                        )
                    });
                }
                println!(
                    "  LIVE READY stage {rank} [{pci}]: blocks {}..{} | arena {:.2} GiB | tag={live_tag}",
                    wspec.block_start,
                    wspec.block_end,
                    hbm_used_bytes as f64 / (1u64 << 30) as f64,
                );
                members.push(crate::engine::nemochonk::cards::worker::ClusterMember {
                    spec: wspec,
                    sock,
                    handle,
                    hbm_used_bytes,
                    prewarm_compiled_entries,
                    live_tag,
                });
            }
            Ok(WorkerReply::Error(msg)) => {
                first_err.get_or_insert_with(|| format!("card {} [{}] load error: {msg}", wspec.rank, wspec.pci));
                members.push(crate::engine::nemochonk::cards::worker::ClusterMember {
                    spec: wspec,
                    sock,
                    handle,
                    hbm_used_bytes: 0,
                    prewarm_compiled_entries: 0,
                    live_tag: String::new(),
                });
            }
            Ok(other) => {
                first_err.get_or_insert_with(|| format!("card {} unexpected reply: {other:?}", wspec.rank));
                members.push(crate::engine::nemochonk::cards::worker::ClusterMember {
                    spec: wspec,
                    sock,
                    handle,
                    hbm_used_bytes: 0,
                    prewarm_compiled_entries: 0,
                    live_tag: String::new(),
                });
            }
            Err(e) => {
                first_err.get_or_insert(e);
                members.push(crate::engine::nemochonk::cards::worker::ClusterMember {
                    spec: wspec,
                    sock,
                    handle,
                    hbm_used_bytes: 0,
                    prewarm_compiled_entries: 0,
                    live_tag: String::new(),
                });
            }
        }
    }

    println!(
        "Live {n}-card cluster ready in {:.2} s",
        load_t0.elapsed().as_secs_f64()
    );

    let mut cluster = CardCluster {
        live: cluster_reporter(members.len()),
        members,
        rings,
        teardown: Teardown::default(),
        closed: AtomicBool::new(false),
        failed: first_err.is_some(),
    };
    if let Some(err) = first_err {
        let close_res = cluster.close_all();
        return Err(match close_res {
            Ok(()) => err,
            Err(ce) => format!("{err} (cleanup: {ce})"),
        });
    }
    Ok((cluster, placement))
}

#[cfg(test)]
mod tests {
    use super::{grant_parent, worker_tiles};

    #[test]
    fn the_worker_grant_is_independent_of_reader_selection() {
        assert_eq!(grant_parent(0, 1), Ok(None));
        assert_eq!(grant_parent(0, 4), Ok(None));
        assert_eq!(grant_parent(1, 1).unwrap(), Some(crate::engine::direct_owner::queue_parent().unwrap()));
        assert!(grant_parent(1, 4).is_err());
        assert!(grant_parent(2, 1).is_err());
    }

    #[test]
    fn lane_command_worker_receives_only_the_wide_multi_lane_settings() {
        for lanes in 1..=4 {
            for wide in [false, true] {
                let mut cmd = std::process::Command::new("worker");
                cmd.envs(worker_tiles(lanes, wide));
                let env: std::collections::BTreeMap<_, _> = cmd.get_envs()
                    .map(|(k, v)| (k.to_str().unwrap(), v.unwrap().to_str().unwrap())).collect();
                if lanes > 1 && wide {
                    assert_eq!(env, [
                        ("GAUDIUM_NEMO_PREFILL_TILE", "1024"),
                        ("GAUDIUM_NEMO_PREFILL_SPLIT_MIXER", "0"),
                        ("GAUDIUM_NEMO_PREFILL_SLOT_H", "32"),
                        ("GAUDIUM_NEMO_PREFILL_POOL_PIN", "0"),
                    ].into());
                } else {
                    assert!(env.is_empty());
                }
            }
        }
    }
}
