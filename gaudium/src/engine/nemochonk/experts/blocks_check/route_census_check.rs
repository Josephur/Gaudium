//! Guarded one-card V2 FP8-143 route census and controlled replay runner
//! (`--nc-direct-check v2-route-census:<spec>`).
//!
//! Captures actual `exp_meta`, `ids`, `rw_in`, `rw_sorted`, `hist`, `row_map`, `slot_map`,
//! `slot_meta`, and (when compact) `route_words` at an already-drained end-of-block diagnostic
//! boundary with zero changes to normal serving DAGs or kernels. Validates every snapshot against
//! structural invariants and CPU reconstruction (all four `slot_meta` words), checks N1 FP32
//! reference outputs when present, and replays saved route dumps by reusing `WideMoeSchedule`
//! through `prepare_forced_v2_program` (skipping the router GEMM and `NcRoute`).

use super::common::*;
use super::*;
use crate::engine::nemochonk::experts::route_census::{
    block_checkpoint_digest_fields, checkpoint_index_digest, hex_encode,
    load_and_validate_dump_file, load_and_verify_served_act_bundle_file,
    parse_route_census_cli_spec, sha256_bytes_hex, validate_v2_route_snapshot,
    verify_bundle_against_dump, write_dump_file_new, RouteCaptureMode, RouteCompactLayout,
    RouteDispatchMode, RouteSource, ServedActBundle, V2RouteMeta, V2RouteSnapshot,
    DEFAULT_SERVED_ACT_MAX_BYTES, INPUT_SOURCE_SERVED_PREFILL_PM, ROUTE_CENSUS_SCHEMA_VERSION,
};
use crate::engine::nemochonk::experts::wide::V2_COMPACT_MIN_ROWS;
use crate::sha256::Sha256;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;

const POISON_BYTE: u8 = 0xFF;

fn sha256_u16_hex(words: &[u16]) -> String {
    let mut h = Sha256::new();
    for &w in words {
        h.update(&w.to_le_bytes());
    }
    hex_encode(&h.finalize())
}

fn first_u16_diff(a: &[u16], b: &[u16]) -> (usize, Option<usize>) {
    let mut diffs = 0usize;
    let mut first = None;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        if x != y {
            if first.is_none() {
                first = Some(i);
            }
            diffs += 1;
        }
    }
    let len_diff = a.len().abs_diff(b.len());
    if len_diff > 0 && first.is_none() {
        first = Some(a.len().min(b.len()));
    }
    (diffs + len_diff, first)
}

fn f32_bits_equal(a: Option<&[f32]>, b: Option<&[f32]>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) if x.len() == y.len() => {
            x.iter().zip(y).all(|(l, r)| l.to_bits() == r.to_bits())
        }
        _ => false,
    }
}

fn block_checkpoint_digest(
    ckpt_index_digest: &str,
    blk_idx: usize,
    v2_plan: &V2Fp8WeightsPlan,
    exp_meta: &[i32],
    ovf_idx: &[i32],
) -> String {
    block_checkpoint_digest_fields(
        ckpt_index_digest,
        blk_idx,
        v2_plan.d_exp_live,
        v2_plan.w1_total_tiles,
        v2_plan.w1_tiles_lo,
        v2_plan.w1_tiles_hi,
        v2_plan.w2_pairs_lo,
        v2_plan.w2_pairs_hi,
        v2_plan.w2_ovf_entries,
        v2_plan.has_ovf,
        v2_plan.total_bytes,
        v2_plan.saved_bytes,
        exp_meta,
        ovf_idx,
    )
}

struct BlockRefData {
    pool_bi: Vec<Vec<u8>>,
    pool_mx: Vec<Vec<u8>>,
    has_prefill: bool,
    out_ref_prefill: Option<Vec<f32>>,
    out_ref_decode: Option<Vec<f32>>,
}

fn load_block_ref_rows(
    ref_dir: &Path,
    blk_idx: usize,
    d: u32,
    s: u32,
) -> Result<BlockRefData, String> {
    if blk_idx == 0 {
        return Err("block 0 has no preceding streams_out reference file".into());
    }
    let row_elems = (d as usize) * (s as usize);
    let d_usize = d as usize;
    let pre_bi_path = ref_dir.join(format!("prefill_block_{:02}_streams_out.npy", blk_idx - 1));
    let pre_mx_path = ref_dir.join(format!("prefill_block_{blk_idx:02}_mixer_out.npy"));
    let pre_out_path = ref_dir.join(format!("prefill_block_{blk_idx:02}_streams_out.npy"));
    let dec_bi_path = ref_dir.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx - 1));
    let dec_mx_path = ref_dir.join(format!("decode_00_block_{blk_idx:02}_mixer_out.npy"));
    let dec_out_path = ref_dir.join(format!("decode_00_block_{blk_idx:02}_streams_out.npy"));

    let out_ref_decode = if dec_out_path.is_file() {
        let v = read_npy_f32(&dec_out_path)?;
        if v.len() != row_elems {
            return Err(format!(
                "{}: decode output ref len {} != expected row_elems {row_elems}",
                dec_out_path.display(),
                v.len()
            ));
        }
        Some(v)
    } else {
        None
    };

    if pre_bi_path.is_file() && pre_mx_path.is_file() {
        let bi_all = read_npy_f32(&pre_bi_path)?;
        let mx_all = read_npy_f32(&pre_mx_path)?;
        if bi_all.is_empty() || bi_all.len() % row_elems != 0 {
            return Err(format!(
                "{}: prefill streams len {} is not a positive multiple of row_elems {row_elems}",
                pre_bi_path.display(),
                bi_all.len()
            ));
        }
        if mx_all.is_empty() || mx_all.len() % d_usize != 0 {
            return Err(format!(
                "{}: prefill mixer len {} is not a positive multiple of d {d_usize}",
                pre_mx_path.display(),
                mx_all.len()
            ));
        }
        let n_bi = bi_all.len() / row_elems;
        let n_mx = mx_all.len() / d_usize;
        if n_bi != n_mx {
            return Err(format!(
                "prefill ref row count mismatch for blk {blk_idx:02}: streams={n_bi} mixer={n_mx}"
            ));
        }
        let out_ref_prefill = if pre_out_path.is_file() {
            let v = read_npy_f32(&pre_out_path)?;
            if v.len() != bi_all.len() {
                return Err(format!(
                    "{}: prefill output ref len {} != expected {}",
                    pre_out_path.display(),
                    v.len(),
                    bi_all.len()
                ));
            }
            Some(v)
        } else {
            None
        };
        let mut pool_bi = Vec::with_capacity(n_bi);
        let mut pool_mx = Vec::with_capacity(n_bi);
        for r in 0..n_bi {
            pool_bi.push(f32_to_bf16_bytes(&bi_all[r * row_elems..(r + 1) * row_elems]));
            pool_mx.push(f32_to_bf16_bytes(&mx_all[r * d_usize..(r + 1) * d_usize]));
        }
        return Ok(BlockRefData {
            pool_bi,
            pool_mx,
            has_prefill: true,
            out_ref_prefill,
            out_ref_decode,
        });
    }

    if dec_bi_path.is_file() && dec_mx_path.is_file() {
        let dec_bi = read_npy_f32(&dec_bi_path)?;
        let dec_mx = read_npy_f32(&dec_mx_path)?;
        if dec_bi.len() != row_elems {
            return Err(format!(
                "{}: decode streams len {} != expected row_elems {row_elems}",
                dec_bi_path.display(),
                dec_bi.len()
            ));
        }
        if dec_mx.len() != d_usize {
            return Err(format!(
                "{}: decode mixer len {} != expected d {d_usize}",
                dec_mx_path.display(),
                dec_mx.len()
            ));
        }
        return Ok(BlockRefData {
            pool_bi: vec![f32_to_bf16_bytes(&dec_bi)],
            pool_mx: vec![f32_to_bf16_bytes(&dec_mx)],
            has_prefill: false,
            out_ref_prefill: None,
            out_ref_decode,
        });
    }

    Err(format!(
        "missing reference inputs for blk {blk_idx:02} under {} (need prefill_block_{:02}_streams_out.npy + prefill_block_{blk_idx:02}_mixer_out.npy or decode_00_block_*)",
        ref_dir.display(),
        blk_idx - 1
    ))
}

fn build_tiled_inputs(ref_data: &BlockRefData, t: u32, d: u32, s: u32) -> (Vec<u8>, Vec<u8>, &'static str) {
    let row_bytes = (d as usize) * (s as usize) * 2;
    let mx_bytes = (d as usize) * 2;
    let avail = ref_data.pool_bi.len();
    let input_source = if !ref_data.has_prefill {
        "decode_row_repeated"
    } else if (t as usize) <= avail {
        "ref_exact"
    } else {
        "ref_tiled_unrotated"
    };
    let mut bi_buf = Vec::with_capacity((t as usize) * row_bytes);
    let mut mx_buf = Vec::with_capacity((t as usize) * mx_bytes);
    for r in 0..(t as usize) {
        let sr = r % avail;
        bi_buf.extend_from_slice(&ref_data.pool_bi[sr]);
        mx_buf.extend_from_slice(&ref_data.pool_mx[sr]);
    }
    (bi_buf, mx_buf, input_source)
}

fn poison_buffer_range(
    session: &mut DagSession,
    buf: ResidentBuffer,
    base_off: u64,
    bytes: u64,
) -> Result<(), String> {
    let chunk = 1 << 20;
    let poison = vec![POISON_BYTE; chunk];
    let mut done = 0u64;
    while done < bytes {
        let n = (bytes - done).min(chunk as u64);
        direct_load::upload(session, buf, base_off + done, &poison[..n as usize])
            .map_err(|e| format!("poison upload at {done}: {e}"))?;
        done += n;
    }
    Ok(())
}

/// Poisons the full V2 scratch region, output span, and (when compact) both the route-words
/// source span and staged active chunk window so stale data cannot mask a dropped write.
fn poison_v2_trial_state(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    routes: Option<&Routes>,
    sched: &WideMoeSchedule,
    s_out: Span,
) -> Result<(), String> {
    let (_, sc, _) = sched
        .v2
        .ok_or("internal: poison_v2_trial_state requires V2 schedule")?;
    poison_buffer_range(session, buf, bump.offset(sched.scratch), sc.total_bytes)?;
    poison_buffer_range(session, buf, bump.offset(s_out), s_out.bytes())?;
    if let (Some((src_span, active_opt, total_words, _, _, _)), Some(r)) =
        (sched.v2_compact_route_info(), routes)
    {
        let rbuf = r
            .buffer()
            .ok_or("internal: compact route poison missing backing buffer")?;
        let rstorage = r.storage().map_err(|e| format!("routes.storage: {e}"))?;
        let src_off = src_span
            .address()
            .checked_sub(rstorage.address())
            .ok_or("compact route source precedes route arena")?;
        poison_buffer_range(session, rbuf, src_off, u64::from(total_words) * 4)?;
        if let Some(active) = active_opt {
            let act_off = active
                .address()
                .checked_sub(rstorage.address())
                .ok_or("compact route active window precedes route arena")?;
            poison_buffer_range(session, rbuf, act_off, active.bytes())?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn download_v2_snapshot(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    routes: Option<&Routes>,
    sched: &WideMoeSchedule,
    exp_meta: Vec<i32>,
    meta: V2RouteMeta,
) -> Result<V2RouteSnapshot, String> {
    let (vp, sc, _) = sched
        .v2
        .ok_or("internal: download_v2_snapshot requires V2 schedule")?;
    let bind = |sl: SpanSlice| sl.bind(sched.scratch);
    let ids = bytes_to_i32s(&download(session, buf, bump, bind(sc.ids)?)?);
    let rw_in = Some(bytes_to_f32s(&download(session, buf, bump, bind(sc.rw_in)?)?));
    let rw_sorted = Some(bytes_to_f32s(&download(session, buf, bump, bind(sc.rw_sorted)?)?));
    let hist = if vp.use_3pass_plan {
        let h_slice = sc.hist.ok_or("internal: 3-pass V2 plan missing hist span")?;
        Some(bytes_to_i32s(&download(session, buf, bump, bind(h_slice)?)?))
    } else {
        None
    };
    let row_map = bytes_to_i32s(&download(session, buf, bump, bind(sc.row_map)?)?);
    let slot_map = bytes_to_i32s(&download(session, buf, bump, bind(sc.slot_map)?)?);
    let slot_meta = bytes_to_i32s(&download(session, buf, bump, bind(sc.slot_meta)?)?);
    let route_words = match (sched.v2_compact_route_info(), routes) {
        (Some((src_span, _, total_words, _, _, _)), Some(r)) => {
            let rbuf = r
                .buffer()
                .ok_or("internal: compact route download missing backing buffer")?;
            let rstorage = r.storage().map_err(|e| format!("routes.storage: {e}"))?;
            let off = src_span
                .address()
                .checked_sub(rstorage.address())
                .ok_or("compact route span precedes route arena")?;
            let raw = session
                .download_range(rbuf, off, u64::from(total_words) * 4)
                .map_err(|e| format!("download compact route_words: {e}"))?;
            Some(
                raw.chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        }
        (Some(_), None) => {
            return Err("internal: compact schedule present without Routes handle".into());
        }
        (None, _) => None,
    };
    Ok(V2RouteSnapshot {
        meta,
        exp_meta,
        ids,
        rw_in,
        rw_sorted,
        hist,
        row_map,
        slot_map,
        slot_meta,
        route_words,
    })
}

fn check_ref_output(
    tag: &str,
    out_words: &[u16],
    t: u32,
    row_elems: usize,
    ref_data: &BlockRefData,
) -> Result<String, String> {
    let want_opt = if !ref_data.has_prefill && t == 1 {
        ref_data.out_ref_decode.as_deref()
    } else if ref_data.has_prefill {
        let want_len = (t as usize) * row_elems;
        ref_data
            .out_ref_prefill
            .as_deref()
            .filter(|v| v.len() >= want_len)
            .map(|v| &v[..want_len])
    } else {
        None
    };
    let Some(want) = want_opt else {
        return Ok("unavailable".into());
    };
    let st = compare_bf16_vs_f32(out_words, want)?;
    if st.nans != 0 || st.cos < 0.9990 {
        return Err(format!(
            "{tag} N1 ref check FAILED: cos={:.6} rel_l2={:.5} max_abs={:.5} nans={}",
            st.cos, st.rel_l2, st.max_abs, st.nans
        ));
    }
    Ok(format!("pass(cos={:.6},rel_l2={:.5})", st.cos, st.rel_l2))
}

/// Entrypoint for `--nc-direct-check v2-route-census:<spec> <kernels_dir> <model_dir> <h6_path>`.
pub fn run_v2_route_census(
    kernels_dir: &Path,
    model_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
) -> Result<(), String> {
    // Perform all host-side validation BEFORE opening any card.
    let cli = parse_route_census_cli_spec(args_spec)?;
    let flash_dir = cli.flash_dir.as_deref().unwrap_or(model_dir);
    let replay_dump = match &cli.replay_path {
        Some(path) => {
            let (snap, census) = load_and_validate_dump_file(path)?;
            if snap.rw_in.is_none() {
                return Err(format!(
                    "replay dump {} is missing rw_in_bits (required to force routing without the router)",
                    path.display()
                ));
            }
            Some((snap, census))
        }
        None => None,
    };
    let served_bundle: Option<ServedActBundle> = match &cli.inputs_path {
        Some(path) => {
            let (dump_snap, dump_census) = replay_dump
                .as_ref()
                .ok_or("inputs=<bundle> requires replay=<dump.json>")?;
            let bundle = load_and_verify_served_act_bundle_file(path, DEFAULT_SERVED_ACT_MAX_BYTES)?;
            verify_bundle_against_dump(&bundle, dump_snap, dump_census)?;
            Some(bundle)
        }
        None => None,
    };
    if served_bundle.is_none() && cli.ref_dir.is_none() {
        return Err(
            "v2-route-census requires ref=<ref_dir> or replay=<dump.json>,inputs=<bundle.act.bin>".into(),
        );
    }

    let spec = NemoChonkSpec::from_dir(flash_dir).map_err(|e| format!("spec: {e}"))?;
    let ckpt_idx_digest = checkpoint_index_digest(flash_dir)?;
    let mut ref_by_block: BTreeMap<usize, BlockRefData> = BTreeMap::new();
    for &blk_idx in &cli.blocks {
        let blk = spec
            .blocks
            .get(blk_idx)
            .ok_or_else(|| format!("block index {blk_idx} out of range"))?;
        let cfg = MoeBlockConfig::from_block(&spec, blk)?;
        if let Some((dump_snap, _)) = &replay_dump {
            let t = cli.rows[0];
            let eff_slot_h = if t <= 8 { 32.min(cli.slot_h) } else { cli.slot_h };
            let want_slot_rows = eff_slot_h.min(t.next_power_of_two());
            if dump_snap.meta.block_idx != blk_idx
                || dump_snap.meta.rows != t
                || dump_snap.meta.slot_rows != want_slot_rows
                || dump_snap.meta.num_experts != cfg.num_experts
                || dump_snap.meta.top_k != cfg.top_k
                || dump_snap.meta.d_lat != cfg.latent_dim
                || dump_snap.meta.d_exp_orig != cfg.expert_hidden_dim
            {
                return Err(format!(
                    "replay dump mismatch vs blk={blk_idx:02} T={t} H={want_slot_rows} (dump has blk={} T={} H={} E={} K={} d_lat={} d_exp={})",
                    dump_snap.meta.block_idx,
                    dump_snap.meta.rows,
                    dump_snap.meta.slot_rows,
                    dump_snap.meta.num_experts,
                    dump_snap.meta.top_k,
                    dump_snap.meta.d_lat,
                    dump_snap.meta.d_exp_orig,
                ));
            }
            if let Some(vr) = cli.valid_rows {
                if vr != dump_snap.meta.valid_rows {
                    return Err(format!(
                        "replay CLI valid_rows={vr} differs from dump valid_rows={}",
                        dump_snap.meta.valid_rows
                    ));
                }
            }
        }
        if let Some(bundle) = &served_bundle {
            if bundle.header.dim != cfg.dim || bundle.header.num_streams != cfg.num_streams {
                return Err(format!(
                    "served activation bundle dims ({}, {}) != model dims ({}, {})",
                    bundle.header.dim, bundle.header.num_streams, cfg.dim, cfg.num_streams
                ));
            }
            continue;
        }
        let ref_dir = cli.ref_dir.as_deref().ok_or("missing ref_dir")?;
        let ref_data = load_block_ref_rows(ref_dir, blk_idx, cfg.dim, cfg.num_streams)?;
        if let Some((dump_snap, _)) = &replay_dump {
            let t = cli.rows[0];
            if dump_snap.meta.input_source == INPUT_SOURCE_SERVED_PREFILL_PM {
                return Err(
                    "served prefill dump requires inputs=<bundle.act.bin> (cannot replay against ref=<ref_dir>)".into(),
                );
            }
            let (bi_buf, mx_buf, _) = build_tiled_inputs(&ref_data, t, cfg.dim, cfg.num_streams);
            let bi_sha = sha256_bytes_hex(&bi_buf);
            let mx_sha = sha256_bytes_hex(&mx_buf);
            if bi_sha != dump_snap.meta.input_bi_sha256 || mx_sha != dump_snap.meta.input_mx_sha256 {
                return Err(format!(
                    "replay input digest mismatch for blk={blk_idx:02} T={t}: dump(bi={}, mx={}) != ref(bi={}, mx={})",
                    &dump_snap.meta.input_bi_sha256[..16],
                    &dump_snap.meta.input_mx_sha256[..16],
                    &bi_sha[..16],
                    &mx_sha[..16],
                ));
            }
        }
        ref_by_block.insert(blk_idx, ref_data);
    }

    if let Some(out) = &cli.out_dir {
        fs::create_dir_all(out).map_err(|e| format!("create out dir {}: {e}", out.display()))?;
    }

    let _grant = direct_owner::acquire(None)?;
    let live_rep = LiveReporter::for_active_device(flash_dir);
    live_rep.set_phase("loading", "nc-direct-check v2-route-census");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    let buffer_bytes: u64 = 10_240 << 20;
    let arena_bytes: u64 = buffer_bytes + (400 << 20);
    let config = direct_owner::routed_config(arena_bytes, 0)?;
    let mut session = if g2cf_exec::runtime::dag_sram_b_preflight().is_ok() {
        routes::opened(DagSession::open_compact_mme_sram_b(config).map_err(|e| format!("open compact sram-b session: {e}"))?)
    } else {
        routes::opened(DagSession::open_compact_mme_reports(config).map_err(|e| format!("open compact reports session: {e}"))?)
    }.map_err(|e| format!("routes::opened: {e}"))?;

    let res = (|| -> Result<(), String> {
        session.set_mme_report_limit(MME_REPORT_LIMIT).map_err(|e| format!("{e}"))?;
        session.set_mme_completion_reports(true).map_err(|e| format!("{e}"))?;
        session
            .install_h6(&Coefficients::verify(H6_VERSION, &h6_bytes).map_err(|e| format!("{e}"))?)
            .map_err(|e| format!("{e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(buffer_bytes, 4096)
            .map_err(|e| format!("alloc HBM: {e}"))?;
        let sram_buf = session
            .alloc_sram_aligned(46 << 20, 4096)
            .map_err(|e| format!("alloc SRAM: {e}"))?;
        let sram_arena = sram_buf.span();
        let pair_caps = crate::engine::nemochonk::experts::wide::session_mme_pair_caps(&session);
        let mut routes_opt = if cli.dispatch == RouteDispatchMode::Compact {
            Some(Routes::open(&mut session).map_err(|e| format!("Routes::open: {e}"))?)
        } else {
            None
        };

        let store = SafetensorsStore::open(flash_dir).map_err(|e| format!("store: {e}"))?;
        let max_t = *cli.rows.iter().max().unwrap_or(&1024);

        println!(
            "[v2-route-census] schema={} dispatch={} slot_h={} mode={} mme_caps=[0x{:x},0x{:x}] blocks={:?} rows={:?}",
            ROUTE_CENSUS_SCHEMA_VERSION,
            cli.dispatch.as_str(),
            cli.slot_h,
            cli.mode.as_str(),
            pair_caps[0],
            pair_caps[1],
            cli.blocks,
            cli.rows,
        );

        let mut census_file = match &cli.out_dir {
            Some(dir) => Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(dir.join("census.jsonl"))
                    .map_err(|e| format!("open census.jsonl: {e}"))?,
            ),
            None => None,
        };

        for &blk_idx in &cli.blocks {
            live_rep.set_phase("census", &format!("blk {blk_idx:02}"));
            let blk = &spec.blocks[blk_idx];
            let cfg = MoeBlockConfig::from_block(&spec, blk)?;
            let base_plan = MoeWeightsPlan::from_block(&spec, blk)?;
            let scan = scan_moe_live_weights(&base_plan, blk, &store)?;
            let v2_plan = V2Fp8WeightsPlan::from_scan(&base_plan, &scan)?;
            let mut bump = Bump::new(buf);
            let s_mw = bump.alloc(v2_plan.total_bytes)?;
            let up = upload_moe_block_weights_v2(
                &mut session,
                buf,
                bump.offset(s_mw),
                &v2_plan,
                &scan,
                blk,
                &store,
            )?;
            let (mw, v2_sp) = v2_plan.bind(s_mw)?;
            let ovf_idx = bytes_to_i32s(&download(&mut session, buf, &bump, v2_sp.w2_ovf_idx)?);
            let exp_meta = bytes_to_i32s(&download(&mut session, buf, &bump, v2_sp.exp_meta)?);
            let ckpt_digest = block_checkpoint_digest(&ckpt_idx_digest, blk_idx, &v2_plan, &exp_meta, &ovf_idx);
            if let Some((dump_snap, _)) = &replay_dump {
                if dump_snap.meta.checkpoint_digest != ckpt_digest
                    || dump_snap.meta.d_exp_live != v2_sp.d_exp_live
                {
                    return Err(format!(
                        "replay checkpoint/packer digest mismatch for blk={blk_idx:02}: dump(ckpt={}, d_exp_live={}) != loaded(ckpt={}, d_exp_live={})",
                        &dump_snap.meta.checkpoint_digest[..16],
                        dump_snap.meta.d_exp_live,
                        &ckpt_digest[..16],
                        v2_sp.d_exp_live,
                    ));
                }
            }

            let ref_data = ref_by_block.get(&blk_idx);
            let row_elems = (cfg.dim as usize) * (cfg.num_streams as usize);
            let row_bytes = row_elems * 2;
            let s_bi_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_mx_all = bump.alloc(u64::from(max_t) * u64::from(cfg.dim) * 2)?;
            let s_pm_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_out_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let sc_max = WideMoeScratchLayout::max_bytes_for_v2_slot_h(
                &cfg,
                max_t,
                false,
                v2_sp.d_exp_live,
                cli.slot_h,
            )?;
            let s_sc = bump.alloc(sc_max)?;

            let mixer_wr = &blk.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(cfg.num_streams) * 4)?;
            let s_mrl = bump.alloc(u64::from(cfg.num_streams) * 4)?;
            if served_bundle.is_none() {
                upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
                upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;
            }

            let (avail_rows, has_prefill) = match (&served_bundle, ref_data) {
                (Some(b), _) => (b.header.valid_rows as usize, true),
                (None, Some(rd)) => (rd.pool_bi.len(), rd.has_prefill),
                (None, None) => return Err("internal: missing ref_data and served_bundle".into()),
            };
            println!(
                "[v2-route-census] blk={blk_idx:02} ckpt_layer={:?} d_exp={}->{} ovf_blks={} ovf_entries={} ref_rows={avail_rows} has_prefill={has_prefill} ckpt_sha={}",
                blk.ffn_ckpt_layer,
                cfg.expert_hidden_dim,
                v2_sp.d_exp_live,
                up.w2_ovf_blks,
                up.w2_ovf_entries,
                &ckpt_digest[..16],
            );

            for &t in &cli.rows {
                let s_len = u64::from(t) * row_bytes as u64;
                let s_bi = s_bi_all.subspan(0, s_len).map_err(|e| e.to_string())?;
                let s_pm = s_pm_all.subspan(0, s_len).map_err(|e| e.to_string())?;
                let s_out = s_out_all.subspan(0, s_len).map_err(|e| e.to_string())?;
                let (bi_sha, mx_sha, input_source, ref_rows_avail, served_out_words) = match &served_bundle {
                    Some(bundle) => {
                        upload(&mut session, buf, &bump, s_bi, &bundle.bi)?;
                        upload(&mut session, buf, &bump, s_pm, &bundle.pm)?;
                        let served_out = bundle.out.as_deref().map(bytes_to_u16s);
                        (
                            hex_encode(&bundle.header.bi_sha256),
                            hex_encode(&bundle.header.pm_sha256),
                            INPUT_SOURCE_SERVED_PREFILL_PM,
                            bundle.header.valid_rows,
                            served_out,
                        )
                    }
                    None => {
                        let rd = ref_data.ok_or("internal: missing ref_data")?;
                        let (bi_buf, mx_buf, src) =
                            build_tiled_inputs(rd, t, cfg.dim, cfg.num_streams);
                        let s_mx = s_mx_all.subspan(0, mx_buf.len() as u64).map_err(|e| e.to_string())?;
                        upload(&mut session, buf, &bump, s_bi, &bi_buf)?;
                        upload(&mut session, buf, &bump, s_mx, &mx_buf)?;
                        run_one_dag(&mut session, |b| {
                            let l = SessionLauncher { binder: b, kernels: &kernels };
                            let mut nodes = Vec::new();
                            let _ = emit_wres_write(
                                &l,
                                cfg.dim,
                                cfg.num_streams,
                                t,
                                cfg.max_forget,
                                s_bi,
                                s_mx,
                                s_mwl,
                                s_mrl,
                                s_pm,
                                &[],
                                &mut nodes,
                            )?;
                            Ok(nodes)
                        })?;
                        (
                            sha256_bytes_hex(&bi_buf),
                            sha256_bytes_hex(&mx_buf),
                            src,
                            rd.pool_bi.len() as u32,
                            None,
                        )
                    }
                };

                let opts = WideMoeOptions {
                    storage: BankStorage::SramBDoubleBuffer { sram_arena },
                    scales_normal: [true, true],
                };
                let sched = if t <= 8 {
                    WideMoeSchedule::for_writing(
                        &cfg,
                        s_sc,
                        routes_opt.as_mut(),
                        t,
                        opts,
                        WideMoeBackend::V2Fp8(v2_sp),
                    )?
                } else {
                    WideMoeSchedule::for_reading_with_caps_and_slot_h(
                        &cfg,
                        s_sc,
                        routes_opt.as_mut(),
                        pair_caps,
                        t,
                        opts,
                        WideMoeBackend::V2Fp8(v2_sp),
                        cli.slot_h,
                    )?
                };
                let (vp, _, _) = sched.v2.unwrap();
                if vp.paired {
                    return Err(
                        "v2-route-census does not support paired overlap schedules (unset GAUDIUM_NEMO_V2_OVERLAP)".into(),
                    );
                }
                let wants_compact_here =
                    cli.dispatch == RouteDispatchMode::Compact && t >= V2_COMPACT_MIN_ROWS;
                if wants_compact_here && !sched.has_v2_compact() {
                    return Err(format!(
                        "blk {blk_idx:02} T={t} slot_h={}: compact dispatch requested but schedule fell back to static (caps=[0x{:x},0x{:x}])",
                        cli.slot_h, pair_caps[0], pair_caps[1]
                    ));
                }

                // Clear the HBM scratch, route words and output. The SRAM banks are filled by the program.
                poison_v2_trial_state(&mut session, buf, &bump, routes_opt.as_ref(), &sched, s_out)?;

                let mut dags = Vec::with_capacity(sched.program_count());
                for pi in 0..sched.program_count() {
                    dags.push(sched.prepare_program(
                        &mut session, &kernels, pi, &cfg, &mw, s_bi, s_pm, s_out,
                    )?);
                }
                // Run once, download output AND routing tables BEFORE timing repeats.
                let run_res = (|| -> Result<(Vec<u16>, V2RouteSnapshot, f64), String> {
                    let refs: Vec<&PreparedDag> = dags.iter().collect();
                    session
                        .run_sequence_streamed(&refs)
                        .map_err(|e| format!("blk {blk_idx:02} T={t} run: {e}"))?;
                    let out = bytes_to_u16s(&download(&mut session, buf, &bump, s_out)?);
                    let out_sha = sha256_u16_hex(&out);
                    let compact_layout = sched.v2_compact_route_info().map(|(_, _, _, cw, c1, c2)| {
                        RouteCompactLayout { c_waves: cw, w1_cols: c1, w2_cols: c2 }
                    });
                    let eff_dispatch = if compact_layout.is_some() {
                        RouteDispatchMode::Compact
                    } else {
                        RouteDispatchMode::Static
                    };
                    let meta = V2RouteMeta {
                        schema_version: ROUTE_CENSUS_SCHEMA_VERSION,
                        block_idx: blk_idx,
                        checkpoint_layer: blk.ffn_ckpt_layer,
                        rows: t,
                        valid_rows: replay_dump.as_ref().map_or_else(|| cli.valid_rows.unwrap_or(t), |(dump, _)| dump.meta.valid_rows),
                        num_experts: cfg.num_experts,
                        top_k: cfg.top_k,
                        slot_rows: vp.slot_rows,
                        n_slots: vp.n_slots,
                        w_exp: vp.w_exp,
                        d_lat: vp.d_lat,
                        d_exp_orig: vp.d_exp_orig,
                        d_exp_live: vp.d_exp_live,
                        dispatch_mode: eff_dispatch,
                        route_source: RouteSource::Routed,
                        compact: compact_layout,
                        input_source: input_source.to_string(),
                        ref_rows_available: ref_rows_avail,
                        checkpoint_digest: ckpt_digest.clone(),
                        input_bi_sha256: bi_sha.clone(),
                        input_mx_sha256: mx_sha.clone(),
                        output_sha256: out_sha,
                        experiment: cli.experiment.clone(),
                        build: env!("CARGO_PKG_VERSION").to_string(),
                    };
                    let snap = download_v2_snapshot(
                        &mut session,
                        buf,
                        &bump,
                        routes_opt.as_ref(),
                        &sched,
                        exp_meta.clone(),
                        meta,
                    )?;
                    let (sh, lg) = if t <= 8 { (4, 20) } else { (1, 3) };
                    let us = time_streamed_seq_delta_us(&mut session, &refs, sh, lg)?;
                    Ok((out, snap, us))
                })();
                let mut rel_err = Ok(());
                for d_sub in dags {
                    if let Err(e) = session.release(d_sub) {
                        rel_err = Err(format!("release dag: {e}"));
                    }
                }
                let (out_routed, snap, stream_us) = run_res?;
                rel_err?;

                let nonfinite = out_routed.iter().filter(|&&b| !bf16_to_f32(b).is_finite()).count();
                if nonfinite != 0 {
                    return Err(format!("blk {blk_idx:02} T={t}: {nonfinite} non-finite output elements"));
                }
                let ref_status = match (&served_out_words, ref_data) {
                    (Some(want_u16), _) => {
                        let (diffs, first_diff) = first_u16_diff(&out_routed, want_u16);
                        if diffs == 0 {
                            "served_exact".to_string()
                        } else {
                            format!("served_diff(diffs={diffs},first={first_diff:?})")
                        }
                    }
                    (None, Some(rd)) => check_ref_output(
                        &format!("blk={blk_idx:02} T={t}"),
                        &out_routed,
                        t,
                        row_elems,
                        rd,
                    )?,
                    (None, None) => "unavailable".into(),
                };
                let census = validate_v2_route_snapshot(&snap, Some(&ovf_idx))
                    .map_err(|e| format!("blk {blk_idx:02} T={t} route validation FAILED: {e}"))?;
                let top_ovf = census
                    .correction_hits
                    .as_ref()
                    .and_then(|c| c.top_experts.first())
                    .map_or_else(
                        || "none".into(),
                        |e| format!("e{}:cnt={}evals={}", e.expert_id, e.useful_count, e.total_entry_evals),
                    );
                println!(
                    "  [PASS] blk={blk_idx:02} T={t:<4} H={:<2} disp={:<7} src={} D={:<3} max={:<4}(e{:<3}) S={}/{}/{} dup_pairs={} ovf_hits={} ovf_evals={} top_ovf={} ref_out={ref_status} stream_us={stream_us:.1} out_sha={}",
                    vp.slot_rows,
                    snap.meta.dispatch_mode.as_str(),
                    input_source,
                    census.distinct_experts_useful,
                    census.max_expert_count_useful,
                    census.max_expert_id_useful,
                    census.occupied_slots_actual,
                    census.occupied_slots_h32_useful,
                    census.occupied_slots_h64_useful,
                    census.same_wave_dup_pairs,
                    census.correction_hits.as_ref().map_or(0, |c| c.total_group_hits),
                    census.correction_hits.as_ref().map_or(0, |c| c.total_entry_evals),
                    top_ovf,
                    &snap.meta.output_sha256[..16],
                );
                if let Some(f) = census_file.as_mut() {
                    writeln!(f, "{}", census.to_json_line())
                        .map_err(|e| format!("write census.jsonl: {e}"))?;
                }
                if cli.mode == RouteCaptureMode::Full {
                    if let Some(dir) = &cli.out_dir {
                        let p = dir.join(format!(
                            "route_blk{blk_idx:02}_t{t:04}_h{}_{}.json",
                            vp.slot_rows,
                            snap.meta.dispatch_mode.as_str()
                        ));
                        write_dump_file_new(&p, &snap)?;
                    }
                }

                if let Some((dump_snap, dump_census)) = &replay_dump {
                    let forced_rw = dump_snap.rw_in.as_deref().unwrap();
                    let ids_match = snap.ids == dump_snap.ids;
                    let rw_in_match = f32_bits_equal(snap.rw_in.as_deref(), Some(forced_rw));
                    let routes_match = ids_match && rw_in_match;

                    // Poison ALL writable scratch, compact route words, and output BEFORE forced replay.
                    poison_v2_trial_state(&mut session, buf, &bump, routes_opt.as_ref(), &sched, s_out)?;
                    let (_, sc, _) = sched.v2.unwrap();
                    let bind = |sl: SpanSlice| sl.bind(sched.scratch);
                    upload(&mut session, buf, &bump, bind(sc.ids)?, &i32s_to_bytes(&dump_snap.ids))?;
                    upload(&mut session, buf, &bump, bind(sc.rw_in)?, &f32s_to_bytes(forced_rw))?;

                    let mut fdags = Vec::with_capacity(sched.program_count());
                    for pi in 0..sched.program_count() {
                        fdags.push(sched.prepare_forced_v2_program(
                            &mut session, &kernels, pi, &cfg, &mw, s_bi, s_pm, s_out,
                        )?);
                    }
                    let frep = (|| -> Result<(Vec<u16>, V2RouteSnapshot, f64), String> {
                        let refs: Vec<&PreparedDag> = fdags.iter().collect();
                        session
                            .run_sequence_streamed(&refs)
                            .map_err(|e| format!("forced replay run: {e}"))?;
                        let out = bytes_to_u16s(&download(&mut session, buf, &bump, s_out)?);
                        let out_sha = sha256_u16_hex(&out);
                        let forced_meta = V2RouteMeta {
                            route_source: RouteSource::Forced,
                            output_sha256: out_sha,
                            ..snap.meta.clone()
                        };
                        let fsnap = download_v2_snapshot(
                            &mut session,
                            buf,
                            &bump,
                            routes_opt.as_ref(),
                            &sched,
                            exp_meta.clone(),
                            forced_meta,
                        )?;
                        let (sh, lg) = if t <= 8 { (4, 20) } else { (1, 3) };
                        let us = time_streamed_seq_delta_us(&mut session, &refs, sh, lg)?;
                        Ok((out, fsnap, us))
                    })();
                    let mut frel_err = Ok(());
                    for d_sub in fdags {
                        if let Err(e) = session.release(d_sub) {
                            frel_err = Err(format!("release forced dag: {e}"));
                        }
                    }
                    let (out_forced, forced_snap, forced_us) = frep?;
                    frel_err?;

                    let forced_census = validate_v2_route_snapshot(&forced_snap, Some(&ovf_idx))
                        .map_err(|e| format!("forced replay validation FAILED: {e}"))?;
                    if forced_snap.ids != dump_snap.ids
                        || forced_snap.slot_meta != dump_snap.slot_meta
                        || forced_snap.slot_map != dump_snap.slot_map
                        || !f32_bits_equal(forced_snap.rw_sorted.as_deref(), dump_snap.rw_sorted.as_deref())
                        || (dump_snap.meta.dispatch_mode == forced_snap.meta.dispatch_mode
                            && forced_snap.route_words != dump_snap.route_words)
                    {
                        return Err("forced replay planner output differs from replay dump".into());
                    }
                    for s_idx in 0..forced_census.occupied_slots_actual as usize {
                        let used = (forced_snap.slot_meta[s_idx * 4 + 3] as u32) & 0x7f;
                        for j in 0..used as usize {
                            let rg = s_idx * (vp.slot_rows as usize) + j;
                            if forced_snap.row_map[rg] != dump_snap.row_map[rg] {
                                return Err(format!(
                                    "forced replay row_map[rg={rg}] differs from replay dump"
                                ));
                            }
                        }
                    }

                    let (diffs, first_diff) = first_u16_diff(&out_routed, &out_forced);
                    let dump_out_match = forced_snap.meta.output_sha256 == dump_snap.meta.output_sha256;
                    let served_check = served_out_words.as_deref().map(|want_u16| {
                        let (sd, sf) = first_u16_diff(&out_forced, want_u16);
                        let (rd, _) = first_u16_diff(&out_routed, want_u16);
                        (sd, sf, rd)
                    });
                    let served_out_match = served_check.map(|(sd, _, rd)| sd == 0 && rd == 0);
                    let stats = compare_bf16_vs_f32(
                        &out_forced,
                        &out_routed.iter().map(|&x| bf16_to_f32(x)).collect::<Vec<_>>(),
                    )?;
                    let served_ok = served_out_match.unwrap_or(true);
                    let (status, verified) = if !routes_match {
                        ("different_routes", false)
                    } else if diffs == 0 && dump_out_match && served_ok {
                        ("exact", true)
                    } else {
                        ("mismatch", false)
                    };
                    let mut rec = String::with_capacity(1152);
                    let _ = write!(
                        &mut rec,
                        "{{\"record_type\":\"replay\",\"status\":\"{status}\",\"verified\":{verified},\"block_idx\":{blk_idx},\"rows\":{t},\"slot_rows\":{},\"dispatch_mode\":\"{}\",\"routes_match\":{routes_match},\"ids_match\":{ids_match},\"rw_in_match\":{rw_in_match},\"dump_out_match\":{dump_out_match},\"served_out_match\":{},\"served_diffs\":{},\"diffs\":{diffs},\"first_diff\":{},\"max_abs\":{:.6},\"rel_l2\":{:.6},\"cos\":{:.6},\"forced_us\":{forced_us:.3},\"dump_plan_digest\":\"{}\",\"dump_out_sha256\":\"{}\",\"routed_out_sha256\":\"{}\",\"forced_out_sha256\":\"{}\"}}",
                        vp.slot_rows,
                        snap.meta.dispatch_mode.as_str(),
                        served_out_match.map_or("null".into(), |b| b.to_string()),
                        served_check.map_or("null".into(), |(sd, _, _)| sd.to_string()),
                        first_diff.map_or("null".into(), |i| i.to_string()),
                        stats.max_abs,
                        stats.rel_l2,
                        stats.cos,
                        dump_census.plan_digest,
                        dump_snap.meta.output_sha256,
                        snap.meta.output_sha256,
                        forced_snap.meta.output_sha256,
                    );
                    println!(
                        "  [REPLAY] blk={blk_idx:02} T={t:<4} status={status} verified={verified} routes_match={routes_match} dump_out_match={dump_out_match} served_out_match={served_out_match:?} diffs={diffs} first_diff={first_diff:?} max_abs={:.6} rel_l2={:.6} cos={:.6} forced_us={forced_us:.1} routed_sha={} forced_sha={}",
                        stats.max_abs,
                        stats.rel_l2,
                        stats.cos,
                        &snap.meta.output_sha256[..16],
                        &forced_snap.meta.output_sha256[..16],
                    );
                    if let Some(f) = census_file.as_mut() {
                        writeln!(f, "{}", forced_census.to_json_line())
                            .map_err(|e| format!("write census.jsonl: {e}"))?;
                        writeln!(f, "{rec}").map_err(|e| format!("write replay record: {e}"))?;
                    }
                    if !routes_match {
                        return Err(format!("forced replay cannot verify different routes at block {blk_idx} T={t}"));
                    }
                    if !verified {
                        return Err(format!(
                            "forced replay MISMATCH on matching routes: blk={blk_idx:02} T={t} diffs={diffs} first_diff={first_diff:?} dump_out_match={dump_out_match} served_out_match={served_out_match:?} routed_sha={} forced_sha={} dump_sha={}",
                            snap.meta.output_sha256,
                            forced_snap.meta.output_sha256,
                            dump_snap.meta.output_sha256,
                        ));
                    }
                }
            }
        }
        Ok(())
    })();

    live_rep.set_phase("closing", "draining and closing v2-route-census session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}
