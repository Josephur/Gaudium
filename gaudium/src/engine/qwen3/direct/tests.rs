//! Tests of the layouts, programs and bindings of the Qwen3 family.

use super::*;
use crate::engine::{EngineConfig, GenParams, GenReport};
use g2cf_exec::arena::{Arena, CACHE_LINE};

pub(super) fn model(fp8: bool) -> (ModelSpec, DSpineCfg) {
    use spec::dspine::tests::{target_27b, CFG_27B};
    let mut s = target_27b();
    s.fp8_weights = fp8;
    let mut d = DSpineCfg::from_json(CFG_27B).unwrap();
    d.fp8 = fp8;
    d.fp8_head = fp8;
    d.nvd = if fp8 { s.vocab } else { 0 };
    d.plan_context(KV_CHUNK, 16, true);
    d.check_target(&s).unwrap();
    (s, d)
}

/// The 8B model of the family and its drafter, in BF16 at one page.
pub(super) fn model_8b() -> (ModelSpec, DSpineCfg) {
    model_8b_in(false)
}

pub(super) fn model_8b_in(fp8: bool) -> (ModelSpec, DSpineCfg) {
    use spec::dspine::tests::{target_8b, CFG_8B};
    let s = ModelSpec { fp8_weights: fp8, ..target_8b() };
    let mut d = DSpineCfg::from_json(CFG_8B).unwrap();
    (d.fp8, d.fp8_head, d.nvd) = (fp8, fp8, if fp8 { s.vocab } else { 0 });
    plan_context(&mut d, KV_CHUNK).unwrap();
    d.check_target(&s).unwrap();
    (s, d)
}

/// The 8B model in each form its loads take: BF16, FP8, and FP8 with a BF16 drafter and the
/// feed-forward blocks of some layers, the first and the last among them, in BF16.
pub(super) fn forms_8b() -> [(&'static str, ModelSpec, DSpineCfg); 3] {
    let ((bf16, d16), (fp8, d8)) = (model_8b_in(false), model_8b_in(true));
    let mixed = ModelSpec { bf16_sites: [0, 6, 16, 35].map(|l| format!("L{l}_h2")).into(), ..fp8.clone() };
    [("BF16", bf16, d16.clone()), ("FP8", fp8, d8), ("mixed", mixed, d16)]
}

/// The mixture of the family: 2,048 channels, two K/V heads with eight of queries each, a recurrence
/// of 16 key and 32 value heads, 256 routed experts.
pub(super) fn model_35b(fp8: bool) -> ModelSpec {
    ModelSpec { fp8_weights: fp8, ..crate::engine::moe::tests::qwen36_moe_spec() }
}

/// A block drafter of `[layers, hidden, inter, mask]` over the target's layers `taps`, at a context
/// of `ctx` positions: two-sided attention over the last 2,048 positions.
fn dflash2([layers, hidden, inter, mask]: [u64; 4], taps: &str, target: &ModelSpec, ctx: u64) -> Drafter {
    let text = format!(
        r#"{{"num_hidden_layers": {layers}, "hidden_size": {hidden}, "intermediate_size": {inter}, "vocab_size": 248320,
        "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-06,
        "rope_parameters": {{"rope_theta": 10000000}}, "sliding_window": 2048, "use_sliding_window": true, "is_causal": false,
        "dflash_config": {{"block_size": 8, "mask_token_id": {mask}, "target_layer_ids": [{taps}],
        "conv_group_size": 16, "conv_kernel_size": 2, "selector_rank": 256, "selector_top_k": 16}}}}"#
    );
    let mut d = Drafter::DFlash2(spec::dflash2::DFlash2Cfg::from_json(&text).unwrap());
    d.plan(ctx).unwrap();
    d.check_target(target).unwrap();
    d
}

/// The mixture's: six layers over eight of the target's.
pub(super) fn dflash2_35b(ctx: u64) -> Drafter {
    dflash2([6, 2048, 6144, 248077], "1, 6, 11, 16, 22, 27, 32, 37", &model_35b(false), ctx)
}

/// The 27B's: five layers over five of the target's.
pub(super) fn dflash2_27b(ctx: u64) -> Drafter {
    dflash2([5, 5120, 17408, 248070], "5, 19, 33, 47, 61", &model(false).0, ctx)
}

/// `d` with FP8 weights.
fn in_fp8(d: Drafter) -> Drafter {
    match d {
        Drafter::DFlash2(d) => Drafter::DFlash2(spec::dflash2::DFlash2Cfg { fp8: true, ..d }),
        d => d,
    }
}

/// The programs and the layout of a load of the mixture, with its drafter or without one.
pub(super) fn load_35b(fp8: bool, ctx: u64, drafts: bool) -> Result<(Vec<(u32, GraphBuilder)>, layout::Layout)> {
    load_routed(model_35b(fp8), ctx, drafts)
}

/// The same of a model with the mixture's sizes.
pub(super) fn load_routed(s: ModelSpec, ctx: u64, drafts: bool) -> Result<(Vec<(u32, GraphBuilder)>, layout::Layout)> {
    let program = program_context(ctx);
    if drafts {
        let gs = drafter_graphs(&s, &dflash2_35b(ctx), program);
        let l = layout::Layout::plan_ctx(&gs, true, ctx, false)?;
        return Ok((gs, l));
    }
    let gs = seed_graphs(&s, program);
    let l = layout::Layout::plan_seed_ctx(&gs, true, ctx, false)?;
    Ok((gs, l))
}

#[test]
fn resident_prefix_is_an_optional_terminal_allocation() -> Result<()> {
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let command_plan = commands::Profile {
            fp8,
            prefix: true,
            images: true,
            kv8: false,
            tall: true,
            encoder: None,
            park: 0,
            lanes: None,
            wide: 0,
            drafter: 0,
            counted: None,
            steer: false,
            observatory: 0,
        }
        .choices()
        .unwrap()
        .last()
        .unwrap()
        .plan;
        let uncached = layout::Layout::plan(&gs, false)?;
        let mut l = layout::Layout::plan(&gs, true)?;
        let saved = &l.fields[reuse::BACKUP];
        assert_eq!(saved.offset.next_multiple_of(4096), uncached.bytes);
        assert_eq!(saved.bytes, reuse::size(&l)?);
        assert_eq!(l.bytes, (saved.offset + saved.bytes).next_multiple_of(4096));
        for (name, f) in &uncached.fields {
            let same = &l.fields[name];
            assert_eq!((f.offset, f.bytes), (same.offset, same.bytes));
            assert!(same.offset + same.bytes <= saved.offset);
        }
        let (_, expected) = runtime::memory(&l, 0, command_plan)?;
        let report = engine::report(&l, 0, expected, command_plan)?;
        assert_eq!(report.part_bytes("resident prefix"), saved.bytes);
        assert_eq!(report.totals(), expected);
        assert_eq!(clear::reset_end(&l, l.bytes)?, saved.offset);
        assert_eq!(clear::reset_end(&uncached, uncached.bytes)?, uncached.bytes);
        assert!(clear::reset_end(&l, uncached.bytes).is_err());
        l.fields.get_mut(reuse::BACKUP).unwrap().bytes -= CACHE_LINE;
        assert!(clear::reset_end(&l, l.bytes).is_err());
    }
    Ok(())
}

// FP8 weights keep the values in FP8, and FP8 K/V the keys too, with one scale table per attention
// layer. FP8 K/V is a format of the long layouts.
#[test]
fn fp8_kv_halves_the_caches_of_a_long_layout() -> Result<()> {
    for fp8 in [false, true] {
        let (s, mut d) = model(fp8);
        plan_context(&mut d, 131_072)?;
        let gs = graphs_at(&s, &d, program_context(131_072));
        let of = |kv8| layout::Layout::plan_ctx(&gs, true, 131_072, kv8);
        let (bf, k8) = (of(false)?, of(true)?);
        let key_and_value = if fp8 { 2048 + 1024 } else { 2048 + 2048 };
        assert_eq!((bf.pinned_kv, k8.pinned_kv), (131_072 * key_and_value * 16, 131_072 * 2048 * 16));
        let tables = |l: &layout::Layout| l.constants.keys().filter(|n| n.ends_with("_kv8")).count();
        assert_eq!((tables(&bf), tables(&k8)), (0, 16));
        assert!(k8.bytes < bf.bytes - (bf.pinned_kv - k8.pinned_kv) + (1 << 20));
    }
    let (s, d) = model(true);
    let e = layout::Layout::plan_ctx(&graphs(&s, &d), true, KV_CHUNK, true).err().unwrap().to_string();
    assert!(e.contains("from 8192 positions"), "{e}");
    Ok(())
}

#[test]
fn slab_owns_all_views_in_both_precisions() {
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let command_plan = commands::Profile {
            fp8,
            prefix: true,
            images: true,
            kv8: false,
            tall: true,
            encoder: None,
            park: 0,
            lanes: None,
            wide: 0,
            drafter: 0,
            counted: None,
            steer: false,
            observatory: 0,
        }
        .choices()
        .unwrap()
        .last()
        .unwrap()
        .plan;
        let mut l = layout::Layout::build(&gs).unwrap();
        l.check_overlay();
        let mut fields: Vec<_> = l.fields.iter().collect();
        fields.sort_by_key(|(_, f)| f.offset);
        let mut end = 0;
        for (name, field) in fields {
            assert!(
                field.bytes > 0 && field.offset >= end && field.offset.is_multiple_of(CACHE_LINE),
                "{name}"
            );
            end = field.offset + field.bytes;
            assert_eq!(
                l.constants.contains_key(name),
                end <= l.weight_bytes,
                "{name}"
            );
        }
        assert!(end <= l.bytes);
        let (base, ledger) = runtime::memory(&l, 0, command_plan).unwrap();
        let (nic, more) = runtime::memory(&l, 1_918_976, command_plan).unwrap();
        assert_eq!(&ledger[..4], &more[..4]);
        assert_eq!(base.hbm_bytes, l.bytes);
        assert_eq!(
            nic.hbm_bytes,
            (l.bytes + 1_918_976).next_multiple_of(4096)
        );
        assert_eq!(more[4] - ledger[4], nic.hbm_bytes - base.hbm_bytes);
        for (extra, expected) in [(0, ledger), (1_918_976, more)] {
            let parts = engine::report(&l, extra, expected, command_plan).unwrap();
            assert!(parts.unclassified().is_empty());
            assert_eq!(parts.totals(), expected);
            assert_eq!(parts.part_bytes("NIC readouts"), extra);
            assert!(parts.part_bytes("drafter weights") > 0);
            assert!(parts.part_bytes("target KV") > 0);
            // the drafter's own layers are the drafter's, weights and K/V
            let own = |kv: bool| l.fields.iter().filter(|(n, f)| n.starts_with("D0_") && f.offset < l.state_end && (f.offset >= l.weight_bytes) == kv).map(|(_, f)| f.bytes).sum::<u64>();
            assert!(own(false) > 0 && parts.part_bytes("drafter weights") > 5 * own(false));
            assert!(own(true) > 0 && parts.part_bytes("drafter KV") >= 5 * own(true));
            for category in 0..expected.len() {
                let mut wrong = expected;
                wrong[category] += 1;
                assert!(engine::report(&l, extra, wrong, command_plan).is_err());
            }
        }
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)
            .unwrap()
            .backing();
        let planes = nic::observer_planes(&l, slab).unwrap();
        assert_eq!(planes.len(), 64);
        for (i, plane) in planes.iter().enumerate() {
            assert_eq!(plane.bytes(), 16 * 10240);
            assert!(planes[..i].iter().all(|p| !p.overlaps(*plane)));
        }
        let original = l.fields["L1_out"].clone();
        for bad in [10240, 15 * 10240, 17 * 10240, 256 * 10240 - 128] {
            l.fields.get_mut("L1_out").unwrap().bytes = bad;
            assert!(nic::observer_planes(&l, slab).is_err());
        }
        l.fields.insert("L1_out".to_owned(), original);
        // Only completed decode rows are published. Prompt values can
        // occupy a pooled slot, and are tested separately below.
        for (t, g) in gs.iter().filter(|(t, _)| *t <= 16) {
            let mut seen = [false; 64];
            for node in g.node_io_views() {
                for tensor in &node.outputs {
                    for (i, p) in planes.iter().enumerate() {
                        if tensor.name == format!("L{i}_out") {
                            assert!(!seen[i]);
                            seen[i] = true;
                            assert_eq!(tensor.bytes, 10240 * u64::from(*t));
                            for odd in [false, true] {
                                assert_eq!(
                                    l.bind(slab, *t, odd).unwrap().tensor(tensor).unwrap(),
                                    p.subspan(0, tensor.bytes).unwrap()
                                );
                            }
                        }
                    }
                }
            }
            assert!(seen.iter().all(|x| *x));
        }
        l.split_k0 = true;
        for (t, g) in gs.iter().filter(|(t, _)| *t <= 16) {
            for odd in [false, true] {
                let view = l.bind(slab, *t, odd).unwrap();
                let shift = if *t == 1 && odd { 10240 } else { 0 };
                for node in g.node_io_views() {
                    for v in node.inputs.iter().chain(&node.outputs) {
                        if let Some(i) = v
                            .name
                            .strip_prefix('L')
                            .and_then(|n| n.strip_suffix("_out"))
                            .and_then(|n| n.parse::<usize>().ok())
                        {
                            assert_eq!(
                                view.tensor(v).unwrap(),
                                planes[i].subspan(shift, v.bytes).unwrap()
                            );
                        }
                    }
                }
            }
        }
        assert!(l.bind(slab, 2, false).is_err());
        assert!(l
            .bind(slab.subspan(0, l.bytes - 128).unwrap(), 8, true)
            .is_err());
        for (t, g) in &gs {
            for odd in [false, true] {
                let views = l.bind(slab, *t, odd).unwrap();
                for node in g.node_io_views() {
                    for tensor in node.inputs.iter().chain(&node.outputs) {
                        let addr = views.tensor(tensor).unwrap();
                        assert!(
                            addr.address() >= slab.address()
                                && addr.address() + addr.bytes() <= slab.address() + slab.bytes()
                        );
                    }
                }
            }
        }
        assert!(runtime::memory(&l, u64::MAX, command_plan).is_err());
        l.state_end = l.bytes + 1;
        assert!(runtime::memory(&l, 0, command_plan).is_err());
    }
}

#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn authenticated_lowering_for_both_precisions_and_image_handoffs() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let mut l = layout::Layout::build(&gs)?;
        l.split_k0 = true;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let mut lib = step::Library::new();
        for t in [1, 8, 16] {
            let g = super::sampler::graph(t, l.geom.vocab);
            let v = l.bind(slab, t, false)?;
            let banks = step::lower(&g, v, &mut lib, dir.as_ref(), false)?;
            assert_eq!(banks.len(), 1);
            assert_eq!(banks[0].len(), 20);
            assert_eq!(banks[0].tiles(), 0);
        }
        use commands::Attention::{Early, Full, K1, K2, K3};
        for (t, g) in gs {
            if t <= 16 {
                for attention in [Early, K1, K2, K3] {
                    for odd in [false, true] {
                        let mut v = l.bind(slab, t, odd)?;
                        v.attention = attention;
                        let parts =
                            lib.alternative(|l| step::lower(&g, v, l, dir.as_ref(), true))?;
                        assert!(!parts.is_empty());
                        assert!(parts.iter().all(|p| p.identical(p)));
                    }
                }
            }
            if t == 256 {
                for attention in [Full, Early, K2] {
                    let mut v = l.bind(slab, 256, false)?;
                    v.attention = attention;
                    let stages = step::stagger::paired(&g, v, &mut lib, dir.as_ref())?;
                    assert_eq!(stages.len(), step::stagger::stages(&l));
                    assert_eq!(
                        stages.iter().filter(|s| s.has_attention()).count(),
                        2 * l.geom.attention.len()
                    );
                }
            }
            for odd in [false, true] {
                let views = l.bind(slab, t, odd)?;
                // (a narrower step is one launch of a layer: `step::order` counts it)
                if t >= 128 {
                    // the calls of one recurrence, and its products
                    let calls = [4 * t as usize / 64 + 4, 2 * t as usize / 64 + 2];
                    for attention in [Full, Early] {
                        let parts = step::lower(&g, super::layout::Views { attention, ..views }, &mut lib, dir.as_ref(), false)?;
                        assert_eq!(parts.iter().map(|p| p.recurrences()).fold([0; 2], |a, b| [a[0] + b[0], a[1] + b[1]]), calls.map(|n| 48 * n), "T{t}");
                    }
                }
                let text = step::lower(&g, views, &mut lib, dir.as_ref(), false)?;
                if matches!(t, 8 | 16) {
                    let mut narrow = views;
                    narrow.shortlist = true;
                    let small = step::lower(&g, narrow, &mut lib, dir.as_ref(), false)?;
                    let a = text.last().unwrap();
                    let b = small.last().unwrap();
                    assert!(a.is_readout() && b.is_readout());
                    assert_eq!(a.tiles(), b.tiles() + 6);
                }
                let vision = step::lower(&g, views, &mut lib, dir.as_ref(), true)?;
                assert_eq!(
                    text.len(),
                    2 + usize::from(t == 16)
                        + usize::from(t == 8 || t == 16)
                        + 15 * usize::from(t >= 64)
                );
                assert_eq!(vision.len(), text.len() + 1);
                assert_eq!(vision[0].len(), 1);
                assert_eq!(vision[0].tiles(), 0);
                assert_eq!(text[0].len(), 1 + vision[1].len());
                assert_eq!(text[0].tiles(), vision[1].tiles());
                if t > 1 {
                    assert_eq!(
                        (vision[2].len(), vision[2].tiles()),
                        (text[1].len(), text[1].tiles())
                    )
                }
            }
        }
    }
    Ok(())
}

#[test]
fn never_accept_after_first_disagreement() {
    for width in [8, 16] {
        let input: Vec<_> = (0..width as u32).collect();
        for keep in 1..=width {
            let mut votes: Vec<_> = (1..=width as u32).collect();
            votes[keep - 1] = 50;
            assert_eq!(runtime::accept(&input, &votes).unwrap(), keep);
        }
        assert!(runtime::accept(&input, &input[..width - 1]).is_err());
    }
    assert!(runtime::accept(&[0; 7], &[1; 7]).is_err());
}

#[test]
fn drained_successor_requires_the_exact_cursor_parity_and_width() {
    for rows in [1, 8, 16] {
        let allowed: &[u64] = if rows == 1 { &[] } else { &[7, 15] };
        let other: &[u64] = if rows == 16 { &[7] } else { &[15] };
        let end = 4096 - rows;
        for odd in [false, true] {
            let block = || runtime::VerifiedBlock {
                pos: end,
                odd,
                inputs: vec![4; rows],
                votes: vec![5; rows],
            };
            assert_eq!(
                block().consume(end, odd, allowed, KV_CHUNK).unwrap(),
                (vec![4; rows], vec![5; rows])
            );
            assert!(block().consume(end, !odd, allowed, KV_CHUNK).is_err());
            assert!(block().consume(end - 1, odd, allowed, KV_CHUNK).is_err());
            assert!(block().consume(end, odd, other, KV_CHUNK).is_err());
            let mut short = block();
            short.inputs.pop();
            assert!(short.consume(end, odd, allowed, KV_CHUNK).is_err());
            let mut overflow = block();
            overflow.pos += 1;
            assert!(overflow.consume(end + 1, odd, allowed, KV_CHUNK).is_err());
        }
    }
}

#[test]
fn mixed_widths_reserve_the_last_rejected_suffix() {
    let mut p = GenParams {
        max_new: 16,
        ..Default::default()
    };
    let run = |p: &GenParams, n| request_widths(KV_CHUNK, &[15, 7], n, p);
    // The server's sequence budget reserves 128 rows already. Every
    // admitted full-length reply can still verify the widest draft.
    let limit = crate::core::budget::advertised_served_ctx(4096) as usize;
    assert_eq!(run(&p, limit - 16).unwrap(), (vec![15, 7], 16));
    assert_eq!(run(&p, limit - 1).unwrap(), (vec![15, 7], 1));
    assert!(run(&p, limit).is_err());
    assert!(run(&p, 0).is_err());
    assert_eq!(
        request_widths(KV_CHUNK, &[129, 7], limit - 1, &p).unwrap(),
        (vec![7], 1)
    );
    assert!(request_widths(KV_CHUNK, &[129], limit - 1, &p).is_err());
    p.spec_k = Some(0);
    assert_eq!(run(&p, limit - 1).unwrap(), (vec![], 1));
    p.spec_k = Some(15);
    assert_eq!(run(&p, limit - 1).unwrap(), (vec![15], 1));
    p.force_draft_k = Some(7);
    assert!(run(&p, limit - 16).is_err());
    p.spec_k = Some(7);
    assert_eq!(run(&p, limit - 16).unwrap().0, [7]);
    p.non_speculative = true;
    assert!(run(&p, limit - 16).is_err());
}

#[test]
fn host_choice_uses_committed_index_and_the_original_target_row() {
    let params = GenParams {
        force_tokens: Some(vec![3, 2]),
        ..Default::default()
    };
    let mut reader = Readout::new(&params, 10, 4);
    assert!(reader.needs_logits());
    let mut report = GenReport::default();
    let mut row = [0, 0x3f80, 0x4000, 0x3f00];
    let a = reader.pick(&mut report, 0, 10, 2, &mut row).unwrap();
    let b = reader.pick(&mut report, 1, 11, 2, &mut row).unwrap();
    assert_eq!((a.token, b.token), (3, 2));
    assert_eq!(report.forks.len(), 1);
    let f = &report.forks[0];
    assert_eq!((f.pos, f.engine_token, f.forced_token), (0, 2, 3));
    assert_eq!((f.engine_logit, f.forced_logit), (2., 0.5));
}

#[test]
fn prompt_width_covers_only_last_partial_tile() {
    for rem in 1..=4096 {
        let w = runtime::prompt_width(rem);
        assert!([64, 128, 256].contains(&w));
        if rem <= 256 {
            assert!(rem <= w && (w == 64 || w / 2 < rem));
        } else {
            assert_eq!(w, 256);
        }
    }
}

#[test]
fn shortlist_is_request_local_and_only_tracks_recent_ordinary_tokens() {
    use runtime::use_shortlist;
    assert!(use_shortlist(&[DRAFT_PREFIX - 1, 248_044], &[248_077], 248_044));
    assert!(!use_shortlist(&[DRAFT_PREFIX], &[], 248_044));
    assert!(!use_shortlist(&[], &[248_043], 248_044));
    let mut prompt = vec![DRAFT_PREFIX];
    prompt.extend([3; 95]);
    assert!(!use_shortlist(&prompt, &[], 248_044));
    prompt.push(3);
    assert!(use_shortlist(&prompt, &[], 248_044));
    let mut reply = vec![DRAFT_PREFIX as i32];
    reply.extend([4; 31]);
    assert!(!use_shortlist(&prompt, &reply, 248_044));
    reply.push(4);
    assert!(use_shortlist(&prompt, &reply, 248_044));
}

#[test]
fn overlapping_tiles_are_disjoint_and_use_successive_state() -> Result<()> {
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let l = layout::Layout::plan(&gs, true)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let g = &gs.iter().find(|(n, _)| *n == 256).unwrap().1;
        let mut early = l.bind(slab, 256, false)?;
        early.pair = true;
        let mut late = l.bind(slab, 256, true)?;
        late.pair = true;
        let mut ops = vec![vec![]; 32];
        let mut external = std::collections::BTreeSet::new();
        for node in g.node_io_views() {
            if node.name == "ctx_concat" {
                break;
            }
            let Some(layer) = layout::layer(node.name) else {
                assert_eq!(node.name, "embed");
                continue;
            };
            let group = layer / (layout::SECTION_LAYERS / 2);
            for (write, v) in node
                .inputs
                .iter()
                .map(|v| (false, v))
                .chain(node.outputs.iter().map(|v| (true, v)))
            {
                let x = early.tensor(v)?;
                let y = late.tensor(v)?;
                if x == y && write {
                    assert!(
                        // (only a tile that ends in padding leaves the rows of its last chunk, and
                        // the first of two never does)
                        l.pooled(v.name).is_some() || layout::kv(v.name) || v.name.ends_with("_gk") || v.name.ends_with("_gd"),
                        "reused {}",
                        v.name
                    );
                }
                assert!(x.address() >= slab.address() && y.address() >= slab.address());
                if x.address() < slab.address() + l.weight_bytes {
                    assert_eq!(x, y);
                    assert!(!write);
                }
                if write && v.name.ends_with("_gs_out") {
                    assert_eq!(x, late.part(&v.name.replace("_gs_out", "_gs_in"), v.bytes)?);
                    assert_eq!(y, early.part(&v.name.replace("_gs_out", "_gs_in"), v.bytes)?);
                    external.insert(layer);
                }
                if write && v.name.ends_with("_cs_out") {
                    assert_eq!(x, late.part(&v.name.replace("_cs_out", "_cs_in"), v.bytes)?);
                    assert_eq!(
                        y,
                        early.part(&v.name.replace("_cs_out", "_cs_in"), v.bytes)?
                    );
                }
                ops[group].push((x, y, write, v.name.to_string()));
            }
        }
        assert_eq!(external.len(), 48);
        for pair in ops.windows(2) {
            for &(a, _, wa, ref na) in &pair[1] {
                for &(_, b, wb, ref nb) in &pair[0] {
                    assert!(!(wa || wb) || !a.overlaps(b), "{na} aliases {nb}");
                }
            }
        }
        let cleared = clear::reset_end(&l, l.bytes)? - l.weight_bytes;
        assert!(cleared <= 128 * (32 << 20));
        for n in ["x0", "cursor", "ids", "pf_rows", "h_final"] {
            assert!(!early.resolve(n)?.overlaps(late.resolve(n)?));
        }
        assert_eq!(early.resolve("sp_depth")?, late.resolve("sp_depth")?);
        assert!(l.fields["#late.h_final"].bytes >= 256 * 10240);
        assert!(l.fields["h_final"].bytes >= 256 * 10240);
        assert_eq!(l.fields["#late.h_final"].bytes, l.fields["h_final"].bytes);
    }
    Ok(())
}

#[test]
fn each_relay_has_one_owner_per_segment() -> Result<()> {
    use std::collections::BTreeMap;
    for fp8 in [true, false] {
        let (s, dc) = model(fp8);
        let gs = graphs(&s, &dc);
        let l = layout::Layout::plan(&gs, true)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        for (w, g) in gs.iter().filter(|(w, _)| *w >= 64) {
            for odd in [true, false] {
                let mut v = l.bind(slab, *w, odd)?;
                v.pair = true;
                let mut uses = BTreeMap::new();
                let mut names = std::collections::BTreeSet::new();
                for n in g.node_io_views() {
                    for t in n.inputs.iter().chain(&n.outputs) {
                        let Some(field) = l.pooled(t.name).filter(|s| s.starts_with("#relay."))
                        else {
                            continue;
                        };
                        let here = layout::layer(n.name).ok_or("use outside target")?;
                        let home = layout::layer(t.name).ok_or("invalid output")?;
                        assert!(here.abs_diff(home) <= 1);
                        let a = v.tensor(t)?;
                        let note = (field, here / layout::SECTION_LAYERS);
                        let owner = uses.entry(note).or_insert(t.name);
                        assert_eq!(*owner, t.name);
                        names.insert(t.name);
                        if odd {
                            let mut early = v;
                            early.odd = false;
                            assert!(!a.overlaps(early.tensor(t)?));
                        }
                    }
                }
                assert!(!names.is_empty());
            }
        }
    }
    Ok(())
}

#[test]
fn only_overlapping_full_width_text_prompts_pair() {
    use runtime::{pair_len, short_pair};
    assert!(short_pair(0));
    for pos in [1, 128, 256, 512, 3584, usize::MAX] {
        assert!(!short_pair(pos));
    }
    // A partial second tile still consumes a full 256-row descriptor.
    assert_eq!(pair_len(1, 510, false, false), Some(509));
    assert_eq!(pair_len(0, 384, false, false), None);
    assert_eq!(pair_len(0, 385, false, false), Some(385));
    assert_eq!(pair_len(0, 512, false, false), Some(512));
    assert_eq!(pair_len(0, 513, false, false), Some(512));
    assert_eq!(pair_len(50, 519, false, false), Some(469));
    assert_eq!(pair_len(50, 519, true, false), None);
    assert_eq!(pair_len(50, 519, false, true), None);
    assert_eq!(pair_len(3584, 4096, false, false), Some(512));
    assert_eq!(pair_len(3585, 4096, false, false), None);
    assert_eq!(pair_len(3584, 4097, false, false), None);
    assert_eq!(pair_len(100, 99, false, false), None);
    assert_eq!(pair_len(usize::MAX, usize::MAX, false, false), None);
}

// Every multiple of 4,096 positions up to 262,144 is served: above one page on the long programs,
// with K/V caches and workspace of the whole 16,384-row groups that cover the context,
// and no position at or past the context asked.
#[test]
fn any_page_multiple_runs_the_programs_of_its_size_limited_to_itself() -> Result<()> {
    for n in [KV_CHUNK + 1, KV_CHUNK - 1, LONG + 1, super::REACH + KV_CHUNK, 12_288 + 512, 0] {
        assert!(!supported_context(n), "{n}");
    }
    let (s, mut long) = model(false);
    plan_context(&mut long, LONG)?;
    let whole = layout::Layout::plan(&graphs(&s, &long), true)?;
    let mut p = GenParams::default();
    p.max_new = 1;
    for ctx in [KV_CHUNK, 8_192, 12_288, 32_768, 131_072, LONG - KV_CHUNK, LONG] {
        assert!(supported_context(ctx), "{ctx}");
        assert_eq!(program_context(ctx), if ctx == KV_CHUNK { KV_CHUNK } else { LONG });
        let (_, mut d) = model(false);
        plan_context(&mut d, ctx)?;
        // the drafter, the programs and their layout are those of the program context
        assert_eq!(d.ring, if ctx == KV_CHUNK { 0 } else { RING }, "{ctx}");
        let gs = graphs(&s, &d);
        let l = layout::Layout::plan_ctx(&gs, true, ctx, false)?;
        assert_eq!((l.context(), l.program(), l.long()), (ctx, program_context(ctx), ctx > KV_CHUNK));
        if ctx > KV_CHUNK {
            let rows = ctx.next_multiple_of(4 * KV_CHUNK);
            assert_eq!(l.kv_rows(), rows);
            // 16 attention layers, a key and a value cache each
            assert_eq!(l.pinned_kv, 32 * rows * 2048, "{ctx}");
            assert_eq!(l.fields["L63_kcache"].bytes, rows * 2048);
            // the layout shrinks by the K/V and workspace of the groups it leaves out, no more
            let saved = (whole.pinned_kv - l.pinned_kv) + (whole.fields["#attention"].bytes - l.fields["#attention"].bytes);
            assert!((whole.bytes - l.bytes).abs_diff(saved) < 4096, "{ctx}");
        }
        if ctx == LONG {
            let fields = |l: &layout::Layout| l.fields.iter().map(|(k, f)| (k.clone(), f.offset, f.bytes)).collect::<Vec<_>>();
            assert_eq!((l.bytes, l.pinned_kv, fields(&l)), (whole.bytes, whole.pinned_kv, fields(&whole)));
        }
        // admission stops at the context asked, with the same reply room as at 262,144
        let edge = crate::core::budget::advertised_served_ctx(ctx) as usize;
        assert!(request_widths(ctx, &[15, 7], edge - 1, &p).is_ok(), "{ctx}");
        assert!(request_widths(ctx, &[15, 7], edge, &p).is_err(), "{ctx}");
        // a layout serves no context it was not built for
        let other = if ctx == KV_CHUNK { 8_192 } else { KV_CHUNK };
        assert!(layout::Layout::plan_ctx(&gs, true, other, false).is_err(), "{ctx}");
        assert!(layout::Layout::plan_ctx(&gs, true, ctx + 1, false).is_err(), "{ctx}");
    }
    assert!(layout::Layout::plan_ctx(&graphs(&s, &long), true, LONG + KV_CHUNK, false).is_err());
    Ok(())
}

// Above the native positions the programs, their RoPE tables, the K/V caches and the paged
// attention are planned for the context itself, any whole number of pages: the memory plan says
// what it takes. Every whole page a signed 32-bit position addresses is served.
#[test]
fn a_context_past_the_native_positions_is_planned_for_itself() -> Result<()> {
    assert_eq!(super::REACH, 2_147_479_552);
    assert!(supported_context(super::REACH) && !supported_context(super::REACH + KV_CHUNK));
    for ctx in [LONG + KV_CHUNK, 524_288, 999_424] {
        assert!(supported_context(ctx) && whole_pages(ctx), "{ctx}");
        assert_eq!(program_context(ctx), ctx);
        for fp8 in [false, true] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, ctx)?;
            assert_eq!(d.ring, RING, "{ctx}");
            let gs = graphs_at(&s, &d, ctx);
            let l = layout::Layout::plan_ctx(&gs, true, ctx, false)?;
            assert_eq!((l.context(), l.program(), l.long()), (ctx, ctx, true));
            let rows = ctx.next_multiple_of(4 * KV_CHUNK);
            assert_eq!((l.kv_rows(), l.pinned_kv), (rows, 16 * rows * if fp8 { 3072 } else { 4096 }), "{ctx}");
            // both RoPE tables hold a row for every position the programs reach
            for t in ["rope_c", "rope_s"] {
                assert_eq!(l.fields[t].bytes, ctx * 128 * 4, "{ctx} {t}");
            }
            // and the drafter's 256 more
            for t in ["rope128_c", "rope128_s"] {
                assert_eq!(l.fields[t].bytes, (ctx + 256) * 128 * 4, "{ctx} {t}");
            }
            // a layout serves no context past its programs
            assert!(layout::Layout::plan_ctx(&gs, true, ctx + KV_CHUNK, false).is_err());
        }
    }
    Ok(())
}

#[test]
fn full_context_preserves_draft_window_and_prefix() -> Result<()> {
    assert!(!supported_context(LONG + 1));
    assert!(!supported_context(0));
    assert!(supported_context(KV_CHUNK));
    assert!(supported_context(LONG));
    for fp8 in [true, false] {
        let (s, mut d) = model(fp8);
        plan_context(&mut d, LONG)?;
        assert_eq!(d.ring, RING);
        let gs = graphs(&s, &d);
        let l = layout::Layout::plan(&gs, true)?;
        assert_eq!(l.pinned_kv, if fp8 { 12 << 30 } else { 16 << 30 });
        assert!(l.fields[reuse::BACKUP].bytes < 2 << 30);
        // three kept positions and the exact end at 1,584.5 MiB: the layout of a 262,144-position
        // load, 77.77 GiB (BF16, 1.6 of them for its 512-row tile) and 51.21 GiB (FP8)
        assert_eq!(l.fields[reuse::BACKUP].bytes, 1_661_478_912);
        assert_eq!(l.bytes, if fp8 { 54_989_119_488 } else { 83_507_720_192 });
        if !fp8 {
            let narrow: Vec<_> = graphs(&s, &d).into_iter().filter(|(t, _)| *t != 512).collect();
            assert_eq!(layout::Layout::plan(&narrow, true)?.bytes, 81_461_207_040);
        }
        assert_eq!((l.fields["L63_kcache"].bytes, l.fields["L63_vcache"].bytes), (512 << 20, if fp8 { 256 << 20 } else { 512 << 20 }));
        assert_eq!(l.fields["rope_c"].bytes, LONG * 128 * 4);
        assert_eq!(l.fields["D4_kcache"].bytes, RING * 2048);
        assert!(l.bytes < 91 << 30);
        let mut p = GenParams::default();
        p.max_new = 1;
        let edge = crate::core::budget::advertised_served_ctx(LONG) as usize;
        assert!(request_widths(LONG, &[15, 7], edge - 1, &p).is_ok());
        assert!(request_widths(LONG, &[15, 7], edge, &p).is_err());
        d.window = 4096;
        assert!(plan_context(&mut d, LONG).is_err());
    }
    Ok(())
}

/// The kernels of every program a load of `gs` prepares with the command set `choice`, lowered in the
/// runtime's order. `lanes`: several of them share it, whose steps take the place of its own.
pub(super) fn staged(gs: &[(u32, GraphBuilder)], l: &layout::Layout, [images, lanes]: [bool; 2], choice: commands::Choice, dir: &std::path::Path) -> Result<step::Library> {
    use commands::{Attention, Group};
    let (fp8, kv8, long) = (l.fp8, l.kv8(), l.long());
    let coverage = choice.coverage;
    let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
    let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
    let local = long
        .then(|| layout::Local::new(sram.persistent(layout::Local::bytes(fp8, l.half_attention()), 128)?, fp8, l.half_attention(), &l.geom))
        .transpose()?;
    let tall = l.tall();
    let scores = (tall && l.half_attention())
        .then(|| sram.persistent(step::pages::score_sram(l.geom.heads()), 128))
        .transpose()?;
    let mut lib = step::Library::new();
    for (w, g) in gs {
        let w = *w;
        if lanes && w <= 16 {
            continue;
        }
        if w == 256 && !kv8 {
            let mut v = l.bind(slab, w, false)?;
            step::stagger::paired(g, v, &mut lib, dir)?;
            v.attention = Attention::Early;
            step::stagger::paired(g, v, &mut lib, dir)?;
            if coverage.has(Group::Paired2K) {
                v.attention = Attention::K2;
                lib.alternative(|lib| step::stagger::paired(g, v, lib, dir))?;
            }
        }
        if w == 512 && l.paired() {
            let mut a = l.bind(slab, w, false)?;
            a.pair = true;
            a.local = local.map(|l| l.rows(w)).transpose()?;
            let b = layout::Views { odd: true, local: None, ..a };
            for v in [a, b] {
                lib.alternative(|lib| step::lower(g, v, lib, dir, images))?;
            }
            for v in [a, b].into_iter().filter(|_| l.half_attention()) {
                step::pages::glue(l, v, &mut lib, dir, scores)?;
            }
        }
        if matches!(w, 1 | 8 | 16) {
            step::lower(&sampler::graph(w, l.geom.vocab), l.bind(slab, w, false)?, &mut lib, dir, false)?;
        }
        for odd in [false, true] {
            for view in [Attention::Full, Attention::Early, Attention::K1, Attention::K2, Attention::K3] {
                let original = matches!(view, Attention::Full | Attention::Early);
                if ((w == 512 || kv8) && view != Attention::Full) || !(original || coverage.includes(w, view)) {
                    continue;
                }
                let mut v = l.bind(slab, w, odd)?;
                v.attention = view;
                if matches!(w, 256 | 512) && view == Attention::Full {
                    v.local = local.map(|l| l.rows(w)).transpose()?;
                }
                if original {
                    step::lower(g, v, &mut lib, dir, images)?;
                } else {
                    lib.alternative(|lib| step::lower(g, v, lib, dir, images))?;
                }
                if matches!(w, 8 | 16) && !l.seed && (kv8 || view == Attention::Early) {
                    v.shortlist = true;
                    step::lower(g, v, &mut lib, dir, images)?;
                }
            }
        }
    }
    if long {
        step::pages::Plan::new(l, slab, &mut lib, dir, scores, choice.forms)?;
    }
    if step::whole::applies(l) && !lanes {
        let steps: Vec<_> = gs.iter().filter(|(t, _)| *t <= 16).map(|(t, g)| (*t, g)).collect();
        let area = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?.backing().subspan(14 << 20, step::pages::score_sram(l.geom.heads()))?;
        step::whole::Steps::plan(&steps, l, slab, Some(area), &mut lib, dir, Default::default(), [])?;
    }
    Ok(lib)
}

/// Every program a load prepares, lowered in the runtime's order, must fit
/// the code windows its command plan bills. A missing window refuses the
/// whole load, so this covers both precisions, the long and the one-page
/// context, requests with and without images, and a load that steers a layer.
#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn every_staged_kernel_has_a_billed_window() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    let dir: &std::path::Path = dir.as_ref();
    let mut short = vec![];
    // (`wide`: with the 512-row tiles a long BF16 load may leave out)
    for (fp8, long, images, kv8, wide, dflash2, own8, steer) in (0..256).map(|m| (m & 1 == 0, m & 2 == 0, m & 4 == 0, m & 8 != 0, m & 16 == 0, m & 32 != 0, m & 64 != 0, m & 128 != 0)) {
        if (kv8 && !long) || (!wide && (fp8 || !long)) || dflash2 && !images || own8 && !dflash2 || steer && (dflash2 || !images) {
            continue;
        }
        let (s, mut d) = model(fp8);
        if long {
            plan_context(&mut d, LONG)?;
        }
        let ctx = context(&d);
        let block = if own8 { in_fp8(dflash2_27b(ctx)) } else { dflash2_27b(ctx) };
        let mut gs = if dflash2 { drafter_graphs(&s, &block, program_context(ctx)) } else { graphs(&s, &d) };
        let drafter = if dflash2 { commands::DFLASH2_WINDOWS } else { 0 };
        gs.retain(|(t, _)| wide || *t != 512);
        let l = layout::Layout::plan_ctx_steered(&gs, true, ctx, kv8, steer.then_some(20))?;
        assert_eq!(l.long(), long);
        let choice = *commands::Profile { fp8, kv8, tall: l.tall(), prefix: true, images, encoder: None, park: 0, lanes: None, wide: 0, drafter, counted: None, steer, observatory: 0 }.for_context(l.paged_groups())?.last().unwrap();
        let lib = staged(&gs, &l, [images, false], choice, dir)?;
        let windows = lib.window_kernels()?;
        let billed = choice.plan.footprint().kernel_windows;
        eprintln!("fp8={fp8} kv8={kv8} long={long} images={images} wide={wide} dflash2={dflash2} own8={own8} steer={steer}: {} of {billed} windows", windows.len());
        for w in &windows {
            eprintln!("  {}", w.join(" "));
        }
        if windows.len() > billed {
            short.push(format!("fp8={fp8} kv8={kv8} long={long} images={images} dflash2={dflash2} own8={own8} steer={steer}: {billed} billed for {windows:#?}"));
        }
    }
    assert!(short.is_empty(), "{}", short.join("\n"));
    Ok(())
}

// The paged attention of a context of any whole number of groups lowers for its own groups, and
// so does the fold of each paired 512-row tile: below 262,144 positions, at it, and past the 64
// pages of the compact statistics, where every page folds with the plain statistics and the made
// folds. Each program meets an authenticated text's contract.
#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn paged_attention_of_any_context_lowers() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    let dir: &std::path::Path = dir.as_ref();
    for ctx in [36_864, 131_072, LONG, LONG + 16 * KV_CHUNK, 999_424] {
        for (fp8, kv8) in [(true, false), (false, false), (true, true), (false, true)] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, ctx)?;
            let l = layout::Layout::plan_ctx(&graphs_at(&s, &d, program_context(ctx)), true, ctx, kv8)?;
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut lib = step::Library::new();
            let sram = Arena::sram(48 << 20)?.backing().subspan(14 << 20, step::pages::score_sram(l.geom.heads()))?;
            let sram = l.half_attention().then_some(sram);
            // every form, and the fewest this layout may have
            let all = commands::Forms::all(l.paged_groups());
            let few = commands::Profile { fp8, kv8, tall: l.tall(), prefix: false, images: false, encoder: None, park: 0, lanes: None, wide: 0, drafter: 0, counted: None, steer: false, observatory: 0 }
                .for_context(l.paged_groups())?[0]
                .forms;
            for forms in [all, few] {
                step::pages::Plan::new(&l, slab, &mut lib, dir, sram, forms)?;
            }
            if l.half_attention() && l.paired() {
                let mut a = l.bind(slab, 512, false)?;
                a.pair = true;
                for v in [a, layout::Views { odd: true, local: None, ..a }] {
                    step::pages::glue(&l, v, &mut lib, dir, sram)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn full_context_authenticated_lowering() -> Result<()> {
    full_context_lowering(false)
}

// The same long-context lowering for a DFusion seed's target-only programs.
#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn full_context_seed_lowering() -> Result<()> {
    full_context_lowering(true)
}

fn full_context_lowering(seed: bool) -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    for fp8 in [true, false] {
        let (s, mut d) = model(fp8);
        plan_context(&mut d, LONG)?;
        let (gs, mut l) = if seed {
            let gs = seed_graphs(&s, LONG);
            let l = layout::Layout::plan_seed(&gs, true)?;
            (gs, l)
        } else {
            let gs = graphs(&s, &d);
            let l = layout::Layout::plan(&gs, true)?;
            (gs, l)
        };
        l.split_k0 = true;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let mut lib = step::Library::new();
        // Score slots in SRAM after the prompt activations.
        let sram = Arena::sram(48 << 20)?
            .backing()
            .subspan(14 << 20, step::pages::score_sram(l.geom.heads()))?;
        let plan = step::pages::Plan::new(&l, slab, &mut lib, dir.as_ref(), l.half_attention().then_some(sram), commands::Forms::all(l.paged_groups()))?;
        // Every value product of a 512-row resident program reads a V cache in place.
        reads_every_page_of_every_head(&l, slab, &plan)?;
        for (t, g) in gs {
            if t == 256 {
                for attention in [
                    commands::Attention::Full,
                    commands::Attention::Early,
                    commands::Attention::K2,
                ] {
                    let mut v = l.bind(slab, t, false)?;
                    v.attention = attention;
                    let paired = step::stagger::paired(&g, v, &mut lib, dir.as_ref())?;
                    assert_eq!(paired.len(), step::stagger::stages(&l));
                }
            }
            for odd in [false, true] {
                let mut v = l.bind(slab, t, odd)?;
                if matches!(t,256|512) {
                    let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
                    v.local = Some(layout::Local::new(
                        memory.persistent(layout::Local::bytes(fp8, l.half_attention()), 128)?,
                        fp8,
                        l.half_attention(),
                        &l.geom,
                    )?.rows(t)?);
                }
                let parts = step::lower(&g, v, &mut lib, dir.as_ref(), true)?;
                assert!(!parts.is_empty());
                let drafter = parts
                    .iter()
                    .filter(|p| p.is_readout() || layout::drafter_field(p.name()))
                    .count();
                assert_eq!(drafter == 0, seed || t == 1, "T{t}");
            }
            // Two paired 512-row FP8 tiles with their attention glue, as the
            // runtime prepares them.
            if t == 512 && l.paired() {
                let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
                let mut a = l.bind(slab, t, false)?;
                a.pair = true;
                a.local = Some(
                    layout::Local::new(memory.persistent(layout::Local::bytes(fp8, l.half_attention()), 128)?, fp8, l.half_attention(), &l.geom)?
                        .rows(t)?,
                );
                let b = layout::Views {
                    odd: true,
                    local: None,
                    ..a
                };
                let mut tiles = vec![];
                for v in [a, b] {
                    let mut parts = step::lower(&g, v, &mut lib, dir.as_ref(), true)?;
                    let calls = parts.iter().map(|p| p.len()).sum::<usize>();
                    if !(l.half_attention() && step::pages::tall_glue()) {
                        // its attention is in programs of its own
                        tiles.push(parts);
                        continue;
                    }
                    let glue = step::pages::glue(&l, v, &mut lib, dir.as_ref(), Some(sram))?;
                    assert_eq!(glue.len(), 16);
                    step::tall::attach(&mut parts, glue)?;
                    // Page cursors, the staged diagonal page and fold per layer.
                    let cursors = usize::from(step::pages::device_cursors());
                    let diagonal = usize::from(step::pages::diagonal_pages());
                    let added = 16 * (1 + cursors + diagonal);
                    assert_eq!(parts.iter().map(|p| p.len()).sum::<usize>(), calls + added);
                    tiles.push(parts);
                }
                let second = tiles.pop().unwrap();
                let first = tiles.pop().unwrap();
                // With vision each tile gathers its embeddings alone, so
                // image rows can replace them before their first reader.
                for tile in [&first, &second] {
                    assert_eq!((tile[0].name(), tile[0].len()), ("embed", 1));
                }
                assert!(step::tall::plan_for(first, second, seed)?.len() > 32);
                // Glue for an unpaired tile is refused.
                assert!(step::pages::glue(&l, l.bind(slab, t, false)?, &mut lib, dir.as_ref(), Some(sram))
                    .is_err());
            }
        }
    }
    Ok(())
}

// A DFusion seed verifier: the target's programs alone.

fn seed_config(ctx: u64, widths: &[u64]) -> crate::engine::EngineConfig {
    let mut cfg = crate::engine::EngineConfig::new("model".into(), "kernels".into());
    cfg.max_ctx = ctx;
    cfg.spec = Some(spec::SpecConfig {
        method: spec::SpecMethod::DFusion,
        draft_k: widths.to_vec(),
    });
    cfg
}

#[test]
fn seed_admission_takes_one_fixed_width_and_no_drafter_option() {
    use crate::engine::fp8_graph::WeightPrecision;
    assert_eq!(engine::seed_shape(&seed_config(KV_CHUNK, &[])), Ok(7));
    for ctx in [KV_CHUNK, LONG] {
        for k in [7, 15] {
            assert_eq!(engine::seed_shape(&seed_config(ctx, &[k])), Ok(k));
        }
    }
    for widths in [&[0][..], &[1], &[3], &[8], &[16], &[15, 7], &[7, 7]] {
        assert!(engine::seed_shape(&seed_config(KV_CHUNK, widths)).is_err());
        // The public entry refuses the same shapes before it reads a checkpoint.
        assert!(seed_width(&seed_config(KV_CHUNK, widths)).is_err());
    }
    let mut cfg = seed_config(KV_CHUNK, &[7]);
    cfg.step.draft_fp8 = Some(true);
    assert!(engine::seed_shape(&cfg).is_err());
    // (a context that is no whole number of pages, or past what 32-bit positions address)
    assert!(engine::seed_shape(&seed_config(8192 + 512, &[7])).is_err());
    assert!(engine::seed_shape(&seed_config(super::REACH + KV_CHUNK, &[7])).is_err());
    assert!(engine::seed_shape(&seed_config(LONG + KV_CHUNK, &[7])).is_ok());
    assert!(engine::seed_shape(&seed_config(8192, &[7])).is_ok());
    cfg = seed_config(KV_CHUNK, &[7]);
    cfg.lanes = 2;
    assert!(engine::seed_shape(&cfg).is_err());
    cfg = seed_config(KV_CHUNK, &[7]);
    cfg.prefix_slots = 2;
    assert!(engine::seed_shape(&cfg).is_err());
    cfg.prefix_slots = 1;
    assert_eq!(engine::seed_shape(&cfg), Ok(7));
    // Any other method is not a seed, and a seed is not DSpine.
    cfg.spec = None;
    assert!(engine::seed_shape(&cfg).is_err());
    cfg.spec = Some(spec::SpecConfig {
        method: spec::SpecMethod::DSpine {
            draft_model: "draft".into(),
        },
        draft_k: vec![7],
    });
    assert!(engine::seed_shape(&cfg).is_err());
    assert!(engine::descriptor(&seed_config(KV_CHUNK, &[7])).is_err());
    // The measured target and the other sizes with kernels take either precision, and the rest are
    // refused by their sizes.
    let target = spec::dspine::tests::target_27b;
    for (precision, fp8) in [(WeightPrecision::Bf16, false), (WeightPrecision::Fp8, true)] {
        let mut cfg = seed_config(KV_CHUNK, &[15]);
        cfg.precision = precision;
        assert_eq!(engine::qualify(target(), &cfg, "seed").unwrap().fp8_weights, fp8);
    }
    let other = spec::dspine::tests::target_8b;
    let asked = |change: &dyn Fn(&mut EngineConfig)| {
        let mut cfg = seed_config(KV_CHUNK, &[7]);
        cfg.precision = WeightPrecision::Bf16;
        change(&mut cfg);
        engine::qualify(other(), &cfg, "seed").map(|m| m.fp8_weights)
    };
    assert_eq!(asked(&|_| ()), Ok(false));
    assert_eq!(asked(&|c| c.lanes = 2), Ok(false));
    // (the same model asked for embeddings takes any memory-planned parallel slot count >= 1, with no drafter)
    let e = asked(&|c| c.embed_mode = true).unwrap_err();
    assert!(e.contains("takes no drafter"), "{e}");
    for slots in [1u64, 3, 16, 100] {
        assert_eq!(asked(&move |c| (c.lanes, c.embed_mode, c.spec) = (slots, true, None)), Ok(false));
    }
    let e = asked(&|c| (c.lanes, c.embed_mode, c.spec) = (0, true, None)).unwrap_err();
    assert!(e.contains("at least one parallel slot"), "{e}");
    assert_eq!(asked(&|c| c.max_ctx = 32 * KV_CHUNK), Ok(false));
    assert_eq!(asked(&|c| (c.max_ctx, c.precision) = (32 * KV_CHUNK, WeightPrecision::Fp8)), Ok(true));
    // (its heads have the prompt kernels of FP8 values, which FP8 K/V takes in both weight formats)
    let kv8 = crate::decisions::KvDtype::KvFp8;
    for (precision, fp8) in [(WeightPrecision::Bf16, false), (WeightPrecision::Fp8, true)] {
        assert_eq!(asked(&|c| (c.max_ctx, c.precision, c.kv_dtype) = (32 * KV_CHUNK, precision, kv8)), Ok(fp8));
    }
    // (FP8 values beside BF16 keys go with FP8 weights alone)
    let values = |precision| asked(&move |c| (c.max_ctx, c.precision, c.kv_fp8_values) = (32 * KV_CHUNK, precision, Some(true)));
    assert_eq!(values(WeightPrecision::Fp8), Ok(true));
    assert!(values(WeightPrecision::Bf16).unwrap_err().contains("needs FP8 weights"));
    let refused: [(&dyn Fn(&mut EngineConfig), &str); 2] = [
        (&|c| (c.kv_dtype, c.embed_mode) = (kv8, true), "embeddings do not support FP8 K/V"),
        (&|c| c.vision_max_patches = 4096, "images"),
    ];
    for (change, why) in refused {
        let e = asked(change).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
    let mut shorter = target();
    shorter.vocab -= 1;
    // (4B, 14B and 32B of the family)
    let sized = |hidden, n_heads| ModelSpec { hidden, n_heads, ..other() };
    for m in [shorter, sized(2560, 20), sized(5120, 40), sized(5120, 64)] {
        let mut cfg = seed_config(KV_CHUNK, &[7]);
        cfg.precision = WeightPrecision::Bf16;
        let e = engine::qualify(m, &cfg, "seed").unwrap_err();
        assert!(e.contains("has no kernels for a model of"), "{e}");
    }
    let mut moe = target();
    moe.n_experts = 8;
    assert!(engine::qualify(moe, &seed_config(KV_CHUNK, &[7]), "seed").is_err());
}

/// Whether the server shows `m`, which `cfg` makes of `target`, with `values8`, and the worker is told to load
/// the same.
fn shown_and_told(target: ModelSpec, cfg: &EngineConfig, m: &ModelSpec, values8: bool, what: &str) -> std::result::Result<(), String> {
    assert_eq!(crate::engine::fp8_values(m), values8, "{what}");
    let shown = crate::engine::planned_fp8_values(ModelSpec { bf16_values: false, ..m.clone() }, cfg.kv_fp8_values);
    assert_eq!(shown, values8, "{what}");
    let mut told = cfg.clone();
    (told.kv_dtype, told.kv_fp8_values) = crate::core::kv_cache::of_word(crate::engine::kv_word(m).into()).ok_or("no such word")?;
    let told = engine::qualify(target, &told, "test")?;
    assert_eq!((told.kv_dtype, told.bf16_values), (m.kv_dtype, m.bf16_values), "{what}");
    Ok(())
}

/// The K/V each word of `--kv-cache` gives, from the options of a load to its layout: both dense
/// models, both weight formats, one page, 32K and the longest context, without and with a drafter.
/// The 27B with FP8 weights over BF16 values has its programs counted, with one tile at a time; over
/// the others its tiles run in pairs, which have measured pages.
#[test]
fn every_kv_option_plans_every_context() -> Result<()> {
    use super::{commands::measured, engine::Proposals, Drafter};
    use crate::{core::kv_cache, engine::direct_pages::joint::Numbers, engine::fp8_graph::WeightPrecision};
    let plans = |target: fn() -> ModelSpec, drafts: fn(bool) -> (ModelSpec, DSpineCfg), longest: u64, fp8: bool| -> std::result::Result<usize, String> {
        let mut planned = 0;
        for (word, want) in [(None, Numbers::Bf16), (Some("bf16"), Numbers::Bf16), (Some("bf16-fp8"), Numbers::Values8), (Some("fp8"), Numbers::Fp8)] {
            for ctx in [KV_CHUNK, 32_768, longest] {
                let mut cfg = seed_config(ctx, &[7]);
                cfg.precision = if fp8 { WeightPrecision::Fp8 } else { WeightPrecision::Bf16 };
                if let Some(word) = word {
                    (cfg.kv_dtype, cfg.kv_fp8_values) = kv_cache::parse_kv_cache(word).ok_or("no such option")?;
                }
                let what = format!("{} channels, FP8 weights {fp8}, {word:?}, {ctx}", target().hidden);
                let m = engine::qualify(target(), &cfg, "test");
                if !fp8 && want == Numbers::Values8 {
                    assert!(m.unwrap_err().contains("needs FP8 weights"), "{what}");
                    continue;
                }
                let m = m?;
                // (one page holds no FP8 K/V: such a load is refused, never planned as another one)
                let paged = ctx > KV_CHUNK;
                assert_eq!(m.bf16_values, fp8 && want == Numbers::Bf16, "{what}");
                shown_and_told(target(), &cfg, &m, want == Numbers::Values8, &what)?;
                let mut d = drafts(fp8).1;
                plan_context(&mut d, ctx).map_err(|e| e.to_string())?;
                for source in [Proposals::Plain, Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(d) }] {
                    let l = source.layout_observed(&m, ctx, true, true, false, None).map(|(_, l)| l);
                    if want == Numbers::Fp8 && !paged {
                        assert!(l.is_err(), "{what}");
                        continue;
                    }
                    let l = l.map_err(|e| format!("{what}: {e}"))?;
                    assert_eq!(l.numbers(), want, "{what}");
                    assert_eq!(l.paired(), paged && fp8 && measured(&m) && want != Numbers::Bf16, "{what}");
                    assert_eq!(l.bill.is_some(), !measured(&m) || fp8 && want == Numbers::Bf16, "{what}");
                    planned += 1;
                }
            }
        }
        Ok(planned)
    };
    let small = (spec::dspine::tests::target_8b as fn() -> ModelSpec, model_8b_in as fn(bool) -> (ModelSpec, DSpineCfg), 131_072);
    let large = (spec::dspine::tests::target_27b as fn() -> ModelSpec, model as fn(bool) -> (ModelSpec, DSpineCfg), 262_144);
    let planned = std::thread::scope(|s| {
        let all: Vec<_> = [small, large].into_iter().flat_map(|m| [(m, false), (m, true)]).map(|((t, d, n), fp8)| s.spawn(move || plans(t, d, n, fp8))).collect();
        all.into_iter().map(|t| t.join().expect("a plan panicked")).sum::<std::result::Result<usize, String>>()
    })?;
    // (two models by two sources: 8 contexts over BF16 weights and 11 over FP8 ones)
    assert_eq!(planned, 4 * (8 + 11));
    Ok(())
}

/// The same of the mixture, which has no FP8 keys and keeps BF16 values unless it is asked for others:
/// every context has a plan with the numbers it was asked for.
#[test]
fn every_kv_option_of_the_35b_plans_every_context() -> Result<()> {
    use super::engine::Proposals;
    use crate::{core::kv_cache, engine::direct_pages::joint::Numbers, engine::fp8_graph::WeightPrecision};
    let mut bytes = std::collections::BTreeMap::new();
    for (fp8, word, want) in [
        (true, None, Ok(Numbers::Bf16)), (true, Some("bf16"), Ok(Numbers::Bf16)), (true, Some("bf16-fp8"), Ok(Numbers::Values8)), (true, Some("fp8"), Err("FP8 K/V")),
        (false, None, Ok(Numbers::Bf16)), (false, Some("bf16-fp8"), Err("needs FP8 weights")),
    ] {
        for ctx in [KV_CHUNK, 32_768, 262_144] {
            let mut cfg = seed_config(ctx, &[]);
            (cfg.spec, cfg.precision) = (None, if fp8 { WeightPrecision::Fp8 } else { WeightPrecision::Bf16 });
            if let Some(word) = word {
                (cfg.kv_dtype, cfg.kv_fp8_values) = kv_cache::parse_kv_cache(word).ok_or("no such option")?;
            }
            let (what, m) = (format!("FP8 weights {fp8}, {word:?}, {ctx}"), engine::qualify(model_35b(false), &cfg, "test"));
            let want = match want {
                Ok(want) => want,
                Err(why) => {
                    assert!(m.unwrap_err().contains(why), "{what}");
                    continue;
                }
            };
            let m = m?;
            shown_and_told(model_35b(false), &cfg, &m, want == Numbers::Values8, &what)?;
            for source in [Proposals::Plain, Proposals::Drafter { draft: "draft".into(), block: dflash2_35b(ctx) }] {
                let l = source.layout_observed(&m, ctx, true, true, false, None).map_err(|e| format!("{what}: {e}"))?.1;
                assert_eq!((l.numbers(), l.paired(), l.bill.is_some()), (want, false, true), "{what}");
                if ctx == 262_144 && matches!(source, Proposals::Plain) {
                    bytes.insert((fp8, want == Numbers::Values8), l.bytes);
                }
            }
        }
    }
    // (ten layers of 2 x 256 values a position)
    if let (Some(plain), Some(eight)) = (bytes.get(&(true, false)), bytes.get(&(true, true))) {
        let less = plain - eight;
        assert!(less >= 10 * 512 * 262_144 * 9 / 10, "{less} bytes less");
    }
    Ok(())
}

/// A tile of several texts writes its keys and values to pages of its own. The caches of the layers
/// hold their rows in another arrangement, and with FP8 values in other numbers: what such a tile left
/// there made wrong vectors of every text past it.
#[test]
fn packed_texts_leave_the_caches_alone() -> Result<()> {
    use super::{commands::Attention, engine::Proposals, step::Call};
    use crate::{core::kv_cache, engine::direct_pages::joint::Numbers, engine::fp8_graph::WeightPrecision};
    use g2cf_exec::packets::dag::Operation;
    // (a load that embeds keeps BF16 values unless it is asked for others)
    for (fp8, word, want) in [(false, None, Numbers::Bf16), (true, None, Numbers::Bf16), (true, Some("bf16"), Numbers::Bf16), (true, Some("bf16-fp8"), Numbers::Values8)] {
        for ctx in [KV_CHUNK, 32_768] {
            let mut cfg = seed_config(ctx, &[]);
            (cfg.spec, cfg.embed_mode) = (None, true);
            cfg.precision = if fp8 { WeightPrecision::Fp8 } else { WeightPrecision::Bf16 };
            if let Some(word) = word {
                (cfg.kv_dtype, cfg.kv_fp8_values) = kv_cache::parse_kv_cache(word).ok_or("no such option")?;
            }
            let m = engine::qualify(spec::dspine::tests::target_8b(), &cfg, "test")?;
            let (gs, l) = Proposals::Embed { deep: 0 }.layout_observed(&m, ctx, false, true, false, None)?;
            assert_eq!((l.numbers(), l.packs()), (want, true));
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            let mut lib = step::Library::unread();
            let ends = |s: &g2cf_exec::arena::Span| (s.address(), s.bytes());
            let mut meets = |g, v: layout::Views<'_>| -> Result<bool> {
                let caches = (0..l.geom.layers).flat_map(|i| ["kcache", "vcache"].map(|end| format!("L{i}_{end}")));
                let caches = caches.map(|name| v.part(&name, 1).and_then(|_| Ok(slab.subspan(l.fields[&name].offset, l.fields[&name].bytes)?))).collect::<Result<Vec<_>>>()?;
                let parts = step::lower(g, v, &mut lib, std::path::Path::new(""), false)?;
                Ok(parts.iter().flat_map(|p| p.parts().0).any(|call| {
                    let of: Vec<(u64, u64)> = match call {
                        Call::Project(Operation::Gemm(g)) => g.matrix_spans().to_vec(),
                        Call::Project(Operation::Fp32(g)) => g.matrix_spans().to_vec(),
                        Call::Kernel(_, io) => io.iter().map(|x| ends(&x.buffer)).collect(),
                        Call::Cast(_, _, io) => io.iter().map(|x| ends(&x.buffer)).collect(),
                        _ => panic!("no call of a dense layer"),
                    };
                    of.iter().any(|a| caches.iter().map(&ends).any(|b| a.0 < b.0 + b.1 && b.0 < a.0 + a.1))
                }))
            };
            for (t, g) in &gs {
                let v = l.bind(slab, *t, false)?;
                assert!(!meets(g, layout::Views { attention: Attention::Early, packed: true, ..v })?, "{t} rows of {ctx}, {want:?}");
                assert!((*t == 512 && !l.tall()) || meets(g, v)?, "{t} rows of {ctx}, {want:?}");
            }
        }
    }
    Ok(())
}

/// The mixture runs in BF16 and FP8, on as many lanes as a pass of its experts takes, and says what it cannot do yet.
#[test]
fn the_35b_is_admitted_for_text_without_a_drafter() {
    use crate::engine::{fp8_graph::WeightPrecision, EngineConfig};
    use crate::decisions::IkMoeForm::{IkMoeDense, IkMoeRouted};
    let asked = |change: &dyn Fn(&mut EngineConfig)| {
        let mut cfg = seed_config(262_144, &[]);
        (cfg.spec, cfg.precision) = (None, WeightPrecision::Bf16);
        change(&mut cfg);
        engine::qualify(model_35b(false), &cfg, "Qwen3").map(|m| m.fp8_weights)
    };
    assert_eq!(asked(&|_| ()), Ok(false));
    assert_eq!(asked(&|c| (c.precision, c.moe_form) = (WeightPrecision::Fp8, IkMoeRouted)), Ok(true));
    let drafts = |c: &mut EngineConfig, lanes| {
        (c.lanes, c.spec) = (lanes, seed_config(KV_CHUNK, &[7]).spec);
        c.spec.as_mut().unwrap().method = spec::SpecMethod::DFlash2 { draft_model: "d".into() };
    };
    // (every number of lanes up to the limit, in both formats, with a drafter and without)
    for lanes in 1..=8 {
        for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
            let fp8 = precision == WeightPrecision::Fp8;
            assert_eq!(asked(&|c| (c.lanes, c.precision) = (lanes, precision)), Ok(fp8));
            assert_eq!(asked(&|c| { drafts(c, lanes); c.precision = precision }), Ok(fp8));
        }
    }
    // (the page offers the formats exactly there)
    for lanes in 1..=16 {
        use crate::engine::load_formats::{self as table, Kind, Shape, Support::Built, Weights};
        let shape = Shape::of(&model_35b(false), lanes, false);
        let told = [table::weights(&shape, Weights::Bf16), table::weights(&shape, Weights::Fp8), table::drafter(&shape, Kind::DFlash2, false)].map(|s| s == Built);
        assert_eq!(told, [asked(&|c| c.lanes = lanes).is_ok(), asked(&|c| (c.lanes, c.precision) = (lanes, WeightPrecision::Fp8)).is_ok(), asked(&|c| drafts(c, lanes)).is_ok()], "{lanes} lanes");
    }
    let refused: [(&dyn Fn(&mut EngineConfig), &str); 11] = [
        (&|c| drafts(c, 9), "runs 1 to 8 lanes, not 9"),
        (&|c| (c.lanes, c.spec) = (2, seed_config(KV_CHUNK, &[7]).spec), "a drafter but DFlash2"),
        (&|c| c.precision = WeightPrecision::HybridMoeFp8, "BF16 and FP8 weights"),
        (&|c| c.kv_dtype = crate::decisions::KvDtype::KvFp8, "FP8 K/V"),
        (&|c| c.lanes = 9, "runs 1 to 8 lanes, not 9"),
        (&|c| c.vision_max_patches = 4096, "--no-vision"),
        (&|c| c.embed_mode = true, "embeddings"),
        (&|c| c.spec = seed_config(KV_CHUNK, &[7]).spec, "a drafter but DFlash2"),
        (&|c| c.moe_form = IkMoeDense, "--moe-form dense"),
        (&|c| c.moe_cache_mb = 1, "an expert cache"),
        (&|c| c.moe_cache_host_mb = 1, "an expert cache"),
    ];
    for (change, why) in refused {
        let e = asked(change).unwrap_err();
        assert!(e.contains(why), "{e}");
    }
    let mut other = model_35b(false);
    other.n_experts = 128;
    let mut cfg = seed_config(KV_CHUNK, &[]);
    (cfg.spec, cfg.precision) = (None, WeightPrecision::Bf16);
    assert!(engine::qualify(other, &cfg, "Qwen3").unwrap_err().contains("has no kernels for a model of"));
    // the size is right, but no packer here reads the weights
    let mut packed = model_35b(false);
    engine::qualify(packed.clone(), &cfg, "Qwen3").unwrap();
    let quantized = crate::json::parse_json(r#"{"quantization_config": {"quant_method": "auto-round", "bits": 4}}"#).unwrap();
    packed.autoround = crate::engine::moe_autoround::AutoRoundConfig::from_config_root(&quantized).unwrap();
    assert!(engine::qualify(packed, &cfg, "Qwen3").unwrap_err().contains("AutoRound weights"));
}

/// The text decoder of a MiniCPM-o 5.5 checkpoint, from the configuration it is published with: the
/// mixture's sizes with 248,168 tokens, which fill no whole blocks of 128.
pub(super) fn model_minicpm_o() -> ModelSpec {
    ModelSpec::from_config_json(include_str!("../../../../tests/data/minicpm-o-5_5.json")).unwrap()
}

/// A model whose tokens fill no whole blocks of 128 runs on the programs of its sizes: the card
/// holds whole blocks of rows, no program changes a score, every step that scores tokens picks the
/// best among the tokens alone, and the layout tells the tokens from the rows. A model of whole
/// blocks has the pick it always had.
#[test]
fn a_vocabulary_of_no_whole_blocks_plans_with_a_pick_among_its_tokens() -> Result<()> {
    use super::engine::Proposals;
    use crate::engine::fp8_graph::WeightPrecision;
    use crate::engine::lm_head::{first_scores, reads_tokens_alone};
    // the nodes that read the scores of a program, with the count of scores each says it reads
    let readers = |g: &GraphBuilder| {
        let views = g.node_io_views();
        let reads = views.iter().filter(|n| n.inputs.iter().any(|i| i.name == "logits"));
        reads.map(|n| (n.guid.to_owned(), first_scores(g.node_params(n.name)))).collect::<Vec<_>>()
    };
    let scores = |g: &GraphBuilder| g.node_io_views().iter().any(|n| n.outputs.iter().any(|o| o.name == "logits"));
    for precision in [WeightPrecision::Bf16, WeightPrecision::Fp8] {
        for ctx in [KV_CHUNK, 32_768, 262_144] {
            let mut cfg = seed_config(ctx, &[]);
            (cfg.spec, cfg.precision) = (None, precision);
            let what = format!("{precision:?} at {ctx}");
            let m = engine::qualify(model_minicpm_o(), &cfg, "test")?;
            assert_eq!((m.tokens, m.vocab, m.family), (248_168, 248_192, crate::model_spec::ModelFamily::Qwen35Moe), "{what}");
            assert!(catalog::made::built(&m) && !commands::measured(&m), "{what}");
            let (gs, l) = Proposals::Plain.layout_observed(&m, ctx, true, true, false, None).map_err(|e| format!("{what}: {e}"))?;
            assert_eq!((l.vocab(), l.tokens(), l.tail(), l.bill.is_some()), (248_192, 248_168, true, true), "{what}");
            // every program with a readout: the product writes the scores, and one pick reads the tokens' alone
            let mut readouts = vec![];
            for (t, g) in gs.iter().filter(|(_, g)| scores(g)) {
                readouts.push(*t);
                assert_eq!(readers(g), [("argmax_fwd_bf16".to_owned(), Some(248_168))], "{what} T{t}");
                assert_eq!(reads_tokens_alone(g, "logits", 248_168), Ok(()), "{what} T{t}");
                let writers: Vec<_> = g.node_io_views().iter().filter(|n| n.outputs.iter().any(|o| o.name == "logits")).map(|n| n.guid.to_owned()).collect();
                assert_eq!(writers.len(), 1, "{what} T{t}: {writers:?}");
                assert!(g.node_io_views().iter().all(|n| n.guid != "add_fwd_bf16" || n.outputs.iter().all(|o| o.name != "logits")), "{what} T{t}");
            }
            assert_eq!(readouts, [1, 8, 16], "{what}");
            assert_eq!(l.fields.get("logits").map(|f| f.bytes), Some(16 * 248_192 * 2), "{what}");
            // neither the card's sampler nor its lists of scores, which read every row
            for field in ["samp_f", "samp_i", sampler::LISTS] {
                assert!(!l.fields.contains_key(field), "{what}: {field}");
            }

            if ctx != KV_CHUNK {
                continue;
            }
            // one lane without a drafter, as text: the rest is refused with the reason
            let asked = |change: &dyn Fn(&mut EngineConfig)| {
                let mut cfg = cfg.clone();
                change(&mut cfg);
                engine::qualify(model_minicpm_o(), &cfg, "test").map(|_| ()).unwrap_err()
            };
            for lanes in [2, 8] {
                let e = asked(&|c| c.lanes = lanes);
                assert!(e.contains("several lanes") && e.contains("248168 tokens") && e.contains("#1559"), "{e}");
            }
            let e = asked(&|c| {
                c.spec = seed_config(KV_CHUNK, &[7]).spec;
                c.spec.as_mut().unwrap().method = spec::SpecMethod::DFlash2 { draft_model: "d".into() };
            });
            assert!(e.contains("a drafter") && e.contains("#1559"), "{e}");
            let e = asked(&|c| c.vision_max_patches = 4096);
            assert!(e.contains("images of a MiniCPM-o model") && e.contains("#1560") && e.contains("--no-vision"), "{e}");
            assert_eq!((engine::label(&m), engine::label(&model_35b(false))), ("MiniCPM-o Direct-SCAL", "Qwen3.6 Direct-SCAL"));

            // the mixture itself: every row is a token, and nothing is added
            let whole = engine::qualify(model_35b(false), &cfg, "test")?;
            let (gs, l) = Proposals::Plain.layout_observed(&whole, ctx, true, true, false, None)?;
            assert_eq!((l.vocab(), l.tokens()), (248_320, 248_320), "{what}");
            assert!(!l.tail() && l.fields.contains_key("samp_f"), "{what}");
            for (t, g) in gs.iter().filter(|(_, g)| scores(g)) {
                assert_eq!(readers(g), [("argmax_fwd_bf16".to_owned(), None)], "{what} T{t}");
            }
        }
    }
    Ok(())
}

/// The card draws a request's tokens for a model whose rows are all tokens alone. For one with rows
/// behind its vocabulary every draw is the host's, at any temperature and with any cut on or off;
/// the best score needs no draw from either.
#[test]
fn the_host_draws_every_request_of_a_model_with_rows_behind_its_vocabulary() {
    let cuts = [(0, 1.0, 0.0), (20, 0.95, 0.0), (1, 1.0, 0.0), (0, 0.5, 0.1)];
    for temperature in [3.0e-39, 1.0e-10, 0.6, 1.0, 1.0e20, 1.0e21, 1.0e35, 3.0e38] {
        for (top_k, top_p, min_p) in cuts {
            for seed in [0, 7, u64::MAX] {
                let p = GenParams { temperature, top_k, top_p, min_p, seed, ..GenParams::default() };
                assert!(sampler::supported(&p, false), "{temperature} {top_k} {top_p} {min_p}");
                assert!(!sampler::supported(&p, true), "{temperature} {top_k} {top_p} {min_p}");
            }
        }
    }
    let greedy = GenParams { temperature: 0.0, ..GenParams::default() };
    assert!(!sampler::supported(&greedy, false) && !sampler::supported(&greedy, true));
}

#[test]
fn a_seed_request_is_the_loaded_width_or_true_k0() {
    use crate::dfusion::Tap;
    let widths = |p: &GenParams, prompt: usize| {
        engine::seed_request_widths(KV_CHUNK, 7, prompt, p).map(|(w, _)| w)
    };
    let mut p = GenParams {
        max_new: 32,
        ..GenParams::default()
    };
    // No head, or a head that is not promoted: the target alone.
    assert_eq!(widths(&p, 10), Ok(vec![]));
    p.dfusion = Some(Tap::remote(1, false));
    assert_eq!(widths(&p, 10), Ok(vec![]));
    // A pinned width is honoured or refused, never ignored.
    p.spec_k = Some(7);
    assert!(widths(&p, 10).is_err());
    p.dfusion = Some(Tap::remote(0, true));
    assert_eq!(widths(&p, 10), Ok(vec![7]));
    assert_eq!(
        engine::seed_request_widths(KV_CHUNK, 7, 10, &p).unwrap().1,
        32
    );
    p.spec_k = None;
    assert_eq!(widths(&p, 10), Ok(vec![7]));
    p.force_draft_k = Some(7);
    assert_eq!(widths(&p, 10), Ok(vec![7]));
    p.spec_k = Some(15);
    assert!(widths(&p, 10).is_err());
    p.spec_k = None;
    for other in [1, 3, 8, 15, 16] {
        p.force_draft_k = Some(other);
        assert!(widths(&p, 10).is_err(), "{other}");
    }
    assert!(engine::seed_request_widths(KV_CHUNK, 15, 10, &p).is_err());
    p.force_draft_k = Some(15);
    assert_eq!(
        engine::seed_request_widths(KV_CHUNK, 15, 10, &p).map(|(w, _)| w),
        Ok(vec![15])
    );
    assert!(engine::seed_request_widths(KV_CHUNK, 8, 10, &p).is_err());
    // Every bypass is K=0, and contradicts a non-zero pin.
    p.force_draft_k = None;
    for bypass in 0..3 {
        let mut q = p.clone();
        match bypass {
            0 => q.non_speculative = true,
            1 => q.k0_plain = true,
            _ => q.spec_k = Some(0),
        }
        assert_eq!(widths(&q, 10), Ok(vec![]));
        if bypass < 2 {
            q.spec_k = Some(7);
            assert!(widths(&q, 10).is_err());
        }
    }
    // The sequence budget keeps the last step's verify rows in the context.
    for ctx in [KV_CHUNK, LONG] {
        for width in [7, 15] {
            let mut prompt = ctx as usize;
            while engine::seed_request_widths(ctx, width, prompt, &p).is_err() {
                prompt -= 1;
            }
            let (ks, max_new) = engine::seed_request_widths(ctx, width, prompt, &p).unwrap();
            assert_eq!(ks, [width]);
            assert!(max_new >= 1 && (prompt + max_new) as u64 + width <= ctx);
        }
    }
    p.sample_check = true;
    assert!(widths(&p, 10).is_err());
}

#[test]
fn a_seed_chain_keeps_the_anchor_the_width_and_the_vocabulary() {
    let chain: Vec<i32> = (5..21).collect();
    for rows in [8, 16] {
        assert_eq!(runtime::seed_ids(&[5], 5, rows, false, 248_320).unwrap(), [5]);
        assert!(runtime::seed_ids(&[5], 5, rows, true, 248_320).is_err());
        assert!(runtime::seed_ids(&[6], 5, rows, false, 248_320).is_err());
        assert!(runtime::seed_ids(&[-1], u32::MAX, rows, false, 248_320).is_err());
        assert!(runtime::seed_ids(&[], 5, rows, false, 248_320).is_err());
        assert!(runtime::seed_ids(&[5, 6], 5, rows, false, 248_320).is_err());
        assert_eq!(
            runtime::seed_ids(&chain[..rows], 5, rows, false, 248_320).unwrap(),
            runtime::seed_ids(&chain[..rows], 5, rows, true, 248_320).unwrap()
        );
        assert_eq!(
            runtime::seed_ids(&chain[..rows], 5, rows, true, 248_320).unwrap(),
            (5..5 + rows as u32).collect::<Vec<_>>()
        );
        assert!(runtime::seed_ids(&chain[..rows], 6, rows, true, 248_320).is_err());
        assert!(runtime::seed_ids(&chain[..rows - 1], 5, rows, true, 248_320).is_err());
        for bad in [-1, 248_320, i32::MAX] {
            let mut wrong = chain[..rows].to_vec();
            wrong[rows - 1] = bad;
            assert!(runtime::seed_ids(&wrong, 5, rows, true, 248_320).is_err());
        }
    }
    assert!(runtime::seed_ids(&chain[..8], 5, 16, true, 248_320).is_err());
    for rows in [0, 1, 2, 4, 7, 9, 15] {
        assert!(runtime::seed_ids(&chain[..rows], 5, rows, true, 248_320).is_err(), "{rows}");
        assert!(runtime::seed_ids(&[5], 5, rows, false, 248_320).is_err());
    }
    assert_eq!(
        runtime::seed_ids(&[248_319; 8], 248_319, 8, true, 248_320).unwrap(),
        [248_319; 8]
    );
}

#[test]
fn seed_layouts_hold_the_target_alone_in_every_supported_shape() -> Result<()> {
    for fp8 in [false, true] {
        for ctx in [KV_CHUNK, LONG] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, ctx)?;
            let gs = seed_graphs(&s, ctx);
            let mut widths = vec![1, 8, 16, 64, 128, 256];
            if ctx == LONG {
                widths.push(512);
            }
            assert_eq!(gs.iter().map(|(t, _)| *t).collect::<Vec<_>>(), widths);
            for cache in [false, true] {
                let full = layout::Layout::plan(&graphs(&s, &d), cache)?;
                let l = layout::Layout::plan_seed(&gs, cache)?;
                assert!(l.seed && !full.seed);
                assert_eq!((l.long(), l.context()), (ctx == LONG, ctx));
                assert_eq!(l.prompt_rows, full.prompt_rows);
                l.check_overlay();
                // No drafter weight, cache, ring, table or workspace.
                for name in l.fields.keys().chain(l.constants.keys()) {
                    assert!(!layout::drafter_field(name), "{name}");
                }
                // Every target constant, and only those, at the same size.
                for (name, feed) in &full.constants {
                    assert_eq!(
                        l.constants.get(name) == Some(feed),
                        !layout::drafter_field(name),
                        "{name}"
                    );
                }
                assert!(l.constants.keys().all(|k| full.constants.contains_key(k)));
                // The target packer alone uploads every one of them.
                for name in l.constants.keys() {
                    assert!(!spec::dspine::is_drafter_weight(name), "{name}");
                }
                let mut target_weights = 0;
                let mut target_kv = 0;
                for (name, f) in &full.fields {
                    if layout::drafter_field(name) {
                        continue;
                    }
                    if full.constants.contains_key(name) {
                        assert_eq!(l.fields[name].bytes, f.bytes, "{name}");
                        target_weights += f.bytes.next_multiple_of(CACHE_LINE);
                    } else if layout::kv(name) {
                        assert_eq!(l.fields[name].bytes, f.bytes, "{name}");
                        target_kv += f.bytes;
                    }
                }
                assert_eq!(l.weight_bytes, target_weights);
                assert_eq!(l.kv_bytes, target_kv);
                assert_eq!(l.pinned_kv, full.pinned_kv);
                assert!(l.weight_bytes < full.weight_bytes && l.kv_bytes < full.kv_bytes);
                assert!(l.bytes < full.bytes);
                // The reported plan is the allocation, with no drafter part.
                for images in [false, true] {
                    let profile = commands::Profile {
                        fp8,
                        prefix: cache,
                        images,
                        kv8: false,
                        tall: l.tall(),
                        encoder: None,
                        park: 0,
                        lanes: None,
                        wide: 0,
                        drafter: 0,
                        counted: None,
                        steer: false,
                        observatory: 0,
                    };
                    for choice in profile.for_context(if ctx == LONG { 16 } else { 0 })? {
                        for extra in [0, 1_918_976] {
                            let (config, ledger) = runtime::memory(&l, extra, choice.plan)?;
                            let (wide, _) = runtime::memory(&full, extra, choice.plan)?;
                            assert!(config.hbm_bytes < wide.hbm_bytes);
                            let report = engine::report(&l, extra, ledger, choice.plan)?;
                            assert!(report.unclassified().is_empty());
                            assert_eq!(report.totals(), ledger);
                            assert_eq!(report.part_bytes("NIC readouts"), extra);
                            for part in ["drafter weights", "drafter KV", "drafter workspace"] {
                                assert_eq!(report.part_bytes(part), 0, "{part}");
                            }
                            assert!(report.part_bytes("target weights") > 0);
                            assert!(report.part_bytes("target KV") > 0);
                            assert_eq!(
                                report.part_bytes("resident prefix"),
                                l.fields.get(reuse::BACKUP).map_or(0, |f| f.bytes)
                            );
                            let mut wrong = ledger;
                            wrong[0] += 1;
                            assert!(engine::report(&l, extra, wrong, choice.plan).is_err());
                        }
                    }
                }
                let end = l.fields.get(reuse::BACKUP).map_or(l.bytes, |f| f.offset);
                assert_eq!(clear::reset_end(&l, l.bytes)?, end);
                // Every tapped layer output keeps a 16-row decode plane.
                let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
                let planes = nic::observer_planes(&l, slab)?;
                assert_eq!(planes.len(), 64);
                for (i, plane) in planes.iter().enumerate() {
                    assert_eq!(plane.bytes(), 16 * 10240);
                    assert!(planes[..i].iter().all(|p| !p.overlaps(*plane)));
                }
                // The two layout kinds cannot stand in for each other.
                assert!(layout::Layout::plan_seed(&graphs(&s, &d), cache).is_err());
                let mut marked = layout::Layout::plan(&graphs(&s, &d), cache)?;
                marked.seed = true;
                let plan = profile_plan(fp8, cache);
                let (_, ledger) = runtime::memory(&marked, 0, plan)?;
                assert!(engine::report(&marked, 0, ledger, plan).is_err());
            }
        }
    }
    Ok(())
}

fn profile_plan(fp8: bool, prefix: bool) -> g2cf_exec::runtime::dag::StockCommandPlan {
    commands::Profile {
        fp8,
        prefix,
        images: true,
        kv8: false,
        tall: false,
        encoder: None,
        park: 0,
        lanes: None,
        wide: 0,
        drafter: 0,
        counted: None,
        steer: false,
        observatory: 0,
    }
    .choices()
    .unwrap()
    .last()
    .unwrap()
    .plan
}

#[test]
fn seed_graphs_are_the_target_nodes_of_the_drafter_graphs() -> Result<()> {
    for fp8 in [false, true] {
        for ctx in [KV_CHUNK, LONG] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, ctx)?;
            for ((t, seed), (width, full)) in seed_graphs(&s, ctx).iter().zip(&graphs(&s, &d)) {
                assert_eq!(t, width);
                let (seed, full) = (seed.node_io_views(), full.node_io_views());
                // The drafter is appended after the target, which a seed keeps whole.
                assert!(seed.len() < full.len() || *t == 1, "T{t}");
                for (a, b) in seed.iter().zip(&full) {
                    assert_eq!((a.name, a.guid), (b.name, b.guid), "T{t}");
                    let shape = |n: &crate::graph::NodeIoView<'_>| {
                        n.inputs
                            .iter()
                            .chain(&n.outputs)
                            .map(|v| (v.name.to_string(), v.dims.to_vec(), v.bytes))
                            .collect::<Vec<_>>()
                    };
                    assert_eq!(shape(a), shape(b), "T{t} {}", a.name);
                }
                let last = seed.last().unwrap();
                match *t {
                    1 => assert_eq!(seed.len(), full.len()),
                    8 | 16 => {
                        assert_eq!((last.name, last.guid), ("accept", "gaudium_accept_t"));
                        assert!(full[seed.len()..]
                            .iter()
                            .all(|n| n.name != "accept" && !n.name.starts_with('L')));
                    }
                    _ => {
                        assert!(last.name.starts_with("L63_"), "{}", last.name);
                        assert_eq!(full[seed.len()].name, "ctx_concat");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn seed_lowering_has_target_sections_only() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    use commands::Attention::{Early, Full};
    for fp8 in [false, true] {
        for ctx in [KV_CHUNK, LONG] {
            let (s, mut d) = model(fp8);
            plan_context(&mut d, ctx)?;
            let gs = seed_graphs(&s, ctx);
            let l = layout::Layout::plan_seed(&gs, true)?;
            let full = layout::Layout::plan(&graphs(&s, &d), true)?;
            let slab = Arena::hbm(0x1001_6000_8000_0000, full.bytes)?.backing();
            let mut lib = step::Library::new();
            let mut wide = step::Library::new();
            for ((t, g), (_, reference)) in gs.iter().zip(&graphs(&s, &d)) {
                let (t, attention) = (*t, if ctx == LONG || *t == 512 { Full } else { Early });
                if t == 512 {
                    // A lone 512-row tile lowers with its SRAM views in the
                    // runner. Its paired stages are planned below.
                    continue;
                }
                for odd in [false, true] {
                    let mut v = l.bind(slab, t, odd)?;
                    v.attention = attention;
                    let parts = step::lower(g, v, &mut lib, dir.as_ref(), false)?;
                    assert!(parts
                        .iter()
                        .all(|p| !p.is_readout() && !layout::drafter_field(p.name())));
                    // The same target sections as the drafter-backed program.
                    let mut w = full.bind(slab, t, odd)?;
                    w.attention = attention;
                    let mut dspine = step::lower(reference, w, &mut wide, dir.as_ref(), false)?;
                    let drafter = dspine
                        .iter()
                        .position(|p| p.is_readout() || layout::drafter_field(p.name()))
                        .unwrap_or(dspine.len());
                    assert_eq!(drafter == dspine.len(), t == 1, "T{t}");
                    dspine.truncate(drafter);
                    assert_eq!(parts.len(), dspine.len(), "T{t}");
                    for (a, b) in parts.iter().zip(&dspine) {
                        assert_eq!((a.name(), a.len(), a.tiles()), (b.name(), b.len(), b.tiles()));
                    }
                    // A drafter graph cannot lower into a seed layout.
                    if t != 1 {
                        let mut marked = layout::Layout::plan(&graphs(&s, &d), true)?;
                        marked.seed = true;
                        let mut m = marked.bind(slab, t, odd)?;
                        m.attention = attention;
                        assert!(step::lower(reference, m, &mut wide, dir.as_ref(), false).is_err());
                    }
                }
                if t == 256 {
                    let mut v = l.bind(slab, 256, false)?;
                    v.attention = attention;
                    let stages = step::stagger::paired(g, v, &mut lib, dir.as_ref())?;
                    assert_eq!(stages.len(), step::stagger::stages(&l));
                }
            }
        }
    }
    Ok(())
}

// A long BF16 load takes the 512-row prompt tiles and the default kept positions only from what
// its context leaves, in that order. Positions and parking that were asked for come before the tiles.
#[test]
fn a_context_comes_before_its_512_row_tiles_and_those_before_default_kept_positions() -> Result<()> {
    let cases = [
        (false, false, 131_072),
        (false, false, LONG),
        (false, false, 2 * LONG),
        (false, true, LONG),
        (true, false, LONG),
    ];
    std::thread::scope(|all| {
        let runs = cases.map(|(fp8, kv8, ctx)| all.spawn(move || settles(fp8, kv8, ctx).map_err(|e| e.to_string())));
        runs.into_iter().try_for_each(|r| r.join().unwrap())
    })?;
    Ok(())
}
/// The value products of the 512-row tiles of `plan` read the columns of every head in every page of
/// every layer's V cache, and nothing else.
// TODO(proof #1217): a head's products read its own columns of the caches alone.
fn reads_every_page_of_every_head(l: &layout::Layout, slab: g2cf_exec::arena::Span, plan: &step::pages::Plan) -> Result<()> {
    let ([_, row], heads) = (l.kv_row(), l.geom.heads());
    let (page, head) = (KV_CHUNK * row, row / heads.kv);
    let mut want = std::collections::BTreeSet::new();
    for i in &l.geom.attention {
        let f = &l.fields[&format!("L{i}_vcache")];
        assert_eq!(f.bytes, l.kv_rows() * row);
        for p in 0..l.kv_rows() / KV_CHUNK {
            // (up to the head's last channel in the page's last row)
            want.extend((0..heads.kv).map(|h| (slab.address() + f.offset + p * page + h * head, page - row + head)));
        }
    }
    let reads: std::collections::BTreeSet<_> = plan.value_reads(512).into_iter().collect();
    // (and the staged diagonal pages of paired tiles, or the first page of a tile below 512 rows)
    let staged = if l.paired() && step::pages::diagonal_pages() { heads.kv as usize } else { 0 };
    assert!(reads.is_superset(&want) && reads.len() <= want.len() + staged, "{} of {} heads of pages", reads.len(), want.len());
    Ok(())
}

/// FP8 weights give the 8B's long prompts the halved attention, one tile at a time: its scores and
/// values are those of heads of 128 channels, over the values the caches hold.
#[test]
fn the_8b_reads_long_prompts_with_the_halved_attention() -> Result<()> {
    for (_, s, mut d) in forms_8b() {
        let ctx = 32_768;
        plan_context(&mut d, ctx)?;
        let gs = graphs_at(&s, &d, program_context(ctx));
        let l = layout::Layout::plan_ctx(&gs, true, ctx, false)?;
        assert_eq!((l.half_attention(), l.paired()), (s.fp8_weights, false));
        assert_eq!(l.kv_row(), if s.fp8_weights { [2048, 1024] } else { [2048, 2048] });
        assert_eq!(l.pinned_kv, 36 * ctx * l.kv_row().iter().sum::<u64>());
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let sram = Arena::sram(48 << 20)?.backing().subspan(14 << 20, step::pages::score_sram(l.geom.heads()))?;
        let forms = commands::Forms::all(l.paged_groups());
        let plan = step::pages::Plan::new(&l, slab, &mut step::Library::unread(), "".as_ref(), l.half_attention().then_some(sram), forms)?;
        reads_every_page_of_every_head(&l, slab, &plan)?;
    }
    Ok(())
}

/// A model whose command pages are counted loads with prompt reuse off, as the command line does
/// by default, and then neither keeps a prompt nor bills one.
#[test]
fn the_8b_plans_with_and_without_prompt_reuse() -> Result<()> {
    let (s, dc) = model_8b();
    for source in [engine::Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(dc) }, engine::Proposals::Plain] {
        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        (cfg.max_ctx, cfg.vision_max_patches) = (KV_CHUNK, 0);
        let mut plan = |slots: u64| -> Result<Vec<(u64, u64)>> {
            cfg.prefix_slots = slots;
            let plans = runtime::plans(&cfg, &s, &source, false, Some(false))?;
            Ok(plans.iter().map(|r| (r.report.total_bytes(), r.report.part_bytes("resident prefix"))).collect())
        };
        let (without, with) = (plan(0)?, plan(1)?);
        assert!(!without.is_empty() && without.iter().all(|p| p.1 == 0) && with.iter().all(|p| p.1 > 0), "{}", source.name());
        assert!(without[0].0 < with[0].0);
        // a card with room for the load alone drops the kept position
        let total = |c: &EngineConfig| -> std::result::Result<u64, String> {
            Ok(runtime::plans(c, &s, &source, false, Some(false)).map_err(|e| e.to_string())?.iter().map(|r| r.report.total_bytes()).max().unwrap())
        };
        cfg.prefix_slots = 0;
        let room = total(&cfg)?;
        cfg.prefix_slots = 1;
        let kept = engine::settle(&cfg, false, || Some(room), total, |_| Ok(0))?;
        assert_eq!((kept.prefix_slots, total(&kept)?), (0, room));
    }
    Ok(())
}

/// At its largest context the 8B keeps and parks conversations, and fits the card with room for
/// them. Without a drafter all it has is in the pinned caches, and a kept
/// position still holds a state (its hidden row).
#[test]
fn the_8b_keeps_and_parks_prompts_at_its_largest_context() -> Result<()> {
    let ctx = 131_072;
    let (s, mut dc) = model_8b();
    plan_context(&mut dc, ctx)?;
    let card = crate::engine::direct_hbm::limit()?;
    for source in [engine::Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(dc) }, engine::Proposals::Plain] {
        let plain = matches!(source, engine::Proposals::Plain);
        let (_, l) = source.layout(&s, ctx, true, true)?;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let live = reuse::live(&l, slab, true)?;
        assert_eq!(live.iter().map(|x| x.bytes()).sum::<u64>(), reuse::state_bytes(&l)?);
        assert_eq!(reuse::state_bytes(&l)? == l.hidden_row(), plain);
        let rows = reuse::rows(&l, slab)?.ok_or("no pinned caches")?;
        assert_eq!((rows.caches.len(), rows.chunks), (2 * s.n_layers as usize, 8));
        assert!(live.iter().all(|a| rows.caches.iter().all(|b| !a.overlaps(*b))));

        let mut cfg = EngineConfig::new("model".into(), "kernels".into());
        (cfg.max_ctx, cfg.vision_max_patches, cfg.direct_tall) = (ctx, 0, Some(true));
        cfg.prefix_slots = 1;
        cfg.park = Some(crate::prefix_park::Config { bytes: 40 << 30, rows: ctx });
        let park = runtime::park_plan(&cfg, &s, &source, false)?.ok_or("nothing parked")?;
        assert!(park.slots > 0);
        (cfg.park, cfg.park_told) = (None, Some((park.slots, park.slot_rows())));
        let total = runtime::plans(&cfg, &s, &source, false, Some(false))?.iter().map(|r| r.report.total_bytes()).max().unwrap();
        assert!(l.bytes + park.bytes() < total && total <= card, "{total}");
    }
    Ok(())
}

// The largest context of BF16 weights with FP8 K/V fits the card alone. Parking and a kept position
// asked for on the command line must not take it away.
#[test]
fn a_context_that_fits_alone_is_never_refused_for_prompt_reuse() -> Result<()> {
    let (mut s, mut dc) = model(false);
    s.kv_dtype = crate::decisions::KvDtype::KvFp8;
    plan_context(&mut dc, 4 * LONG)?;
    let source = engine::Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(dc) };
    let mut cfg = EngineConfig::new("model".into(), "kernels".into());
    (cfg.max_ctx, cfg.vision_max_patches, cfg.prefix_slots, cfg.prefix_cache_asked) = (4 * LONG, 0, 1, true);
    cfg.park = Some(crate::prefix_park::Config { bytes: 15 << 30, rows: 100_000 });
    let park = |c: &EngineConfig| runtime::park_plan(c, &s, &source, false).map_err(|e| e.to_string());
    let plan = |c: &EngineConfig| {
        let told = EngineConfig { park: None, park_told: park(c)?.map(|p| (p.slots, p.slot_rows())), ..c.clone() };
        let plans = runtime::plans(&told, &s, &source, false, None).map_err(|e| e.to_string())?;
        Ok(plans.iter().map(|r| r.report.total_bytes()).max().unwrap())
    };
    let card = crate::engine::direct_hbm::limit()?;
    assert!(plan(&EngineConfig { direct_tall: Some(false), park: None, ..cfg.clone() })? > card, "the position does not fit");
    let c = engine::settle(&cfg, false, || Some(card), plan, |c| Ok(park(c)?.map_or(0, |p| p.slots)))?;
    assert_eq!((c.direct_tall, c.prefix_slots), (Some(false), 0));
    assert!(park(&c)?.is_none() && plan(&c)? <= card);
    // parking whose copies leave the programs no command pages is left out alone
    let small = EngineConfig { max_ctx: LONG, ..cfg };
    let c = engine::settle(&small, true, || Some(100), |c| if c.park.is_some() { Err("no command pages".into()) } else { Ok(90) }, |_| Ok(1))?;
    assert_eq!((c.park, c.prefix_slots), (None, 1));
    Ok(())
}
fn settles(fp8: bool, kv8: bool, ctx: u64) -> Result<()> {
    let (mut s, mut dc) = model(fp8);
    if kv8 {
        s.kv_dtype = crate::decisions::KvDtype::KvFp8;
    }
    plan_context(&mut dc, ctx)?;
    let source = engine::Proposals::Drafter { draft: "draft".into(), block: Drafter::DSpine(dc) };
    let mut cfg = EngineConfig::new("model".into(), "kernels".into());
    (cfg.max_ctx, cfg.prefix_slots, cfg.vision_max_patches) = (ctx, 1, 0);
    let made = std::cell::RefCell::new(std::collections::BTreeMap::new());
    let plan = |c: &EngineConfig| {
        let key = (c.direct_tall, c.prefix_slots);
        if let Some(&n) = made.borrow().get(&key) {
            return Ok(n);
        }
        let plans = runtime::plans(c, &s, &source, false, None).map_err(|e| e.to_string())?;
        let n = plans.iter().map(|r| r.report.total_bytes()).max().unwrap();
        made.borrow_mut().insert(key, n);
        Ok(n)
    };
    let need = |tall: bool, slots: u64| {
        plan(&EngineConfig { direct_tall: Some(tall), prefix_slots: slots, ..cfg.clone() }).unwrap()
    };
    let settle = |asked: bool, card: Option<u64>| {
        let c = EngineConfig { prefix_cache_asked: asked, ..cfg.clone() };
        let c = engine::settle(&c, fp8, || card, plan, |_| unreachable!()).unwrap();
        (c.direct_tall.unwrap(), c.prefix_slots)
    };
    let marks = [need(fp8, 0), need(fp8, 1), need(true, 0), need(true, 1)];
    assert!(fp8 || marks.windows(2).all(|w| w[0] < w[1]), "{marks:?}");
    for card in marks.into_iter().flat_map(|m| [m - 1, m]).filter(|&c| c >= marks[0]) {
        let at = format!("fp8 {fp8} kv8 {kv8} {ctx}: {card} of {marks:?}");
        let tall = fp8 || card >= marks[2];
        let kept = card >= if tall { marks[3] } else { marks[1] };
        assert_eq!(settle(false, Some(card)), (tall, u64::from(kept)), "{at}");
        assert!(need(tall, u64::from(kept)) <= card, "{at}");
        // (asked for on the command line, a position comes before the tiles, and after the context)
        let tall = fp8 || card >= if card >= marks[1] { marks[3] } else { marks[2] };
        let kept = card >= if tall { marks[3] } else { marks[1] };
        assert_eq!(settle(true, Some(card)), (tall, u64::from(kept)), "{at}");
    }
    assert_eq!(settle(false, None), (fp8, 1), "an unknown card");
    // programs that do not fit the command arena leave the tiles out, whatever the memory
    let full = engine::settle(&cfg, fp8, || Some(u64::MAX), |c| {
        if c.direct_tall == Some(true) && !fp8 { Err("no command pages".into()) } else { plan(c) }
    }, |_| unreachable!())?;
    assert_eq!((full.direct_tall, full.prefix_slots), (Some(fp8), 1));
    // parking that was asked for keeps every slot it has without the tiles
    if (fp8, kv8, ctx) != (false, false, 131_072) {
        return Ok(());
    }
    let card = crate::engine::direct_hbm::limit()?;
    let mut seen = [false; 2];
    for (gib, chunks) in [(2, 1), (40, 5), (40, 7)] {
        let park = crate::prefix_park::Config { bytes: gib << 30, rows: chunks * 16_384 };
        let cfg = EngineConfig { park: Some(park), ..cfg.clone() };
        let made = std::cell::RefCell::new(std::collections::BTreeMap::new());
        let both = |c: &EngineConfig| -> engine::Reply<[u64; 2]> {
            let key = (c.direct_tall, c.prefix_slots);
            if let Some(&x) = made.borrow().get(&key) {
                return Ok(x);
            }
            let park = runtime::park_plan(c, &s, &source, false).map_err(|e| e.to_string())?;
            let told = EngineConfig { park: None, park_told: park.map(|p| (p.slots, p.slot_rows())), ..c.clone() };
            let plans = runtime::plans(&told, &s, &source, false, None).map_err(|e| e.to_string())?;
            let x = [plans.iter().map(|r| r.report.total_bytes()).max().unwrap(), park.map_or(0, |p| p.slots)];
            made.borrow_mut().insert(key, x);
            Ok(x)
        };
        let (bytes, parked) = (|c: &EngineConfig| Ok(both(c)?[0]), |c: &EngineConfig| Ok(both(c)?[1]));
        let slots = |tall: bool| parked(&EngineConfig { direct_tall: Some(tall), ..cfg.clone() });
        let [without, with]: [u64; 2] = [slots(false)?, slots(true)?];
        let c = engine::settle(&cfg, fp8, || Some(card), bytes, parked)?;
        assert_eq!((c.direct_tall, c.prefix_slots), (Some(with == without), 1), "{gib} GiB of {chunks} chunks: {with} of {without}");
        assert_eq!(parked(&c)?, without);
        assert!(without > 0 && bytes(&c)? <= card);
        seen[usize::from(with == without)] = true;
    }
    assert_eq!(seen, [true; 2], "both outcomes");
    Ok(())
}

/// Every input of every layer's products is still there after the section that writes it, for a
/// model with recurrent layers and one without, on one page of positions and on several.
#[test]
fn the_prompt_programs_leave_every_calibration_site() -> Result<()> {
    for s in [model(false).0, model_8b().0, model_35b(false)] {
        for ctx in [KV_CHUNK, 2 * KV_CHUNK] {
            let gs = seed_graphs(&s, program_context(ctx));
            let l = layout::Layout::plan_seed_ctx(&gs, false, ctx, false)?;
            let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
            for (t, g) in gs.iter().filter(|(t, _)| matches!(t, 64 | 128)) {
                let v = l.bind(slab, *t, false)?;
                let parts = step::lower(g, v, &mut step::Library::unread(), "".as_ref(), false)?;
                let sites = step::sites::sites(g, v, &parts, &s)?;
                assert_eq!(sites.len(), parts.len());
                let names: std::collections::BTreeSet<_> = sites.iter().flatten().map(|x| x.name.as_str()).collect();
                assert_eq!((names.len(), sites.iter().flatten().count()), (4 * s.n_layers as usize, 4 * s.n_layers as usize));
                // one section for the whole prompt would have written over the early layers
                let whole = &parts[..1];
                assert!(step::sites::sites(g, v, whole, &s).err().unwrap().to_string().contains("writes over"));
            }
        }
    }
    Ok(())
}

#[test]
fn q3_calibration_rechecks_source_and_planned_blocks_before_upload() {
    use crate::engine::{fp8_pack::Q3Source, test_dir::TestDir};
    use std::fs;
    let dir = TestDir::new("q3_calibration");
    let other = TestDir::new("q3_other");
    for (root, weights) in [(&dir, b"first"), (&other, b"other")] {
        fs::write(root.join("config.json"), "{}").unwrap();
        fs::write(root.join("model.safetensors"), weights).unwrap();
    }
    let path = dir.join("act.txt");
    let mut cfg = EngineConfig::new(dir.to_path_buf(), "kernels".into());
    cfg.fp8_act = Some(path.clone());
    let mut spec = model(true).0;
    let text: String = (0..spec.n_layers).flat_map(|l| {
        ["h", "core", "h2", "m"].map(move |s| format!("L{l}_{s} 2 30 1\n"))
    }).collect();
    fs::write(&path, &text).unwrap();
    let scales = stream::upload_scales(&cfg, &spec).unwrap();
    let source = Q3Source::of(&dir).unwrap();
    source.store(&dir, &path, &scales, &Default::default(), "token ids").unwrap();
    assert_eq!(stream::upload_scales(&cfg, &spec).unwrap(), scales);
    let tagged = fs::read_to_string(&path).unwrap();
    for header in ["# qwen3-direct-source", "# qwen3-direct-source bad"] {
        fs::write(&path, format!("{header}\n{text}")).unwrap();
        assert!(stream::upload_scales(&cfg, &spec).is_err());
    }
    fs::write(&path, tagged.repeat(2)).unwrap();
    assert!(stream::upload_scales(&cfg, &spec).is_err());
    Q3Source::of(&other).unwrap().store(&other, &path, &scales, &Default::default(), "token ids").unwrap();
    assert!(stream::upload_scales(&cfg, &spec).unwrap_err().contains("different checkpoint"));
    let kept = ["L0_m".to_string()].into();
    source.store(&dir, &path, &scales, &kept, "token ids").unwrap();
    assert!(stream::upload_scales(&cfg, &spec).unwrap_err().contains("BF16 sites"));
    spec.bf16_sites.insert("L0_h2".into());
    assert!(stream::upload_scales(&cfg, &spec).is_ok());
}
