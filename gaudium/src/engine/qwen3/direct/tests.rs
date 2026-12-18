use super::*;
use crate::engine::{GenParams, GenReport};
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

#[test]
fn resident_prefix_is_an_optional_terminal_allocation() -> Result<()> {
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let command_plan = commands::Profile {
            fp8,
            prefix: true,
            images: true,
        }
        .choices()
        .unwrap()
        .last()
        .unwrap()
        .plan;
        let uncached = layout::Layout::plan(&gs, false)?;
        let mut l = layout::Layout::plan(&gs, true)?;
        let saved = &l.fields[snapshot::BACKUP];
        assert_eq!(saved.offset.next_multiple_of(4096), uncached.bytes);
        assert_eq!(saved.bytes, l.state_end - l.weight_bytes + s.hidden * 2);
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
        l.fields.get_mut(snapshot::BACKUP).unwrap().bytes -= CACHE_LINE;
        assert!(clear::reset_end(&l, l.bytes).is_err());
    }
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
        assert_eq!(base.hbm_bytes, l.bytes + step::chunk::storage(l.prompt_rows));
        assert_eq!(
            nic.hbm_bytes,
            (l.bytes + step::chunk::storage(l.prompt_rows) + 1_918_976).next_multiple_of(4096)
        );
        assert_eq!(more[4] - ledger[4], nic.hbm_bytes - base.hbm_bytes);
        for (extra, expected) in [(0, ledger), (1_918_976, more)] {
            let parts = engine::report(&l, extra, expected, command_plan).unwrap();
            assert!(parts.unclassified().is_empty());
            assert_eq!(
                parts.part_bytes("FP32 prompt recurrence"),
                step::chunk::storage(l.prompt_rows)
            );
            assert_eq!(parts.totals(), expected);
            assert_eq!(parts.part_bytes("NIC readouts"), extra);
            assert!(parts.part_bytes("DSpine weights") > 0);
            assert!(parts.part_bytes("target KV") > 0);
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
            let g = super::sampler::graph(t);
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
                    let stages = step::stagger::sections(&g, v, &mut lib, dir.as_ref())?;
                    assert_eq!(stages.len(), step::stagger::STAGES);
                    let work =
                        Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing();
                    assert!(
                        step::stagger::paired(&g, v, Some(work), &mut lib, dir.as_ref()).is_err()
                    );
                    v.native = Some(work);
                    for rhs in [None, Some(work)] {
                        let native = step::stagger::paired(&g, v, rhs, &mut lib, dir.as_ref())?;
                        assert_eq!(native.len(), stages.len());
                        assert!(native
                            .iter()
                            .zip(&stages)
                            .all(|(a, b)| a.has_attention() == b.has_attention()));
                    }
                    assert_eq!(
                        stages.iter().filter(|s| s.has_attention()).count(),
                        2 * (layout::LAYERS / 4)
                    );
                }
            }
            for odd in [false, true] {
                let views = l.bind(slab, t, odd)?;
                if t >= 64 {
                    let mut fast = views;
                    fast.native =
                        Some(Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing());
                    for attention in [Full, Early] {
                        fast.attention = attention;
                        for vis in [false, true] {
                            let parts = step::lower(&g, fast, &mut lib, dir.as_ref(), vis)?;
                            let slow = step::lower(
                                &g,
                                super::layout::Views { attention, ..views },
                                &mut lib,
                                dir.as_ref(),
                                vis,
                            )?;
                            let size = |l: &[step::Section]| {
                                (
                                    l.iter().map(|p| p.len()).sum::<usize>(),
                                    l.iter().map(|p| p.tiles()).sum::<u32>(),
                                )
                            };
                            assert_eq!(
                                size(&parts).0,
                                size(&slow).0 + 48 * (19 + 4 * t as usize / 64)
                            );
                            assert_eq!(size(&parts).1, size(&slow).1 + 48 * (12 + 2 * t / 64));
                        }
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
    assert!(use_shortlist(&[DRAFT_PREFIX - 1, 248_044], &[248_077]));
    assert!(!use_shortlist(&[DRAFT_PREFIX], &[]));
    assert!(!use_shortlist(&[], &[248_043]));
    let mut prompt = vec![DRAFT_PREFIX];
    prompt.extend([3; 95]);
    assert!(!use_shortlist(&prompt, &[]));
    prompt.push(3);
    assert!(use_shortlist(&prompt, &[]));
    let mut reply = vec![DRAFT_PREFIX as i32];
    reply.extend([4; 31]);
    assert!(!use_shortlist(&prompt, &reply));
    reply.push(4);
    assert!(use_shortlist(&prompt, &reply));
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
                        l.pooled(v.name).is_some() || layout::kv(v.name),
                        "reused {}",
                        v.name
                    );
                }
                assert!(x.address() >= slab.address() && y.address() >= slab.address());
                if x.address() < slab.address() + l.weight_bytes {
                    assert_eq!(x, y);
                    assert!(!write);
                }
                if write && v.name.ends_with("_S_out") {
                    assert_eq!(x, late.part(&v.name.replace("_S_out", "_S_in"), v.bytes)?);
                    assert_eq!(y, early.part(&v.name.replace("_S_out", "_S_in"), v.bytes)?);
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
        assert_eq!(l.pinned_kv, 16 << 30);
        assert!(l.fields[snapshot::BACKUP].bytes < 2 << 30);
        assert_eq!(l.fields["L63_vcache"].bytes, 512 << 20);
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

/// Every program a load prepares, lowered in the runtime's order, must fit
/// the code windows its command plan bills. A missing window refuses the
/// whole load, so this covers both precisions, the long and the one-page
/// context, and requests with and without images.
#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn every_staged_kernel_has_a_billed_window() -> Result<()> {
    use commands::{Attention, Group};
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    let dir: &std::path::Path = dir.as_ref();
    let mut short = vec![];
    for (fp8, long, images) in (0..8).map(|m| (m & 1 == 0, m & 2 == 0, m & 4 == 0)) {
        let (s, mut d) = model(fp8);
        if long {
            plan_context(&mut d, LONG)?;
        }
        let gs = graphs(&s, &d);
        let l = layout::Layout::plan(&gs, true)?;
        assert_eq!(l.long(), long);
        let choice = *commands::Profile { fp8, prefix: true, images }.for_context(long)?.last().unwrap();
        let coverage = choice.coverage;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let scratch = Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing();
        let mut sram = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
        let local = long
            .then(|| layout::Local::new(sram.persistent(layout::Local::bytes(fp8), 128)?, fp8))
            .transpose()?;
        let tall = l.prompt_rows > 256;
        let prob = (tall && step::pages::sram_prob())
            .then(|| sram.persistent(step::pages::PROB_SRAM, 128))
            .transpose()?;
        let n = step::pages::values8_bytes(&l);
        let values8 = (n > 0)
            .then(|| Arena::hbm((scratch.address() + scratch.bytes()).next_multiple_of(1 << 21), n))
            .transpose()?
            .map(|a| a.backing());
        let mut lib = step::Library::new();
        for (w, g) in &gs {
            let w = *w;
            if w == 256 {
                for (first, second) in [(fp8, false), (true, true)] {
                    let mut v = l.bind(slab, w, false)?;
                    v.native = first.then_some(scratch);
                    let second = second.then_some(scratch);
                    step::stagger::paired(g, v, second, &mut lib, dir)?;
                    v.attention = Attention::Early;
                    step::stagger::paired(g, v, second, &mut lib, dir)?;
                    if coverage.has(if second.is_some() { Group::Paired2K } else { Group::Tail2K }) {
                        v.attention = Attention::K2;
                        lib.alternative(|lib| step::stagger::paired(g, v, second, lib, dir))?;
                    }
                }
            }
            if w == 512 {
                let mut a = l.bind(slab, w, false)?;
                a.pair = true;
                a.local = local.map(|l| l.rows(w)).transpose()?;
                a.native = Some(scratch);
                let b = layout::Views { odd: true, local: None, ..a };
                for v in [a, b] {
                    lib.alternative(|lib| step::lower(g, v, lib, dir, images))?;
                }
                for v in [a, b] {
                    step::pages::glue(&l, v, &mut lib, dir, prob, values8)?;
                }
            }
            if matches!(w, 1 | 8 | 16) {
                step::lower(&sampler::graph(w), l.bind(slab, w, false)?, &mut lib, dir, false)?;
            }
            for odd in [false, true] {
                for view in [Attention::Full, Attention::Early, Attention::K1, Attention::K2, Attention::K3] {
                    let original = matches!(view, Attention::Full | Attention::Early);
                    if (w == 512 && view != Attention::Full) || !(original || coverage.includes(w, view)) {
                        continue;
                    }
                    let mut v = l.bind(slab, w, odd)?;
                    v.attention = view;
                    if matches!(w, 256 | 512) && view == Attention::Full {
                        v.local = local.map(|l| l.rows(w)).transpose()?;
                        v.native = long.then_some(scratch);
                    }
                    if original {
                        step::lower(g, v, &mut lib, dir, images)?;
                    } else {
                        lib.alternative(|lib| step::lower(g, v, lib, dir, images))?;
                    }
                    if matches!(w, 8 | 16) && view == Attention::Early {
                        v.shortlist = true;
                        step::lower(g, v, &mut lib, dir, images)?;
                    }
                    if matches!(w, 128 | 256) && view == Attention::Early && !odd {
                        v.native = Some(scratch);
                        step::lower(g, v, &mut lib, dir, images)?;
                    }
                }
            }
        }
        if long {
            step::pages::Plan::new(&l, slab, &mut lib, dir, fp8, prob, values8)?;
        }
        let windows = lib.window_kernels()?;
        let billed = choice.plan.footprint().kernel_windows;
        eprintln!("fp8={fp8} long={long} images={images}: {} of {billed} windows", windows.len());
        for w in &windows {
            eprintln!("  {}", w.join(" "));
        }
        if windows.len() > billed {
            short.push(format!("fp8={fp8} long={long} images={images}: {billed} billed for {windows:#?}"));
        }
    }
    assert!(short.is_empty(), "{}", short.join("\n"));
    Ok(())
}

#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn full_context_authenticated_lowering() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    for fp8 in [true, false] {
        let (s, mut d) = model(fp8);
        plan_context(&mut d, LONG)?;
        let gs = graphs(&s, &d);
        let mut l = layout::Layout::plan(&gs, true)?;
        l.split_k0 = true;
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)?.backing();
        let mut lib = step::Library::new();
        let _plan = step::pages::Plan::new(&l, slab, &mut lib, dir.as_ref(), fp8, None, None)?;
        // Probability slots in SRAM after the prompt activations.
        let sram = Arena::sram(48 << 20)?
            .backing()
            .subspan(14 << 20, step::pages::PROB_SRAM)?;
        // And the retained FP8 values after the slab.
        let v8 = step::pages::values8_bytes(&l);
        let values8 = (v8 > 0 && fp8)
            .then(|| Arena::hbm(slab.address() + l.bytes.next_multiple_of(1 << 21), v8))
            .transpose()?
            .map(|a| a.backing());
        if fp8 {
            let plan = step::pages::Plan::new(&l, slab, &mut lib, dir.as_ref(), fp8, Some(sram), values8)?;
            // Every value product of a 512-row resident program reads the
            // retained FP8 values, never the per-program conversion area.
            if let Some(v) = values8 {
                let reads = plan.value_reads(512);
                assert!(!reads.is_empty());
                for (a, n) in reads {
                    assert!(a >= v.address() && a + n <= v.address() + v.bytes(), "{a:#x}+{n}");
                }
            }
        }
        for (t, g) in gs {
            if t == 256 {
                let native = Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing();
                for attention in [
                    commands::Attention::Full,
                    commands::Attention::Early,
                    commands::Attention::K2,
                ] {
                    for both in [false, true] {
                        let mut v = l.bind(slab, t, false)?;
                        v.attention = attention;
                        v.native = (fp8 || both).then_some(native);
                        let paired = step::stagger::paired(
                            &g,
                            v,
                            both.then_some(native),
                            &mut lib,
                            dir.as_ref(),
                        )?;
                        assert_eq!(paired.len(), step::stagger::STAGES);
                    }
                }
            }
            for odd in [false, true] {
                let mut v = l.bind(slab, t, odd)?;
                if matches!(t,256|512) {
                    let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
                    v.local = Some(layout::Local::new(
                        memory.persistent(layout::Local::bytes(fp8), 128)?,
                        fp8,
                    )?.rows(t)?);
                    v.native =
                        Some(Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing());
                }
                let parts = step::lower(&g, v, &mut lib, dir.as_ref(), true)?;
                assert!(!parts.is_empty());
            }
            // Two paired 512-row tiles with their attention glue, as the
            // runtime prepares them.
            if fp8 && t == 512 && layout::pair512() && step::pages::tall_glue() {
                let mut memory = Arena::sram(g2cf_exec::arena::SRAM_BYTES)?;
                let mut a = l.bind(slab, t, false)?;
                a.pair = true;
                a.local = Some(
                    layout::Local::new(memory.persistent(layout::Local::bytes(fp8), 128)?, fp8)?
                        .rows(t)?,
                );
                a.native =
                    Some(Arena::hbm(slab.address() + l.bytes, step::chunk::storage(l.prompt_rows))?.backing());
                let b = layout::Views {
                    odd: true,
                    local: None,
                    ..a
                };
                let mut tiles = vec![];
                for v in [a, b] {
                    let mut parts = step::lower(&g, v, &mut lib, dir.as_ref(), true)?;
                    let calls = parts.iter().map(|p| p.len()).sum::<usize>();
                    let glue = step::pages::glue(&l, v, &mut lib, dir.as_ref(), Some(sram), values8)?;
                    assert_eq!(glue.len(), 16);
                    step::tall::attach(&mut parts, glue)?;
                    // Query scaling (unless the prep does it), page
                    // conversion, page cursors, the staged diagonal page
                    // and fold per layer.
                    let scaling = usize::from(!step::pages::fused_query());
                    let cursors = usize::from(step::pages::device_cursors());
                    let diagonal = usize::from(step::pages::diagonal_pages() && values8.is_some());
                    let added = 16 * (1 + scaling + cursors + usize::from(values8.is_some()) + diagonal);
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
                assert!(step::tall::plan(first, second)?.len() > 32);
                // Glue for an unpaired tile is refused.
                assert!(step::pages::glue(&l, l.bind(slab, t, false)?, &mut lib, dir.as_ref(), Some(sram), values8)
                    .is_err());
            }
        }
    }
    Ok(())
}

