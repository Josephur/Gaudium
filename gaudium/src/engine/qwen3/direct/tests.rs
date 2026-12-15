use super::*;
use crate::engine::{GenParams, GenReport};
use g2cf_exec::arena::{Arena, CACHE_LINE};

fn model(fp8: bool) -> (ModelSpec, DSpineCfg) {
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
        let (_, expected) = runtime::memory(&l, 0)?;
        let report = engine::report(&l, 0, expected)?;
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
        let mut l = layout::Layout::build(&gs).unwrap();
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
        let (base, ledger) = runtime::memory(&l, 0).unwrap();
        let (nic, more) = runtime::memory(&l, 1_918_976).unwrap();
        assert_eq!(&ledger[..4], &more[..4]);
        assert_eq!(base.hbm_bytes, l.bytes);
        assert_eq!(nic.hbm_bytes, (l.bytes + 1_918_976).next_multiple_of(4096));
        assert_eq!(more[4] - ledger[4], nic.hbm_bytes - base.hbm_bytes);
        for (extra, expected) in [(0, ledger), (1_918_976, more)] {
            let parts = engine::report(&l, extra, expected).unwrap();
            assert!(parts.unclassified().is_empty());
            assert_eq!(parts.totals(), expected);
            assert_eq!(parts.part_bytes("NIC readouts"), extra);
            assert!(parts.part_bytes("DSpine weights") > 0);
            assert!(parts.part_bytes("target KV") > 0);
            for category in 0..expected.len() {
                let mut wrong = expected;
                wrong[category] += 1;
                assert!(engine::report(&l, extra, wrong).is_err());
            }
        }
        let slab = Arena::hbm(0x1001_6000_8000_0000, l.bytes)
            .unwrap()
            .backing();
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
        assert!(runtime::memory(&l, u64::MAX).is_err());
        l.state_end = l.bytes + 1;
        assert!(runtime::memory(&l, 0).is_err());
    }
}

#[test]
#[ignore = "requires the pinned Direct DSpine objects in GAUDIUM_KERNELS, no card"]
fn authenticated_lowering_for_both_precisions_and_image_handoffs() -> Result<()> {
    let dir = std::env::var("GAUDIUM_KERNELS")?;
    for fp8 in [false, true] {
        let (s, d) = model(fp8);
        let gs = graphs(&s, &d);
        let l = layout::Layout::build(&gs)?;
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
        for (t, g) in gs {
            for odd in [false, true] {
                let views = l.bind(slab, t, odd)?;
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
fn mixed_widths_reserve_the_last_rejected_suffix() {
    let mut p = GenParams {
        max_new: 16,
        ..Default::default()
    };
    let run = |p: &GenParams, n| request_widths(&[15, 7], n, p);
    // The server's sequence budget reserves 128 rows already. Every
    // admitted full-length reply can still verify the widest draft.
    let limit = crate::core::budget::advertised_served_ctx(4096) as usize;
    assert_eq!(run(&p, limit - 16).unwrap(), (vec![15, 7], 16));
    assert_eq!(run(&p, limit - 1).unwrap(), (vec![15, 7], 1));
    assert!(run(&p, limit).is_err());
    assert!(run(&p, 0).is_err());
    assert_eq!(
        request_widths(&[129, 7], limit - 1, &p).unwrap(),
        (vec![7], 1)
    );
    assert!(request_widths(&[129], limit - 1, &p).is_err());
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
