//! `host_vision` and `inkling2_hbm`: the parts of a slab, what an image needs, and the buffers of a plan.
use super::{alike, near, num, or_none, Reached};
use gaudium_both::both::Dice;
use gaudium_decisions as v;
use gaudium_rattle::safety::slabs::{self, Slab};

#[test]
fn parts_and_buffers_are_the_same() {
    let (mut d, mut seen) = (Dice(0x51ab), Reached::default());
    for _ in 0..60_000 {
        let any = d.below(4) == 0;
        let size = |d: &mut Dice| if any { num(d) } else { d.below(1 << 24) as u64 };
        let [a, b, c, e, f, g, h, i] = [(); 8].map(|_| size(&mut d));
        let (align, page) = ([64, 128, 4096, 0, a][d.below(5)], [4096, 2 << 20, 0, b][d.below(4)]);
        let in_rust = || {
            v::vis_host_slab_layout(a, b, c, e, align, page).map(|slab| {
                let v::VisHostSlab::VisHostSlab(first, norm, q, k, v, cos, sin, strip, merged, row_bytes, rope_bytes, strip_bytes, merged_bytes, raw, mapped) = slab;
                assert_eq!(first, 0);
                Slab { norm, q, k, v, cos, sin, strip, merged, row_bytes, rope_bytes, strip_bytes, merged_bytes, raw, mapped }
            })
        };
        let slab = alike(in_rust, || slabs::slab(a, b, c, e, align, page));
        seen.note("a slab", slab.is_some());
        seen.note("a slab past 64 bits", slab.is_none());
        alike(|| v::vis_host_work_bytes(a, b, c, e, page), || slabs::work_bytes(a, b, c, e, page));
        alike(|| v::vis_host_strip_elems(a, b, c, e, f, g, h, i), || slabs::strip_values(a, b, c, e, f, g, h, i));

        let (reserve, named) = (near(&mut d, b), if d.below(2) == 0 { 0 } else { near(&mut d, c) });
        let budget = alike(|| v::vis_host_budget(named, a, reserve), || slabs::budget(named, a, reserve));
        let need = near(&mut d, budget);
        let taken = alike(|| v::vis_host_admit(need, named, a, reserve), || slabs::admits(need, named, a, reserve));
        seen.note("an image taken", taken);
        seen.note("an image refused", !taken);

        let n = num(&mut d);
        alike(|| or_none(|| v::ikh_buf_bytes(n)).flatten(), || slabs::buffer_bytes(n));
        let plan = alike(|| v::ikh_plan_add(a, n), || slabs::plan_with(a, n));
        seen.note("a plan with a buffer more", plan.is_some());
        seen.note("a plan past 64 bits", plan.is_none());
    }
    seen.each_at_least(500);
}
