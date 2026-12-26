//! The instruction windows of a step, by its launches (`direct_windows`).
use super::*;
use crate::engine::direct_windows::{Order, Windows};

/// The windows that the kernels of `ops` share.
// TODO(rusty-bends-overhaul): a launch and the kernel that is staged for it name the same text.
pub(super) fn pack<'w>(ops: impl IntoIterator<Item = &'w Work>, auth: &Auth<'_>) -> Result<Windows> {
    let (mut kernels, mut launches) = (BTreeMap::new(), vec![]);
    for op in ops {
        let Work::Kernel(p, _, _) = op else { continue };
        let text = p.spec.text_sha384;
        if auth.texts.get(p.file) != Some(&text) {
            return Err(format!("a launch of another text than that of {}", p.file).into());
        }
        kernels.entry(text).or_insert(&auth[p.file]);
        launches.push((text, p.space));
    }
    let mut order = Order::default();
    order.program(launches)?;
    Windows::pack(&kernels, &order)
}

/// The kernels of `auth` that share a window, each with the number of its window.
pub(super) fn entries<'a>(windows: &'a Windows, auth: &'a Auth<'a>) -> Result<BTreeMap<&'static str, (usize, Authenticated<'a>)>> {
    let mut shared = BTreeMap::new();
    for (&name, k) in auth.iter() {
        if let Some(place) = windows.entry(&auth.texts[name], k)? {
            shared.insert(name, place);
        }
    }
    Ok(shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn packed_entry_accepts_the_measured_step_on_both_parities() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let r = std::env::var("GAUDIUM_KERNELS").unwrap();
        let a = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
            .unwrap()
            .backing();
        for t in [1, 2, 4, 8, 32, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            let lib = proof(&p, Path::new(&r), false).unwrap();
            let auth = lib
                .authenticate(rows::Rows::new(t.min(8) as u32).unwrap())
                .unwrap();
            let model = a.subspan(0, p.layout.bytes()).unwrap();
            let scratch = a.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = a.subspan(98 << 30, line_bytes(t)).unwrap();
            let storage = a.subspan(99 << 30, ROUTES).unwrap();
            let mut last = None;
            for odd in [false, true] {
                let mut seq = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(storage)
                .unwrap();
                let plan = pack(&seq.ops, &auth).unwrap();
                let map = entries(&plan, &auth).unwrap();
                if let Some(prev) = last.replace(plan.shared().clone()) {
                    assert_eq!(&prev, plan.shared())
                }
                eprintln!(
                    "window t={t} odd={odd} grouped={}/{} windows={}",
                    map.len(),
                    auth.len(),
                    plan.len()
                );
                assert!(map.len() > plan.len() + 8);
                if let Some(Work::Kernel(p, _, _)) =
                    seq.ops.iter_mut().find(|x| matches!(x, Work::Kernel(..)))
                {
                    p.spec.text_sha384[0] ^= 255;
                }
                assert!(pack(&seq.ops, &auth).is_err());
            }
        }
    }
}
