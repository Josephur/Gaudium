//! CPU-only matrix work before any worker can acquire its device.
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// One shared host allowance across every worker. The largest job is admitted
/// before any source is materialized. A failure discards the entire manifest.
// TODO(rusty-bends-overhaul): each job has one owner and holds its complete host permit until the transient buffers drop.
pub(super) fn matrices<T: Sync, V: Send>(
    entries: &[T],
    stages: usize,
    cost: impl Fn(&T) -> Result<u64, String>,
    run: impl Fn(&T) -> Result<(String, V), String> + Sync,
) -> Result<BTreeMap<String, V>, String> {
    if entries.is_empty() {
        return Ok(BTreeMap::new());
    }
    let workers =
        crate::engine::direct_load::packing::fair_threads_for_stages(stages)?.min(entries.len());
    let sizes = entries.iter().map(cost).collect::<Result<Vec<_>, _>>()?;
    let budget = Lbf16HostBudget::try_from_host("LBF16 preparation", *sizes.iter().max().unwrap())?;
    let next = AtomicUsize::new(0);
    crate::threads::scope_result(|scope| {
        let mut handles = vec![];
        for _ in 0..workers {
            handles.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, || {
                        let mut batch = vec![];
                        loop {
                            let index = next.fetch_add(1, Ordering::Relaxed);
                            let Some(e) = entries.get(index) else { break };
                            let Some(_permit) = budget.acquire(sizes[index]) else {
                                break;
                            };
                            match run(e) {
                                Ok(item) => batch.push(item),
                                Err(e) => {
                                    budget.cancel();
                                    return Err(e);
                                }
                            }
                        }
                        Ok(batch)
                    })
                    .map_err(|e| format!("LBF16 worker: {e}"))?,
            );
        }
        let mut results = BTreeMap::new();
        for handle in handles {
            for (name, v) in crate::threads::wait(handle).map_err(|_| "LBF16 worker panicked")?? {
                if results.insert(name, v).is_some() {
                    return Err("duplicate LBF16 tensor".into());
                }
            }
        }
        if results.len() != entries.len() {
            return Err("incomplete LBF16 manifest".into());
        }
        Ok(results)
    })
}

#[test]
fn lbf16_parallel_manifest_requires_each_weight_once() {
    let data = (0..70).collect::<Vec<_>>();
    let ok = matrices(&data, 4, |_| Ok(128), |&i| Ok((i.to_string(), i))).unwrap();
    for i in &data {
        assert_eq!(ok[&i.to_string()], *i);
    }
    assert!(matrices(&data, 1, |_| Ok(128), |_| Ok(("same".into(), ()))).is_err());
    assert!(matrices(
        &data,
        1,
        |_| Ok(128),
        |&i| if i == 13 {
            Err("bad".into())
        } else {
            Ok((i.to_string(), ()))
        }
    )
    .is_err());
    assert!(matrices(
        &data,
        1,
        |_| Err("bad dimensions".into()),
        |_| -> Result<(String, ()), String> { unreachable!() }
    )
    .is_err());
}

#[test]
fn lbf16_borrowed_and_fused_sources_have_exact_bytes() {
    let file = std::env::temp_dir().join(format!("nc-source-{}.safetensors", std::process::id()));
    let header = br#"{"w":{"dtype":"BF16","shape":[1,2],"data_offsets":[0,4]}}"#;
    let bytes = [1u8, 2, 3, 4];
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend_from_slice(header);
    data.extend_from_slice(&bytes);
    std::fs::write(&file, data).unwrap();
    let store = SafetensorsStore::open_file(&file).unwrap();
    std::fs::remove_file(file).unwrap();
    let mut t = crate::engine::nemochonk::spec::tests::nano_spec_for_tests().output;
    t.name = "w".into();
    t.shape = vec![1, 2];
    let mut e = trunk::Entry {
        tensor: t.clone(),
        source: vec![t.clone()],
        dst: SpanSlice {
            offset: 0,
            bytes: 4,
        },
        part: 0,
        raw: false,
    };
    let v = source(&store, &e).unwrap();
    assert!(matches!(v, std::borrow::Cow::Borrowed(_)));
    assert_eq!(v.as_ref(), bytes);
    e.source.push(t);
    assert!(source(&store, &e).is_err());
    e.tensor.shape[0] = 3;
    assert_eq!(
        source(&store, &e).unwrap().as_ref(),
        &[1, 2, 3, 4, 1, 2, 3, 4, 0, 0, 0, 0]
    );
    e.source[0].shape[0] = 2;
    assert!(source(&store, &e).is_err());
}
