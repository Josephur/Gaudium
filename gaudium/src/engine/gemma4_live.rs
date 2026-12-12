//! Host snapshots in natural checkpoint order. Repacking the saved BF16 bytes uses
//! exactly the same permutation and head-norm conversion as initial upload.
use super::{validate_destination, Gemma4Packer, Source};
use crate::engine::EngineConfig;
use crate::synapse::device::{HbmArena, HpuDevice, PinnedBuf};
use crate::weight_patch::{LiveError, Patch, Selection};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

struct Snapshot {
    source: Source,
    original: Vec<u8>,
    addr: u64,
    size: usize,
}

pub(crate) struct Bank {
    patches: Vec<Arc<Patch>>,
    snapshots: BTreeMap<String, Snapshot>,
    prefix: String,
    layers: usize,
    active: Option<String>,
}

type Writes = Vec<(u64, Vec<u8>)>;

impl Bank {
    // TODO(rusty-bends-overhaul): exactly one immutable snapshot per distinct selected
    // interval, including load-time edits. All destinations belong to this load's arena.
    pub(crate) fn prepare(
        packer: &Gemma4Packer,
        cfg: &EngineConfig,
        plan: &BTreeMap<String, u64>,
        addrs: &BTreeMap<String, u64>,
        arena: &HbmArena,
    ) -> Result<Option<Self>, String> {
        if cfg.live_patches.is_empty() {
            return Ok(None);
        }
        let prefix = packer.spec.text_prefix.clone();
        let layers = packer.dims.n_layers;
        let mut wanted = std::collections::BTreeSet::new();
        for patch in &cfg.live_patches {
            wanted.extend(patch.resolve(&prefix, layers)?.into_keys())
        }
        let initial = cfg
            .weight_patch
            .as_ref()
            .map(|p| p.resolve(&prefix, layers))
            .transpose()?
            .unwrap_or_default();
        let mut snapshots = BTreeMap::new();
        let mut total = 0u64;
        for (device, &size) in plan {
            let Ok(source) = packer.source(device) else {
                continue;
            };
            if !wanted.remove(&source.suffix) {
                continue;
            }
            let addr = *addrs.get(device).ok_or("missing weight address")?;
            validate_destination(arena, addr, size)?;
            let raw = packer.raw(&source, true)?;
            total = total
                .checked_add(raw.len() as u64)
                .filter(|n| *n <= 2 << 30)
                .ok_or("live weight snapshots exceed 2 GiB")?;
            let mut original = raw.to_vec();
            if let Some(edits) = initial.get(&source.suffix) {
                for e in edits {
                    e.apply(&mut original, &source.shape, 1.)?
                }
            }
            snapshots.insert(
                source.suffix.clone(),
                Snapshot {
                    source,
                    original,
                    addr,
                    size: size as usize,
                },
            );
        }
        if let Some(missing) = wanted.first() {
            return Err(format!(
                "--allow-runtime-patch: '{missing}' is not a planned decoder weight"
            ));
        }
        let bank = Self {
            patches: cfg.live_patches.clone(),
            snapshots,
            prefix,
            layers,
            active: None,
        };
        for p in &bank.patches {
            bank.render(&Selection {
                name: Some(p.name.clone()),
                strength: 1.,
            })
            .map_err(|e| format!("--allow-runtime-patch '{}': {e}", p.name))?;
        }
        Ok(Some(bank))
    }

    // TODO(rusty-bends-overhaul): the write set is the union of current and next targets.
    // Reconstruct every tensor from its baseline, so changing strength cannot accumulate drift.
    fn render(&self, next: &Selection) -> Result<Writes, String> {
        let resolve = |name: &Option<String>| match name {
            None => Ok(BTreeMap::new()),
            Some(n) => self
                .patches
                .iter()
                .find(|p| &p.name == n)
                .ok_or_else(|| format!("unknown live patch '{n}'"))?
                .resolve(&self.prefix, self.layers),
        };
        let old = resolve(&self.active)?;
        let mut new = resolve(&next.name)?;
        let mut writes = Vec::new();
        for (name, snap) in &self.snapshots {
            let edits = new.remove(name);
            if edits.is_none() && !old.contains_key(name) {
                continue;
            }
            let mut bytes = snap.original.clone();
            for e in edits.into_iter().flatten() {
                e.apply(&mut bytes, &snap.source.shape, next.strength)
                    .map_err(|e| format!("{name}: {e}"))?;
            }
            let packed = snap.source.pack(Cow::Owned(bytes))?.into_owned();
            if packed.len() != snap.size {
                return Err(format!("'{name}' changed size during packing"));
            }
            writes.push((snap.addr, packed));
        }
        if !new.is_empty() {
            return Err("missing weight snapshot".into());
        }
        Ok(writes)
    }

    pub(crate) fn switch(
        &mut self,
        next: &Selection,
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
    ) -> Result<(), LiveError> {
        let writes = self.render(next).map_err(LiveError::Rejected)?;
        let run = || -> Result<(), String> {
            dev.sync_all()
                .map_err(|e| format!("drain before patch: {e}"))?;
            for (addr, bytes) in writes {
                dev.upload_h2d_chunked(&bytes, addr, stage)
                    .map_err(|e| format!("upload patch: {e}"))?;
                let mut offset = 0;
                for chunk in bytes.chunks(stage.len()) {
                    dev.copy_d2h_pinned_sync(addr + offset, stage, chunk.len())
                        .map_err(|e| format!("read back patch: {e}"))?;
                    if &stage.as_slice()[..chunk.len()] != chunk {
                        return Err("patch readback mismatch".into());
                    }
                    offset += chunk.len() as u64;
                }
            }
            Ok(())
        };
        let result = run();
        let drained = dev
            .sync_all()
            .map_err(|e| format!("drain after patch: {e}"));
        result.and(drained).map_err(LiveError::Device)?;
        self.active = next.name.clone();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn switching_and_undo_rebuild_from_the_exact_loaded_bytes() {
        let patch = |name: &str, t: &str| {
            Arc::new(Patch::parse(&format!(r#"{{"format":"gaudium-patch-1","name":"{name}","weights":[{{"op":"scale","value":3,"tensor":"{t}"}}]}}"#)).unwrap())
        };
        let snapshot = |name: &str, addr| Snapshot {
            source: Source {
                suffix: name.to_owned(),
                shape: vec![2],
                layout: super::super::Layout::Plain,
            },
            original: vec![0, 128, 128, 63],
            size: 4,
            addr,
        };
        let mut bank = Bank {
            patches: vec![patch("p", "a"), patch("q", "b")],
            snapshots: BTreeMap::from([
                ("a".into(), snapshot("a", 256)),
                ("b".into(), snapshot("b", 512)),
            ]),
            prefix: "model.".into(),
            layers: 1,
            active: Some("p".into()),
        };
        let p = Selection {
            name: Some("p".into()),
            strength: 0.5,
        };
        let q = Selection {
            name: Some("q".into()),
            strength: 1.,
        };
        let base = vec![0, 128, 128, 63];
        assert_eq!(bank.render(&p).unwrap(), vec![(256, vec![0, 128, 0, 64])]);
        assert_eq!(
            bank.render(&q).unwrap(),
            vec![(256, base.clone()), (512, vec![0, 128, 64, 64])]
        );
        bank.active = q.name;
        assert_eq!(
            bank.render(&Selection::default()).unwrap(),
            vec![(512, base)]
        );
        assert!(bank
            .render(&Selection {
                name: Some("unregistered".into()),
                strength: 1.
            })
            .is_err());
    }
}
