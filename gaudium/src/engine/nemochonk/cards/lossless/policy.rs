//! Optional decode cost policy for otherwise eligible v7 trunk matrices.
//! One decision covers the full physical matrix, including padded and fused rows.
use super::*;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub(crate) struct Selection {
    pub ffn: [u128; 2],
    pub speed: bool,
}

// TODO(rusty-bends-overhaul): charge all tiles, joins and escape pairs before accepting a strict positive saving. Never change K or a single BF16 word.
pub(super) fn profitable(n: u32, k: u32, reserved: u64, traffic: u64) -> Result<bool, String> {
    let tiles = u128::from(n.div_ceil(width(n, k)?));
    let words = u128::from(n) * u128::from(k);
    let raw = words * 2;
    let encoded = u128::from(traffic);
    let base = words * 3 / 2 + 256 * tiles;
    if encoded < base || !(encoded - base).is_multiple_of(8) || traffic > reserved {
        return Err("inconsistent LBF16 tile accounting".into());
    }
    let pairs = (encoded - base) / 8;
    // Screening assumptions, not hardware guarantees. At 1.5 TB/s and
    // 1.5 GHz, a cycle costs 1000 bytes of potential bandwidth. Estimate
    // one third of the 18-bundle vector loop exposed, four cycles per
    // patch, 1000 cycles per launch and 1800 per extra panel boundary.
    let vector = (words * 6).div_ceil(1024 * 24);
    let patch = (pairs * 4).div_ceil(24);
    let fences = tiles * 1000 + (tiles - 1) * 1800;
    Ok(u128::from(reserved) < raw && encoded + 1000 * (vector + patch + fences) < raw)
}

#[test]
fn lbf16_speed_requires_audited_savings_after_patch_and_panel_costs() {
    let decide = |n: u32, k: u32, pairs: u64| {
        let tiles = u64::from(n.div_ceil(width(n, k).unwrap()));
        let base = u64::from(n) * u64::from(k) * 3 / 2 + 256 * tiles;
        profitable(n, k, base + 128 * tiles + 8 * pairs, base + 8 * pairs).unwrap()
    };
    assert!(!decide(128, 3072, 0));
    assert!(decide(3072, 1536, 500));
    assert!(!decide(3072, 1536, 60000));
    assert!(!decide(4096, 3072, 0));
    assert!(profitable(128, 3072, 0, 0).is_err());
    assert!(profitable(128, 3072, 4096, 590080).is_err());
    assert!(profitable(0, 3072, 0, 0).is_err());
}

#[cfg(test)]
pub(super) fn index_empty_tiles(spec: &NemoChonkSpec) {
    let mut index = BTreeMap::new();
    for b in &spec.blocks {
        let mut all = vec![];
        trunk::block(
            spec,
            b,
            Selection::default(),
            &mut LayoutCursor::new(),
            &mut all,
            false,
        )
        .unwrap();
        for e in all {
            let (n, k) = dimensions(&e.tensor).unwrap();
            let tiles = u64::from(n.div_ceil(width(n, k).unwrap()));
            let read = u64::from(n) * u64::from(k) * 3 / 2 + 256 * tiles;
            index.insert(e.tensor.name, (read + tiles * 128, read));
        }
    }
    spec.lossless_sizes.set(Ok(index)).unwrap();
}

#[test]
fn lbf16_speed_is_a_worker_setting_and_retains_physical_raw_slices() {
    use super::super::stage_loader::FormatSettings;
    use crate::engine::nemochonk::spec::tests::{flash_spec_for_tests, nano_spec_for_tests};
    for spec in [nano_spec_for_tests(), flash_spec_for_tests()] {
        let opts = FormatSettings {
            lbf16_trunk: Some("speed".into()),
            ..Default::default()
        };
        let worker = FormatSettings::from_fields(opts.fields().map(str::to_owned));
        assert_eq!(opts, worker);
        assert!(StageFormats::resolve(&spec, worker.vars()).is_err());
        index_empty_tiles(&spec);
        let fmt = StageFormats::resolve(&spec, worker.vars()).unwrap();
        assert!(fmt.raw_ffn.speed && fmt.lbf16_trunk);
        let mut cur = LayoutCursor::new();
        let mut data = vec![];
        let mut views = vec![];
        let mut logical = LayoutCursor::new();
        for b in &spec.blocks {
            trunk::block(&spec, b, fmt.raw_ffn, &mut cur, &mut data, false).unwrap();
            trunk::block(&spec, b, fmt.raw_ffn, &mut logical, &mut views, true).unwrap();
        }
        assert_eq!(data, views);
        assert!(data.iter().any(|e| e.raw));
        assert!(data.iter().any(|e| !e.raw));
        let mut end = 0;
        for e in data {
            assert!(e.dst.offset >= end && e.dst.offset.is_multiple_of(128));
            end = e.dst.offset + e.dst.bytes;
            let full = e.tensor.bytes().unwrap();
            let (reserved, _) = trunk::size(&spec, &e.tensor).unwrap().unwrap();
            assert_eq!(e.dst.bytes, if e.raw { full } else { reserved });
            let mut offset = 0;
            let parts = e.raw_parts(|src, part| {
                assert_eq!(offset, part.offset);
                assert_eq!(part.bytes, src.bytes().unwrap());
                offset += part.bytes;
                Ok(())
            });
            if e.raw {
                let pad = parts.unwrap();
                assert_eq!(pad.offset, offset);
                assert_eq!(offset + pad.bytes, full);
                assert!(pad.bytes == 0 || e.tensor.shape[0] == 128);
            } else {
                assert!(parts.is_err());
            }
        }
        assert!(end <= cur.total_bytes());
    }
}
