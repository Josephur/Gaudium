//! One synchronized K=0 step supplies the reference in the original Wave slot order.
//! The direct process gets tensor bytes only. No addresses survive device teardown.

use super::super::{Addrs, EngineConfig, ModelFamily, ModelSpec, Q4LoadGraphs, Q4Run, Qwen4Engine};
use super::{combine, EXPERTS as SLOTS, MATRIX, OUT, ROW};
use crate::engine::lm_head::LmHeadPrecision;
use crate::graph::DataType as SynDataType;
use g2cf_mme_desc::{K, N};
use g2cf_proto::mme_indirect::is_valid_user_hbm_va;
use std::path::PathBuf;

const ENV: &str = "GAUDIUM_Q4_CAPTURE_W12";
const BANK_SIZE: usize = 256;
const ROUTE: &str = "L0_rid";
const INPUT: &str = "L0_mw_xg2";
const OUTPUT: &str = "L0_mw_GU";
const ACTIVATION: &str = "L0_mw_ACT";
const DOWN_OUTPUT: &str = "L0_mw_Yb3";
const DOWN_WEIGHT: &str = "L0_EW3";
const WEIGHT: &str = "L0_EW12";

pub(in super::super) struct Capture {
    path: PathBuf,
    hot: Option<super::hot::Schema>,
}

impl Capture {
    pub(in super::super) fn request(
        cfg: &EngineConfig,
        spec: &ModelSpec,
        wave: bool,
        run: Q4Run,
    ) -> Result<Option<Self>, String> {
        let (path, hot) = match (
            std::env::var_os(ENV),
            std::env::var_os("GAUDIUM_Q4_CAPTURE_HOT"),
        ) {
            (None, None) => return Ok(None),
            (Some(path), None) => (path, false),
            (None, Some(path)) => (path, true),
            _ => return Err("choose only one Qwen4 capture mode".into()),
        };
        if path.is_empty() || !Self::supported(cfg, spec, wave, run) {
            return Err(format!("Qwen4 capture requires a file path and a single-lane Qwen4-35B-A3B BF16 Wave MME load without a drafter"));
        }
        Ok(Some(Self {
            path: path.into(),
            hot: hot.then(|| super::hot::Schema::new(spec)).transpose()?,
        }))
    }

    pub(in super::super) fn supported(cfg: &EngineConfig, spec: &ModelSpec, wave: bool, run: Q4Run) -> bool {
        run == Q4Run::Load
            && cfg.spec.is_none()
            && cfg.lanes == 1
            && wave
            && spec.family == ModelFamily::Qwen4Moe
            && !spec.has_fp8_moe()
            && spec.lm_head == LmHeadPrecision::Bf16
            && (
                spec.n_layers,
                spec.hidden,
                spec.moe_intermediate,
                spec.experts_per_tok,
                spec.n_experts,
            ) == (40, K as u64, (N / 2) as u64, SLOTS as u64, BANK_SIZE as u64)
    }

    pub(in super::super) fn expose(&self, mut names: Vec<String>) -> Vec<String> {
        if let Some(hot) = &self.hot {
            names.extend(
                hot.fields
                    .iter()
                    .filter(|(_, f)| !f.kv)
                    .map(|(n, _)| n.clone()),
            );
            return names;
        }
        names.extend([ROUTE, INPUT, OUTPUT, ACTIVATION, DOWN_OUTPUT].map(str::to_owned));
        names.extend(combine::DATA.iter().map(|(name, _, _)| name.to_string()));
        names
    }

    // TODO(rusty-bends-overhaul): Capture reads only complete persistent T=1 tensor spans.
    pub(in super::super) fn validate(&self, g: &Q4LoadGraphs) -> Result<(), String> {
        let tensors = g.step_g.persistent_tensor_specs();
        if let Some(hot) = &self.hot {
            for (name, f) in &hot.fields {
                let buffers = if f.kv { &g.plan.kv } else { &g.plan.scratch };
                if !tensors.iter().any(|(n, t, d, b)| {
                    n == name
                        && *t == f.ty
                        && *d == f.dims
                        && *b == f.bytes
                        && buffers.get(name) == Some(b)
                }) {
                    return Err(format!("incompatible hot projection tensor {name}"));
                }
            }
            return Ok(());
        }
        for (name, ty, dims) in [
            (ROUTE, SynDataType::Int32, &[SLOTS as u64, 1][..]),
            (INPUT, SynDataType::Bf16, &[K as u64, SLOTS as u64][..]),
            (
                ACTIVATION,
                SynDataType::Bf16,
                &[(N / 2) as u64, 1, SLOTS as u64][..],
            ),
            (
                DOWN_OUTPUT,
                SynDataType::Bf16,
                &[K as u64, 1, SLOTS as u64][..],
            ),
            (OUTPUT, SynDataType::Bf16, &[N as u64, 1, SLOTS as u64][..]),
        ] {
            if !tensors.iter().any(|(n, t, d, bytes)| {
                n == name && *t == ty && d == dims && g.plan.scratch.get(name) == Some(bytes)
            }) {
                return Err(format!(
                    "{ENV} missing or incompatible capture tensor {name}"
                ));
            }
        }
        for (i, (name, ty, dims)) in combine::DATA.iter().enumerate() {
            if !tensors.iter().any(|(n, t, d, bytes)| {
                n == name
                    && t == ty
                    && d == dims
                    && *bytes == combine::bytes(i) as u64
                    && g.plan.scratch.get(*name) == Some(bytes)
            }) {
                return Err(format!("{ENV} incompatible combine tensor {name}"));
            }
        }
        if g.plan.weights.get(WEIGHT) != Some(&((BANK_SIZE * MATRIX) as u64))
            || g.plan.weights.get(DOWN_WEIGHT) != Some(&((BANK_SIZE * super::DOWN) as u64))
        {
            return Err(format!("{ENV} requires the full BF16 layer-0 expert bank"));
        }
        Ok(())
    }

    /// The K=0 launch and its token D2H have completed. Reuse the existing staging buffer.
    pub(in super::super) fn save(self, eng: &mut Qwen4Engine) -> Result<(), String> {
        let mut read = |addr, len| -> Result<Vec<u8>, String> {
            eng.dev
                .copy_d2h_pinned_sync(addr, &mut eng.stage_io, len)
                .map_err(|e| format!("{ENV} readback: {e}"))?;
            Ok(eng.stage_io.as_slice()[..len].to_vec())
        };
        let addr = |name, len| span(&eng.addrs, name, len);
        if let Some(hot) = self.hot {
            let mut payload = Vec::with_capacity(hot.bytes());
            for (name, f) in &hot.fields {
                let n = f.bytes as usize;
                payload.extend_from_slice(&read(addr(name, n)?, n)?);
            }
            hot.validate(&payload)?;
            return super::save_private(&self.path, super::hot::MAGIC, &payload, "hot projections");
        }
        let ids = read(addr(ROUTE, SLOTS * 4)?, SLOTS * 4)?;
        let experts = expert_addresses(addr(WEIGHT, BANK_SIZE * MATRIX)?, &ids, MATRIX)?;
        let downs = expert_addresses(
            addr(DOWN_WEIGHT, BANK_SIZE * super::DOWN)?,
            &ids,
            super::DOWN,
        )?;
        let gathered = read(addr(INPUT, SLOTS * ROW)?, SLOTS * ROW)?;
        if !gathered.chunks_exact(ROW).all(|r| r == &gathered[..ROW]) {
            return Err(format!("{ENV} K=0 gather rows disagree"));
        }
        let out_bytes = SLOTS * OUT;
        let output = read(addr(OUTPUT, out_bytes)?, out_bytes)?;
        let mut weights = Vec::with_capacity(SLOTS * MATRIX);
        for addr in experts {
            weights.extend_from_slice(&read(addr, MATRIX)?);
        }
        let mut down = Vec::with_capacity(SLOTS * super::DOWN);
        for addr in downs {
            down.extend_from_slice(&read(addr, super::DOWN)?);
        }
        let act = read(addr(ACTIVATION, SLOTS * super::ACT)?, SLOTS * super::ACT)?;
        let y = read(addr(DOWN_OUTPUT, SLOTS * ROW)?, SLOTS * ROW)?;
        let mut tail = Vec::with_capacity(combine::SIZE);
        for (i, (name, _, _)) in combine::DATA.iter().enumerate() {
            let n = combine::bytes(i);
            tail.extend_from_slice(&read(addr(name, n)?, n)?);
        }
        super::write_capture(
            &self.path,
            [&gathered[..ROW], &weights, &output, &down, &act, &y, &tail],
        )
    }
}

// TODO(rusty-bends-overhaul): Planned readback intervals remain in the owning HBM aperture.
fn span(addrs: &Addrs, name: &str, len: usize) -> Result<u64, String> {
    addrs
        .get(name, false)
        .filter(|&base| {
            len != 0
                && is_valid_user_hbm_va(base)
                && base
                    .checked_add(len as u64 - 1)
                    .is_some_and(is_valid_user_hbm_va)
        })
        .ok_or_else(|| format!("{ENV} missing or invalid HBM span for {name}"))
}

// TODO(rusty-bends-overhaul): Eight distinct router IDs each address one complete EW12 or EW3 matrix.
fn expert_addresses(base: u64, ids: &[u8], bytes: usize) -> Result<[u64; SLOTS], String> {
    if !matches!(bytes, MATRIX | super::DOWN)
        || ids.len() != 4 * SLOTS
        || base.checked_add((BANK_SIZE * bytes) as u64).is_none()
    {
        return Err(format!("{ENV} invalid route or expert bank size"));
    }
    let mut addresses = [0; SLOTS];
    let mut seen = [false; BANK_SIZE];
    for (dst, word) in addresses.iter_mut().zip(ids.as_chunks::<4>().0) {
        let id = u32::from_le_bytes(*word) as usize;
        if id >= BANK_SIZE || seen[id] {
            return Err(format!("{ENV} invalid or duplicate expert ID {id}"));
        }
        seen[id] = true;
        *dst = base + (id * bytes) as u64;
    }
    Ok(addresses)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::qwen4::{tests::spec_35b, Q4LoadMode};

    #[test]
    fn only_live_single_lane_bf16_decode_can_capture() {
        use crate::engine::shared::spec::{SpecConfig, SpecMethod};
        let mut cfg = EngineConfig::new(PathBuf::new(), PathBuf::new());
        let mut spec = spec_35b();
        assert!(Capture::supported(&cfg, &spec, true, Q4Run::Load));
        assert!(!Capture::supported(&cfg, &spec, false, Q4Run::Load));
        assert!(!Capture::supported(&cfg, &spec, true, Q4Run::Launch { card_hbm_bytes: None }));
        spec.fp8_moe_experts = true;
        assert!(!Capture::supported(&cfg, &spec, true, Q4Run::Load));
        spec.fp8_moe_experts = false;
        cfg.lanes = 2;
        assert!(!Capture::supported(&cfg, &spec, true, Q4Run::Load));
        cfg.lanes = 1;
        cfg.spec = Some(SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: PathBuf::new(),
            },
            draft_k: vec![7],
        });
        assert!(!Capture::supported(&cfg, &spec, true, Q4Run::Load));
    }

    #[test]
    fn real_wave_graph_reserves_every_capture_tensor() {
        let capture = Capture {
            path: PathBuf::new(),
            hot: None,
        };
        let mut graph = Q4LoadGraphs::build(
            &spec_35b(),
            &[2],
            Some((&[2], 2048)),
            64,
            4096,
            1,
            true,
            false,
            false,
            false,
            true,
            Q4LoadMode::Plain,
            &[],
            &capture.expose(vec![]),
        )
        .unwrap();
        capture.validate(&graph).unwrap();
        *graph.plan.weights.get_mut(WEIGHT).unwrap() -= 1;
        assert!(capture.validate(&graph).is_err());
        *graph.plan.weights.get_mut(WEIGHT).unwrap() += 1;
        graph.plan.scratch.remove(OUTPUT);
        assert!(capture.validate(&graph).is_err());
    }

    #[test]
    fn hot_capture_checks_the_real_forty_layer_scratch_plan() {
        let capture = Capture {
            path: PathBuf::new(),
            hot: Some(super::super::hot::Schema::new(&spec_35b()).unwrap()),
        };
        let mut graph = Q4LoadGraphs::build(
            &spec_35b(),
            &[2],
            Some((&[2], 2048)),
            64,
            4096,
            1,
            true,
            false,
            false,
            false,
            true,
            Q4LoadMode::Plain,
            &[],
            &capture.expose(vec![]),
        )
        .unwrap();
        capture.validate(&graph).unwrap();
        let kv = graph.plan.kv.remove("L3_ibcache").unwrap();
        assert!(capture.validate(&graph).is_err());
        graph.plan.kv.insert("L3_ibcache".into(), kv);
        graph.plan.scratch.remove("L39_rid");
        assert!(capture.validate(&graph).is_err());
    }

    #[test]
    fn routed_weight_offsets_keep_slot_order_and_reject_bad_ids() {
        let ids = [255u32, 0, 17, 3, 9, 7, 6, 5];
        let mut raw = ids.map(u32::to_le_bytes).concat();
        let mut addrs = Addrs::default();
        let base = 0x1001_6000_0000_0000;
        assert!(span(&addrs, WEIGHT, BANK_SIZE * MATRIX).is_err());
        addrs.weights.insert(WEIGHT.into(), base);
        assert!(span(&addrs, WEIGHT, 0).is_err());
        assert_eq!(span(&addrs, WEIGHT, BANK_SIZE * MATRIX), Ok(base));
        addrs.weights.insert(WEIGHT.into(), 0x1001_60ff_ffff_fff0);
        assert!(span(&addrs, WEIGHT, BANK_SIZE * MATRIX).is_err());
        assert_eq!(
            expert_addresses(base, &raw, MATRIX).unwrap(),
            ids.map(|i| base + i as u64 * MATRIX as u64)
        );
        assert!(expert_addresses(base, &raw[..28], MATRIX).is_err());
        assert!(expert_addresses(u64::MAX, &raw, MATRIX).is_err());
        assert_eq!(
            expert_addresses(base, &raw, super::super::DOWN).unwrap(),
            ids.map(|id| base + id as u64 * super::super::DOWN as u64)
        );
        assert!(expert_addresses(base, &raw, 0).is_err());
        for invalid in [0, 256, u32::MAX] {
            raw[..4].copy_from_slice(&invalid.to_le_bytes());
            assert!(expert_addresses(base, &raw, MATRIX).is_err());
        }
    }
}
