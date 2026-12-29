//! Qwen4 Direct block transport. The child owns device state, the parent
//! owns the checkpoint and any training samples. Only token IDs cross here.
use super::*;
use crate::engine::shared::spec::{SpecConfig, SpecMethod};
use crate::engine::direct_owner;
use crate::prompt_store;
use crate::verified::VisDevice;

pub(super) const REFINE: u8 = 31;
/// The proposer word of an owner without a drafter or a seed (0: DFlash2, else a seed's width).
const ALONE: u64 = u64::MAX;

// TODO(rusty-bends-overhaul): both endpoints agree on one target context,
// one count of kept prompt positions (the parent's memory plan), one weight format with its
// table and code cache, one seed width, an external model or neither, and the same optional
// host tower.
pub(super) fn open(w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
    w.send(cfg.max_ctx)?;
    w.send(decode::prefix_slots(cfg))?;
    let (slots, rows) = cfg.park_told.unwrap_or_default();
    w.send(slots)?;
    w.send(rows)?;
    send_vision(w, cfg)?;
    direct_owner::send_weight_files(w, cfg, cfg.precision, crate::core::kv_cache::word(cfg.kv_dtype, cfg.kv_fp8_values))?;
    send_store(w, cfg)?;
    send_ple_tier(w, cfg)?;
    send_steer(w, cfg)?;
    w.send(cfg.hbm_limit_bytes.unwrap_or(0))?;
    match cfg.spec.as_ref().map(|s| (&s.method, &s.draft_k)) {
        None => w.send(ALONE),
        Some((SpecMethod::DFlash2 { draft_model }, _)) => {
            w.send(0)?;
            w.path(draft_model)
        }
        Some((SpecMethod::DFusion, k)) => w.send(k.first().copied().unwrap_or(7)),
        _ => Err(bad("invalid Qwen4 Direct proposer")),
    }
}

// TODO(rusty-bends-overhaul): both endpoints plan the same encoder: its device, its largest image
// and the image tokens of a request.
pub(super) fn send_vision(w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
    w.send(cfg.vision_max_patches)?;
    w.send(cfg.vision_max_tokens)?;
    w.tag((cfg.vision_device == VisDevice::VisCard) as u8)?;
    w.send(cfg.vision_host_budget_bytes)
}

pub(super) fn recv_vision(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    cfg.vision_max_patches = w.recv()?;
    cfg.vision_max_tokens = w.recv()?;
    cfg.vision_device = if w.flag()? { VisDevice::VisCard } else { VisDevice::VisHost };
    cfg.vision_host_budget_bytes = w.recv()?;
    Ok(())
}

pub(super) fn send_store(w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
    let (dir, save, limit, bits) = prompt_store::to_frame(cfg.prompt_store.as_ref());
    w.path(&dir)?;
    w.send(save)?;
    w.send(limit)?;
    w.send(u64::from(bits))
}

pub(super) fn recv_store(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    cfg.prompt_store = prompt_store::from_frame((w.recv_path()?, w.recv()?, w.recv()?, w.recv()? as u8));
    Ok(())
}

fn send_ple_tier(w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
    crate::engine::qwen4_ple_tier::PleTier::write_worker_cfg(
        w,
        cfg.ple_tier,
        cfg.ple_prefix_reserve,
        |l, b| l.tag(b),
        |l, n| l.send(n),
    )
}

fn recv_ple_tier(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    let (tier, reserve) = crate::engine::qwen4_ple_tier::PleTier::read_worker_cfg(
        w,
        |l| l.flag(),
        |l| l.recv(),
    )?;
    cfg.ple_tier = tier;
    cfg.ple_prefix_reserve = reserve;
    Ok(())
}

fn send_steer(w: &mut Link, cfg: &EngineConfig) -> io::Result<()> {
    match &cfg.steer_file {
        Some(src) => {
            w.tag(1)?;
            w.path(&src.path)?;
            match &src.model {
                Some(m) => {
                    w.tag(1)?;
                    w.text(m.as_bytes())?;
                }
                None => w.tag(0)?,
            }
        }
        None => w.tag(0)?,
    }
    Ok(())
}

fn recv_steer(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    cfg.steer_file = if w.flag()? {
        let path = w.recv_path()?;
        let model = if w.flag()? {
            Some(w.reason()?)
        } else {
            None
        };
        Some(crate::steer::Source { path, model })
    } else {
        None
    };
    Ok(())
}

pub(super) fn configure(w: &mut Link, cfg: &mut EngineConfig) -> io::Result<()> {
    let limit = w.recv()?;
    if !(4096..=1_048_576).contains(&limit) || !limit.is_multiple_of(4096) {
        return Err(bad("invalid Direct replay context"));
    }
    cfg.max_ctx = limit;
    cfg.prefix_slots = w.recv()?;
    if cfg.prefix_slots > crate::engine::direct_prefix::MAX_SLOTS {
        return Err(bad("invalid Direct prefix positions"));
    }
    let park = (w.recv()?, w.recv()?);
    if (park.0 == 0) != (park.1 == 0) || park.1 > limit {
        return Err(bad("invalid worker prefix parking"));
    }
    cfg.park_told = Some(park);
    recv_vision(w, cfg)?;
    direct_owner::recv_weight_files(w, cfg)?;
    recv_store(w, cfg)?;
    recv_ple_tier(w, cfg)?;
    recv_steer(w, cfg)?;
    let hbm_cap = w.recv()?;
    cfg.hbm_limit_bytes = (hbm_cap > 0).then_some(hbm_cap);
    cfg.spec = match w.recv()? {
        ALONE => None,
        0 => Some(SpecConfig {
            method: SpecMethod::DFlash2 {
                draft_model: w.recv_path()?,
            },
            draft_k: vec![],
        }),
        k @ (1 | 3 | 7) => Some(SpecConfig {
            method: SpecMethod::DFusion,
            draft_k: vec![k],
        }),
        _ => return Err(bad("invalid DFusion seed width")),
    };
    Ok(())
}

// TODO(rusty-bends-overhaul): a refinement frame can only describe the
// next block. Both endpoints check the width, anchor and all IDs before use.
fn valid(ids: &[i32], anchor: Option<&i32>, k: u64) -> bool {
    matches!(ids.len(), 2 | 4 | 8)
        && (k == u64::MAX || k == (ids.len() - 1) as u64)
        && ids.first() == anchor
        && ids.iter().all(|&id| id >= 0 && (id as usize) < VOCAB)
}

impl Remote {
    pub(in crate::engine) fn refine_block(
        &self,
        ids: &mut [i32],
        step: u64,
    ) -> io::Result<()> {
        if !valid(ids, ids.first(), u64::MAX) {
            return Err(bad("invalid Qwen4 proposal"));
        }
        let mut w = self.link()?;
        w.tag(REFINE)?;
        w.send(step)?;
        w.ids(ids)?;
        w.flush()?;
        match w.code()? {
            REFINE => (),
            ERROR => return Err(bad(&w.reason()?)),
            _ => return Err(bad("missing Qwen4 DFusion reply")),
        }
        let next = w.recv_ids(ids.len())?;
        if !valid(&next, ids.first(), (ids.len() - 1) as u64) {
            return Err(bad("invalid Qwen4 DFusion reply"));
        }
        ids.copy_from_slice(&next);
        Ok(())
    }
}

pub(super) fn respond(
    w: &mut Link,
    tap: &crate::dfusion::Tap,
    step: u64,
    pin: u64,
    anchor: Option<&i32>,
) -> io::Result<Vec<i32>> {
    let begin = Instant::now();
    let requested = w.recv()?;
    let mut ids = w.recv_ids(8)?;
    if requested != step || !tap.wants(step) || !valid(&ids, anchor, pin) {
        return Err(bad("out-of-order or invalid DFusion block"));
    }
    if let Err(why) = tap.block_proposals(&mut ids, VOCAB as u32, step) {
        w.error(ERROR, &why)?;
        return Err(bad(&why));
    }
    w.tag(REFINE)?;
    w.ids(&ids)?;
    w.flush()?;
    tap.charge(begin.elapsed());
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::fp8_graph::WeightPrecision;
    use crate::prompt_store::SaveAt;

    fn socket() -> (Link, Link) {
        let (a, b) = UnixStream::pair().unwrap();
        (Link::new(a).unwrap(), Link::new(b).unwrap())
    }

    #[test]
    fn opening_a_long_context_worker_preserves_vision_and_proposal_mode() -> io::Result<()> {
        for k in [0, 1, 3, 7, ALONE] {
            let (mut parent, mut child) = socket();
            let mut cfg = EngineConfig::new("model".into(), "kernels".into());
            cfg.max_ctx = 1_048_576;
            // the kept prompt positions the parent planned, clamped as it plans them
            cfg.prefix_slots = [0, 1, 8, 400][k as usize % 4];
            cfg.park_told = [None, Some((2, 8192)), Some((0, 0))][k as usize % 3];
            let save = [None, Some(SaveAt::Last), Some(SaveAt::Row(9)), None][k as usize % 4];
            cfg.prompt_store = (k != 0).then(|| prompt_store::Config { dir: "/prompts".into(), save, limit: 7 << 30, any_build: k == 1, ends: false });
            cfg.vision_max_patches = 8192;
            cfg.vision_max_tokens = 1024;
            cfg.vision_host_budget_bytes = 1 << 30;
            cfg.vision_device = if k == 1 { VisDevice::VisCard } else { VisDevice::VisHost };
            cfg.spec = (k != ALONE).then(|| if k == 0 {
                SpecConfig {
                    method: SpecMethod::DFlash2 {
                        draft_model: "draft".into(),
                    },
                    draft_k: vec![],
                }
            } else {
                SpecConfig {
                    method: SpecMethod::DFusion,
                    draft_k: vec![k],
                }
            });
            // the format the parent planned, with the files its load reads
            cfg.precision = [WeightPrecision::Auto, WeightPrecision::Fp8, WeightPrecision::HybridMoeFp8, WeightPrecision::Bf16][k as usize % 4];
            if k == 5 {
                cfg.precision = WeightPrecision::Fp8All;
            }
            if k % 4 != 3 && k != 0 {
                cfg.fp8_act = Some("scales".into());
                cfg.fp8_cache = Some("codes".into());
            }
            cfg.ple_tier = match k {
                0 => None,
                1 => Some("nvme".parse().unwrap()),
                3 => Some("ram:8g,nvme".parse().unwrap()),
                7 => Some("ram".parse().unwrap()),
                _ => Some("auto".parse().unwrap()),
            };
            cfg.ple_prefix_reserve = (k != 0 && k != ALONE).then(|| k * (1 << 30));
            cfg.steer_file = match k {
                0 => Some(crate::steer::Source { path: "patch.json".into(), model: None }),
                3 => Some(crate::steer::Source { path: "patch.json".into(), model: Some("qwen4".into()) }),
                _ => None,
            };
            cfg.hbm_limit_bytes = (k != 0 && k != ALONE).then(|| (48 + k) << 30);
            open(&mut parent, &cfg)?;
            parent.flush()?;
            let mut worker = EngineConfig::new("model".into(), "kernels".into());
            configure(&mut child, &mut worker)?;
            assert_eq!(worker.max_ctx, cfg.max_ctx);
            assert_eq!(worker.ple_tier, cfg.ple_tier);
            assert_eq!(worker.ple_prefix_reserve, cfg.ple_prefix_reserve);
            assert_eq!(worker.hbm_limit_bytes, cfg.hbm_limit_bytes);
            assert_eq!(
                worker.steer_file.as_ref().map(|s| (&s.path, &s.model)),
                cfg.steer_file.as_ref().map(|s| (&s.path, &s.model)),
            );
            let format = if k == 0 { WeightPrecision::Bf16 } else { cfg.precision };
            assert!(worker.precision == format);
            assert_eq!((&worker.fp8_act, &worker.fp8_cache), (&cfg.fp8_act, &cfg.fp8_cache));
            assert_eq!(worker.prefix_slots, decode::prefix_slots(&cfg));
            assert_eq!(decode::prefix_slots(&worker), decode::prefix_slots(&cfg));
            assert_eq!(worker.park_told, Some(cfg.park_told.unwrap_or_default()));
            assert_eq!(worker.prompt_store, cfg.prompt_store);
            assert_eq!(worker.vision_max_patches, 8192);
            assert_eq!(worker.vision_max_tokens, 1024);
            assert_eq!(worker.vision_host_budget_bytes, 1 << 30);
            assert_eq!(worker.vision_device, cfg.vision_device);
            assert_eq!(worker.spec.is_none(), k == ALONE);
            let Some(spec) = worker.spec else { continue };
            assert_eq!(spec.draft_k, cfg.spec.unwrap().draft_k);
            match spec.method {
                SpecMethod::DFusion => assert_ne!(k, 0),
                SpecMethod::DFlash2 { draft_model } => {
                    assert_eq!(draft_model, Path::new("draft"));
                    assert_eq!(k, 0);
                }
                _ => panic!("wrong worker proposal source"),
            }
        }
        // a child refuses more kept positions than a Direct engine keeps
        let (mut parent, mut child) = socket();
        parent.send(4096)?;
        parent.send(crate::engine::direct_prefix::MAX_SLOTS + 1)?;
        parent.flush()?;
        let mut worker = EngineConfig::new("model".into(), "kernels".into());
        assert!(configure(&mut child, &mut worker).is_err());
        Ok(())
    }

    #[test]
    fn adaptive_refinement_rejects_stale_frames_and_checks_the_committed_anchor() -> io::Result<()>
    {
        let (mut parent, mut child) = socket();
        let tap = crate::dfusion::Tap::new(None, None, 1, Default::default());
        tap.committed(&[17], 0);
        for (step, t) in [8, 4, 2].into_iter().enumerate() {
            let mut ids = vec![23; t];
            ids[0] = 17;
            child.send(step as u64)?;
            child.ids(&ids)?;
            child.flush()?;
            assert_eq!(
                respond(&mut parent, &tap, step as u64, u64::MAX, Some(&17))?,
                ids
            );
            assert_eq!(child.code()?, REFINE);
            assert_eq!(child.recv_ids(8)?, ids);
            tap.committed(&[23, 17], t - 1);
        }
        child.send(1)?;
        child.ids(&[17, 18])?;
        child.flush()?;
        assert!(respond(&mut parent, &tap, 3, 1, Some(&17)).is_err());
        Ok(())
    }

    #[test]
    fn refined_inputs_preserve_the_anchor_and_fixed_or_adaptive_width() {
        for t in 0..=17 {
            let mut inputs = vec![111; t];
            for k in [0, 1, 3, 7, u64::MAX] {
                let ok = matches!(t, 2 | 4 | 8) && (k == u64::MAX || k + 1 == t as u64);
                assert_eq!(valid(&inputs, Some(&111), k), ok);
                assert!(!valid(&inputs, Some(&112), k));
            }
            if let Some(last) = inputs.last_mut() {
                *last = VOCAB as i32;
                assert!(!valid(&inputs, Some(&111), u64::MAX));
            }
        }
    }
}
