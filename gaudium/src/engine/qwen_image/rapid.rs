//! Offline image Rapid screen. The stock owner, immutable weights and workspace
//! survive between replays. No variant can change a served request.
use super::*;
use std::{sync::atomic::AtomicBool, time::Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Variant {
    Control,
    Flow,
    Vae,
    Both,
}

impl Variant {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "flow" => Ok(Self::Flow),
            "vae" => Ok(Self::Vae),
            "both" => Ok(Self::Both),
            _ => Err("expected flow, vae or both for --rapid-image".into()),
        }
    }
    pub fn flow(self) -> bool {
        matches!(self, Self::Flow | Self::Both)
    }
    pub fn vae(self) -> bool {
        matches!(self, Self::Vae | Self::Both)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Counts {
    pub qkv: usize,
    pub mlp: usize,
    pub patch_rows: usize,
    /// VAE decode stage split in microseconds (profile only, never verified).
    pub vae_pack_us: u128,
    pub vae_upload_us: u128,
    pub vae_prepare_us: u128,
    pub vae_run_us: u128,
    pub vae_download_us: u128,
    pub vae_png_us: u128,
}

impl Counts {
    // TODO(proof #1217): each joined tile completes both shared products and each requested path actually runs.
    fn verify(self, variant: Variant) -> Result<()> {
        // BF16 VAE packing is the served path since #679, so every arm,
        // Control included, must report packed patch rows.
        if self.qkv != self.mlp || (self.qkv > 0) != variant.flow() || self.patch_rows == 0 {
            return Err("image Rapid execution does not match selected variant".into());
        }
        Ok(())
    }
}

pub(super) struct Sample {
    pub counts: Counts,
    pub variant: Variant,
    start: Instant,
    last: Instant,
    condition_us: u128,
    steps: Vec<u128>,
    latent: [u8; 48],
    hash_us: u128,
    capture: Option<Vec<f32>>,
}

impl Sample {
    fn new(variant: Variant) -> Self {
        let start = Instant::now();
        Self {
            variant,
            counts: Counts::default(),
            start,
            last: start,
            condition_us: 0,
            steps: vec![],
            latent: [0; 48],
            hash_us: 0,
            capture: None,
        }
    }
    fn split(&mut self) -> u128 {
        let now = Instant::now();
        let elapsed = now.duration_since(self.last);
        self.last = now;
        elapsed.as_micros()
    }
    pub fn conditioned(&mut self) {
        self.condition_us = self.split();
    }
    pub fn step(&mut self) {
        let us = self.split();
        self.steps.push(us);
    }
    pub fn decoding(&mut self, latent: &[f32]) {
        let start = Instant::now();
        if let Some(dst) = &mut self.capture {
            dst.extend_from_slice(latent);
        } else {
            self.latent = g2cf_proto::crypto::sha384(&crate::engine::rope::row_bytes(latent));
        }
        self.hash_us = start.elapsed().as_micros();
        self.last = Instant::now();
    }
}

// TODO(proof #1217): expose only a complete finite grid before VAE rescaling.
fn checked_latent(sample: &mut Sample, tokens: usize) -> Result<Vec<f32>> {
    sample
        .capture
        .take()
        .filter(|v| v.len() == tokens * Z && v.iter().all(|x| x.is_finite()))
        .ok_or_else(|| "missing, incomplete or non-finite final image latent".to_owned())
}

/// Single-shot CLI diagnostics. File writes happen after device teardown.
pub(super) fn capture(
    model: &Model,
    request: &Request,
    kernels: &Path,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<(Vec<u8>, Vec<f32>)> {
    let prepared = model.prepare(request)?;
    let load = Instant::now();
    let run = |session: &mut ResidentSession<'_>| {
        let load_us = load.elapsed().as_micros();
        let mut sample = Sample::new(Variant::Control);
        sample.capture = Some(Vec::new());
        session.screen = Some(sample);
        let png = session.render(request, prepared, cancel, |step, total, _| {
            eprintln!("image step {step}/{total}");
            Ok(())
        })?;
        let mut sample = session.screen.take().ok_or("missing image sample")?;
        let wall_us = sample.start.elapsed().as_micros();
        let vae_us = sample.split();
        let latent = checked_latent(&mut sample, request.tokens())?;
        let c = sample.counts;
        let vae_host_us = vae_us.saturating_sub(
            c.vae_pack_us
                + c.vae_upload_us
                + c.vae_prepare_us
                + c.vae_run_us
                + c.vae_download_us
                + c.vae_png_us,
        );
        eprintln!(
            "image timing precision={} native_fp8={} load_us={load_us} condition_us={} step_us={:?} capture_us={} vae_png_us={vae_us} vae_pack_us={} vae_upload_us={} vae_prepare_us={} vae_run_us={} vae_download_us={} vae_host_us={vae_host_us} png_us={} wall_us={wall_us}",
            model.precision(), model.native_fp8(), sample.condition_us, sample.steps, sample.hash_us,
            c.vae_pack_us, c.vae_upload_us, c.vae_prepare_us, c.vae_run_us, c.vae_download_us, c.vae_png_us
        );
        Ok((png, latent))
    };
    model.with_resident(
        kernels,
        !request.images.is_empty(),
        &AtomicBool::new(false),
        None,
        cancel,
        run,
    )
}

#[test]
fn final_latent_capture_is_exact_and_checked() {
    let mut s = Sample::new(Variant::Control);
    let mut x = [0.125; Z];
    s.decoding(&x);
    assert!(checked_latent(&mut s, 1).is_err());
    for n in [Z - 1, Z, Z + 1] {
        s.capture = Some(Vec::new());
        s.decoding(&vec![0.125; n]);
        let out = checked_latent(&mut s, 1);
        if n == Z {
            assert_eq!(out.unwrap(), x);
        } else {
            assert!(out.is_err());
        }
    }
    for bad in [f32::NAN, f32::INFINITY] {
        x[4] = bad;
        s.capture = Some(Vec::new());
        s.decoding(&x);
        assert!(checked_latent(&mut s, 1).is_err());
    }
}

struct Render {
    png: Vec<u8>,
    latent: [u8; 48],
    wall_us: u128,
}

// TODO(proof #1217): compare every completed replay to the same control before accepting timing evidence.
fn compare(candidate: Variant, mut run: impl FnMut(Variant) -> Result<Render>) -> Result<Vec<u8>> {
    // Since #679 the BF16 VAE packing is the served path, so a vae-only
    // candidate runs the control's exact programs. It still proves
    // exactness across replays, but must never win or lose on timing
    // noise (#1465). `both` therefore compares only its flow pairing.
    let duplicate = candidate == Variant::Vae;
    let reference = run(Variant::Control)?;
    let mut times = vec![reference.wall_us];
    for variant in [candidate, candidate, Variant::Control] {
        let next = run(variant)?;
        if next.latent != reference.latent || next.png != reference.png {
            return Err(format!(
                "image Rapid mismatch at replay {} ({variant:?}), latent_equal={} png_equal={}",
                times.len() + 1,
                next.latent == reference.latent,
                next.png == reference.png
            ));
        }
        times.push(next.wall_us);
        if !duplicate && times.len() == 2 && next.wall_us * 10 > reference.wall_us * 11 {
            eprintln!("image Rapid verdict=stop-slower exact=true wall_us={times:?}");
            return Ok(reference.png);
        }
    }
    if duplicate {
        eprintln!("image Rapid verdict=duplicate-control exact=true wall_us={times:?}");
        return Ok(reference.png);
    }
    let pass = times[1] * 100 < times[0] * 95 && times[2] * 100 < times[3] * 95;
    eprintln!(
        "image Rapid verdict={} exact=true wall_us={times:?}",
        if pass { "shortlist" } else { "reject" }
    );
    Ok(reference.png)
}

pub(super) fn screen(
    model: &Model,
    request: &Request,
    kernels: &Path,
    candidate: Variant,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Vec<u8>> {
    if kernels.as_os_str().is_empty() {
        return Err("image Rapid requires Direct flow kernels".into());
    }
    // Reject inadmissible requests before the opener. Time a new prepare in each arm.
    drop(model.prepare(request)?);
    let load = Instant::now();
    let steps = model.validate(request)?;
    let replay = |session: &mut ResidentSession<'_>| {
        eprintln!(
            "image Rapid precision={} native_fp8={} size={}x{} steps={steps} seed={} references={} resident_load_us={} vae_requested={} (packing is always on since #679)",
            model.precision(), model.native_fp8(), request.width, request.height, request.seed,
            request.images.len(), load.elapsed().as_micros(), candidate.vae()
        );
        compare(candidate, |variant| {
            session.screen = Some(Sample::new(variant));
            let prepared = model.prepare(request)?;
            let png = session.render(request, prepared, cancel, |step, total, _| {
                eprintln!("image step {step}/{total}");
                Ok(())
            })?;
            let mut s = session.screen.take().ok_or("missing image sample")?;
            let wall_us = s.start.elapsed().as_micros();
            let vae_us = s.split();
            s.counts.verify(variant)?;
            if s.steps.len() != steps {
                return Err("incomplete image replay".into());
            }
            let c = s.counts;
            let vae_host_us = vae_us.saturating_sub(
                c.vae_pack_us
                    + c.vae_upload_us
                    + c.vae_prepare_us
                    + c.vae_run_us
                    + c.vae_download_us
                    + c.vae_png_us,
            );
            eprintln!(
                "image Rapid variant={variant:?} qkv={} mlp={} patch_rows={} condition_us={} step_us={:?} latent_hash_us={} vae_png_us={vae_us} vae_pack_us={} vae_upload_us={} vae_prepare_us={} vae_run_us={} vae_download_us={} vae_host_us={vae_host_us} png_us={} wall_us={wall_us}",
                s.counts.qkv, s.counts.mlp, s.counts.patch_rows, s.condition_us, s.steps, s.hash_us,
                c.vae_pack_us, c.vae_upload_us, c.vae_prepare_us, c.vae_run_us, c.vae_download_us, c.vae_png_us
            );
            Ok(Render {
                png,
                latent: s.latent,
                wall_us,
            })
        })
    };
    model.with_resident(
        kernels,
        !request.images.is_empty(),
        &AtomicBool::new(false),
        None,
        cancel,
        replay,
    )
}

#[test]
fn replay_order_and_exact_comparison() {
    use Variant::*;
    for (times, count) in [([100, 90, 91, 100], 4), ([100, 111, 0, 0], 2)] {
        let mut seen = vec![];
        let png = compare(Both, |v| {
            let wall_us = times[seen.len()];
            seen.push(v);
            Ok(Render {
                png: vec![4],
                latent: [3; 48],
                wall_us,
            })
        })
        .unwrap();
        assert_eq!(seen, [Control, Both, Both, Control][..count]);
        assert_eq!(png, [4]);
    }
    // #1465: a vae-only candidate now runs the control's programs, so
    // wildly different timings must neither stop it early as slower nor
    // shortlist it: all four replays run and exactness still decides.
    for (times, ok) in [([100, 150, 60, 100], true), ([100, 60, 150, 100], true)] {
        let mut seen = vec![];
        let png = compare(Vae, |v| {
            let wall_us = times[seen.len()];
            seen.push(v);
            Ok(Render {
                png: vec![4],
                latent: [3; 48],
                wall_us,
            })
        })
        .unwrap();
        assert!(ok);
        assert_eq!(seen, [Control, Vae, Vae, Control]);
        assert_eq!(png, [4]);
    }
    {
        let mut idx = 0;
        let err = compare(Vae, |_| {
            let changed = idx == 2;
            idx += 1;
            Ok(Render {
                png: vec![4],
                latent: [changed as u8; 48],
                wall_us: 1,
            })
        })
        .unwrap_err();
        assert!(err.contains("mismatch"));
        assert_eq!(idx, 3);
    }
    for bad in 1..4 {
        for latent in [true, false] {
            let mut idx = 0;
            let err = compare(Flow, |_| {
                let changed = idx == bad;
                idx += 1;
                Ok(Render {
                    png: vec![(changed && !latent) as u8],
                    latent: [(changed && latent) as u8; 48],
                    wall_us: 1,
                })
            })
            .unwrap_err();
            assert!(err.contains("mismatch"));
            assert_eq!(idx, bad + 1);
        }
    }
    assert!(compare(Vae, |_| Err("cancelled".into())).is_err());
}

#[test]
fn screen_rejects_missing_or_unexpected_work() {
    use Variant::*;
    for variant in [Control, Flow, Vae, Both] {
        let mut counts = Counts {
            qkv: variant.flow() as usize,
            mlp: variant.flow() as usize,
            patch_rows: 1,
            ..Default::default()
        };
        for arm in [Control, Flow, Vae, Both] {
            // Packing is always on (#679); only the flow pairing still
            // distinguishes arms.
            assert_eq!(counts.verify(arm).is_ok(), arm.flow() == variant.flow());
        }
        counts.mlp += 1;
        assert!(counts.verify(variant).is_err());
    }
}
