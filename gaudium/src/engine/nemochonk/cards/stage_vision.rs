//! Stage-local on-card Pixtral vision encoder wrapper for NemoChonk Direct workers.
//!
//! Keeps all vision tower HBM sizing, loading, encoding, and teardown logic outside
//! `direct_stage.rs` so each stage worker simply holds `Option<StageVision>` and delegates
//! `open`, `encode_images`, and `drain_and_close` to this module.
//!
//! Multi-card strategy (R1 Finding 15): each card in a `1..=N` cluster may hold its own
//! independent copy of the ~1.4 GiB Pixtral tower (BF16/FP32 only, never FP16) so multiple
//! images in a request encode in parallel (one whole image per card, zero inter-card exchange
//! inside the 30 vision layers), while a single image runs on rank 0 with zero cross-card gather.

#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use crate::engine::nemochonk::spec::NemoChonkSpec;
use crate::engine::nemochonk::vision::card::NemoChonkDirectVision;
use crate::live_report::LiveReporter;
use crate::vision::PreparedImage;
use g2cf_exec::runtime::dag::DagSession;
use std::path::Path;

/// Alignment headroom added to [`StageVision::hbm_reserve`] for `DirectVit` buffer alignment.
const VISION_HBM_HEADROOM_BYTES: u64 = 16 << 20;

/// Resident on-card Pixtral vision encoder owned by one [`DirectStageBackend`].
pub struct StageVision {
    tower: NemoChonkDirectVision,
    max_patches: u64,
    hbm_bytes: u64,
    decoder_dim: usize,
}

impl StageVision {
    /// Exact HBM bytes to reserve in `DagSession` alongside `StageArenaPlan` when
    /// vision is requested. Only a zero patch limit disables the tower.
    // TODO(rusty-bends-overhaul): prove `hbm_reserve >= DirectVit::hbm_bytes(tower)` whenever
    // `max_patches > 0` and `spec.vision.is_some()`.
    pub fn hbm_reserve(spec: &NemoChonkSpec, max_patches: u64) -> Result<u64, String> {
        if max_patches == 0 {
            return Ok(0);
        }
        let raw = NemoChonkDirectVision::hbm_bytes(spec, max_patches)
            .map_err(|e| e.to_string())?;
        let aligned = raw
            .checked_add(4095)
            .map(|x| x & !4095)
            .ok_or("vision HBM reserve overflow")?;
        aligned
            .checked_add(VISION_HBM_HEADROOM_BYTES)
            .ok_or_else(|| "vision HBM reserve + headroom overflow".into())
    }

    /// Loads the Pixtral vision tower + projector into `session` when `max_patches > 0` and the
    /// checkpoint includes `vision_encoder`. Returns `Ok(None)` for text-only loads.
    pub fn load(
        session: &mut DagSession,
        kernels_dir: &Path,
        model_dir: &Path,
        spec: &NemoChonkSpec,
        max_patches: u64,
        live: &LiveReporter,
    ) -> Result<Option<Self>, String> {
        if max_patches == 0 {
            return Ok(None);
        }
        let hbm_bytes = NemoChonkDirectVision::hbm_bytes(spec, max_patches)
            .map_err(|e| e.to_string())?;
        live.set_phase(
            "loading",
            &format!(
                "loading Pixtral vision tower (up to {max_patches} patches, {:.2} GiB HBM)",
                hbm_bytes as f64 / (1u64 << 30) as f64
            ),
        );
        let tower =
            NemoChonkDirectVision::load(session, kernels_dir, model_dir, spec, max_patches)
                .map_err(|e| e.to_string())?;
        let decoder_dim = usize::try_from(spec.dim).map_err(|_| "decoder dim exceeds usize")?;
        Ok(Some(Self { tower, max_patches, hbm_bytes, decoder_dim }))
    }

    /// Device HBM bytes owned by this vision tower (`weights + work scratch`).
    pub fn hbm_bytes(&self) -> u64 {
        self.hbm_bytes
    }

    /// Maximum patch count this resident vision tower was planned for.
    pub fn max_patches(&self) -> u64 {
        self.max_patches
    }

    /// Encodes one or more prepared Pixtral images into row-major BF16 decoder embeddings
    /// (`[im.n_tokens() * decoder_dim]` per image), running strictly in BF16/FP32.
    // TODO(rusty-bends-overhaul): prove `out.len() == images.len()` and for every `i`,
    // `out[i].len() == images[i].n_tokens() * self.decoder_dim`.
    pub fn encode_prepared(
        &self,
        session: &mut DagSession,
        images: &[PreparedImage],
    ) -> Result<Vec<Vec<u16>>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        for (i, im) in images.iter().enumerate() {
            if im.n_patches() as u64 > self.max_patches {
                return Err(format!(
                    "image {i} has {} patches, exceeding loaded vision tower limit {}",
                    im.n_patches(),
                    self.max_patches
                ));
            }
        }
        let refs: Vec<&PreparedImage> = images.iter().collect();
        let out = self
            .tower
            .encode(session, &refs, &|| false)
            .map_err(|e| e.to_string())?
            .ok_or_else(|| "vision encoding cancelled".to_string())?;
        if out.len() != images.len() {
            return Err(format!(
                "vision encoder returned {} outputs for {} images",
                out.len(),
                images.len()
            ));
        }
        for (i, (im, rows)) in images.iter().zip(&out).enumerate() {
            let want = im
                .n_tokens()
                .checked_mul(self.decoder_dim)
                .ok_or("vision embedding element count overflow")?;
            if rows.len() != want {
                return Err(format!(
                    "vision encoder output {i} length {} != expected {want} ({} tokens x {})",
                    rows.len(),
                    im.n_tokens(),
                    self.decoder_dim
                ));
            }
        }
        Ok(out)
    }

    /// Releases all prepared DAGs and device buffers owned by this vision tower before session close.
    pub fn release(self, session: &mut DagSession) -> Result<(), String> {
        self.tower.release(session).map_err(|e| e.to_string())
    }
}
