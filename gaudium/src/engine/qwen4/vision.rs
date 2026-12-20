//! Image and video input hooks of `Qwen4Engine` (kept apart from the text engine).
//!
//! A request with images (or temporal patches of a video) does three extra things before the
//! first prefill tile:
//! 1. lays the prompt out (image/video-pad spans and interleaved M-RoPE positions),
//! 2. rewrites the decoder's slot-indexed RoPE rows (`rope_c` / `rope_s`) from the first vision
//!    slot up to `verified::q4_vision_rope_hi`, so both full attention (`gaudium_attn_prep`) and
//!    the QSA indexer (`gaudium_qsa_prep`, including group-start block keys at `4 * g`) read the
//!    right M-RoPE angles without any graph or kernel change,
//! 3. runs the shared `VisionTower` per image / temporal patch, leaving merged BF16 embeddings in
//!    HBM.
//!
//! During prefill, each tile's vision-pad rows in `x0` (`{HID, T}` BF16, 1-stream) are
//! overwritten on the device right after `embed` and BEFORE `hc_expand`, so all four
//! hyper-connection streams start from the vision embeddings. Meanwhile, host PLE n-gram hashing
//! runs over the raw expanded `prompt_ids` (containing `image_token_id` / `video_token_id`),
//! matching `Qwen4MoeModel.forward`. For native MTP (`--spec mtp`) and the DFlash2 MTP gate
//! (`--spec dflash2 --mtp-gate`), prefill tiles whose shifted next-token window (`p + 1`) hits a
//! vision span gather `mtp_ctx_ids` into `x0`, splice vision embeddings with `shift = 1`
//! (`PromptLayout::overlaps_shifted`, verified `vis_run_*` arithmetic), and run the image-form
//! MTP context recipe (`g_q4_mtp_ctxi_*`). Decode, DFlash2, MTP first-block, and MTP catch-up
//! rows all run at `pos >= prompt_len` (generated tokens) reading the rewritten M-RoPE tables.

use std::time::Instant;

use super::Qwen4Engine;
use crate::core::qwen4::q4_vision_rope_hi_checked;
use crate::core::vision::drafter_runs_with_vision;
use crate::engine::qwen3::spec::SpecMethod;
use crate::engine::EngineConfig;
use crate::model_spec::ModelSpec;
use crate::vision::mrope::layout_prompt;
use crate::vision::vit::{VisionTower, ROPE_ROW_MARGIN};
use crate::vision::{PreparedImage, PromptLayout, VisionReport, VisionSpec};

/// Request-scoped vision state of `Qwen4Engine`.
#[derive(Default)]
pub(super) struct VisionRequestState {
    /// Images (or video temporal patches) of the next `generate_cancellable` call.
    pending: Vec<PreparedImage>,
    pub(super) last_report: Option<VisionReport>,
    pub(super) last_layout: Option<PromptLayout>,
}

impl VisionRequestState {
    /// Clears published per-request vision metadata and layout (for example after a failed or
    /// cancelled prefill so later `LaneDone` events or requests cannot observe stale state).
    pub(super) fn clear_published(&mut self) {
        self.last_report = None;
        self.last_layout = None;
    }
}

/// Plans the vision tower when the configuration asks for image input.
pub(super) fn plan_vision(
    spec: &ModelSpec,
    cfg: &EngineConfig,
) -> Result<Option<VisionTower>, String> {
    let max_patches = cfg.vision_plan_patches();
    if max_patches == 0 {
        return Ok(None);
    }
    if !spec.has_vision {
        return Err(
            "image input was requested but this checkpoint has no vision tower (config.json has no vision_config)".into(),
        );
    }
    let drafter_kind = cfg.spec.as_ref().map(|s| match &s.method {
        SpecMethod::DFlash2 { .. } if cfg.step.mtp_gate => "dflash2+mtpgate",
        SpecMethod::DFlash2 { .. } => "dflash2",
        SpecMethod::DSpine { .. } => "dspine",
        SpecMethod::Mtp { .. } => "mtp",
        SpecMethod::Assistant { .. } => "assistant",
        SpecMethod::LayerSkip { .. } => "layerskip",
        SpecMethod::Oracle { .. } | SpecMethod::OracleTree { .. } => "oracle",
        SpecMethod::DFusion => "dfusion",
    });
    if !drafter_runs_with_vision(drafter_kind, spec.family) {
        return Err(format!(
            "Qwen4Engine: drafter '{}' is not validated with image input",
            drafter_kind.unwrap_or("none")
        ));
    }
    let mut vs = VisionSpec::from_model_dir(&cfg.model_dir)?;
    vs.gelu_bf16 = cfg.vision_gelu_bf16;
    VisionTower::plan_with_device(
        vs,
        spec.hidden,
        max_patches,
        cfg.vision_max_tokens,
        &cfg.vision_precompile,
        cfg.vision_device,
        cfg.vision_host_budget_bytes,
    )
    .map(Some)
}

impl Qwen4Engine {
    /// Vision geometry of the loaded tower (`None`: the engine was loaded without image input).
    pub fn vision_spec(&self) -> Option<&VisionSpec> {
        self.vision.as_ref().map(VisionTower::spec)
    }

    /// Largest image (patches) and most image tokens per request the tower was planned for.
    pub fn vision_limits(&self) -> Option<(u64, u64)> {
        self.vision
            .as_ref()
            .map(|v| (v.max_patches(), v.max_tokens()))
    }

    /// Hands the images (or video temporal patches) of the NEXT `generate_cancellable` call to
    /// the engine, in prompt order. The prompt must hold one expanded image/video-pad run per
    /// entry (`vision::mrope::expand_vision_pads`).
    pub fn set_request_images(&mut self, images: Vec<PreparedImage>) -> Result<(), String> {
        if images.is_empty() {
            self.vision_req.pending.clear();
            return Ok(());
        }
        let Some(tower) = self.vision.as_ref() else {
            return Err(
                "this Qwen4Engine was loaded without image input (vision_max_patches = 0)".into(),
            );
        };
        for (k, img) in images.iter().enumerate() {
            if img.n_patches() as u64 > tower.max_patches() {
                return Err(format!(
                    "image {k} has {} patches; the vision tower was planned for {} (--vision-max-patches)",
                    img.n_patches(),
                    tower.max_patches()
                ));
            }
        }
        self.vision_req.pending = images;
        Ok(())
    }

    /// Vision timings of the last request (`None` if it had no images).
    pub fn last_vision_report(&self) -> Option<&VisionReport> {
        self.vision_req.last_report.as_ref()
    }

    /// Positions and image spans of the last image request.
    pub fn last_prompt_layout(&self) -> Option<&PromptLayout> {
        self.vision_req.last_layout.as_ref()
    }

    /// HBM address of the image embeddings `{HID, tokens}` BF16 of the current request (`None`
    /// when loaded without vision or in host-vision mode).
    pub fn vision_embeddings_addr(&self) -> Option<u64> {
        self.vision.as_ref().and_then(VisionTower::embeddings_addr)
    }

    /// Reads the image embeddings of the last image request (`tokens x HID` BF16, rows in prompt
    /// order; from host RAM in host-vision mode, else D2H from HBM).
    pub fn read_vision_embeddings(&self) -> Result<Vec<u8>, String> {
        let (Some(tower), Some(layout)) = (self.vision.as_ref(), self.last_prompt_layout()) else {
            return Err("no image request has run on this engine".into());
        };
        tower.read_embeddings(&self.dev, layout.image_tokens())
    }

    /// Releases per-request host vision embedding buffers after a request finishes.
    pub fn release_vision_embeddings(&mut self) {
        if let Some(tower) = self.vision.as_mut() {
            tower.release_host_embeddings();
        }
    }

    /// Clears published per-request vision metadata and releases host vision embedding buffers
    /// after a cancelled or failed prefill.
    pub(super) fn clear_vision_request(&mut self) {
        self.vision_req.clear_published();
        self.release_vision_embeddings();
    }

    /// Takes the pending images at request entry so an early validation error never leaks them
    /// into a later request.
    pub(super) fn take_pending_images(&mut self) -> Vec<PreparedImage> {
        self.vision_req.clear_published();
        std::mem::take(&mut self.vision_req.pending)
    }

    /// Validates pending images against the prompt and builds its M-RoPE layout. Nothing touches
    /// the device here.
    pub(super) fn vision_prepare(
        &self,
        images: Vec<PreparedImage>,
        prompt_ids: &[i32],
    ) -> Result<Option<(Vec<PreparedImage>, PromptLayout)>, String> {
        let Some(tower) = self.vision.as_ref() else {
            return Ok(None);
        };
        if images.is_empty() {
            return Ok(None);
        }
        let grids: Vec<(usize, usize)> = images.iter().map(|i| (i.grid_h, i.grid_w)).collect();
        let layout = layout_prompt(prompt_ids, &grids, tower.spec())?;
        if layout.image_tokens() as u64 > tower.max_tokens() {
            return Err(format!(
                "the prompt holds {} image tokens; the vision embedding buffer was planned for {}",
                layout.image_tokens(),
                tower.max_tokens()
            ));
        }
        Ok(Some((images, layout)))
    }

    /// Installs the request's slot-indexed M-RoPE rows and runs the vision tower when the request
    /// has images, otherwise restores any RoPE rows dirtied by an earlier image request.
    /// Everything is synchronized on return (success, cancel, or error). Returns
    /// `(layout, compile_ms, cancelled)`.
    pub(super) fn vision_begin_request(
        &mut self,
        prepared: Option<(Vec<PreparedImage>, PromptLayout)>,
        prompt_len: usize,
        max_new: u64,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(Option<PromptLayout>, f64, bool), String> {
        let _media = prepared.as_ref().map(|_| crate::live_report::busy("encoding images"));
        let Some(tower) = self.vision.as_mut() else {
            self.vision_req.last_report = None;
            self.vision_req.last_layout = None;
            return Ok((None, 0.0, false));
        };
        self.vision_req.last_report = None;
        self.vision_req.last_layout = None;
        let rope_c = self.addrs.weights["rope_c"];
        let rope_s = self.addrs.weights["rope_s"];
        let theta = self.spec.rope_theta;
        let rot = self.spec.rotary_dim as usize;
        let Some((images, layout)) = prepared else {
            tower.release_host_embeddings();
            tower.apply_request_rope(&self.dev, rope_c, rope_s, theta, rot, None, 0)?;
            return Ok((None, 0.0, false));
        };
        if !tower.is_host() {
            // Card vision recipes run dense MME ops: disarm Wave MME before launching them.
            if let Some(mme_rt) = self.mme_wave.as_mut() {
                mme_rt.disarm(&self.dev)?;
            }
        }

        let dev = &self.dev;
        let (cache, drv) = (&self.cache, self.driver_version.as_str());
        let row_hi = q4_vision_rope_hi_checked(
            prompt_len as u64,
            max_new,
            ROPE_ROW_MARGIN as u64,
            self.lmax,
        )
        .ok_or_else(|| "qwen4: RoPE row window overflow".to_owned())? as usize;

        let run = |tower: &mut VisionTower| -> Result<Option<VisionReport>, String> {
            let t_rope = Instant::now();
            let rope_rows =
                tower.apply_request_rope(dev, rope_c, rope_s, theta, rot, Some(&layout), row_hi)?;
            let rope_ms = t_rope.elapsed().as_secs_f64() * 1000.0;

            let compile0 = tower.compile_ms();
            let t_enc = Instant::now();
            tower.begin_request(layout.image_tokens())?;
            let mut prep_ms = 0.0;
            for (img, span) in images.iter().zip(&layout.spans) {
                let (p_ms, cancelled) =
                    tower.encode_image(dev, cache, drv, img, span.emb_row, is_cancelled)?;
                prep_ms += p_ms;
                if cancelled {
                    tower.sync(dev)?;
                    tower.release_host_embeddings();
                    tower.apply_request_rope(dev, rope_c, rope_s, theta, rot, None, 0)?;
                    return Ok(None);
                }
            }
            tower.sync(dev)?;
            let compile_ms = tower.compile_ms() - compile0;
            let total_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
            Ok(Some(VisionReport {
                images: images.len(),
                reused_images: 0,
                patches: images.iter().map(|i| i.n_patches() as u64).sum(),
                image_tokens: layout.image_tokens() as u64,
                prep_ms,
                encode_ms: (total_ms - prep_ms - compile_ms).max(0.0),
                compile_ms,
                rope_ms,
                rope_rows,
                rope_delta: layout.delta,
            }))
        };
        match run(tower) {
            Ok(Some(report)) => {
                let compile_ms = report.compile_ms;
                self.vision_req.last_report = Some(report);
                self.vision_req.last_layout = Some(layout.clone());
                Ok((Some(layout), compile_ms, false))
            }
            Ok(None) => {
                tower.release_host_embeddings();
                Ok((None, 0.0, true))
            }
            Err(e) => {
                // never return with tower launches queued or host embeddings retained
                let _ = tower.sync(dev);
                tower.release_host_embeddings();
                Err(e)
            }
        }
    }

    /// Overwrites the vision-pad rows of the prefill tile `[pos, pos + tile_len)` at `x0_addr`
    /// (`{HID, T}` BF16, 1-stream, feature-fastest) with the tower's embeddings. Enqueued on the
    /// compute stream (`VisCard`) or uploaded via H2D (`VisHost`) right after `embed` and before
    /// `hc_expand`.
    pub(super) fn vision_splice_tile(
        &mut self,
        layout: &PromptLayout,
        pos: usize,
        tile_len: usize,
        x0_addr: u64,
    ) -> Result<(), String> {
        self.vision_splice_tile_shifted(layout, pos, tile_len, 0, x0_addr)
            .map(|_| ())
    }

    /// Overwrites rows of `x0_addr` (`{HID, T}` BF16, 1-stream) whose shifted prompt slot
    /// `pos + r + shift` lies in an image/video span (`shift = 0` for the trunk, `shift = 1` for
    /// the MTP fusion whose row `r` embeds token `pos + r + 1`), returning total spliced rows.
    pub(super) fn vision_splice_tile_shifted(
        &mut self,
        layout: &PromptLayout,
        pos: usize,
        tile_len: usize,
        shift: usize,
        x0_addr: u64,
    ) -> Result<usize, String> {
        let Some(tower) = self.vision.as_mut() else {
            return Ok(0);
        };
        let runs: Vec<(usize, usize, usize)> = layout
            .overlaps_shifted(pos, pos + tile_len, shift)
            .collect();
        tower.splice_tile_runs(&self.dev, &runs, pos, shift, x0_addr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clear_published_resets_report_and_layout() {
        let mut st = VisionRequestState {
            pending: Vec::new(),
            last_report: Some(VisionReport {
                images: 1,
                image_tokens: 16,
                ..VisionReport::default()
            }),
            last_layout: Some(PromptLayout {
                pos3: vec![[0, 0, 0]],
                spans: Vec::new(),
                delta: 0,
            }),
        };
        assert!(st.last_report.is_some() && st.last_layout.is_some());
        st.clear_published();
        assert!(st.last_report.is_none());
        assert!(st.last_layout.is_none());
    }
}
