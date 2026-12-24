//! Images of the replay owner, encoded on the card or the host. The steps read the projected rows
//! from behind the token table ([`placed`]). PLE still sees the pad IDs.
use super::*;
use crate::engine::qwen4::direct::decode::PickRejected;
use crate::engine::{
    direct_vit::qwen_vl::{lane_inputs, Encoder, Fault, QwenVision, Site},
    qwen3::direct::image::{Images, Pictures},
    EngineConfig,
};
use crate::vision::{
    host_vit::HostVision,
    kept::KeptImages,
    mrope::layout_prompt,
    PreparedImage, VisionReport, VisionSpec,
};
use std::sync::Arc;

pub(super) struct Tower {
    spec: VisionSpec,
    encoder: Encoder,
    /// The last request's encoded images: a conversation sends them again with every turn.
    kept: KeptImages,
    /// What the last request's pictures were like, until it is asked for.
    report: Option<VisionReport>,
}

impl Tower {
    pub(super) fn load(
        s: &mut DagSession,
        kernels: &Path,
        store: &SafetensorsStore,
        spec: VisionSpec,
        site: Site,
        // The workspace of the steps, where the encoder's layers work too.
        work: ResidentBuffer,
    ) -> Result<Self> {
        let encoder = match site {
            Site::Card(tower) => Encoder::Card(
                QwenVision::load(s, kernels, store, &spec, tower, Some(work))
                    .map_err(|e| format!("Direct vision encoder: {e}"))?,
            ),
            Site::Host(budget) => Encoder::Host(Box::new(HostVision::load(store, &spec, budget)?)),
        };
        Ok(Self { spec, encoder, kept: KeptImages::default(), report: None })
    }

    /// The same encoder for the lanes of `cfg`: what they hold, and it itself if it is on the card.
    pub(super) fn of_lanes(self, cfg: &EngineConfig) -> Result<(Pictures, Option<QwenVision>)> {
        let mut encoder = Some(self.encoder);
        let inputs = lane_inputs(&mut encoder, cfg.lanes as usize)?.ok_or("lanes without their encoder")?;
        let card = encoder.and_then(|e| if let Encoder::Card(card) = e { Some(card) } else { None });
        Ok((Pictures::new("Qwen4", cfg, &self.spec, inputs), card))
    }

    /// Encodes the pictures of a request. `None`: cancelled.
    pub(super) fn begin(
        &mut self,
        s: &mut Session<'_, '_>,
        model: &ModelSpec,
        prompt: &[i32],
        images: &[PreparedImage],
        cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<Option<Arc<placed::Pictures>>> {
        self.report = None;
        let start = Instant::now();
        s.lease.verify()?;
        let ids: Vec<u32> = prompt.iter().map(|&id| id as u32).collect();
        let limits = [VOCAB as u64, s.pairs[0].plan.max_ctx];
        // (no step of this request has run, and those before it are drained and read)
        let loan = s.room.lend()?;
        let all = match Images::encode(&mut self.encoder, &mut self.kept, s.s, Some(&loan), &self.spec, &ids, images.to_vec(), limits, cancelled) {
            Ok(all) => all,
            Err(Fault::Device(e)) => return Err(format!("Direct vision encoder: {e}").into()),
            Err(Fault::Request(_)) if cancelled() => return Ok(None),
            Err(Fault::Request(e)) => return Err(PickRejected(e).into()),
        };
        self.report = Some(VisionReport {
            // (no table of the load changes: each step brings the rows of its own slots)
            rope_ms: 0.,
            rope_rows: all.layout.image_tokens() as u64,
            rope_delta: all.layout.delta,
            ..VisionReport::of(images, all.reused, start.elapsed().as_secs_f64() * 1000.)
        });
        Ok(Some(Arc::new(placed::Pictures::new(model, self.spec.mrope_section, all)?)))
    }

    pub(super) fn finish(&mut self) -> Option<VisionReport> {
        self.report.take()
    }

    /// The image runs of a request as the prefix table compares them (where each image sits in
    /// the prompt, its grid and its pixels), before anything is encoded.
    pub(super) fn image_ids(&self, prompt: &[i32], images: &[PreparedImage]) -> Result<Vec<crate::engine::qwen3::prefix_cache::ImageId>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let grids: Vec<_> = images.iter().map(|img| (img.grid_h, img.grid_w)).collect();
        let layout = layout_prompt(prompt, &grids, &self.spec).map_err(PickRejected)?;
        Ok(crate::engine::qwen3::prefix_cache::image_ids(images, &layout))
    }
}
