//! The Qwen-VL towers (Qwen3.5 / 3.8, Qwen4) on the card.
use super::{AdapterWeights, DirectVit, Form, LayerWeights, Norm, Patches, Projection, Tower};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::vision::{
    host_vit::{HostEncodeOutcome, HostFront, HostVision, LAYER_NORM_EPS},
    packer::VisionPacker,
    PreparedImage, VisionSpec,
};
use g2cf_exec::runtime::dag::DagSession;
use std::path::Path;

/// The tower of `vs` for images of up to `max_patches`.
pub(crate) fn tower(vs: &VisionSpec, max_patches: u64) -> Result<Tower, String> {
    Tower::check_patches(max_patches)?;
    let n = |v: u64| u32::try_from(v).map_err(|_| "vision tower is too wide".to_string());
    Ok(Tower {
        form: Form::PreNorm,
        width: n(vs.hidden)?,
        heads: n(vs.n_heads)?,
        head_dim: n(vs.head_dim())?,
        turns: 1,
        mlp: n(vs.intermediate)?,
        whole: vec![true; vs.depth as usize],
        eps: LAYER_NORM_EPS,
        gelu_tanh: vs.gelu_tanh,
        slots: Tower::slots_for(max_patches),
        merge: n(vs.merge * vs.merge)?,
        adapter: vec![n(vs.merged_width())?, n(vs.merged_width())?, n(vs.out_hidden)?],
        adapter_tanh: false,
        activations: 1,
        routed: false,
        loops: false,
    })
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
}

fn bf16s(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
}

pub(crate) struct QwenVision {
    front: HostFront,
    /// The last projection's bias, added on the host.
    bias: Vec<f32>,
    vit: DirectVit,
    /// Values of one patch.
    row: u64,
}

impl QwenVision {
    /// Place the encoder in the session's data arena and upload the checkpoint's weights.
    pub(crate) fn load(
        session: &mut DagSession,
        kernels_dir: &Path,
        store: &SafetensorsStore,
        vs: &VisionSpec,
        tower: Tower,
    ) -> super::Result<Self> {
        let packer = VisionPacker::new(store, vs);
        let norm = |name: &str| -> Result<Norm, String> {
            Ok(Norm { weight: f32s(&packer.pack(&format!("{name}_w"))?), bias: f32s(&packer.pack(&format!("{name}_b"))?) })
        };
        let dense = |name: &str, inputs: u64| -> Result<Projection, String> {
            let bias = bf16s(&packer.pack(&format!("{name}_b"))?).into_iter().map(bf16_to_f32).collect();
            Projection::new(bf16s(&packer.pack(&format!("{name}_W"))?), inputs as usize, bias)
        };
        let h = vs.hidden;
        let layer = |l: usize| -> Result<LayerWeights, String> {
            Ok(LayerWeights {
                norm1: norm(&format!("V{l}_n1"))?,
                qkv: [dense(&format!("V{l}_q"), h)?, dense(&format!("V{l}_k"), h)?, dense(&format!("V{l}_v"), h)?],
                out: dense(&format!("V{l}_o"), h)?,
                norm2: norm(&format!("V{l}_n2"))?,
                up: dense(&format!("V{l}_fc1"), h)?,
                down: dense(&format!("V{l}_fc2"), vs.intermediate)?,
                sandwich: None,
            })
        };
        let last = dense("V_m_fc2", vs.merged_width())?;
        let bias = last.bias.clone();
        let adapter = [
            AdapterWeights { projection: dense("V_m_fc1", vs.merged_width())? },
            AdapterWeights { projection: last },
        ];
        let vit = DirectVit::open(session, kernels_dir, tower)?;
        vit.load(session, layer, Some(&norm("V_m_n")?), &adapter)?;
        Ok(Self { front: HostFront::load(&packer, vs)?, bias, vit, row: vs.patch_row() })
    }

    fn fits(&self, img: &PreparedImage) -> bool {
        self.vit.fits(img.n_patches())
            && img.row_len as u64 == self.row
            && img.pixels.len() == img.n_patches() * img.row_len
    }

    /// BF16 embedding rows of every image, or `None` when the request was cancelled.
    pub(crate) fn encode(
        &self,
        session: &mut DagSession,
        images: &[&PreparedImage],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> super::Result<Option<Vec<Vec<u16>>>> {
        let sizes: Vec<usize> = images.iter().map(|i| i.n_patches()).collect();
        let rows = self.vit.run(
            session,
            &sizes,
            |i| {
                let [rows, cos, sin] = self.front.rows(images[i], stop);
                Patches { rows, cos, sin, windows: vec![sizes[i]] }
            },
            // the patches of one token are neighbours already
            |_, rows| rows.to_vec(),
            stop,
        )?;
        Ok(rows.map(|images| {
            let add = |row: &[u16]| -> Vec<u16> {
                row.iter().zip(&self.bias).map(|(&v, b)| f32_to_bf16_rne(bf16_to_f32(v) + b)).collect()
            };
            images.iter().map(|rows| rows.chunks_exact(self.bias.len()).flat_map(add).collect()).collect()
        }))
    }

    pub(crate) fn release(self, session: &mut DagSession) {
        self.vit.release(session);
    }
}

/// Why an encode ended: the request's own fault, or a device failure that ends the engine.
#[derive(Debug)]
pub(crate) enum Fault {
    Request(String),
    Device(String),
}

impl From<String> for Fault {
    fn from(e: String) -> Self {
        Fault::Request(e)
    }
}

/// Where a load places its encoder, decided before the card is opened.
#[derive(Clone)]
pub(crate) enum Site {
    Card(Tower),
    /// Host memory it may hold.
    Host(u64),
}

impl Site {
    /// HBM of the encoder's weights and its scratch.
    pub(crate) fn hbm_split(&self) -> super::Result<[u64; 2]> {
        match self {
            Site::Card(tower) => DirectVit::hbm_split(tower),
            Site::Host(_) => Ok([0; 2]),
        }
    }
}

/// Where a Direct engine encodes its images.
pub(crate) enum Encoder {
    Card(QwenVision),
    Host(Box<HostVision>),
}

impl Encoder {
    /// BF16 embedding rows of every image.
    pub(crate) fn encode(
        &mut self,
        session: &mut DagSession,
        images: &[&PreparedImage],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<Vec<u16>>, Fault> {
        let cancelled = || Fault::Request("the request was cancelled during image encoding".into());
        match self {
            Encoder::Card(card) => {
                // Checked here, so a failure below is the card's.
                if images.iter().any(|img| !card.fits(img)) {
                    return Err(Fault::Request("image does not fit the on-card vision encoder".into()));
                }
                card.encode(session, images, stop)
                    .map_err(|e| Fault::Device(e.to_string()))?
                    .ok_or_else(cancelled)
            }
            Encoder::Host(host) => {
                let rows = images
                    .iter()
                    .map(|img| {
                        let n = img.n_tokens();
                        host.begin_request(n)?;
                        match host.encode_image(img, 0, stop)? {
                            HostEncodeOutcome::Completed => Ok(bf16s(host.embeddings_bytes_slice(0, n)?)),
                            HostEncodeOutcome::Cancelled => Err(cancelled()),
                        }
                    })
                    .collect();
                host.release_request_embeddings();
                rows
            }
        }
    }

    pub(crate) fn release(self, session: &mut DagSession) {
        if let Encoder::Card(card) = self {
            card.release(session);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_vit::card_tests::{cosines, on_card, path};
    use crate::vision::{preprocess::prepare_image, RgbImage};
    use std::time::Instant;

    /// The on-card encoder against the host one. Needs `GAUDIUM_VIT_MODEL` (a checkpoint with a
    /// Qwen-VL tower), `GAUDIUM_VIT_IMAGE` (PPM), `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card.
    #[test]
    #[ignore]
    fn card_encoder_matches_the_host() {
        let (model, kernels) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_KERNELS"));
        let mut vs = VisionSpec::from_model_dir(&model).unwrap();
        let img = RgbImage::load_ppm(&path("GAUDIUM_VIT_IMAGE")).unwrap();
        let area = vs.patch * vs.patch;
        vs.max_pixels = 4096 * area;
        let full = prepare_image(&img, &vs).unwrap();
        vs.max_pixels = 1800 * area;
        let small = prepare_image(&img, &vs).unwrap();
        let store = SafetensorsStore::open(&model).unwrap();
        let sized = |patches| tower(&vs, patches).unwrap();
        let (tower, others) = (sized(4096), [sized(1024), sized(8192)]);
        let width = vs.out_hidden as usize;
        let mut worst = Vec::new();
        on_card(&model, &[&others[..], &[tower.clone()]].concat(), |session, live| {
            let t0 = Instant::now();
            let mut card = Encoder::Card(QwenVision::load(session, &kernels, &store, &vs, tower).unwrap());
            eprintln!("loaded in {:.1} s, {:?}", t0.elapsed().as_secs_f64(), session.command_footprint());
            live.set_phase("prefill", "encoding images");
            for _ in 0..2 {
                let t0 = Instant::now();
                card.encode(session, &[&full], &|| false).unwrap();
                eprintln!("{} patches in {:.0} ms", full.n_patches(), t0.elapsed().as_secs_f64() * 1e3);
            }
            let images = [&small, &full, &small];
            let got = card.encode(session, &images, &|| false).unwrap();
            let mut host = Encoder::Host(Box::new(HostVision::load(&store, &vs, 0).unwrap()));
            let t0 = Instant::now();
            let want = host.encode(session, &images[..2], &|| false).unwrap();
            eprintln!("the host encoded two images in {:.1} s", t0.elapsed().as_secs_f64());
            for (i, got) in got.iter().enumerate() {
                let c = cosines(got, &want[i % 2], width);
                eprintln!("image {i}: cosine mean {:.6} lowest {:.6}", c[0], c[1]);
                worst.push(c[0]);
            }
            card.release(session);
            // what a load bills for it (`ENCODER_PAGES`)
            for other in others {
                let before = session.command_footprint();
                let slots = other.slots;
                QwenVision::load(session, &kernels, &store, &vs, other).unwrap();
                eprintln!("{slots} slots: {before:?} -> {:?}", session.command_footprint());
            }
        });
        assert!(worst.iter().all(|&c| c > 0.99), "{worst:?}");
    }
}
