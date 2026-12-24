//! The Qwen-VL towers (Qwen3.5 / 3.8, Qwen4) on the card.
use super::{rows, AdapterWeights, DirectVit, Form, LayerWeights, Norm, Patches, Projection, Tower};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::vision::{
    host_vit::{host_vision_threads, layer_norm_rows, HostEncodeOutcome, HostFront, HostVision, LayerNormWeights, LAYER_NORM_EPS},
    packer::VisionPacker,
    PreparedImage, VisionSpec,
};
use g2cf_exec::runtime::dag::DagSession;
use std::path::Path;

/// The tower of `vs` for images of up to `max_patches`, for the matrix-engine firmware of the session
/// ([`Tower::routed`]).
pub(crate) fn tower(vs: &VisionSpec, max_patches: u64, routed: bool) -> Result<Tower, String> {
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
        clips: false,
        slots: Tower::slots_for(max_patches, n(vs.merge * vs.merge)?, routed),
        merge: n(vs.merge * vs.merge)?,
        adapter: vec![n(vs.merged_width())?, n(vs.merged_width())?, n(vs.out_hidden)?],
        adapter_tanh: false,
        taps: vs.deepstack.iter().map(|&b| b as usize).collect(),
        activations: 1,
        routed,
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
    /// The bias of the merger's last projection, then of each DeepStack merger's, added on the host.
    biases: Vec<Vec<f32>>,
    /// The norms in front of the DeepStack mergers, over a token's merged patches: on the host too.
    norms: Vec<LayerNormWeights>,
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
        let merger = |name: &str| -> Result<([AdapterWeights; 2], Vec<f32>), String> {
            let [fc1, fc2] = [dense(&format!("{name}_fc1"), vs.merged_width())?, dense(&format!("{name}_fc2"), vs.merged_width())?];
            let bias = fc2.bias.clone();
            Ok(([fc1, fc2].map(|projection| AdapterWeights { projection }), bias))
        };
        let vit = DirectVit::open(session, kernels_dir, tower)?;
        let (adapter, bias) = merger("V_m")?;
        vit.load(session, layer, Some(&norm("V_m_n")?), &adapter)?;
        let (mut biases, mut norms) = (vec![bias], vec![]);
        for k in 0..vs.deepstack.len() {
            let (adapter, bias) = merger(&format!("V_d{k}"))?;
            vit.load_tap(session, k, &adapter)?;
            let Norm { weight: w, bias: b } = norm(&format!("V_d{k}_n"))?;
            norms.push(LayerNormWeights { w, b, eps: LAYER_NORM_EPS });
            biases.push(bias);
        }
        Ok(Self { front: HostFront::load(&packer, vs)?, biases, norms, vit, row: vs.patch_row() })
    }

    fn fits(&self, img: &PreparedImage) -> bool {
        self.vit.fits(img.n_patches())
            && img.row_len as u64 == self.row
            && img.pixels.len() == img.n_patches() * img.row_len
    }

    /// The rows in front of the first layer.
    fn patches(&self, img: &PreparedImage, stop: &(dyn Fn() -> bool + Sync)) -> Patches {
        let [rows, cos, sin] = self.front.rows(img, stop);
        Patches { rows, cos, sin, windows: vec![img.n_patches()] }
    }

    /// Merged patches of tap `tap` behind the norm of its merger.
    fn normed(&self, tap: usize, rows: &[u16]) -> Vec<u16> {
        let norm = &self.norms[tap];
        let x: Vec<f32> = rows.iter().map(|&v| bf16_to_f32(v)).collect();
        let mut y = vec![0f32; x.len()];
        layer_norm_rows(&x, &mut y, norm, x.len() / norm.w.len(), norm.w.len(), host_vision_threads(), &|| false);
        y.into_iter().map(f32_to_bf16_rne).collect()
    }

    /// BF16 rows of every image as [`VisionSpec::token_row`] describes them, or `None` when the
    /// request was cancelled.
    pub(crate) fn encode(
        &self,
        session: &mut DagSession,
        images: &[&PreparedImage],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> super::Result<Option<Vec<Vec<u16>>>> {
        let sizes: Vec<usize> = images.iter().map(|i| i.n_patches()).collect();
        let parts = self.vit.run_tapped(
            session,
            &sizes,
            |i| self.patches(images[i], stop),
            // the patches of one token are neighbours already
            |_, set, rows| if set == 0 { rows.to_vec() } else { self.normed(set - 1, rows) },
            stop,
        )?;
        let Some(parts) = parts else { return Ok(None) };
        let (out, all) = (self.biases[0].len(), self.biases.len());
        // TODO(rusty-bends-overhaul): a token's row holds its part of every merger once, in order.
        let image = |i: usize| -> Vec<u16> {
            let mut to = vec![0u16; parts[0][i].len() * all];
            rows::par_rows(&mut to, out * all, |token, to| {
                for ((to, bias), rows) in to.chunks_exact_mut(out).zip(&self.biases).zip(&parts) {
                    let from = &rows[i][token * out..][..out];
                    to.iter_mut().zip(from).zip(bias).for_each(|((to, &v), b)| *to = f32_to_bf16_rne(bf16_to_f32(v) + b));
                }
            });
            to
        };
        Ok(Some((0..images.len()).map(image).collect()))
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
    use std::{path::PathBuf, time::Instant};

    /// The test model's spec, its tower for images of up to `patches`, and one image of up to
    /// each of `sizes` patches. `GAUDIUM_VIT_MODEL` is a checkpoint with a Qwen-VL tower,
    /// `GAUDIUM_VIT_IMAGE` a PPM file.
    fn input(patches: u64, sizes: &[u64]) -> (PathBuf, VisionSpec, Tower, Vec<PreparedImage>) {
        let model = path("GAUDIUM_VIT_MODEL");
        let mut vs = VisionSpec::from_model_dir(&model).unwrap();
        let img = RgbImage::load_ppm(&path("GAUDIUM_VIT_IMAGE")).unwrap();
        let images = sizes.iter().map(|n| {
            vs.max_pixels = n * vs.patch * vs.patch;
            let t0 = Instant::now();
            let ready = prepare_image(&img, &vs).unwrap();
            eprintln!("TIME {} patches: resized in {:.1} ms", ready.n_patches(), t0.elapsed().as_secs_f64() * 1e3);
            ready
        });
        let images = images.collect();
        // the routed experts of this family need their own matrix-engine firmware
        let routed = crate::engine::model_spec(&model).unwrap().is_moe();
        let tower = tower(&vs, patches, routed).unwrap();
        (model, vs, tower, images)
    }

    /// The pictures of the records in `GAUDIUM_VISION_REF_DIR` (see the tests of `crate::vision`) with
    /// the reference tower's rows, `<name>_img0.rows` (little-endian `f32`). Take them from a run in F32: in
    /// BF16 a reference strays from itself by more than the encoders here do.
    fn records(vs: &VisionSpec) -> Vec<(String, PreparedImage, Vec<u16>)> {
        let dir = path("GAUDIUM_VISION_REF_DIR");
        let names = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap());
        let mut names: Vec<_> = names.filter_map(|n| n.strip_suffix("_img0.rows").map(String::from)).collect();
        names.sort();
        let read = |name: String| {
            let img = RgbImage::load_ppm(&dir.join(format!("{name}_img0.ppm"))).unwrap();
            let rows = std::fs::read(dir.join(format!("{name}_img0.rows"))).unwrap();
            let rows = rows.chunks_exact(4).map(|v| f32_to_bf16_rne(f32::from_le_bytes(v.try_into().unwrap())));
            (name, prepare_image(&img, vs).unwrap(), rows.collect())
        };
        names.into_iter().map(read).collect()
    }

    /// The host encoder against the rows of a reference implementation. Needs `GAUDIUM_VIT_MODEL` and
    /// `GAUDIUM_VISION_REF_DIR`, no card.
    #[test]
    #[ignore = "needs GAUDIUM_VISION_REF_DIR with reference tower rows"]
    fn host_encoder_matches_the_reference() {
        let model = path("GAUDIUM_VIT_MODEL");
        let (vs, store) = (VisionSpec::from_model_dir(&model).unwrap(), SafetensorsStore::open(&model).unwrap());
        let mut host = HostVision::load(&store, &vs, 0).unwrap();
        let records = records(&vs);
        assert!(!records.is_empty());
        for (name, img, want) in &records {
            host.begin_request(img.n_tokens()).unwrap();
            assert!(matches!(host.encode_image(img, 0, &|| false).unwrap(), HostEncodeOutcome::Completed));
            let got = bf16s(host.embeddings_bytes_slice(0, img.n_tokens()).unwrap());
            let c = cosines(&got, want, vs.token_row() as usize);
            eprintln!("{name}: cosine mean {:.6} lowest {:.6}", c[0], c[1]);
            assert!(c[0] > 0.99, "{name}: {c:?}");
        }
    }

    /// The on-card encoder against the host one and, with `GAUDIUM_VISION_REF_DIR`, against the reference
    /// rows. Needs the variables of [`input`], `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_encoder_matches_the_host() {
        let (model, vs, tower, images) = input(4096, &[1800, 4096]);
        let (kernels, store) = (path("GAUDIUM_KERNELS"), SafetensorsStore::open(&model).unwrap());
        let width = vs.token_row() as usize;
        let mut worst = Vec::new();
        on_card(&model, &[tower.clone()], |session, live| {
            live.set_phase("prefill", "encoding images");
            let run = [&images[0], &images[1], &images[0]];
            let card = QwenVision::load(session, &kernels, &store, &vs, tower).unwrap();
            let got = card.encode(session, &run, &|| false).unwrap().unwrap();
            let records = if std::env::var_os("GAUDIUM_VISION_REF_DIR").is_some() { records(&vs) } else { Vec::new() };
            for (name, img, want) in &records {
                let c = cosines(&card.encode(session, &[img], &|| false).unwrap().unwrap()[0], want, width);
                eprintln!("{name}: cosine to the reference mean {:.6} lowest {:.6}", c[0], c[1]);
                worst.push(c[0]);
            }
            card.release(session);
            let mut host = Encoder::Host(Box::new(HostVision::load(&store, &vs, 0).unwrap()));
            let want = host.encode(session, &run[..2], &|| false).unwrap();
            for (i, got) in got.iter().enumerate() {
                let c = cosines(got, &want[i % 2], width);
                eprintln!("image {i}: cosine mean {:.6} lowest {:.6}", c[0], c[1]);
                worst.push(c[0]);
            }
        });
        assert!(worst.iter().all(|&c| c > 0.99), "{worst:?}");
    }
}
