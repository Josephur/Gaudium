//! The Qwen-VL towers (Qwen3.5 / 3.8, Qwen4) on the card.
use super::room::Loan;
use super::{rows, AdapterWeights, DirectVit, Form, Hold, LayerWeights, Norm, Patches, Projection, Tower, Workspace};
pub(crate) use crate::engine::lane_media::Fault;
use crate::engine::lane_media::{EncoderThread, LaneEncoder, LaneInputs};
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::vision::{
    host_vit::{host_vision_threads, layer_norm_rows, HostEncodeOutcome, HostFront, HostVision, LayerNormWeights, LAYER_NORM_EPS},
    packer::VisionPacker,
    PreparedImage, VisionSpec,
};
use g2cf_exec::runtime::dag::DagSession;
use std::{path::Path, sync::Arc};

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
        last_norm: true,
        lead: 0,
        gelu_tanh: vs.gelu_tanh,
        clips: false,
        slots: Tower::slots_for(max_patches, n(vs.merge * vs.merge)?),
        merge: n(vs.merge * vs.merge)?,
        adapter: vec![n(vs.merged_width())?, n(vs.merged_width())?, n(vs.out_hidden)?],
        adapter_tanh: false,
        taps: vs.deepstack.iter().map(|&b| b as usize).collect(),
        activations: 1,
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
    /// Place the encoder in the session's data arena and upload the checkpoint's weights. Its layers work
    /// in `work`, the workspace of the model's steps, or in one of their own.
    pub(crate) fn load(
        session: &mut DagSession,
        kernels_dir: &Path,
        store: &SafetensorsStore,
        vs: &VisionSpec,
        tower: Tower,
        work: Option<Workspace>,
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
                gate: None,
                sandwich: None,
            })
        };
        let merger = |name: &str| -> Result<([AdapterWeights; 2], Vec<f32>), String> {
            let [fc1, fc2] = [dense(&format!("{name}_fc1"), vs.merged_width())?, dense(&format!("{name}_fc2"), vs.merged_width())?];
            let bias = fc2.bias.clone();
            Ok(([fc1, fc2].map(|projection| AdapterWeights { projection }), bias))
        };
        let vit = DirectVit::open_in(session, kernels_dir, tower, work)?;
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
    fn patches(&self, img: &PreparedImage, stop: &(dyn Fn() -> bool + Sync)) -> super::Result<Patches> {
        let [rows, cos, sin] = self.front.rows(img, stop)?;
        Ok(Patches { rows, cos, sin, windows: vec![img.n_patches()] })
    }

    /// Merged patches of tap `tap` behind the norm of its merger.
    fn normed(&self, tap: usize, rows: &[u16]) -> super::Result<Vec<u16>> {
        let norm = &self.norms[tap];
        let x = rows::wide(rows, norm.w.len())?;
        let mut y = vec![0f32; x.len()];
        layer_norm_rows(&x, &mut y, norm, x.len() / norm.w.len(), norm.w.len(), host_vision_threads(), &|| false)?;
        Ok(y.into_iter().map(f32_to_bf16_rne).collect())
    }

    /// BF16 rows of every image as [`VisionSpec::token_row`] describes them, or `None` when the
    /// request was cancelled.
    pub(crate) fn encode(
        &self,
        session: &mut DagSession,
        loan: Option<&Loan<'_>>,
        images: &[&PreparedImage],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> super::Result<Option<Vec<Vec<u16>>>> {
        let sizes: Vec<usize> = images.iter().map(|i| i.n_patches()).collect();
        let parts = self.vit.run_tapped(
            session,
            loan,
            &sizes,
            |i| self.patches(images[i], stop),
            // the patches of one token are neighbours already
            |_, set, rows| if set == 0 { Ok(rows) } else { self.normed(set - 1, &rows) },
            stop,
        )?;
        let Some(parts) = parts else { return Ok(None) };
        let (out, all) = (self.biases[0].len(), self.biases.len());
        // TODO(rusty-bends-overhaul): a token's row holds its part of every merger once, in order.
        let image = |i: usize| -> super::Result<Vec<u16>> {
            let mut to = vec![0u16; parts[0][i].len() * all];
            rows::par_rows(&mut to, out * all, |token, to| {
                for ((to, bias), rows) in to.chunks_exact_mut(out).zip(&self.biases).zip(&parts) {
                    let from = &rows[i][token * out..][..out];
                    to.iter_mut().zip(from).zip(bias).for_each(|((to, &v), b)| *to = f32_to_bf16_rne(v + b));
                }
            })?;
            Ok(to)
        };
        Ok(Some((0..images.len()).map(image).collect::<super::Result<_>>()?))
    }

    /// BF16 rows of the first of `images`, as many as share its run, for a request. `loan`: [`Self::encode`].
    pub(crate) fn first(&self, session: &mut DagSession, loan: Option<&Loan<'_>>, images: &[Arc<PreparedImage>]) -> Result<Vec<Vec<u16>>, Fault> {
        let run = self.vit.first_run(images).map_err(|e| Fault::Request(e.to_string()))?;
        self.rows(session, loan, &run, &|| false)
    }

    /// BF16 rows of every image, for a request.
    fn rows(&self, session: &mut DagSession, loan: Option<&Loan<'_>>, images: &[&PreparedImage], stop: &(dyn Fn() -> bool + Sync)) -> Result<Vec<Vec<u16>>, Fault> {
        // Checked here, so a failure below is the card's.
        if images.iter().any(|img| !self.fits(img)) {
            return Err(Fault::Request("image does not fit the on-card vision encoder".into()));
        }
        self.encode(session, loan, images, stop).map_err(|e| Fault::Device(e.to_string()))?.ok_or_else(|| Fault::Request(CANCELLED.into()))
    }

    pub(crate) fn release(self, session: &mut DagSession) -> super::Result<()> {
        self.vit.release(session)
    }
}

const CANCELLED: &str = "the request was cancelled during image encoding";

/// BF16 rows of `img` from the encoder on the host.
fn host_rows(host: &mut HostVision, img: &PreparedImage, stop: &(dyn Fn() -> bool + Sync)) -> Result<Vec<u16>, String> {
    let n = img.n_tokens();
    host.begin_request(n)?;
    let rows = match host.encode_image(img, 0, stop) {
        Ok(HostEncodeOutcome::Completed) => host.embeddings_bytes_slice(0, n).map(bf16s),
        Ok(HostEncodeOutcome::Cancelled) => Err(CANCELLED.into()),
        Err(e) => Err(e),
    };
    host.release_request_embeddings();
    rows
}

/// Where a load places its encoder, decided before the card is opened.
#[derive(Clone)]
pub(crate) enum Site {
    Card(Tower),
    /// Host memory it may hold.
    Host(u64),
}

impl Site {
    /// HBM of the encoder's weights and inputs, and what its layers work in.
    pub(crate) fn hbm_parts(&self) -> super::Result<[u64; 3]> {
        match self {
            Site::Card(tower) => DirectVit::hbm_parts(tower, Hold::Own),
            Site::Host(_) => Ok([0; 3]),
        }
    }

    /// Loads the encoder on the host. Called before the card is opened, so that a host without room for
    /// it leaves the card to the other models.
    pub(crate) fn early(self, store: &SafetensorsStore, vs: &VisionSpec) -> Result<Early, String> {
        Ok(match self {
            Site::Card(tower) => Early::Card(tower),
            Site::Host(budget) => Early::Host(Box::new(HostVision::load(store, vs, budget)?)),
        })
    }
}

/// A load's encoder as the card is opened: the one on the host is loaded, the one on the card is not.
pub(crate) enum Early {
    Card(Tower),
    Host(Box<HostVision>),
}

impl Early {
    /// The encoder, once the card is open. Its layers on the card work in `work`.
    pub(crate) fn finish(
        self,
        session: &mut DagSession,
        kernels: &Path,
        store: &SafetensorsStore,
        vs: &VisionSpec,
        work: Option<Workspace>,
    ) -> super::Result<Encoder> {
        Ok(match self {
            Early::Card(tower) => Encoder::Card(QwenVision::load(session, kernels, store, vs, tower, work)?),
            Early::Host(host) => Encoder::Host(host),
        })
    }
}

/// Where a Direct engine encodes its images.
pub(crate) enum Encoder {
    Card(QwenVision),
    Host(Box<HostVision>),
}

impl Encoder {
    /// BF16 embedding rows of every image.
    /// `loan`: where the encoder works in the workspace of the model's steps.
    pub(crate) fn encode(
        &mut self,
        session: &mut DagSession,
        loan: Option<&Loan<'_>>,
        images: &[&PreparedImage],
        stop: &(dyn Fn() -> bool + Sync),
    ) -> Result<Vec<Vec<u16>>, Fault> {
        match self {
            Encoder::Card(card) => card.rows(session, loan, images, stop),
            Encoder::Host(host) => images.iter().map(|img| host_rows(host, img, stop).map_err(Fault::Request)).collect(),
        }
    }

    pub(crate) fn release(self, session: &mut DagSession) -> super::Result<()> {
        match self {
            Encoder::Card(card) => card.release(session),
            Encoder::Host(_) => Ok(()),
        }
    }
}

/// What the images of `lanes` lanes are encoded with (`None`: the load has no encoder): the encoder on
/// the card ([`QwenVision::first`]), or the one on the host, which moves to its thread.
pub(in crate::engine) fn lane_inputs(encoder: &mut Option<Encoder>, lanes: usize) -> Result<Option<LaneInputs<PreparedImage>>, String> {
    let at = match encoder.take() {
        None => return Ok(None),
        Some(Encoder::Host(mut host)) => LaneEncoder::Host(EncoderThread::start(lanes, move |img, stop| host_rows(&mut host, img, stop))?),
        card => {
            *encoder = card;
            LaneEncoder::Card
        }
    };
    Ok(Some(LaneInputs::new(lanes, at)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::direct_graph::rows_of;
    use crate::engine::direct_vit::card_tests::{cosines, on_card, path};
    use crate::engine::direct_vit::Ready;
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
        let tower = tower(&vs, patches).unwrap();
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

    /// The on-card encoder against the rows of a reference implementation, each picture alone, and
    /// two of every size in one run behind small pictures and behind a large one, up to the last
    /// slots a shared run has: their rows keep their bits. Needs
    /// `GAUDIUM_VIT_MODEL`, `GAUDIUM_VISION_REF_DIR`, `GAUDIUM_KERNELS`, `GAUDIUM_H6` and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_encoder_matches_the_reference() {
        let model = path("GAUDIUM_VIT_MODEL");
        let (vs, store) = (VisionSpec::from_model_dir(&model).unwrap(), SafetensorsStore::open(&model).unwrap());
        let (tower, records, width) = (tower(&vs, 8192).unwrap(), records(&vs), vs.token_row() as usize);
        let largest = records.iter().max_by_key(|r| r.1.n_patches()).unwrap();
        let smallest = records.iter().min_by_key(|r| r.1.n_patches()).unwrap();
        let mut shared: Vec<(usize, usize)> = Vec::new();
        let mut moved = Vec::new();
        on_card(&model, &[tower.clone()], |session, live| {
            live.set_phase("prefill", "encoding images");
            let card = QwenVision::load(session, &path("GAUDIUM_KERNELS"), &store, &vs, tower, None).unwrap();
            for (name, img, want) in &records {
                let mut encode = || {
                    let t0 = Instant::now();
                    let got = card.encode(session, None, &[img], &|| false).unwrap().unwrap().remove(0);
                    (got, t0.elapsed().as_secs_f64() * 1e3)
                };
                let n = img.n_patches();
                let ((got, first), (again, alone)) = (encode(), encode());
                let c = cosines(&got, want, width);
                let rows = |a: &[u16], b: &[u16], w: usize| a.chunks(w).zip(b.chunks(w)).filter(|(a, b)| a != b).count();
                // the rows behind the layers, in runs made here: a request shares one only where that saves time
                let mut layers = |run: &[Patches]| card.vit.encode(session, &run.iter().map(|p| Ready::new(&card.vit.tower, p).unwrap()).collect::<Vec<_>>()).unwrap().remove(0).pop().unwrap();
                let own = || card.patches(img, &|| false).unwrap();
                // the first `k` patches of the largest picture
                let cut = |k: usize| {
                    let mut p = card.patches(&largest.1, &|| false).unwrap();
                    let of = p.rows.len() / largest.1.n_patches();
                    p.rows.truncate(k * of);
                    let of = p.cos.len() / largest.1.n_patches();
                    p.cos.truncate(k * of);
                    p.sin.truncate(k * of);
                    p.windows = vec![k];
                    p
                };
                let step = smallest.1.n_patches().next_multiple_of(128);
                let last = (4096usize.saturating_sub(n)) / 128 * 128;
                let mut moves = Vec::new();
                if shared.iter().filter(|s| s.0 == n).map(|s| s.1).filter(|&at| at == last).count() < 2 {
                    let alone = layers(&[own()]);
                    let small = (1..=4).filter(|others| step * others <= last);
                    let mut runs: Vec<(usize, Vec<Patches>)> = small.map(|others| (step * others, (0..others).map(|_| card.patches(&smallest.1, &|| false).unwrap()).collect())).collect();
                    // (a few slots short of the start: they stay empty)
                    runs.extend([128, 1920, last].into_iter().filter(|at| (1..=last).contains(at)).map(|at| (at, vec![cut(at - 5)])));
                    for (at, mut run) in runs {
                        run.push(own());
                        assert_eq!(super::super::places(&run.iter().map(|p| p.windows.iter().sum()).collect::<Vec<_>>()).last(), Some(&(at..at + n)));
                        moves.push((at, rows(&alone, &layers(&run), card.vit.tower.width as usize)));
                        shared.push((n, at));
                    }
                }
                let changed = [rows(&got, &again, width), moves.iter().map(|m| m.1).sum()];
                eprintln!("{name}: {n} patches, cosine mean {:.6} lowest {:.6}, rows that change in a second run {}, in a shared run by their first slot {moves:?}", c[0], c[1], changed[0]);
                eprintln!("TIME {name}: {n} patches in {first:.0} and {alone:.0} ms");
                moved.push(changed);
                if let Some(dir) = std::env::var_os("GAUDIUM_VIT_OUT") {
                    let bytes: Vec<u8> = got.iter().flat_map(|&v| bf16_to_f32(v).to_le_bytes()).collect();
                    std::fs::write(Path::new(&dir).join(format!("{name}_card.rows")), bytes).unwrap();
                }
            }
            card.release(session).unwrap();
        });
        eprintln!("{} shared runs", shared.len());
        assert!(!shared.is_empty() && moved.iter().all(|m| *m == [0; 2]), "{moved:?}");
    }

    /// An encoder that works in a workspace full of what others left (here: NaNs) gives the bits of one
    /// with a workspace of its own, in programs of every size. Needs the variables of
    /// `card_encoder_matches_the_reference`.
    #[test]
    #[ignore = "needs the card"]
    fn card_encoder_reads_nothing_others_left() {
        use super::super::{card_tests::with_room, room::Room, DirectVit};
        let model = path("GAUDIUM_VIT_MODEL");
        let (vs, store) = (VisionSpec::from_model_dir(&model).unwrap(), SafetensorsStore::open(&model).unwrap());
        let (tower, records) = (tower(&vs, 8192).unwrap(), records(&vs));
        let ways = [Hold::Own, Hold::Lent].map(|hold| (hold, DirectVit::hbm_parts(&tower, hold).unwrap()));
        let work = ways.iter().map(|w| w.1[2]).max().unwrap();
        let bytes = DirectVit::hbm_bytes(&tower).unwrap() + work + ways.iter().map(|(_, [weights, inputs, _])| weights + inputs + (1 << 20)).sum::<u64>();
        let routed = crate::engine::model_spec(&model).is_ok_and(|m| m.is_moe());
        with_room(&model, bytes, routed, |session, live| {
            live.set_phase("prefill", "encoding images");
            let room = session.alloc_hbm(work).unwrap();
            let mut load = |w| QwenVision::load(session, &path("GAUDIUM_KERNELS"), &store, &vs, tower.clone(), w).unwrap();
            let own = load(None);
            let guests = ways.map(|(hold, _)| load(Some(Workspace { buffer: room, span: room.span(), hold })));
            let left = vec![0xffu8; 8 << 20];
            let mut slots = std::collections::BTreeSet::new();
            for (name, img, _) in &records {
                let want = own.encode(session, None, &[img], &|| false).unwrap();
                let size = own.vit.size(img.n_patches()).unwrap().tower.slots;
                for (guest, (hold, _)) in guests.iter().zip(&ways) {
                    for at in (0..work).step_by(left.len()) {
                        session.upload_range(room, at, &left[..left.len().min((work - at) as usize)]).unwrap();
                    }
                    let got = guest.encode(session, Some(&Room::default().lend().unwrap()), &[img], &|| false).unwrap();
                    eprintln!("{name}: {} patches in {size} slots, {hold:?}, same bits {}", img.n_patches(), got == want);
                    assert!(want.is_some() && got == want, "{name}");
                }
                slots.insert(size);
            }
            assert!(guests.iter().all(|g| g.encode(session, None, &[&records[0].1], &|| false).is_err()));
            eprintln!("programs of {slots:?} slots");
            assert_eq!(slots.len(), own.vit.sizes.len());
            guests.into_iter().chain([own]).for_each(|vit| vit.release(session).unwrap());
        });
    }

    /// What the BF16 attention weights of the card keep of each row, against a softmax in F64 of the scores the
    /// card read, at several depths of the encoder: the score blocks of a layer's last three products.
    /// Needs the variables of `card_encoder_matches_the_reference`.
    #[test]
    #[ignore = "needs the card"]
    fn card_weights_keep_their_rows() {
        let model = path("GAUDIUM_VIT_MODEL");
        let (vs, store) = (VisionSpec::from_model_dir(&model).unwrap(), SafetensorsStore::open(&model).unwrap());
        let (tower, records) = (tower(&vs, 8192).unwrap(), records(&vs));
        let mut worst = 0f64;
        on_card(&model, &[tower.clone()], |session, live| {
            live.set_phase("prefill", "encoding images");
            let card = QwenVision::load(session, &path("GAUDIUM_KERNELS"), &store, &vs, tower, None).unwrap();
            for (name, img, _) in &records {
                let n = img.n_patches();
                let (heads, slots, block) = { let t = &card.vit.size(n).unwrap().tower; (t.heads as usize, t.slots as usize, t.score_rows() as usize) };
                let layers = card.vit.tower.layers();
                for depth in [1, layers / 3, 2 * layers / 3, layers] {
                    card.vit.enter(session, &[Ready::new(&card.vit.tower, &card.patches(img, &|| false).unwrap()).unwrap()]).unwrap();
                    card.vit.layers(session, n, 0..depth).unwrap();
                    let units = heads * slots.div_ceil(block);
                    // per row: the sum of its weights, how far they are off in all, what fell on zeros, how many keys it spreads over
                    let mut rows: Vec<[f64; 4]> = Vec::new();
                    for unit in units - 3..units {
                        let first = unit % slots.div_ceil(block) * block;
                        let used = block.min(n.saturating_sub(first));
                        if used == 0 {
                            continue;
                        }
                        let l = &card.vit.size(n).unwrap().layout;
                        let (s, w) = (l.scores[unit % 3], l.weights[unit % 3]);
                        let scores = card.vit.get(session, rows_of(s, slots as u32, 4, 0, used as u32).unwrap()).unwrap();
                        let weights = card.vit.get(session, rows_of(w, slots as u32, 2, 0, used as u32).unwrap()).unwrap();
                        let mut of = vec![0f64; used * 4];
                        rows::par_rows(&mut of, 4, |row, to| {
                            let score = |k: usize| f64::from(f32::from_bits(u32::from(scores[2 * (row * slots + k)]) | u32::from(scores[2 * (row * slots + k) + 1]) << 16));
                            // within 128 keys, key i is at lane 2 i and key 64 + i at 2 i + 1
                            let weight = |k: usize| f64::from(bf16_to_f32(weights[row * slots + k / 128 * 128 + k % 64 * 2 + k / 64 % 2]));
                            let top = (0..n).map(score).fold(f64::MIN, f64::max);
                            let sum: f64 = (0..n).map(|k| (score(k) - top).exp()).sum();
                            for k in 0..n {
                                let (want, got) = ((score(k) - top).exp() / sum, weight(k));
                                to[0] += got;
                                to[1] += (got - want).abs();
                                to[2] += if got == 0.0 { want } else { 0.0 };
                                to[3] += want * want;
                            }
                            assert!((n..slots).all(|k| weight(k) == 0.0), "a weight outside the picture");
                        }).unwrap();
                        rows.extend(of.as_chunks::<4>().0);
                    }
                    let of = |i: usize| {
                        let all = rows.iter().map(|r| r[i]);
                        [all.clone().fold(f64::MAX, f64::min), all.clone().sum::<f64>() / rows.len() as f64, all.fold(f64::MIN, f64::max)]
                    };
                    let ([low, mean, high], off, lost) = (of(0), of(1), of(2));
                    let mut spread: Vec<f64> = rows.iter().map(|r| 1.0 / r[3]).collect();
                    spread.sort_by(f64::total_cmp);
                    eprintln!(
                        "{name}: {n} patches, layer {depth}, {} rows: sum of weights {low:.6} .. {high:.6}, mean {mean:.6}; off in all: mean {:.6}, most {:.6}; on zero weights: most {:.2e}; spread over {:.0} keys (median), {:.0} (most)",
                        rows.len(), off[1], off[2], lost[2], spread[spread.len() / 2], spread[spread.len() - 1],
                    );
                    worst = worst.max(off[2]);
                }
            }
            card.release(session).unwrap();
        });
        assert!(worst < 0.01, "{worst}");
    }

    /// Where the time of a picture goes, for runs of several sizes, and what an encoder for pictures of
    /// `GAUDIUM_VIT_PATCHES` (8,192) takes. Needs `GAUDIUM_VIT_MODEL`, `GAUDIUM_KERNELS`, `GAUDIUM_H6`
    /// and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_times_of_a_picture() {
        let model = path("GAUDIUM_VIT_MODEL");
        let (vs, store) = (VisionSpec::from_model_dir(&model).unwrap(), SafetensorsStore::open(&model).unwrap());
        let largest = std::env::var("GAUDIUM_VIT_PATCHES").map_or(8192, |v| v.parse().unwrap());
        let tower = tower(&vs, largest).unwrap();
        let ms = |t0: Instant| t0.elapsed().as_secs_f64() * 1e3;
        on_card(&model, &[tower.clone()], |session, live| {
            live.set_phase("prefill", "timing the vision encoder");
            let (t0, free) = (Instant::now(), session.free_command_pages());
            let card = QwenVision::load(session, &path("GAUDIUM_KERNELS"), &store, &vs, tower, None).unwrap();
            eprintln!("TIME load {:.0} ms, {} command pages", ms(t0), free - session.free_command_pages());
            for side in [16u64, 32, 44, 64, 90].into_iter().filter(|s| s * s <= largest) {
                let edge = side * vs.patch;
                let rgb = (0..edge * edge * 3).map(|i| (i * i / 7 % 251) as u8).collect();
                let img = prepare_image(&RgbImage { width: edge as usize, height: edge as usize, data: rgb }, &vs).unwrap();
                let n = img.n_patches();
                for round in 0..2 {
                    let t0 = Instant::now();
                    let rows = Ready::new(&card.vit.tower, &card.patches(&img, &|| false).unwrap()).unwrap();
                    let front = ms(t0);
                    let t0 = Instant::now();
                    let counts = card.vit.enter(session, &[rows]).unwrap();
                    let enter = ms(t0);
                    let t0 = Instant::now();
                    card.vit.layers(session, n, 0..card.vit.tower.layers()).unwrap();
                    let layers = ms(t0);
                    let t0 = Instant::now();
                    let merged = card.vit.leave(session, &counts, false).unwrap();
                    let leave = ms(t0);
                    let t0 = Instant::now();
                    card.vit.adapt(session, 0, &merged, &[img.n_tokens()]).unwrap();
                    eprintln!("TIME {n} patches, round {round}: host front {front:.1}, upload {enter:.1}, layers {layers:.1}, rows back {leave:.1}, merger {:.1} ms", ms(t0));
                }
                // one layer with a wait of the host at every window
                let layer = &card.vit.size(n).unwrap().layer;
                let runs = session.run_sequence_profiled(&layer.each_ref()).unwrap();
                eprintln!("TIME {n} patches, a layer: {:.2} ms, {} command pages", runs.wall.as_secs_f64() * 1e3, layer.iter().map(|part| part.command_pages()).sum::<usize>());
            }
            card.release(session).unwrap();
        });
    }

    /// The on-card encoder against the host one. Needs the variables of [`input`], `GAUDIUM_KERNELS`,
    /// `GAUDIUM_H6` and the card.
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
            let card = QwenVision::load(session, &kernels, &store, &vs, tower, None).unwrap();
            let got = card.encode(session, None, &run, &|| false).unwrap().unwrap();
            // the same bits in a run of its own and beside others
            assert!(got[0] == got[2] && got[0] == card.encode(session, None, &run[..1], &|| false).unwrap().unwrap()[0]);
            card.release(session).unwrap();
            let mut host = Encoder::Host(Box::new(HostVision::load(&store, &vs, 0).unwrap()));
            let want = host.encode(session, None, &run[..2], &|| false).unwrap();
            for (i, got) in got.iter().enumerate() {
                let c = cosines(got, &want[i % 2], width);
                eprintln!("image {i}: cosine mean {:.6} lowest {:.6}", c[0], c[1]);
                worst.push(c[0]);
            }
        });
        assert!(worst.iter().all(|&c| c > 0.99), "{worst:?}");
    }
}
