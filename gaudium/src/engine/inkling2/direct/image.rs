//! Images of Inkling 2 Direct: the checkpoint's vision tower on the shared on-card encoder
//! ([`crate::engine::direct_vit`]), and the images of the lanes' requests.
//!
//! The host pads and cuts an image, embeds its patches, adds their positions, puts the class row in
//! front and norms all of them. The layers and the two dense steps behind the merge run on the card. A
//! layer's scales are part of the weights and the bias of the projection they follow.
//!
//! An image takes one row of the prompt for each of its tiles: the encoder's rows stand there in place
//! of the embedded placeholders ([`super::runtime::Engine::tile`]).
use crate::engine::direct_image::{image_ids, image_runs, ImageLimits};
use crate::engine::direct_vit::{room::Loan, rows::{par_rows, wide}, AdapterWeights, DirectVit, Form, Hold, LayerWeights, Norm, Patches, Projection, Tower, Workspace};
use crate::engine::inkling2::vision::{interp_taps, inv_freq, rope_positions, rope_row, vision_spec, IkvDims, StTower, TowerSource};
use crate::engine::lane_media::{Fault, LaneEncoder, LaneImages, LaneInputs};
use crate::engine::shared::prefix_cache::ImageId;
use crate::engine::EngineConfig;
use crate::fp8::{bf16_to_f32, f32_to_bf16_rne};
use crate::safetensors::SafetensorsStore;
use crate::vision::host_vit::{gemm_bf16_linear, host_vision_threads, layer_norm_rows, LayerNormWeights, PackedLinear};
use crate::vision::{PreparedImage, VisionSpec};
use crate::verified::VisDevice;
use g2cf_exec::runtime::dag::DagSession;
use std::{path::Path, sync::Arc};

type Reply<T> = Result<T, String>;

/// Outputs of the encoder's dense steps come in steps of this many.
const OUTPUTS: u64 = 512;
/// The rows in front of an image's patches: its class row.
const LEAD: u64 = 1;

/// The image input of a load.
#[derive(Clone, Debug)]
pub(crate) struct Images {
    pub(crate) spec: VisionSpec,
    pub(crate) dims: IkvDims,
    pub(crate) tower: Tower,
    /// What the encoder keeps in the prompt scratch beside its own ([`hold`]).
    pub(crate) hold: Hold,
}

/// How the encoder of a load holds what it works on. `keeps`: whether a load that does so keeps a prompt
/// position on every lane. The encoder lends its largest buffers only where nothing would be kept
/// otherwise: every other load stays as it is, and its pictures cost no more.
// TODO(rusty-bends-overhaul): a load that keeps a prompt with `Hold::Own` has it, and one with `Hold::Lent`
// keeps a prompt that it would not keep otherwise.
pub(super) fn hold(keeps: impl Fn(Hold) -> bool) -> Hold {
    if !keeps(Hold::Own) && keeps(Hold::Lent) { Hold::Lent } else { Hold::Own }
}

impl Images {
    /// Host memory of [`CardVision::load`]: [`Front`] stays in host memory, while the adapter
    /// projections stay alive beside one layer at a time, its padded upload buffer, or the zero
    /// and rotation tables written during [`DirectVit::load`].
    // TODO(rusty-bends-overhaul): keeps covers Front and scratch covers every transient host
    // buffer alive at one moment during CardVision::load.
    pub(super) fn host_stage(&self) -> crate::hostmem::Stage {
        let (d, t) = (&self.dims, &self.tower);
        let keeps = Front::bytes(d);
        let adapter = d.proj.saturating_mul(d.merged().saturating_add(d.out)).saturating_mul(2);
        let layer_w = 4u64
            .saturating_mul(d.hid.saturating_mul(d.hid).saturating_mul(2).saturating_add(d.hid.saturating_mul(4)))
            .saturating_add(2u64.saturating_mul(d.inter.saturating_mul(d.hid).saturating_mul(2)))
            .saturating_add(d.inter.saturating_add(d.hid).saturating_mul(4))
            .saturating_add(4u64.saturating_mul(d.hid.saturating_mul(4)));
        let inner = u64::from(t.mlp).next_multiple_of(256);
        let wide = u64::from(t.heads).saturating_mul(128);
        let layer_pad = u64::from(t.width)
            .saturating_mul(inner.max(wide))
            .saturating_mul(2)
            .max(d.hid.saturating_mul(d.inter.max(d.hid)).saturating_mul(2));
        let adapter_pad = t
            .adapter
            .windows(2)
            .map(|w| u64::from(w[0]).saturating_mul(u64::from(w[1])).saturating_mul(2))
            .max()
            .unwrap_or(0);
        let input_zero = if self.hold == Hold::Own {
            u64::from(t.width).saturating_mul(u64::from(t.slots)).saturating_mul(4)
        } else {
            0
        };
        let merged_zero = t
            .adapter
            .first()
            .map_or(0, |&k| u64::from(k).saturating_mul(u64::from(t.tokens())).saturating_mul(2));
        let turn_table = u64::from(t.slots).saturating_mul(128 * 4);
        let transient = layer_w
            .saturating_add(layer_pad)
            .max(adapter_pad)
            .max(input_zero)
            .max(merged_zero)
            .max(turn_table);
        crate::hostmem::Stage {
            what: "loading the vision tower",
            keeps,
            scratch: adapter.saturating_add(transient),
        }
    }

    /// What a load of `cfg` takes of images (`None`: none).
    // TODO(rusty-bends-overhaul): a load that takes images has an encoder for the largest one it admits.
    pub(super) fn of(cfg: &EngineConfig) -> Reply<Option<Self>> {
        if cfg.vision_max_patches == 0 {
            return Ok(None);
        }
        if cfg.vision_device != VisDevice::VisCard {
            return Err("Inkling 2 Direct encodes images on the card alone (--model-vision <id>=card:<patches>)".into());
        }
        if cfg.vision_gelu_bf16 {
            return Err("the vision tower of Inkling 2 Direct evaluates its GELU in F32 alone, without --vision-gelu-bf16".into());
        }
        let read = |name: &str| std::fs::read_to_string(cfg.model_dir.join(name));
        let config = read("config.json").map_err(|e| format!("load config.json: {e}"))?;
        let dims = IkvDims::from_config_json(&config)?;
        let spec = vision_spec(&config, read("processor_config.json").ok().as_deref())?;
        Ok(Some(Self { tower: tower(&dims, cfg.vision_max_patches)?, spec, dims, hold: Hold::Own }))
    }
}

/// The tower for images of up to `patches` patches.
pub(crate) fn tower(d: &IkvDims, patches: u64) -> Reply<Tower> {
    let word = |n: u64| u32::try_from(n).map_err(|_| "Inkling 2 vision tower sizes past 32 bits".to_string());
    // (a whole number of tokens)
    let rows = patches - patches % d.ppt() + LEAD;
    if Tower::check_patches(rows).is_err() {
        let mut most = patches;
        while Tower::check_patches(most + LEAD).is_err() {
            most = (most - 1) / d.ppt() * d.ppt();
        }
        return Err(format!("Inkling 2 Direct takes images of up to {most} patches ({} tokens), not {patches} (--vision-max-patches)", most / d.ppt()));
    }
    Ok(Tower {
        form: Form::PreNorm,
        width: word(d.hid)?,
        heads: word(d.nh)?,
        head_dim: word(d.dh)?,
        // every two neighbouring elements of a head turn on their own
        turns: word(d.dh / 2)?,
        mlp: word(d.inter)?,
        whole: vec![true; d.layers as usize],
        eps: d.eps,
        last_norm: false,
        lead: LEAD as u32,
        gelu_tanh: false,
        clips: false,
        slots: Tower::slots_for(rows, word(d.ppt())?),
        merge: word(d.ppt())?,
        adapter: [d.merged(), d.proj, d.out.next_multiple_of(OUTPUTS)].map(word).into_iter().collect::<Reply<_>>()?,
        adapter_tanh: false,
        taps: vec![],
        activations: 1,
    })
}

fn words(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>().0.iter().map(|&b| u16::from_le_bytes(b)).collect()
}

fn floats(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>().0.iter().map(|&b| bf16_to_f32(u16::from_le_bytes(b))).collect()
}

/// The host's part in front of the first layer.
struct Front {
    patch: PackedLinear,
    /// The learned table of positions, `[grid^2, hid]`.
    table: Vec<f32>,
    class: Vec<f32>,
    norm: LayerNormWeights,
}

impl Front {
    /// Host memory [`Self::load`] keeps for the lifetime of the vision tower: the packed patch
    /// projection, the f32 position table, the class embedding and the pre-layer norm.
    // TODO(rusty-bends-overhaul): bytes covers every heap buffer held by Front.
    fn bytes(d: &IkvDims) -> u64 {
        PackedLinear::bytes_of(d.hid, d.row_len())
            .saturating_add(d.grid.saturating_mul(d.grid).saturating_mul(d.hid).saturating_mul(4))
            .saturating_add(d.hid.saturating_mul(4))
            .saturating_add(LayerNormWeights::bytes_of(d.hid))
    }

    fn load(src: &dyn TowerSource, d: &IkvDims) -> Reply<Self> {
        let at = |name: &str| format!("backbone.embeddings.{name}");
        let (hid, row) = (d.hid as usize, d.row_len() as usize);
        let patch = src.bf16(&at("patch_embedding.weight"), &[d.hid, d.row_len()])?;
        let (class, place) = (src.f32s(&at("class_embedding"), d.hid)?, src.f32s(&at("cls_position_embedding"), d.hid)?);
        Ok(Self {
            patch: PackedLinear::from_bf16_bytes(&patch, &vec![0; 2 * hid], hid, row),
            table: floats(&src.bf16(&at("position_embedding"), &[d.grid * d.grid, d.hid])?),
            class: class.iter().zip(&place).map(|(a, b)| a + b).collect(),
            norm: LayerNormWeights { w: src.f32s("backbone.ln_pre.weight", d.hid)?, b: src.f32s("backbone.ln_pre.bias", d.hid)?, eps: d.eps },
        })
    }

    /// The rows that enter the first layer: the class row, then the patches in the order of their tokens.
    fn rows(&self, d: &IkvDims, img: &PreparedImage) -> Reply<Vec<f32>> {
        let (hid, n, threads) = (d.hid as usize, img.n_patches(), host_vision_threads());
        let pixels = wide(&img.pixels, d.row_len() as usize)?;
        let mut x = vec![0f32; (n + 1) * hid];
        x[..hid].copy_from_slice(&self.class);
        gemm_bf16_linear(&pixels, &self.patch, &mut x[hid..], n, false, threads, &|| false)?;
        let taps = interp_taps(img.grid_h, img.grid_w, d.grid as usize, d.merge as usize);
        par_rows(&mut x[hid..], hid, |i, row| {
            let (at, w) = &taps[i];
            for (c, v) in row.iter_mut().enumerate() {
                *v += at.iter().zip(w).map(|(&at, w)| self.table[at * hid + c] * w).sum::<f32>();
            }
        })?;
        let mut y = vec![0f32; x.len()];
        layer_norm_rows(&x, &mut y, &self.norm, n + 1, hid, threads, &|| false)?;
        Ok(y)
    }
}

/// `p`'s outputs times `scale`.
fn scaled(p: Projection, scale: &[f32]) -> Reply<Projection> {
    if scale.len() * p.inputs != p.weight.len() || p.bias.len() != scale.len() {
        return Err("an Inkling 2 vision layer's scale does not match its projection".into());
    }
    let weight = p.weight.chunks_exact(p.inputs).zip(scale).flat_map(|(row, &g)| row.iter().map(move |&w| f32_to_bf16_rne(bf16_to_f32(w) * g))).collect();
    let bias = p.bias.iter().zip(scale).map(|(b, g)| b * g).collect();
    Projection::new(weight, p.inputs, bias)
}

fn projection(src: &dyn TowerSource, name: &str, [outputs, inputs]: [u64; 2], bias: bool) -> Reply<Projection> {
    let weight = words(&src.bf16(&format!("{name}.weight"), &[outputs, inputs])?);
    let bias = if bias { src.f32s(&format!("{name}.bias"), outputs)? } else { vec![] };
    Projection::new(weight, inputs as usize, bias)
}

fn layer(src: &dyn TowerSource, d: &IkvDims, i: usize) -> Reply<LayerWeights> {
    let at = |name: &str| format!("backbone.layers.{i}.{name}");
    let norm = |name: &str| -> Reply<Norm> { Ok(Norm { weight: src.f32s(&at(&format!("{name}.weight")), d.hid)?, bias: src.f32s(&at(&format!("{name}.bias")), d.hid)? }) };
    let dense = |name: &str, shape| projection(src, &at(name), shape, true);
    let own = [d.hid, d.hid];
    Ok(LayerWeights {
        norm1: norm("ln_1")?,
        qkv: [dense("self_attn.q_proj", own)?, dense("self_attn.k_proj", own)?, dense("self_attn.v_proj", own)?],
        out: scaled(dense("self_attn.out_proj", own)?, &src.f32s(&at("ls_1.gamma"), d.hid)?)?,
        norm2: norm("ln_2")?,
        up: dense("mlp.c_fc", [d.inter, d.hid])?,
        down: scaled(dense("mlp.c_proj", [d.hid, d.inter])?, &src.f32s(&at("ls_2.gamma"), d.hid)?)?,
        gate: None,
        sandwich: None,
    })
}

/// The vision tower of a load, on the card.
pub(crate) struct CardVision {
    dims: IkvDims,
    front: Front,
    vit: DirectVit,
}

impl CardVision {
    /// Places the encoder in the session's data arena and uploads the checkpoint's weights. Its layers
    /// work in `work`, where the model leaves nothing between two of its programs, or in bytes of their own.
    pub(crate) fn load(session: &mut DagSession, kernels_dir: &Path, store: &SafetensorsStore, dims: IkvDims, tower: Tower, work: Option<Workspace>) -> Result<Self, Box<dyn std::error::Error>> {
        let src = StTower(store);
        let front = Front::load(&src, &dims)?;
        let adapter = [projection(&src, "proj_in", [dims.proj, dims.merged()], false)?, projection(&src, "proj_out", [dims.out, dims.proj], false)?];
        let vit = DirectVit::open_in(session, kernels_dir, tower, work)?;
        let loaded = vit.load(session, |i| layer(&src, &dims, i), None, &adapter.map(|projection| AdapterWeights { projection }));
        if let Err(e) = loaded {
            return Err(crate::engine::direct_refusal::preparation_failed(e, vit.release(session)));
        }
        Ok(Self { dims, front, vit })
    }

    fn fits(&self, img: &PreparedImage) -> bool {
        self.vit.fits(img.n_patches()) && img.n_patches().is_multiple_of(self.dims.ppt() as usize) && img.pixels.len() as u64 == img.n_patches() as u64 * self.dims.row_len()
    }

    fn patches(&self, img: &PreparedImage) -> Reply<Patches> {
        let (cos, sin) = angles(&self.dims, img);
        Ok(Patches { rows: self.front.rows(&self.dims, img)?, cos, sin, windows: vec![img.n_patches() + 1] })
    }

    /// The embedding rows of every image, BF16. `loan`: leave to work where the model does ([`Self::load`]).
    pub(crate) fn encode(&self, session: &mut DagSession, loan: Option<&Loan<'_>>, images: &[&PreparedImage]) -> Result<Vec<Vec<u16>>, Box<dyn std::error::Error>> {
        let (hid, out) = (self.dims.hid as usize, self.dims.out as usize);
        let sizes: Vec<usize> = images.iter().map(|i| i.n_patches()).collect();
        // (the class row is part of no token, and the patches of one follow each other)
        let rows = self.vit.run_tapped(session, loan, &sizes, |i| Ok(self.patches(images[i])?), |_, _, rows| Ok(rows[hid..].to_vec()), &|| false)?;
        let wide = out.next_multiple_of(OUTPUTS as usize);
        let narrow = |rows: Vec<f32>| rows.chunks_exact(wide).flat_map(|r| r[..out].iter().map(|&v| f32_to_bf16_rne(v))).collect();
        Ok(rows.and_then(|mut all| all.pop()).ok_or("an image without rows")?.into_iter().map(narrow).collect())
    }

    /// The rows of the first of `images`, as many as share its run, for a request.
    pub(super) fn first(&self, session: &mut DagSession, loan: &Loan<'_>, images: &[Arc<PreparedImage>]) -> Result<Vec<Vec<u16>>, Fault> {
        let run = self.vit.first_run(images).map_err(|e| Fault::Request(e.to_string()))?;
        // (checked here: a failure below is the card's)
        if run.iter().any(|img| !self.fits(img)) {
            return Err(Fault::Request("an image does not fit the Inkling 2 vision tower".into()));
        }
        self.encode(session, Some(loan), &run).map_err(|e| Fault::Device(e.to_string()))
    }

    pub(super) fn release(self, session: &mut DagSession) -> Result<(), Box<dyn std::error::Error>> {
        self.vit.release(session)
    }
}

/// The cosines and sines of the pairs of every row's head: `[1 + patches, dh / 2]`.
fn angles(d: &IkvDims, img: &PreparedImage) -> (Vec<f32>, Vec<f32>) {
    let inv = inv_freq(d.dh, d.theta);
    let (mut cos, mut sin) = (vec![], vec![]);
    for at in rope_positions(img.grid_h, img.grid_w, d.merge as usize) {
        // (both elements of a pair have the same angle)
        let (c, s) = rope_row(at, &inv);
        cos.extend(c.into_iter().step_by(2));
        sin.extend(s.into_iter().step_by(2));
    }
    (cos, sin)
}

/// The images of the lanes' requests.
pub(super) struct Pictures {
    pub(super) images: LaneImages,
    /// Those of each lane's request as the table of kept prompts compares them.
    marks: Vec<Vec<ImageId>>,
}

impl Pictures {
    pub(super) fn new(cfg: &EngineConfig, lanes: usize, spec: VisionSpec) -> Self {
        let limits = ImageLimits::new("Inkling 2", cfg, Some(&spec));
        Self { images: LaneImages::new(spec, limits, LaneInputs::new(lanes, LaneEncoder::Card)), marks: vec![vec![]; lanes] }
    }

    /// The request of lane `lane` with this `prompt` begins, with the images the lane was brought.
    // TODO(rusty-bends-overhaul): every placeholder of the prompt is a row of exactly one image, and a
    // request without images leaves none of an earlier one in place.
    pub(super) fn begin(&mut self, lane: usize, prompt: &[i32]) -> Reply<()> {
        let (pads, marks) = (self.images.spec.pads(), &mut self.marks[lane]);
        marks.clear();
        self.images.inputs.begin(lane, prompt, |images| {
            let runs = image_runs(prompt, |t| pads.contains(&t), images)?;
            *marks = image_ids(images, &runs);
            Ok(runs)
        })
    }

    /// What the rows of lane `lane`'s prompt hold beside its tokens: the mark of its dose, then its pictures.
    // TODO(rusty-bends-overhaul): two requests with equal marks have an equal dose and equal pictures at
    // equal rows, so no prompt goes on from rows that were read with another picture or another dose.
    pub(super) fn beside(own: Option<&Self>, lane: usize, dose: Option<ImageId>) -> Vec<ImageId> {
        dose.into_iter().chain(own.into_iter().flat_map(|p| p.marks[lane].iter().copied())).collect()
    }

    /// Lane `lane`'s request ended.
    pub(super) fn ended(&mut self, lane: usize) {
        self.images.inputs.forget(lane);
        self.marks[lane].clear();
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::inkling2::vision::{prepare_tiles, tests::{spec, synthetic, CONFIG}};

    fn dims() -> IkvDims {
        IkvDims::from_config_json(CONFIG).unwrap()
    }

    /// The tower for images of up to `patches` patches.
    pub(crate) fn inkling(patches: u64) -> Tower {
        tower(&dims(), patches).unwrap()
    }

    /// The class row has a slot beside the patches, and what does not fit names the most that does.
    #[test]
    fn the_class_row_has_its_own_slot() {
        assert_eq!([1000, 1024, 4092, 4096, 8188].map(|n| inkling(n).slots), [1024, 2048, 4096, 5120, 8192]);
        for n in [256, 4096, 8188] {
            let t = inkling(n);
            assert!(t.slots as u64 > n && DirectVit::hbm_bytes(&t).is_ok());
            assert_eq!((t.lead, t.last_norm, t.turns, t.adapter.as_slice()), (1, false, 32, &[4096, 4096, 2560][..]));
        }
        let why = tower(&dims(), 8192).unwrap_err();
        assert!(why.contains("up to 8188 patches (2047 tokens), not 8192"), "{why}");
    }

    /// The encoder lends its buffers where a load keeps a prompt by that alone. Four lanes of 262,144
    /// positions with drafts and FP8 experts keep one without that, and do it on a card with less room;
    /// loads that keep one anyway, or none either way, have the plan they had.
    // TODO(rusty-bends-overhaul): see [`hold`].
    #[test]
    fn the_encoder_lends_its_buffers_only_where_a_prompt_is_kept_by_that() {
        use crate::engine::{direct_hbm, direct_lanes::LaneKeep, direct_owner, inkling2::direct::{draft, plan}};
        use g2cf_exec::runtime::dag::{MAX_COMPACT_SHARED_BYTES, MAX_COMPACT_WIDE_SHARED_BYTES};
        let tower = inkling(4096);
        let parts = |hold| DirectVit::hbm_parts(&tower, hold).unwrap();
        let ([weights, own, work], [same, rest, lent]) = (parts(Hold::Own), parts(Hold::Lent));
        assert_eq!(weights, same);
        // (what moves is as large in the workspace, whole pages aside)
        assert!(own - rest > 51 << 20 && (lent - work).abs_diff(own - rest) <= 4096, "{own} {rest} {work} {lent}");
        // (a served load of several lanes has the wide command area too)
        let wide = MAX_COMPACT_WIDE_SHARED_BYTES - MAX_COMPACT_SHARED_BYTES - direct_owner::wide_commands(4);
        let limit = direct_hbm::limit().unwrap() - wide;
        let within = |limit: u64, max_ctx: u64, lanes: usize, fp8: bool, slots: u64, vision: [u64; 3]| {
            let d = draft::tests::drafting(fp8);
            plan::fit_lanes(&d, max_ctx, limit, lanes, LaneKeep { slots, ..LaneKeep::default() }, plan::TapRows::default(), vision, plan::MIN_TILE)
        };
        let of = |max_ctx, lanes, fp8| hold(|hold| within(limit, max_ctx, lanes, fp8, 1, parts(hold)).is_ok());
        assert_eq!(of(262_144, 4, true), Hold::Own);
        // with tiles of 256 rows, the attention over the far end in halves, and of 1,024 in a load that keeps
        // nothing
        let of_slots = |slots| within(limit, 262_144, 4, true, slots, parts(Hold::Own)).unwrap();
        for (what, p, rows, halves) in [("a kept prompt", of_slots(1), 256, true), ("none", of_slots(0), 1024, false)] {
            eprintln!("4 x 262144 with pictures and {what}: {} of {limit} bytes, {}-row tiles, in halves {}", p.serving_bytes().unwrap(), p.tile, p.attend != u64::MAX);
            assert_eq!((p.tile, p.attend != u64::MAX), (rows, halves), "{what}");
        }
        // a byte less than the narrowest tiles need beside an encoder with buffers of its own
        let limit = {
            let keep = LaneKeep { slots: 1, ..LaneKeep::default() };
            let mut p = plan::build_lanes(&draft::tests::drafting(true), 262_144, plan::MIN_TILE, 4, keep).unwrap();
            (p.vision, p.scratch) = ([weights, own], p.scratch.max(work));
            p.serving_bytes().unwrap() - 1
        };
        let fit = |slots, vision| within(limit, 262_144, 4, true, slots, vision);
        assert_eq!(hold(|hold| fit(1, parts(hold)).is_ok()), Hold::Lent);
        let kept = fit(1, parts(Hold::Lent)).unwrap();
        assert_eq!((kept.keep.slots, kept.lanes, kept.max_ctx), (1, 4, 262_144));
        // the prompt scratch holds what moved there
        assert!(kept.scratch >= lent && kept.serving_bytes().unwrap() <= limit);
        eprintln!("4 x 262144 with pictures: {} of {limit} bytes, {}-row tiles", kept.serving_bytes().unwrap(), kept.tile);
        for (max_ctx, lanes) in [(65_536, 4), (131_072, 8), (262_144, 2)] {
            for fp8 in [true, false] {
                assert_eq!(of(max_ctx, lanes, fp8), Hold::Own, "{lanes} x {max_ctx}, FP8 {fp8}");
            }
        }
        // the rule itself
        let rule = |own, lent| hold(|h| if h == Hold::Own { own } else { lent });
        assert_eq!([rule(true, true), rule(true, false), rule(false, false), rule(false, true)], [Hold::Own, Hold::Own, Hold::Own, Hold::Lent]);
    }

    /// What the encoder cannot do is refused before a file is read.
    #[test]
    fn a_load_says_what_its_encoder_cannot_do() {
        let of = |set: fn(&mut EngineConfig)| {
            let mut cfg = EngineConfig::new("none".into(), "k".into());
            cfg.vision_max_patches = 4096;
            set(&mut cfg);
            Images::of(&cfg)
        };
        assert!(of(|c| c.vision_max_patches = 0).unwrap().is_none());
        assert!(of(|c| c.vision_device = VisDevice::VisHost).unwrap_err().contains("on the card alone"));
        assert!(of(|c| c.vision_gelu_bf16 = true).unwrap_err().contains("--vision-gelu-bf16"));
        assert!(of(|_| ()).unwrap_err().contains("config.json"));
    }

    #[test]
    fn a_layers_scale_is_part_of_its_projection() {
        let words = |v: &[f32]| v.iter().map(|&v| f32_to_bf16_rne(v)).collect::<Vec<_>>();
        let p = || Projection::new(words(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), 3, vec![7.0, 8.0]).unwrap();
        let q = scaled(p(), &[0.5, -2.0]).unwrap();
        assert_eq!((q.weight, q.bias, q.inputs), (words(&[0.5, 1.0, 1.5, -8.0, -10.0, -12.0]), vec![3.5, -16.0], 3));
        assert!(scaled(p(), &[1.0; 3]).is_err());
    }

    /// The class row does not turn; every other row turns by its own place, in the order of the tokens.
    #[test]
    fn every_row_has_the_angles_of_its_place() {
        let (d, img) = (dims(), prepare_tiles(&synthetic(81, 41), &spec()).unwrap());
        let (cos, sin) = angles(&d, &img);
        let pairs = d.dh as usize / 2;
        assert_eq!((img.grid_h, img.grid_w, cos.len(), sin.len()), (4, 6, 25 * pairs, 25 * pairs));
        assert!(cos[..pairs].iter().all(|&c| c == 1.0) && sin[..pairs].iter().all(|&s| s == 0.0));
        let inv = inv_freq(d.dh, d.theta);
        for (row, &at) in rope_positions(4, 6, 2).iter().enumerate() {
            let (c, s) = rope_row(at, &inv);
            for i in 0..pairs {
                assert_eq!([c[2 * i], s[2 * i]], [c[2 * i + 1], s[2 * i + 1]], "both elements of a pair turn together");
                assert_eq!([cos[row * pairs + i], sin[row * pairs + i]], [c[2 * i], s[2 * i]]);
            }
        }
    }

    /// A request's images lie on its placeholders, and one that does not match them is refused and
    /// leaves nothing.
    #[test]
    fn a_requests_images_lie_on_its_placeholders() {
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        cfg.vision_max_patches = 4096;
        let mut p = Pictures::new(&cfg, 2, spec());
        let pad = p.images.spec.pads()[0];
        let image = |w| prepare_tiles(&synthetic(w, 40), &spec()).unwrap();
        // two images of 1 and 2 tiles
        let prompt = [5, pad, 6, pad, pad, 7];
        p.images.inputs.bring(1, vec![image(40), image(80)]);
        p.begin(1, &prompt).unwrap();
        let marks = |p: &Pictures, lane| Pictures::beside(Some(p), lane, None);
        assert_eq!((marks(&p, 1).len(), marks(&p, 0).len()), (2, 0));
        let first = marks(&p, 1);
        let rows = |p: &Pictures| p.images.inputs.lane(1).rows_in(0..6, 4).map(|r| r.len());
        assert!(rows(&p).is_err(), "no row of them is there yet");
        // the same prompt with another image is another prompt
        p.images.inputs.bring(1, vec![image(39), image(80)]);
        p.begin(1, &prompt).unwrap();
        assert_ne!(marks(&p, 1), first);
        for (images, prompt) in [(vec![image(80)], &prompt[..]), (vec![image(80)], &[5, pad, 6]), (vec![], &[pad]), (vec![image(40)], &[5])] {
            p.images.inputs.bring(1, images);
            assert!(p.begin(1, prompt).is_err());
            assert!(marks(&p, 1).is_empty() && rows(&p) == Ok(0));
        }
        p.images.inputs.bring(1, vec![image(40)]);
        p.begin(1, &[pad]).unwrap();
        p.ended(1);
        assert!(marks(&p, 1).is_empty());
        // the next request has no images
        p.begin(1, &[5, 6]).unwrap();
        assert_eq!(rows(&p), Ok(0));
    }

    /// A chat goes on from rows that were read with the same pictures at the same dose, and from no others:
    /// with another picture from the rows in front of it, at another dose from none.
    #[test]
    fn no_chat_goes_on_from_rows_of_another_picture_or_another_dose() {
        use crate::engine::direct_steer::{fixed_dose_mark, tests::dummy_plan};
        use crate::engine::shared::prefix_cache::{shared_rows, PrefixCache};
        let mut cfg = EngineConfig::new("m".into(), "k".into());
        cfg.vision_max_patches = 4096;
        let mut p = Pictures::new(&cfg, 1, spec());
        let pad = p.images.spec.pads()[0];
        let prompt: Vec<i32> = (0..1400).map(|i| if i == 600 { pad } else { i % 7 + 1 }).collect();
        let steer = dummy_plan(256, 256, 4, 1, 64);
        let mut asks = vec![];
        for picture in [None, Some(40), Some(39)] {
            let prompt = if picture.is_some() { prompt.clone() } else { prompt.iter().map(|&t| if t == pad { 1 } else { t }).collect() };
            p.images.inputs.bring(0, picture.into_iter().map(|w| prepare_tiles(&synthetic(w, 40), &spec()).unwrap()).collect());
            p.begin(0, &prompt).unwrap();
            for dose in [0.0, 1.0, 0.5, -1.0] {
                asks.push((picture, dose, prompt.clone(), Pictures::beside(Some(&p), 0, fixed_dose_mark(&steer, dose))));
            }
        }
        for (picture, dose, prompt, marks) in &asks {
            let mut kept = PrefixCache::new(256, 8, 64, true, 0);
            assert_eq!(kept.plan(prompt, marks, true, false).resume, 0);
            kept.tiles_done(prompt, marks, 5);
            kept.prefill_end(prompt, marks, 1400);
            kept.request_end(true, 1400);
            for (other, at, asked, beside) in &asks {
                let most = if at != dose { 0 } else if other != picture { 600 } else { 1400 };
                let resume = kept.peek(asked, beside, true, false).resume;
                assert_eq!(shared_rows(asked, beside, prompt, marks).1, most, "{other:?} at {at} behind {picture:?} at {dose}");
                assert!(resume <= most && (resume > 600) == (most == 1400), "{other:?} at {at} resumes at {resume} behind {picture:?} at {dose}");
            }
        }
    }

    /// The rows of the images `<stem>.png` against `<stem>.tower.f32`, a 32-bit run of the original
    /// model, all in `GAUDIUM_VIT_REFS`. Needs `GAUDIUM_VIT_MODEL`, `GAUDIUM_KERNELS`, `GAUDIUM_H6`
    /// and the card.
    #[test]
    #[ignore = "needs the card"]
    fn card_tower_matches_a_reference() {
        use crate::engine::direct_vit::card_tests::{cosines, on_card, path};
        let (model, refs, kernels) = (path("GAUDIUM_VIT_MODEL"), path("GAUDIUM_VIT_REFS"), path("GAUDIUM_KERNELS"));
        let d = IkvDims::from_config_json(&std::fs::read_to_string(model.join("config.json")).unwrap()).unwrap();
        let store = SafetensorsStore::open(&model).unwrap();
        let mut files: Vec<_> = std::fs::read_dir(&refs).unwrap().map(|f| f.unwrap().path()).filter(|f| f.extension().is_some_and(|e| e == "png")).collect();
        files.sort();
        assert!(!files.is_empty(), "no reference image");
        let limits = crate::vision::decode::DecodeLimits { max_pixels: 64_000_000 };
        let images: Vec<_> = files.iter().map(|f| prepare_tiles(&crate::vision::decode::decode_image(&std::fs::read(f).unwrap(), &limits).unwrap(), &spec()).unwrap()).collect();
        let (width, mut worst) = (d.out as usize, 1f64);
        let tower = tower(&d, images.iter().map(|i| i.n_patches() as u64).max().unwrap().max(4096)).unwrap();
        on_card(&model, &[tower.clone(), tower.clone()], |session, live| {
            let before = session.free_command_pages();
            let vit = CardVision::load(session, &kernels, &store, d, tower.clone(), None).unwrap();
            eprintln!("{} command pages", before - session.free_command_pages());
            // the same encoder with all it can lend in a workspace full of what others left (here: NaNs)
            let work = DirectVit::hbm_parts(&tower, Hold::Lent).unwrap()[2];
            let room = session.alloc_hbm(work).unwrap();
            let guest = CardVision::load(session, &kernels, &store, d, tower.clone(), Some(Workspace { buffer: room, span: room.span(), hold: Hold::Lent })).unwrap();
            let left = vec![0xffu8; 8 << 20];
            let lent = |session: &mut DagSession, images: &[&PreparedImage]| {
                for at in (0..work).step_by(left.len()) {
                    session.upload_range(room, at, &left[..left.len().min((work - at) as usize)]).unwrap();
                }
                let t0 = std::time::Instant::now();
                let rows = guest.encode(session, Some(&crate::engine::direct_vit::room::Room::default().lend().unwrap()), images).unwrap();
                eprintln!("{} images in a lent workspace in {:.1} ms", images.len(), t0.elapsed().as_secs_f64() * 1e3);
                rows
            };
            live.set_phase("prefill", "encoding images");
            let mut alone = vec![];
            for (file, img) in files.iter().zip(&images) {
                let t0 = std::time::Instant::now();
                let host = vit.patches(img).unwrap().rows.len();
                let host_ms = t0.elapsed().as_secs_f64() * 1e3;
                let [first, again] = [(); 2].map(|_| {
                    let t0 = std::time::Instant::now();
                    let rows = vit.encode(session, None, &[img]).unwrap().remove(0);
                    eprintln!("{} patches in {:.1} ms, of which the host's {host} values for the first layer {host_ms:.1}", img.n_patches(), t0.elapsed().as_secs_f64() * 1e3);
                    rows
                });
                assert!(first == again, "two runs of one image differ");
                assert!([(); 2].iter().all(|_| lent(session, &[img])[0] == first), "{}: other rows in a lent workspace", file.display());
                let want: Vec<u16> = std::fs::read(file.with_extension("tower.f32")).unwrap().as_chunks::<4>().0.iter().map(|&b| f32_to_bf16_rne(f32::from_le_bytes(b))).collect();
                let c = cosines(&first, &want, width);
                eprintln!("{}: {} tokens, cosine mean {:.6} lowest {:.6}", file.display(), img.n_tokens(), c[0], c[1]);
                worst = worst.min(c[0]);
                alone.push(first);
            }
            // several in one run, where they fit one, have the rows they have alone
            let small: Vec<_> = images.iter().zip(&alone).filter(|(i, _)| i.n_patches() < 1000).collect();
            let together = vit.encode(session, None, &small.iter().map(|s| s.0).collect::<Vec<_>>()).unwrap();
            assert!(lent(session, &small.iter().map(|s| s.0).collect::<Vec<_>>()) == together, "other rows of several images in a lent workspace");
            let same: Vec<_> = small.iter().zip(&together).map(|(s, t)| cosines(t, s.1, width)[1]).collect();
            eprintln!("{} together: lowest cosines to each alone {same:?}", small.len());
            assert!(same.iter().all(|&c| c > 0.9999));
            vit.release(session).unwrap();
            guest.release(session).unwrap();
        });
        assert!(worst > 0.998, "{worst}");
    }
}
