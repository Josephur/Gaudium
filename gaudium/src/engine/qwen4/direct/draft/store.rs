//! Host bytes of the drafter's slab, read from its checkpoint. Nothing is sent.
//!
//! [`Checkpoint`] opens a DFlash2 checkpoint for one target with the run
//! options its `config.json` does not carry ([`Options`]), plans a lane
//! ([`Checkpoint::plan`]) and gives the bytes of every weight of the plan's
//! slab at its planned place ([`Checkpoint::stream`], or one tensor by name
//! with [`Checkpoint::weight`]). The sources are the tensors the speculative
//! recipes upload (`DFlash2::pack`, `DFlash2::draft_vocab_rows`), so both
//! paths read one checkpoint by one rule. [`DraftPlan::pack`] then reorders
//! what a matrix product reads.
//!
//! The slab is the same for every verify width, so one load serves the plans
//! of 2, 4 and 8 rows.
//!
//! # What the owner of the device still does
//!
//! **Zeroes.** [`DraftPlan::cleared`] is the slab after its weights: the
//! context caches and the block state. A block's key and value planes hold
//! 128 rows of which a pass writes `block`, and a product reads a whole cache,
//! so every row has to be finite before the first step. The owner clears
//! these regions at load and on each request. No row from a previous
//! request, including a partially written block, is reused.
//!
//! **Context bound.** `df_nofix` belongs to the state of a request
//! ([`Checkpoint::bound`]). Zeros mean that every position below the cursor
//! has a row. A drafter that was not given the rows below some position gets
//! that position there before it runs again. Only rings have such a bound.
//!
//! **Inputs of a step** ([`DraftPlan::inputs`], all written by the step):
//! - `df_tap_{i}`, BF16 `{hidden, rows}`: for target layer
//!   `Checkpoint::config().taps[i]`, the mean over the target's residual
//!   streams of that layer's output for each verified row. The recipes sum
//!   the four streams as `(s0 + s1) + (s2 + s3)` and scale by the BF16
//!   constant 1/4, rounding to BF16 after every operation
//!   (`graphs::append_hc_mean`). The trunk owns that arithmetic. Here the
//!   buffers are only named and sized.
//! - `cursor` `{1}`: the position of verify row 0. `sp_depth` `{rows}`:
//!   `0, 1, ..`, the row's distance from it.
//! - `tokens` `{1, rows}`: the verify's token of every row.
//! - `a_out` `{1}`: the row the accept resumes from. `cursor_out` `{1}`:
//!   `cursor + a_out + 1`, the position of the bonus token `tokens[a_out]`.
//!
//! **First draft.** The section is also the first block after a prompt of `p`
//! tokens whose first reply token is `t0`. Run it on the last rows of the
//! prompt: `cursor = p - n` for the `n <= rows` prompt positions it covers,
//! their tap rows first, `a_out = n - 1`, `tokens[a_out] = t0` and
//! `cursor_out = p`. Rows after `n` must hold finite taps. They write cache
//! rows at positions the reply has not reached, which no block attends and
//! the next steps overwrite. Earlier prompt positions need their context rows
//! first: the nodes named `ctx_*` are the context pass, and they read only the
//! taps, `cursor`, `sp_depth` and `df_nofix`.
//!
//! **Vocabulary.** Every id that enters or leaves the section is a token id
//! of the target's whole vocabulary: `tokens`, the gathered rows of
//! `embed_table`, the selector codebooks `df_pred` / `df_succ`, `blk_drafts`
//! and `next_ids`. A draft vocabulary ([`Options::draft_vocab`]) only narrows
//! the readout: `df_W_lmd` holds its rows of the target's readout matrix
//! and the top-16 indices of that product are rows of it. The section maps
//! them to token ids itself through `df_dv_ids` ([`Checkpoint::draft_vocab`])
//! before the selector reads them, so the host maps nothing. Without one the
//! readout is the target's own bank in the K = 0 plan's packing
//! ([`DraftPlan::shared`]) and the slab has neither tensor.
use super::super::finite;
use super::batch::{BatchGeometry, BatchedDraftPlan};
use super::{DraftPlan, Element, Geometry, Result, WIDTHS};
use crate::engine::direct_load::in_order;
use crate::engine::shared::drafts::dflash2;
use crate::engine::shared::drafts::dflash2::{DFlash2, DFlash2Cfg};
use crate::engine::shared::drafts::draft_vocab as mtp;
use crate::engine::shared::drafts::dspine;
use crate::engine::qwen4::KV_CHUNK;
use crate::engine::step_opts::StepOpts;
use crate::model_spec::ModelSpec;
use crate::safetensors::SafetensorsStore;
#[cfg(test)]
use crate::verified::{align_up, q4_spec_rows};
use g2cf_exec::arena::{Span, CACHE_LINE};
use std::borrow::Cow;
use std::path::Path;

#[cfg(test)]
mod tests;

/// The context bound of a drafter that keeps every position.
const UNBOUNDED: [i32; 2] = [-1, -1];

/// Run options of a drafter. Its checkpoint carries none of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Context positions of the engine: the rows of a linear cache, and of
    /// the RoPE tables before their padding.
    pub lmax: u64,
    /// Rows of the largest context pass. A ring holds the window and one pass.
    pub pass_rows: u64,
    /// Keep the context as rings when a ring is smaller than a linear cache.
    pub ring: bool,
    /// Rows of the draft vocabulary. `None` is the engines' default,
    /// `Some(0)` the target's whole readout.
    pub draft_vocab: Option<u64>,
}

impl Options {
    /// One KV chunk, prompt passes of up to 64 rows, rings and the default draft vocabulary.
    pub const fn direct() -> Self {
        Self {
            lmax: KV_CHUNK,
            pass_rows: WIDTHS[WIDTHS.len() - 1],
            ring: true,
            draft_vocab: None,
        }
    }

    /// What a served engine plans for `max_ctx` tokens with prefill tiles of
    /// `tile` rows (`Qwen4Engine::load`): the context grows by one block of
    /// drafter slack to whole KV chunks, and a prefill tile is one pass.
    #[cfg(test)]
    pub fn served(max_ctx: u64, tile: u64) -> Self {
        let block = 8;
        Self {
            lmax: align_up(q4_spec_rows(max_ctx, block), KV_CHUNK),
            pass_rows: tile.max(block),
            ..Self::direct()
        }
    }

    /// The same context with linear caches and the target's whole readout.
    #[cfg(test)]
    pub const fn full_linear(self) -> Self {
        Self {
            ring: false,
            draft_vocab: Some(0),
            ..self
        }
    }
}

/// What [`Checkpoint::stream`] wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Loaded {
    pub tensors: usize,
    /// Bytes written. The slab's weights also hold the padding between them.
    pub bytes: u64,
}

/// A DFlash2 checkpoint opened for one target and one set of run options.
pub struct Checkpoint {
    drafter: DFlash2,
    lmax: u64,
}

impl Checkpoint {
    /// Opens the checkpoint directory (or drafter GGUF) at `dir`, checks it
    /// against the target and applies `options` the way the engines do.
    pub fn open(dir: &Path, spec: &ModelSpec, options: Options) -> Result<Self> {
        Self::with(DFlash2::open(dir, spec)?, spec, options)
    }

    #[cfg(test)]
    pub(in crate::engine::qwen4::direct) fn with_test(
        drafter: DFlash2,
        spec: &ModelSpec,
        options: Options,
    ) -> Result<Self> {
        Self::with(drafter, spec, options)
    }

    fn with(mut drafter: DFlash2, spec: &ModelSpec, options: Options) -> Result<Self> {
        let step = StepOpts {
            draft_vocab: options.draft_vocab,
            ..Default::default()
        };
        let cfg = &mut drafter.cfg;
        cfg.nvd = step.draft_rows(spec.vocab, mtp::DV_TAIL)?;
        cfg.plan_context(options.lmax, options.pass_rows, options.ring);
        Ok(Self {
            drafter,
            lmax: options.lmax,
        })
    }

    /// The checkpoint's contract with the run options applied: `nvd` rows of
    /// draft vocabulary (0: the whole readout) and rings of `ring` rows
    /// (0: linear caches).
    pub fn config(&self) -> &DFlash2Cfg {
        &self.drafter.cfg
    }

    /// Its files, which one load owns and closes. What is left are the settings, all that a plan and a
    /// serving engine ask for.
    // TODO(rusty-bends-overhaul): nothing but the weights of a load is read from the files.
    pub fn take_files(&mut self) -> Result<SafetensorsStore> {
        self.drafter.take_store()
    }

    /// Context positions the plans of this checkpoint cover.
    pub fn lmax(&self) -> u64 {
        self.lmax
    }

    /// The plan of one lane's drafter section for a step of `rows` verify rows.
    pub fn plan(&self, spec: &ModelSpec, rows: u64) -> Result<DraftPlan> {
        let geometry = Geometry {
            rows,
            lmax: self.lmax,
        };
        DraftPlan::build(spec, &self.drafter.cfg, geometry)
    }

    /// The shared-weight plan for `lanes = 2` (B=2 K=3) or `lanes = 1` (single-lane prompt init).
    #[allow(dead_code)]
    pub fn plan_batched(&self, spec: &ModelSpec, geometry: BatchGeometry) -> Result<BatchedDraftPlan> {
        if geometry.lmax != self.lmax {
            return Err(format!(
                "batched drafter geometry lmax {} does not match checkpoint lmax {}",
                geometry.lmax, self.lmax
            ));
        }
        BatchedDraftPlan::build(spec, &self.drafter.cfg, geometry)
    }

    /// Streams every shared immutable weight of `plan.weights` once, in address order,
    /// into `weights_slab`. Per-lane `df_nofix` bounds are written per lane via [`Checkpoint::bound`].
    #[allow(dead_code)]
    pub fn stream_shared(
        &self,
        plan: &BatchedDraftPlan,
        spec: &ModelSpec,
        readout: Option<&[u8]>,
        weights_slab: Span,
        mut write: impl FnMut(&str, Span, &[u8]) -> Result<()>,
    ) -> Result<Loaded> {
        plan.weights.own(weights_slab)?;
        let mut loaded = Loaded {
            tensors: 0,
            bytes: 0,
        };
        let from = self.sources(self.drafter.store()?);
        let weights: Vec<_> = plan.weights.regions().collect();
        in_order(
            &weights,
            |&(name, ..)| from.weight_shared(plan, spec, name, readout),
            |&(name, offset, bytes), data| {
                let part = weights_slab
                    .subspan(offset, bytes)
                    .map_err(|e| format!("{name}: {e}"))?;
                write(name, part, &data)?;
                loaded.tensors += 1;
                loaded.bytes += bytes;
                Ok(())
            },
        )?;
        Ok(loaded)
    }

    /// Token id of every row of the draft vocabulary, in the order of the
    /// rows of `df_W_lmd`. Empty when the readout is the target's own.
    pub fn draft_vocab(&self, spec: &ModelSpec) -> Vec<i32> {
        match self.drafter.cfg.nvd {
            0 => vec![],
            nvd => mtp::draft_vocab_ids(spec, nvd),
        }
    }

    /// The bytes of `df_nofix` for a request whose first context row is at
    /// position `first`. Linear caches have no bound, so they take 0 only.
    // TODO(rusty-bends-overhaul): A block never attends a ring row below the request's first context position.
    pub fn bound(&self, first: u64) -> Result<[u8; 8]> {
        let words = match (self.drafter.cfg.ring, first) {
            (_, 0) => UNBOUNDED,
            (0, _) => {
                return Err(format!(
                    "linear drafter caches need a context row for every position, not from {first}"
                ))
            }
            _ => [dspine::floor_word(first)?, UNBOUNDED[1]],
        };
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&words[0].to_le_bytes());
        bytes[4..].copy_from_slice(&words[1].to_le_bytes());
        Ok(bytes)
    }

    fn sources<'a>(&'a self, files: &'a SafetensorsStore) -> Sources<'a> {
        Sources { weights: dflash2::Weights::of(&self.drafter.cfg, files), lmax: self.lmax }
    }

    /// Device bytes of the weight `name` of `plan`'s slab. `readout` as in [`Checkpoint::stream`].
    pub fn weight<'a>(&'a self, plan: &DraftPlan, spec: &ModelSpec, name: &str, readout: Option<&[u8]>) -> Result<Cow<'a, [u8]>> {
        self.sources(self.drafter.store()?).weight(plan, spec, name, readout)
    }

    /// Device bytes of one shared weight in a [`BatchedDraftPlan`].
    #[allow(dead_code)]
    pub fn weight_shared<'a>(&'a self, plan: &BatchedDraftPlan, spec: &ModelSpec, name: &str, readout: Option<&[u8]>) -> Result<Cow<'a, [u8]>> {
        self.sources(self.drafter.store()?).weight_shared(plan, spec, name, readout)
    }

    /// Hands `write` every weight of `plan`'s slab once, made from `files` ([`Self::take_files`]), in address order (other threads make the next ones meanwhile):
    /// its name, its place in `slab` and its device bytes. `slab` is the
    /// buffer the plan is bound to, or the part of it for the weights. `readout` is the
    /// target's readout matrix ([`readout`]), needed only with a draft
    /// vocabulary. The caches and the block state are not weights
    /// ([`DraftPlan::cleared`]).
    pub fn stream(
        &self,
        files: &SafetensorsStore,
        plan: &DraftPlan,
        spec: &ModelSpec,
        readout: Option<&[u8]>,
        slab: Span,
        mut write: impl FnMut(&str, Span, &[u8]) -> Result<()>,
    ) -> Result<Loaded> {
        if slab.bytes() != plan.storage.weights || !slab.address().is_multiple_of(CACHE_LINE) {
            plan.own(slab)?;
        }
        let mut loaded = Loaded {
            tensors: 0,
            bytes: 0,
        };
        let from = self.sources(files);
        let weights: Vec<_> = plan.weights().collect();
        in_order(
            &weights,
            |&(name, ..)| from.weight(plan, spec, name, readout),
            |&(name, offset, bytes), data| {
                let part = slab
                    .subspan(offset, bytes)
                    .map_err(|e| format!("{name}: {e}"))?;
                write(name, part, &data)?;
                loaded.tensors += 1;
                loaded.bytes += bytes;
                Ok(())
            },
        )?;
        Ok(loaded)
    }
}

/// What the weights of a [`Checkpoint`] are made from, for the threads that make them.
struct Sources<'a> {
    weights: dflash2::Weights<'a>,
    lmax: u64,
}

impl<'a> Sources<'a> {
    /// One weight as the speculative recipes upload it. `readout` is the
    /// target's BF16 readout matrix ([`readout`]), which only the rows of a
    /// draft vocabulary are read from.
    fn source(
        &self,
        spec: &ModelSpec,
        name: &str,
        readout: Option<&[u8]>,
    ) -> Result<Cow<'a, [u8]>> {
        match name {
            dflash2::DV_HEAD => {
                let full = readout
                    .ok_or("the draft vocabulary's rows need the target's readout matrix")?;
                Ok(Cow::Owned(self.weights.cfg.draft_vocab_rows(spec, full)?))
            }
            dflash2::DV_IDS => Ok(Cow::Owned(self.weights.cfg.draft_vocab_table(spec))),
            _ => self.weights.pack(name, self.lmax),
        }
    }

    /// Device bytes of the weight `name` of `plan`'s slab, exactly its
    /// planned size. `readout` as in [`Checkpoint::stream`].
    // TODO(rusty-bends-overhaul): Every weight of the slab has one source of exactly its planned bytes, and each is finite.
    fn weight(
        &self,
        plan: &DraftPlan,
        spec: &ModelSpec,
        name: &str,
        readout: Option<&[u8]>,
    ) -> Result<Cow<'a, [u8]>> {
        let element = plan.weight_element(name)?;
        let bytes = match self.source(spec, name, readout)? {
            Cow::Borrowed(source) => plan.pack(name, source)?,
            Cow::Owned(source) => {
                let packed = match plan.pack(name, &source)? {
                    Cow::Owned(packed) => Some(packed),
                    Cow::Borrowed(_) => None,
                };
                Cow::Owned(packed.unwrap_or(source))
            }
        };
        let sound = match element {
            Element::Bf16 => finite(&[&bytes]).is_ok(),
            Element::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|x| f32::from_le_bytes(*x).is_finite()),
            Element::I32 => true,
        };
        if !sound {
            return Err(format!("nonfinite drafter weight {name}"));
        }
        Ok(bytes)
    }

    /// Device bytes of one shared immutable weight in a [`BatchedDraftPlan`], checked finite.
    // TODO(rusty-bends-overhaul): Every shared weight has one source of its exact planned bytes, excludes df_nofix, and is finite.
    #[allow(dead_code)]
    fn weight_shared(
        &self,
        plan: &BatchedDraftPlan,
        spec: &ModelSpec,
        name: &str,
        readout: Option<&[u8]>,
    ) -> Result<Cow<'a, [u8]>> {
        let element = plan.weight_element(name)?;
        let bytes = match self.source(spec, name, readout)? {
            Cow::Borrowed(source) => plan.pack(name, source)?,
            Cow::Owned(source) => {
                let packed = match plan.pack(name, &source)? {
                    Cow::Owned(packed) => Some(packed),
                    Cow::Borrowed(_) => None,
                };
                Cow::Owned(packed.unwrap_or(source))
            }
        };
        let sound = match element {
            Element::Bf16 => finite(&[&bytes]).is_ok(),
            Element::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .all(|x| f32::from_le_bytes(*x).is_finite()),
            Element::I32 => true,
        };
        if !sound {
            return Err(format!("nonfinite shared drafter weight {name}"));
        }
        Ok(bytes)
    }
}

/// The target's BF16 readout matrix as its checkpoint maps it, `vocab` rows
/// of `hidden`: what [`Checkpoint::stream`] reads a draft vocabulary from.
pub fn readout<'a>(target: &'a SafetensorsStore, spec: &ModelSpec) -> Result<&'a [u8]> {
    const NAME: &str = "lm_head.weight";
    let t = target.get(NAME).map_err(|e| e.to_string())?;
    if spec.tie_word_embeddings || t.dtype != "BF16" || t.shape != [spec.vocab, spec.hidden] {
        return Err(format!(
            "{NAME}: expected an untied BF16 [{}, {}], found {} {:?}",
            spec.vocab, spec.hidden, t.dtype, t.shape
        ));
    }
    let bytes = target
        .tensor_bytes(NAME)
        .map_err(|e| e.to_string())?
        .ok_or_else(|| format!("{NAME} is not mapped"))?;
    if bytes.len() as u64 != 2 * spec.vocab * spec.hidden {
        return Err(format!("{NAME}: {} mapped bytes", bytes.len()));
    }
    Ok(bytes)
}

impl DraftPlan {
    /// The weights of the slab in address order: name, offset and bytes.
    pub fn weights(&self) -> impl Iterator<Item = (&str, u64, u64)> {
        let mut list: Vec<_> = self
            .storage
            .regions
            .iter()
            .filter(|(_, r)| r.offset < self.storage.weights)
            .map(|(name, r)| (name.as_str(), r.offset, r.bytes))
            .collect();
        list.sort_unstable_by_key(|&(_, offset, _)| offset);
        list.into_iter()
    }

    /// The part of `slab` that must be zero before the first step: the
    /// context caches and the block state, everything after the weights.
    // TODO(rusty-bends-overhaul): The cleared range and the weights partition the slab.
    pub fn cleared(&self, slab: Span) -> Result<Span> {
        self.own(slab)?;
        slab.subspan(
            self.storage.weights,
            self.storage.caches + self.storage.state,
        )
        .map_err(|e| e.to_string())
    }

    fn own(&self, slab: Span) -> Result<()> {
        if slab.bytes() != self.storage.bytes() || !slab.address().is_multiple_of(CACHE_LINE) {
            return Err(format!(
                "the drafter's slab must be {} cache-line aligned bytes",
                self.storage.bytes()
            ));
        }
        Ok(())
    }

    /// The element of a weight of the slab, as its readers declare it.
    fn weight_element(&self, name: &str) -> Result<Element> {
        if !self.weights().any(|(weight, ..)| weight == name) {
            return Err(format!("{name} is not a weight of the drafter's slab"));
        }
        if self.products.iter().any(|p| p.b == name) {
            return Ok(Element::Bf16);
        }
        self.kernels
            .iter()
            .flat_map(|k| &k.inputs)
            .find(|o| o.name == name)
            .map(|o| o.element)
            .ok_or_else(|| format!("no reader of the drafter weight {name}"))
    }
}
