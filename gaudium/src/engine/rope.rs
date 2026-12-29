//! Rotary positions of the slot-indexed decoder tables, shared by every engine that reads them.
//!
//! The attention front end rotates q and k with the cos / sin rows of the token's K/V slot
//! (`rope_c` / `rope_s`, `{128, context}`). The graphs take the rows as data, so what a position
//! means is decided here and nowhere else: the model's own frequencies, or the extended ones its
//! model card gives for texts longer than the context it was trained on (YaRN, arXiv 2309.00071).
//!
//! **One request, one form.** The K/V rows hold rotated keys, so a request runs wholly with one
//! form and rows written with the other are not its rows ([`Positions`], [`positions_id`]). A
//! request that fits the model's own context keeps the model's own positions, also on a load with
//! a longer context: the model cards advise against YaRN where it is not needed.

use crate::core::budget::{BudgetError, SequenceBudget};
use crate::engine::qwen3::prefix_cache::ImageId;
use std::borrow::Cow;

/// Channels of a table row (one half of a 256-channel head, or a whole 128-channel one).
pub const LANES: usize = 128;

/// YaRN's parameters. `factor` times the `original` context is the longest the form serves.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Yarn {
    pub factor: f64,
    /// The context the model was trained on.
    pub original: u64,
    /// Pairs that turn more often than this over the original context keep their frequency.
    pub beta_fast: f64,
    /// Pairs that turn less often than this are slowed by the whole factor.
    pub beta_slow: f64,
    /// What cos and sin are multiplied by (`None`: the method's `0.1 ln(factor) + 1`).
    pub magnitude: Option<f64>,
}

impl Yarn {
    pub const fn new(factor: f64, original: u64) -> Self {
        Self { factor, original, beta_fast: 32.0, beta_slow: 1.0, magnitude: None }
    }

    /// The longest context this form serves.
    pub fn limit(&self) -> u64 {
        (self.factor * self.original as f64).round() as u64
    }

    fn check(&self) -> Result<(), String> {
        let ok = self.factor.is_finite()
            && self.factor >= 1.0
            && self.factor <= 64.0
            && self.original >= 1024
            && self.beta_fast.is_finite()
            && self.beta_slow.is_finite()
            && self.beta_fast > self.beta_slow
            && self.beta_slow > 0.0
            && self.magnitude.is_none_or(|m| m.is_finite() && m > 0.0);
        if ok { Ok(()) } else { Err(format!("YaRN parameters out of range: {self:?}")) }
    }
}

/// The frequencies of one form of positions.
#[derive(Debug, Clone, PartialEq)]
pub struct Rope {
    /// Angle per position of every rotated channel pair.
    pub inv: Vec<f64>,
    /// What cos and sin of the rotated channels are multiplied by (1 for the model's own).
    pub magnitude: f64,
}

impl Rope {
    /// The model's own frequencies: `theta ^ (-2 i / dim)` for the `dim / 2` pairs.
    pub fn native(theta: f64, dim: usize) -> Self {
        Self {
            inv: (0..dim / 2).map(|i| theta.powf(-2.0 * i as f64 / dim as f64)).collect(),
            magnitude: 1.0,
        }
    }

    /// YaRN over the same pairs: the fast ones keep their frequency, the slow ones turn `factor`
    /// times slower, and those between the two bounds go linearly from one to the other.
    pub fn yarn(theta: f64, dim: usize, y: &Yarn) -> Self {
        // the pair index that turns `turns` times over the original context
        let pair_at = |turns: f64| {
            dim as f64 * (y.original as f64 / (turns * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln())
        };
        let low = pair_at(y.beta_fast).floor().max(0.0);
        let high = pair_at(y.beta_slow).ceil().min(dim as f64 - 1.0);
        // two equal bounds: a step, not a division by zero
        let span = if high == low { 0.001 } else { high - low };
        let mut r = Self::native(theta, dim);
        for (i, f) in r.inv.iter_mut().enumerate() {
            let slowed = ((i as f64 - low) / span).clamp(0.0, 1.0);
            *f = *f / y.factor * slowed + *f * (1.0 - slowed);
        }
        r.magnitude = y.magnitude.unwrap_or_else(|| if y.factor <= 1.0 { 1.0 } else { 0.1 * y.factor.ln() + 1.0 });
        r
    }

    /// Fills table rows `[lo, lo + rows)`. `pos(slot, section)` is the position of a slot in an
    /// M-RoPE section, `section(pair)` the section a pair takes its position from. A pair lies in
    /// the lanes `attn_prep` rotates together: pair `2 j` in lanes `j` and `np + j`, pair
    /// `2 j + 1` in the same lanes of the other 64. Lanes past the rotated ones pass through.
    pub fn fill(
        &self,
        lo: usize,
        c: &mut [f32],
        s: &mut [f32],
        section: impl Fn(usize) -> usize,
        pos: impl Fn(usize, usize) -> i64,
    ) {
        let np = self.inv.len() / 2;
        let m = self.magnitude;
        let pairs: Vec<(f64, usize)> = self.inv.iter().enumerate().map(|(i, &f)| (f, section(i))).collect();
        for (k, (c, s)) in c.chunks_mut(LANES).zip(s.chunks_mut(LANES)).enumerate() {
            c.fill(1.0);
            s.fill(0.0);
            let p = [0, 1, 2].map(|sec| pos(lo + k, sec) as f64);
            for (j, two) in pairs.chunks_exact(2).enumerate() {
                for (half, &(f, sec)) in two.iter().enumerate() {
                    let (sin, cos) = (p[sec] * f).sin_cos();
                    let (sin, cos) = if m == 1.0 { (sin as f32, cos as f32) } else { ((sin * m) as f32, (cos * m) as f32) };
                    let at = half * 64 + j;
                    c[at] = cos;
                    c[at + np] = cos;
                    s[at] = -sin;
                    s[at + np] = sin;
                }
            }
        }
    }

    /// Rows `[lo, hi)` of both tables, filled by several threads: rows are independent and a long
    /// context has a million of them.
    pub fn rows(
        &self,
        lo: usize,
        hi: usize,
        section: impl Fn(usize) -> usize + Sync,
        pos: impl Fn(usize, usize) -> i64 + Sync,
    ) -> Result<(Vec<f32>, Vec<f32>), crate::threads::Parked> {
        let n = hi.saturating_sub(lo);
        let (mut c, mut s) = (vec![0.0f32; n * LANES], vec![0.0f32; n * LANES]);
        self.fill_threaded(lo, &mut c, &mut s, section, pos)?;
        Ok((c, s))
    }

    fn fill_threaded(
        &self,
        lo: usize,
        c: &mut [f32],
        s: &mut [f32],
        section: impl Fn(usize) -> usize + Sync,
        pos: impl Fn(usize, usize) -> i64 + Sync,
    ) -> Result<(), crate::threads::Parked> {
        let rows = c.len() / LANES;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 32);
        let per = rows.div_ceil(threads).max(1024);
        let (section, pos) = (&section, &pos);
        if rows <= per {
            self.fill(lo, c, s, section, pos);
            return Ok(());
        }
        crate::threads::scope(|scope| {
            for (i, (c, s)) in c.chunks_mut(per * LANES).zip(s.chunks_mut(per * LANES)).enumerate() {
                scope.spawn(move || self.fill(lo + i * per, c, s, section, pos));
            }
        })
    }
}

/// Which of a load's two forms a request's positions take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Positions {
    /// The model's own.
    #[default]
    Native,
    /// The extended ones, for a request past the model's own context.
    Long,
}

/// What `--rope-scaling` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum RopeScaling {
    /// The model's own positions as far as they reach, then its model card's extended ones.
    #[default]
    Auto,
    /// The model's own only: the context ends where they do.
    Off,
    /// YaRN for every request (`None`: the model card's factor).
    Yarn(Option<f64>),
}

impl RopeScaling {
    /// The setting as two words of a worker's open frame.
    pub fn words(self) -> [u64; 2] {
        match self {
            Self::Auto => [0, 0],
            Self::Off => [1, 0],
            Self::Yarn(None) => [2, 0],
            Self::Yarn(Some(f)) => [3, f.to_bits()],
        }
    }

    /// The setting of [`Self::words`] (`None`: no such setting).
    // TODO(rusty-bends-overhaul): the worker runs exactly the positions its parent planned.
    pub fn of_words([kind, factor]: [u64; 2]) -> Option<Self> {
        match (kind, f64::from_bits(factor)) {
            (0, _) => Some(Self::Auto),
            (1, _) => Some(Self::Off),
            (2, _) => Some(Self::Yarn(None)),
            (3, f) if f.is_finite() && f > 1.0 => Some(Self::Yarn(Some(f))),
            _ => None,
        }
    }

    /// `auto`, `off`, `yarn` or `yarn:FACTOR`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "off" => Ok(Self::Off),
            "yarn" => Ok(Self::Yarn(None)),
            _ => s
                .strip_prefix("yarn:")
                .and_then(|f| f.parse::<f64>().ok())
                .filter(|f| f.is_finite() && *f > 1.0 && *f <= 64.0)
                .map(|f| Self::Yarn(Some(f)))
                .ok_or_else(|| format!("invalid --rope-scaling '{s}' (auto, off, yarn, yarn:FACTOR with a factor above 1)")),
        }
    }
}

/// Whether a model without the setting can be loaded with it: an engine whose positions are its
/// own only takes every setting that asks for nothing else.
pub fn check_setting_taken(s: RopeScaling, name: &str) -> Result<(), String> {
    match s {
        RopeScaling::Auto | RopeScaling::Off => Ok(()),
        RopeScaling::Yarn(_) => Err(format!("--rope-scaling yarn is not available for {name} (Qwen3, Qwen3.5, Qwen3.6 and Qwen3.8 models have it)")),
    }
}

/// The longest context a model of `spec` serves with `scaling` (`None`: none is stated). One that
/// cannot take the setting keeps its stated context; its load then says what is wrong.
pub fn context_limit(spec: &crate::model_spec::ModelSpec, scaling: RopeScaling) -> Option<u64> {
    RopePlan::new(&spec.rope_facts(), scaling).map_or(spec.stated_ctx, |p| p.limit)
}

/// What a checkpoint and the models' cards say about a model's positions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RopeFacts {
    pub theta: f64,
    /// Rotated channels of a head.
    pub dim: usize,
    /// The configuration itself asks for YaRN: every position of the model takes it.
    pub own_yarn: Option<Yarn>,
    /// The extension the model's card recommends for longer texts.
    pub card: Option<Yarn>,
    /// The context the configuration states.
    pub stated: Option<u64>,
}

/// The forms of one load, and which request takes which.
#[derive(Debug, Clone, PartialEq)]
pub struct RopePlan {
    native: Rope,
    /// The extended form, and the longest context the model's own serves.
    long: Option<(Rope, u64)>,
    /// The longest context a request may have (`None`: the configuration states none).
    pub limit: Option<u64>,
}

/// The part of the model's own context a request must still have for its reply to keep the
/// model's own positions: an eighth. A prompt that ends nearer to it takes the extended ones, so
/// that the reply is not cut short where the native positions end.
const REPLY_SHARE: u64 = 8;

impl RopePlan {
    pub fn new(f: &RopeFacts, scaling: RopeScaling) -> Result<Self, String> {
        let native = Rope::native(f.theta, f.dim);
        let form = |y: &Yarn| y.check().map(|()| Rope::yarn(f.theta, f.dim, y));
        if let Some(y) = &f.own_yarn {
            // a checkpoint set up for YaRN has one form; the setting may not contradict it
            return match scaling {
                RopeScaling::Auto | RopeScaling::Yarn(None) => {
                    Ok(Self { native: form(y)?, long: None, limit: f.stated.or(Some(y.limit())) })
                }
                RopeScaling::Yarn(Some(x)) => {
                    let y = Yarn { factor: x, magnitude: None, ..*y };
                    Ok(Self { native: form(&y)?, long: None, limit: Some(y.limit()) })
                }
                RopeScaling::Off => Ok(Self { native, long: None, limit: Some(y.original) }),
            };
        }
        match scaling {
            RopeScaling::Off => Ok(Self { native, long: None, limit: f.stated }),
            RopeScaling::Auto => Ok(match &f.card {
                Some(y) => Self {
                    native,
                    long: Some((form(y)?, f.stated.unwrap_or(y.original))),
                    limit: Some(y.limit().max(f.stated.unwrap_or(0))),
                },
                None => Self { native, long: None, limit: f.stated },
            }),
            RopeScaling::Yarn(x) => {
                let base = f.card.or(f.stated.map(|n| Yarn::new(4.0, n))).ok_or(
                    "--rope-scaling yarn: the model states no context limit to extend (its config.json has no max_position_embeddings)",
                )?;
                let y = Yarn { factor: x.unwrap_or(base.factor), ..base };
                Ok(Self { native: form(&y)?, long: None, limit: Some(y.limit()) })
            }
        }
    }

    /// The model's own positions only.
    pub fn plain(theta: f64, dim: usize) -> Self {
        Self { native: Rope::native(theta, dim), long: None, limit: None }
    }

    /// Refuses a load of `max_ctx` positions (whole chunks of `chunk`) past what its positions reach.
    pub fn check_ctx(&self, max_ctx: u64, chunk: u64) -> Result<(), String> {
        match self.limit {
            Some(n) if max_ctx > n.next_multiple_of(chunk) => Err(format!(
                "--max-ctx {max_ctx} is past the {n} positions this model has; --rope-scaling yarn:FACTOR gives it more"
            )),
            _ => Ok(()),
        }
    }

    /// The frequencies of a form (the model's own when the load has no other).
    pub fn rope(&self, p: Positions) -> &Rope {
        match (p, &self.long) {
            (Positions::Long, Some((r, _))) => r,
            _ => &self.native,
        }
    }

    /// Whether a load with `max_ctx` positions has requests of both forms.
    pub fn two_forms(&self, max_ctx: u64) -> bool {
        self.long.as_ref().is_some_and(|&(_, own)| max_ctx > own)
    }

    /// Which requests of a load with `max_ctx` positions run extended, for its log (`None`: none).
    pub fn extended(&self, max_ctx: u64) -> Option<String> {
        match &self.long {
            Some((r, own)) if max_ctx > *own => {
                Some(format!("requests past {own} positions run extended (YaRN, magnitude {:.4})", r.magnitude))
            }
            _ if self.native.magnitude != 1.0 => {
                Some(format!("every request runs extended (YaRN, magnitude {:.4})", self.native.magnitude))
            }
            _ => None,
        }
    }

    /// What the load's positions multiply a rotated channel pair by, at most: an 8-bit K/V
    /// cache leaves room for it.
    pub fn gain(&self, max_ctx: u64) -> f32 {
        let long = self.long.as_ref().filter(|_| self.two_forms(max_ctx)).map_or(1.0, |(r, _)| r.magnitude);
        self.native.magnitude.max(long) as f32
    }

    /// The form of a request of `prompt` tokens that may reply with up to `max_new`, on a load
    /// with `max_ctx` positions, and the context it runs in.
    pub fn choose(&self, prompt: u64, max_new: u64, max_ctx: u64) -> (Positions, u64) {
        match self.long {
            Some((_, own)) if max_ctx > own => {
                let reply = max_new.min(own / REPLY_SHARE).max(1) + crate::core::budget::engine_ctx_reserve();
                if prompt.saturating_add(reply) <= own {
                    (Positions::Native, own)
                } else {
                    (Positions::Long, max_ctx)
                }
            }
            _ => (Positions::Native, max_ctx),
        }
    }
}

/// The extended context a model's card recommends YaRN for. The cards of the dense and MoE Qwen3
/// models trained on 32,768 tokens (their configuration states 40,960: the prompt's 8,192 on top)
/// and of the Qwen3.5 / 3.6 / 3.8 models with 262,144 both give a factor of 4.
pub fn card_extension(family: crate::model_spec::ModelFamily, stated: Option<u64>) -> Option<Yarn> {
    use crate::model_spec::ModelFamily as F;
    match (family, stated?) {
        (F::Qwen3 | F::Qwen3Moe, 40_960) => Some(Yarn::new(4.0, 32_768)),
        (F::Qwen35Dense | F::Qwen35Moe, 262_144) => Some(Yarn::new(4.0, 262_144)),
        _ => None,
    }
}

/// The mark of a request's positions in the identity of its K/V rows. Rows are another request's
/// only up to the first picture that differs ([`crate::engine::qwen3::prefix_cache::image_limit`]); an
/// extended request carries this empty one at row 0, so its rows and a native request's share
/// nothing, on the card, in a parking slot, in host memory and between lanes.
pub fn positions_id(p: Positions) -> Option<ImageId> {
    const YARN: [u64; 2] = [0x5941_524E_5941_524E, 0x4C4F_4E47_4C4F_4E47];
    (p == Positions::Long).then_some(ImageId { start: 0, len: 0, rows: 0, cols: 0, pixels: YARN })
}

/// Rows of the tables that change together: a K/V chunk's.
const BLOCK: usize = 4096;
/// Blocks filled and uploaded at a time (64 MiB of each table).
const RUN: usize = 32;

/// What a block of table rows holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Held {
    /// Slot `s` at position `s`, in one of the two forms.
    Plain(Positions),
    /// The picture positions of the request with this number; 0 for one without a number, and for
    /// rows of an upload that failed.
    Request(u64),
}

/// What the rows of one pair of device tables hold (a load's, or a lane's own), and the only way
/// to change them. Requests write the rows they read and leave the others as they are.
#[derive(Debug, Clone, Default)]
pub struct RopeRows {
    rows: usize,
    blocks: Vec<Held>,
}

impl RopeRows {
    /// Tables of `rows` slots as the load uploads them.
    pub fn loaded(rows: u64) -> Self {
        let rows = rows as usize;
        Self { rows, blocks: vec![Held::Plain(Positions::Native); rows.div_ceil(BLOCK)] }
    }

    /// The blocks to write, in runs, before request `request` (0: one without a number) may read
    /// `rows`: those that do not hold its form, and from its first picture on those that do not hold
    /// its own positions.
    fn stale(&self, request: u64, form: Positions, first_picture: Option<usize>, rows: std::ops::Range<usize>) -> Vec<std::ops::Range<usize>> {
        let own = first_picture.map_or(usize::MAX, |s| s / BLOCK);
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for (b, held) in self.blocks.iter().enumerate().take(rows.end.div_ceil(BLOCK)).skip(rows.start / BLOCK) {
            let holds = if b < own { *held == Held::Plain(form) } else { request != 0 && *held == Held::Request(request) };
            if holds {
                continue;
            }
            match runs.last_mut() {
                Some(r) if r.end == b && r.len() < RUN => r.end = b + 1,
                _ => runs.push(b..b + 1),
            }
        }
        runs
    }

    /// Makes rows `[0, need)` hold a request's positions of `form`, its pictures' from slot
    /// `first_picture` on: `write(lo..hi)` writes those rows of both tables (whole blocks, at
    /// most [`RUN`] at a time, the last one cut at the table's end), and only the blocks that
    /// hold something else are written. A block is recorded as holding the form only once its
    /// write returned; a failed write leaves it to be written again. Returns the rows written.
    // TODO(rusty-bends-overhaul): after `update(form, pic, need)` returns Ok, every row below
    // `need` holds `form`'s position of its slot (or the request's picture positions from
    // `pic` on), whatever earlier requests, forms, pictures and failed writes left there.
    pub fn update(
        &mut self,
        form: Positions,
        first_picture: Option<usize>,
        need: usize,
        write: impl FnMut(std::ops::Range<usize>) -> Result<(), String>,
    ) -> Result<u64, String> {
        self.update_of(0, form, first_picture, 0..need, write)
    }

    /// [`Self::update`] for launches that read `rows` alone. Pictures of a `request` with a number
    /// (not 0) are written once: the blocks that hold them stay as they are until another request
    /// takes them.
    // TODO(rusty-bends-overhaul): two requests with pictures never have the same number.
    pub fn update_of(
        &mut self,
        request: u64,
        form: Positions,
        first_picture: Option<usize>,
        rows: std::ops::Range<usize>,
        mut write: impl FnMut(std::ops::Range<usize>) -> Result<(), String>,
    ) -> Result<u64, String> {
        let own = first_picture.map_or(usize::MAX, |s| s / BLOCK);
        let mut written = 0;
        for run in self.stale(request, form, first_picture, rows.start..rows.end.min(self.rows)) {
            let (lo, hi) = (run.start * BLOCK, (run.end * BLOCK).min(self.rows));
            for b in run.clone() {
                self.blocks[b] = Held::Request(0);
            }
            write(lo..hi)?;
            for b in run.clone() {
                self.blocks[b] = if b < own { Held::Plain(form) } else { Held::Request(request) };
            }
            written += (hi - lo) as u64;
        }
        Ok(written)
    }

    /// Makes rows `[0, need)` of the tables at `(cos, sin)` hold a request's positions: `layout`
    /// for one with pictures (with its M-RoPE sections), every slot its own number otherwise.
    /// Nothing may be queued on the card that reads them. Returns the rows written.
    #[allow(clippy::too_many_arguments)]
    pub fn set(
        &mut self,
        dev: &crate::synapse::device::HpuDevice,
        stage: &mut crate::synapse::device::PinnedBuf,
        (cos, sin): (u64, u64),
        plan: &RopePlan,
        form: Positions,
        layout: Option<(&crate::vision::PromptLayout, [u64; 3])>,
        need: usize,
    ) -> Result<u64, String> {
        let rope = plan.rope(form);
        let first = layout.and_then(|(l, _)| l.first_image_slot());
        self.update(form, first, need, |r| {
            let (c, s) = match layout {
                Some((l, sections)) => rope.rows(
                    r.start,
                    r.end,
                    |pair| crate::vision::mrope::mrope_section_of(pair, sections),
                    |slot, sec| l.position(slot, sec),
                ),
                None => rope.rows(r.start, r.end, |_| 0, |slot, _| slot as i64),
            }?;
            let at = (r.start * LANES * 4) as u64;
            for (rows, addr, what) in [(&c, cos, "cos"), (&s, sin, "sin")] {
                dev.upload_h2d_chunked(&row_bytes(rows), addr + at, stage)
                    .map_err(|e| format!("upload RoPE {what} rows: {e}"))?;
            }
            Ok(())
        })
    }
}

/// Rows past a request's last one that its launches may still read (drafts read a few slots ahead
/// of the accepted cursor).
pub const ROW_MARGIN: usize = 64;
/// Pinned memory the rows go through.
const STAGE_BYTES: usize = 16 << 20;

/// The positions of one load: its forms, what the rows of the active lane's tables hold, and the
/// request now on that lane.
pub struct RopeTables {
    pub plan: RopePlan,
    max_ctx: u64,
    pub rows: RopeRows,
    /// The form of the active lane's request.
    pub form: Positions,
    /// Absent on a load whose rows never change (one form, no pictures).
    stage: Option<crate::synapse::device::PinnedBuf>,
}

impl RopeTables {
    pub fn new(
        dev: &crate::synapse::device::HpuDevice,
        plan: RopePlan,
        max_ctx: u64,
        pictures: bool,
    ) -> Result<Self, String> {
        let stage = (pictures || plan.two_forms(max_ctx))
            .then(|| dev.alloc_pinned(STAGE_BYTES).map_err(|e| format!("alloc pinned RoPE stage: {e}")))
            .transpose()?;
        Ok(Self { rows: RopeRows::loaded(max_ctx), plan, max_ctx, form: Positions::Native, stage })
    }

    /// Admits a request and settles the form of its positions: the budget is cut to the context
    /// that form serves.
    pub fn admit(&mut self, prompt: u64, max_new: u64) -> Result<SequenceBudget, BudgetError> {
        let (form, ctx) = self.plan.choose(prompt, max_new, self.max_ctx);
        self.form = form;
        SequenceBudget::admit(prompt, Some(max_new), ctx)
    }

    /// Before the first launch of the admitted request: rows `[0, need)` of the tables at
    /// `(cos, sin)` take its positions. Nothing may be queued that reads rows of another form or
    /// of another request's pictures. Returns the rows written.
    pub fn begin(
        &mut self,
        dev: &crate::synapse::device::HpuDevice,
        tables: (u64, u64),
        layout: Option<(&crate::vision::PromptLayout, [u64; 3])>,
        need: usize,
    ) -> Result<u64, String> {
        let Some(stage) = self.stage.as_mut() else { return Ok(0) };
        self.rows.set(dev, stage, tables, &self.plan, self.form, layout, need.min(self.max_ctx as usize))
    }

    pub fn preserve_for_teardown(&mut self) {
        if let Some(s) = self.stage.as_mut() {
            s.leak_for_device_teardown();
        }
    }
}

/// Bytes of table rows, as an upload takes them.
pub fn row_bytes(v: &[f32]) -> Cow<'_, [u8]> {
    // SAFETY: any f32 is four readable bytes and the target is little-endian, as the card is
    Cow::Borrowed(unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A worker takes the setting its parent sends, and no other word for one.
    #[test]
    fn the_setting_survives_a_worker_s_open_frame() {
        for s in ["auto", "off", "yarn", "yarn:2.5"].map(|s| RopeScaling::parse(s).unwrap()) {
            assert!(RopeScaling::of_words(s.words()) == Some(s));
        }
        for bad in [[4, 0], [3, 0], [3, f64::NAN.to_bits()], [3, 1f64.to_bits()]] {
            assert!(RopeScaling::of_words(bad).is_none());
        }
    }

    /// Any sequence of requests (forms, lengths, pictures, writes cut short) leaves every row a
    /// request reads as a table written whole for it would hold it.
    #[test]
    fn rows_written_only_where_stale_match_a_table_written_whole() {
        let facts = RopeFacts { theta: 1e7, dim: 16, own_yarn: None, card: Some(Yarn::new(4.0, 8192)), stated: Some(8192) };
        let plan = RopePlan::new(&facts, RopeScaling::Auto).unwrap();
        let rows = 8 * BLOCK + 1000;
        let (mut c, mut s) = plan.rope(Positions::Native).rows(0, rows, |_| 0, |slot, _| slot as i64).unwrap();
        let mut held = RopeRows::loaded(rows as u64);
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        let (mut checked, mut written) = (0, 0u64);
        for _ in 0..60 {
            let form = if next(2) == 0 { Positions::Native } else { Positions::Long };
            let need = 1 + next(rows as u64) as usize;
            let pic = (next(3) == 0).then(|| next(need as u64) as usize);
            let shift = next(5000) as i64;
            let pos = move |slot: usize, _: usize| match pic {
                Some(p) if slot >= p => p as i64 + (slot - p) as i64 / 3 - shift.min(p as i64),
                _ => slot as i64,
            };
            let cut = next(4) == 0;
            let rope = plan.rope(form);
            let res = held.update(form, pic, need, |r| {
                let (rc, rs) = rope.rows(r.start, r.end, |_| 0, pos).unwrap();
                // a write cut short leaves part of its rows written
                let n = if cut { rc.len() / 2 } else { rc.len() };
                c[r.start * LANES..r.start * LANES + n].copy_from_slice(&rc[..n]);
                s[r.start * LANES..r.start * LANES + n].copy_from_slice(&rs[..n]);
                if cut { Err("cut short".into()) } else { Ok(()) }
            });
            match res {
                Ok(n) => written += n,
                Err(_) => continue,
            }
            let (wc, ws) = rope.rows(0, need, |_| 0, pos).unwrap();
            assert!(c[..need * LANES] == wc[..] && s[..need * LANES] == ws[..], "{form:?} {need} {pic:?}");
            checked += 1;
        }
        assert!(checked > 30);
        // rows are written where stale only: far fewer than whole tables each time
        assert!(written < (checked * rows) as u64 / 2, "{written}");
    }

    const QWEN35: RopeFacts = RopeFacts {
        theta: 1e7,
        dim: 64,
        own_yarn: None,
        card: Some(Yarn::new(4.0, 262_144)),
        stated: Some(262_144),
    };
    const QWEN3: RopeFacts = RopeFacts {
        theta: 1e6,
        dim: 128,
        own_yarn: None,
        card: Some(Yarn::new(4.0, 32_768)),
        stated: Some(40_960),
    };

    #[test]
    fn a_request_that_fits_keeps_the_models_own_positions() {
        let p = RopePlan::new(&QWEN35, RopeScaling::Auto).unwrap();
        assert_eq!(p.limit, Some(1_048_576));
        let max = 1_000_000;
        assert!(p.two_forms(max) && !p.two_forms(262_144));
        assert!(p.extended(max).unwrap().contains("past 262144 positions") && p.extended(262_144).is_none());
        let own = (Positions::Native, 262_144);
        assert_eq!(p.choose(1000, 512, max), own);
        // a huge reply limit does not move a short chat to the extended form
        assert_eq!(p.choose(1000, 500_000, max), own);
        // (128 positions at the end of a context are the engine's reserve)
        assert_eq!(p.choose(262_144 - 128 - 512, 512, max), own);
        assert_eq!(p.choose(262_144 - 128 - 511, 512, max), (Positions::Long, max));
        // room for an eighth of the context is what a longer reply needs
        assert_eq!(p.choose(262_144 - 128 - 32_768, 100_000, max), own);
        assert_eq!(p.choose(262_144 - 128 - 32_767, 100_000, max).0, Positions::Long);
        // a prompt that fills the native context has no room for a reply in it
        assert_eq!(p.choose(262_144 - 128, 0, max).0, Positions::Long);
        // the reply a chosen form allows
        for (prompt, want) in [(1000u64, 500_000u64), (262_016 - 32_768, 500_000), (262_000, 4096), (990_000, 50_000)] {
            let (_, ctx) = p.choose(prompt, want, max);
            let b = SequenceBudget::admit(prompt, Some(want), ctx).unwrap();
            assert!(b.max_new() >= want.min(max - 128 - prompt).min(32_768), "{prompt} {want}: {}", b.max_new());
        }
        // a load within the model's own context never leaves its positions
        assert_eq!(p.choose(262_000, 4096, 262_144), (Positions::Native, 262_144));
    }

    #[test]
    fn the_setting_decides_the_forms_and_the_limit() {
        let limit = |f: &RopeFacts, s| RopePlan::new(f, s).map(|p| (p.limit, p.two_forms(u64::MAX), p.rope(Positions::Native).magnitude != 1.0));
        assert_eq!(limit(&QWEN35, RopeScaling::Off), Ok((Some(262_144), false, false)));
        assert_eq!(limit(&QWEN35, RopeScaling::Yarn(None)), Ok((Some(1_048_576), false, true)));
        assert_eq!(limit(&QWEN35, RopeScaling::Yarn(Some(2.0))), Ok((Some(524_288), false, true)));
        assert_eq!(limit(&QWEN3, RopeScaling::Auto), Ok((Some(131_072), true, false)));
        assert_eq!(limit(&QWEN3, RopeScaling::Off), Ok((Some(40_960), false, false)));
        // a model whose card gives no extension
        let none = RopeFacts { card: None, stated: Some(1_048_576), ..QWEN35 };
        assert_eq!(limit(&none, RopeScaling::Auto), Ok((Some(1_048_576), false, false)));
        assert_eq!(limit(&none, RopeScaling::Yarn(Some(2.0))), Ok((Some(2_097_152), false, true)));
        assert!(limit(&RopeFacts { stated: None, ..none }, RopeScaling::Yarn(None)).is_err());
        // a checkpoint set up for YaRN by its configuration
        let own = RopeFacts { own_yarn: Some(Yarn::new(4.0, 32_768)), card: None, stated: Some(131_072), ..QWEN3 };
        assert_eq!(limit(&own, RopeScaling::Auto), Ok((Some(131_072), false, true)));
        assert_eq!(limit(&own, RopeScaling::Off), Ok((Some(32_768), false, false)));
        assert!(limit(&RopeFacts { own_yarn: Some(Yarn::new(0.5, 32_768)), ..own }, RopeScaling::Auto).is_err());
    }

    #[test]
    fn the_setting_is_parsed_as_documented() {
        assert_eq!(RopeScaling::parse("auto"), Ok(RopeScaling::Auto));
        assert_eq!(RopeScaling::parse("off"), Ok(RopeScaling::Off));
        assert_eq!(RopeScaling::parse("yarn"), Ok(RopeScaling::Yarn(None)));
        assert_eq!(RopeScaling::parse("yarn:2"), Ok(RopeScaling::Yarn(Some(2.0))));
        for bad in ["", "on", "yarn:", "yarn:1", "yarn:-4", "yarn:nan", "linear", "yarn:1000"] {
            assert!(RopeScaling::parse(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rows_of_the_two_forms_share_nothing() {
        use crate::engine::qwen3::prefix_cache::{image_limit, shared_rows};
        assert_eq!(positions_id(Positions::Native), None);
        let long: Vec<ImageId> = positions_id(Positions::Long).into_iter().collect();
        assert_eq!(image_limit(&[], &long), 0);
        assert_eq!(image_limit(&long, &[]), 0);
        assert_eq!(image_limit(&long, &long), u64::MAX);
        let text: Vec<i32> = (0..5000).collect();
        assert_eq!(shared_rows(&text, &long, &text, &long), (5000, 5000));
        assert_eq!(shared_rows(&text, &long, &text, &[]), (5000, 0));
        // with a picture in both
        let pic = ImageId { start: 700, len: 64, rows: 8, cols: 8, pixels: [1, 2] };
        let with = |p: &[ImageId]| [p, &[pic]].concat();
        assert_eq!(image_limit(&with(&long), &with(&long)), u64::MAX);
        assert_eq!(image_limit(&with(&long), &with(&[])), 0);
    }

    #[test]
    fn a_request_rewrites_only_the_rows_that_are_not_its_own() {
        use Positions::{Long, Native};
        let mut r = RopeRows::loaded(1_000_448);
        let stale = |r: &RopeRows, form, first, need| r.stale(0, form, first, 0..need);
        assert_eq!(r.blocks.len(), 245);
        let held = |r: &mut RopeRows, runs: Vec<std::ops::Range<usize>>, h: Held| {
            for b in runs.into_iter().flatten() {
                r.blocks[b] = h;
            }
        };
        // text in the model's own positions: nothing to write, ever
        assert!(stale(&r, Native, None, 1_000_448).is_empty());
        // the first extended request writes the rows it reads, 32 blocks at a time
        let runs = stale(&r, Long, None, 300_000);
        assert_eq!(runs, [0..32, 32..64, 64..74]);
        held(&mut r, runs, Held::Plain(Long));
        assert!(stale(&r, Long, None, 303_104).is_empty());
        assert_eq!(stale(&r, Long, None, 303_105), [74..75]);
        // a short native one takes back only its own rows
        let runs = stale(&r, Native, None, 9000);
        assert_eq!(runs, [0..3]);
        held(&mut r, runs, Held::Plain(Native));
        assert_eq!(stale(&r, Long, None, 300_000), [0..3]);
        // pictures: every block from the first one on, those before it as for text
        let runs = stale(&r, Native, Some(4096 * 2 + 5), 4096 * 5);
        assert_eq!(runs, [2..5]);
        held(&mut r, runs, Held::Request(0));
        assert_eq!(stale(&r, Native, Some(4096 * 2 + 5), 4096 * 5), [2..5]);
        // the next text request does not read them as its own
        assert_eq!(stale(&r, Native, None, 4096 * 4), [2..4]);
        assert_eq!(stale(&r, Long, None, 4096 * 6), [0..5]);
        // a context that ends inside a block
        assert_eq!(stale(&RopeRows::loaded(5000), Long, None, 5000), [0..2]);
        assert!(stale(&RopeRows::default(), Long, None, 5000).is_empty());
    }

    #[test]
    fn requests_with_numbers_keep_the_rows_of_their_pictures() {
        use Positions::Native;
        let mut r = RopeRows::loaded(8 * 4096);
        let mut take = |request: u64, first: Option<usize>, rows: std::ops::Range<usize>| {
            let mut runs = Vec::new();
            let n = r.update_of(request, Native, first, rows, |run| Ok(runs.push(run))).unwrap();
            assert_eq!(n as usize, runs.iter().map(|r| r.len()).sum::<usize>());
            runs
        };
        // the tiles of two prompts take turns: each writes the blocks that it reads, once
        assert_eq!(take(1, Some(5000), 4096..5120), [4096..8192]);
        assert!(take(1, Some(5000), 5120..6144).is_empty());
        assert_eq!(take(2, Some(100), 0..512), [0..4096]);
        assert!(take(1, Some(5000), 6144..7168).is_empty());
        assert_eq!(take(2, Some(100), 3584..4608), [4096..8192]);
        assert_eq!(take(1, Some(5000), 7168..8192), [4096..8192]);
        // text takes back what it reads, and the rows before a picture are text
        assert_eq!(take(0, None, 0..100), [0..4096]);
        assert!(take(1, Some(5000), 0..4096).is_empty());
        // one without a number writes its rows each time
        for _ in 0..2 {
            assert_eq!(take(0, Some(0), 0..4096), [0..4096]);
        }
        // a failed write leaves nobody's rows
        assert!(r.update_of(1, Native, Some(5000), 4096..4097, |_| Ok(())).unwrap() == 0);
        assert!(r.update_of(2, Native, Some(100), 4096..4097, |_| Err("no".into())).is_err());
        assert_eq!(r.update_of(1, Native, Some(5000), 4096..4097, |_| Ok(())).unwrap(), 4096);
    }

    /// Values of an independent implementation (the `yarn` form of the transformers library,
    /// single precision) at the ends of the pairs and around the ramp between them.
    #[test]
    fn yarn_gives_the_published_frequencies() {
        type Case = (f64, usize, f64, u64, f64, &'static [(usize, f64)]);
        const CASES: &[Case] = &[
        (1e6, 128, 4.0, 32768, 1.138629436, &[(0, 1.000000000e+00), (16, 3.162277862e-02), (21, 1.074607857e-02), (24, 5.375321489e-03), (32, 6.029411452e-04), (39, 6.490394298e-05), (40, 4.445698505e-05), (48, 7.905693565e-06), (63, 3.102344408e-07)]),
        (1e7, 64, 4.0, 262144, 1.138629436, &[(0, 1.000000000e+00), (8, 1.778279431e-02), (10, 6.493816618e-03), (12, 2.371373819e-03), (15, 4.742398160e-04), (16, 2.569350763e-04), (18, 7.217386883e-05), (20, 1.844922372e-05), (21, 8.759770026e-06), (24, 1.405853368e-06), (31, 4.137042708e-08)]),
        (1e7, 64, 2.0, 262144, 1.069314718, &[(0, 1.000000000e+00), (8, 1.778279431e-02), (10, 6.493816618e-03), (12, 2.371373819e-03), (15, 4.905929090e-04), (16, 2.766993130e-04), (18, 8.660864842e-05), (20, 2.635603414e-05), (21, 1.433416855e-05), (24, 2.811706736e-06), (31, 8.274085417e-08)]),
        ];
        for &(theta, dim, factor, original, magnitude, pairs) in CASES {
            let r = Rope::yarn(theta, dim, &Yarn::new(factor, original));
            assert_eq!(r.inv.len(), dim / 2);
            assert!((r.magnitude - magnitude).abs() < 1e-7, "{} {magnitude}", r.magnitude);
            for &(i, want) in pairs {
                assert!((r.inv[i] / want - 1.0).abs() < 1e-6, "dim {dim} factor {factor} pair {i}: {} {want}", r.inv[i]);
            }
        }
    }

    #[test]
    fn long_tables_are_the_same_whatever_the_threads() {
        let r = Rope::yarn(1e7, 64, &Yarn::new(4.0, 262_144));
        let (lo, n) = (1_000_000 - 20_000, 20_000);
        let (c, s) = r.rows(lo, lo + n, |_| 0, |slot, _| slot as i64).unwrap();
        let (mut c1, mut s1) = (vec![0.0; n * LANES], vec![0.0; n * LANES]);
        r.fill(lo, &mut c1, &mut s1, |_| 0, |slot, _| slot as i64);
        assert!(c == c1 && s == s1);
        // the rotated lanes carry the magnitude, the others pass through
        let m = (0.1 * 4f64.ln() + 1.0) as f32;
        let row = &c[..LANES];
        let srow = &s[..LANES];
        for j in 0..16 {
            for at in [j, 64 + j] {
                assert!(((row[at].powi(2) + srow[at].powi(2)).sqrt() - m).abs() < 1e-5);
                assert_eq!((row[at], srow[at]), (row[at + 16], -srow[at + 16]));
            }
        }
        assert!((32..64).chain(96..128).all(|l| row[l] == 1.0 && srow[l] == 0.0));
    }
}
