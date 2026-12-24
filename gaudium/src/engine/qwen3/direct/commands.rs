//! Resident program sets for a single Direct lane.
//! Start with every operation and parity available through the full view.
//! Smaller attention views are shortcuts with the same KV allocation.
use super::Result;
use crate::engine::qwen3::KV_CHUNK;
use g2cf_exec::runtime::dag::{CommandFootprint, StockCommandPlan, MAX_COMPACT_SHARED_BYTES, MAX_STOCK_SHARED_BYTES};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Attention {
    Early,
    K1,
    K2,
    K3,
    Full,
}
impl Attention {
    pub(super) const fn width(self) -> u32 {
        match self {
            Self::Early => 512,
            Self::K1 => 1024,
            Self::K2 => 2048,
            Self::K3 => 3072,
            Self::Full => 4096,
        }
    }
    // A lookup never silently drops the full graph. Padding and rejected
    // draft rows touch the same packed buffers as useful positions.
    pub(super) fn select(pos: u32, rows: u32, present: impl Fn(Self) -> bool) -> Result<Self> {
        let end = pos.checked_add(rows).ok_or("attention extent overflow")?;
        if rows == 0 || end > Self::Full.width() {
            return Err("attention extent outside the KV cache".into());
        }
        Ok([Self::Early, Self::K1, Self::K2, Self::K3]
            .into_iter()
            .find(|v| end <= v.width() && present(*v))
            .unwrap_or(Self::Full))
    }
}

/// Optional groups, in order of bit position in the diagnostic mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Group {
    Decode,
    Prompt,
    Pairs,
    Decode1K,
    Decode2K,
    Decode3K,
    Paired2K,
    Tail2K,
}

impl Group {
    fn bit(self) -> u16 {
        1 << self as u16
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Coverage(u16);

impl Coverage {
    pub(super) fn has(self, group: Group) -> bool {
        self.0 & group.bit() != 0
    }

    pub(super) fn mask(self) -> u16 {
        self.0
    }

    pub(super) fn includes(self, width: u32, view: Attention) -> bool {
        let decode = matches!(width, 1 | 8 | 16);
        match view {
            Attention::Full => true,
            Attention::Early => self.has(if decode { Group::Decode } else { Group::Prompt }),
            Attention::K1 => decode && self.has(Group::Decode1K),
            Attention::K2 => decode && self.has(Group::Decode2K),
            Attention::K3 => decode && self.has(Group::Decode3K),
        }
    }
}

/// The forms of paged attention a load prepares. The attention of 16 and 256 rows, and of whole
/// groups in a 512-row tile, is always there. Without a form of its own a width runs the next
/// always-present one: the same sums in the same order for its own rows, at the
/// cost of the wider tile.
// TODO(rusty-bends-overhaul): every width has a program for every group of the layout, its own or
// its host's, whatever the forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Forms {
    /// One-row attention of its own (else the 16-row one).
    pub one: bool,
    /// Eight-row attention of its own (else the 16-row one).
    pub eight: bool,
    /// 64- and 128-row attention of their own (else the 256-row one).
    pub short: bool,
    /// The first groups where the 512-row tile has programs of one to three pages for the last
    /// group it reaches. Past them it runs the group's four pages, the unreached ones masked.
    pub tails: u64,
}
impl Forms {
    /// Only what every load prepares.
    pub(super) const NONE: Self = Self { one: false, eight: false, short: false, tails: 0 };
    /// Every form, for a layout of `groups` groups.
    pub(super) const fn all(groups: u64) -> Self {
        Self { one: true, eight: true, short: true, tails: groups }
    }
    /// The width whose programs a tile of `t` rows runs.
    pub(super) const fn host(self, t: u32) -> u32 {
        match t {
            1 if !self.one => 16,
            8 if !self.eight => 16,
            64 | 128 if !self.short => 256,
            _ => t,
        }
    }
}

// Command pages of the paired 512-row prompt stages: 1807 to 1867 measured
// with attention glue, depending on where the fold list places each fold.
const TALL_PAGES: usize = 2350;
/// Command pages of the 512-row BF16 prompt tile, 816 of paged attention at 16 groups and 1,124
/// of its other programs, and its kernels' code windows.
const BF16_TILE: (usize, usize) = (816 + 1124, 6);
// Command pages of the staged diagonal attention programs: at most eight
// one-page programs of three pages each.
const DIAGONAL_PAGES: usize = 32;

/// Attention layers of the target.
const LAYERS: usize = 16;
/// Pages the bill of paged attention keeps over its count: the same programs took one page more
/// at another address.
const PAGED_SPARE: usize = 8;

/// Command pages of the paged attention programs (`step::pages::Plan`) of `groups` groups in
/// `forms`, counted per program shape: a resident group program takes 3 pages in 1, 8, 16 and 256
/// rows and 10 in 512 (9 in the first group; 3, 5 and 8 for one, two and three pages of keys), the three
/// copies of a loaded group one each, a fold one. The card took what this counts at 3, 8 and 16
/// groups (BF16: 955, 2,205 and 4,205 pages; FP8: 2,244, 5,593 and 10,953 with compact
/// statistics). Over FP8 K/V (counted without a card at 4, 16 and 62 groups) the 256-row programs
/// widen their keys, one page more each, and no width has a scale program.
// TODO(rusty-bends-overhaul): the bill covers the programs of every group of the layout.
fn paged_bill(p: Profile, compact: bool, groups: u64, forms: Forms) -> Result<usize> {
    let Profile { fp8, kv8, tall, .. } = p;
    let g = usize::try_from(groups).ok().filter(|&g| g < 1 << 20).ok_or("too many groups of paged attention")?;
    let tails = usize::try_from(forms.tails)?.min(g);
    // the query and answer copies of every layer, all that a width on another's programs has
    let ends = 2 * LAYERS;
    let own = 3 * LAYERS * g + g + ends;
    let mut n = PAGED_SPARE + 2 * own;
    n += if forms.one { own } else { ends };
    n += if forms.eight { own } else { ends };
    n += if forms.short {
        3 * LAYERS * g + 2 * (3 * g + ends) + SHARED_GROUPS
    } else {
        2 * ends + usize::from(fp8 && !kv8)
    };
    if kv8 {
        n += LAYERS * g + if forms.short { 2 } else { 0 };
    }
    if tall && !fp8 && !kv8 {
        // the 512-row tile over BF16 K/V: its programs of every group, their folds, and the query
        // and answer copies
        n += own;
    }
    if tall && (fp8 || kv8) {
        n += LAYERS * (10 * g - usize::from(g > 0 && !kv8)) + g + ends + tails * TAIL_PAGES;
        n += if compact && fp8 { STAGED_PAGES } else { 0 };
    }
    Ok(n)
}
/// Pages of the programs that serve every loaded group, in 64 and 128 rows.
const SHARED_GROUPS: usize = 13;
/// Pages of the 512-row programs of one, two and three pages of one group, and of their folds.
const TAIL_PAGES: usize = LAYERS * (3 + 5 + 8) + 3;
/// Pages of the four staged diagonal programs.
const STAGED_PAGES: usize = 12;
/// Command pages of a load over FP8 K/V with BF16 weights, without and with 512-row tiles, and
/// with FP8 weights, without its paged attention and the paired 512-row stages: the full view of
/// every width, both draft heads and the samplers count 4,451, 6,681 and 6,612, and the rest is
/// for the reset and the probes.
// TODO(rusty-bends-overhaul): the bill of FP8 K/V is never below the pages its load prepares.
const KV8_PAGES: [usize; 3] = [5400, 7600, 7500];
/// Code windows of the same loads (`every_staged_kernel_has_a_billed_window`).
const KV8_WINDOWS: [usize; 3] = [36, 44, 48];
/// Code windows of a DFlash2 drafter past those of the DSpine, 1 to 4 by the form of the load
/// (`every_staged_kernel_has_a_billed_window`).
// TODO(rusty-bends-overhaul): never below the kernels the drafter's programs add.
pub(super) const DFLASH2_WINDOWS: usize = 4;
/// Whether a layout of `groups` groups folds with the compact statistics.
fn compacts(p: Profile, groups: u64) -> bool {
    p.tall && (p.fp8 || p.kv8) && super::step::pages::cstat(p.kv8)
        && groups * (super::step::pages::GROUP_ROWS / KV_CHUNK) <= crate::engine::qwen3::DIRECT_COMPACT_PAGES
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    pub coverage: Coverage,
    /// The forms of paged attention (every one of a layout of one page, which has none).
    pub forms: Forms,
    pub plan: StockCommandPlan,
}

impl Choice {
    pub(super) fn verify(self, actual: CommandFootprint) -> Result<()> {
        let max = self.plan.footprint();
        if actual.command_pages > max.command_pages || actual.kernel_windows > max.kernel_windows {
            return Err(
                format!("Direct command demand changed: {actual:?} exceeds {max:?}").into(),
            );
        }
        Ok(())
    }

    /// The optional prompt programs that `full` holds and this plan does not, for a load's log.
    pub(super) fn left_out(self, full: Self) -> Vec<String> {
        use Group::*;
        let mut out: Vec<String> = [Prompt, Pairs, Paired2K, Tail2K]
            .into_iter()
            .filter(|g| full.coverage.has(*g) && !self.coverage.has(*g))
            .map(|g| format!("{g:?}"))
            .collect();
        if full.forms.short && !self.forms.short {
            out.push("64 and 128 rows".into());
        }
        if full.forms.tails > self.forms.tails {
            out.push(format!("the short tails of {} groups", full.forms.tails - self.forms.tails));
        }
        out
    }
}

/// What a load prepares beyond its required programs, where it fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extra {
    Set(Group),
    /// `Forms::one`, `Forms::eight` and `Forms::short`.
    One,
    Eight,
    Short,
    /// The 512-row tile's short programs of one more group (`Forms::tails`).
    Tail,
}
impl Extra {
    /// Whether only the decode steps of one lane run it.
    fn decodes(self) -> bool {
        use Group::*;
        matches!(self, Self::One | Self::Eight | Self::Set(Decode | Decode1K | Decode2K | Decode3K))
    }
}
/// The groups whose short programs come before every other optional form.
const FIRST_TAILS: u64 = 4;

/// Only choices which change the prepared list inventory affect the bill.
/// The host tower needs a separate embedding gather so callers can replace
/// its rows. Text-only programs can issue that gather with the next work.
#[derive(Clone, Copy, Debug)]
pub(super) struct Profile {
    pub fp8: bool,
    /// FP8 K/V (`Layout::kv8`): only the full view of every width, and every position on pages.
    pub kv8: bool,
    /// 512-row prompt tiles (`Layout::tall`), which every long load of FP8 weights has.
    pub tall: bool,
    pub prefix: bool,
    pub images: bool,
    /// What the on-card vision encoder is billed by (`Tower::extent`); none with a host one.
    pub encoder: Option<(usize, usize)>,
    /// Command pages of the prefix parking copies (`reuse::pages`).
    pub park: usize,
    /// What the programs of several lanes take beside this load's prompt tiles (`batch::Plan`): its
    /// own decode steps are then left out.
    pub lanes: Option<CommandFootprint>,
    /// Code windows a drafter other than the measured DSpine takes beside the measured ones.
    pub drafter: usize,
    /// The pages counted for a model the sets were not measured with, and those of its prefix
    /// copies.
    pub counted: Option<(super::step::Bill, usize)>,
    /// Activation steering adds one kernel window (`gaudium_steer`) and a small page allowance
    /// on measured (uncounted) models. Zero when off.
    pub steer: bool,
}

/// Command pages / kernel windows added to measured (uncounted) models when `--steer` is on.
const STEER_PAGES: usize = 128;
const STEER_WINDOWS: usize = 1;

/// Whether the pages and windows in this file were measured with a model of these sizes.
// TODO(rusty-bends-overhaul): a model of any other sizes is billed for a count of its own programs.
pub(super) fn measured(m: &crate::model_spec::ModelSpec) -> bool {
    (m.hidden, m.intermediate, m.vocab, m.head_dim, m.n_kv_heads) == (5120, 17_408, 248_320, 256, 4)
        && (m.n_layers, m.n_full_attention_layers()) == (64, LAYERS)
}
/// Pages kept beside a count for the reset and the probes, which take about 950 in a measured load.
const COUNTED_SPARE: usize = 1024;

/// Command pages billed for the prompt reuse copies at 4,096 and at 262,144 positions.
/// At 262,144: three kept positions and the exact end of both banks, what the copies take
/// (`reuse::pages`, 64 with a drafter, 24 for a seed). At 4,096 the measured pages of the
/// earlier copies; one kept position and the end take fewer (52, 28 for a seed), and the larger
/// bill keeps the command sets that load was measured with.
// TODO(rusty-bends-overhaul): the bill is never below the pages the prefix copies take.
pub(super) const PREFIX_PAGES: [usize; 2] = [126, 64];

/// Command pages of the encoder's programs for images of up to 4,096 and up to 8,192 patches, every
/// smaller size and the weight copies of its layers included, as measured with [`ENCODER_LAYERS`].
const ENCODER_PAGES: [usize; 2] = [295, 399];
const ENCODER_LAYERS: usize = 27;
/// Code windows of the encoder's kernels.
const ENCODER_WINDOWS: usize = 5;

/// Why the programs of `groups` groups of paged attention have no command memory.
fn no_room(e: &dyn std::fmt::Display, groups: u64, required: CommandFootprint, paged: usize) -> Box<dyn std::error::Error> {
    crate::engine::direct_hbm::no_room(format!(
        "{e}: a long context of {groups} groups of paged attention needs {} command pages before \
         any optional program ({paged} of them its paged attention), and the command arena \
         holds {}",
        required.command_pages,
        MAX_STOCK_SHARED_BYTES / 4096
    ))
    .into()
}

impl Profile {
    // TODO(rusty-bends-overhaul): the bill of a tower is the measured one of its slots and layers or
    // of more, never of fewer.
    fn encoder_pages(self) -> CommandFootprint {
        self.encoder.map_or(CommandFootprint { command_pages: 0, kernel_windows: 0 }, |(layers, slots)| CommandFootprint {
            command_pages: (ENCODER_PAGES[usize::from(slots > 4096)] * layers.max(ENCODER_LAYERS)).div_ceil(ENCODER_LAYERS),
            kernel_windows: ENCODER_WINDOWS,
        })
    }

    // TODO(rusty-bends-overhaul): remeasure both parities if the pinned kernels,
    // section boundaries or packet encoding change. The kernel-backed test
    // `every_staged_kernel_has_a_billed_window` counts the windows of every
    // configuration without a card. Count shared sections
    // once. The SDK bills the code windows, alignment and setup pages.
    // Include the full view of every operation, both draft heads, samplers,
    // reset, probes and the native prompt path before optional short views.
    // Partial BF16 pairs use two serial tiles. The full, early and
    // middle views cost 1694, 1549 and 1662 pages respectively.
    fn required(self) -> CommandFootprint {
        if let Some((bill, prefix)) = self.counted {
            let encoder = self.encoder_pages();
            return CommandFootprint {
                command_pages: bill.required
                    + COUNTED_SPARE
                    + if self.prefix { prefix + self.park } else { 0 }
                    + encoder.command_pages,
                kernel_windows: bill.windows + encoder.kernel_windows,
            };
        }
        let commands = match (self.fp8, self.images) {
            (true, true) => 12988,
            (true, false) => 13000,
            (false, true) => 12206,
            (false, false) => 12202,
        };
        CommandFootprint {
            command_pages: commands
                + if self.prefix { PREFIX_PAGES[0] + self.park } else { 0 }
                + if self.steer { STEER_PAGES } else { 0 }
                + self.encoder_pages().command_pages,
            kernel_windows: if self.fp8 { 32 } else { 30 }
                + self.drafter
                + if self.steer { STEER_WINDOWS } else { 0 }
                + self.encoder_pages().kernel_windows,
        }
    }

    // Priority is independent of bit position. Keep the original short
    // paths first. Rows in each column are whole resident alternatives.
    // The paired programs do not depend on any single-view shortcut.
    fn groups(self) -> [(Group, usize); 8] {
        use Group::*;
        let pages = match (self.fp8, self.images) {
            (true, true) => [1412, 4384, 4392, 2484, 1430, 1440, 1440, 2133],
            (true, false) => [1428, 4388, 4392, 2484, 1446, 1454, 1454, 2133],
            (false, true) => [1256, 4288, 3952, 2498, 1280, 1286, 1286, 1662],
            (false, false) => [1258, 4288, 3952, 2498, 1282, 1288, 1288, 1662],
        };
        let order = [
            Decode, Prompt, Pairs, Paired2K, Decode1K, Decode2K, Decode3K, Tail2K,
        ];
        std::array::from_fn(|i| (order[i], self.counted.map_or(pages[i], |(bill, _)| bill.groups[order[i] as usize])))
    }

    /// The measured pages of the required set and of each group, by `Group as usize`.
    #[cfg(test)]
    pub(super) fn required_pages(self) -> [usize; 9] {
        let mut out = [self.required().command_pages; 9];
        for (g, n) in self.groups() {
            out[1 + g as usize] = n;
        }
        out
    }

    /// The command sets of a layout of `groups` groups of paged attention (`Layout::paged_groups`;
    /// none for one page of K/V).
    // TODO(rusty-bends-overhaul): an owner that routes experts is never offered more than the
    // command memory its image takes.
    pub(super) fn for_context(self, groups: u64) -> Result<Vec<Choice>> {
        let mut sets = self.every_set(groups)?;
        if self.counted.is_some_and(|(bill, _)| bill.routed) {
            let least = sets.first().map_or(0, |c| c.plan.shared_bytes());
            sets.retain(|c| c.plan.shared_bytes() <= MAX_COMPACT_SHARED_BYTES);
            if sets.is_empty() {
                return Err(format!("the programs take {least} bytes of command memory, and an owner that routes experts has {MAX_COMPACT_SHARED_BYTES}").into());
            }
        }
        Ok(sets)
    }

    fn every_set(self, groups: u64) -> Result<Vec<Choice>> {
        if self.counted.is_some() && self.kv8 {
            return Err("only BF16 K/V is counted".into());
        }
        if self.kv8 && groups == 0 {
            return Err("FP8 K/V has no programs for a single page".into());
        }
        if groups == 0 {
            return self.choices();
        }
        match self.counted {
            Some((bill, _)) => self.counted_choices(bill, groups),
            None => self.long_choices(u64::MAX, groups),
        }
    }

    /// The command sets of a long context whose pages were counted, in the order `long_choices`
    /// gives BF16 weights with 512-row tiles. The short programs of the first groups come before
    /// them, and those of the others, which save a tile a page or two in many, after them.
    // TODO(rusty-bends-overhaul): every counted page is in the required set or in one item.
    fn counted_choices(self, bill: super::step::Bill, groups: u64) -> Result<Vec<Choice>> {
        use Group::*;
        let [paged, one, eight, short, tail] = bill.paged;
        let mut required = self.required();
        required.command_pages += paged;
        let set = |g: Group| (Extra::Set(g), bill.groups[g as usize]);
        // (without short programs of a group, `tail` is zero)
        let tails = |n: u64| std::iter::repeat_n((Extra::Tail, tail), if tail > 0 { n as usize } else { 0 });
        let first = groups.min(FIRST_TAILS);
        let items: Vec<_> = tails(first)
            .chain([
                (Extra::One, one), (Extra::Eight, eight), (Extra::Short, short),
                set(Prompt), set(Decode), set(Decode1K), set(Decode2K), set(Pairs), set(Paired2K), set(Decode3K), set(Tail2K),
            ])
            .chain(tails(groups - first))
            .collect();
        self.select(required, Forms::NONE, &items, u64::MAX).map_err(|e| no_room(&e, groups, required, paged))
    }

    // TODO(rusty-bends-overhaul): bill paged attention across all 16
    // attention layers and both recurrent banks exactly once. The 512
    // prompt views share the mandatory first-tile programs. Keep them
    // together even when running with a smaller command pool.
    fn long_choices(self, budget: u64, groups: u64) -> Result<Vec<Choice>> {
        use Group::*;
        // (measured at 16 groups; the paged attention is billed for the layout's own groups below)
        if self.fp8 && !self.tall {
            return Err("a long context of FP8 weights has 512-row prompt tiles".into());
        }
        let (mut commands, mut windows, pages) = match (self.fp8, self.images) {
            // The FP8 512-row prompt sets include 240 pages each for the
            // two head groups of every seeded recurrence chain, and 50 each
            // for the halved QKVZ projection and prep. Without any optional set, kept position
            // or paged attention the card used 13,960 pages at 32 groups, up to 46 more where
            // the paired stages land elsewhere, and this and the parts below bill 14,011.
            (true, false) => (15310, 34, [1426, 3906, 2480, 1548, 1444, 1452, 1452, 1299]),
            (true, true) => (15314, 34, [1412, 3904, 2480, 1548, 1430, 1440, 1440, 1299]),
            // BF16 windows include the row-parallel prompt prep and the
            // paired page fold, which FP8 counts in its 10 below.
            (false, false) => (16409, 33, [1258, 4288, 3952, 2498, 1286, 1288, 0, 0]),
            (false, true) => (16415, 33, [1256, 4288, 3952, 2498, 1284, 1286, 0, 0]),
        };
        if self.tall && !self.fp8 {
            commands += BF16_TILE.0;
            windows += BF16_TILE.1;
        }
        let [decode, prompt, pairs, paired, one, two, three, tail] = pages;
        // Paired 512-row tiles, which FP8 weights have, add their own joint programs.
        let tall = if self.fp8 && super::layout::pair512() { TALL_PAGES } else { 0 };
        // Per-key-head products add their prep and coeff kernels.
        let kh = if self.fp8 && super::step::chunk::kh_grams() { 2 } else { 0 };
        // Retained FP8 attention values add their page conversion kernel.
        let extra = usize::from(self.fp8 && super::step::pages::fp8_values());
        // Paired tiles with attention glue fold inside their sections.
        let extra = extra
            + usize::from(self.fp8 && super::layout::pair512() && super::step::pages::tall_glue());
        // Their prep with the query scale is one more kernel; the narrower
        // tiles keep the plain prep and the separate scale.
        let extra = extra
            + usize::from(
                self.fp8
                    && super::layout::pair512()
                    && super::step::pages::tall_glue()
                    && super::step::pages::fused_query(),
            );
        // Their query work writes the page cursors with one more kernel.
        let extra = extra
            + usize::from(
                self.fp8 && super::layout::pair512() && super::step::pages::device_cursors(),
            );
        // Compact statistics add the split softmax and the 512-row fold;
        // the paired fold replaces its plain build.
        let extra = extra + 2 * usize::from(self.fp8 && super::step::pages::cstat(self.kv8));
        // Staged diagonal pages add the copy kernel; their fold replaces the
        // paired one and their softmax is the split one.
        let diagonal = self.fp8 && super::layout::pair512() && super::step::pages::diagonal_pages(self.kv8);
        let extra = extra + usize::from(diagonal);
        // An FP8 load takes these with every form of its 512-row attention jobs.
        let split = if self.fp8 { super::step::pages::SPLIT_PAGES } else { 0 };
        let kv8 = self.kv8;
        let compact = compacts(self, groups);
        // The staged diagonal page of the compact statistics follows the pages before it, so
        // that pipeline has its short programs in every group.
        let first = Forms { tails: if compact { groups } else { 0 }, ..Forms::NONE };
        let paged = paged_bill(self, compact, groups, first)?;
        let mut required = CommandFootprint {
            // (the totals were measured with every form, and the compact statistics wherever FP8
            // has them)
            command_pages: commands - paged_bill(Profile { kv8: false, ..self }, self.fp8, 16, Forms::all(16))?
                + paged
                + if self.fp8 { 6800 } else { 0 }
                + tall
                + split
                + if diagonal { DIAGONAL_PAGES } else { 0 }
                + if self.prefix { PREFIX_PAGES[1] + self.park } else { 0 }
                + if self.steer { STEER_PAGES } else { 0 }
                + self.encoder_pages().command_pages,
            kernel_windows: windows
                + if self.fp8 {10}else{0}
                + kh
                + extra
                + self.drafter
                + if self.steer { STEER_WINDOWS } else { 0 }
                + self.encoder_pages().kernel_windows,
        };
        if kv8 {
            let load = usize::from(self.fp8) + usize::from(self.tall);
            required = CommandFootprint {
                command_pages: KV8_PAGES[load]
                    + paged
                    + tall
                    + if self.prefix { PREFIX_PAGES[1] + self.park } else { 0 }
                    + self.encoder_pages().command_pages,
                kernel_windows: KV8_WINDOWS[load] + self.drafter + self.encoder_pages().kernel_windows,
            };
        }
        // In the order they are worth their pages. A short tail saves most of the attention of a
        // tile in the first groups, and a page or two in a hundred past them. The views of a tile
        // within its first 512 or 2,048 positions come after every form of paged attention that
        // a layout of 262,144 positions has.
        let mut items = vec![];
        let mut forms = first;
        let mut form = |pick: Extra, set: &dyn Fn(&mut Forms)| -> Result<()> {
            let without = paged_bill(self, compact, groups, forms)?;
            set(&mut forms);
            items.push((pick, paged_bill(self, compact, groups, forms)?.saturating_sub(without)));
            Ok(())
        };
        let tails = |to: u64| if self.tall && (self.fp8 || kv8) && !compact { to.min(groups) } else { 0 };
        for _ in 0..tails(FIRST_TAILS) {
            form(Extra::Tail, &|f| f.tails += 1)?;
        }
        form(Extra::One, &|f| f.one = true)?;
        form(Extra::Eight, &|f| f.eight = true)?;
        for _ in tails(FIRST_TAILS)..tails(16) {
            form(Extra::Tail, &|f| f.tails += 1)?;
        }
        form(Extra::Short, &|f| f.short = true)?;
        if !kv8 {
            items.push((Extra::Set(Prompt), prompt));
        }
        for _ in tails(16)..tails(groups) {
            items.push((Extra::Tail, TAIL_PAGES));
        }
        let last = self.tall && !self.fp8;
        // (FP8 K/V has the full view only)
        items.extend(if kv8 { vec![] } else { vec![
            (Decode, decode),
            // (with 512-row BF16 tiles the pairs of 256 rows only read what those leave)
            if last { (Decode1K, one) } else { (Pairs, pairs) },
            if last { (Decode2K, two) } else { (Paired2K, paired) },
            if last { (Pairs, pairs) } else { (Decode1K, one) },
            if last { (Paired2K, paired) } else { (Decode2K, two) },
            (Decode3K, three),
            (Tail2K, tail),
        ] }.into_iter().map(|(g, n)| (Extra::Set(g), n)));
        self.select(required, first, &items, budget).map_err(|e| no_room(&e, groups, required, paged))
    }

    pub(super) fn choices(self) -> Result<Vec<Choice>> {
        self.choices_with_budget(u64::MAX)
    }

    // TODO(rusty-bends-overhaul): offer only complete sets. At a given budget,
    // take whole groups in priority order. A smaller group can use the gap
    // before a large one fits. The next budget where this decision can change
    // is the cheapest skipped group plus the prefix it saw. At that boundary
    // at least one more important group fits and the allocation grows strictly.
    fn choices_with_budget(self, budget: u64) -> Result<Vec<Choice>> {
        self.select(self.required(), Forms::NONE, &self.groups().map(|(g, n)| (Extra::Set(g), n)), budget)
    }

    // TODO(rusty-bends-overhaul): with lanes no program of a one-lane decode step is offered, and
    // the lanes' own are always in.
    fn select(
        self,
        mut required: CommandFootprint,
        forms: Forms,
        items: &[(Extra, usize)],
        budget: u64,
    ) -> Result<Vec<Choice>> {
        if let Some(lanes) = self.lanes {
            required.command_pages += lanes.command_pages;
            required.kernel_windows += lanes.kernel_windows;
        }
        let base = StockCommandPlan::new(required, budget)?;
        let mut selections = Vec::new();
        let mut available = base.allocation_bytes();
        loop {
            let mut choice = Choice {
                coverage: Coverage::default(),
                forms,
                plan: base,
            };
            let mut next = None;
            for &(item, pages) in items {
                if pages == 0 || (self.lanes.is_some() && item.decodes()) {
                    continue;
                }
                let mut plan = choice.plan;
                if !plan.try_include(CommandFootprint {
                    command_pages: pages,
                    kernel_windows: 0,
                })? {
                    continue;
                }
                let bytes = plan.allocation_bytes();
                if bytes <= available {
                    choice.plan = plan;
                    match item {
                        Extra::Set(group) => choice.coverage.0 |= group.bit(),
                        Extra::One => choice.forms.one = true,
                        Extra::Eight => choice.forms.eight = true,
                        Extra::Short => choice.forms.short = true,
                        Extra::Tail => choice.forms.tails += 1,
                    }
                } else {
                    next = Some(next.map_or(bytes, |n: u64| n.min(bytes)));
                }
            }
            if choice.plan.allocation_bytes() != available {
                return Err("inconsistent Direct command sizing".into());
            }
            selections.push(choice);
            let Some(bytes) = next else { break };
            available = bytes;
        }
        Ok(selections)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn profiles() -> impl Iterator<Item = Profile> {
        (0..8).map(|mask| Profile {
            fp8: mask & 1 != 0,
            prefix: mask & 2 != 0,
            images: mask & 4 != 0,
            kv8: false,
            tall: true,
            encoder: None,
            park: 0,
            lanes: None,
            drafter: 0,
            counted: None,
            steer: false,
        })
    }

    /// The loads of a long context: [`profiles`], and BF16 weights without 512-row tiles.
    fn long_profiles() -> impl Iterator<Item = Profile> {
        profiles().chain(profiles().filter(|p| !p.fp8).map(|p| Profile { tall: false, ..p }))
    }
    fn load(fp8: bool, kv8: bool, tall: bool) -> Profile {
        Profile { fp8, kv8, tall, ..profiles().next().unwrap() }
    }

    /// The sets a one-page context prepares in the whole 128 MiB arena.
    /// Only a text-only FP8 load with a resident prefix is too large for
    /// all of them: it leaves out the last one, so a partial second tile
    /// of a prompt up to 2,048 rows uses the full view.
    fn fitting(p: Profile) -> u16 {
        let full = (1 << p.groups().len()) - 1;
        if p.fp8 && p.prefix && !p.images {
            full & !Group::Tail2K.bit()
        } else {
            full
        }
    }

    // A load of several lanes holds their programs in place of the decode steps of one lane, and
    // gives up optional programs of its own, or fails, before it leaves out any of theirs.
    #[test]
    fn lanes_replace_the_decode_steps_of_one_lane() -> Result<()> {
        let bare = Profile { prefix: false, ..load(false, false, true) };
        let of = |pages| Profile { lanes: Some(CommandFootprint { command_pages: pages, kernel_windows: 14 }), ..bare }.for_context(4);
        let last = |c: Vec<Choice>| *c.last().unwrap();
        let (alone, few, many) = (last(bare.for_context(4)?), last(of(2000)?), last(of(12_000)?));
        for c in [few, many] {
            assert!(!c.forms.one && !c.forms.eight);
            assert!([Group::Decode, Group::Decode1K, Group::Decode2K, Group::Decode3K].iter().all(|g| !c.coverage.has(*g)));
        }
        assert!(alone.forms.one && alone.coverage.has(Group::Decode));
        assert!(few.left_out(alone).len() <= many.left_out(alone).len());
        // (the most the lanes can take: the prompts keep only what every load prepares)
        let tight = last((12_000..32_000).rev().step_by(50).find_map(|n| of(n).ok()).unwrap());
        assert!(!tight.left_out(alone).is_empty() && few.left_out(alone).is_empty(), "{tight:?}");
        assert!(many.plan.footprint().command_pages > 12_000);
        assert!(many.coverage.mask() & few.coverage.mask() == many.coverage.mask());
        assert!(of(32_000).is_err());
        Ok(())
    }

    // The paged attention is billed for the layout's own groups and forms: what the card took at
    // 3, 8 and 16 groups with every form, and a program less for each form left out.
    #[test]
    fn paged_attention_is_billed_by_program() -> Result<()> {
        let all = |fp8, tall, g| {
            let p = load(fp8, false, tall);
            paged_bill(p, compacts(p, g), g, Forms::all(g)).unwrap() - PAGED_SPARE
        };
        assert_eq!([3, 8, 16].map(|g| all(false, false, g)), [955, 2205, 4205]);
        assert_eq!([3, 8, 16].map(|g| all(false, true, g)), [1134, 2629, 5021]);
        assert_eq!([3, 8, 16].map(|g| all(true, true, g)), [2243, 5593, 10953]);
        for (fp8, tall) in [(false, false), (false, true), (true, true)] {
            for g in [17, 61, 64] {
                let bill = |forms| paged_bill(load(fp8, false, tall), false, g, forms).unwrap();
                let full = Forms::all(g);
                let less = |forms| bill(full) - bill(forms);
                let g = g as usize;
                assert_eq!(less(Forms { one: false, ..full }), 49 * g);
                assert_eq!(less(Forms { eight: false, ..full }), 49 * g);
                assert_eq!(less(Forms { short: false, ..full }), 54 * g + 13 - usize::from(fp8));
                assert_eq!(less(Forms { tails: 1, ..full }), if fp8 { 259 * (g - 1) } else { 0 });
            }
        }
        Ok(())
    }

    // A long FP8 load without kept positions or short views used 13,960 pages beside its paged
    // attention at 32 groups. Where its paired stages land can add 15 and 31, and the staged
    // diagonal pages come on top. (786,432 positions without the FP8 value copies ran out by 9.)
    // TODO(rusty-bends-overhaul): the bill of a load without any optional set is never below the
    // pages its fixed programs take at any address.
    #[test]
    fn the_fixed_programs_of_a_long_fp8_load_are_billed_in_full() -> Result<()> {
        for images in [false, true] {
            let p = Profile { prefix: false, images, ..load(true, false, true) };
            for g in [16, 17, 32, 48] {
                let all = p.for_context(g)?;
                let c = all.iter().find(|c| c.coverage.mask() == 0).unwrap();
                let paged = paged_bill(p, compacts(p, g), g, c.forms)?;
                let fixed = c.plan.footprint().command_pages - paged;
                assert!(fixed >= 13_960 + 15 + 31 + DIAGONAL_PAGES, "images {images}, {g} groups: {fixed}");
            }
        }
        Ok(())
    }

    // Over FP8 K/V: what the offline plan of whole loads took, and no set of short views, which
    // read a BF16 cache.
    #[test]
    fn fp8_kv_is_billed_by_its_own_programs() -> Result<()> {
        let bill = |fp8, tall, g, forms| {
            let p = load(fp8, true, tall);
            paged_bill(p, compacts(p, g), g, forms).unwrap() - PAGED_SPARE
        };
        assert_eq!([4, 16].map(|g| bill(true, true, g, Forms::all(g))), [2995, 11227]);
        assert_eq!([3, 16].map(|g| bill(false, true, g, Forms::all(g))), [2297, 11215]);
        for fp8 in [false, true] {
            assert_eq!(bill(fp8, true, 62, Forms { tails: 6, ..Forms::NONE }), 18828);
        }
        assert_eq!(bill(false, false, 16, Forms::all(16)), 4463);
        for p in long_profiles().map(|p| Profile { kv8: true, ..p }) {
            assert!(p.for_context(0).is_err());
            for g in [2, 16, 61, 62] {
                let all = p.for_context(g)?;
                assert!(all.iter().all(|c| c.coverage.mask() == 0), "{p:?} {g}");
                let c = all.last().unwrap();
                assert!(!p.tall || c.forms.tails >= g.min(FIRST_TAILS), "{p:?} {g} {:?}", c.forms);
                if g <= 16 {
                    assert_eq!(c.forms, Forms { tails: if p.tall { g } else { 0 }, ..Forms::all(0) }, "{p:?} {g}");
                }
            }
        }
        Ok(())
    }

    // Every form of paged attention that a layout of 262,144 positions had is there up to that
    // size. Longer ones leave out the forms worth the least first, and one whose required
    // programs outgrow the command arena is refused with the numbers.
    #[test]
    fn a_longer_context_leaves_optional_forms_out() -> Result<()> {
        for p in long_profiles() {
            for g in 1..=16 {
                let c = *p.for_context(g)?.last().unwrap();
                assert_eq!(c.forms, Forms { tails: if p.fp8 { g } else { 0 }, ..Forms::all(0) }, "{p:?} {g}");
                assert!(c.coverage.has(Group::Prompt));
            }
            // 1,048,576 positions
            let mut last = *p.for_context(16)?.last().unwrap();
            for g in 17..=64 {
                let c = *p.for_context(g)?.last().unwrap();
                let [a, b] = [last.forms, c.forms].map(|f| [f.one, f.eight, f.short].map(u8::from).iter().sum::<u8>());
                assert!(b <= a, "{p:?} {g}: {:?} after {:?}", c.forms, last.forms);
                // (64 groups of BF16 K/V and their FP8 copy fit no card beside the weights)
                assert!(!p.fp8 || g == 64 || c.forms.tails >= FIRST_TAILS, "{p:?} {g}: {:?}", c.forms);
                last = c;
            }
            let g = (65..).find(|&g| p.for_context(g).is_err()).unwrap();
            let e = p.for_context(g).unwrap_err().to_string();
            assert!(e.contains(&format!("a long context of {g} groups")) && e.contains("command pages"), "{e}");
        }
        Ok(())
    }
    #[test]
    fn long_pool_fits_whole_sets_and_stops_at_the_measured_total() -> Result<()> {
        for p in long_profiles() {
            let all = p.for_context(16)?;
            // The FP8 prompt programs of paired 512-row tiles leave room in
            // the 128 MiB arena for some of the short-context views only.
            let (pages, mask) = match (p.fp8, p.prefix, p.images) {
                (false, prefix, _) if p.tall => (30485 - if prefix { 0 } else { 64 }, 0x1f),
                (true, false, false) => (31884, 0x43),
                (true, true, false) => (31844, 0x0b),
                (true, false, true) => (31872, 0x43),
                (true, true, true) => (31818, 0x0b),
                (false, prefix, _) => (31043 - if prefix { 0 } else { 64 }, 0x5f),
            };
            let last = all.last().unwrap();
            assert_eq!((last.plan.footprint().command_pages, last.coverage.mask()), (pages, mask), "{p:?}");
            assert!(last.coverage.includes(256, Attention::Early));
            assert!(all
                .windows(2)
                .all(|w| w[0].plan.allocation_bytes() < w[1].plan.allocation_bytes()));
            for c in &all {
                let bytes = c.plan.allocation_bytes();
                assert!(bytes <= 128 << 20);
                assert!(c.coverage.includes(256, Attention::Full));
                let picks = |c: &Choice| (c.coverage, c.forms);
                assert_eq!(picks(p.long_choices(bytes, 16)?.last().unwrap()), picks(c));
                assert!(p.long_choices(bytes - 1, 16).map_or(true, |smaller| picks(smaller.last().unwrap()) != picks(c)));
            }
        }
        Ok(())
    }
    #[test]
    fn an_encoder_is_billed_and_its_load_still_fits() -> Result<()> {
        for p in profiles().filter(|p| p.images) {
            for (slots, pages) in [(4096, 295), (8192, 399)] {
                let with = Profile { encoder: Some((27, slots)), ..p };
                // It takes the room of optional short views only, never leaving more of them (a
                // smaller one may fit where a larger one no longer does).
                for long in [false, true] {
                    let groups = if long { 16 } else { 0 };
                    let views = |p: Profile| -> Result<u32> { Ok(p.for_context(groups)?.last().unwrap().coverage.mask().count_ones()) };
                    assert!(views(with)? <= views(p)?);
                }
                assert_eq!(with.required().command_pages, p.required().command_pages + pages);
                assert_eq!(with.required().kernel_windows, p.required().kernel_windows + ENCODER_WINDOWS);
                // and beside a count of the load's own programs
                let bill = super::super::step::Bill { required: 9000, groups: [100; 8], windows: 13, paged: [100; 5], routed: false };
                let counted = |p: Profile| Profile { counted: Some((bill, 0)), ..p }.required();
                assert_eq!(counted(with).command_pages, counted(p).command_pages + pages);
                assert_eq!(counted(with).kernel_windows, counted(p).kernel_windows + ENCODER_WINDOWS);
            }
        }
        Ok(())
    }

    #[test]
    fn full_inventory_matches_the_measured_command_pages() -> Result<()> {
        for p in profiles() {
            let with_prefix = match (p.fp8, p.images) {
                (true, true) => 32229,
                (true, false) if p.prefix => 30172,
                (true, false) => 30172 + 2133,
                (false, true) => 29840,
                (false, false) => 29844,
            };
            let pages = with_prefix - if p.prefix { 0 } else { 126 };
            let max = p.choices()?.pop().unwrap().plan.footprint();
            assert_eq!(max.command_pages, pages);
            assert_eq!(max.kernel_windows, if p.fp8 { 32 } else { 30 });
        }
        Ok(())
    }

    #[test]
    fn prefix_pages_are_billed_exactly_once() -> Result<()> {
        for p in profiles().filter(|v| v.prefix) {
            let uncached = Profile { prefix: false, ..p };
            let a = p.choices()?;
            let b = uncached.choices()?;
            // The prefix takes the room of the last set in one profile.
            let cut = usize::from(fitting(p) != fitting(uncached));
            assert_eq!(a.len() + cut, b.len());
            assert!(p.required().command_pages > uncached.required().command_pages);
            let prefix =
                (p.required().command_pages - uncached.required().command_pages) as u64 * 4096;
            for (cached, plain) in a.iter().zip(&b) {
                assert_eq!(cached.coverage, plain.coverage);
                assert_eq!(
                    cached.plan.footprint().kernel_windows,
                    plain.plan.footprint().kernel_windows
                );
                assert_eq!(
                    cached.plan.allocation_bytes(),
                    plain.plan.allocation_bytes() + prefix
                );
            }
        }
        Ok(())
    }

    #[test]
    fn small_pool_exact_fit_saturation_and_plan_identity() -> Result<()> {
        for profile in profiles() {
            let all = profile.choices()?;
            let offers = all.iter().map(|a| a.plan).collect::<Vec<_>>();
            for (i, choice) in all.iter().enumerate() {
                let bytes = choice.plan.allocation_bytes();
                let fit = profile.choices_with_budget(bytes)?;
                assert_eq!(fit.len(), i + 1);
                assert_eq!(fit.last().unwrap().coverage, choice.coverage);
                assert_eq!(
                    StockCommandPlan::select(&offers, bytes)?.shared_bytes(),
                    choice.plan.shared_bytes()
                );
                if i == 0 {
                    assert!(profile.choices_with_budget(bytes - 1).is_err());
                    assert!(StockCommandPlan::select(&offers, bytes - 1).is_err());
                } else {
                    assert_eq!(profile.choices_with_budget(bytes - 1)?.len(), i);
                    assert_eq!(StockCommandPlan::select(&offers, bytes - 1)?, offers[i - 1]);
                }
                let actual = choice.plan.footprint();
                choice.verify(actual)?;
                assert!(choice
                    .verify(CommandFootprint {
                        command_pages: actual.command_pages + 1,
                        ..actual
                    })
                    .is_err());
                assert!(choice
                    .verify(CommandFootprint {
                        kernel_windows: actual.kernel_windows + 1,
                        ..actual
                    })
                    .is_err());
                for width in [1, 8, 16, 64, 128, 256] {
                    assert!(choice.coverage.includes(width, Attention::Full));
                }
            }
            let max = offers.last().unwrap();
            assert_eq!(*max, StockCommandPlan::select(&offers, u64::MAX)?);
            assert!(max.shared_bytes() <= g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES);
            assert!(profile.choices_with_budget(0).is_err());
            assert!(profile.choices_with_budget(8192).is_err());
            let mut plan = *max;
            assert!(plan
                .try_include(CommandFootprint {
                    command_pages: usize::MAX,
                    kernel_windows: 0
                })
                .is_err());
            assert_eq!(plan, *max);
        }
        Ok(())
    }

    #[test]
    fn whole_tile_must_fit_in_an_installed_view() -> Result<()> {
        use Attention::*;
        for (view, next) in [(Early, K1), (K1, K2), (K2, K3), (K3, Full)] {
            for size in [1, 8, 16] {
                assert_eq!(
                    Attention::select(view.width() - size, size, |_| true)?,
                    view
                );
                assert_eq!(
                    Attention::select(view.width() - size + 1, size, |_| true)?,
                    next
                );
                assert_eq!(
                    Attention::select(view.width() - size, size, |_| false)?,
                    Full
                );
            }
        }
        assert_eq!(Attention::select(501, 16, |v| v == K2)?, K2);
        assert_eq!(Attention::select(4080, 16, |_| true)?, Full);
        for at in [4081, u32::MAX] {
            assert!(Attention::select(at, 16, |_| true).is_err());
        }
        assert!(Attention::select(0, 0, |_| true).is_err());
        Ok(())
    }

    #[test]
    fn every_pool_size_matches_the_first_complete_set_in_priority_order() -> Result<()> {
        for profile in profiles() {
            let all = profile.choices()?;
            let offers = all.iter().map(|c| c.plan).collect::<Vec<_>>();
            let need = profile.required();
            let min = need.command_pages + need.kernel_windows * 16 + 15 + 2;
            let ceiling = g2cf_exec::runtime::dag::MAX_STOCK_SHARED_BYTES as usize / 4096 + 2;
            assert_eq!(offers[0].allocation_bytes(), (min as u64) * 4096);
            let mut covered = 0;
            let mut skipped_large = false;
            for pages in min..=ceiling {
                let mut spare = pages - min;
                let mut expected = 0;
                let mut missed = false;
                for (group, cost) in profile.groups() {
                    if cost <= spare {
                        spare -= cost;
                        expected |= group.bit();
                        skipped_large |= missed;
                    } else {
                        missed = true;
                    }
                }
                let plan = StockCommandPlan::select(&offers, (pages as u64) * 4096)?;
                let actual = all.iter().find(|c| c.plan == plan).unwrap().coverage;
                assert_eq!(actual.mask(), expected);
                assert_eq!(plan.allocation_bytes(), ((pages - spare) as u64) * 4096);
                covered |= expected;
            }
            assert!(skipped_large);
            assert_eq!(covered, fitting(profile));
        }
        Ok(())
    }

    #[test]
    fn sparse_sets_never_select_an_absent_view() -> Result<()> {
        for raw in 0..1u16 << 8 {
            let set = Coverage(raw);
            for size in [1, 8, 16, 64, 128, 256] {
                for end in [512, 513, 1024, 1025, 2048, 2049, 3072, 3073, 4096] {
                    let chosen = Attention::select(end - size, size, |a| set.includes(size, a))?;
                    let mut expected = 4096;
                    let early = if size <= 16 { 1 } else { 2 };
                    for (n, bit) in [(512, early), (1024, 8), (2048, 16), (3072, 32)] {
                        if end <= n && (size <= 16 || n == 512) && raw & bit != 0 {
                            expected = n;
                            break;
                        }
                    }
                    assert_eq!(chosen.width(), expected);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn budget_stops_at_useful_work_and_keeps_common_views() -> Result<()> {
        for profile in profiles() {
            let choices = profile.choices()?;
            let offers: Vec<_> = choices.iter().map(|v| v.plan).collect();
            // Stock capacity is a ceiling, never a target allocation.
            let largest = choices.last().unwrap();
            assert_eq!(largest.coverage.mask(), fitting(profile));
            assert!(largest.plan.allocation_bytes() < 128 << 20);
            for limit in [128, 256, 512] {
                let end = StockCommandPlan::select(&offers, limit << 20)?;
                assert_eq!(end, largest.plan);
                assert_eq!(
                    profile
                        .choices_with_budget(limit << 20)?
                        .last()
                        .unwrap()
                        .plan,
                    end
                );
            }
            // At 96 MiB all three original short paths still fit. With
            // only the minimum budget each operation uses its full view.
            let coverage = |mb: u64| -> Result<Coverage> {
                let p = StockCommandPlan::select(&offers, mb << 20)?;
                Ok(choices.iter().find(|c| c.plan == p).unwrap().coverage)
            };
            let original = coverage(96)?;
            for group in [Group::Decode, Group::Prompt, Group::Pairs] {
                assert!(original.has(group));
            }
            let sparse = choices.first().unwrap().coverage;
            assert_eq!(sparse.mask(), 0);
            assert_eq!(
                Attention::select(0, 16, |v| sparse.includes(16, v))?,
                Attention::Full
            );
        }
        Ok(())
    }
}
