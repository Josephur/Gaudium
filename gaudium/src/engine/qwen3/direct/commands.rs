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
// TODO(proof #1217): every width has a program for every group of the layout, its own or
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

/// Command pages in the place of one code window: both lie in the same memory.
const WINDOW_PAGES: usize = (g2cf_exec::tpc::KERNEL_BYTES / 4096) as usize;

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
// TODO(proof #1217): the bill covers the programs of every group of the layout.
fn paged_bill(p: Profile, compact: bool, groups: u64, forms: Forms) -> Result<usize> {
    let Profile { fp8, kv8, tall, .. } = p;
    let g = usize::try_from(groups).ok().filter(|&g| g < 1 << 20).ok_or("too many groups of paged attention")?;
    let tails = usize::try_from(forms.tails)?.min(g);
    // the query and answer copies of every layer, all that a width on another's programs has
    let ends = 2 * LAYERS;
    let own = paged_own(groups);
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
/// Pages of the paged attention of a width with programs of its own.
fn paged_own(groups: u64) -> usize {
    (3 * LAYERS + 1) * groups as usize + 2 * LAYERS
}
/// Pages of the programs that serve every loaded group, in 64 and 128 rows.
const SHARED_GROUPS: usize = 13;
/// Pages of the 512-row programs of one, two and three pages of one group, and of their folds.
const TAIL_PAGES: usize = LAYERS * (3 + 5 + 8) + 3;
/// Pages of the four staged diagonal programs.
const STAGED_PAGES: usize = 12;
/// Command pages of a load over FP8 K/V with BF16 weights, without and with 512-row tiles, and
/// with FP8 weights, without its paged attention and the paired 512-row stages: the full view of
/// every width, both draft heads and the samplers counted 4,451, 6,681 and 6,612 before the boxes of
/// every core in short steps (10 pages more with BF16 weights), and the rest is for the reset and the probes.
// TODO(proof #1217): the bill of FP8 K/V is never below the pages its load prepares.
const KV8_PAGES: [usize; 3] = [5410, 7610, 7500];
/// Code windows of the same loads (`every_staged_kernel_has_a_billed_window`).
const KV8_WINDOWS: [usize; 3] = [36, 44, 48];
/// Code windows of a DFlash2 drafter past those of the DSpine, 1 to 4 by the form of the load
/// (`every_staged_kernel_has_a_billed_window`).
// TODO(proof #1217): never below the kernels the drafter's programs add.
pub(super) const DFLASH2_WINDOWS: usize = 4;
/// Whether a layout of `groups` groups folds with the compact statistics.
fn compacts(p: Profile, groups: u64) -> bool {
    p.tall && (p.fp8 || p.kv8) && super::step::pages::cstat()
        && groups * (super::step::pages::GROUP_ROWS / KV_CHUNK) <= crate::engine::qwen3::DIRECT_COMPACT_PAGES
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Choice {
    pub coverage: Coverage,
    /// The forms of paged attention (every one of a layout of one page, which has none).
    pub forms: Forms,
    pub plan: StockCommandPlan,
    /// The command pages of its programs. A plan may hold more (`filled`).
    pub billed: usize,
}

/// `sets`, and the last of them in all the command memory an owner has, for a load whose whole steps
/// (`step::whole`) take what its other programs leave.
/// `wide`: the bytes its owner has beyond the common ones ([`Profile::wide`]).
// TODO(proof #1217): the last set is never larger than its owner's command memory, and has
// the programs of the largest one before it.
pub(super) fn filled(mut sets: Vec<Choice>, routed: bool, wide: u64) -> Result<Vec<Choice>> {
    let most = wide + if routed { MAX_COMPACT_SHARED_BYTES } else { MAX_STOCK_SHARED_BYTES };
    let last = *sets.last().ok_or("no command set to fill")?;
    let left = usize::try_from(most.saturating_sub(last.plan.shared_bytes()) / 4096)?;
    let mut plan = last.plan;
    if left > 0 && plan.try_include(CommandFootprint { command_pages: left, kernel_windows: 0 })? {
        sets.push(Choice { plan, ..last });
    }
    Ok(sets)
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

    /// This set for a load of `p` whose steps past the first page of keys are whole ones
    /// (`step::whole`), which would take `wanted` command pages. A step over that page is as fast as
    /// one over the first 1,024 to 3,072 positions of it alone (measured on the 8B and the 27B), so
    /// those views stay out, and so do as many of the other short views as leave the steps their room.
    // TODO(proof #1217): takes optional programs out only, and its plan stays the same.
    pub(super) fn beside_steps(self, p: Profile, groups: u64, wanted: usize) -> Self {
        self.room_beside(p, groups, wanted).0
    }

    /// [`Choice::beside_steps`], and about the command pages it leaves the steps.
    fn room_beside(mut self, p: Profile, groups: u64, wanted: usize) -> (Self, usize) {
        use Group::*;
        // (the whole steps take the place of the programs `alone`, which the set holds room for)
        let own = 3 * p.counted.map_or(paged_own(groups), |(bill, _)| bill.paged[1]);
        let arena = self.plan.shared_bytes() as usize / 4096;
        let mut free = (arena + own).saturating_sub(self.billed);
        let pages = p.optional();
        let needless = [Decode1K, Decode2K, Decode3K];
        for g in needless.into_iter().chain([Paired2K, Pairs, Prompt, Decode]) {
            if self.coverage.has(g) && (needless.contains(&g) || free < wanted) {
                self.coverage.0 &= !g.bit();
                free += pages[g as usize];
            }
        }
        (self, free)
    }

    /// About the command pages this set leaves the whole steps of a load of `p`, which would take
    /// `wanted`: what its plan holds beside the code windows, less its own programs. Beside routed
    /// experts it gives up no program for them.
    pub(super) fn left_for_steps(self, p: Profile, groups: u64, wanted: usize) -> usize {
        let routed = p.counted.is_some_and(|(bill, _)| bill.routed);
        let free = self.room_beside(p, groups, if routed { 0 } else { wanted }).1;
        free.saturating_sub(self.plan.footprint().kernel_windows * WINDOW_PAGES)
    }

    /// How many of the optional programs that matter to a prompt `full` holds and this plan does not: all but
    /// the short ones of the later groups, which save a tile a page or two in many.
    pub(super) fn lost(self, full: Self) -> usize {
        let first = |c: Self| Self { forms: Forms { tails: c.forms.tails.min(FIRST_TAILS), ..c.forms }, ..c };
        let tails = first(full).forms.tails.saturating_sub(first(self).forms.tails) as usize;
        first(self).left_out(first(full)).len() + tails.saturating_sub(1)
    }

    /// The optional prompt programs that `full` holds and this plan does not, for a load's log.
    pub(super) fn left_out(self, full: Self) -> Vec<String> {
        use Group::*;
        let mut out: Vec<String> = [Prompt, Pairs, Paired2K]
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

/// What the programs of several lanes take beside a load's prompt tiles (`batch::Plan::bill`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LaneBill {
    /// Every launch of theirs, and a window for each of their texts.
    pub commands: CommandFootprint,
    /// Whether one of those texts is the steering kernel's.
    pub steers: bool,
}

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
    /// What the programs of several lanes take beside this load's prompt tiles: its own decode steps
    /// are then left out.
    pub lanes: Option<LaneBill>,
    /// Bytes for commands beyond the common ones (`direct_owner::wide_commands`).
    pub wide: u64,
    /// Code windows a drafter other than the measured DSpine takes beside the measured ones.
    pub drafter: usize,
    /// The pages counted for a model the sets were not measured with, and those of its prefix
    /// copies.
    pub counted: Option<(super::step::Bill, usize)>,
    /// Activation steering adds one kernel window (`gaudium_steer`) and a small page allowance
    /// on measured (uncounted) models. Zero when off. A count has both in it.
    pub steer: bool,
    /// Command pages billed for optional Direct observatory copy/gather programs (`DirectPlan::command_pages`).
    /// Zero when `--observatory` is off.
    pub observatory: usize,
}

/// Command pages / kernel windows added to measured (uncounted) models when `--steer` is on.
pub(super) const STEER_PAGES: usize = 128;
const STEER_WINDOWS: usize = 1;

/// Whether the pages and windows in this file were measured with a model of these sizes.
// TODO(proof #1217): a model of any other sizes is billed for a count of its own programs.
pub(super) fn measured(m: &crate::model_spec::ModelSpec) -> bool {
    (m.hidden, m.intermediate, m.vocab, m.head_dim, m.n_kv_heads) == (5120, 17_408, 248_320, 256, 4)
        && (m.n_layers, m.n_full_attention_layers()) == (64, LAYERS)
}
/// Whether they were measured with a load of `m`: those with FP8 weights had FP8 values.
pub(super) fn measured_load(m: &crate::model_spec::ModelSpec) -> bool {
    measured(m) && !(m.fp8_weights && m.bf16_values)
}
/// Pages kept beside a count for the reset and the probes, which take about 950 in a measured load.
const COUNTED_SPARE: usize = 1024;

/// Command pages billed for the prompt reuse copies at 4,096 and at 262,144 positions.
/// At 262,144: three kept positions and the exact end of either bank and chunk slot, what the
/// copies take (`reuse::pages`, 108 with a drafter). At 4,096 the measured pages of the
/// earlier copies; one kept position and the end take fewer (104, 64 for a seed), and the larger
/// bill keeps the command sets that load was measured with.
// TODO(proof #1217): the bill is never below the pages the prefix copies take.
pub(super) const PREFIX_PAGES: [usize; 2] = [126, 108];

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
    // TODO(proof #1217): the bill of a tower is the measured one of its slots and layers or
    // of more, never of fewer.
    fn encoder_pages(self) -> CommandFootprint {
        self.encoder.map_or(CommandFootprint { command_pages: 0, kernel_windows: 0 }, |(layers, slots)| CommandFootprint {
            command_pages: (ENCODER_PAGES[usize::from(slots > 4096)] * layers.max(ENCODER_LAYERS)).div_ceil(ENCODER_LAYERS),
            kernel_windows: ENCODER_WINDOWS,
        })
    }

    // TODO(proof #1217): remeasure both parities if the pinned kernels,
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
                    + encoder.command_pages
                    + self.observatory,
                kernel_windows: bill.windows + encoder.kernel_windows,
            };
        }
        // Measured with a drafter: 8,695 pages with FP8 weights and 8,112 with BF16. Images move the
        // embedding gather to a program of its own, and another address can take a page more.
        let commands = if self.fp8 { 8746 } else { 8160 };
        CommandFootprint {
            command_pages: commands
                + if self.prefix { PREFIX_PAGES[0] + self.park } else { 0 }
                + if self.steer { STEER_PAGES } else { 0 }
                + self.encoder_pages().command_pages
                + self.observatory,
            kernel_windows: if self.fp8 { 33 } else { 30 }
                + self.drafter
                + if self.steer { STEER_WINDOWS } else { 0 }
                + self.encoder_pages().kernel_windows,
        }
    }

    // Priority is independent of bit position. Keep the original short
    // paths first. Rows in each column are whole resident alternatives.
    // The paired programs do not depend on any single-view shortcut.
    fn groups(self) -> [(Group, usize); 7] {
        use Group::*;
        // (measured; the first program of a width also holds what all of its views share)
        let pages = if self.fp8 {
            [1320, 4832, 2199, 2199, 1320, 1320, 1320]
        } else {
            [1268, 4644, 1873, 1873, 1268, 1270, 1270]
        };
        let order = [
            Decode, Prompt, Pairs, Paired2K, Decode1K, Decode2K, Decode3K,
        ];
        std::array::from_fn(|i| (order[i], self.counted.map_or(pages[i], |(bill, _)| bill.groups[order[i] as usize])))
    }

    /// The measured pages of the required set and of each group, by `Group as usize`.
    #[cfg(test)]
    pub(super) fn required_pages(self) -> [usize; 8] {
        let mut out = [self.required().command_pages; 8];
        for (g, n) in self.groups() {
            out[1 + g as usize] = n;
        }
        out
    }

    /// The command sets of a layout of `groups` groups of paged attention (`Layout::paged_groups`;
    /// none for one page of K/V).
    // TODO(proof #1217): an owner that routes experts is never offered more than the
    // command memory its image takes.
    pub(super) fn for_context(self, groups: u64) -> Result<Vec<Choice>> {
        let mut sets = self.every_set(groups)?;
        if self.counted.is_some_and(|(bill, _)| bill.routed) {
            let least = sets.first().map_or(0, |c| c.plan.shared_bytes());
            let room = MAX_COMPACT_SHARED_BYTES + self.wide;
            sets.retain(|c| c.plan.shared_bytes() <= room);
            if sets.is_empty() {
                return Err(format!("the programs take {least} bytes of command memory, and an owner that routes experts has {room}").into());
            }
        }
        Ok(sets)
    }

    fn every_set(self, groups: u64) -> Result<Vec<Choice>> {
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
    // TODO(proof #1217): every counted page is in the required set or in one item.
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
                set(Prompt), set(Decode), set(Decode1K), set(Decode2K), set(Pairs), set(Paired2K), set(Decode3K),
            ])
            .chain(tails(groups - first))
            .collect();
        self.select(required, Forms::NONE, &items, u64::MAX).map_err(|e| no_room(&e, groups, required, paged))
    }

    /// The pages of every group in a long context, by `Group as usize`, as measured at 16 groups.
    fn optional(self) -> [usize; 7] {
        if let Some((bill, _)) = self.counted {
            return bill.groups;
        }
        match (self.fp8, self.images) {
            (true, false) => [1426, 3906, 2480, 1444, 1452, 1452, 1548],
            (true, true) => [1412, 3904, 2480, 1430, 1440, 1440, 1548],
            (false, false) => [1268, 4288, 3952, 1296, 1298, 0, 2498],
            (false, true) => [1266, 4288, 3952, 1294, 1296, 0, 2498],
        }
    }

    // TODO(proof #1217): bill paged attention across all 16
    // attention layers and both recurrent banks exactly once. The 512
    // prompt views share the mandatory first-tile programs. Keep them
    // together even when running with a smaller command pool.
    fn long_choices(self, budget: u64, groups: u64) -> Result<Vec<Choice>> {
        use Group::*;
        // (measured at 16 groups; the paged attention is billed for the layout's own groups below)
        if self.fp8 && !self.tall {
            return Err("a long context of FP8 weights has 512-row prompt tiles".into());
        }
        // These totals are of the recurrence before the one of 64-row chunks, and they hold room for
        // the one-row and verify steps in programs of their own, which a load prepares only where
        // the whole steps do not fit. An FP8 load of 64 groups with whole steps takes 8,253 pages
        // beside its paged attention, its short views and its prefix copies.
        let (mut commands, mut windows) = match (self.fp8, self.images) {
            // The FP8 512-row prompt sets include 240 pages each for the
            // two head groups of every seeded recurrence chain, and 50 each
            // for the halved QKVZ projection and prep. Without any optional set, kept position
            // or paged attention the card used 13,960 pages at 32 groups, up to 46 more where
            // the paired stages land elsewhere, and this and the parts below bill 14,011.
            (true, false) => (15310, 34),
            (true, true) => (15314, 34),
            // BF16 windows include the row-parallel prompt prep, the paired page fold and the
            // sum of the reply's heads, which FP8 counts in its 10 below, and the convolution of the
            // whole steps, which has a build of its own. 10 of these pages, and of each decode view above, are
            // for the boxes of every core in short steps, as measured at one page of positions.
            (false, false) => (16419, 35),
            (false, true) => (16425, 35),
        };
        if self.tall && !self.fp8 {
            commands += BF16_TILE.0;
            windows += BF16_TILE.1;
        }
        let [decode, prompt, pairs, one, two, three, paired] = self.optional();
        // Paired 512-row tiles, which FP8 weights have, add their own joint programs.
        let tall = if self.fp8 && super::layout::pair512() { TALL_PAGES } else { 0 };
        // Paired tiles with attention glue fold inside their sections.
        let extra = usize::from(self.fp8 && super::layout::pair512() && super::step::pages::tall_glue());
        // Their query work writes the page cursors with one more kernel.
        let extra = extra
            + usize::from(
                self.fp8 && super::layout::pair512() && super::step::pages::device_cursors(),
            );
        // Compact statistics add the split softmax and the 512-row fold;
        // the paired fold replaces its plain build.
        let extra = extra + 2 * usize::from(self.fp8 && super::step::pages::cstat());
        // Staged diagonal pages add the copy kernel; their fold replaces the
        // paired one and their softmax is the split one.
        let diagonal = self.fp8 && super::layout::pair512() && super::step::pages::diagonal_pages();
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
                + self.encoder_pages().command_pages
                + self.observatory,
            kernel_windows: windows
                + if self.fp8 {10}else{0}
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
                    + if self.steer { STEER_PAGES } else { 0 }
                    + self.encoder_pages().command_pages
                    + self.observatory,
                kernel_windows: KV8_WINDOWS[load]
                    + self.drafter
                    + if self.steer { STEER_WINDOWS } else { 0 }
                    + self.encoder_pages().kernel_windows,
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
        ] }.into_iter().map(|(g, n)| (Extra::Set(g), n)));
        self.select(required, first, &items, budget).map_err(|e| no_room(&e, groups, required, paged))
    }

    pub(super) fn choices(self) -> Result<Vec<Choice>> {
        self.choices_with_budget(u64::MAX)
    }

    // TODO(proof #1217): offer only complete sets. At a given budget,
    // take whole groups in priority order. A smaller group can use the gap
    // before a large one fits. The next budget where this decision can change
    // is the cheapest skipped group plus the prefix it saw. At that boundary
    // at least one more important group fits and the allocation grows strictly.
    fn choices_with_budget(self, budget: u64) -> Result<Vec<Choice>> {
        self.select(self.required(), Forms::NONE, &self.groups().map(|(g, n)| (Extra::Set(g), n)), budget)
    }

    // TODO(proof #1217): with lanes no program of a one-lane decode step is offered, and
    // the lanes' own are always in.
    // TODO(proof #1217): a text that the load and its lanes both launch is staged once, so of the
    // windows only the steering kernel's, which is in both bills, is taken off the sum.
    fn select(
        self,
        mut required: CommandFootprint,
        forms: Forms,
        items: &[(Extra, usize)],
        budget: u64,
    ) -> Result<Vec<Choice>> {
        if let Some(lanes) = self.lanes {
            let shared = if self.steer && lanes.steers { STEER_WINDOWS } else { 0 };
            required.command_pages += lanes.commands.command_pages;
            required.kernel_windows += lanes.commands.kernel_windows.checked_sub(shared).ok_or("lanes that steer without a code window")?;
        }
        let base = if self.wide > 0 { StockCommandPlan::new_wide(required, budget) } else { StockCommandPlan::new(required, budget) }?;
        let mut selections = Vec::new();
        let mut available = base.allocation_bytes();
        loop {
            let mut choice = Choice {
                coverage: Coverage::default(),
                forms,
                plan: base,
                billed: required.command_pages,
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
                    choice.billed += pages;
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
            wide: 0,
            drafter: 0,
            counted: None,
            steer: false,
            observatory: 0,
        })
    }

    /// The loads of a long context: [`profiles`], and BF16 weights without 512-row tiles.
    fn long_profiles() -> impl Iterator<Item = Profile> {
        profiles().chain(profiles().filter(|p| !p.fp8).map(|p| Profile { tall: false, ..p }))
    }
    fn load(fp8: bool, kv8: bool, tall: bool) -> Profile {
        Profile { fp8, kv8, tall, ..profiles().next().unwrap() }
    }

    /// A one-page context prepares every set in the 128 MiB arena.
    fn fitting(p: Profile) -> u16 {
        (1 << p.groups().len()) - 1
    }

    // The whole steps of a long load take what the largest set leaves of the command memory.
    #[test]
    fn a_long_load_is_offered_all_the_command_memory() -> Result<()> {
        for p in long_profiles() {
            let sets = p.for_context(16)?;
            for routed in [false, true] {
                let most = if routed { MAX_COMPACT_SHARED_BYTES } else { MAX_STOCK_SHARED_BYTES };
                let all = filled(sets.clone(), routed, 0)?;
                let [a, b] = [sets.last().unwrap(), all.last().unwrap()];
                assert_eq!((a.coverage.mask(), a.forms), (b.coverage.mask(), b.forms));
                if a.plan.shared_bytes() < most {
                    assert!(b.plan.shared_bytes() <= most && b.plan.shared_bytes() + 4096 > most, "{b:?}");
                    assert_eq!(all.len(), sets.len() + 1);
                }
                assert!(all.windows(2).all(|w| w[0].plan.shared_bytes() < w[1].plan.shared_bytes()));
            }
        }
        assert!(filled(vec![], false, 0).is_err());
        Ok(())
    }

    // Beside whole steps a load has no views of 1,024 to 3,072 positions, and gives up the others
    // from the largest prompt views on while the steps lack room.
    #[test]
    fn short_views_make_room_for_whole_steps() -> Result<()> {
        use Group::*;
        for p in long_profiles() {
            for groups in [4, 8, 16] {
                let full = *filled(p.for_context(groups)?, false, 0)?.last().unwrap();
                assert!(full.billed <= full.plan.footprint().command_pages);
                let mut before = full.beside_steps(p, groups, 0);
                assert!([Decode1K, Decode2K, Decode3K].iter().all(|g| !before.coverage.has(*g)));
                assert_eq!(before.coverage.mask() | full.coverage.mask() & 0x38, full.coverage.mask());
                for wanted in (0..40_000).step_by(500) {
                    let now = full.beside_steps(p, groups, wanted);
                    assert_eq!((now.forms, now.plan.shared_bytes(), now.billed), (full.forms, full.plan.shared_bytes(), full.billed));
                    assert_eq!(now.coverage.mask() | before.coverage.mask(), before.coverage.mask());
                    assert!(now.coverage.has(Decode) || !now.coverage.has(Prompt) , "{now:?}");
                    before = now;
                }
                assert_eq!(before.coverage.mask(), 0);
            }
        }
        Ok(())
    }

    // A load of several lanes holds their programs in place of the decode steps of one lane, and
    // gives up optional programs of its own, or fails, before it leaves out any of theirs.
    #[test]
    fn lanes_replace_the_decode_steps_of_one_lane() -> Result<()> {
        let bare = Profile { prefix: false, ..load(false, false, true) };
        let of = |pages| Profile { lanes: Some(LaneBill { commands: CommandFootprint { command_pages: pages, kernel_windows: 14 }, steers: false }), ..bare }.for_context(4);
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
    // TODO(proof #1217): the bill of a load without any optional set is never below the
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
                (false, prefix, _) if p.tall => (30569 - if prefix { 0 } else { PREFIX_PAGES[1] }, 0x1f),
                (true, false, false) => (31884, 0x43),
                (true, true, false) => (31888, 0x0b),
                (true, false, true) => (31872, 0x43),
                (true, true, true) => (31862, 0x0b),
                (false, prefix, _) => (31127 - if prefix { 0 } else { PREFIX_PAGES[1] }, 0x5f),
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
                let bill = super::super::step::Bill { required: 9000, groups: [100; 7], windows: 13, paged: [100; 5], routed: false };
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
            // What a load with a drafter and every set is billed, summed over its groups, without the 104 of the prefix copies.
            let taken = if p.fp8 { 23309 - 104 } else { 21682 - 104 };
            let max = p.choices()?.pop().unwrap().plan.footprint();
            let billed = max.command_pages - if p.prefix { PREFIX_PAGES[0] } else { 0 };
            assert!((taken..taken + 64).contains(&billed), "{p:?}: {billed} for {taken}");
            assert_eq!(max.kernel_windows, if p.fp8 { 33 } else { 30 });
        }
        Ok(())
    }

    #[test]
    fn observatory_gather_pages_are_billed_in_every_plan() -> Result<()> {
        let obs = 128;
        for p in profiles() {
            let with = Profile { observatory: obs, ..p };
            assert_eq!(with.required().command_pages, p.required().command_pages + obs);
            assert_eq!(with.required().kernel_windows, p.required().kernel_windows);
            // Counted (routed/non-measured) models bill observatory pages too.
            let bill = super::super::step::Bill { required: 9000, groups: [100; 7], windows: 13, paged: [100; 5], routed: true };
            let counted = |q: Profile| Profile { counted: Some((bill, 0)), ..q }.required();
            assert_eq!(counted(with).command_pages, counted(p).command_pages + obs);
            // Long context (BF16, FP8, and FP8 K/V) stays valid and drops optional views rather than overflowing.
            for kv8 in [false, true] {
                let base = Profile { kv8, ..p };
                let billed = Profile { observatory: obs, ..base };
                let a = *base.for_context(16)?.last().unwrap();
                let b = *billed.for_context(16)?.last().unwrap();
                assert!(b.plan.allocation_bytes() <= 128 << 20);
                assert!(b.coverage.mask().count_ones() <= a.coverage.mask().count_ones());
            }
        }
        // Oversized observatory demand is refused upfront with command-page numbers.
        let err = Profile { observatory: 32_768, ..load(true, false, true) }.for_context(16).unwrap_err().to_string();
        assert!(err.contains("command pages"), "{err}");
        Ok(())
    }

    /// What steering adds to a load, by whether its pages were counted, on one page of positions and
    /// on a long context, over every form of the weights, the K/V, the tiles, images and kept prompts.
    #[test]
    fn steering_is_billed_once_in_every_uncounted_plan() -> Result<()> {
        let (pages, windows) = (STEER_PAGES, STEER_WINDOWS);
        // The first set has the required programs and the first forms alone.
        let first = |p: Profile, groups| -> Result<CommandFootprint> { Ok(p.for_context(groups)?[0].plan.footprint()) };
        let added = |p: Profile, groups| -> Result<(usize, usize)> {
            let [off, on] = [first(p, groups)?, first(Profile { steer: true, ..p }, groups)?];
            Ok((on.command_pages - off.command_pages, on.kernel_windows - off.kernel_windows))
        };
        for p in long_profiles() {
            assert_eq!(added(p, 0)?, (pages, windows), "{p:?}");
            for kv8 in [false, true] {
                for drafter in [0, DFLASH2_WINDOWS] {
                    let p = Profile { kv8, drafter, ..p };
                    for groups in [2, 16, 32] {
                        assert_eq!(added(p, groups)?, (pages, windows), "{groups} groups, {p:?}");
                        let sets = Profile { steer: true, ..p }.for_context(groups)?;
                        assert!(sets.iter().all(|c| c.plan.shared_bytes() <= MAX_STOCK_SHARED_BYTES));
                    }
                }
            }
            // The count of another model has the steering programs in it already.
            let bill = super::super::step::Bill { required: 9000, groups: [100; 7], windows: 13, paged: [100; 5], routed: false };
            let counted = Profile { counted: Some((bill, 0)), ..p };
            assert_eq!([added(counted, 0)?, added(counted, 16)?], [(0, 0); 2]);
        }
        // Over FP8 K/V the last window of the bill is the steering kernel's: a load that prepares it is
        // refused without steering in its bill, and taken with it.
        for (fp8, tall) in [(false, false), (false, true), (true, true)] {
            let p = load(fp8, true, tall);
            let [off, on] = [false, true].map(|steer| Profile { steer, ..p }.for_context(16));
            let (off, on) = (off?[0], on?[0]);
            let full = off.plan.footprint();
            let steered = CommandFootprint { command_pages: full.command_pages + pages, kernel_windows: full.kernel_windows + windows };
            assert!(off.verify(full).is_ok() && off.verify(steered).is_err());
            assert!(on.verify(steered).is_ok());
            assert!(on.verify(CommandFootprint { kernel_windows: steered.kernel_windows + 1, ..steered }).is_err());
        }
        Ok(())
    }

    /// The window of the steering kernel is taken off a sum that has it twice, and off no other. The
    /// pages of the lanes' launches and of the load's own are all there.
    #[test]
    fn lanes_share_the_window_of_the_steering_kernel_alone() -> Result<()> {
        let own = CommandFootprint { command_pages: 2000, kernel_windows: 14 };
        for p in long_profiles().flat_map(|p| [p, Profile { kv8: true, ..p }]) {
            let of = |steer, steers| -> Result<CommandFootprint> {
                let alone = Profile { steer, ..p }.for_context(4)?[0].plan.footprint();
                let with = Profile { steer, lanes: Some(LaneBill { commands: own, steers }), ..p }.for_context(4)?[0].plan.footprint();
                Ok(CommandFootprint { command_pages: with.command_pages - alone.command_pages, kernel_windows: with.kernel_windows - alone.kernel_windows })
            };
            for (steer, steers) in [(false, false), (false, true), (true, false)] {
                assert_eq!(of(steer, steers)?, own, "{steer} {steers} {p:?}");
            }
            assert_eq!(of(true, true)?, CommandFootprint { kernel_windows: own.kernel_windows - STEER_WINDOWS, ..own }, "{p:?}");
        }
        Ok(())
    }

    #[test]
    fn prefix_pages_are_billed_exactly_once() -> Result<()> {
        for p in profiles().filter(|v| v.prefix) {
            let uncached = Profile { prefix: false, ..p };
            let a = p.choices()?;
            let b = uncached.choices()?;
            assert_eq!(a.len(), b.len());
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
        for raw in 0..1u16 << 7 {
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

    #[test]
    fn kv8_long_choices_bill_steering_pages_and_window() -> Result<()> {
        for p in long_profiles() {
            for kv8 in [false, true] {
                let plain = Profile { kv8, steer: false, ..p }.for_context(16)?;
                let steered = Profile { kv8, steer: true, ..p }.for_context(16)?;
                let a = plain.first().unwrap().plan.footprint();
                let b = steered.first().unwrap().plan.footprint();
                assert_eq!(
                    b.command_pages,
                    a.command_pages + STEER_PAGES,
                    "kv8={kv8} fp8={} tall={}",
                    p.fp8,
                    p.tall
                );
                assert_eq!(
                    b.kernel_windows,
                    a.kernel_windows + STEER_WINDOWS,
                    "kv8={kv8} fp8={} tall={}",
                    p.fp8,
                    p.tall
                );
            }
        }
        Ok(())
    }
}
