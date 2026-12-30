//! Lanes that read their prompts with the one-lane prompt programs of their family.
//!
//! A prepared program names fixed addresses, so a family has one set of prompt programs, on one
//! lane's caches: the staging. A lane's prompt is read there tile by tile and copied into the
//! lane's own caches when it is complete. When another lane's tile comes first, the rows read so
//! far move out and that lane's move in ([`LaneStage`]). [`LaneLoop`] gives the card to one prompt
//! tile or one step of the decoding lanes at a time, as the shared slice schedule says.
//!
//! A family supplies its programs through [`LaneEngine`], and what the staging holds as pairs of
//! spans: the caches in chunks of rows, and any state beside them (sliding-window rings, a
//! recurrence), which moves whole.
use crate::{
    core::lanes::LaneTable,
    engine::{
        direct_batch_pick::{pick_alone, HostRows, Lane, Picks, Stopped, NOT_FINITE, NO_PICK},
        direct_batch_worker::{BatchLaneAdmit, BatchLaneStepResult},
        direct_close::{located, reading, Failed},
        direct_files::{Fetch, Files},
        direct_hbm::{is_no_room, no_room},
        direct_host::{Copies, HostSide},
        direct_prefix::{self, position_at, stop_row},
        direct_refusal::preparation_failed,
        insight::direct::lanes::{LaneEvent, Stepped},
        lane_reuse::{Kept, LaneReuse, Shelves},
        lane_slices::{micros_since, Slice, SliceDriver, SlicedLanes, Turn},
        qwen3::{host_tier::Share, park_tier::ParkReport, prefix_cache::{ImageId, PrefixStats, Reuse}, KV_CHUNK},
        EngineConfig, GenParams,
    },
    live_profile::{part, Phase},
};
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag},
    tpc::Element,
};
use std::time::{Duration, Instant};

mod fairness;
mod retention;
#[cfg(test)]
pub(crate) use retention::mark as retention_mark;
mod scheduling;
mod staging;
mod teardown;
#[cfg(test)]
mod tests;
pub(crate) use self::fairness::*;
pub(super) use super::direct_owner::LaneProgress;
pub(super) use self::{scheduling::*, staging::*, teardown::*};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub(super) type ServerLane = Lane<u32>;

/// Why no model of `vocab` tokens reads `prompt`: a token that names no row of its embedding.
// TODO(rusty-bends-overhaul): a prompt that reaches the card names only rows of the embedding.
pub(super) fn outside(prompt: &[i32], vocab: usize) -> Option<String> {
    let id = prompt.iter().find(|&&t| usize::try_from(t).map_or(true, |t| t >= vocab))?;
    Some(format!("token {id} is outside the vocabulary of {vocab} tokens"))
}

/// The command pool's state, for a refusal at load: a set of lanes whose programs do not fit
/// beside one another says how far it got.
pub(super) fn pool_note(session: &DagSession) -> String {
    let fp = session.command_footprint();
    format!(
        " (command pages: {} in use, {} free of {}; {} kernel windows)",
        fp.command_pages,
        session.free_command_pages(),
        session.total_command_pages(),
        fp.kernel_windows,
    )
}

/// `cfg` for several lanes. Beside the context asked for come one kept prompt position a lane, if any
/// are `asked` for, then the widest prompt tiles (`may`: this model has them), then the other kept
/// positions: without one a follow-up reads its whole chat again. A context the card has no room for
/// is refused with the largest one that fits. `card`: the HBM a load may plan.
// TODO(rusty-bends-overhaul): a context is refused only if its plan without optional programs and
// kept positions does not fit, and the one named instead fits. A plan that fails at every context for
// one reason that is not the card's memory is refused with that reason alone.
pub(super) fn lanes_config(
    cfg: &EngineConfig,
    card: u64,
    asked: u64,
    may: bool,
    plan: impl Fn(&EngineConfig) -> std::result::Result<u64, String>,
) -> std::result::Result<EngineConfig, String> {
    super::direct_files::check_lanes(cfg)?;
    let with = |max_ctx: u64, tall: bool, prefix_slots: u64| EngineConfig {
        max_ctx,
        direct_tall: Some(tall),
        prefix_slots,
        park: None,
        park_told: None,
        prompt_store: None,
        ..cfg.clone()
    };
    let fits = |max_ctx, tall, kept| plan(&with(max_ctx, tall, kept)).is_ok_and(|n| n <= card);
    let some = [true, false].into_iter().flat_map(|tall| (1..=asked).rev().map(move |kept| (tall, kept)));
    for (n, (tall, kept)) in some.chain([(true, 0), (false, 0)]).filter(|c| may || !c.0).enumerate() {
        // (planning takes a while: where the least does not fit, nothing between does)
        if n == 1 && !fits(cfg.max_ctx, false, 0) {
            break;
        }
        if fits(cfg.max_ctx, tall, kept) {
            if kept < asked {
                direct_prefix::note(format!(
                    "[gaudium] Direct lanes prefix cache: {kept} of {asked} kept prompt positions a lane fit beside {} lanes of {} positions{}",
                    cfg.lanes, cfg.max_ctx, if kept == 0 { ", so every request reads its whole prompt" } else { "" },
                ));
            }
            let kept = EngineConfig { park: cfg.park, park_told: cfg.park_told, prompt_store: cfg.prompt_store.clone(), ..with(cfg.max_ctx, tall, kept) };
            return Ok(with_shelves(kept, card, plan));
        }
    }
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let (sized, why) = match plan(&with(cfg.max_ctx, false, 0)) {
        Ok(n) => (true, format!("they need {:.2} GiB of HBM and a load may take {:.2}", gib(n), gib(card))),
        // (a wrong option, which no smaller load would cure)
        Err(e) if !is_no_room(&e) && plan(&with(KV_CHUNK, false, 0)).is_err_and(|least| least == e) => return Err(e),
        Err(e) => (false, e),
    };
    let (mut low, mut high) = (0, cfg.max_ctx / KV_CHUNK);
    while high - low > 1 {
        let mid = (low + high) / 2;
        if fits(mid * KV_CHUNK, false, 0) { low = mid } else { high = mid }
    }
    let least = if low == 0 {
        // TODO(rusty-bends-overhaul): the smallest context is one that does not fit, and what is missing is
        // what its plan takes beyond the card.
        let missing = match plan(&with(KV_CHUNK, false, 0)) {
            Ok(n) => format!("they need {:.2} GiB, {:.2} more than a load may take", gib(n), gib(n.saturating_sub(card))),
            Err(e) => e,
        };
        format!("no context fits that many lanes: at the smallest, {KV_CHUNK} positions, {missing}")
    } else {
        let ctx = low * KV_CHUNK;
        format!("the largest context that fits is {ctx} positions a lane ({} in total)", ctx * cfg.lanes)
    };
    let refusal = format!("{} lanes of {} positions do not fit: {why}; {least}", cfg.lanes, cfg.max_ctx);
    // (lanes that fit with a smaller context have no wrong option)
    Err(if sized || low > 0 { no_room(refusal) } else { refusal })
}

/// 0: several lanes keep prompts in the lanes alone ([`stores`]).
pub(crate) const STORES: &str = "GAUDIUM_LANE_STORES";

/// Whether a load of `lanes` keeps prompts on shelves (`--prefix-park-gb`), in host memory
/// (`--cache-ram`) and on disk (`--prompt-store`) too. [`STORES`] turns it off for several lanes.
// TODO(rusty-bends-overhaul): several lanes told so hold no prompt outside their own rows.
pub(crate) fn stores(lanes: u64) -> bool {
    lanes <= 1 || stores_told(std::env::var(STORES).ok().as_deref())
}

fn stores_told(value: Option<&str>) -> bool {
    value.is_none_or(|v| v.trim() != "0")
}

/// Most shelves of a load.
const MAX_SHELVES: u64 = 64;

/// `cfg`, which `plan` fits, with the shelves for parked prompts it asks for (`--prefix-park-gb`): as
/// many as that size holds and `card` has left. It is told their count and rows as a worker is, which
/// has settled the same tiles and positions as its parent without them and keeps what it was told.
// TODO(rusty-bends-overhaul): the plan with the shelves takes no more than `card`, they take no more
// than was asked, and a load that fits without them is never refused with them.
fn with_shelves(cfg: EngineConfig, card: u64, plan: impl Fn(&EngineConfig) -> std::result::Result<u64, String>) -> EngineConfig {
    if cfg.park_told.is_some() {
        return EngineConfig { park: None, ..cfg };
    }
    let bare = EngineConfig { park: None, ..cfg };
    let Some(ask) = cfg.park else { return bare };
    let told = |n: u64| EngineConfig { park_told: Some((n, ask.rows)), ..bare.clone() };
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let off = |why: String| direct_prefix::note(format!("[gaudium] Direct lanes prefix park: off: {why}"));
    if !stores(bare.lanes) {
        off(format!("{STORES}=0 keeps the prompts of several lanes in the lanes alone"));
        return bare;
    }
    if bare.prefix_slots == 0 {
        off("it parks the positions prompt reuse keeps, and this load keeps none".into());
        return bare;
    }
    let base = plan(&bare).unwrap_or(card);
    let one = match plan(&told(1)) {
        Ok(n) if n > base => n - base,
        Ok(_) => {
            off("the lanes of this model have no places for parked prompts yet".into());
            return bare;
        }
        Err(e) => {
            off(e);
            return bare;
        }
    };
    let most = (ask.bytes / one).min(MAX_SHELVES);
    let mut n = most.min(card.saturating_sub(base) / one);
    while n > 0 && !plan(&told(n)).is_ok_and(|all| all <= card && all - base <= ask.bytes) {
        n -= 1;
    }
    if n == 0 {
        off(format!("a place for {} rows takes {:.2} GiB, {:.2} are asked for and {:.2} are left", ask.rows, gib(one), gib(ask.bytes), gib(card.saturating_sub(base))));
        return bare;
    }
    direct_prefix::note(format!("[gaudium] Direct lanes prefix park: {n} of {most} places for {} rows beside the lanes, {:.2} GiB each", ask.rows, gib(one)));
    told(n)
}

/// What a load of several lanes keeps of its prompts, as its HBM plan and its layout take it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LaneKeep {
    /// Positions of each lane.
    pub slots: u64,
    /// Shelves beside the lanes, each with one position.
    pub shelves: u64,
    /// The rows of a shelf.
    pub rows: u64,
}

impl LaneKeep {
    /// What `cfg` is told to keep. A shelf has whole chunks of `chunk` rows, or the whole context.
    // TODO(rusty-bends-overhaul): a chunk of a shelf is a whole chunk of a lane's cache.
    pub(crate) fn of(cfg: &EngineConfig, chunk: u64) -> Self {
        let (shelves, rows) = cfg.park_told.unwrap_or_default();
        let rows = rows.next_multiple_of(chunk).min(cfg.max_ctx);
        let bare = Self { slots: cfg.prefix_slots, ..Self::default() };
        if shelves == 0 || rows == 0 || bare.slots == 0 { bare } else { Self { shelves, rows, ..bare } }
    }

    /// The places of kept positions: every lane's, then one of each shelf.
    pub(crate) fn places(&self, lanes: u64) -> u64 {
        lanes * self.slots + self.shelves
    }
}

/// A lane that is to take a verify step behind its `pos` rows: its last token, and how many more of
/// the step's tokens it uses at most.
#[derive(Clone, Copy)]
pub(super) struct Ask<'a> {
    pub lane: usize,
    pub last: i32,
    pub pos: usize,
    pub left: usize,
    pub params: &'a GenParams,
    previews: &'a Previews<'a>,
}

impl Ask<'_> {
    /// Shows the request what its lane verifies, if it asked (`input`: the last token, then the drafts).
    /// An engine that has the drafts before it launches the step says so then. For one whose card drafts
    /// and verifies in one go the loop does, ahead of the tokens. Only the first word on a step counts.
    // TODO(rusty-bends-overhaul): a request is shown the drafts of a step once, and none if it did not ask.
    pub fn preview(&self, input: &[i32]) -> Result<()> {
        let (told, lane) = (self.previews.told.get(), 1u64 << self.lane);
        if self.params.ghost.is_none() || told & lane != 0 {
            return Ok(());
        }
        self.previews.told.set(told | lane);
        match input.get(1..).map(|drafts| self.params.draft_tokens.keep(drafts)) {
            None | Some([]) => Ok(()),
            Some(drafts) => (self.previews.show.borrow_mut())(self.lane, drafts).map_err(|e| format!("lane {} previews: {e}", self.lane).into()),
        }
    }
}

/// Where the drafts of a step go, and the lanes that had their word.
struct Previews<'a> {
    show: std::cell::RefCell<&'a mut dyn FnMut(usize, &[i32]) -> std::io::Result<()>>,
    told: std::cell::Cell<u64>,
}

impl<'a> Previews<'a> {
    fn to(show: &'a mut dyn FnMut(usize, &[i32]) -> std::io::Result<()>) -> Self {
        Self { show: show.into(), told: 0.into() }
    }
}

/// A verify step of one lane.
pub(super) struct Verified {
    /// What it read: the last token, then the drafts.
    pub input: Vec<i32>,
    /// The card's greedy token behind each row.
    pub greedy: Vec<i32>,
}

impl Verified {
    /// Leaves out what is behind the drafts that a request takes. The rows lie on the card as they were
    /// read, and the lane goes on behind the last one whose token it takes, as behind a wrong draft.
    // TODO(rusty-bends-overhaul): one row more than drafts is left, and no more drafts than were named.
    fn limit(&mut self, wish: super::shared::spec::DraftTokens) {
        let rows = wish.most().saturating_add(1);
        self.input.truncate(rows);
        self.greedy.truncate(rows);
    }
}

/// What the lane loop asks of a batched engine: a family's card engine, or a host model in tests.
pub(super) trait LaneEngine {
    fn lanes(&self) -> usize;
    fn max_ctx(&self) -> usize;
    fn eos_ids(&self) -> &[u32];
    /// The method a reply names.
    fn method(&self) -> &'static str;
    /// The one a reply to this request names.
    fn method_of(&self, _params: &GenParams) -> &'static str {
        self.method()
    }
    /// Whether every decoding lane takes verify steps of its own ([`Self::verify`]) instead of a row
    /// of a step they share ([`Self::step_parked`]). Where the tiles leave a prompt's last row, a shared step
    /// reads it.
    fn drafts(&self) -> bool {
        false
    }
    /// Whether the lanes that decode now, each at its position, take their next steps that way: an
    /// engine that can do several, with drafts or without, takes the fastest way ([`LanePace`]).
    fn apart(&mut self, _at: &[(usize, usize)]) -> bool {
        self.drafts()
    }
    /// A verify step of the first lanes of `asks`, at least one: of each its last token, then the
    /// drafts it has. The result has the lanes of the step. A lane that asks for nothing may write
    /// its rows from `parked` of it on, or from ones its engine puts back.
    fn verify(&mut self, _asks: &[Ask<'_>], _parked: &[u32]) -> Result<Vec<Verified>> {
        Err("this engine drafts nothing".into())
    }
    /// The logits behind row `row` of lane `lane` in the last verify step.
    fn verified_row(&mut self, _lane: usize, _row: usize) -> Result<Vec<u8>> {
        Err("this engine drafts nothing".into())
    }
    /// The list of the best scores of that row ([`direct_row_list`]), from which most draws take their token
    /// without the row. `None`: the card makes none in such a step.
    fn verified_list(&mut self, _lane: usize, _row: usize) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    /// Lane `lane` keeps the first `picked.len()` rows of its last verify step, whose picks these are,
    /// and goes on: at most `left` more tokens.
    fn verify_done(&mut self, _lane: usize, _picked: &[i32], _left: usize, _params: &GenParams) -> Result<()> {
        Err("this engine drafts nothing".into())
    }
    /// Every lane of the last verify step is done: those that go on may draft together.
    fn round_done(&mut self) -> Result<()> {
        Ok(())
    }
    /// Tokens of a logits row as it is stored, and those of them that are the vocabulary.
    fn vocab(&self) -> [usize; 2];
    /// The sampler's draw position for the token that follows row `row`.
    fn draw_at(&self, row: usize) -> usize {
        row
    }
    /// Rows of the widest prompt tile; `None`: the steps read the prompts, one row each.
    fn tile_rows(&self) -> Option<usize>;
    /// Rows of a prompt of `len` tokens that the tiles read; the steps read the others. An engine
    /// whose tiles read them all leaves the logits of the last one in the lane's row
    /// ([`Self::prompt_done`]).
    fn tiled_rows(&self, len: usize) -> usize;
    /// Lane `lane` takes a request (before any of its rows is read), or refuses it ([`Refused`]).
    fn lane_starts(&mut self, _lane: usize, _request: &mut ServerLane) -> Result<()> {
        Ok(())
    }
    /// Does one piece of what lane `lane`'s prompt needs before a tile reads it from row `from` on:
    /// an image or a clip it holds is encoded. Returns whether there was one, so that the other
    /// lanes have their turn between two. One that is encoded beside the card is only begun, and the
    /// lane waits for it ([`Self::waits`]). It may write over what the last step or tile left: the loop
    /// has read all it takes from it ([`Self::lanes_stepped`]).
    fn prepare_rows(&mut self, _lane: usize, _from: usize) -> Result<bool> {
        Ok(false)
    }
    /// Whether lane `lane` waits for work beside the card, behind at most `up_to` more.
    fn waits(&mut self, _lane: usize, _up_to: Duration) -> bool {
        false
    }
    /// Reads the next tile of a prompt from row `base` on; `prompt` ends with its last tiled row.
    /// Returns the rows read by now. `keep`: the next row whose state is to be kept, which a tile
    /// that ends past it loses.
    fn prompt_tile(&mut self, lane: usize, prompt: &[u32], base: usize, stride: Stride, keep: Option<usize>) -> Result<usize>;
    /// The tiles have read lane `lane`'s rows `0..rows`.
    fn prompt_done(&mut self, lane: usize, rows: usize) -> Result<()>;
    /// Lane `lane`'s prompt is given up, and nothing of it kept.
    fn prompt_dropped(&mut self, lane: usize);
    /// What the lanes keep between requests; one that keeps nothing is asked none of the following.
    fn kept(&self) -> Option<Kept> {
        None
    }
    /// What the rows of lane `lane`'s request hold besides its tokens.
    fn marks(&self, _lane: usize) -> Vec<ImageId> {
        Vec::new()
    }
    /// The images of lane `lane`'s request that no tile ends inside, each its first row and its rows: a
    /// tile holds one whole, so a kept position inside one has the state in front of it ([`stop_row`]).
    fn uncut(&self, _lane: usize) -> &[(usize, usize)] {
        &[]
    }
    /// The next tile of lane `lane`'s prompt starts at row `rows`: the ones before are in lane
    /// `from`'s caches, and the state behind them in `slot`.
    fn resume(&mut self, _lane: usize, _from: usize, _rows: usize, _slot: usize) -> Result<()> {
        Err("this engine keeps no rows between requests".into())
    }
    /// The places beside the lanes that parked prompts go to. A place has a lane's copies
    /// ([`LaneStage`]), behind the lanes', and no part in any step.
    fn shelves(&self) -> Shelves {
        Shelves::default()
    }
    /// Copies the first `rows` rows of lane `lane`'s caches to those of the place `shelf`, and the
    /// state between the slots `state` ([`LaneStage::park`]).
    fn park(&mut self, _lane: usize, _shelf: usize, _rows: usize, _state: Option<[usize; 2]>) -> Result<()> {
        Err("this engine has no place for parked prompts".into())
    }
    /// Whether the state behind the rows read of lane `lane`'s prompt is one every prompt that
    /// starts like it reaches there.
    fn state_is_whole(&self, _lane: usize) -> bool {
        true
    }
    /// Keeps the state behind the rows read last in `slot`.
    fn keep(&mut self, _slot: usize) -> Result<()> {
        Err("this engine keeps no state between requests".into())
    }
    /// Runs `work` with the copies between the lanes' caches and kept states and host memory: of a
    /// loop with host memory behind its lanes ([`LaneLoop::with_host`]).
    fn copies(&mut self, _work: Copies) -> Result<()> {
        Err("this engine copies nothing to host memory".into())
    }
    /// Lane `lane`'s prompt was cancelled: the rows read so far go to its own caches. Whether the
    /// state behind them can still be kept ([`Self::keep`]).
    fn prompt_stopped(&mut self, lane: usize) -> Result<bool> {
        self.prompt_dropped(lane);
        Ok(false)
    }
    /// One batched step: lane `b` reads `tok_ids[b]` at row `cursors[b]` (`-1`: the lane writes
    /// its row at `parked[b]`, or at one its engine puts back, and its output is ignored).
    fn step_parked(&mut self, tok_ids: &[u32], cursors: &[i32], parked: &[u32], need_logits: bool) -> Result<()>;
    /// The largest token of each lane's row of the last step or prompt.
    fn argmax_batch(&mut self) -> Result<Vec<u32>> {
        Err("this engine names no largest tokens".into())
    }
    /// Whether [`Self::argmax_batch`] has the largest tokens; else they come from the lists.
    fn names_largest(&self) -> bool {
        true
    }
    /// The lists of the best scores of those rows, one a lane ([`direct_row_list`]), for the draws and the
    /// parent's picks, and for the largest tokens where the card does not name them. `None`: the card makes none.
    fn row_lists(&mut self) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn logit_rows(&mut self) -> Result<Vec<u8>>;
    /// What happens to the lanes, for an engine whose requests may ask for readouts of their steps
    /// ([`LaneEvent`]). Nothing here can fail a request.
    fn tell(&mut self, _event: LaneEvent<'_>) {}
    /// Lane `lane` is done with its request: nothing reads its rows any more.
    fn lane_ended(&mut self, lane: usize) {
        self.tell(LaneEvent::Ends { lane });
        let (views, live) = self.progress();
        views.retire(live, lane);
        self.lane_retired(lane);
    }
    /// Borrow only for the report. The engine keeps its reporter and the state of the step.
    fn progress(&mut self) -> LaneProgress<'_>;
    fn lane_admitted(&mut self, lane: usize, prompt_len: usize) {
        let (views, live) = self.progress();
        views.admit(live, lane, prompt_len);
    }
    fn lane_drafted(&mut self, drafts: usize) {
        self.progress().0.drafted(drafts);
    }
    fn lane_advanced(&mut self, lane: usize, pos: usize, elapsed: Duration) {
        let (views, live) = self.progress();
        views.advanced(live, lane, pos, elapsed);
    }
    /// The time a prompt tile took, which was `measured` (a card of a test has its own clock).
    fn tile_time(&self, measured: Duration) -> Duration {
        measured
    }
    /// Release model state after the readers and the live view have let go of this lane.
    fn lane_retired(&mut self, lane: usize);
    /// Device or state error recorded by a non-fallible hook (e.g. a failed steering dose reset
    /// in `lane_retired`). Checked immediately after retirement before any other lane submits
    /// device work.
    fn lane_fault(&self) -> Result<()> {
        Ok(())
    }
    /// If `lane` is running a Phase-1 unsteered `Mode::Auto` probe, returns `Some(verdict_row)`
    /// (the prompt row whose unsteered residual decides whether steering arms). Default: `None`.
    fn auto_probe_row(&self, _lane: usize) -> Option<usize> {
        None
    }
    /// Evaluates the `Mode::Auto` prompt-boundary verdict on `lane` after either a prompt tile
    /// (`from_tile = Some((base, end))`) or a single-row decode step (`from_tile = None`) computed
    /// `verdict_row` unsteered. Returns `Ok(Some(verdict))` when a probe was evaluated; when
    /// `verdict.armed && verdict.dose != 0.0`, the engine has switched `lane` to its armed dose and
    /// `fixed_dose_mark`, and the caller drops the probe state and restarts `lane` from row 0.
    fn resolve_auto_verdict(
        &mut self,
        _lane: usize,
        _from_tile: Option<(usize, usize)>,
    ) -> Result<Option<crate::engine::direct_steer::AutoVerdict>> {
        Ok(None)
    }
    /// The call is at its end: nothing the last step or tile left on the card is read any more.
    fn lanes_stepped(&mut self) {
        self.release_step();
        let (views, live) = self.progress();
        views.completed(live);
    }
    /// Before publishing a successful step, release only workspace the drafter no longer needs.
    fn release_step(&mut self) {}
    fn lanes_cleared(&mut self);
    /// The lanes that since the last call got a row whose scores are not finite, in a step or a prompt tile
    /// and whoever asked for the row.
    fn spoiled(&mut self) -> Vec<usize> {
        Vec::new()
    }
    /// Whether the scores of row `row` of lane `lane` are not finite in what the lanes ran last: a verify
    /// step, or (row 0) a step or prompt tile that gave the lane one row. An engine that does not look says no.
    fn unread(&self, _lane: usize, _row: usize) -> bool {
        false
    }
    /// Whether it clears what holds a value that is not finite before another request can read it
    /// ([`Self::spoiled`], [`Self::clear_lane`]). Behind such scores any other engine closes, and the next
    /// request loads the model again ([`Failed::not_finite`]).
    fn clears(&self) -> bool {
        false
    }
    /// Clears what lane `lane`, which has no request that began, holds on the card.
    fn clear_lane(&mut self, _lane: usize) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone)]
pub struct BatchPrompt {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub max_new: usize,
}

pub struct BatchResult {
    pub id: String,
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    pub stopped_by_eos: bool,
}

pub struct BatchStats {
    pub completed: usize,
    pub total_prompt_tokens: u64,
    pub total_gen_tokens: u64,
    /// Batched decode steps.
    pub steps: u64,
    /// Prompt tiles read between them (a paged engine).
    pub prompt_tiles: u64,
    pub wall_ms: f64,
}

/// Runs `prompts` on the lanes of `engine`, each lane taking the next one as it becomes free.
pub(super) fn run_with_params<E: LaneEngine>(
    engine: &mut E,
    prompts: Vec<BatchPrompt>,
    params: &GenParams,
    mut on_done: impl FnMut(&BatchResult) -> Result<()>,
) -> Result<BatchStats> {
    let b = engine.lanes();
    let max_ctx = engine.max_ctx();
    let mut lanes = LaneLoop::new(engine);
    let mut queue = prompts
        .into_iter()
        .enumerate()
        .filter(|(_, p)| !p.prompt_ids.is_empty() && p.prompt_ids.len() < max_ctx);
    // (the ID and prompt of the request each lane holds)
    let mut held: Vec<Option<(String, Vec<u32>)>> = (0..b).map(|_| None).collect();
    let mut completed = 0usize;
    let mut total_prompt_tokens = 0u64;
    let mut total_gen_tokens = 0u64;
    let t0 = Instant::now();

    loop {
        if crate::signals::term_requested() {
            lanes.clear(engine);
            return Err("stop requested during Direct batch".into());
        }
        let mut admits = Vec::new();
        for (lane, h) in held.iter_mut().enumerate() {
            if h.is_none() {
                if let Some((req_idx, prompt)) = queue.next() {
                    admits.push(BatchLaneAdmit {
                        lane,
                        prompt: prompt.prompt_ids.iter().map(|&t| t as i32).collect(),
                        // JSONL streams follow input order even when a lane is reused.
                        params: GenParams {
                            seed: params.seed ^ ((req_idx as u64) << 16),
                            max_new: prompt.max_new as u64,
                            ..params.clone()
                        },
                    });
                    *h = Some((prompt.id, prompt.prompt_ids));
                }
            }
        }
        if held.iter().all(Option::is_none) {
            break;
        }
        let step = lanes.step(engine, admits, &[], Default::default())?;
        for (lane, report) in step.dones {
            let (id, prompt_ids) = held[lane].take().ok_or("a finished lane held no request")?;
            total_prompt_tokens += prompt_ids.len() as u64;
            total_gen_tokens += report.generated_tokens.len() as u64;
            completed += 1;
            on_done(&BatchResult {
                id,
                prompt_ids,
                generated_ids: report.generated_tokens.iter().map(|&t| t as u32).collect(),
                stopped_by_eos: report.stopped_by_eos,
            })?;
        }
    }

    Ok(BatchStats {
        completed,
        total_prompt_tokens,
        total_gen_tokens,
        steps: lanes.steps,
        prompt_tiles: lanes.tiles_read,
        wall_ms: t0.elapsed().as_secs_f64() * 1e3,
    })
}
