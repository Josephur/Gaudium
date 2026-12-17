//! A single target owner. No launch can cross a synchronous section
//! boundary, and a refusal stops the run before launching more work.
use super::{
    commands::{self, Attention, Group},
    graphs,
    image::{self, Images},
    layout::Layout,
    nic,
    step::{self, stagger, Compiled},
    stream::Weights,
    Result,
};
use super::{Event, Load, Prepared, Request};
use crate::engine::insight::direct::{
    observer::{Observer, Reports},
    VerifiedArcs,
};
use crate::engine::qwen4::direct::device::Lease;
use crate::{
    engine::GenReport,
    signals,
    vision::{host_vit::HostVision, VisionReport},
};
use g2cf_exec::{
    runtime::dag::{DagConfig, DagSession, ResidentBuffer, StockCommandPlan},
    tpc::{Coefficients, H6_BYTES, H6_VERSION},
};
use std::sync::mpsc::{Receiver, SyncSender};
use std::{
    collections::BTreeMap,
    fs,
    io::Read,
    rc::Rc,
    time::{Duration, Instant},
};

const V: u32 = 248320;
const MAX: u32 = 4096;
const ROWS: usize = stagger::ROWS;

// TODO(rusty-bends-overhaul): both padded tiles must fit, with the same
// per-tile widths and input state parity as the serial prompt path.
pub(super) fn pair_len(pos: usize, prompt: usize, odd: bool, images: bool) -> Option<usize> {
    if odd || images || pos > MAX as usize - 2 * ROWS || prompt > MAX as usize {
        return None;
    }
    let remaining = prompt.checked_sub(pos)?;
    if remaining <= ROWS || prompt_width(remaining - ROWS) != ROWS {
        return None;
    }
    Some(remaining.min(2 * ROWS))
}

// TODO(rusty-bends-overhaul): the second tile's masked padding also
// has to fit in the short QK and PV views.
pub(super) fn short_pair(pos: usize) -> bool {
    pos.checked_add(2 * ROWS).is_some_and(|end| end <= 512)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunPart {
    Target,
    Draft,
    Head,
    Block,
    Prompt { spine: bool, batched: bool },
}
// TODO(rusty-bends-overhaul): batching only changes the prompt recurrence.
// Every filled tile must use the same arithmetic for K=0 and DSpine. Running
// the padded 64-row solve on sparse tiles is slower than the serial scan.
pub(super) fn batch_prompt(pos: u32, odd: bool, width: u32, rows: usize) -> bool {
    pos == 0
        && !odd
        && matches!(width, 128 | 256)
        && (width as usize * 3 / 4..=width as usize).contains(&rows)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Pair {
    Serial,
    First,
    Both,
}

impl Pair {
    // TODO(rusty-bends-overhaul): the two prepared pairs per precision
    // cover every dispatch. Each serial suffix follows all batched rows.
    // The first batched tile alone pays off only for FP8. BF16 crosses
    // over near 460 rows. Leave a margin until the tail is 7/8 full.
    fn for_rows(rows: usize, fp8: bool) -> Self {
        if fp8 && rows < ROWS + 3 * ROWS / 4 {
            Self::First
        } else if !fp8 && rows < ROWS + 7 * ROWS / 8 {
            Self::Serial
        } else {
            Self::Both
        }
    }
}

/// End of the leading batched recurrence for a fresh text prompt. Each full
/// pair is batched. The last partial pair can have one or two serial tiles.
/// A single batched tile is prepared only at the start of the prompt.
pub(super) fn batched_prefix(rows: usize, fp8: bool) -> usize {
    let rows = rows.min(MAX as usize);
    let start = rows / (2 * ROWS) * (2 * ROWS);
    let remaining = rows - start;
    if let Some(n) = pair_len(start, rows, false, false) {
        return start
            + match Pair::for_rows(n, fp8) {
                Pair::Serial => 0,
                Pair::First => ROWS,
                Pair::Both => n,
            };
    }
    let width = prompt_width(remaining);
    let valid = width.min(remaining);
    if start == 0 && batch_prompt(0, false, width as u32, valid) {
        valid
    } else {
        start
    }
}

struct PairStage {
    full: Compiled,
    early: Option<Compiled>,
    middle: Option<Compiled>,
}

struct DraftHeads {
    full: Compiled,
    shortlist: Compiled,
}

pub(super) struct Runner<'a> {
    pub s: &'a mut DagSession,
    live: &'a crate::live_report::LiveReporter,
    pub slab: ResidentBuffer,
    pub layout: &'a Layout,
    pub lease: &'a Lease,
    // Only paired stages with attention need alternative views.
    paired: BTreeMap<Pair, Vec<PairStage>>,
    fp8: bool,
    batched: BTreeMap<u32, Vec<Rc<Compiled>>>,
    code: BTreeMap<(u32, bool, Attention), Vec<Rc<Compiled>>>,
    pages: Option<step::pages::Bank<Compiled>>,
    cost: crate::tree::TreeCost,
    sampled: BTreeMap<u32, Compiled>,
    clear: super::clear::Reset,
    cache: Option<super::snapshot::Cache>,
    // (verified rows, parity) -> full and shortlisted proposal heads.
    readouts: BTreeMap<(u32, bool), DraftHeads>,
    images: Option<Images>,
    observer: Option<&'a mut Observer>,
    reports: Option<[Reports; 2]>,
}
// TODO(rusty-bends-overhaul): a complete group of four 64-row solves
// consumes the live state of the preceding tile, including after an image.
// The same valid-row bound and parity apply to speculative and plain runs.
fn batched_stream(long: bool, width: u32, view: Attention) -> bool {
    long && matches!(width,256|512) && view == Attention::Full
}

fn raw(xs: &[u32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
impl Runner<'_> {
    fn measure(&self) -> Option<Instant> {
        self.reports.as_ref().map(|_| Instant::now())
    }

    fn install_images(
        &mut self,
        model: &super::ModelSpec,
        vs: &crate::vision::VisionSpec,
        images: Option<Images>,
    ) -> Result<()> {
        if self.images.is_none() && images.is_none() {
            return Ok(());
        }
        let (cos, sin) = image::positions(model, vs, images.as_ref(), self.layout.context())?;
        for (name, data) in [("rope_c", cos), ("rope_s", sin)] {
            let f = self.layout.fields.get(name).ok_or("missing rotary table")?;
            if f.bytes != data.len() as u64 || f.offset + f.bytes > self.layout.weight_bytes {
                return Err("invalid rotary table".into());
            }
            self.lease.before_program()?;
            self.s.upload_range(self.slab, f.offset, &data)?;
        }
        self.images = images;
        Ok(())
    }
    // TODO(rusty-bends-overhaul): reset parity banks and draft state. Long
    // target KV rows always have an authenticated prefix or a fresh writer.
    fn reset(&mut self) -> Result<()> {
        self.lease.before_program()?;
        self.clear.run(self.s)?;
        if self.code.contains_key(&(8, false, Attention::Full))
            || self.code.contains_key(&(16, false, Attention::Full))
        {
            let width = if self.code.contains_key(&(16, false, Attention::Full)) {
                16
            } else {
                8
            };
            // The drafter context pass of the widest prompt tile reads every depth.
            self.put("sp_depth", &(0..self.layout.prompt_rows).collect::<Vec<_>>())?;
            self.put(
                "sp_parent",
                &(0..width)
                    .map(|i: u32| i.wrapping_sub(1))
                    .collect::<Vec<_>>(),
            )?;
            self.put("sp_rp_first", &[0])?;
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): the leading tile is full. The second's
    // row count excludes padding. Both context passes run in order or neither
    // runs at K=0, and the next tile reads the original state bank.
    fn paired_prompt(&mut self, pos: usize, ids: &[u32], spine: bool) -> Result<()> {
        let kind = Pair::for_rows(ids.len(), self.fp8);
        if self.paired.get(&kind).map(Vec::len) != Some(stagger::STAGES)
            || pair_len(
                pos,
                pos.saturating_add(ids.len()),
                false,
                self.images.is_some(),
            ) != Some(ids.len())
            || ids.iter().any(|&id| id >= V)
        {
            return Err("bad paired prompt".into());
        }
        self.lease.before_program()?;
        self.put("ids", &ids[..ROWS])?;
        self.put("cursor", &[pos as u32])?;
        self.put("pf_rows", &[0, ROWS as u32])?;
        let mut tail = [0; ROWS];
        let valid = ids.len() - ROWS;
        tail[..valid].copy_from_slice(&ids[ROWS..]);
        self.put("#late.ids", &tail)?;
        self.put("#late.cursor", &[(pos + ROWS) as u32])?;
        self.put("#late.pf_rows", &[0, valid as u32])?;

        let count = if spine {
            stagger::STAGES
        } else {
            stagger::TARGET
        };
        let short = short_pair(pos);
        let within_middle = pos
            .checked_add(2 * ROWS)
            .is_some_and(|end| end <= Attention::K2.width() as usize);
        for (
            index,
            PairStage {
                full,
                early,
                middle,
            },
        ) in self.paired[&kind][..count].iter().enumerate()
        {
            let p = early
                .as_ref()
                .filter(|_| short)
                .or_else(|| middle.as_ref().filter(|_| within_middle))
                .unwrap_or(full);
            self.lease.before_program()?;
            let r = self.s.run(&p.program)?;
            if let Some(stats) = &mut self.reports {
                stats[usize::from(index >= stagger::TARGET)].add(&r);
            }
            if (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, p.physical) {
                return Err("invalid paired prompt completions".into());
            }
        }
        Ok(())
    }

    fn checked(&self, name: &str, n: u64) -> Result<u64> {
        let f = self
            .layout
            .fields
            .get(name)
            .ok_or_else(|| format!("no such field {name}"))?;
        if n == 0 || n > f.bytes || f.offset < self.layout.weight_bytes {
            return Err(format!("invalid IO {name} {n} / {}", f.bytes).into());
        }
        Ok(f.offset)
    }
    fn put(&mut self, name: &str, v: &[u32]) -> Result<()> {
        let off = self.checked(name, 4 * v.len() as u64)?;
        self.s.upload_range(self.slab, off, &raw(v))
    }
    fn read(&mut self, name: &str, bytes: u64) -> Result<Vec<u8>> {
        self.s
            .download_range(self.slab, self.checked(name, bytes)?, bytes)
    }
    fn get(&mut self, name: &str, n: u32) -> Result<Vec<u32>> {
        let v = self.read(name, u64::from(n) * 4)?;
        Ok(v.chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }
    fn part(&mut self, w: u32, odd: bool, which: RunPart, pos: u32) -> Result<()> {
        // TODO(rusty-bends-overhaul): the entire submitted tile fits the
        // selected capacity, including rejected and padded suffix rows.
        let end = u64::from(pos) + u64::from(w);
        if end > self.layout.context() {
            return Err("Direct attention past context".into());
        }
        let paged =
            end > super::KV_CHUNK && matches!(which, RunPart::Target | RunPart::Prompt { .. });
        // TODO(rusty-bends-overhaul): a 512-row tile is an aligned prompt
        // tile past the first KV chunk. Its attention always runs on pages.
        if w == 512
            && !(paged
                && matches!(which, RunPart::Prompt { batched: false, .. })
                && u64::from(pos) >= super::KV_CHUNK
                && pos.is_multiple_of(512))
        {
            return Err(format!("invalid 512-row prompt tile at {pos}").into());
        }
        let view = if end > super::KV_CHUNK {
            Attention::Full
        } else {
            Attention::select(pos, w, |v| self.code.contains_key(&(w, odd, v)))?
        };
        let program = if matches!(which, RunPart::Prompt { batched: true, .. }) {
            if pos != 0 || odd || w > Attention::Early.width() {
                return Err("invalid starting state for batched prompt".into());
            }
            self.batched.get(&w)
        } else {
            self.code.get(&(w, odd, view))
        }
        .ok_or("unprepared program")?;
        let block_sections = if self.layout.long() { 6 } else { 1 };
        let draft_parts = match w {
            1 => 0,
            8 => block_sections,
            16 => block_sections + 1,
            64 | 128 | 256 | 512 => 1,
            _ => return Err("unsupported program".into()),
        };
        let count = program
            .len()
            .checked_sub(draft_parts)
            .ok_or("missing sections")?;
        let parts = match (which, w) {
            (RunPart::Target, 1 | 8 | 16) => &program[..count],
            (RunPart::Draft, 8 | 16) => &program[count..],
            (RunPart::Prompt { spine, .. }, 64 | 128 | 256 | 512) => {
                &program[..count + usize::from(spine)]
            }
            (RunPart::Block, 16) => &program[count + 1..],
            (RunPart::Head, 1) => program
                .last_chunk::<1>()
                .ok_or("missing suffix")?
                .as_slice(),
            _ => return Err("invalid phase".into()),
        };
        if paged {
            self.lease.before_program()?;
            self.pages
                .as_ref()
                .ok_or("missing attention pages")?
                .cursors(self.s, self.slab, pos, w)?;
        }
        for (index, buf) in parts.iter().enumerate() {
            let draft = matches!(which, RunPart::Draft | RunPart::Block)
                || (matches!(which, RunPart::Prompt { spine: true, .. }) && index == count);
            let mut submit = |cmd: &Compiled| -> Result<()> {
                let preparing = self.reports.as_ref().map(|_| Instant::now());
                self.lease.before_program()?;
                if let (Some(start), Some(stats)) = (preparing, &mut self.reports) {
                    stats[usize::from(draft)].prepare += start.elapsed();
                }
                let r = self.s.run(&cmd.program)?;
                if let Some(stats) = &mut self.reports {
                    stats[usize::from(draft)].add(&r);
                }
                if (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, cmd.physical) {
                    return Err(format!(
                        "invalid physical MME total {} vs {}",
                        r.mme_passthrough, cmd.physical
                    )
                    .into());
                }
                Ok(())
            };
            if let Some(layer) = buf.page.filter(|_| paged) {
                self.pages
                    .as_ref()
                    .ok_or("missing attention pages")?
                    .visit(layer, pos, w, submit)?;
            } else {
                submit(buf)?;
            }
            if matches!(which, RunPart::Target | RunPart::Prompt { .. }) && index == 0 {
                if let Some(img) = &self.images {
                    let dst = self
                        .layout
                        .fields
                        .get("x0")
                        .ok_or("missing embedding activation")?;
                    if dst.bytes < 10240 * u64::from(w) || dst.offset < self.layout.weight_bytes {
                        return Err("invalid embedding activation".into());
                    }
                    for r in img.overlap(pos, w, self.layout.context())? {
                        self.s.upload_range(
                            self.slab,
                            dst.offset + r.offset,
                            &img.content[r.bytes],
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
    // TODO(rusty-bends-overhaul): recurrent state advances only through the
    // valid prefix. All rows in a tile have distinct in-bounds KV slots.
    fn prompt(
        &mut self,
        ids: &[u32],
        pos: u32,
        odd: bool,
        rows: usize,
        last: bool,
        spine: bool,
    ) -> Result<Vec<u32>> {
        let w = u32::try_from(ids.len())?;
        if !matches!(w, 64 | 128 | 256 | 512)
            || !(1..=ids.len()).contains(&rows)
            || (!last && rows != ids.len())
            || (w == 512 && rows != 512)
            || pos > self.layout.context() as u32 - w
            || ids.iter().any(|&id| id >= V)
        {
            return Err("prompt tile out of bounds".into());
        }
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        self.put("pf_rows", &[0, rows as u32])?;
        let batched = batch_prompt(pos, odd, w, rows);
        self.part(w, odd, RunPart::Prompt { spine, batched }, pos)?;
        self.prompt_votes(w, odd, rows, last, false)
    }
    // Only the final valid hidden row feeds the one-row readout. Its bank
    // also holds the cached readout when the next request reuses this prefix.
    fn prompt_votes(
        &mut self,
        w: u32,
        odd: bool,
        rows: usize,
        last: bool,
        late: bool,
    ) -> Result<Vec<u32>> {
        if rows == 0 || rows > w as usize || (late && (w != ROWS as u32 || !odd)) {
            return Err("invalid prompt readout".into());
        }
        let mut votes = vec![0; w as usize];
        if last {
            // TODO(rusty-bends-overhaul): only the final valid target state reaches
            // the ordinary single-row readout, after all its consumers drain.
            let from = self.checked(
                if late { "#late.h_final" } else { "h_final" },
                u64::from(w) * 10240,
            )?;
            if rows > 1 || late {
                let row =
                    self.s
                        .download_range(self.slab, from + (rows as u64 - 1) * 10240, 10240)?;
                self.s
                    .upload_range(self.slab, self.checked("h_final", 10240)?, &row)?;
            }
            self.part(1, odd, RunPart::Head, 0)?;
            let id = self.get("tokens", 1)?[0];
            if id >= V {
                return Err("invalid prefill vote".into());
            }
            votes[rows - 1] = id;
        }
        Ok(votes)
    }
    // TODO(rusty-bends-overhaul): each supplied ID indexes the full
    // embedding, and even rejected suffix rows have a valid KV position.
    fn launch(&mut self, ids: &[u32], pos: u32, odd: bool, previous: u32) -> Result<Vec<u32>> {
        let w = u32::try_from(ids.len())?;
        if !matches!(w, 1 | 8 | 16)
            || pos > self.layout.context() as u32 - w
            || ids.iter().any(|&x| x >= V)
            || previous >= 16
            || previous > pos
        {
            return Err(format!("invalid cursor/extent at {pos}/{w}/{previous}").into());
        }
        let uploading = self.measure();
        self.put("ids", ids)?;
        self.put("cursor", &[pos])?;
        if w > 1 {
            self.put("a_in", &[previous])?;
        }
        if let (Some(start), Some(stats)) = (uploading, &mut self.reports) {
            stats[0].upload += start.elapsed();
        }
        let bank = (w == 1 && self.layout.split_k0).then_some(odd);
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.invalidate(bank);
        }
        self.part(w, odd, RunPart::Target, pos)?;
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.sample(w, bank.unwrap_or(false));
        }
        let reading = self.measure();
        let tokens = self.get("tokens", w)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[0].readout += start.elapsed();
        }
        if tokens.iter().any(|&v| v >= V) {
            return Err(format!("invalid token at {pos}/{w} {tokens:?}").into());
        }
        Ok(tokens)
    }
}

impl Runner<'_> {
    fn next(
        &mut self,
        verify: Option<u32>,
        odd: bool,
        anchor: u32,
        shortlist: bool,
    ) -> Result<Vec<u32>> {
        if let Some(width) = verify {
            self.part(width, odd, RunPart::Draft, 0)?;
        } else {
            // Both prefill and restore already populated the drafter's context.
            // Only the proposal block remains to run for the new anchor.
            self.part(16, odd, RunPart::Block, 0)?;
        }
        let choices = self
            .readouts
            .get(&(verify.unwrap_or(16), odd))
            .ok_or("missing draft head")?;
        let head = if shortlist {
            &choices.shortlist
        } else {
            &choices.full
        };
        self.lease.before_program()?;
        let totals = self.s.run(&head.program)?;
        if let Some(stats) = &mut self.reports {
            stats[1].add(&totals);
        }
        if (
            totals.mme_patched,
            totals.mme_skipped,
            totals.mme_passthrough,
        ) != (0, 0, head.physical)
        {
            return Err("invalid head totals".into());
        }
        let reading = self.measure();
        let next = self.get("next_ids", 16)?;
        if let (Some(start), Some(stats)) = (reading, &mut self.reports) {
            stats[1].readout += start.elapsed();
        }
        if next.len() != 16 || next[0] != anchor || next.iter().any(|&id| id >= V) {
            return Err(format!("invalid drafter result: anchor {anchor}, ids {next:?}").into());
        }
        Ok(next)
    }
    fn verify(&mut self) -> Result<()> {
        self.lease.verify()?;
        self.clear.verify(self.s)?;
        if let Some(p) = &self.pages {
            p.verify(self.s, self.lease)?;
        }
        if let Some(cache) = &self.cache {
            cache.verify(self.s)?;
        }
        for p in self
            .paired
            .values()
            .flatten()
            .flat_map(|p| std::iter::once(&p.full).chain(&p.early).chain(&p.middle))
        {
            self.lease.before_program()?;
            self.s.verify_program(&p.program)?;
        }
        for p in self.sampled.values() {
            self.lease.verify()?;
            self.s.verify_program(&p.program)?;
        }
        for choices in self.readouts.values() {
            for head in [&choices.full, &choices.shortlist] {
                self.lease.before_program()?;
                self.s.verify_program(&head.program)?;
            }
        }
        for parts in self.code.values().chain(self.batched.values()) {
            for p in parts {
                self.lease.verify()?;
                self.s.verify_program(&p.program)?;
            }
        }
        Ok(())
    }
}

impl Runner<'_> {
    // TODO(rusty-bends-overhaul): the row index and byte extent must be
    // inside this launch, even when the backing arena holds more rows.
    fn logits(&mut self, w: u32, index: usize) -> Result<Vec<u16>> {
        if !matches!(w, 1 | 8 | 16) || index >= w as usize {
            return Err("invalid logit row".into());
        }
        let stride = u64::from(V) * 2;
        let offset = self.checked("logits", stride * u64::from(w))? + index as u64 * stride;
        let bytes = self.s.download_range(self.slab, offset, stride)?;
        let row: Vec<u16> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&x| u16::from_le_bytes(x))
            .collect();
        if row.len() != V as usize || row.iter().any(|b| b & 0x7f80 == 0x7f80) {
            return Err("invalid Direct logit row".into());
        }
        Ok(row)
    }
}

// Shortlist the proposal head when recent ordinary tokens have all been in
// its contiguous prefix. Special chat and vision markers are not evidence
// about the language being generated. An excluded token simply misses the
// draft and is emitted by the full target.
pub(super) fn use_shortlist(prompt: &[u32], reply: &[i32]) -> bool {
    const FIRST_SPECIAL: u32 = 248_044;
    let outside = |id| (super::DRAFT_PREFIX..FIRST_SPECIAL).contains(&id);
    !prompt.iter().rev().take(96).any(|&v| outside(v))
        && !reply.iter().rev().take(32).any(|&v| outside(v as u32))
}

// TODO(rusty-bends-overhaul): pad only the last tile. The width is independent
// of reuse and parity, and all three sizes have both slot orders and KV views.
pub(super) fn prompt_width(remaining: usize) -> usize {
    match remaining {
        1..=64 => 64,
        65..=128 => 128,
        _ => 256,
    }
}

// The stock owner reserves two setup pages in addition to the command
// arena and one H6 coefficient table. All model allocations precede serving.
// TODO(rusty-bends-overhaul): account for every byte including page padding.
pub(super) fn memory(
    l: &Layout,
    extra: u64,
    plan: StockCommandPlan,
) -> Result<(DagConfig, [u64; 5])> {
    let native = step::chunk::storage(l.prompt_rows);
    let room = l
        .bytes
        .checked_add(extra)
        .and_then(|b| b.checked_add(native))
        .and_then(|b| b.checked_next_multiple_of(4096))
        .ok_or("Direct NIC size overflow")?;
    let cfg = DagConfig {
        hbm_bytes: room,
        shared_bytes: plan.shared_bytes(),
    }
    .validate()?;
    let state = l
        .state_end
        .checked_sub(l.weight_bytes)
        .and_then(|b| b.checked_sub(l.kv_bytes))
        .ok_or("bad Direct state size")?;
    let reserved = plan
        .allocation_bytes()
        .checked_add(H6_BYTES)
        .ok_or("shared budget overflow")?;
    let scratch = l
        .bytes
        .checked_sub(l.state_end)
        .and_then(|b| b.checked_add(native))
        .ok_or("bad Direct scratch size")?;
    let ledger = [
        l.weight_bytes,
        l.kv_bytes,
        state,
        scratch,
        cfg.hbm_bytes - l.bytes - native + reserved,
    ];
    if ledger.iter().sum::<u64>() != room + reserved {
        return Err("Direct HBM accounting mismatch".into());
    }
    Ok((cfg, ledger))
}

pub(super) fn run(
    load: Load,
    started: SyncSender<Prepared>,
    requests: Receiver<Request>,
) -> Result<()> {
    use crate::engine::{fp8_pack, insight::direct::DirectPlan};
    let cfg = &load.cfg;
    let mut h = vec![];
    fs::File::open(&load.h6)?
        .take(H6_BYTES + 1)
        .read_to_end(&mut h)?;
    let tables = Coefficients::verify(H6_VERSION, &h)?;
    let gs = graphs(&load.model, &load.dc);
    let mut layout = Layout::plan(&gs, cfg.prefix_slots != 0)?;
    layout.split_k0 = crate::nic::options::get().observatory;
    let taps = nic::plan(&load.model, cfg.probes_file.as_deref(), cfg.max_ctx)?;
    require_profile(taps.is_some(), load.nic.is_some())?;
    let extra = taps.as_ref().map_or(0, DirectPlan::hbm_bytes);
    let choices = commands::Profile {
        fp8: load.model.fp8_weights,
        prefix: cfg.prefix_slots != 0,
        images: load.vision.is_some(),
    }
    .for_context(layout.long())?;
    let offers = choices.iter().map(|c| c.plan).collect::<Vec<_>>();
    let largest = *offers.last().ok_or("no Direct command plans")?;
    let (config, _) = memory(&layout, extra, largest)?;
    let mut host = load
        .vision
        .as_ref()
        .map(|vs| {
            HostVision::load(
                &crate::safetensors::SafetensorsStore::open(&cfg.model_dir)
                    .map_err(|e| e.to_string())?,
                vs,
                cfg.vision_host_budget_bytes,
            )
        })
        .transpose()?;
    let (_guard, lease) = Lease::acquire_for(load.remote.as_ref().and_then(|r| r.queue_member))?;
    if let Some(remote) = &load.remote {
        remote.inherit_queue_membership()
    }
    // SCAL can hold the device for several seconds before open returns.
    // This worker owns the grant. The HTTP parent keeps its UI profile.
    let live = crate::live_report::LiveReporter::for_active_device(&cfg.model_dir);
    live.set_phase("loading", "opening Direct DSpine");
    let arcs = VerifiedArcs::default();
    let mut s = match &load.nic {
        Some(path) => nic::open(path, config.hbm_bytes, &offers, &lease, &arcs)?,
        None => DagSession::open_stock_sram_planned(config.hbm_bytes, &offers)?,
    };
    live.set_phase("loading", "preparing Direct DSpine programs");
    let mut hooks = None;
    let work = (|| -> Result<()> {
        lease.verify()?;
        if s.has_compact_mme() || fs::read_to_string("/proc/self/maps")?.contains("libSynapse.so") {
            return Err("Direct DSpine needs an isolated stock MME owner".into());
        }
        let choice = choices
            .iter()
            .find(|c| c.plan.shared_bytes() == s.shared_bytes())
            .copied()
            .ok_or("unrecognized Direct command capacity")?;
        let coverage = choice.coverage;
        let (_, ledger) = memory(&layout, extra, choice.plan)?;
        let report = super::engine::report(&layout, extra, ledger, choice.plan)?;
        super::engine::publish(&report, &live);
        s.set_completion_spin_limit(Duration::from_millis(10))?;
        let slab = s.alloc_hbm(layout.bytes)?;
        let scratch = s.alloc_hbm(step::chunk::storage(layout.prompt_rows))?;
        lease.before_program()?;
        s.upload_range(scratch, 0, &step::chunk::identity(layout.prompt_rows))?;
        lease.before_program()?;
        s.install_h6(&tables)?;
        let mut lib = step::Library::new();
        let local = if layout.long() {
            let bytes = super::layout::Local::bytes(load.model.fp8_weights);
            if s.sram_remaining() < bytes + super::clear::LONG_TILE {
                return Err("Direct prompt and zero tile exceed SRAM".into());
            }
            let buf = s.alloc_sram_aligned(bytes, 128)?;
            if cfg.verbose {
                eprintln!("[gaudium] prompt SRAM remaining {}", s.sram_remaining());
            }
            Some(super::layout::Local::new(
                buf.span(),
                load.model.fp8_weights,
            )?)
        } else {
            None
        };
        let mut prompt_stages = Vec::new();
        let mut programs = vec![];
        let mut readout_parts = vec![];
        let mut samples = vec![];
        for (w, g) in gs {
            if w == ROWS as u32 {
                let partial = Pair::for_rows(ROWS + 1, load.model.fp8_weights);
                for kind in [partial, Pair::Both] {
                    let mut v = layout.bind(slab.span(), w, false)?;
                    v.native = (kind != Pair::Serial).then_some(scratch.span());
                    let second = (kind == Pair::Both).then_some(scratch.span());
                    let full = stagger::paired(&g, v, second, &mut lib, &cfg.kernels_dir)?;
                    v.attention = Attention::Early;
                    let early = stagger::paired(&g, v, second, &mut lib, &cfg.kernels_dir)?;
                    if full.len() != stagger::STAGES || early.len() != full.len() {
                        return Err("incomplete paired prompt".into());
                    }
                    let needed = match kind {
                        Pair::First | Pair::Serial => Group::Tail2K,
                        Pair::Both => Group::Paired2K,
                    };
                    let middle = if coverage.has(needed) {
                        v.attention = Attention::K2;
                        let m = lib.alternative(|lib| {
                            stagger::paired(&g, v, second, lib, &cfg.kernels_dir)
                        })?;
                        if m.len() != full.len() {
                            return Err("missing paired prompt stage".into());
                        }
                        Some(m.into_iter())
                    } else {
                        None
                    };
                    prompt_stages.push((kind, full, early, middle));
                }
            }
            if matches!(w, 1 | 8 | 16) {
                let mut parts = step::lower(
                    &super::sampler::graph(w),
                    layout.bind(slab.span(), w, false)?,
                    &mut lib,
                    &cfg.kernels_dir,
                    false,
                )?;
                if parts.len() != 1 || parts[0].len() != 20 {
                    return Err("sample graph changed".into());
                }
                samples.push((w, parts.pop().unwrap()));
            }
            for odd in [false, true] {
                for view in [
                    Attention::Full,
                    Attention::Early,
                    Attention::K1,
                    Attention::K2,
                    Attention::K3,
                ] {
                    // Lower both original views to preserve kernel packing, the
                    // mandatory fresh native prompts and both draft heads.
                    if w==512 && view!=Attention::Full {continue;}
                    let keep = coverage.includes(w, view);
                    let original = matches!(view, Attention::Full | Attention::Early);
                    if !keep && !original {
                        continue;
                    }
                    let mut views = layout.bind(slab.span(), w, odd)?;
                    views.attention = view;
                    if matches!(w,256|512) && view == Attention::Full {
                        views.local = local.map(|l| l.rows(w)).transpose()?;
                    }
                    if batched_stream(layout.long(), w, view) {
                        views.native = Some(scratch.span());
                    }
                    let lower = |lib: &mut step::Library| {
                        step::lower(&g, views, lib, &cfg.kernels_dir, host.is_some())
                    };
                    let mut parts = if original {
                        lower(&mut lib)?
                    } else {
                        lib.alternative(lower)?
                    };
                    if matches!(w, 8 | 16) {
                        let full = parts.pop().ok_or("missing readout")?;
                        if !full.is_readout() {
                            return Err("missing full projection".into());
                        }
                        // The block is called with zero input offset, hence uses the short graph.
                        if view == Attention::Early {
                            views.shortlist = true;
                            let mut alt =
                                step::lower(&g, views, &mut lib, &cfg.kernels_dir, host.is_some())?;
                            let slim = alt.pop().ok_or("missing small projection")?;
                            if !slim.is_readout()
                                || slim.len() != full.len()
                                || slim.tiles() + 6 != full.tiles()
                                || alt.len() != parts.len()
                                || !alt
                                    .iter()
                                    .zip(&parts)
                                    .all(|(u, v)| u.tiles() == v.tiles() && u.len() == v.len())
                            {
                                return Err("head selectivity failed".into());
                            }
                            readout_parts.push(((w, odd), full, slim));
                        }
                    }
                    if keep {
                        programs.push(((w, odd, view), false, parts));
                    }
                    if matches!(w, 128 | 256) && view == Attention::Early && !odd {
                        views.native = Some(scratch.span());
                        let fast =
                            step::lower(&g, views, &mut lib, &cfg.kernels_dir, host.is_some())?;
                        programs.push(((w, odd, view), true, fast));
                    }
                }
            }
        }
        lease.before_program()?;
        let long_plan = layout
            .long()
            .then(|| {
                step::pages::Plan::new(
                    &layout,
                    slab.span(),
                    &mut lib,
                    &cfg.kernels_dir,
                    load.model.fp8_weights,
                )
            })
            .transpose()?;
        let kernels = lib.stage(&mut s)?;
        let pages = long_plan
            .map(|p| p.prepare(&mut s, &kernels, &lease))
            .transpose()?;
        if pages.is_some() && cfg.verbose {
            eprintln!(
                "[gaudium] Direct long attention programs: {:?}",
                s.command_footprint()
            );
        }
        let mut code = BTreeMap::new();
        let mut readouts = BTreeMap::new();
        for (key, full, shortlist) in readout_parts {
            lease.before_program()?;
            let full = full.build(&mut s, &kernels)?;
            lease.before_program()?;
            let shortlist = shortlist.build(&mut s, &kernels)?;
            readouts.insert(key, DraftHeads { full, shortlist });
        }
        if readouts.len() != 4 {
            return Err("missing drafter readout".into());
        }
        let mut sampled = BTreeMap::new();
        for (w, part) in samples {
            lease.before_program()?;
            sampled.insert(w, part.build(&mut s, &kernels)?);
        }
        let mut batched = BTreeMap::new();
        // Only this synchronous owner may run the shared programs. All
        // sections here refer to the same staged kernels and data arena.
        let mut bank: Vec<(&step::Section, Rc<Compiled>)> = Vec::new();
        for &((w, odd, view), native, ref parts) in &programs {
            let before = s.free_command_pages();
            let mut list = vec![];
            for p in parts {
                lease.before_program()?;
                if let Some((_, program)) = bank.iter().find(|(earlier, _)| p.identical(earlier)) {
                    list.push(Rc::clone(program));
                    continue;
                }
                let prepared = p.build(&mut s, &kernels).map_err(|e| {
                    format!("T{w} parity {} section {}: {e}", u8::from(odd), list.len())
                })?;
                if cfg.verbose {
                    eprintln!(
                        "[gaudium] Direct T{w} parity {} section {}: {} nodes, {} MME descriptors, {:?} credits",
                        u8::from(odd),
                        list.len(),
                        p.len(),
                        p.tiles(),
                        prepared.program.window_increments()
                    );
                }
                let prepared = Rc::new(prepared);
                bank.push((p, Rc::clone(&prepared)));
                list.push(prepared);
            }
            if cfg.verbose {
                eprintln!("[gaudium] Direct program T{w}, odd={odd}, attention={view:?}, batched={native}, pages={}", before-s.free_command_pages());
            }
            if native {
                batched.insert(w, list);
            } else {
                code.insert((w, odd, view), list);
            }
        }
        let mut paired = BTreeMap::new();
        drop(bank);
        drop(programs);
        for (kind, full, early, mut middle) in prompt_stages {
            let before = s.free_command_pages();
            let mut stages = Vec::with_capacity(stagger::STAGES);
            for (index, (a, b)) in full.into_iter().zip(early).enumerate() {
                if a.has_attention() != b.has_attention() {
                    return Err("mismatched paired attention stages".into());
                }
                let mut prepare = |stage: stagger::Stage| -> Result<Compiled> {
                    lease.before_program()?;
                    stage
                        .prepare(&mut s, &kernels)
                        .map_err(|e| format!("paired stage {index}: {e}").into())
                };
                let mid = if let Some(seq) = &mut middle {
                    let m = seq.next().ok_or("missing middle stage")?;
                    if m.has_attention() != a.has_attention() {
                        return Err("mismatched middle attention".into());
                    }
                    m.has_attention().then(|| prepare(m)).transpose()?
                } else {
                    None
                };
                let regular = prepare(a)?;
                let compact = (coverage.has(Group::Pairs) && b.has_attention())
                    .then(|| prepare(b))
                    .transpose()?;
                stages.push(PairStage {
                    full: regular,
                    early: compact,
                    middle: mid,
                });
            }
            if cfg.verbose {
                let full: usize = stages.iter().map(|p| p.full.program.command_pages()).sum();
                let early: usize = stages
                    .iter()
                    .flat_map(|p| &p.early)
                    .map(|p| p.program.command_pages())
                    .sum();
                let middle: usize = stages
                    .iter()
                    .flat_map(|p| &p.middle)
                    .map(|p| p.program.command_pages())
                    .sum();
                eprintln!(
                    "[gaudium] Direct paired {kind:?}, pages={}, full={full}, early={early}, middle={middle}",
                    before - s.free_command_pages()
                );
            }
            paired.insert(kind, stages);
        }
        if paired.len() != 2 || batched.len() != 2 {
            return Err("missing prompt program".into());
        }
        if let Some(plan) = taps {
            lease.before_program()?;
            hooks = Some(nic::Hooks::bind(
                &layout,
                &mut s,
                &arcs,
                slab,
                plan,
                load.model.fp8_weights,
            )?);
        }
        lease.before_program()?;
        let clear = super::clear::Reset::build(&mut s, slab, &layout, &lease)?;
        lease.before_program()?;
        let before_cache = s.free_command_pages();
        let cache = super::snapshot::Cache::build(&mut s, &layout, slab.span())
            .map_err(|e| format!("Direct prefix programs: {e}"))?;
        let actual = s.command_footprint();
        choice.verify(actual)?;
        if cfg.verbose {
            eprintln!("[gaudium] Direct command plan {:03x}, arena={} bytes, command_pages={} code_windows={} allocation={} bytes, prefix_pages={}", coverage.mask(),
                s.shared_bytes(),actual.command_pages,actual.kernel_windows,choice.plan.allocation_bytes(),
                before_cache-s.free_command_pages());
            eprintln!(
                "[gaudium] Direct DSpine command pages free after load: {}",
                s.free_command_pages()
            );
        }
        let (observer, mut taps) = match hooks.as_mut() {
            Some(h) => (h.observer.as_mut(), Some(&mut h.readouts)),
            None => (None, None),
        };
        let mut runner = Runner {
            live: &live,
            s: &mut s,
            lease: &lease,
            slab,
            layout: &layout,
            pages,
            code,
            fp8: load.model.fp8_weights,
            paired,
            batched,
            cost: Default::default(),
            sampled,
            readouts,
            clear,
            cache,
            images: None,
            observer,
            reports: None,
        };
        runner.verify()?;
        let act = fp8_pack::act_path_of(cfg);
        let quant = fp8_pack::cache_dir_of(cfg);
        live.set_phase("loading", "uploading Direct DSpine weights");
        Weights {
            live: &live,
            model: &cfg.model_dir,
            draft: &load.draft,
            act: &act,
            quant: quant.as_deref(),
            cache: cfg.cache_dir.as_deref().filter(|_| !cfg.no_cache),
            verbose: cfg.verbose,
        }
        .upload(runner.s, slab, &layout, &load.model, &lease)?;
        lease.before_program()?;
        live.set_phase("idle", "ready");
        started
            .send(Prepared {
                profile: live.profile_handle(),
                ledger,
                tapped: taps.is_some(),
            })
            .map_err(|_| "Direct load cancelled")?;
        for request in requests {
            let reply = request.reply.clone();
            live.begin_request(
                request.prompt.len() as u64,
                "Qwen3.8 Direct-SCAL",
                if request.widths.is_empty() {
                    "K=0"
                } else {
                    "DSpine"
                },
            );
            let result = runner.request(&load, host.as_mut(), request, taps.as_deref_mut());
            if let Some(observer) = runner.observer.as_deref_mut() {
                observer.finish()?;
            }
            live.end_request_with(match &result {
                Ok(Event::Done(r, _)) if r.stopped_by_cancel => "cancelled",
                Ok(Event::Done(_, _)) => "done",
                _ => "error",
            });
            match result {
                Ok(event) => {
                    let _ = reply.send(Ok(event));
                }
                Err(e) => {
                    let _ = reply.send(Err(e.to_string()));
                    return Err(e);
                }
            }
        }
        runner.verify()
    })();
    // No command or readout may outlive any of its tensor bindings.
    live.set_phase("closing", "releasing Direct DSpine");
    let retired = hooks.map(nic::Hooks::close).transpose();
    live.set_phase("closing", "releasing Direct DSpine");
    let close = s.close();
    if retired.is_err() || close.is_err() {
        let why = format!(
            "Direct DSpine teardown failed, NIC {retired:?}, owner {close:?}, request {work:?}"
        );
        super::engine::record_failure(&load.teardown, &why);
        return Err(why.into());
    }
    work
}

// A linear verify step commits a contiguous prefix. Its last row supplies
// the next anchor, including when every candidate was accepted.
// TODO(rusty-bends-overhaul): no uncommitted position enters a readout,
// recurrence replay or the drafter's attention history.
pub(super) fn accept(ids: &[u32], predictions: &[u32]) -> Result<usize> {
    if ids.len() != predictions.len() || !matches!(ids.len(), 8 | 16) {
        return Err("invalid Direct verify width".into());
    }
    Ok(1 + ids[1..]
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count())
}
/// A fully drained target. Its rows have not been sampled or accepted yet.
pub(super) struct VerifiedBlock {
    pub pos: usize,
    pub odd: bool,
    pub inputs: Vec<u32>,
    pub votes: Vec<u32>,
}
impl VerifiedBlock {
    // TODO(rusty-bends-overhaul): the proposal and its drained verification
    // move together to the next cursor and opposite step parity, exactly once.
    pub(super) fn consume(
        self,
        pos: usize,
        odd: bool,
        widths: &[u64],
        limit: u64,
    ) -> Result<(Vec<u32>, Vec<u32>)> {
        let w = self.votes.len();
        if self.pos != pos
            || self.odd != odd
            || self.inputs.len() != w
            || !matches!(w, 1 | 8 | 16)
            || (if widths.is_empty() {
                w != 1
            } else {
                !widths.contains(&(w as u64 - 1))
            })
            || pos.checked_add(w).is_none_or(|end| end as u64 > limit)
        {
            return Err("Direct successor does not match its verification".into());
        }
        Ok((self.inputs, self.votes))
    }
}

fn stopped(flag: &std::sync::atomic::AtomicBool) -> bool {
    signals::term_requested() || flag.load(std::sync::atomic::Ordering::Relaxed)
}
fn done(report: GenReport, vision: Option<VisionReport>) -> Event {
    Event::Done(Box::new(report), vision)
}

// TODO(rusty-bends-overhaul): only overlap a drained prefix with a
// strictly later tile. Join before publishing, cancellation or reuse.
fn overlap_radar<R>(
    old: Option<impl FnOnce() -> std::result::Result<(), String> + Send>,
    issue: impl FnOnce() -> Result<R>,
) -> Result<R> {
    let Some(task) = old else { return issue() };
    std::thread::scope(|scope| {
        let worker = std::thread::Builder::new()
            .name("prefill-radar".into())
            .spawn_scoped(scope, task)?;
        let tile = issue();
        worker.join().map_err(|_| "prefill radar thread failed")??;
        tile
    })
}

impl Runner<'_> {
    fn request(
        &mut self,
        load: &Load,
        host: Option<&mut HostVision>,
        r: Request,
        mut readouts: Option<&mut nic::Readouts>,
    ) -> Result<Event> {
        use super::{readout::Readout, spec::WidthPolicy};
        let start = Instant::now();
        let p = &r.params;
        let prompt = r.prompt.len();
        let plain = r.widths.is_empty();
        let label = if load.model.fp8_weights {
            "FP8"
        } else {
            "BF16"
        };
        let method = if plain {
            format!("K=0 Direct {label}")
        } else {
            format!(
                "dspine K={} Direct {label}",
                r.widths
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        let mut report = GenReport {
            prompt_tokens: prompt,
            method,
            ..GenReport::default()
        };
        let mut vision = None;
        let flag = &r.stop;
        let cancelled = || stopped(flag);
        if cancelled() || r.max_new == 0 {
            report.stopped_by_cancel = cancelled();
            return Ok(done(report, vision));
        }
        if let Some(observer) = self.observer.as_deref_mut() {
            observer.begin(prompt);
            self.reports = Some(Default::default());
        }
        if let Some(vs) = &load.vision {
            let images = if r.images.is_empty() {
                None
            } else {
                let t0 = Instant::now();
                let host = host.ok_or("no Direct vision encoder")?;
                let im = match Images::encode(host, vs, &r.prompt, &r.images, &cancelled) {
                    Ok(im) => im,
                    Err(_) if cancelled() => {
                        report.stopped_by_cancel = true;
                        return Ok(done(report, None));
                    }
                    Err(e) => return Ok(Event::Rejected(e.to_string())),
                };
                vision = Some(VisionReport {
                    images: r.images.len(),
                    patches: r.images.iter().map(|i| (i.grid_h * i.grid_w) as u64).sum(),
                    image_tokens: im.layout.image_tokens() as u64,
                    encode_ms: t0.elapsed().as_secs_f64() * 1000.0,
                    rope_rows: self.layout.context(),
                    rope_delta: im.layout.delta,
                    ..Default::default()
                });
                Some(im)
            };
            let before = Instant::now();
            self.install_images(&load.model, vs, images)?;
            if let Some(v) = vision.as_mut() {
                v.rope_ms = before.elapsed().as_secs_f64() * 1000.0
            }
        }
        self.reset()?;
        let mut reader = Readout::new(p, prompt, load.model.vocab);
        let remote = load.remote.as_deref();
        let device_sample = super::sampler::supported(p) && !remote.is_some_and(|c| c.needs_row());
        let needs_logits =
            !device_sample && remote.map_or_else(|| reader.needs_logits(), |c| c.needs_row());
        if device_sample {
            let d = crate::engine::qwen3::samp_rt::dev_params(p, load.model.vocab);
            self.put("samp_f", &d.f.map(f32::to_bits))?;
            self.put("samp_i", &d.i.map(|i| i as u32))?;
            self.put("samp_rsel", &[0])?;
        }
        let mut policy = WidthPolicy::with_cost(&r.widths, self.cost.clone());
        let mut pos = 0usize;
        let mut odd = false;
        let reuse_allowed = p.cache_prompt && r.images.is_empty() && self.images.is_none();
        if reuse_allowed {
            if let Some(cache) = self.cache.as_mut() {
                let found = cache.resume(self.s, self.lease, &r.prompt, !plain, self.fp8)?;
                report.prefix_common = found.common as u64;
                report.reused_tokens = found.rows as u64;
                if found.rows > 0 {
                    pos = found.rows.min(prompt - 1);
                    odd = if found.rows == prompt {
                        found.odd
                    } else {
                        !found.odd
                    };
                }
            }
        }
        if !reuse_allowed {
            if let Some(cache) = &mut self.cache {
                cache.retire();
            }
        }
        if let Some(t) = readouts.as_mut() {
            // The paged cache retains exactly this prefix at its old
            // addresses. Other caches can rebind the same storage.
            let retained = if self.layout.long() {
                report.reused_tokens
            } else {
                0
            };
            t.begin(p.insight.clone(), retained)?;
        }
        if report.reused_tokens != 0 {
            self.live.set_cached(report.reused_tokens);
        }
        let mut previous = 0;
        let mut next = vec![];
        let mut decode = None;
        let mut tested = [0u64; 15];
        let mut accepted = [0u64; 15];

        let choose = |owner: &mut Self,
                      pos: usize,
                      generated: usize,
                      policy: &WidthPolicy|
         -> Result<usize> {
            if plain {
                return Ok(1);
            }
            // The last drafter launch has drained, including on a restored prompt.
            // Decide how many proposals to check before starting the next target step.
            let room = owner
                .layout
                .context()
                .checked_sub(pos as u64)
                .ok_or("Direct cursor overflow")?;
            let left = r.max_new.saturating_sub(generated);
            let k = super::confidence::choose(&r.widths, room, left, |name, count| {
                owner.lease.before_program()?;
                owner.get(name, count)
            })?
            .unwrap_or_else(|| policy.choose(room));
            if !r.widths.contains(&k) {
                return Err("Direct width was not prepared".into());
            }
            Ok(k as usize + 1)
        };
        let mut ready: Option<VerifiedBlock> = None;
        let mut step_start = Instant::now();
        while report.generated_tokens.len() < r.max_new {
            if cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            let prefill = pos < prompt;
            let cached = prefill && report.reused_tokens == prompt as u64;
            let drained = if let Some(block) = ready.take() {
                if prefill {
                    return Err("unexpected verification during prefill".into());
                }
                let (inputs, target) = block.consume(pos, odd, &r.widths, self.layout.context())?;
                next = inputs;
                Some(target)
            } else {
                None
            };
            let w = if cached {
                1
            } else if prefill {
                // TODO(rusty-bends-overhaul): a 512-row tile is lowered only
                // for long FP8 and starts aligned past the first KV chunk.
                if self.layout.prompt_rows == 512
                    && pos as u64 >= super::KV_CHUNK
                    && pos.is_multiple_of(512)
                    && prompt - pos >= 512
                {
                    512
                } else {
                    prompt_width(prompt - pos)
                }
            } else if let Some(verified) = &drained {
                verified.len()
            } else {
                choose(self, pos, report.generated_tokens.len(), &policy)?
            };
            if prefill
                && !cached
                && remote
                    .map(|c| c.prompt_progress(pos as u64, report.reused_tokens))
                    .transpose()?
                    .unwrap_or(false)
            {
                report.stopped_by_cancel = true;
                break;
            }
            // The first KV page uses exactly the original paired prompt
            // schedule. Later layers need the tiled attention handoff.
            let pair = if prefill && !cached {
                pair_len(pos, prompt.min(MAX as usize), odd, self.images.is_some())
            } else {
                None
            };
            let mut previous_keys = if prefill && !cached && pos != 0 && self.layout.long() {
                if let Some(tap) = readouts.as_deref_mut() {
                    self.lease.before_program()?;
                    tap.previous(self.s, pos)?
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(rows) = pair {
                overlap_radar(previous_keys.take(), || {
                    self.paired_prompt(pos, &r.prompt[pos..pos + rows], !plain)
                })?;
                // Continue from the second tile's logical input position. The
                // shared prefill exit still commits it, caches and emits once.
                pos += ROWS;
                odd = true;
                self.put("cursor", &[pos as u32])?;
            }
            let covered = if prefill { (prompt - pos).min(w) } else { w };
            let mut ids = [0u32; 512];
            if prefill {
                ids[..covered].copy_from_slice(&r.prompt[pos..pos + covered]);
            } else {
                ids[..w].copy_from_slice(&next[..w]);
            }
            let t = w as u32;
            if !prefill && !plain && drained.is_none() {
                if let Some(c) = remote {
                    c.preview(&ids[..w])?;
                } else if p.ghost.is_some() {
                    let inputs = ids[..w].iter().map(|&x| x as i32).collect();
                    let room = (r.max_new - report.generated_tokens.len()) as u64;
                    r.reply
                        .send(Ok(Event::Preview(inputs, room)))
                        .map_err(|_| "Direct preview receiver closed")?;
                }
            }
            let mut votes = if cached {
                self.put("cursor", &[pos as u32])?;
                self.part(1, odd, RunPart::Head, 0)?;
                let vote = self.get("tokens", 1)?;
                if vote[0] >= V {
                    return Err("invalid cached prediction".into());
                }
                vote
            } else if prefill {
                let ans = if pair.is_some() {
                    self.prompt_votes(t, odd, covered, pos + covered == prompt, true)?
                } else {
                    overlap_radar(previous_keys.take(), || {
                        self.prompt(
                            &ids[..w],
                            pos as u32,
                            odd,
                            covered,
                            pos + covered == prompt,
                            !plain,
                        )
                    })?
                };
                if reuse_allowed {
                    if let Some(cache) = self.cache.as_mut() {
                        if pos + covered == prompt {
                            cache.save(self.s, self.lease, &r.prompt, odd, !plain)?;
                        } else if pair.is_some() || self.layout.long() {
                            cache.checkpoint(self.s, self.lease, pos + covered, odd)?;
                        }
                    }
                }
                ans
            } else if let Some(verified) = drained {
                verified
            } else {
                self.launch(&ids[..w], pos as u32, odd, previous)?
            };
            drop(previous_keys);
            if prefill {
                self.live.prefill_progress((pos + covered) as u64);
                if let Some(c) = remote {
                    if pos + covered == prompt
                        && c.prompt_progress(prompt as u64, report.reused_tokens)?
                    {
                        report.stopped_by_cancel = true;
                        break;
                    }
                }
            }
            let mut committed = if prefill { covered } else { 0 };
            let mut pending = None;
            let first_output = report.generated_tokens.len();
            let mut outputs = Vec::with_capacity(w);
            if !prefill || pos + covered == prompt {
                let mut reading = self.measure();
                let first = if prefill { covered - 1 } else { 0 };
                if device_sample {
                    let width = if prefill { 1 } else { t };
                    let base = pos + first + 1;
                    if base
                        .checked_add(width as usize - 1)
                        .is_none_or(|n| n as u64 > self.layout.context())
                    {
                        return Err("sample cursor".into());
                    }
                    self.put("samp_pos0", &[base as u32])?;
                    let program = self.sampled.get(&width).ok_or("missing sampler graph")?;
                    self.lease.before_program()?;
                    if let (Some(begin), Some(stats)) = (reading, &mut self.reports) {
                        stats[0].prepare += begin.elapsed();
                    }
                    let rr = self.s.run(&program.program)?;
                    if let Some(stats) = &mut self.reports {
                        stats[0].add(&rr);
                    }
                    reading = self.measure();
                    if (rr.mme_patched, rr.mme_skipped, rr.mme_passthrough) != (0, 0, 0) {
                        return Err("sampler counts".into());
                    }
                    let ids = self.get("tokens", width)?;
                    if ids.iter().any(|&i| i >= V) {
                        return Err("invalid sampling result".into());
                    }
                    votes[first..covered].copy_from_slice(&ids);
                }
                for i in first..covered {
                    if cancelled() {
                        report.stopped_by_cancel = true;
                        break;
                    }
                    if i > first && votes[i - 1] != ids[i] {
                        break;
                    }
                    let mut logits = if needs_logits {
                        if prefill {
                            self.logits(1, 0)?
                        } else {
                            self.logits(t, i)?
                        }
                    } else {
                        vec![]
                    };
                    let index = report.generated_tokens.len() + outputs.len();
                    let choice = if device_sample {
                        super::readout::Choice {
                            token: votes[i] as i32,
                            probabilities: None,
                        }
                    } else if let Some(c) = remote.filter(|_| needs_logits) {
                        let Some(token) = c.pick(votes[i] as i32, &logits)? else {
                            return Ok(Event::Rejected("Direct host selection refused".into()));
                        };
                        super::readout::Choice {
                            token,
                            probabilities: None,
                        }
                    } else {
                        match reader.pick(
                            &mut report,
                            index,
                            (pos + i + 1) as u32,
                            votes[i],
                            &mut logits,
                        ) {
                            Ok(v) => v,
                            Err(e) => return Ok(Event::Rejected(e)),
                        }
                    };
                    if !(0..V as i32).contains(&choice.token) {
                        return Err("out of range Direct target pick".into());
                    }
                    votes[i] = choice.token as u32;
                    let eos = p.stop_on_eos
                        && (load.model.eos_token_ids.contains(&choice.token)
                            || p.extra_eos_ids.contains(&choice.token));
                    outputs.push(choice);
                    committed = i + 1;
                    if eos {
                        report.stopped_by_eos = true;
                        break;
                    }
                    if index + 1 == r.max_new {
                        break;
                    }
                }
                if let (Some(begin), Some(stats)) = (reading, &mut self.reports) {
                    stats[0].readout += begin.elapsed();
                }
                if outputs.is_empty() && report.stopped_by_cancel {
                    break;
                }
                if !prefill {
                    if !plain && committed > accept(&ids[..w], &votes)? {
                        return Err("accepted a rejected proposal".into());
                    }
                    if let Some(h) = readouts.as_deref_mut() {
                        self.lease.verify()?;
                        let delivery = h.stage(self.layout, self.s, pos, t, committed, odd)?;
                        if remote.is_some()
                            && delivery.probes()
                            && !report.stopped_by_eos
                            && !report.stopped_by_cancel
                            && first_output + outputs.len() < r.max_new
                        {
                            pending = Some(delivery);
                        } else {
                            delivery.finish()?;
                        }
                    }
                }
                if let Some(stats) = &mut self.reports {
                    let [target, draft] = std::mem::take(stats);
                    if let Some(observer) = self.observer.as_deref_mut() {
                        let (position, rows) = if prefill {
                            (0, prompt as u32)
                        } else {
                            (pos, t)
                        };
                        observer.commit(
                            start.elapsed(),
                            position,
                            rows,
                            outputs.len(),
                            if prefill { report.reused_tokens } else { 0 },
                            target,
                            draft,
                        );
                    }
                }
                for item in outputs {
                    if let (Some(lp), Some(tap)) = (item.probabilities, &p.logprobs) {
                        tap.push(lp)
                    }
                    report.generated_tokens.push(item.token);
                    if remote.is_none() {
                        r.reply
                            .send(Ok(Event::Token(item.token)))
                            .map_err(|_| "Direct token receiver closed")?;
                    }
                }
                // Defer only a probe-backed block with a successor. Final
                // frames and every prefill response stay synchronous.
                if let Some(c) = remote.filter(|_| pending.is_none()) {
                    let drafted = if prefill { 0 } else { w as u64 - 1 };
                    if c.block(
                        &report.generated_tokens[first_output..],
                        drafted,
                        p.insight.as_ref(),
                    )? {
                        report.stopped_by_cancel = true;
                    }
                }
                if prefill {
                    let now = Instant::now();
                    report.ttft_ms = (now - start).as_secs_f64() * 1000.;
                    self.live.first_token(Some(report.ttft_ms), 1);
                    report.prefill_tok_s =
                        (prompt as u64 - report.reused_tokens) as f64 / (now - start).as_secs_f64();
                    decode = Some(now);
                    step_start = now;
                } else {
                    report.launches += 1;
                    self.live
                        .step(committed as u64, w as u64 - 1, committed as u64 - 1);
                    if !plain {
                        let a = committed - 1;
                        report.drafted += w as u64 - 1;
                        report.draft_accepted += a as u64;
                        for x in &mut tested[..w - 1] {
                            *x += 1
                        }
                        for x in &mut accepted[..a] {
                            *x += 1
                        }
                        policy.observe(w as u64 - 1, a, step_start.elapsed().as_secs_f64() * 1000.);
                        step_start = Instant::now();
                    }
                }
            }
            if report.stopped_by_eos
                || report.stopped_by_cancel
                || report.generated_tokens.len() == r.max_new
            {
                break;
            }
            if pending.is_none() && cancelled() {
                report.stopped_by_cancel = true;
                break;
            }
            pos += committed;
            if prefill && pos < prompt {
                odd = !odd;
                continue;
            }
            let anchor = votes[committed - 1];
            let shortlist = !plain && use_shortlist(&r.prompt, &report.generated_tokens);
            previous = if prefill { 0 } else { (committed - 1) as u32 };
            let advance = |owner: &mut Self| -> Result<Vec<u32>> {
                if prefill && !plain {
                    owner.put("tokens", &[anchor])?;
                    owner.put("a_out", &[0])?;
                    owner.put("cursor_out", &[pos as u32])?;
                    owner.put("sp_rp_first", &[pos as u32])?;
                    owner.next(None, odd, anchor, shortlist)
                } else if plain {
                    Ok(vec![anchor])
                } else {
                    // Teacher-forced prefill and host sampling can override the
                    // graph's greedy accept. Replace the complete handoff before
                    // running the drafter. Replay uses step parity, not position.
                    if needs_logits || device_sample {
                        let uploading = owner.measure();
                        owner.put("tokens", &votes)?;
                        owner.put("a_out", &[previous])?;
                        owner.put("cursor_out", &[pos as u32])?;
                        if let (Some(begin), Some(stats)) = (uploading, &mut owner.reports) {
                            stats[1].upload += begin.elapsed();
                        }
                    }
                    owner.next(Some(t), odd, anchor, shortlist)
                }
            };
            if let Some(delivery) = pending {
                let host = remote.ok_or("missing Direct readout owner")?;
                let computed = host.while_delivering(
                    delivery,
                    &report.generated_tokens[first_output..],
                    t as u64 - 1,
                    p.insight.as_ref(),
                    |preview| {
                        if cancelled() {
                            return Ok(None);
                        }
                        let mut inputs = advance(self)?;
                        let width = choose(self, pos, report.generated_tokens.len(), &policy)?;
                        if inputs.len() < width {
                            return Err("short Direct proposal".into());
                        }
                        inputs.truncate(width);
                        if width > 1 && preview.send(inputs.clone()).is_err() {
                            return Ok(None);
                        }
                        // No socket access, token pick, acceptance or state
                        // publication until the previous block has its ACK.
                        let votes = self.launch(&inputs, pos as u32, !odd, previous)?;
                        Ok(Some(VerifiedBlock {
                            pos,
                            odd: !odd,
                            inputs,
                            votes,
                        }))
                    },
                )?;
                ready = computed.flatten();
                if ready.is_none() {
                    report.stopped_by_cancel = true;
                    break;
                }
            } else {
                next = advance(self)?;
            }
            odd = !odd;
        }
        if let Some(began) = decode {
            report.decode_ms = began.elapsed().as_secs_f64() * 1000.;
            let emitted = report.generated_tokens.len().saturating_sub(1) as f64;
            if report.launches > 0 {
                report.ms_per_step = report.decode_ms / report.launches as f64;
                report.tokens_per_launch = emitted / report.launches as f64;
                if report.decode_ms > 0.0 {
                    report.decode_tok_s = emitted * 1000. / report.decode_ms
                }
            }
        }
        if !plain && !report.stopped_by_cancel {
            self.cost = policy.into_cost();
        }
        report.accept_per_pos = accepted
            .iter()
            .zip(tested)
            .take_while(|(_, n)| *n > 0)
            .map(|(n, d)| *n as f64 / d as f64)
            .collect();
        Ok(done(report, vision))
    }
}

// An explicitly staged, authenticated profile may stay idle for a
// same-firmware control run. Requested taps still require an active plan.
fn require_profile(planned: bool, profile: bool) -> Result<()> {
    let options = crate::nic::options::get();
    if planned != profile && (planned || options.observatory || options.any()) {
        return Err(
            "enable Radar, Mind Reader or Observatory together with a staged Direct NIC profile"
                .into(),
        );
    }
    Ok(())
}

pub(super) fn plans(
    cfg: &crate::engine::EngineConfig,
    model: &super::ModelSpec,
    dc: &super::DSpineCfg,
    profile: bool,
    images: Option<bool>,
) -> Result<Vec<crate::engine::mem_report::MemReport>> {
    let layout = Layout::plan(&graphs(model, dc), cfg.prefix_slots != 0)?;
    let taps = nic::plan(model, cfg.probes_file.as_deref(), cfg.max_ctx)?;
    require_profile(taps.is_some(), profile)?;
    let extra = taps.as_ref().map_or(0, |p| p.hbm_bytes());
    // Before alias selection reserve the maximum across both modes.
    // At worker binding admit only the configured embedding layout.
    let mut choices = Vec::new();
    for visual in [false, true] {
        if images.is_some_and(|value| value != visual) {
            continue;
        }
        let p = commands::Profile {
            fp8: model.fp8_weights,
            prefix: cfg.prefix_slots != 0,
            images: visual,
        };
        choices.extend(p.for_context(cfg.max_ctx == super::LONG)?);
    }
    choices
        .into_iter()
        .map(|choice| {
            let (_, ledger) = memory(&layout, extra, choice.plan)?;
            super::engine::report(&layout, extra, ledger, choice.plan)
        })
        .collect()
}

#[cfg(test)]
mod prompt_tests {
    use super::*;
    #[test]
    fn native_stream_preserves_short_programs_and_decode() {
        for long in [true, false] {
            for t in [1, 8, 16, 64, 128, 256] {
                for view in [
                    Attention::Full,
                    Attention::Early,
                    Attention::K1,
                    Attention::K2,
                    Attention::K3,
                ] {
                    assert_eq!(
                        batched_stream(long, t, view),
                        long && t == 256 && view.width() == 4096
                    );
                }
            }
        }
    }

    #[test]
    fn batched_prefix_follows_the_executed_plan() {
        for fp8 in [false, true] {
            for n in 1..=MAX as usize {
                let mut i = 0;
                let mut parity = false;
                let mut end = 0;
                while i < n {
                    if let Some(rows) = pair_len(i, n, parity, false) {
                        assert_eq!(i, end);
                        end += match Pair::for_rows(rows, fp8) {
                            Pair::Serial => 0,
                            Pair::First => ROWS,
                            Pair::Both => rows,
                        };
                        i += rows;
                    } else {
                        let width = prompt_width(n - i);
                        let rows = width.min(n - i);
                        if batch_prompt(i as u32, parity, width as u32, rows) {
                            assert_eq!(i, end);
                            end += rows;
                        }
                        parity = !parity;
                        i += rows;
                    }
                }
                assert_eq!(batched_prefix(n, fp8), end, "prompt {n}, fp8={fp8}");
            }
        }
    }

    #[test]
    fn batch_selection_never_consumes_an_unplanned_view() {
        for w in [1u32, 8, 16, 64, 128, 256] {
            for rows in 0..=w as usize + 1 {
                for pos in [0, 1, 128, 256, 512] {
                    for odd in [false, true] {
                        let expected = pos == 0
                            && !odd
                            && match w {
                                128 => (96..=128).contains(&rows),
                                256 => (192..=256).contains(&rows),
                                _ => false,
                            };
                        assert_eq!(batch_prompt(pos, odd, w, rows), expected);
                    }
                }
            }
        }
        for n in 385..=512 {
            assert_eq!(pair_len(0, n, false, false), Some(n));
            assert_eq!(
                Pair::for_rows(n, true),
                if n < 448 { Pair::First } else { Pair::Both }
            );
            assert_eq!(
                Pair::for_rows(n, false),
                if n < 480 { Pair::Serial } else { Pair::Both }
            );
        }
    }
}
