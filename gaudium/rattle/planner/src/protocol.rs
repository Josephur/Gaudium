//! The words of the host planner. A request is one line of words with spaces between them, and so
//! is its answer. Numbers are decimal. A line that is no request gets `bad request`.
//!
//! ```text
//! tile  WIDTH CAPACITY PAIRED TAIL AT LEN LIMIT CUT TOGETHER     the next submission of a prompt
//! walk  WIDTH CAPACITY PAIRED TAIL AT LEN LIMIT CUT TOGETHER     each submission up to its end
//! order N {READS WRITES {FROM TO}..}.. EDGES {BEFORE AFTER}..     the predecessors of each operation
//! bound N {READS WRITES {FROM TO}..}.. EDGES {BEFORE AFTER}..     predecessors held to MAX_WAITS
//! issue WEIGHTS N {MATRIX BYTES WAITS {BEFORE}..}..              the order to issue them in
//! place N {MATRIX BYTES WAITS {BEFORE}..}.. M {OPERATION}..      the places of a given order
//! plan  WEIGHTS N {MATRIX BYTES READS WRITES {FROM TO}..}.. GROUPS {FROM TO}.. EDGES {BEFORE AFTER}..
//! ```
//!
//! `PAIRED` and `MATRIX` are 0 or 1, `TAIL` is `shift` or `smaller`, and `WEIGHTS` is `critical` or six
//! numbers, each of which may have a `-`. `CUT` and `TOGETHER` stand for the rules of a family (see
//! [`Cut`] and [`Together`]). `plan` goes the way of a program: the predecessors from the bytes, with
//! the chains of each group and the edges as control, then the order and its places.
//!
//! A graph request may have [`OPERATIONS`] operations and [`EDGES`] edges, and its answer as many
//! predecessors as edges. One with more gets `too large: ..`, and the next line is answered as any
//! other. The first two are judged before the planner is called, the last as it goes ([`listed`]).
//!
//! The lists of `order` and `plan` are the planner's own, of operations as the request names them.
//! One may be longer than the 64 predecessors a packet can name: the planner keeps every conflict
//! that no other implies, and leaves the bound to its callers. `bound` applies the shared
//! `MAX_WAITS` reduction (`bounded_predecessors`) until every operation's list fits one packet.
//!
//! Nothing here plans. It reads the words, calls the engine's planner and writes what that said.
use super::direct_order::{bounded_predecessors, chains, predecessors, repair_predecessors, Access, MAX_WAITS};
use super::direct_prompt::{Plan, Submission, Tail, Tile};
use super::priority::{issue, mapping, Weights, Work, CRITICAL};
use std::ops::Range;

/// The submissions one `walk` writes. It ends with `more` only where the planner has another.
const STEPS: usize = 4096;

/// The most operations of one graph request. The planner keeps one bit for each pair of them, 8 MiB
/// here, and looks through all that are ready for each one it issues.
const OPERATIONS: usize = 8192;

/// The most edges of one graph request: its control edges with those of its groups' chains, or the
/// predecessors of its works. The lists of an answer may have as many predecessors in all.
const EDGES: usize = 65536;

/// The most predecessors by their bytes that one more look at a graph can add to those of the last
/// (see [`listed`]).
const FRESH: usize = 1 << 20;

/// The answer where a proved bound does not hold of what the planner said (`bounds.rt`).
const REFUSED: &str = "refused by the proved bounds";

struct Words<'a> {
    words: Vec<&'a str>,
    next: usize,
    /// The edges of the request so far.
    edges: usize,
    /// Why the request is too large, where it is: the answer then, whatever else the line has.
    large: Option<String>,
}

impl<'a> Words<'a> {
    fn word(&mut self) -> Option<&'a str> {
        let word = *self.words.get(self.next)?;
        self.next += 1;
        Some(word)
    }

    fn number(&mut self) -> Option<u64> {
        let mut n = 0u64;
        for digit in self.word()?.bytes() {
            if !digit.is_ascii_digit() {
                return None;
            }
            n = n.checked_mul(10)?.checked_add(u64::from(digit - b'0'))?;
        }
        Some(n)
    }

    fn size(&mut self) -> Option<usize> {
        usize::try_from(self.number()?).ok()
    }

    /// A count of things that take a word or more each, so the rest of the line bounds it.
    fn count(&mut self) -> Option<usize> {
        let n = self.size()?;
        (n <= self.words.len() - self.next).then_some(n)
    }

    /// The count of the operations of a graph, within [`OPERATIONS`].
    fn operations(&mut self) -> Option<usize> {
        let n = self.count()?;
        if n > OPERATIONS {
            self.large = Some(format!("too large: {n} operations, at most {OPERATIONS}"));
            return None;
        }
        Some(n)
    }

    /// Takes `n` more edges of the request's [`EDGES`].
    fn spend(&mut self, n: usize) -> Option<()> {
        self.edges = self.edges.saturating_add(n);
        if self.edges > EDGES {
            self.large = Some(format!("too large: {} edges, at most {EDGES}", self.edges));
            return None;
        }
        Some(())
    }

    fn flag(&mut self) -> Option<bool> {
        match self.word()? {
            "0" => Some(false),
            "1" => Some(true),
            _ => None,
        }
    }

    fn weight(&mut self) -> Option<i32> {
        let mut digits = self.word()?.bytes();
        let mut digit = digits.next();
        let negative = digit == Some(b'-');
        if negative {
            digit = digits.next();
        }
        let mut n = i64::from(digit?.checked_sub(b'0').filter(|&d| d < 10)?);
        for digit in digits {
            if !digit.is_ascii_digit() || n > i64::from(i32::MAX) {
                return None;
            }
            n = n * 10 + i64::from(digit - b'0');
        }
        i32::try_from(if negative { -n } else { n }).ok()
    }

    fn end(&self) -> Option<()> {
        (self.next == self.words.len()).then_some(())
    }
}

/// Where a family ends the interval `pos..end` of a tile. The planner takes a stop with
/// `pos < stop <= end` and refuses any other, so some of these are here to be refused.
#[derive(Clone, Copy)]
enum Cut {
    /// `end`: nothing cuts.
    End,
    /// `stay`: no progress.
    Stay,
    /// `over`: one row past the end. Past the largest number there is none, so no progress there.
    Over,
    /// `zero`: the start of the prompt.
    Zero,
    /// `most`: the largest number.
    Most,
    /// `grid G`: at the next multiple of `G` above `pos`, if that is before the end.
    Grid(usize),
    /// `less K`: `K` rows before the end.
    Less(usize),
}

impl Cut {
    fn read(w: &mut Words) -> Option<Self> {
        Some(match w.word()? {
            "end" => Cut::End,
            "stay" => Cut::Stay,
            "over" => Cut::Over,
            "zero" => Cut::Zero,
            "most" => Cut::Most,
            "grid" => Cut::Grid(w.size().filter(|&grid| grid > 0)?),
            "less" => Cut::Less(w.size()?),
            _ => return None,
        })
    }

    fn stop(self, pos: usize, end: usize) -> usize {
        match self {
            Cut::End => end,
            Cut::Stay => pos,
            Cut::Over => end.checked_add(1).unwrap_or(pos),
            Cut::Zero => 0,
            Cut::Most => usize::MAX,
            Cut::Grid(grid) => match (pos / grid).checked_add(1).and_then(|lines| lines.checked_mul(grid)) {
                Some(line) => end.min(line),
                None => end,
            },
            Cut::Less(by) => end.saturating_sub(by),
        }
    }
}

/// Whether a family runs two tiles as one pair.
#[derive(Clone, Copy)]
enum Together {
    /// `yes`.
    Yes,
    /// `no`.
    No,
    /// `even G`: only where the first tile ends on a multiple of `G`.
    Even(usize),
    /// `long R`: only with a second tile of `R` rows or more.
    Long(usize),
}

impl Together {
    fn read(w: &mut Words) -> Option<Self> {
        Some(match w.word()? {
            "yes" => Together::Yes,
            "no" => Together::No,
            "even" => Together::Even(w.size().filter(|&grid| grid > 0)?),
            "long" => Together::Long(w.size()?),
            _ => return None,
        })
    }

    fn holds(self, first: Tile, second: Tile) -> bool {
        match self {
            Together::Yes => true,
            Together::No => false,
            Together::Even(grid) => first.end % grid == 0,
            Together::Long(rows) => second.end - second.start >= rows,
        }
    }
}

fn numbers(out: &mut String, list: &[usize]) {
    for (k, n) in list.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        out.push_str(&n.to_string());
    }
}

fn tile(out: &mut String, tile: Tile) {
    out.push(' ');
    out.push_str(&tile.start.to_string());
    out.push('-');
    out.push_str(&tile.end.to_string());
}

/// `tile` and `walk`. The answer has each submission as `START-END`, once more for a pair, and
/// `read BUFFER:ROW` where the prompt ends (`read -` where it does not). `none` is the planner's
/// refusal, which also ends a walk. A width of zero or above the capacity ends the program, as it
/// ends the load of an engine.
fn tiles(w: &mut Words, walk: bool) -> Option<String> {
    let (width, capacity, paired) = (w.size()?, w.size()?, w.flag()?);
    let tail = match w.word()? {
        "shift" => Tail::Shift,
        "smaller" => Tail::Smaller,
        _ => return None,
    };
    let (mut at, len, limit) = (w.size()?, w.size()?, w.size()?);
    let (cut, together) = (Cut::read(w)?, Together::read(w)?);
    w.end()?;
    let plan = Plan::new(width, capacity, paired, tail);
    let mut out = String::from(if walk { "walk" } else { "tile" });
    let mut steps = 0;
    loop {
        let Some(next) = plan.next(at, len, limit, |pos, end| cut.stop(pos, end), |a, b| together.holds(a, b)) else {
            out.push_str(" none");
            break;
        };
        // one more than the answer holds
        if steps == STEPS {
            out.push_str(" more");
            break;
        }
        steps += 1;
        if !tiles_hold(width, capacity, at, len, limit, next) {
            return Some(String::from(REFUSED));
        }
        tile(&mut out, next.first);
        if let Some(second) = next.second {
            tile(&mut out, second);
        }
        match next.readout(len) {
            Some((buffer, row)) => {
                out.push_str(" read ");
                out.push_str(&buffer.to_string());
                out.push(':');
                out.push_str(&row.to_string());
            }
            None => out.push_str(" read -"),
        }
        if !walk {
            break;
        }
        out.push_str(" |");
        at = next.last().end;
    }
    Some(out)
}

fn access(w: &mut Words) -> Option<Access> {
    let (reads, writes) = (w.count()?, w.count()?);
    Some(Access { reads: ranges(w, reads)?, writes: ranges(w, writes)? })
}

fn ranges(w: &mut Words, n: usize) -> Option<Vec<Range<u64>>> {
    let mut out = Vec::new();
    for _ in 0..n {
        let (from, to) = (w.number()?, w.number()?);
        out.push(from..to);
    }
    Some(out)
}

fn edges(w: &mut Words) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    let n = w.count()?;
    w.spend(n)?;
    for _ in 0..n {
        out.push((w.size()?, w.size()?));
    }
    Some(out)
}

fn weights(w: &mut Words) -> Option<Weights> {
    if w.words.get(w.next) == Some(&"critical") {
        w.next += 1;
        return Some(CRITICAL);
    }
    let mut out = [0; 6];
    for weight in &mut out {
        *weight = w.weight()?;
    }
    Some(Weights(out))
}

fn works(w: &mut Words) -> Option<Vec<Work>> {
    let mut out = Vec::new();
    for _ in 0..w.operations()? {
        let (matrix, bytes, waits) = (w.flag()?, w.number()?, w.count()?);
        w.spend(waits)?;
        let mut after = Vec::new();
        for _ in 0..waits {
            after.push(w.size()?);
        }
        out.push(Work { matrix, bytes, after });
    }
    Some(out)
}

/// The planner's predecessors of `ops`, or `None` where they are more than [`EDGES`] in all.
///
/// A few operations that many others read make a list for each of those, a quarter of all pairs at
/// worst, and the planner has no bound of its own. So it is asked about the first operations before
/// it is asked about all: the lists of a prefix are the same. Beside its control edges an operation
/// has at most the operations with bytes before it, and none if it has no bytes itself.
///
/// A wrong edge of `control` goes first: the planner refuses the whole list before it plans, and
/// names the first of them, however many predecessors there would be.
// TODO(rusty-bends-overhaul): no call of `predecessors` makes more than EDGES + FRESH predecessors
// beside the control edges.
fn listed(w: &mut Words, ops: &[Access], control: &[(usize, usize)]) -> Option<Result<Vec<Vec<usize>>, String>> {
    for &(before, behind) in control {
        if before >= behind || behind >= ops.len() {
            return Some(predecessors(ops, control));
        }
    }
    let (mut upto, mut busy) = (0, 0);
    loop {
        let mut fresh = 0;
        while upto < ops.len() {
            if !ops[upto].reads.is_empty() || !ops[upto].writes.is_empty() {
                // the first of a look always fits, since OPERATIONS is below FRESH
                if fresh + busy > FRESH {
                    break;
                }
                fresh += busy;
                busy += 1;
            }
            upto += 1;
        }
        let all = upto == ops.len();
        let after = if all {
            predecessors(ops, control)
        } else {
            let mut early = Vec::new();
            for &(before, behind) in control {
                if behind < upto {
                    early.push((before, behind));
                }
            }
            predecessors(&ops[..upto], &early)
        };
        if let Ok(lists) = &after {
            let mut n = 0;
            for list in lists {
                n += list.len();
            }
            if n > EDGES {
                w.large = Some(format!("too large: more than {EDGES} predecessors"));
                return None;
            }
        }
        if all {
            return Some(after);
        }
    }
}

fn waits(out: &mut String, after: &[Vec<usize>]) -> bool {
    for (at, list) in after.iter().enumerate() {
        if !waits_hold(list, at) {
            return false;
        }
        out.push_str(" [");
        numbers(out, list);
        out.push(']');
    }
    true
}

fn bounded_waits(out: &mut String, after: &[Vec<usize>]) -> bool {
    for (at, list) in after.iter().enumerate() {
        if !bounded_waits_hold(list, at) {
            return false;
        }
        out.push_str(" [");
        numbers(out, list);
        out.push(']');
    }
    true
}

/// ` order A,B,.. at P,Q,..` of an order and its places, or ` refused: ..` with the planner's words.
fn order_and_places(out: &mut String, order: Result<Vec<usize>, String>, work: &[Work]) -> bool {
    let order = match order {
        Ok(order) => order,
        Err(why) => {
            out.push_str(" refused: ");
            out.push_str(&why);
            return true;
        }
    };
    out.push_str(" order ");
    numbers(out, &order);
    match mapping(&order, work) {
        Ok(at) => {
            if !places_hold(&order, &at, work) {
                return false;
            }
            out.push_str(" at ");
            numbers(out, &at);
        }
        Err(why) => {
            out.push_str(" refused: ");
            out.push_str(&why);
        }
    }
    true
}

fn order(w: &mut Words) -> Option<String> {
    let mut ops = Vec::new();
    for _ in 0..w.operations()? {
        ops.push(access(w)?);
    }
    let control = edges(w)?;
    w.end()?;
    let mut out = String::from("order");
    match listed(w, &ops, &control)? {
        Ok(after) => {
            if !waits(&mut out, &after) {
                return Some(String::from(REFUSED));
            }
        }
        Err(why) => {
            out.push_str(" refused: ");
            out.push_str(&why);
        }
    }
    Some(out)
}

fn bound(w: &mut Words) -> Option<String> {
    let mut ops = Vec::new();
    for _ in 0..w.operations()? {
        ops.push(access(w)?);
    }
    let control = edges(w)?;
    w.end()?;
    let mut out = String::from("bound");
    for &(before, behind) in &control {
        if before >= behind || behind >= ops.len() {
            return match bounded_predecessors(&ops, &control) {
                Ok(_) => Some(String::from(REFUSED)),
                Err(why) => {
                    out.push_str(" refused: ");
                    out.push_str(&why);
                    Some(out)
                }
            };
        }
    }
    match listed(w, &ops, &control)? {
        Ok(after) => match repair_predecessors(&ops, &control, after) {
            Ok(after) => {
                if !bounded_waits(&mut out, &after) {
                    return Some(String::from(REFUSED));
                }
            }
            Err(why) => {
                out.push_str(" refused: ");
                out.push_str(&why);
            }
        },
        Err(why) => {
            out.push_str(" refused: ");
            out.push_str(&why);
        }
    }
    Some(out)
}

fn issued(w: &mut Words) -> Option<String> {
    let (weights, work) = (weights(w)?, works(w)?);
    w.end()?;
    let mut out = String::from("issue");
    if !order_and_places(&mut out, issue(&work, weights), &work) {
        return Some(String::from(REFUSED));
    }
    Some(out)
}

fn placed(w: &mut Words) -> Option<String> {
    let work = works(w)?;
    let mut order = Vec::new();
    for _ in 0..w.count()? {
        order.push(w.size()?);
    }
    w.end()?;
    let mut out = String::from("place");
    if !order_and_places(&mut out, Ok(order), &work) {
        return Some(String::from(REFUSED));
    }
    Some(out)
}

fn planned(w: &mut Words) -> Option<String> {
    let weights = weights(w)?;
    let (mut ops, mut kinds) = (Vec::new(), Vec::new());
    for _ in 0..w.operations()? {
        kinds.push((w.flag()?, w.number()?));
        ops.push(access(w)?);
    }
    let mut control = Vec::new();
    for _ in 0..w.count()? {
        let (from, to) = (w.size()?, w.size()?);
        // A group is a run of the operations. Any other range is no request, since the planner
        // adds to its start with no check.
        if from > to || to > ops.len() {
            return None;
        }
        // one chain edge for each operation of the group after its first MAX_WAITS
        w.spend((to - from).saturating_sub(MAX_WAITS))?;
        control.extend(chains(from..to));
    }
    control.extend(edges(w)?);
    w.end()?;
    let mut out = String::from("plan");
    let after = match listed(w, &ops, &control)? {
        Ok(after) => after,
        Err(why) => {
            out.push_str(" refused: ");
            out.push_str(&why);
            return Some(out);
        }
    };
    if !waits(&mut out, &after) {
        return Some(String::from(REFUSED));
    }
    let work: Vec<Work> = kinds.into_iter().zip(after).map(|((matrix, bytes), after)| Work { matrix, bytes, after }).collect();
    if !order_and_places(&mut out, issue(&work, weights), &work) {
        return Some(String::from(REFUSED));
    }
    Some(out)
}

/// The answer to one request.
pub(super) fn answer(line: &str) -> String {
    let mut w = Words { words: line.split_ascii_whitespace().collect(), next: 0, edges: 0, large: None };
    let answer = match w.word() {
        Some("tile") => tiles(&mut w, false),
        Some("walk") => tiles(&mut w, true),
        Some("order") => order(&mut w),
        Some("bound") => bound(&mut w),
        Some("issue") => issued(&mut w),
        Some("place") => placed(&mut w),
        Some("plan") => planned(&mut w),
        _ => None,
    };
    answer.or(w.large).unwrap_or_else(|| String::from("bad request"))
}

// What the native program proves of each answer before it writes it (`bounds.rt`). Rust has no such
// check: its tests compare its answers with those of the native program instead.

#[cfg(feature = "proved-bounds")]
fn tiles_hold(width: usize, capacity: usize, at: usize, len: usize, limit: usize, next: Submission) -> bool {
    use super::bounds;
    let (first, last) = (next.first, next.last());
    let rows = match next.second {
        Some(second) => {
            bounds::pair_holds(width, limit) && bounds::tile_holds(second.start, second.end, first.end, len, width, capacity)
        }
        None => width <= limit,
    };
    let read = match next.readout(len) {
        Some((buffer, row)) => {
            bounds::read_holds(row, last.start, last.end, len, width) && buffer == usize::from(next.second.is_some())
        }
        None => last.end < len,
    };
    rows && read && bounds::tile_holds(first.start, first.end, at, len, width, capacity)
}

#[cfg(not(feature = "proved-bounds"))]
fn tiles_hold(_: usize, _: usize, _: usize, _: usize, _: usize, _: Submission) -> bool {
    true
}

#[cfg(feature = "proved-bounds")]
fn waits_hold(list: &[usize], at: usize) -> bool {
    super::bounds::waits_hold(list, at)
}

#[cfg(not(feature = "proved-bounds"))]
fn waits_hold(_: &[usize], _: usize) -> bool {
    true
}

#[cfg(feature = "proved-bounds")]
fn bounded_waits_hold(list: &[usize], at: usize) -> bool {
    super::bounds::bounded_waits_hold(list, at)
}

#[cfg(not(feature = "proved-bounds"))]
fn bounded_waits_hold(_: &[usize], _: usize) -> bool {
    true
}

#[cfg(feature = "proved-bounds")]
fn places_hold(order: &[usize], at: &[usize], work: &[Work]) -> bool {
    let (mut before, mut behind) = (Vec::new(), Vec::new());
    for (i, node) in work.iter().enumerate() {
        for &p in &node.after {
            before.push(p);
            behind.push(i);
        }
    }
    super::bounds::places_hold(order, at) && super::bounds::edges_hold(&before, &behind, at)
}

#[cfg(not(feature = "proved-bounds"))]
fn places_hold(_: &[usize], _: &[usize], _: &[Work]) -> bool {
    true
}
