//! Portable, card-free decisions shared by the experiment runner and host tests.
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

pub const MIB: u64 = 1 << 20;
pub const MAX_VARIANTS: usize = 64;
pub const MAX_ROWS: usize = 1024;
pub const MAX_PREFIX: usize = 8192;
pub const MAX_PREFILL: usize = 8192;
pub const STEP_ROWS: u32 = 16;

// TODO(rusty-bends-overhaul): every GDP block has two disjoint convolution sides wide enough for a full writing step.
pub fn check_ring(slots: u32, conv_bytes: u64, slot_bytes: u64) -> Result<(), String> {
    if slots != 2
        || slot_bytes == 0
        || slot_bytes.checked_mul(2 * u64::from(STEP_ROWS)) != Some(conv_bytes)
    {
        return Err("Rapid requires two GDP state slots and a two-sided convolution ring".into());
    }
    Ok(())
}

#[test]
fn writing_has_both_convolution_sides() {
    assert!(check_ring(2, 32 * 128, 128).is_ok());
    assert!(check_ring(1, 128, 128).is_err());
    assert!(check_ring(2, 16 * 128, 128).is_err());
    assert!(check_ring(2, 0, 0).is_err());
    assert!(check_ring(2, 0, 1 << 59).is_err());
}

// TODO(rusty-bends-overhaul): extra work space fits after all existing reservations and leaves a safety margin.
pub fn extra_scratch(free: u64, request: Option<u64>) -> Result<u64, String> {
    let safe = free.saturating_sub(256 * MIB) / MIB;
    let mib = request.unwrap_or_else(|| (safe / 8).min(128));
    if mib > safe {
        return Err(format!("requested {mib} MiB extra, at most {safe} MiB fits with the safety margin. Use --reserve-mib auto"));
    }
    Ok(mib * MIB)
}

// TODO(rusty-bends-overhaul): a round's own sample count obeys the same 2..=20 bound as the session's.
pub fn samples(raw: &str) -> Result<usize, String> {
    let digits = raw.strip_suffix('\n').unwrap_or(raw);
    digits
        .parse()
        .ok()
        .filter(|n| (2..=20).contains(n) && digits.bytes().all(|c| c.is_ascii_digit()))
        .ok_or_else(|| format!("samples must be one integer from 2 to 20, got {raw:?}"))
}

#[test]
fn a_round_can_set_its_own_bounded_sample_count() {
    assert_eq!(samples("2"), Ok(2));
    assert_eq!(samples("20\n"), Ok(20));
    for bad in [
        "", "\n", "1", "21", "+3", " 3", "3 ", "3\n\n", "3 4", "3.0", "-3",
    ] {
        assert!(samples(bad).is_err(), "{bad:?}");
    }
}

/// Compare the last two triples so an isolated slow start cannot set the baseline.
pub fn steady(ns: &[u128]) -> bool {
    if ns.len() < 6 {
        return false;
    }
    let middle = |x: &[u128]| {
        let mut a = [x[0], x[1], x[2]];
        a.sort_unstable();
        a[1]
    };
    let last = &ns[ns.len() - 6..];
    let (a, b) = (middle(&last[..3]), middle(&last[3..]));
    a.abs_diff(b) <= a.min(b) / 100
}

#[test]
fn warm_up_checks_two_successive_medians() {
    assert!(!steady(&[100, 100, 100]));
    assert!(!steady(&[120, 110, 109, 105, 101, 100]));
    assert!(steady(&[120, 110, 109, 105, 101, 100, 101, 100, 500]));
    assert!(steady(&[100, 100, 100, 101, 101, 101]));
}

/// Whether the candidates of a round end inside the lease, judged from the wall time of one
/// of the round's own control arms. Every candidate is followed by a control, and a first
/// bind of new code is slower than a rebind, hence the margin. Returns the seconds needed
/// and the seconds left when the round does not fit.
// TODO(rusty-bends-overhaul): a round starts its candidates only when its projection ends inside the lease.
pub fn round_fits(arm_us: u128, trials: usize, left_s: u64) -> Result<(), (u64, u64)> {
    let us = arm_us
        .saturating_mul(2 * trials as u128)
        .saturating_mul(115)
        / 100;
    let need = u64::try_from(us.div_ceil(1_000_000)).unwrap_or(u64::MAX);
    if need > left_s {
        return Err((need, left_s));
    }
    Ok(())
}

#[test]
fn a_round_starts_only_when_its_projection_fits_the_lease() {
    // Ten candidates and ten controls of 2 s each, plus 15 %: 46 s.
    assert_eq!(round_fits(2_000_000, 10, 46), Ok(()));
    assert_eq!(round_fits(2_000_000, 10, 45), Err((46, 45)));
    assert_eq!(round_fits(1, 1, 0), Err((1, 0)));
    assert_eq!(round_fits(0, 64, 0), Ok(()));
    assert_eq!(
        round_fits(u128::MAX, 64, u64::MAX - 1),
        Err((u64::MAX, u64::MAX - 1))
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kernel {
    pub file: String,
    pub pin: [u8; 48],
}

/// The switches a line leaves as the engine resolved them for this session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inherit {
    pub chain: bool,
    pub time: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Trial {
    pub id: String,
    pub phase: Phase,
    pub prefix: usize,
    pub rows: usize,
    pub tile: usize,
    pub pipeline: Option<usize>,
    pub chain: bool,
    pub merge: bool,
    pub time: bool,
    /// None for a line of the older form, which names every switch.
    pub inherit: Option<Inherit>,
    pub weights: Weights,
    pub kernels: Vec<Kernel>,
    pub orders: Option<String>,
}

fn number(s: &str) -> Result<usize, String> {
    s.parse()
        .map_err(|_| format!("expected a nonnegative integer, got {s:?}"))
}
fn flag(s: &str) -> Result<bool, String> {
    match s {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err(format!("expected 0 or 1, got {s:?}")),
    }
}

/// Chain, merge and time. `-` in the column of the lost merge switch marks a line that may leave
/// the other two to the engine with `-`. A line without that mark means what it always did.
// TODO(rusty-bends-overhaul): a two-valued line parses as before, and an inherited switch is never read as a named one.
fn switches(fields: [&str; 3]) -> Result<([bool; 3], Option<Inherit>), String> {
    let [chain, merge, time] = fields;
    if merge != "-" {
        return Ok(([flag(chain)?, flag(merge)?, flag(time)?], None));
    }
    let named = |s| if s == "-" { Ok(false) } else { flag(s) };
    let inherit = Inherit {
        chain: chain == "-",
        time: time == "-",
    };
    Ok(([named(chain)?, false, named(time)?], Some(inherit)))
}

fn ident(s: &str) -> bool {
    (1..=80).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

impl Trial {
    // TODO(rusty-bends-overhaul): the entire replay interval belongs to the real prompt and to the allocated context.
    pub fn check_input(&self, available: usize, context: u64) -> Result<(), String> {
        let end = self
            .prefix
            .checked_add(self.rows)
            .ok_or("token interval overflow")?;
        if end as u64 > context {
            return Err(format!("need {end} positions, context is {context}. Increase --context or reduce --prefix or --rows"));
        }
        if end > available {
            return Err(format!("need {end} tokens, prompt has {available}. Reduce --prefix or --rows, or start a new run with --prompt ab"));
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): in-flight tiles never exceed the granted stages or the number of complete prompt tiles.
    pub fn depth(&self, cards: usize) -> Result<usize, String> {
        let limit = cards.min(self.rows / self.tile);
        let depth = self.pipeline.unwrap_or(limit);
        if depth == 0 || depth > limit {
            return Err(format!("{} needs a pipeline depth in 1..={limit}", self.id));
        }
        Ok(depth)
    }

    /// The control of a round without a baseline: the engine's own program, or for lines of the
    /// older form the program with every switch off.
    pub fn control(&self) -> Self {
        Self {
            id: "control".into(),
            tile: self.rows.min(MAX_ROWS),
            pipeline: None,
            chain: false,
            merge: false,
            time: false,
            inherit: self.inherit.map(|_| Inherit {
                chain: true,
                time: true,
            }),
            weights: Weights::default(),
            kernels: Vec::new(),
            orders: None,
            ..self.clone()
        }
    }

    /// A captured schedule names the graphs of one program, so nothing else may differ from it.
    // TODO(rusty-bends-overhaul): orders bind only to the program they were captured from, its flags, tile and depth included.
    pub fn follows(&self, control: &Self, same_depth: bool) -> Result<(), String> {
        let shape = |t: &Self| (t.tile, t.chain, t.merge, t.time, t.inherit);
        if self.orders.is_some() && !(same_depth && shape(self) == shape(control)) {
            return Err(format!(
                "{}: a captured schedule requires this round's control, with its flags, tile and depth",
                self.id
            ));
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): all variants use the same bounded, aligned prompt and write at most one planned step or tile at once.
    pub fn parse(line: &str) -> Result<Self, String> {
        let parts: Vec<_> = line.split('\t').collect();
        let [id, phase, prefix, rows, tile, chain, merge, time, scores, file, digest, extra @ ..] =
            parts.as_slice()
        else {
            return Err("bad Rapid record. Regenerate with tools/rapid plan".into());
        };
        if !ident(id) {
            return Err(format!("invalid trial name {id:?}"));
        }
        let (prefix, rows, tile) = (number(prefix)?, number(rows)?, number(tile)?);
        let ([chain, merge, time], inherit) = switches([chain, merge, time])?;
        if prefix > MAX_PREFIX || !prefix.is_multiple_of(32) {
            return Err("prefix must be 0..8192, in multiples of 32".into());
        }
        let phase = match *phase {
            "prefill"
                if (32..=MAX_PREFILL).contains(&rows)
                    && (rows <= MAX_ROWS || rows.is_multiple_of(MAX_ROWS))
                    && (32..=rows.min(MAX_ROWS)).contains(&tile)
                    && tile.is_multiple_of(32)
                    && rows.is_multiple_of(tile) =>
            {
                Phase::Prefill
            }
            "decode"
                if (1..=STEP_ROWS as usize).contains(&rows) && tile == rows && !chain && !merge =>
            {
                Phase::Decode
            }
            _ => {
                return Err(format!(
                    "{id} has unsupported phase, width, grouping or tile"
                ))
            }
        };
        let weights = Weights::parse(scores)?;
        let (extra, pipeline) = match extra {
            [_entry, depth] if phase == Phase::Prefill => {
                let n = number(depth)?;
                if n == 0 || n > (rows / tile).min(8) {
                    return Err("pipeline must fit the number of prefill tiles and workers".into());
                }
                (&extra[..1], Some(n))
            }
            _ => (extra, None),
        };
        let orders = match extra {
            [] | ["-"] => None,
            [hash] if is_pin(hash) && weights == Weights::default() => Some((*hash).to_owned()),
            _ => return Err("a captured schedule needs its pin and no priority weights".into()),
        };
        let mut kernels = Vec::new();
        if (*file, *digest) != ("-", "-") {
            let mut targets = BTreeSet::new();
            let files = file.split(',').collect::<Vec<_>>();
            let pins = digest.split(',').collect::<Vec<_>>();
            if files.len() != pins.len() || files.len() > 16 {
                return Err(
                    "expected 1..16 distinct kernel targets and a text pin for each".into(),
                );
            }
            for (file, s) in files.into_iter().zip(pins) {
                if !ident(file)
                    || !file.ends_with(".o")
                    || !targets.insert(file)
                    || s.len() != 96
                    || !s.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    return Err(format!(
                        "{id} needs distinct kernel filenames with exact SHA-384 text pins"
                    ));
                }
                let mut pin = [0; 48];
                for (i, byte) in pin.iter_mut().enumerate() {
                    *byte =
                        u8::from_str_radix(&s[2 * i..2 * i + 2], 16).map_err(|e| e.to_string())?;
                }
                kernels.push(Kernel {
                    file: file.into(),
                    pin,
                });
            }
        }
        Ok(Self {
            id: (*id).into(),
            phase,
            prefix,
            rows,
            tile,
            pipeline,
            chain,
            merge,
            time,
            inherit,
            weights,
            orders,
            kernels,
        })
    }
}

/// The candidates of a round that measures against the engine's default program.
pub fn batch(s: &str) -> Result<Vec<Trial>, String> {
    let trials = trials(s)?;
    let control = trials[0].control();
    for t in &trials {
        t.follows(&control, t.pipeline.is_none())?;
    }
    Ok(trials)
}

// TODO(rusty-bends-overhaul): malformed or mixed workloads fail before a round can consume card time.
pub fn trials(s: &str) -> Result<Vec<Trial>, String> {
    if s.len() > 262144 {
        return Err("Rapid plan exceeds 256 KiB".into());
    }
    let trials: Vec<_> = s.lines().map(Trial::parse).collect::<Result<_, _>>()?;
    if !(1..=MAX_VARIANTS).contains(&trials.len()) {
        return Err(format!("need 1..{MAX_VARIANTS} variants in a batch"));
    }
    let mut ids = BTreeSet::new();
    for t in &trials {
        if t.id == "control" {
            return Err("the name control is reserved for the round's baseline file".into());
        }
        if t.control() != trials[0].control() || !ids.insert(&t.id) {
            return Err(format!(
                "{} repeats a name or changes phase, prefix, rows or the form of its line. Use a separate batch",
                t.id
            ));
        }
    }
    Ok(trials)
}

/// Priorities of ready operations. Zero keeps the engine's original order.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights(pub [i32; 6]);

impl Weights {
    fn parse(s: &str) -> Result<Self, String> {
        let v: Vec<_> = s
            .split(',')
            .map(|x| x.parse::<i32>().map_err(|_| "invalid priority"))
            .collect::<Result<_, _>>()?;
        if v.len() != 6 || v.iter().any(|&w| !(-1024..=1024).contains(&w)) {
            return Err("need six integer priorities between -1024 and 1024".into());
        }
        Ok(Self(v.try_into().map_err(|_| "priority length")?))
    }
}

#[derive(Clone, Debug)]
pub struct Work {
    pub matrix: bool,
    pub bytes: u64,
    pub after: Vec<usize>,
}

fn is_pin(s: &str) -> bool {
    s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Canonical shape and complete edges only. Never export addresses or tensor contents.
pub fn describe(work: &[Work]) -> String {
    let mut out = String::new();
    for (i, w) in work.iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        out.push(if w.matrix { 'M' } else { 'V' });
        let _ = write!(out, "{}", w.bytes);
        for p in &w.after {
            let _ = write!(out, ",{p}");
        }
    }
    out
}

pub type Orders = BTreeMap<String, Vec<usize>>;

// TODO(rusty-bends-overhaul): a supplied order has no repeated shape, target or index and must also pass mapping against the real edges.
pub fn orders(data: &str) -> Result<Orders, String> {
    let mut orders = Orders::new();
    for line in data.lines() {
        let (hash, seq) = line.split_once('\t').ok_or("malformed order")?;
        if !is_pin(hash) {
            return Err("invalid graph digest".into());
        }
        let v = seq.split(',').map(number).collect::<Result<Vec<_>, _>>()?;
        if v.len() > 65536
            || v.iter().any(|&i| i >= v.len())
            || v.iter().copied().collect::<BTreeSet<_>>().len() != v.len()
        {
            return Err("order is not a permutation".into());
        }
        if orders.insert(hash.to_owned(), v).is_some() {
            return Err("repeated graph".into());
        }
    }
    if orders.is_empty() {
        return Err("empty graph script".into());
    }
    Ok(orders)
}

/// Topological sort, prioritising matrix work, downstream depth, fanout,
/// matrix size, issue position and staying on the same engine respectively.
// TODO(rusty-bends-overhaul): each original index is issued once after every predecessor, regardless of score.
pub fn issue(work: &[Work], weights: Weights) -> Result<Vec<usize>, String> {
    let n = work.len();
    let mut children = vec![Vec::new(); n];
    let mut left = Vec::with_capacity(n);
    let mut depth = vec![0i64; n];
    let mut ready = BTreeSet::new();
    for (i, node) in work.iter().enumerate().rev() {
        let mut parents = BTreeSet::new();
        for &p in &node.after {
            if p >= i || !parents.insert(p) {
                return Err(format!("invalid edge {p} -> {i}"));
            }
            children[p].push(i);
            depth[p] = depth[p].max(depth[i] + 1);
        }
        if node.after.is_empty() {
            ready.insert(i);
        }
    }
    left.extend(work.iter().map(|w| w.after.len()));
    let [matrix, critical, fan, size, position, locality] = weights.0.map(i64::from);
    let priority: Vec<_> = work
        .iter()
        .enumerate()
        .map(|(i, w)| {
            matrix * i64::from(w.matrix)
                + critical * depth[i]
                + fan * children[i].len() as i64
                + size * i64::from(w.bytes.max(1).ilog2())
                + position * i as i64
        })
        .collect();
    let mut out = Vec::with_capacity(n);
    let mut last = None;
    while let Some(&i) = ready.iter().max_by_key(|&&j| {
        (
            priority[j] + locality * i64::from(last == Some(work[j].matrix)),
            std::cmp::Reverse(j),
        )
    }) {
        ready.remove(&i);
        last = Some(work[i].matrix);
        out.push(i);
        for &c in &children[i] {
            left[c] -= 1;
            if left[c] == 0 {
                ready.insert(c);
            }
        }
    }
    if out.len() != n {
        return Err("incomplete schedule".into());
    }
    Ok(out)
}

// TODO(rusty-bends-overhaul): changing issue order preserves the complete edge set and refuses omissions or duplications.
pub fn mapping(order: &[usize], work: &[Work]) -> Result<Vec<usize>, String> {
    let mut at = vec![usize::MAX; work.len()];
    if order.len() != work.len() {
        return Err("wrong schedule length".into());
    }
    for (new, &old) in order.iter().enumerate() {
        if old >= at.len()
            || at[old] != usize::MAX
            || work[old]
                .after
                .iter()
                .any(|&p| at.get(p).is_none_or(|&x| x >= new))
        {
            return Err(format!("invalid issue at {new}, source {old}"));
        }
        at[old] = new;
    }
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    const GOOD: &str = "test\tprefill\t0\t256\t128\t1\t0\t0\t0,-1,2,0,0,0\t-\t-";
    #[test]
    fn memory_never_borrows_from_base_or_guard() {
        assert_eq!(extra_scratch(5 * MIB, None), Ok(0));
        assert_eq!(extra_scratch(1280 * MIB, None), Ok(128 * MIB));
        assert_eq!(extra_scratch(272 * MIB, None), Ok(2 * MIB));
        assert!(extra_scratch(272 * MIB, Some(17)).is_err());
        assert!(extra_scratch(u64::MAX, Some(u64::MAX)).is_err());
    }
    #[test]
    fn bounds_phase_and_names() {
        assert!(batch(GOOD).is_ok());
        let decode = "d\tdecode\t128\t1\t1\t0\t0\t1\t0,0,0,0,0,0\t-\t-";
        assert!(batch(decode).is_ok());
        for bad in [
            String::new(),
            GOOD.replace("128", "96"),
            GOOD.replace("256", "16384"),
            GOOD.replace("256", "1536"),
            GOOD.replace("test", "control"),
            GOOD.replace("-1", "1025"),
            GOOD.replace("-\t-", "../a.o\tab"),
            decode.replace("128", "99999"),
            decode.replace("128", "3"),
            format!("{GOOD}\n{GOOD}"),
            format!("{GOOD}\n{decode}"),
            format!("{GOOD}\n").repeat(MAX_VARIANTS + 1),
        ] {
            assert!(batch(&bad).is_err(), "{bad:?}");
        }
        let k = batch(&GOOD.replace("-\t-", &format!("test.o\t{}", "0a".repeat(48)))).unwrap();
        assert_eq!(k[0].kernels[0].pin, [10; 48]);
        assert!(k[0].control().kernels.is_empty());
        let pins = format!("{},{}", "0a".repeat(48), "0b".repeat(48));
        let multi = GOOD.replace("-\t-", &format!("a.o,b.o\t{pins}"));
        assert_eq!(batch(&multi).unwrap()[0].kernels.len(), 2);
        assert!(batch(&multi.replace("a.o,b.o", "a.o,a.o")).is_err());
        assert!(batch(&multi.replace("a.o,b.o", "a.o")).is_err());
        assert_eq!(k[0].control().tile, 256);
    }
    #[test]
    fn a_line_inherits_only_what_it_leaves_open() {
        let with = |flags: &str| GOOD.replace("1\t0\t0", flags);
        let parse = |flags: &str| Trial::parse(&with(flags));
        for bits in 0..4 {
            let (chain, time) = (bits & 1 == 1, bits & 2 == 2);
            let line = format!("{}\t0\t{}", u8::from(chain), u8::from(time));
            let t = parse(&line).unwrap();
            assert_eq!(
                (t.chain, t.merge, t.time, t.inherit),
                (chain, false, time, None)
            );
            let c = t.control();
            assert_eq!((c.chain, c.time, c.inherit), (false, false, None));
        }
        let all = Inherit {
            chain: true,
            time: true,
        };
        for (flags, named, inherit) in [
            ("-\t-\t-", (false, false), (true, true)),
            ("1\t-\t-", (true, false), (false, true)),
            ("0\t-\t-", (false, false), (false, true)),
            ("-\t-\t1", (false, true), (true, false)),
            ("1\t-\t0", (true, false), (false, false)),
        ] {
            let t = parse(flags).unwrap();
            let open = t.inherit.unwrap();
            assert_eq!((t.chain, t.time), named, "{flags}");
            assert_eq!((open.chain, open.time), inherit, "{flags}");
            assert_eq!(t.control().inherit, Some(all), "{flags}");
        }
        for bad in [
            "-\t0\t0", "0\t0\t-", "-\t1\t-", "2\t-\t-", "\t-\t-", "-\t--\t-",
        ] {
            assert!(parse(bad).is_err(), "{bad:?}");
        }
        // One round has one control, so its lines have one form.
        let mixed = format!("{GOOD}\n{}", with("1\t-\t0").replace("test", "b"));
        assert!(batch(&mixed).unwrap_err().contains("form"));
        let decode = "d\tdecode\t128\t1\t1\t-\t-\t1\t0,0,0,0,0,0\t-\t-";
        assert!(batch(decode).is_ok());
        assert!(batch(&decode.replace("1\t-\t-\t1", "1\t1\t-\t1")).is_err());
    }
    #[test]
    fn explicit_schedules_are_bound_to_complete_graphs() {
        let hash = "01".repeat(48);
        let work = vec![
            Work {
                matrix: false,
                bytes: 0,
                after: vec![],
            },
            Work {
                matrix: true,
                bytes: 128,
                after: vec![0],
            },
        ];
        assert_eq!(describe(&work), "V0;M128,0");
        assert_eq!(orders(&format!("{hash}\t0,1")).unwrap()[&hash], vec![0, 1]);
        assert!(mapping(&[1, 0], &work).is_err());
        for bad in ["1,1", "0,2", "-1,0", "0,"] {
            assert!(orders(&format!("{hash}\t{bad}")).is_err());
        }
        assert!(orders(&format!("{hash}\t0\n{hash}\t0")).is_err());
        assert!(orders("bad\t0").is_err());
        assert!(batch(&format!("{GOOD}\t{hash}")).is_err());
        let plain = GOOD.replace("0,-1,2", "0,0,0");
        assert!(batch(&format!("{plain}\t{hash}")).is_err());
        let base = plain.replace("128\t1", "256\t0");
        assert!(batch(&format!("{base}\t{hash}")).is_ok());
        for flag in ["1\t0\t0", "0\t1\t0", "0\t0\t1"] {
            let changed = base.replacen("0\t0\t0", flag, 1);
            assert!(batch(&format!("{changed}\t{hash}")).is_err());
        }
    }

    #[test]
    fn actual_prompt_context_and_pipeline_are_distinct_limits() {
        let full = GOOD.replace("256\t128", "8192\t1024");
        let control = batch(&full).unwrap()[0].control();
        assert_eq!(control.tile, 1024);
        assert_eq!(control.depth(4), Ok(4));
        assert_eq!(control.depth(8), Ok(8));
        assert_eq!(control.depth(1), Ok(1));
        assert!(control.check_input(8192, 8192).is_ok());
        assert!(control
            .check_input(8192, 4096)
            .unwrap_err()
            .contains("--context"));
        let err = control.check_input(8177, 16384).unwrap_err();
        assert!(err.contains("--prompt ab") && !err.contains("--context"));
        let two = &batch(&format!("{full}\t-\t2")).unwrap()[0];
        assert_eq!(two.depth(4), Ok(2));
        assert!(two.depth(1).is_err());
        assert_eq!(two.control(), control);
        assert!(batch(&format!("{full}\t-\t9")).is_err());
        assert!(batch(&format!("{GOOD}\t-\t3")).is_err());
        assert!(batch(&format!("{full}\t-\t0")).is_err());
        assert!(batch(&full.replace("1024", "2048")).is_err());
    }
    #[test]
    fn preserve_every_edge_and_refuse_bad_input() {
        let mut w: Vec<_> = (0..160)
            .map(|i| Work {
                matrix: i % 2 == 1,
                bytes: 100 * i as u64,
                after: (0..i).filter(|p| (p * 19 + i * 17) % 37 == 0).collect(),
            })
            .collect();
        for v in -10..=10 {
            let order = issue(&w, Weights([v, 3, -v, 6, 1, v])).unwrap();
            assert!(mapping(&order, &w).is_ok());
        }
        assert_eq!(
            issue(&w, Weights::default()).unwrap(),
            (0..w.len()).collect::<Vec<_>>()
        );
        assert!(mapping(&[0], &w).is_err());
        assert!(mapping(&vec![0; w.len()], &w).is_err());
        assert!(mapping(&(0..w.len()).rev().collect::<Vec<_>>(), &w).is_err());
        w[0].after = vec![3];
        assert!(issue(&w, Weights::default()).is_err());
        w[0].after.clear();
        w[3].after = vec![2, 2];
        assert!(issue(&w, Weights::default()).is_err());
    }
}
