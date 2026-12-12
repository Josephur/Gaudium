//! Attribute a recorded K=0 trace to the **source** graph. Use MME interval
//! unions, never summed master/slave times or a throughput extrapolation.
use gaudium::engine::qwen4::direct::planner::DecodePlan;
use gaudium::synapse::profiler::{family_of, node_of_event};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
struct Event<'a> {
    start: u64,
    end: u64,
    engine: &'a str,
    name: &'a str,
}

// The profiler emits microseconds with three decimal places. Subtract in
// integer nanoseconds to avoid cancellation on long-running device clocks.
fn ns(v: &str) -> Result<u64> {
    let (whole, frac) = v.split_once('.').ok_or("missing fractional timestamp")?;
    if frac.len() != 3 || !frac.bytes().all(|x| x.is_ascii_digit()) {
        return Err("invalid timestamp".into());
    }
    let n = frac.parse::<u64>()?;
    Ok(whole
        .parse::<u64>()?
        .checked_mul(1000)
        .and_then(|x| x.checked_add(n))
        .ok_or("timestamp overflow")?)
}

fn parse(tsv: &str) -> Result<(Vec<Event<'_>>, Vec<usize>)> {
    let mut events = vec![];
    let mut starts = vec![];
    let mut prev = 0;
    let mut embedding = false;
    for line in tsv.lines() {
        let f: Vec<_> = line.splitn(6, '\t').collect();
        if f.len() != 6 || !matches!(f[2], "MME" | "TPC" | "DMA") {
            return Err("unexpected profile row".into());
        }
        let start = ns(f[0])?;
        let end = start.checked_add(ns(f[1])?).ok_or("invalid event extent")?;
        if start < prev {
            return Err("unordered profile".into());
        }
        prev = start;
        if f[2] != "DMA" {
            let embed = f[2] == "TPC" && f[5] == "embed";
            if embed && !embedding {
                starts.push(events.len());
            }
            if starts.is_empty() {
                return Err("partial first decode launch".into());
            }
            embedding = embed;
        }
        events.push(Event {
            start,
            end,
            engine: f[2],
            name: node_of_event(f[5]),
        });
    }
    if starts.is_empty() {
        return Err("no decode launches".into());
    }
    Ok((events, starts))
}

// DMA can cross a compute launch boundary. The longest outstanding
// transfer covers all other carry-in intervals at the new start.
fn carry_in<'a>(
    dma: &mut Option<Event<'a>>,
    previous: &[Event<'a>],
    start: u64,
) -> Option<Event<'a>> {
    for &e in previous {
        if e.engine == "DMA" && dma.is_none_or(|old| old.end < e.end) {
            *dma = Some(e);
        }
    }
    dma.filter(|e| e.end > start).map(|e| Event { start, ..e })
}

#[derive(Default)]
struct Union {
    end: u64,
    busy: u64,
}
impl Union {
    fn add(&mut self, e: &Event<'_>) {
        self.busy += e.end.saturating_sub(self.end.max(e.start));
        self.end = self.end.max(e.end);
    }
}

fn median(mut v: Vec<u64>) -> f64 {
    v.sort_unstable();
    (v[(v.len() - 1) / 2] as f64 + v[v.len() / 2] as f64) / 2000.0
}

// Compare the exact dependency segment replayed by --q4-direct-experts.
// Count unrelated device activity inside the interval when measuring idle.
fn expert_window(
    events: &[Event<'_>],
    carried: Option<Event<'_>>,
    reduction: bool,
) -> Result<[u64; 4]> {
    let is_mme = |e: &Event<'_>| {
        e.engine == "MME" && (e.name.starts_with("L0_mw_w12_") || e.name.starts_with("L0_mw_w3_"))
    };
    let is_tpc = |e: &Event<'_>| {
        e.engine == "TPC" && (e.name == "L0_mw_sw" || (reduction && e.name == "L0_mw_comb"))
    };
    let mut mme = Union::default();
    let mut tpc = Union::default();
    let mut names = BTreeSet::new();
    let mut start = u64::MAX;
    for e in events {
        if is_mme(e) {
            mme.add(e);
        } else if is_tpc(e) {
            tpc.add(e);
        } else {
            continue;
        }
        names.insert(e.name);
        start = start.min(e.start);
    }
    if names.len() != 17 + usize::from(reduction)
        || tpc.busy == 0
        || !(0..8).all(|i| {
            ["w12", "w3"]
                .iter()
                .all(|op| names.contains(format!("L0_mw_{op}_{i}").as_str()))
        })
    {
        return Err("incomplete layer-0 expert trace".into());
    }
    let end = mme.end.max(tpc.end);
    let mut all = Union::default();
    for &event in carried
        .iter()
        .chain(events)
        .take_while(|e| e.start < end)
        .filter(|e| e.end > start)
    {
        all.add(&Event {
            start: event.start.max(start),
            end: event.end.min(end),
            ..event
        });
    }
    Ok([end - start, mme.busy, tpc.busy, end - start - all.busy])
}

// HC nodes are interleaved with the attention and expert branches. The
// interval from the first to last HC operation spans nearly a whole step.
// Measure their union and the portion exposed after other work instead.
fn hc_unions<'a>(events: impl Iterator<Item = &'a Event<'a>>, total: u64) -> Result<[u64; 4]> {
    let mut names = BTreeSet::new();
    let mut mme = Union::default();
    let mut tpc = Union::default();
    let mut both = Union::default();
    let mut rest = Union::default();
    for e in events {
        if e.engine == "MME" && e.name.ends_with("_inj_gemm") {
            mme.add(e);
        } else if e.engine == "TPC"
            && ["_hc_norm", "_hc_comb_norm", "_hc_mix", "_ple_nk", "_ple_nc"]
                .iter()
                .any(|suffix| e.name.ends_with(suffix))
        {
            tpc.add(e);
        } else {
            rest.add(e);
            continue;
        }
        names.insert(e.name);
        both.add(e);
    }
    if names.len() != 245 {
        return Err("incomplete residual graph trace".into());
    }
    Ok([
        mme.busy,
        tpc.busy,
        both.busy,
        total.checked_sub(rest.busy).ok_or("invalid HC trace")?,
    ])
}

pub fn report(plan: &DecodePlan, path: &Path) -> Result<()> {
    let mut group = BTreeMap::new();
    for (name, a) in &plan.attention {
        let s = &a.shape;
        group.insert(
            name.as_str(),
            format!(
                "attention M{} K{} N{} B{} {}",
                s.m, s.k, s.n, s.batch, s.output
            ),
        );
    }
    for (name, s) in &plan.unsupported {
        group.insert(
            name.as_str(),
            format!(
                "uncovered M{} K{} N{} B{} {}",
                s.m, s.k, s.n, s.batch, s.output
            ),
        );
    }
    for tile in &plan.tiles {
        let kind = if tile.routed_slot.is_some() {
            "tiled routed"
        } else if tile.second.is_some() {
            "paired"
        } else if plan.hot.contains_key(&tile.weight) {
            "resident projections"
        } else if tile.weight.ends_with("_W_router") {
            "HBM-only routers"
        } else {
            "tiled dense"
        };
        group.insert(tile.node.as_str(), kind.to_string());
        if let Some((other, _)) = &tile.second {
            group.insert(other.as_str(), kind.to_string());
        }
    }
    let tsv = std::fs::read_to_string(path)?;
    let (events, mut starts) = parse(&tsv)?;
    let log = std::fs::read_to_string(path.with_extension("log"))?;
    let summary = log
        .split_once("[profile] window ")
        .ok_or("no profile window in companion log")?
        .1
        .lines()
        .next()
        .ok_or("empty window")?;
    if !summary.contains(&format!(" over {} launches ", starts.len()))
        || !summary.contains(&format!("; {} device events;", events.len()))
    {
        return Err("launch or event count differs from companion log".into());
    }
    starts.push(events.len());
    let mut times = BTreeMap::<String, Vec<u64>>::new();
    let mut alone = BTreeMap::<String, Vec<u64>>::new();
    let mut holes = BTreeMap::<(String, String), u64>::new();
    let mut dma = None;
    let mut last = 0;
    for range in starts.windows(2) {
        let raw = &events[range[0]..range[1]];
        let carried = carry_in(&mut dma, &events[last..range[0]], raw[0].start);
        last = range[0];
        let step = || carried.iter().chain(raw);
        let end = step()
            .filter(|e| e.engine != "DMA")
            .map(|e| e.end)
            .max()
            .unwrap();
        if range[1] < events.len() && end > events[range[1]].start {
            return Err("overlapping compute launches".into());
        }
        for (prefix, reduction) in [("L0 expert", false), ("L0 through sum", true)] {
            let window = expert_window(raw, carried, reduction)?;
            for (name, value) in ["span", "MME", "TPC", "idle"].into_iter().zip(window) {
                times
                    .entry(format!("{prefix} {name}"))
                    .or_default()
                    .push(value);
            }
        }
        let mut prev = &raw[0];
        let mut all = Union::default();
        let mut mme = Union::default();
        let mut seen = BTreeSet::new();
        let mut by_shape = BTreeMap::<&str, Union>::new();
        for e in step().take_while(|e| e.start < end) {
            if e.engine == "MME" {
                let key = group
                    .get(e.name)
                    .ok_or_else(|| format!("unknown MME node {}", e.name))?;
                seen.insert(e.name);
                by_shape.entry(key).or_default().add(e);
                mme.add(e);
            }
            if e.start > prev.end {
                *holes
                    .entry((family_of(prev.name), family_of(e.name)))
                    .or_default() += e.start - prev.end;
            }
            if e.end > prev.end {
                prev = e;
            }
            all.add(e);
        }
        if seen.len() != group.len() {
            return Err(format!("incomplete MME set: {} of {}", seen.len(), group.len()).into());
        }
        let span = end - raw[0].start;
        let idle = span - (all.busy - (all.end - end));
        for (name, value) in [("step", span), ("MME", mme.busy), ("idle", idle)] {
            times.entry(name.into()).or_default().push(value);
        }
        let hc = hc_unions(step().take_while(|e| e.start < end), all.busy)?;
        for (name, value) in ["HC MME", "HC TPC", "HC union", "HC exposed"]
            .into_iter()
            .zip(hc)
        {
            times.entry(name.into()).or_default().push(value);
        }
        for (shape, time) in by_shape {
            // Removing one class from the union leaves its exposed intervals.
            // This is observed overlap. It cannot predict a latency improvement.
            let mut rest = Union::default();
            for e in step().take_while(|e| e.start < end) {
                if e.engine != "MME" || group[e.name] != shape {
                    rest.add(e);
                }
            }
            alone
                .entry(shape.to_owned())
                .or_default()
                .push(all.busy - rest.busy);
            times.entry(shape.to_owned()).or_default().push(time.busy);
        }
    }
    println!(
        "Median µs over {} steps. Independent unions can overlap.",
        starts.len() - 1
    );
    for (key, v) in times {
        if let Some(exclusive) = alone.remove(&key) {
            println!("{:9.3}  {:9.3} alone  {key}", median(v), median(exclusive));
        } else {
            println!("{:9.3}  {key}", median(v));
        }
    }
    let mut gaps: Vec<_> = holes.into_iter().collect();
    gaps.sort_by_key(|&(_, v)| std::cmp::Reverse(v));
    println!("Largest adjacent gaps by aggregate family, mean µs per step");
    for ((a, b), v) in gaps.into_iter().take(10) {
        println!(
            "{:9.3}  {a} -> {b}",
            v as f64 / 1000.0 / (starts.len() - 1) as f64
        );
    }
    Ok(())
}

#[test]
fn overlapping_engines_and_partial_launches() {
    let (e,s)=parse("900000000000.123\t1.000\tTPC\t0\t0\tembed\n900000000000.124\t1.000\tTPC\t0\t1\tembed\n900000000000.200\t0.500\tMME\t0\t0\tn_bundle_0/op_1\n900000000002.000\t1.000\tTPC\t0\t0\tembed").unwrap();
    assert_eq!(s, [0, 3]);
    assert_eq!(e[2].name, "n");
    let mut u = Union::default();
    for x in &e {
        u.add(x);
    }
    assert_eq!(u.busy, 2001);
    assert!(parse("1.000\t1.000\tMME\t0\t0\tn").is_err());
    assert!(ns("2.1230").is_err());
}

#[test]
fn dma_can_span_multiple_launches() {
    let (e, _) = parse(concat!(
        "1.000\t8.000\tDMA\t0\t0\tcopy\n",
        "2.000\t1.000\tTPC\t0\t0\tembed\n",
        "3.000\t1.000\tDMA\t0\t0\tcopy2\n",
        "3.500\t1.000\tMME\t0\t0\top\n",
        "5.000\t1.000\tTPC\t0\t0\tembed",
    ))
    .unwrap();
    let mut dma = None;
    let first = carry_in(&mut dma, &e[..1], 2000).unwrap();
    assert_eq!((first.start, first.end), (2000, 9000));
    let second = carry_in(&mut dma, &e[1..4], 5000).unwrap();
    assert_eq!((second.start, second.end), (5000, 9000));
    assert!(carry_in(&mut dma, &e[4..], 9000).is_none());
}

#[test]
fn expert_window_clips_background_activity_and_requires_all_products() {
    let names: Vec<_> = ["w12", "w3"]
        .iter()
        .flat_map(|op| (0..8).map(move |i| format!("L0_mw_{op}_{i}")))
        .collect();
    let mut events = vec![Event {
        start: 0,
        end: 12,
        engine: "DMA",
        name: "upload",
    }];
    for (i, name) in names.iter().enumerate() {
        if i == 8 {
            events.push(Event {
                start: 21,
                end: 23,
                engine: "TPC",
                name: "L0_mw_sw",
            });
        }
        let start = 10 + i as u64 + if i >= 8 { 8 } else { 0 };
        events.push(Event {
            start,
            end: start + 2,
            engine: "MME",
            name,
        });
    }
    events.push(Event {
        start: 33,
        end: 100,
        engine: "DMA",
        name: "download",
    });
    assert_eq!(expert_window(&events, None, false).unwrap(), [25, 18, 2, 5]);
    let dma = Event {
        end: 22,
        ..events[0]
    };
    assert_eq!(
        expert_window(&events, Some(dma), false).unwrap(),
        [25, 18, 2, 3]
    );
    assert!(expert_window(&events[..16], None, false).is_err());
    assert!(expert_window(&events, None, true).is_err());
    events.push(Event {
        start: 37,
        end: 41,
        engine: "TPC",
        name: "L0_mw_comb",
    });
    assert_eq!(expert_window(&events, None, true).unwrap(), [31, 18, 6, 5]);
    assert_eq!(expert_window(&events, None, false).unwrap(), [25, 18, 2, 5]);
}

#[test]
fn hc_union_removes_overlap_with_unrelated_work() {
    let names: Vec<_> = (0..245)
        .map(|i| {
            if i < 80 {
                format!("L{i}_inj_gemm")
            } else {
                format!("L{i}_hc_mix")
            }
        })
        .collect();
    let mut events: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(i, name)| Event {
            start: i as u64,
            end: i as u64 + 2,
            engine: if i < 80 { "MME" } else { "TPC" },
            name,
        })
        .collect();
    events.push(Event {
        start: 244,
        end: 247,
        engine: "DMA",
        name: "copy",
    });
    assert_eq!(hc_unions(events.iter(), 247).unwrap(), [81, 166, 246, 244]);
    assert!(hc_unions(events[1..].iter(), 247).is_err());
}
