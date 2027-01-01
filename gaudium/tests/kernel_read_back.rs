//! Names every pinned kernel that both loads and stores one of its operands.
//!
//! A vector load of an address that the same launch has stored can bring the old bytes under load, and
//! the fence of the kernel language does not help (`docs/kernel-sim.md`). The simulator cannot show it.
//! A kernel whose source loads and stores the same operand must be in [`LOOKED_AT`], with the reason why
//! it never loads what it stored. The scan follows macros and helper functions, not addresses: two
//! operands that a program places at one address, or a tensor built from another, need a reader.
//! One such kernel is `gdn_prep_dec_gaudi2.c` with `GDN_SIDES`: it takes both sides of a layer's kept
//! rows as one operand under several names, loads a row of one side and stores to the other alone.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const LOOKED_AT: &[(&str, &str)] = &[
    ("attn_cols_exp", "loads each score before it stores the weight there (through COLS_OUT), and the eight scores of the next group, or of the last group again, before it stores this group"),
    ("attn_cols_fold", "loads a sum, then stores it, once each"),
    ("attn_merge", "stores the sums of a row behind every load of them"),
    ("attn_prep", "moves accepted rows forward to back: a source lies behind every earlier target"),
    ("df_ctx", "moves one row before it stores the new ones"),
    ("df_select", "one build stores, another loads"),
    ("df_topk", "one build stores, another loads"),
    ("direct_shortlist", "one build stores, another loads"),
    ("draft_groups", "one build stores, another loads"),
    ("draft_shortlist_head", "one build stores, another loads"),
    ("ds_bridge", "one build stores, another loads"),
    ("ds_tail", "one build stores, another loads"),
    ("dsa_idx_pack", "one build stores, another loads"),
    ("dsa_idx_stream", "stream_sel loads boundary buf vector and meta before storing; stream_pack loads all 32 pool vectors into VLM before any store"),
    ("gdn_chunks", "one build stores, another loads"),
    ("gdn_grid", "keeps what it stores in local memory; only the wide build, a comparator of the card test, loads its state back"),
    ("gdn_one", "loads each part of a state before it stores there, once each; another point may store the keys it loads, but of those only this row's lane changes, and it takes that lane from its own k; with GDN_SIDES it loads the row of one side of the conv state and stores to the other"),
    ("gdp_chunks", "one build stores, another loads"),
    ("gdp_grid", "loads committed slot and stores into the opposite slot; keeps intra-chunk rows in local memory"),
    ("gdp_prep", "with GDP_SIDES loads one conv side (as CS_IN) and stores into the opposite side alone"),
    ("gdp_prep_wide", "one build stores, another loads"),
    ("ik_conv", "takes the rows of its pass from their source, older ones from the ring"),
    ("moe_mme_gc", "one build stores, another loads"),
    ("moe_wave", "one build stores, another loads"),
    ("nc_wave_plan", "one build stores, another loads"),
    ("nc_wave_plan", "COUNT writes hist and the separate SUM launch reads it into a distinct prefix buffer"),
    ("qsa_gather_split", "one build stores, another loads"),
    ("qsa_prep", "takes the keys of its pass from their source, older ones from the cache"),
    ("samp", "one build stores, another loads"),
    ("v2_act_ops", "one build stores, another loads"),
];

type Names = BTreeSet<String>;
/// The parameters of a macro or function, and which of them it loads and stores.
type Helpers = BTreeMap<String, (Vec<String>, [Names; 2])>;

/// The arguments of the bracket that opens at `at`, and the place of its end.
fn arguments(s: &str, at: usize) -> (Vec<String>, usize) {
    let (mut out, mut depth, mut from) = (Vec::new(), 0, at + 1);
    for (i, c) in s.bytes().enumerate().skip(at) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth -= 1,
            _ => {}
        }
        if depth == 0 || depth == 1 && c == b',' {
            out.push(s[from..i].trim().to_string());
            from = i + 1;
        }
        if depth == 0 {
            return (out, i);
        }
    }
    (out, s.len())
}

/// Every `name(` of a text: the name and the place of its bracket.
fn calls(s: &str) -> impl Iterator<Item = (&str, usize)> {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    s.match_indices('(').filter_map(move |(at, _)| {
        let mut head = s[..at].trim_end();
        if head.ends_with('>') {
            head = head[..head.rfind('<')?].trim_end(); // a template's numbers
        }
        let name = &head[head.rfind(|c| !word(c)).map_or(0, |i| i + 1)..];
        (!name.is_empty()).then_some((name, at))
    })
}

fn uses(s: &str, helpers: &Helpers) -> [Names; 2] {
    let mut out = [Names::new(), Names::new()];
    for (name, at) in calls(s) {
        let args = || arguments(s, at).0;
        for (kind, set) in ["_ld_", "_st_"].iter().zip(&mut out) {
            let Some(i) = name.find(kind) else { continue };
            let rest = &name[i + 4..];
            if rest.starts_with("tnsr") {
                set.extend(args().get(1).cloned());
            } else if rest.starts_with('g') {
                let place = args().swap_remove(0);
                if let Some(i) = place.find("gen_addr") {
                    set.extend(place[i..].find('(').and_then(|b| arguments(&place, i + b).0.get(1).cloned()));
                }
            }
        }
        if let Some((params, used)) = helpers.get(name) {
            for (p, a) in params.iter().zip(args()) {
                for (set, used) in out.iter_mut().zip(used) {
                    if used.contains(p) {
                        set.insert(a.clone());
                    }
                }
            }
        }
    }
    out
}

/// A source with what it includes, without comments, each macro on one line.
fn text(dir: &Path, file: &str, seen: &mut Names) -> String {
    let Ok(raw) = fs::read_to_string(dir.join(file)) else { return String::new() }; // (the kernel language's own)
    if !seen.insert(file.to_string()) {
        return String::new();
    }
    let mut plain = String::new();
    let mut rest = raw.as_str();
    while let Some(i) = rest.find("/*") {
        plain += &rest[..i];
        rest = rest[i..].find("*/").map_or("", |e| &rest[i + e + 2..]);
    }
    plain += rest;
    let lines: Vec<&str> = plain.lines().map(|l| l.split("//").next().unwrap()).collect();
    let plain = lines.join("\n").replace("\\\n", " ");
    let mut out = String::new();
    for l in plain.lines() {
        match l.trim().strip_prefix("#include \"") {
            Some(name) => out += &text(dir, name.trim_end_matches('"'), seen),
            None => out = out + l + "\n",
        }
    }
    out
}

/// The operands that some build of `s` loads and some build stores.
fn both(s: &str) -> Names {
    let mut helpers = Helpers::new();
    // (a helper may use one that stands below it in the other branch of a build)
    for _ in 0..3 {
        let mut found = Vec::new();
        for l in s.lines().filter_map(|l| l.trim().strip_prefix("#define ")) {
            let Some(at) = l.find('(').filter(|&i| !l[..i].contains(' ')) else { continue };
            let (params, end) = arguments(l, at);
            found.push((l[..at].to_string(), params, l.get(end + 1..).unwrap_or("").to_string()));
        }
        for (name, at) in calls(s) {
            let (params, end) = arguments(s, at);
            let body = s.get(end + 1..).unwrap_or("");
            if name != "main" && params.iter().any(|p| p.starts_with("tensor ")) && body.trim_start().starts_with('{') {
                let open = end + 1 + body.find('{').unwrap();
                let params = params.iter().map(|p| p.rsplit(' ').next().unwrap().to_string()).collect();
                found.push((name.to_string(), params, s[open..arguments(s, open).1].to_string()));
            }
        }
        for (name, params, body) in found {
            let used = uses(&body, &helpers);
            let entry = helpers.entry(name).or_insert_with(|| (params.clone(), Default::default()));
            for (set, used) in entry.1.iter_mut().zip(used) {
                set.extend(used.into_iter().filter(|u| params.contains(u)));
            }
        }
    }
    let operands: Names = calls(s)
        .filter(|(name, _)| *name == "main")
        .flat_map(|(_, at)| arguments(s, at).0)
        // (a macro of a build may stand in front)
        .filter_map(|p| Some(p.rsplit_once("tensor ")?.1.trim().to_string()))
        .collect();
    // (a build may name an operand through a plain macro, `#define CS_IN cs`: a use of the name is a
    // use of every operand some build gives it)
    let word = |t: &str| !t.is_empty() && t.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_');
    let alias: Vec<(&str, &str)> = s
        .lines()
        .filter_map(|l| l.trim().strip_prefix("#define "))
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let (name, to) = (parts.next()?, parts.next()?);
            (parts.next().is_none() && word(name) && word(to)).then_some((name, to))
        })
        .collect();
    let named = |used: Names| -> Names {
        let through = used.iter().flat_map(|u| alias.iter().filter(move |(name, _)| name == u).map(|(_, to)| to.to_string()));
        through.chain(used.iter().cloned()).collect()
    };
    let [loads, stores] = uses(s, &helpers).map(named);
    loads.into_iter().filter(|x| stores.contains(x) && operands.contains(x)).collect()
}

#[test]
fn a_kernel_that_loads_an_operand_it_stores_was_looked_at() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../kernels/tpc");
    let list = fs::read_to_string(dir.join("direct_sources.txt")).unwrap();
    let sources: Names = list.lines().filter_map(|l| Some(l.strip_prefix("object ")?.split(' ').nth(1)?.to_string())).collect();
    assert!(sources.len() > 50);
    let mut left: Names = LOOKED_AT.iter().map(|(k, _)| k.to_string()).collect();
    let mut new = Vec::new();
    for file in &sources {
        let operands = both(&text(&dir, file, &mut Names::new()));
        if !operands.is_empty() && !left.remove(file.trim_end_matches("_gaudi2.c")) {
            new.push(format!("{file}: {operands:?}"));
        }
    }
    assert!(new.is_empty(), "these kernels load an operand that they store; look whether one launch loads what it stored: {new:#?}");
    assert!(left.is_empty(), "no longer needed in LOOKED_AT: {left:?}");
}

#[test]
fn the_scan_sees_through_macros_and_helpers() {
    const HELPERS: &str = "#define LD(t_) v_f32_ld_tnsr_b(c, t_)\nstatic inline void put(tensor o, int i) { v_f32_st_tnsr(c, o, x); }\n";
    let s = |body: &str| both(&format!("{HELPERS}void main(tensor a, tensor b, int n) {{ {body} }}"));
    let only = |x: &str| Names::from([x.to_string()]);
    assert_eq!(s("v_f32_ld_tnsr_b(c, a); v_f32_st_tnsr(c, b, x);"), Names::new());
    assert_eq!(s("v_f32_st_tnsr(c, b, x); LD(b);"), only("b"));
    assert_eq!(s("put(a, 1); s_f32_ld_g(gen_addr(((int5){0, 1}), a));"), only("a"));
    assert_eq!(s("v_f32_st_l_v(4, x); put(b, 0); LD(a);"), Names::new());
    // An operand under another name: a plain macro that one build points at the operand it stores.
    let named = |body: &str| both(&format!("#ifdef SIDES\n#define IN b\n#else\n#define IN a\n#endif\n{HELPERS}void main(tensor a, tensor b, int n) {{ {body} }}"));
    assert_eq!(named("v_f32_ld_tnsr_b(c, IN); v_f32_st_tnsr(c, b, x);"), only("b"));
    assert_eq!(named("LD(IN); put(b, 0);"), only("b"));
    assert_eq!(named("LD(IN); v_f32_st_l_v(4, x);"), Names::new());
}
