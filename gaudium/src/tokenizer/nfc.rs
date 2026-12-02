//! Unicode NFC normalization (canonical decomposition, canonical ordering, canonical composition),
//! for `tokenizer.json` files whose normalizer is `NFC`. The tables (`nfc_tables.rs`) are generated
//! by `tests/data/tokenizer/make_nfc_tables.py` and checked there against the reference library.

use std::borrow::Cow;

use super::nfc_tables::{CCC, COMP, DECOMP};

const S_BASE: u32 = 0xAC00;
const L_BASE: u32 = 0x1100;
const V_BASE: u32 = 0x1161;
const T_BASE: u32 = 0x11A7;
const L_COUNT: u32 = 19;
const V_COUNT: u32 = 21;
const T_COUNT: u32 = 28;
const N_COUNT: u32 = V_COUNT * T_COUNT;
const S_COUNT: u32 = L_COUNT * N_COUNT;

/// The lowest code point any table names: text below it is already NFC.
const FIRST: u32 = 0x300;

fn ccc(c: u32) -> u8 {
    CCC.binary_search_by_key(&c, |e| e.0).map_or(0, |i| CCC[i].1)
}

fn decompose(c: u32, out: &mut Vec<u32>) {
    if (S_BASE..S_BASE + S_COUNT).contains(&c) {
        let s = c - S_BASE;
        out.push(L_BASE + s / N_COUNT);
        out.push(V_BASE + (s % N_COUNT) / T_COUNT);
        if s % T_COUNT != 0 {
            out.push(T_BASE + s % T_COUNT);
        }
        return;
    }
    match DECOMP.binary_search_by_key(&c, |e| e.0) {
        Ok(i) => {
            let (_, a, b) = DECOMP[i];
            decompose(a, out);
            if b != 0 {
                decompose(b, out);
            }
        }
        Err(_) => out.push(c),
    }
}

fn compose(a: u32, b: u32) -> Option<u32> {
    // Hangul: L + V, then LV + T
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return Some(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && (a - S_BASE) % T_COUNT == 0
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return Some(a + (b - T_BASE));
    }
    COMP.binary_search_by(|e| (e.0, e.1).cmp(&(a, b)))
        .ok()
        .map(|i| COMP[i].2)
}

/// `text` in NFC (borrowed when it already is, as all text below U+0300 is).
pub(super) fn nfc(text: &str) -> Cow<'_, str> {
    if text.chars().all(|c| (c as u32) < FIRST) {
        return Cow::Borrowed(text);
    }
    // canonical decomposition
    let mut cps: Vec<u32> = Vec::with_capacity(text.len());
    for c in text.chars() {
        decompose(c as u32, &mut cps);
    }
    // canonical ordering: a run of non-starters sorted by class, stably
    let classes: Vec<u8> = cps.iter().map(|&c| ccc(c)).collect();
    let mut cc = classes;
    let mut i = 0;
    while i < cps.len() {
        if cc[i] == 0 {
            i += 1;
            continue;
        }
        let start = i;
        while i < cps.len() && cc[i] != 0 {
            i += 1;
        }
        let mut run: Vec<(u8, u32)> = cc[start..i].iter().copied().zip(cps[start..i].iter().copied()).collect();
        run.sort_by_key(|e| e.0);
        for (k, (c, p)) in run.into_iter().enumerate() {
            cc[start + k] = c;
            cps[start + k] = p;
        }
    }
    // canonical composition
    let mut out: Vec<u32> = Vec::with_capacity(cps.len());
    let mut out_cc: Vec<u8> = Vec::with_capacity(cps.len());
    let mut starter: Option<usize> = None;
    for (&c, &k) in cps.iter().zip(&cc) {
        if let Some(s) = starter {
            // blocked when a character between the starter and this one has class 0 or >= k
            let last = *out_cc.last().unwrap();
            let blocked = out.len() - 1 > s && (last == 0 || last >= k);
            if !blocked {
                if let Some(x) = compose(out[s], c) {
                    out[s] = x;
                    continue;
                }
            }
        }
        if k == 0 {
            starter = Some(out.len());
        }
        out.push(c);
        out_cc.push(k);
    }
    Cow::Owned(out.into_iter().filter_map(char::from_u32).collect())
}

#[cfg(test)]
mod tests {
    use super::nfc;

    #[test]
    fn composes_decomposed_text_and_leaves_composed_text_alone() {
        assert_eq!(nfc("e\u{301}"), "\u{e9}");
        assert_eq!(nfc("a\u{308}"), "\u{e4}");
        assert_eq!(nfc("\u{e9}"), "\u{e9}");
        assert!(matches!(nfc("plain ASCII"), std::borrow::Cow::Borrowed(_)));
        // canonical ordering: dot below (220) before the acute (230) whatever the order given
        assert_eq!(nfc("q\u{301}\u{323}"), nfc("q\u{323}\u{301}"));
        // Hangul syllables compose algorithmically
        assert_eq!(nfc("\u{1100}\u{1161}\u{11a8}"), "\u{ac01}");
        // a singleton decomposition (Angstrom sign) normalizes to its target
        assert_eq!(nfc("\u{212b}"), "\u{c5}");
        // a composition exclusion stays decomposed
        assert_eq!(nfc("\u{915}\u{93c}"), "\u{915}\u{93c}");
    }
}
