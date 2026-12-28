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
#[cfg_attr(feature = "rattle", track_caller)]
pub(super) fn nfc(text: &str) -> Cow<'_, str> {
    #[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
    return gaudium_both::both::run(
        gaudium_both::both::Part::Tokenizer,
        text.len(),
        || rattle::NfcOut(nfc_in_rust(text)),
        || rattle::NfcOut(rattle::nfc(text)),
    )
    .0;
    #[cfg(not(all(feature = "rattle", target_os = "linux", target_arch = "x86_64")))]
    nfc_in_rust(text)
}

pub(super) fn nfc_in_rust(text: &str) -> Cow<'_, str> {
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

#[cfg(all(feature = "rattle", target_os = "linux", target_arch = "x86_64"))]
pub(super) mod rattle {
    use std::borrow::Cow;

    use gaudium_both::both::SameBits;
    use gaudium_rattle::tokenizer::nfc::{CompEntry, DecompEntry};

    use super::{CCC, COMP, DECOMP};

    const CCC_PACKED: [u32; CCC.len()] = {
        let mut out = [0u32; CCC.len()];
        let mut i = 0;
        while i < CCC.len() {
            out[i] = (CCC[i].0 << 8) | CCC[i].1 as u32;
            i += 1;
        }
        out
    };

    const DECOMP_C: [DecompEntry; DECOMP.len()] = {
        let mut out = [DecompEntry { cp: 0, a: 0, b: 0 }; DECOMP.len()];
        let mut i = 0;
        while i < DECOMP.len() {
            out[i] = DecompEntry { cp: DECOMP[i].0, a: DECOMP[i].1, b: DECOMP[i].2 };
            i += 1;
        }
        out
    };

    const COMP_C: [CompEntry; COMP.len()] = {
        let mut out = [CompEntry { a: 0, b: 0, out: 0 }; COMP.len()];
        let mut i = 0;
        while i < COMP.len() {
            out[i] = CompEntry { a: COMP[i].0, b: COMP[i].1, out: COMP[i].2 };
            i += 1;
        }
        out
    };

    pub(super) struct NfcOut<'a>(pub(super) Cow<'a, str>);

    impl SameBits for NfcOut<'_> {
        fn same_bits(&self, other: &Self) -> bool {
            matches!(
                (&self.0, &other.0),
                (Cow::Borrowed(_), Cow::Borrowed(_)) | (Cow::Owned(_), Cow::Owned(_))
            ) && *self.0 == *other.0
        }
    }

    pub(in crate::tokenizer) fn nfc(text: &str) -> Cow<'_, str> {
        gaudium_rattle::tokenizer::nfc::nfc(text, &CCC_PACKED, &DECOMP_C, &COMP_C)
    }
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

    #[test]
    fn differential_nfc_randomized_and_adversarial() {
        use super::super::nfc_tables::{CCC, DECOMP};
        let mut seed = 0x4e46_435f_5445_5354u64;
        let mut next = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let v = (seed ^ (seed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            v ^ (v >> 31)
        };
        let bases = [
            'a', 'e', 'o', 'u', 'A', 'E', 'q', ' ', '\n', '\u{00E9}', '\u{00FF}', '\u{02FF}',
            '\u{0300}', '\u{0301}', '\u{0323}', '\u{0345}', '\u{0390}', '\u{0915}', '\u{093C}',
            '\u{1100}', '\u{1161}', '\u{11A8}', '\u{1F82}', '\u{1FAF}', '\u{212B}', '\u{AC00}',
            '\u{AC01}', '\u{D7A3}', '\u{4E00}', '\u{1F600}', '\u{200D}', '\u{FE0F}',
        ];
        // 2,000 randomized + adversarial strings: ASCII, Latin-1 < U+0300, decomposed Unicode,
        // Hangul Jamo, combining-mark storms (exercising >32 counting sort), emoji, and long texts.
        for round in 0..2_000usize {
            let mut s = String::new();
            match round % 10 {
                0 => {
                    // Pure ASCII & Latin-1 (< U+0300 -> Borrowed)
                    let n = next() as usize % 96;
                    for _ in 0..n {
                        let cp = next() as u32 % 0x300;
                        if let Some(c) = char::from_u32(cp) {
                            s.push(c);
                        }
                    }
                    let res = nfc(&s);
                    assert!(matches!(res, std::borrow::Cow::Borrowed(_)));
                }
                1 => {
                    // Combining-mark storm (40..120 consecutive combining marks in mixed/reverse CCC)
                    s.push(bases[next() as usize % 8]);
                    let storm = 40 + (next() as usize % 80);
                    for _ in 0..storm {
                        let (cp, _) = CCC[next() as usize % CCC.len()];
                        if let Some(c) = char::from_u32(cp) {
                            s.push(c);
                        }
                    }
                    s.push('z');
                }
                2 => {
                    // Heavy multi-step decompositions from DECOMP (triggers cps expansion > input.len())
                    let n = 1 + (next() as usize % 120);
                    for _ in 0..n {
                        let (cp, _, _) = DECOMP[next() as usize % DECOMP.len()];
                        if let Some(c) = char::from_u32(cp) {
                            s.push(c);
                        }
                    }
                }
                3 => {
                    // Hangul Jamo + LV/LVT syllables
                    let n = 1 + (next() as usize % 48);
                    for _ in 0..n {
                        let cp = match next() % 4 {
                            0 => 0x1100 + (next() as u32 % 19),
                            1 => 0x1161 + (next() as u32 % 21),
                            2 => 0x11A8 + (next() as u32 % 27),
                            _ => 0xAC00 + (next() as u32 % 11172),
                        };
                        if let Some(c) = char::from_u32(cp) {
                            s.push(c);
                        }
                    }
                }
                4 if round % 50 == 4 => {
                    // Long mixed text (4..8 KiB)
                    let n = 1200 + (next() as usize % 1200);
                    for _ in 0..n {
                        if next() % 4 == 0 {
                            let (cp, _) = CCC[next() as usize % CCC.len()];
                            if let Some(c) = char::from_u32(cp) {
                                s.push(c);
                            }
                        } else if next() % 4 == 0 {
                            let (cp, _, _) = DECOMP[next() as usize % DECOMP.len()];
                            if let Some(c) = char::from_u32(cp) {
                                s.push(c);
                            }
                        } else {
                            s.push(bases[next() as usize % bases.len()]);
                        }
                    }
                }
                _ => {
                    // General mixed Unicode + emoji + combining marks
                    let n = next() as usize % 80;
                    for _ in 0..n {
                        match next() % 4 {
                            0 => {
                                let (cp, _) = CCC[next() as usize % CCC.len()];
                                if let Some(c) = char::from_u32(cp) {
                                    s.push(c);
                                }
                            }
                            1 => {
                                let (cp, _, _) = DECOMP[next() as usize % DECOMP.len()];
                                if let Some(c) = char::from_u32(cp) {
                                    s.push(c);
                                }
                            }
                            _ => s.push(bases[next() as usize % bases.len()]),
                        }
                    }
                }
            }
            let got = nfc(&s);
            let want = super::nfc_in_rust(&s);
            assert_eq!(got, want);
        }
    }
}
