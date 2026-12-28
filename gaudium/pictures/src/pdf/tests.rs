//! Tests of the PDF text reader on small PDFs written here (no third-party files), and of its
//! refusals on hostile ones: every truncation and many corruptions of the test files must end
//! in an `Err` or in text, never in a panic.

use super::*;

/// A tiny PDF writer: objects numbered from 1, then an xref table or an xref stream.
struct Pdf {
    objs: Vec<Vec<u8>>,
}

fn stream(dict: &str, data: &[u8]) -> Vec<u8> {
    let mut o = format!("<< {dict} /Length {} >>\nstream\n", data.len()).into_bytes();
    o.extend_from_slice(data);
    o.extend_from_slice(b"\nendstream");
    o
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in d {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    b << 16 | a
}

/// A zlib stream of stored (uncompressed) DEFLATE blocks: valid FlateDecode data.
fn zlib_stored(d: &[u8]) -> Vec<u8> {
    let mut o = vec![0x78, 0x01];
    let chunks: Vec<&[u8]> = if d.is_empty() {
        vec![&[][..]]
    } else {
        d.chunks(65535).collect()
    };
    for (i, c) in chunks.iter().enumerate() {
        o.push(u8::from(i + 1 == chunks.len()));
        let n = c.len() as u16;
        o.extend_from_slice(&n.to_le_bytes());
        o.extend_from_slice(&(!n).to_le_bytes());
        o.extend_from_slice(c);
    }
    o.extend_from_slice(&adler32(d).to_be_bytes());
    o
}

/// A zlib stream that expands to `258 * repeats + 1` bytes of `a` (fixed Huffman codes).
fn zlib_bomb(repeats: usize) -> Vec<u8> {
    zlib_run(b'a', repeats)
}

/// A zlib stream that expands to `258 * repeats + 1` bytes of `byte` (below 144: fixed
/// Huffman codes).
fn zlib_run(byte: u8, repeats: usize) -> Vec<u8> {
    assert!(byte < 144);
    struct Bits {
        out: Vec<u8>,
        acc: u64,
        n: u32,
    }
    impl Bits {
        fn put(&mut self, v: u64, n: u32) {
            self.acc |= v << self.n;
            self.n += n;
            while self.n >= 8 {
                self.out.push(self.acc as u8);
                self.acc >>= 8;
                self.n -= 8;
            }
        }
        fn code(&mut self, code: u64, n: u32) {
            let mut r = 0u64;
            for i in 0..n {
                r |= ((code >> i) & 1) << (n - 1 - i);
            }
            self.put(r, n);
        }
    }
    let mut b = Bits {
        out: vec![0x78, 0x01],
        acc: 0,
        n: 0,
    };
    b.put(1, 1); // final block
    b.put(1, 2); // fixed Huffman codes
    b.code(0x30 + u64::from(byte), 8); // the literal
    for _ in 0..repeats {
        b.code(0xC0 + 5, 8); // length 258
        b.put(0, 5); // distance 1
    }
    b.code(0, 7); // end of block
    b.put(0, 7);
    // the checksum of what it expands to
    let (mut a, mut c) = (1u32, 0u32);
    for _ in 0..258 * repeats + 1 {
        a = (a + u32::from(byte)) % 65521;
        c = (c + a) % 65521;
    }
    b.out.extend_from_slice(&(c << 16 | a).to_be_bytes());
    b.out
}

impl Pdf {
    fn new() -> Self {
        Pdf { objs: Vec::new() }
    }

    fn add(&mut self, body: impl AsRef<[u8]>) -> u32 {
        self.objs.push(body.as_ref().to_vec());
        self.objs.len() as u32
    }

    fn reserve(&mut self) -> u32 {
        self.add(b"null")
    }

    fn set(&mut self, num: u32, body: impl AsRef<[u8]>) {
        self.objs[num as usize - 1] = body.as_ref().to_vec();
    }

    /// The file with a classic xref table.
    fn table(&self, root: u32, trailer_extra: &str) -> Vec<u8> {
        let mut out = b"%PDF-1.7\n%\xE2\xE3\xCF\xD3\n".to_vec();
        let mut offs = Vec::new();
        for (i, o) in self.objs.iter().enumerate() {
            offs.push(out.len());
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(o);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(
            format!("xref\n0 {}\n0000000000 65535 f\r\n", offs.len() + 1).as_bytes(),
        );
        for o in &offs {
            out.extend_from_slice(format!("{o:010} 00000 n\r\n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root {root} 0 R {trailer_extra} >>\nstartxref\n{xref}\n%%EOF\n",
                offs.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    /// The file with an xref stream (PNG Up predictor) and the objects in `packed` inside one
    /// object stream.
    fn xref_stream(&self, root: u32, packed: &[u32]) -> Vec<u8> {
        self.xref_stream_with(root, packed, false, "")
    }

    /// [`Pdf::xref_stream`], with the object stream's /N and /First as indirect objects (after
    /// the xref stream) when `indirect_counts`, and `xref_extra` added to the xref stream's
    /// dictionary.
    fn xref_stream_with(
        &self,
        root: u32,
        packed: &[u32],
        indirect_counts: bool,
        xref_extra: &str,
    ) -> Vec<u8> {
        let mut out = b"%PDF-1.7\n".to_vec();
        let n = self.objs.len() as u32;
        let stm_num = n + 1;
        let xref_num = n + 2;
        // the object stream
        let mut header = String::new();
        let mut body = Vec::new();
        for &p in packed {
            header.push_str(&format!("{p} {} ", body.len()));
            body.extend_from_slice(&self.objs[p as usize - 1]);
            body.push(b' ');
        }
        let mut stm_data = header.clone().into_bytes();
        stm_data.extend_from_slice(&body);
        let mut entries: Vec<(u8, u32, u16)> = vec![(0, 0, 65535)];
        for i in 1..=n {
            if let Some(k) = packed.iter().position(|&p| p == i) {
                entries.push((2, stm_num, k as u16));
                continue;
            }
            entries.push((1, out.len() as u32, 0));
            out.extend_from_slice(format!("{i} 0 obj\n").as_bytes());
            out.extend_from_slice(&self.objs[i as usize - 1]);
            out.extend_from_slice(b"\nendobj\n");
        }
        entries.push((1, out.len() as u32, 0));
        out.extend_from_slice(format!("{stm_num} 0 obj\n").as_bytes());
        let (count, first) = if indirect_counts {
            (format!("{} 0 R", n + 3), format!("{} 0 R", n + 4))
        } else {
            (packed.len().to_string(), header.len().to_string())
        };
        out.extend_from_slice(&stream(
            &format!("/Type /ObjStm /N {count} /First {first} /Filter /FlateDecode"),
            &zlib_stored(&stm_data),
        ));
        out.extend_from_slice(b"\nendobj\n");
        let mut counts = Vec::new();
        if indirect_counts {
            for (k, v) in [packed.len(), header.len()].iter().enumerate() {
                counts.push(out.len() as u32);
                out.extend_from_slice(
                    format!("{} 0 obj\n{v}\nendobj\n", n + 3 + k as u32).as_bytes(),
                );
            }
        }
        let xref_at = out.len() as u32;
        entries.push((1, xref_at, 0));
        for at in counts {
            entries.push((1, at, 0));
        }
        // rows of W [1 4 2], each after its PNG Up filter byte
        let mut rows = Vec::new();
        let mut prev = [0u8; 7];
        for (t, f2, f3) in &entries {
            let mut r = [0u8; 7];
            r[0] = *t;
            r[1..5].copy_from_slice(&f2.to_be_bytes());
            r[5..7].copy_from_slice(&f3.to_be_bytes());
            rows.push(2u8);
            for k in 0..7 {
                rows.push(r[k].wrapping_sub(prev[k]));
            }
            prev = r;
        }
        out.extend_from_slice(format!("{xref_num} 0 obj\n").as_bytes());
        out.extend_from_slice(&stream(
            &format!(
                "/Type /XRef /Size {} /W [1 4 2] /Root {root} 0 R /Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 7 >> {xref_extra}",
                entries.len()
            ),
            &zlib_stored(&rows),
        ));
        out.extend_from_slice(format!("\nendobj\nstartxref\n{xref_at}\n%%EOF\n").as_bytes());
        out
    }
}

#[path = "image_tests.rs"]
mod images;

const HELVETICA: &str =
    "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>";

/// A document whose pages have the given content streams (raw, or compressed when `flate`),
/// with font F1 = `font`. Returns the writer and the catalog's number.
fn doc(contents: &[&[u8]], font: &str, flate: bool) -> (Pdf, u32) {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(font);
    let mut kids = Vec::new();
    for c in contents {
        let data = if flate {
            stream("/Filter /FlateDecode", &zlib_stored(c))
        } else {
            stream("", c)
        };
        let content = p.add(data);
        kids.push(p.add(format!(
            "<< /Type /Page /Parent {pages} 0 R /MediaBox [0 0 612 792] /Contents {content} 0 R >>"
        )));
    }
    let kid_refs: Vec<String> = kids.iter().map(|k| format!("{k} 0 R")).collect();
    p.set(
        pages,
        format!(
            "<< /Type /Pages /Kids [{}] /Count {} /Resources << /Font << /F1 {f1} 0 R >> >> >>",
            kid_refs.join(" "),
            kids.len()
        ),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    (p, catalog)
}

fn text_of(bytes: &[u8]) -> Result<Vec<String>, Fail> {
    extract_text(bytes, &Limits::default())
        .map(|e| e.pages.iter().map(|p| p.trim().to_string()).collect())
}

#[test]
fn reads_a_simple_page() {
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Hello World) Tj ET"],
        HELVETICA,
        false,
    );
    assert_eq!(text_of(&p.table(root, "")).unwrap(), vec!["Hello World"]);
}

#[test]
fn reads_compressed_pages_with_separators() {
    let (p, root) = doc(
        &[
            b"BT /F1 12 Tf 72 700 Td (First page) Tj ET",
            b"BT /F1 12 Tf 72 700 Td (Second page) Tj ET",
        ],
        HELVETICA,
        true,
    );
    let e = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(e.pages.len(), 2);
    assert_eq!(
        e.text(),
        "--- Page 1 ---\nFirst page\n\n--- Page 2 ---\nSecond page\n"
    );
}

#[test]
fn tj_adjustments_and_moves_become_spaces_and_lines() {
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td [(Hello) -300 (World)] TJ \
        [(, kern) -20 (ed)] TJ 0 -14 Td (Line two) Tj 60 0 Td (after) Tj \
        0 -40 Td (Para) Tj T* ET";
    assert_eq!(
        text_of(&doc(&[content], HELVETICA, false).0.table(1, "")).unwrap(),
        vec!["Hello World, kerned\nLine two after\n\nPara"]
    );
}

#[test]
fn quote_operators_and_leading() {
    let content: &[u8] = b"BT /F1 10 Tf 14 TL 72 700 Td (one) Tj (two) ' 2 0 (three) \" ET";
    assert_eq!(
        text_of(&doc(&[content], HELVETICA, false).0.table(1, "")).unwrap(),
        vec!["one\ntwo\nthree"]
    );
}

#[test]
fn win_ansi_and_differences() {
    let font =
        "<< /Type /Font /Subtype /Type1 /BaseFont /X /Encoding << /BaseEncoding /WinAnsiEncoding \
                /Differences [65 /uni00E9 /fi /g12 /f_l /quoteright] >> >>";
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (\x93ABCDE\x94 caf\xe9 \x80) Tj ET";
    assert_eq!(
        text_of(&doc(&[content], font, false).0.table(1, "")).unwrap(),
        vec!["\u{201C}\u{e9}\u{fb01}fl\u{2019}\u{201D} caf\u{e9} \u{20ac}"]
    );
}

#[test]
fn standard_and_mac_roman_encodings() {
    let std_font = "<< /Type /Font /Subtype /Type1 /BaseFont /Times-Roman >>";
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (it\x27s \xaene\xba) Tj ET";
    assert_eq!(
        text_of(&doc(&[content], std_font, false).0.table(1, "")).unwrap(),
        vec!["it\u{2019}s \u{fb01}ne\u{201D}"]
    );
    let mac = "<< /Type /Font /Subtype /Type1 /BaseFont /X /Encoding /MacRomanEncoding >>";
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (\x80\x8e\xa5) Tj ET";
    assert_eq!(
        text_of(&doc(&[content], mac, false).0.table(1, "")).unwrap(),
        vec!["\u{c4}\u{e9}\u{2022}"]
    );
}

#[test]
fn type0_identity_h_with_to_unicode() {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let cmap: &[u8] = b"/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n\
        1 begincodespacerange <0000> <FFFF> endcodespacerange\n\
        2 beginbfchar <0001> <0048> <0002> <00690021> endbfchar\n\
        1 beginbfrange <0010> <0012> <0410> endbfrange\n\
        1 beginbfrange <0020> <0021> [<D83DDE00> <0041>] endbfrange\n\
        endcmap CMapName currentdict /CMap defineresource pop end end";
    let tu = p.add(stream("/Filter /FlateDecode", &zlib_stored(cmap)));
    let desc = p.add(
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 /W [1 [500 600] 16 18 700] >>",
    );
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [{desc} 0 R] /ToUnicode {tu} 0 R >>"
    ));
    let content = p.add(stream(
        "",
        b"BT /F1 12 Tf 72 700 Td <00010002> Tj [<0010> -400 <00110012>] TJ <00200021> Tj ET",
    ));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    assert_eq!(
        text_of(&p.table(catalog, "")).unwrap(),
        vec!["Hi!\u{410} \u{411}\u{412}\u{1F600}A"]
    );
}

/// A Type0 font whose embedded encoding CMap maps one-byte codes to CIDs: /W is indexed by
/// CID, the ToUnicode CMap by code.
fn type0_cid_mapped(encoding_cmap: &[u8], content: &[u8]) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let enc = p.add(stream("/Type /CMap", encoding_cmap));
    let tu = p.add(stream(
        "",
        b"1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfrange <41> <42> <0041> endbfrange",
    ));
    let desc =
        p.add("<< /Type /Font /Subtype /CIDFontType0 /BaseFont /X /DW 1000 /W [1 [500 500]] >>");
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding {enc} 0 R /DescendantFonts [{desc} 0 R] /ToUnicode {tu} 0 R >>"
    ));
    let content = p.add(stream("", content));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn type0_widths_are_looked_up_by_cid() {
    // Codex repro (#136): codes 0x41 / 0x42 map to CIDs 1 / 2, which /W gives 500 units; the
    // two strings, nine points apart at 12 points, leave a gap of three points between them.
    // Looking the width up by code found the default 1000 units, and the words ran together.
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td <41> Tj 9 0 Td <42> Tj ET";
    let chars = b"1 begincodespacerange <00> <FF> endcodespacerange\n\
        2 begincidchar <41> 1 <42> 2 endcidchar";
    assert_eq!(
        text_of(&type0_cid_mapped(chars, content)).unwrap(),
        vec!["A B"]
    );
    let range = b"1 begincodespacerange <00> <FF> endcodespacerange\n\
        1 begincidrange <41> <42> 1 endcidrange";
    assert_eq!(
        text_of(&type0_cid_mapped(range, content)).unwrap(),
        vec!["A B"]
    );
    // a code the CMap does not map is CID 0 (the default width): the strings overlap
    let other = b"1 begincodespacerange <00> <FF> endcodespacerange\n\
        1 begincidchar <43> 1 endcidchar";
    assert_eq!(
        text_of(&type0_cid_mapped(other, content)).unwrap(),
        vec!["AB"]
    );
}

/// A Type0 font with a predefined Unicode encoding `encoding` (no embedded CMap, no ToUnicode
/// CMap): the text is the codes themselves. /W gives CID 0xD840 3000 units, so a width looked
/// up by the first half of a surrogate pair pushes the next string away.
fn type0_predefined_unicode(encoding: &str, content: &[u8]) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let desc = p.add(
        "<< /Type /Font /Subtype /CIDFontType0 /BaseFont /X /CIDSystemInfo << /Registry (Adobe) /Ordering (Japan1) /Supplement 6 >> /DW 1000 /W [55360 [3000]] >>",
    );
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /{encoding} /DescendantFonts [{desc} 0 R] >>"
    ));
    let content = p.add(stream("", content));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn utf16_cmaps_read_surrogate_pairs_as_one_code() {
    // Codex repro (#136): with /UniJIS-UTF16-H and no embedded CMap, <D840DC0B> was read as two
    // two-byte codes and became two U+FFFD. The UTF16 CMaps read a surrogate pair as one
    // four-byte code: one character, and one glyph with one width (the default 1000 units, 12
    // points at 12 points). The next string, 10 points on, overlaps it by two points: no space
    // (two widths, or the 3000 units of CID 0xD840, would put it more than a font size back,
    // and a zero width eight points ahead, both of which read as a space).
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td <D840DC0B> Tj 10 0 Td <0041> Tj ET";
    for enc in [
        "UniJIS-UTF16-H",
        "UniJIS-UTF16-V",
        "UniGB-UTF16-H",
        "UniCNS-UTF16-V",
        "UniKS-UTF16-H",
        "UniJIS2004-UTF16-H",
        "UniJISX0213-UTF16-H",
    ] {
        assert_eq!(
            text_of(&type0_predefined_unicode(enc, content)).unwrap(),
            vec!["\u{2000B}A"],
            "{enc}"
        );
    }
    // a lone surrogate is a two-byte code of its own (U+FFFD); the bytes after it are read on
    let lone: &[u8] = b"BT /F1 12 Tf 72 700 Td <D8400041DC0B0042D840> Tj ET";
    assert_eq!(
        text_of(&type0_predefined_unicode("UniJIS-UTF16-H", lone)).unwrap(),
        vec!["\u{FFFD}A\u{FFFD}B\u{FFFD}"]
    );
    // two high surrogates: the first is lone, the second pairs with the low one after it
    let two: &[u8] = b"BT /F1 12 Tf 72 700 Td <D840D840DC0B> Tj ET";
    assert_eq!(
        text_of(&type0_predefined_unicode("UniJIS-UTF16-H", two)).unwrap(),
        vec!["\u{FFFD}\u{2000B}"]
    );
    // the UCS2 CMaps have no surrogates: every code is two bytes
    assert_eq!(
        text_of(&type0_predefined_unicode("UniJIS-UCS2-H", content)).unwrap(),
        vec!["\u{FFFD}\u{FFFD} A"]
    );
}

/// The text of a one-page document showing `content` in font F1, the dictionary `font` builds
/// (it may add the objects it refers to).
fn text_in_font(font: impl FnOnce(&mut Pdf) -> String, content: &[u8]) -> Vec<String> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let dict = font(&mut p);
    let f1 = p.add(dict);
    let content = p.add(stream("", content));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    text_of(&p.table(catalog, "")).unwrap()
}

#[test]
fn horizontal_scaling_scales_the_word_gap() {
    // Codex repro (#136): at 10% horizontal scaling "A" is 0.6 points wide and "B" starts 0.4
    // points after it, the same gap as 4 points at 100%: both are two words
    let font = || "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 /LastChar 66 /Widths [500 500] >>".to_string();
    let words = vec!["A B".to_string()];
    let narrow: &[u8] = b"BT /F1 12 Tf 72 700 Td 10 Tz (A) Tj 1 0 Td (B) Tj ET";
    let plain: &[u8] = b"BT /F1 12 Tf 72 700 Td 100 Tz (A) Tj 10 0 Td (B) Tj ET";
    assert_eq!(text_in_font(|_| font(), plain), words);
    assert_eq!(text_in_font(|_| font(), narrow), words);
    // touching glyphs stay one word at any scaling
    let touching: &[u8] = b"BT /F1 12 Tf 72 700 Td 10 Tz (A) Tj 0.6 0 Td (B) Tj ET";
    assert_eq!(text_in_font(|_| font(), touching), vec!["AB".to_string()]);
    // negative scaling runs the text against the baseline: the gap is measured that way
    let mirrored: &[u8] = b"BT /F1 12 Tf 300 700 Td -100 Tz (A) Tj -10 0 Td (B) Tj ET";
    assert_eq!(text_in_font(|_| font(), mirrored), words);
    let mirrored_touching: &[u8] = b"BT /F1 12 Tf 300 700 Td -100 Tz (A) Tj -6 0 Td (B) Tj ET";
    assert_eq!(text_in_font(|_| font(), mirrored_touching), vec!["AB".to_string()]);
}

#[test]
fn text_rise_moves_the_baseline() {
    // Codex repro (#136): the second Td moves the line 12 points up and the -12 rise brings the
    // baseline back, so "World" starts where "Hello" ends (5 glyphs of 600 units at 12 points)
    let font = || {
        let widths = vec!["600"; 91].join(" ");
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /Courier /FirstChar 32 /LastChar 122 /Widths [{widths}] >>")
    };
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (Hello) Tj 36 12 Td -12 Ts (World) Tj ET";
    assert_eq!(text_in_font(|_| font(), content), vec!["HelloWorld".to_string()]);
    // without the rise the same moves start a new line
    let unrisen: &[u8] = b"BT /F1 12 Tf 72 700 Td (Hello) Tj 36 12 Td (World) Tj ET";
    assert_eq!(text_in_font(|_| font(), unrisen), vec!["Hello\nWorld".to_string()]);
    // a superscript stays on its line, and the text after it too
    let sup: &[u8] = b"BT /F1 12 Tf 72 700 Td (E=mc) Tj 5 Ts (2) Tj 0 Ts ( holds) Tj ET";
    assert_eq!(text_in_font(|_| font(), sup), vec!["E=mc2 holds".to_string()]);
    // the rise is text state: it holds across BT/ET, and q/Q restore it
    let kept: &[u8] =
        b"BT /F1 12 Tf -12 Ts 72 712 Td (Hello) Tj ET BT 108 712 Td (World) Tj ET";
    assert_eq!(text_in_font(|_| font(), kept), vec!["HelloWorld".to_string()]);
    let restored: &[u8] =
        b"BT /F1 12 Tf 72 700 Td (Hello) Tj ET q -12 Ts Q BT 108 712 Td (World) Tj ET";
    assert_eq!(text_in_font(|_| font(), restored), vec!["Hello\nWorld".to_string()]);
}

#[test]
fn an_explicit_zero_width_is_kept() {
    // Codex repro (#136): a glyph whose /Widths entry is 0 took the /MissingWidth advance, so
    // "A" (0 units) "B" (500 units) at 12 points ended 12 points too far right and the "B"
    // placed 10 points from the line start read as part of the same word
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (AB) Tj 10 0 Td (B) Tj ET";
    let font = |widths: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 65 /LastChar 66 /Widths [{widths}] /FontDescriptor << /MissingWidth 1000 >> >>")
    };
    assert_eq!(text_in_font(|_| font("0 500"), content), vec!["AB B".to_string()]);
    // an entry that is not a number still takes the default
    assert_eq!(text_in_font(|_| font("/x 500"), content), vec!["ABB".to_string()]);
}

#[test]
fn indirect_font_numbers_are_followed() {
    // Codex repro (#136): /Widths entries that are indirect objects counted as 0 units, so
    // "A", 500 units wide at 12 points, then "B" seven points after it, read as two words
    let simple: &[u8] = b"BT /F1 12 Tf 72 700 Td (A) Tj 7 0 Td (B) Tj ET";
    let simple_font = |first: &str, widths: &str| {
        format!("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar {first} /LastChar 66 /Widths [{widths}] >>")
    };
    let want = vec!["AB".to_string()];
    assert_eq!(text_in_font(|_| simple_font("65", "500 500"), simple), want);
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                simple_font("65", &format!("{w} 0 R {w} 0 R"))
            },
            simple
        ),
        want
    );
    // the whole array, and /FirstChar
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                let a = p.add(format!("[{w} 0 R 500]"));
                let c = p.add("65");
                format!("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar {c} 0 R /LastChar 66 /Widths {a} 0 R >>")
            },
            simple
        ),
        want
    );
    // /MissingWidth of the descriptor
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                format!("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FontDescriptor << /MissingWidth {w} 0 R >> >>")
            },
            simple
        ),
        want
    );
    // a Type3 font's /FontMatrix scales its widths: 50 units of 0.01 em are 500 of 0.001
    let type3 = |p: &mut Pdf, matrix: &str| {
        let _ = p;
        format!("<< /Type /Font /Subtype /Type3 /FontMatrix {matrix} /FirstChar 65 /LastChar 66 /Widths [50 50] /Encoding << /Differences [65 /A /B] >> >>")
    };
    assert_eq!(
        text_in_font(|p| type3(p, "[0.01 0 0 0.01 0 0]"), simple),
        want
    );
    assert_eq!(
        text_in_font(
            |p| {
                let m = p.add("0.01");
                type3(p, &format!("[{m} 0 R 0 0 {m} 0 R 0 0]"))
            },
            simple
        ),
        want
    );
    assert_eq!(
        text_in_font(
            |p| {
                let m = p.add("[0.01 0 0 0.01 0 0]");
                type3(p, &format!("{m} 0 R"))
            },
            simple
        ),
        want
    );
    // a Type0 font's /W (a run of CIDs, and its widths) and /DW: CIDs 1 and 2 are 500 units
    // wide, so nine points apart they leave a gap of three points (1000 units would overlap)
    let cid: &[u8] = b"BT /F1 12 Tf 72 700 Td <0001> Tj 9 0 Td <0002> Tj ET";
    let type0 = |p: &mut Pdf, desc: &str| {
        let tu = p.add(stream(
            "",
            b"1 begincodespacerange <0000> <FFFF> endcodespacerange 1 beginbfrange <0001> <0002> <0041> endbfrange",
        ));
        let d = p.add(format!(
            "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X {desc} >>"
        ));
        format!("<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [{d} 0 R] /ToUnicode {tu} 0 R >>")
    };
    let spaced = vec!["A B".to_string()];
    assert_eq!(
        text_in_font(|p| type0(p, "/DW 1000 /W [1 [500 500]]"), cid),
        spaced
    );
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                let one = p.add("1");
                type0(p, &format!("/DW 1000 /W [{one} 0 R [{w} 0 R {w} 0 R]]"))
            },
            cid
        ),
        spaced
    );
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                let list = p.add(format!("[{w} 0 R 500]"));
                type0(p, &format!("/DW 1000 /W [1 {list} 0 R]"))
            },
            cid
        ),
        spaced
    );
    assert_eq!(
        text_in_font(
            |p| {
                let w = p.add("500");
                type0(p, &format!("/DW {w} 0 R"))
            },
            cid
        ),
        spaced
    );
}

#[test]
fn xref_stream_object_stream_and_predictor() {
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Packed objects) Tj ET"],
        HELVETICA,
        true,
    );
    // the catalog, the page tree and the font live in the object stream
    let bytes = p.xref_stream(root, &[1, 2, 3]);
    assert_eq!(text_of(&bytes).unwrap(), vec!["Packed objects"]);
}

/// `s` with each `@body` replaced by a reference to a new object holding `body` (`_` for a
/// space in it). A body that starts with `[` ends at its first `]`, any other at a space or
/// a `]`.
fn with_refs(p: &mut Pdf, s: &str) -> String {
    let mut s = s.to_string();
    while let Some(at) = s.find('@') {
        let rest = &s[at + 1..];
        let end = if rest.starts_with('[') {
            rest.find(']').map(|e| e + 1)
        } else {
            rest.find([' ', ']'])
        };
        let end = end.map_or(s.len(), |e| at + 1 + e);
        let num = p.add(s[at + 1..end].replace('_', " "));
        s.replace_range(at..end, &format!("{num} 0 R"));
    }
    s
}

/// The text of a one-page document whose content stream is the object `content` writes (with
/// font F1 = Helvetica in the page's resources).
fn text_in_content(content: impl FnOnce(&mut Pdf) -> Vec<u8>) -> Vec<String> {
    read_with_content(content).unwrap()
}

/// [`text_in_content`], its error kept.
fn read_with_content(content: impl FnOnce(&mut Pdf) -> Vec<u8>) -> Result<Vec<String>, Fail> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let body = content(&mut p);
    let content = p.add(body);
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    text_of(&p.table(catalog, ""))
}

#[test]
fn indirect_filter_values_are_followed() {
    // Codex repro (#136): a /Predictor given as an indirect object was read as absent, so the
    // PNG-predicted stream decoded to its filter bytes and the page had no text
    let text: &[u8] = b"BT /F1 12 Tf 72 700 Td (Hello predictor) Tj ET";
    // one row of PNG Sub (filter byte 1): each byte less the one before it
    let mut row = vec![1u8];
    row.extend(
        text.iter()
            .enumerate()
            .map(|(i, &b)| b.wrapping_sub(if i == 0 { 0 } else { text[i - 1] })),
    );
    let data = zlib_stored(&row);
    let cols = text.len();
    let with = |dict: &str| -> Vec<String> {
        let data = data.clone();
        let dict = dict.to_string();
        text_in_content(move |p| stream(&with_refs(p, &dict), &data))
    };
    let want = vec!["Hello predictor".to_string()];
    let direct = format!("/Filter /FlateDecode /DecodeParms << /Predictor 15 /Colors 1 /BitsPerComponent 8 /Columns {cols} >>");
    assert_eq!(with(&direct), want);
    // each number of the parameters
    for key in ["Predictor 15", "Colors 1", "BitsPerComponent 8"] {
        let indirect = direct.replace(key, &key.replace(' ', " @"));
        assert_eq!(with(&indirect), want, "{indirect}");
    }
    assert_eq!(
        with(&format!(
            "/Filter /FlateDecode /DecodeParms << /Predictor 15 /Columns @{cols} >>"
        )),
        want
    );
    // the parameter list, a dictionary in it and a filter name, each indirect
    let parms = format!("<<_/Predictor_15_/Columns_{cols}_>>");
    assert_eq!(
        with(&format!("/Filter [@/FlateDecode] /DecodeParms [@{parms}]")),
        want
    );
    assert_eq!(
        with(&format!("/Filter @[/FlateDecode] /DecodeParms @[{parms}]")),
        want
    );
    // a parameter list that holds itself ends (its members are no dictionaries: no predictor)
    let cyclic = read_with_content(|p| {
        let me = p.reserve();
        p.set(me, format!("[{me} 0 R {me} 0 R]"));
        stream(
            &format!("/Filter /FlateDecode /DecodeParms {me} 0 R"),
            &data,
        )
    });
    assert!(matches!(cyclic, Err(Fail::NoText { .. })), "{cyclic:?}");
    // without the predictor the stream decodes to its filter bytes, and holds no text
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let content = p.add(stream("/Filter /FlateDecode", &data));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    assert!(matches!(
        text_of(&p.table(catalog, "")),
        Err(Fail::NoText { .. })
    ));
}

#[test]
fn indirect_page_tree_values_are_followed() {
    let build = |indirect: bool| {
        let mut p = Pdf::new();
        let catalog = p.reserve();
        let pages = p.reserve();
        let f1 = p.add(HELVETICA);
        let a = p.add(stream("", b"BT /F1 12 Tf 72 700 Td (Tree) Tj ET"));
        let b = p.add(stream("", b"BT /F1 12 Tf 72 680 Td (walked) Tj ET"));
        let r = |p: &mut Pdf, body: String| -> String {
            if indirect {
                format!("{} 0 R", p.add(body))
            } else {
                body
            }
        };
        // (a reference is a value inside an array or a dictionary, never an object's whole
        // body: `N 0 obj M 0 R endobj` is not PDF syntax, so chains are not built here)
        let contents = r(&mut p, format!("[{a} 0 R {b} 0 R]"));
        let ty = r(&mut p, "/Page".into());
        let page = p.add(format!(
            "<< /Type {ty} /Parent {pages} 0 R /Contents {contents} >>"
        ));
        let kids = r(&mut p, format!("[{page} 0 R]"));
        let count = r(&mut p, "1".into());
        // the resources, inherited from the root of the tree, and their font dictionary
        let fonts = r(&mut p, format!("<< /F1 {f1} 0 R >>"));
        let res = r(&mut p, format!("<< /Font {fonts} >>"));
        p.set(
            pages,
            format!("<< /Type /Pages /Kids {kids} /Count {count} /Resources {res} >>"),
        );
        p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
        text_of(&p.table(catalog, "")).unwrap()
    };
    assert_eq!(build(false), vec!["Tree\nwalked"]);
    assert_eq!(build(true), build(false));
}

#[test]
fn indirect_encoding_values_are_followed() {
    let content: &[u8] = b"BT /F1 12 Tf 72 700 Td (\x93AB\x94) Tj ET";
    let font =
        |enc: String| format!("<< /Type /Font /Subtype /Type1 /BaseFont /X /Encoding {enc} >>");
    let want = vec!["\u{201C}\u{e9}\u{fb01}\u{201D}".to_string()];
    assert_eq!(
        text_in_font(
            |_| font("<< /BaseEncoding /WinAnsiEncoding /Differences [65 /uni00E9 /fi] >>".into()),
            content
        ),
        want
    );
    // a code and a glyph name of /Differences, the array, the base encoding and the whole
    // encoding dictionary, each an indirect object
    assert_eq!(
        text_in_font(
            |p| {
                let code = p.add("65");
                let name = p.add("/uni00E9");
                let base = p.add("/WinAnsiEncoding");
                let diff = p.add(format!("[{code} 0 R {name} 0 R /fi]"));
                let enc = p.add(format!(
                    "<< /BaseEncoding {base} 0 R /Differences {diff} 0 R >>"
                ));
                font(format!("{enc} 0 R"))
            },
            content
        ),
        want
    );
}

#[test]
fn indirect_form_values_are_followed() {
    // the form is drawn 100 units below the page's own text by its /Matrix, so it starts a
    // paragraph of its own; read without its matrix it would join the page's line
    let build = |subtype: &str, matrix: &str, resources_indirect: bool| {
        let mut p = Pdf::new();
        let catalog = p.reserve();
        let pages = p.reserve();
        let f1 = p.add(HELVETICA);
        let subtype = with_refs(&mut p, subtype);
        let matrix = with_refs(&mut p, matrix);
        let res = format!("<< /Font << /F1 {f1} 0 R >> >>");
        let res = if resources_indirect {
            format!("{} 0 R", p.add(res))
        } else {
            res
        };
        let form = p.add(stream(
            &format!("/Type /XObject /Subtype {subtype} /BBox [0 0 500 500] /Matrix {matrix} /Resources {res}"),
            b"BT /F1 12 Tf 72 700 Td (Form) Tj ET",
        ));
        let content = p.add(stream("", b"BT /F1 12 Tf 72 700 Td (Page) Tj ET /X1 Do"));
        let page = p.add(format!(
            "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> /XObject << /X1 {form} 0 R >> >> >>"
        ));
        p.set(
            pages,
            format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
        );
        p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
        text_of(&p.table(catalog, "")).unwrap()
    };
    let want = build("/Form", "[1 0 0 1 0 -100]", false);
    assert_eq!(want, vec!["Page\n\nForm"]);
    assert_ne!(build("/Form", "[1 0 0 1 0 0]", false), want);
    assert_eq!(build("@/Form", "[1 0 0 1 0 -100]", false), want);
    assert_eq!(build("/Form", "[1 0 0 1 0 @-100]", true), want);
    assert_eq!(build("/Form", "@[1_0_0_1_0_-100]", true), want);
}

#[test]
fn indirect_object_stream_counts_are_followed() {
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Packed counts) Tj ET"],
        HELVETICA,
        true,
    );
    let bytes = p.xref_stream_with(root, &[1, 2, 3], true, "");
    assert_eq!(text_of(&bytes).unwrap(), vec!["Packed counts"]);
}

#[test]
fn indirect_xref_stream_numbers_are_refused_as_damage() {
    // an xref stream's /Index must be direct (ISO 32000-1, 7.5.8.2): a reference there makes
    // the cross-reference data damaged and the file is read by a scan (it was read as an
    // empty /Index, so no object was found)
    let (mut p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Scanned) Tj ET"],
        HELVETICA,
        false,
    );
    let rows = p.add("null");
    // the rows: object 0, the objects, the object stream and the xref stream
    p.set(rows, (p.objs.len() + 3).to_string());
    let bytes = p.xref_stream_with(root, &[], false, &format!("/Index [0 {rows} 0 R]"));
    assert_eq!(text_of(&bytes).unwrap(), vec!["Scanned"]);
}

#[test]
fn form_xobjects_and_inline_images() {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let form = p.add(stream(
        &format!("/Type /XObject /Subtype /Form /BBox [0 0 100 100] /Resources << /Font << /F1 {f1} 0 R >> >>"),
        b"BT /F1 12 Tf 0 0 Td (in the form) Tj ET",
    ));
    let content = p.add(stream(
        "",
        b"BI /W 2 /H 1 /BPC 8 /CS /G ID \x00(Tj) EI\nq 1 0 0 1 72 600 cm /X1 Do Q BT /F1 12 Tf 72 500 Td (after) Tj ET",
    ));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents [{content} 0 R] /Resources << /Font << /F1 {f1} 0 R >> /XObject << /X1 {form} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    assert_eq!(
        text_of(&p.table(catalog, "")).unwrap(),
        vec!["in the form\n\nafter"]
    );
}

#[test]
fn damaged_xref_is_rebuilt() {
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Still here) Tj ET"],
        HELVETICA,
        false,
    );
    let mut bytes = p.table(root, "");
    // every xref offset off by 3, and the startxref offset wrong
    let s = String::from_utf8_lossy(&bytes).into_owned();
    let damaged = s
        .replace(" 00000 n", " 00003 n")
        .replace("startxref\n", "startxref\n9");
    bytes = damaged.into_bytes();
    assert_eq!(text_of(&bytes).unwrap(), vec!["Still here"]);
    // no xref at all
    let cut = String::from_utf8_lossy(&p.table(root, "")).into_owned();
    let cut = &cut[..cut.find("xref\n0").unwrap()];
    let mut b = cut.as_bytes().to_vec();
    b.extend_from_slice(format!("trailer\n<< /Root {root} 0 R >>\n%%EOF").as_bytes());
    assert_eq!(text_of(&b).unwrap(), vec!["Still here"]);
}

#[test]
fn wrong_stream_length_is_recovered() {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let content = p.add(
        b"<< /Length 99999999 >>\nstream\nBT /F1 12 Tf 72 700 Td (Long) Tj ET\nendstream".to_vec(),
    );
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    assert_eq!(text_of(&p.table(catalog, "")).unwrap(), vec!["Long"]);
}

#[test]
fn encrypted_and_textless_documents_are_refused() {
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Secret) Tj ET"],
        HELVETICA,
        false,
    );
    let bytes = p.table(root, "/Encrypt << /Filter /Standard /V 2 /R 3 >>");
    assert_eq!(text_of(&bytes), Err(Fail::Encrypted));
    let (p, root) = doc(&[b"q 100 0 0 100 0 0 cm /Im1 Do Q", b""], HELVETICA, false);
    let e = text_of(&p.table(root, "")).unwrap_err();
    assert_eq!(e, Fail::NoText { pages: 2 });
    assert!(e.to_string().contains("text layer is empty"), "{e}");
    assert_eq!(text_of(b"hello"), Err(Fail::NotPdf));
}

#[test]
fn limits_are_refused_with_their_numbers() {
    let (p, root) = doc(
        &[
            b"BT /F1 12 Tf (a) Tj ET",
            b"BT /F1 12 Tf (b) Tj ET",
            b"BT /F1 12 Tf (c) Tj ET",
        ],
        HELVETICA,
        false,
    );
    let bytes = p.table(root, "");
    let lim = Limits {
        max_pages: 2,
        ..Limits::default()
    };
    let e = extract_text(&bytes, &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("more than 2 pages (--pdf-max-pages)"),
        "{e}"
    );
    let lim = Limits {
        max_bytes: 100,
        ..Limits::default()
    };
    let e = extract_text(&bytes, &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("more than the limit of 100 bytes (--pdf-max-mb)"),
        "{e}"
    );
    // exactly at the limits is accepted
    let lim = Limits {
        max_bytes: bytes.len() as u64,
        max_pages: 3,
        ..Limits::default()
    };
    assert_eq!(extract_text(&bytes, &lim).unwrap().pages.len(), 3);
}

#[test]
fn a_zip_bomb_stops_at_the_cap() {
    let bomb = zlib_bomb(20_000); // about 32 KiB expanding to 5.2 MB
    assert!(bomb.len() < 40_000);
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let content = p.add(stream("/Filter /FlateDecode", &bomb));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    let e = extract_text(&p.table(catalog, ""), &lim).unwrap_err();
    assert!(matches!(e, Fail::TooLarge(_)), "{e}");
    assert!(
        e.to_string()
            .contains("more than 1048576 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
}

#[test]
fn the_budget_counts_every_stream_and_form_use() {
    // one small form drawn many times: each use is charged again
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let form = p.add(stream(
        "/Subtype /Form /Filter /FlateDecode",
        &zlib_stored(&[b' '; 4000]),
    ));
    let content = p.add(stream("", &b"/X Do ".repeat(1000)));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /XObject << /X {form} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    assert!(matches!(
        extract_text(&p.table(catalog, ""), &lim),
        Err(Fail::TooLarge(_))
    ));
}

/// Hostile structures: each must end in an error or in text, quickly and without a panic.
#[test]
fn hostile_structures_are_refused_without_panic() {
    let nested = format!("{}1{}", "[".repeat(100_000), "]".repeat(100_000));
    let mut cases: Vec<Vec<u8>> = Vec::new();
    // nesting far past the limit, in the catalog and in a content stream
    {
        let (mut p, root) = doc(&[b"BT /F1 12 Tf (x) Tj ET"], HELVETICA, false);
        p.set(
            root,
            format!("<< /Type /Catalog /Pages 2 0 R /Deep {nested} >>"),
        );
        cases.push(p.table(root, ""));
        let (p, root) = doc(&[nested.as_bytes()], HELVETICA, false);
        cases.push(p.table(root, ""));
    }
    // an object stream claiming a huge count, a huge /First, and an offset past its end
    for (n, first) in [("1000000000000", "5"), ("1", "99999999999"), ("1", "4")] {
        let mut p = Pdf::new();
        let root = p.reserve();
        let stm = p.add(stream(
            &format!("/Type /ObjStm /N {n} /First {first}"),
            b"1 999999 << /Type /Catalog >>",
        ));
        let _ = stm;
        let mut b = p.table(root, "");
        // point object 1 into the object stream through an xref stream appended at the end
        let s = String::from_utf8_lossy(&b).into_owned();
        b = s.replace("1 0 obj\nnull", "1 0 obj\n(gone)").into_bytes();
        cases.push(b);
        // the same object stream reached as a compressed object
        let mut q = Pdf::new();
        q.add("<< /Type /Catalog /Pages 3 0 R >>");
        q.add(stream(
            &format!("/Type /ObjStm /N {n} /First {first}"),
            b"3 0 << /Type /Pages /Kids [] >>",
        ));
        q.add("<< /Type /Pages /Kids [] /Count 0 >>");
        cases.push(q.xref_stream(1, &[3]));
    }
    // an xref stream with fields wider than 8 bytes, and one with rows past its end
    for w in ["[1 9 1]", "[1 4 2] /Index [0 1000000000]"] {
        let mut b = b"%PDF-1.7\n".to_vec();
        let at = b.len();
        b.extend_from_slice(b"1 0 obj\n");
        b.extend_from_slice(&stream(
            &format!("/Type /XRef /Size 3 /W {w} /Root 1 0 R"),
            &[1u8; 21],
        ));
        b.extend_from_slice(format!("\nendobj\nstartxref\n{at}\n%%EOF\n").as_bytes());
        cases.push(b);
    }
    // a /Prev chain that loops, a startxref past the end, a page tree that loops
    {
        let (p, root) = doc(&[b"BT /F1 12 Tf (x) Tj ET"], HELVETICA, false);
        let s = String::from_utf8_lossy(&p.table(root, "/Prev 9")).into_owned();
        let at = s.rfind("startxref\n").unwrap() + 10;
        let xref_at: String = s[at..].chars().take_while(char::is_ascii_digit).collect();
        cases.push(
            s.replace("/Prev 9", &format!("/Prev {xref_at}"))
                .into_bytes(),
        );
        cases.push(
            s.replace(
                &format!("startxref\n{xref_at}"),
                "startxref\n99999999999999",
            )
            .into_bytes(),
        );
        let mut p2 = Pdf::new();
        let c = p2.reserve();
        let pages = p2.reserve();
        p2.set(
            pages,
            format!("<< /Type /Pages /Kids [{pages} 0 R {pages} 0 R] >>"),
        );
        p2.set(c, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
        cases.push(p2.table(c, ""));
    }
    // references that chain into each other, and a stream whose /Length refers to itself
    {
        let mut p = Pdf::new();
        let c = p.add("<< /Type /Catalog /Pages 2 0 R >>");
        p.add("3 0 R");
        p.add("2 0 R");
        p.add(b"<< /Length 4 0 R >>\nstream\nabc\nendstream".to_vec());
        cases.push(p.table(c, ""));
    }
    // a broken ToUnicode CMap and a broken font
    {
        let font = "<< /Type /Font /Subtype /Type0 /Encoding /Identity-H /ToUnicode 99 0 R /DescendantFonts 5 >>";
        let (p, root) = doc(&[b"BT /F1 12 Tf <0001> Tj ET"], font, false);
        cases.push(p.table(root, ""));
    }
    for b in &cases {
        let _ = extract_text(b, &Limits::default());
    }
}

/// Truncations and byte flips of valid files never panic.
#[test]
fn truncated_and_corrupted_files_never_panic() {
    let (p, root) = doc(
        &[
            b"BT /F1 12 Tf 72 700 Td [(Hello) -300 (World)] TJ ET",
            b"BT /F1 12 Tf 72 700 Td (Page two) Tj ET",
        ],
        HELVETICA,
        true,
    );
    let mut files = vec![p.table(root, ""), p.xref_stream(root, &[1, 2, 3])];
    let mut q = Pdf::new();
    let cmap: &[u8] = b"1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfrange <00> <FF> <0041> endbfrange";
    let tu = q.add(stream("", cmap));
    let c = q.add("<< /Type /Catalog /Pages 3 0 R >>");
    q.add(format!(
        "<< /Type /Pages /Kids [4 0 R] /Resources << /Font << /F1 << /Subtype /Type1 /ToUnicode {tu} 0 R >> >> >> >>"
    ));
    q.add("<< /Type /Page /Contents 5 0 R >>");
    q.add(stream(
        "/Filter [/ASCIIHexDecode /FlateDecode]",
        b"789c<not hex really>",
    ));
    files.push(q.table(c, ""));
    let mut seed = 0x2545F4914F6CDD1Du64;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for f in &files {
        for cut in (0..f.len()).step_by(3) {
            let _ = extract_text(&f[..cut], &Limits::default());
        }
        for _ in 0..400 {
            let mut g = f.clone();
            for _ in 0..1 + rand() % 4 {
                let at = (rand() % g.len() as u64) as usize;
                g[at] = rand() as u8;
            }
            let _ = extract_text(&g, &Limits::default());
        }
    }
}

#[test]
fn filters_decode() {
    let mut b = Budget::new(1 << 20, "test", "bytes", "--test");
    let d =
        |f: &str| lex::Dict::from_iter([(b"Filter".to_vec(), lex::Obj::Name(f.as_bytes().into()))]);
    assert_eq!(
        filter::decode(&d("ASCIIHexDecode"), b"48 65 6c6C 6>", &mut b).unwrap(),
        b"Hell`"
    );
    assert_eq!(
        filter::decode(&d("ASCII85Decode"), b"<~87cURDZ~>", &mut b).unwrap(),
        b"Hello"
    );
    assert_eq!(
        filter::decode(
            &d("RunLengthDecode"),
            &[2, b'a', b'b', b'c', 254, b'x', 128],
            &mut b
        )
        .unwrap(),
        b"abcxxx"
    );
    // LZW: the classic example from the specification's LZW section
    assert_eq!(
        filter::decode(
            &d("LZWDecode"),
            &[0x80, 0x0B, 0x60, 0x50, 0x22, 0x0C, 0x0C, 0x85, 0x01],
            &mut b
        )
        .unwrap(),
        b"-----A---B"
    );
    assert!(matches!(
        filter::decode(&d("DCTDecode"), b"", &mut b),
        Err(Fail::Unsupported(_))
    ));
}

// ---------------------------------------------------------------------------------------------
// The law review's hostile inputs (PR #136): each must now be refused, or finish quickly and
// within its budgets. The files are small and built here.
// ---------------------------------------------------------------------------------------------

/// One page whose content lists the same stream `times` times.
fn repeated_contents(stream_dict: &str, data: &[u8], times: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let content = p.add(stream(stream_dict, data));
    let parts = vec![format!("{content} 0 R"); times].join(" ");
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents [{parts}] /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// A page drawing form X, which draws itself `fan` times (unfiltered).
fn self_drawing_form(fan: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let form = p.reserve();
    let body = format!("{}BT /F1 1 Tf (x) Tj ET", "/X Do ".repeat(fan));
    let f1 = p.add(HELVETICA);
    p.set(
        form,
        stream(
            &format!(
                "/Type /XObject /Subtype /Form /Resources << /XObject << /X {form} 0 R >> /Font << /F1 {f1} 0 R >> >>"
            ),
            body.as_bytes(),
        ),
    );
    let content = p.add(stream("", b"/X Do"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /XObject << /X {form} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// `n` objects that overlap: each object's header lies inside the one before it, as a stream
/// (all ending at one `endstream`, their /Length wrong) or as a string (nested parentheses), all
/// listed as page-tree kids, and no xref table (the file is rebuilt by a scan).
fn overlapping_objects(n: usize, as_strings: bool) -> Vec<u8> {
    let mut out = b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n".to_vec();
    let kids: Vec<String> = (0..n).map(|k| format!("{} 0 R", k + 3)).collect();
    out.extend_from_slice(
        format!(
            "2 0 obj << /Type /Pages /Kids [{}] /Count {n} >> endobj\n",
            kids.join(" ")
        )
        .as_bytes(),
    );
    let filler = vec![b'x'; 900];
    for k in 0..n {
        if as_strings {
            out.extend_from_slice(format!("{} 0 obj (", k + 3).as_bytes());
        } else {
            out.extend_from_slice(
                format!("{} 0 obj << /Length 999999999 >> stream\n", k + 3).as_bytes(),
            );
        }
        out.extend_from_slice(&filler);
        out.push(b'\n');
    }
    if as_strings {
        out.extend_from_slice(&vec![b')'; n]);
        out.extend_from_slice(b"\nendobj\n");
    } else {
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }
    out.extend_from_slice(b"trailer\n<< /Root 1 0 R >>\n%%EOF\n");
    out
}

/// A page whose font dictionary has `n` keys, each used once by `Tf`.
fn many_keys(n: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let fonts: String = (0..n).map(|i| format!("/F{i} {f1} 0 R ")).collect();
    let fonts = p.add(format!("<< {fonts}>>"));
    let ops: String = (0..n).map(|i| format!("/F{i} 1 Tf ")).collect();
    let content = p.add(stream("", format!("BT {ops}(x) Tj ET").as_bytes()));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font {fonts} 0 R >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// A two-byte compressed stream whose PNG predictor declares rows of 64 MiB, listed `times`
/// times.
fn wide_predictor(times: usize) -> Vec<u8> {
    repeated_contents(
        "/Filter /FlateDecode /DecodeParms << /Predictor 12 /Columns 1048576 /Colors 32 /BitsPerComponent 16 >>",
        &zlib_stored(&[2, 0]),
        times,
    )
}

/// A page tree `levels` deep in which each level is one shared Kids array of `fan` direct
/// dictionaries, all pointing to the next level's array (`fan`^`levels` paths), with one page
/// at the bottom.
fn shared_kids(fan: usize, levels: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let content = p.add(stream("", b"BT /F1 12 Tf (x) Tj ET"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    let mut next = p.add(format!("[{page} 0 R]"));
    for _ in 0..levels {
        let items = vec![format!("<< /Kids {next} 0 R >>"); fan].join(" ");
        next = p.add(format!("[{items}]"));
    }
    p.set(
        pages,
        format!("<< /Type /Pages /Kids {next} 0 R /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// `pages` pages sharing one /Contents array of `times` references to one stream.
fn shared_contents(stream_dict: &str, data: &[u8], times: usize, pages: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let root = p.reserve();
    let f1 = p.add(HELVETICA);
    let content = p.add(stream(stream_dict, data));
    let parts = p.add(format!(
        "[{}]",
        vec![format!("{content} 0 R"); times].join(" ")
    ));
    let kids: Vec<String> = (0..pages)
        .map(|_| {
            let k = p.add(format!(
                "<< /Type /Page /Parent {root} 0 R /Contents {parts} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
            ));
            format!("{k} 0 R")
        })
        .collect();
    p.set(
        root,
        format!(
            "<< /Type /Pages /Kids [{}] /Count {pages} >>",
            kids.join(" ")
        ),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {root} 0 R >>"));
    p.table(catalog, "")
}

/// An empty stream with `filters` ASCIIHex filters, listed `times` times by one page.
fn long_filter_chain(filters: usize, times: usize) -> Vec<u8> {
    let chain = vec!["/AHx"; filters].join(" ");
    repeated_contents(&format!("/Filter [{chain}]"), b"", times)
}

/// A Type0 font whose /W lists `entries` width lists, all one shared array of `widths` numbers.
fn shared_widths(entries: usize, widths: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let list = p.add(format!("[{}]", vec!["500"; widths].join(" ")));
    let w = vec![format!("0 {list} 0 R"); entries].join(" ");
    let cid = p.add(format!(
        "<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X /W [{w}] >>"
    ));
    let to_unicode = p.add(stream(
        "",
        b"1 begincodespacerange <0000> <FFFF> endcodespacerange 1 beginbfchar <0001> <0078> endbfchar",
    ));
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding /Identity-H /DescendantFonts [{cid} 0 R] /ToUnicode {to_unicode} 0 R >>"
    ));
    let content = p.add(stream("", b"BT /F1 12 Tf <0001> Tj ET"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// A simple font whose ToUnicode CMap maps `entries` three-byte codes one by one (`bfchar`).
fn large_cmap(entries: usize) -> Vec<u8> {
    let mut cmap = b"1 begincodespacerange <00> <FF> endcodespacerange\n".to_vec();
    for chunk in (0..entries).collect::<Vec<_>>().chunks(100) {
        cmap.extend_from_slice(format!("{} beginbfchar\n", chunk.len()).as_bytes());
        for &k in chunk {
            cmap.extend_from_slice(format!("<{k:06X}> <{:04X}>\n", 0x4E00 + k % 0x5000).as_bytes());
        }
        cmap.extend_from_slice(b"endbfchar\n");
    }
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let to_unicode = p.add(stream("", &cmap));
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {to_unicode} 0 R >>"
    ));
    let content = p.add(stream("", b"BT /F1 12 Tf (x) Tj ET"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

/// The CPU time this thread has used so far, for [`quick`].
fn cpu_start() -> u64 {
    gaudium_base::host_clock::thread_cpu_ns()
}

/// The work since `start` (from [`cpu_start`]) took under 30 s of this thread's CPU time. CPU
/// time, not wall time: a loaded machine stretches the wall clock of a run, not the work done,
/// and the bound is about the work (a refusal that is not reached by quadratic effort).
fn quick(what: &str, start: u64) {
    let took = std::time::Duration::from_nanos(cpu_start() - start);
    assert!(took.as_secs() < 30, "{what} took {took:?} of CPU time");
}

#[test]
fn unfiltered_streams_are_charged() {
    // review repro 1: the same unfiltered 64 KiB stream listed 200 times, 1 MiB budget
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    let body = [b"BT /F1 12 Tf (a) Tj ET ".as_slice(), &[b' '; 65_536 - 23]].concat();
    let e = extract_text(&repeated_contents("", &body, 200), &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("its streams decode to more than 1048576 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
    // an empty filter array copies too, and is charged the same way
    let e = extract_text(&repeated_contents("/Filter []", &body, 200), &lim).unwrap_err();
    assert!(matches!(e, Fail::TooLarge(_)), "{e}");
    // a single unfiltered stream larger than the budget (Codex's repro: 20 KB, budget 10 bytes)
    let lim = Limits {
        max_decoded: 10,
        ..Limits::default()
    };
    let e = extract_text(&repeated_contents("", &[b' '; 20_000], 1), &lim).unwrap_err();
    assert!(matches!(e, Fail::TooLarge(_)), "{e}");
    // within the budget, the same page is read
    let lim = Limits {
        max_decoded: 1 << 24,
        ..Limits::default()
    };
    let got = extract_text(&repeated_contents("", &body, 2), &lim).unwrap();
    assert_eq!(got.pages[0].split_whitespace().collect::<Vec<_>>(), ["aa"]);
}

#[test]
fn a_form_drawing_itself_stops_at_the_form_cap() {
    // review repro 1b: a form that draws itself 8 times, nested 12 deep (8^11 draws)
    let start = cpu_start();
    let e = extract_text(&self_drawing_form(8), &Limits::default()).unwrap_err();
    quick("the self-drawing form", start);
    assert!(
        e.to_string()
            .contains("it draws more than 100000 form XObjects (--pdf-max-forms)"),
        "{e}"
    );
    // a lower cap stops it sooner; forms within the cap are read
    let lim = Limits {
        max_forms: 3,
        ..Limits::default()
    };
    assert!(matches!(
        extract_text(&self_drawing_form(8), &lim),
        Err(Fail::TooLarge(_))
    ));
    let lim = Limits {
        max_forms: 11,
        ..Limits::default()
    };
    let got = extract_text(&self_drawing_form(0), &lim).unwrap();
    assert_eq!(got.pages[0].trim(), "x");
}

#[test]
fn overlapping_objects_are_charged_not_copied() {
    // review repro 2: 300 overlapping streams (about 276 KiB) rebuilt by a scan; stream data
    // is a span of the file, so the objects take little memory and the file is read
    let file = overlapping_objects(300, false);
    assert!(file.len() < 300 << 10, "{}", file.len());
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    let start = cpu_start();
    let e = extract_text(&file, &lim).unwrap_err();
    quick("overlapping streams", start);
    assert!(matches!(e, Fail::NoText { .. }), "{e}");
    // the same with nested strings: each spans the rest of the file, so the parses are
    // charged to the object budget and stop at it
    let file = overlapping_objects(300, true);
    let start = cpu_start();
    let e = extract_text(&file, &lim).unwrap_err();
    quick("overlapping strings", start);
    assert!(
        e.to_string()
            .contains("its objects take more than 1048576 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
}

#[test]
fn large_dictionaries_stay_linear() {
    // review repro 3: 80,000 keys in one dictionary, each looked up once by `Tf`
    let file = many_keys(80_000);
    let start = cpu_start();
    let got = extract_text(&file, &Limits::default()).unwrap();
    quick("80,000 keys", start);
    assert_eq!(got.pages[0].trim(), "x");
    // the last of a repeated key wins, in a small and in a large dictionary
    for n in [3usize, 50] {
        let keys: String = (0..n).map(|i| format!("/K{i} {i} ")).collect();
        let src = format!("<< {keys}/K1 /Last >>");
        let mut lx = lex::Lexer::new(
            src.as_bytes(),
            0,
            Budget::new(u64::MAX, "test", "bytes", "--test"),
        );
        let o = lx.object(0).unwrap();
        let d = o.as_dict().unwrap();
        assert_eq!(d.get(b"K1").and_then(lex::Obj::as_name), Some(&b"Last"[..]));
        assert_eq!(d.get(b"K2").and_then(lex::Obj::as_int), Some(2));
        assert_eq!(d.iter().count(), n);
    }
}

#[test]
fn predictor_work_is_charged_before_it_starts() {
    // review repro 4: a two-byte stream declaring 64 MiB rows, listed 20 times
    let start = cpu_start();
    let lim = Limits {
        max_decoded: 8 << 20,
        ..Limits::default()
    };
    let e = extract_text(&wide_predictor(20), &lim).unwrap_err();
    quick("the wide predictor", start);
    assert!(
        e.to_string()
            .contains("its streams decode to more than 8388608 bytes"),
        "{e}"
    );
}

#[test]
fn a_page_split_over_streams_keeps_its_state() {
    // Codex repro: the font is selected in the first stream and used in the second
    let (p, root) = doc(&[b"BT /F1 12 Tf 72 700 Td (First) Tj"], HELVETICA, false);
    let mut p = p;
    let second = p.add(stream("", b"0 -14 Td (Second) Tj ET"));
    // the page is the last object written by `doc`: give it both streams
    let page = p.objs.len() as u32 - 1;
    let first = page - 1;
    let body = String::from_utf8(p.objs[page as usize - 1].clone()).unwrap();
    let body = body.replace(
        &format!("/Contents {first} 0 R"),
        &format!("/Contents [{first} 0 R {second} 0 R]"),
    );
    p.set(page, body);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "First\nSecond");
}

#[test]
fn the_symbol_font_uses_its_built_in_encoding() {
    // Codex repro: /BaseFont /Symbol without /Encoding or /ToUnicode
    let symbol = "<< /Type /Font /Subtype /Type1 /BaseFont /Symbol >>";
    let (p, root) = doc(&[b"BT /F1 12 Tf (abg) Tj ET"], symbol, false);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "\u{3b1}\u{3b2}\u{3b3}");
    // a subset tag and a style suffix name the same font; /Differences still apply over it
    let tagged = "<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Symbol,Bold /Encoding << /Differences [98 /x] >> >>";
    let (p, root) = doc(&[b"BT /F1 12 Tf (ab\\245) Tj ET"], tagged, false);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "\u{3b1}x\u{221e}");
    // other fonts keep StandardEncoding
    let (p, root) = doc(&[b"BT /F1 12 Tf (abg) Tj ET"], HELVETICA, false);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "abg");
}

/// A standard font without /Widths takes its built-in widths (ISO 32000-1, 9.6.2.2): they
/// decide where shown text ends, and so where a gap is a word break.
#[test]
fn a_standard_font_without_widths_uses_its_built_in_metrics() {
    let page: &[u8] = b"BT /F1 12 Tf (iiii) Tj 18 0 Td (test) Tj ET";
    let read = |font: &str| {
        let (p, root) = doc(&[page], font, false);
        extract_text(&p.table(root, ""), &Limits::default()).unwrap().pages[0].trim().to_string()
    };
    // four i of Helvetica end at 10.7 units, well before the next run at 18: a word break
    // (read as 500 units each, they would end at 24, past it)
    assert_eq!(read(HELVETICA), "iiii test");
    assert_eq!(read("<< /Type /Font /Subtype /Type1 /BaseFont /ABCDEF+Arial,Bold >>"), "iiii test");
    assert_eq!(read("<< /Type /Font /Subtype /TrueType /BaseFont /TimesNewRomanPS-ItalicMT >>"), "iiii test");
    // Courier is 600 units a glyph: the four i end at 28.8, past the next run
    assert_eq!(read("<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>"), "iiiitest");
    // a font with /Widths keeps using them
    let wide = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 105 /LastChar 105 /Widths [600] >>";
    assert_eq!(read(wide), "iiiitest");
    // a glyph /Differences names takes the width of that glyph (`period`: 278 units)
    let diff = "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding << /Differences [105 /period] >> >>";
    assert_eq!(read(diff), ".... test");
    // a font that is not one of the 14 keeps the fixed fallback width
    assert_eq!(read("<< /Type /Font /Subtype /Type1 /BaseFont /Garamond >>"), "iiiitest");
}

/// ZapfDingbats without /Encoding or /ToUnicode maps its codes through its built-in encoding
/// (to the Dingbats block), as Symbol does; /Differences names its glyphs (`a1` ... `a191`).
#[test]
fn zapf_dingbats_uses_its_built_in_encoding() {
    let zapf = "<< /Type /Font /Subtype /Type1 /BaseFont /ZapfDingbats >>";
    let (p, root) = doc(&[b"BT /F1 12 Tf (34) Tj ET"], zapf, false);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "\u{2713}\u{2714}");
    let diff = "<< /Type /Font /Subtype /Type1 /BaseFont /ZapfDingbats /Encoding << /Differences [65 /a20] >> >>";
    let (p, root) = doc(&[b"BT /F1 12 Tf (A3) Tj ET"], diff, false);
    let got = extract_text(&p.table(root, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "\u{2714}\u{2713}");
}

#[test]
fn a_shared_page_tree_is_walked_once() {
    // second review, repro 1: each level one shared Kids array of 10 direct nodes, 20 levels
    // deep (10^20 paths in a 5 KB file); a node is read once, whichever way it is reached
    let file = shared_kids(10, 20);
    assert!(file.len() < 6_000, "{}", file.len());
    let start = cpu_start();
    let got = extract_text(&file, &Limits::default()).unwrap();
    quick("the shared page tree", start);
    assert_eq!(got.pages.len(), 1);
    assert_eq!(got.pages[0].trim(), "x");
    // every node visited is a step of work, so a small work budget stops the walk
    let lim = Limits {
        max_work: 50,
        ..Limits::default()
    };
    let e = extract_text(&file, &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("it costs more than 50 steps of work (--pdf-max-work)"),
        "{e}"
    );
}

#[test]
fn a_long_filter_chain_read_many_times_is_charged() {
    // second review, repro 2: an empty stream with 10,000 filters, read 10,000 times
    let file = long_filter_chain(10_000, 10_000);
    let start = cpu_start();
    let e = extract_text(&file, &Limits::default()).unwrap_err();
    quick("the long filter chain", start);
    assert!(e.to_string().contains("(--pdf-max-work)"), "{e}");
    // a short chain read a few times is read
    let e = extract_text(&long_filter_chain(3, 3), &Limits::default()).unwrap_err();
    assert!(matches!(e, Fail::NoText { pages: 1 }), "{e}");
}

#[test]
fn empty_reads_are_charged() {
    // second review, repro 3: 100,000 references to one empty stream, shared by 500 pages
    let file = shared_contents("", b"", 100_000, 500);
    let start = cpu_start();
    let e = extract_text(&file, &Limits::default()).unwrap_err();
    quick("the empty reads", start);
    assert!(e.to_string().contains("(--pdf-max-work)"), "{e}");
    // a shared /Contents array is still read for every page
    let got = extract_text(
        &shared_contents("", b"BT /F1 12 Tf (x) Tj ET", 2, 3),
        &Limits::default(),
    )
    .unwrap();
    assert_eq!(got.pages.len(), 3);
    assert!(got.pages.iter().all(|p| p.contains('x')), "{got:?}");
}

#[test]
fn a_shared_width_list_is_charged_by_its_expanded_size() {
    // second review, repro 4: /W lists 1,000 times one shared array of 100,000 widths
    let file = shared_widths(1_000, 100_000);
    let start = cpu_start();
    let e = extract_text(&file, &Limits::default()).unwrap_err();
    quick("the shared width list", start);
    assert!(matches!(e, Fail::TooLarge(_)), "{e}");
    // a few entries are read
    let got = extract_text(&shared_widths(2, 10), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "x");
}

#[test]
fn cmap_entries_are_charged_to_the_object_budget() {
    // second review, repro 5: a ToUnicode CMap of 1,000,000 entries (16 MB decoded)
    let file = large_cmap(1_000_000);
    let got = extract_text(&file, &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "x");
    // the entries it keeps take more memory than 32 MiB: under that budget it is refused,
    // though its 16 MB decode fits
    let lim = Limits {
        max_decoded: 32 << 20,
        ..Limits::default()
    };
    let e = extract_text(&file, &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("its objects take more than 33554432 bytes"),
        "{e}"
    );
}

#[test]
fn glyph_text_is_charged_before_it_is_kept() {
    // Codex repro: one code mapped to 64 characters, shown 10,000 times, 20,000-byte budget
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let dst = "0041".repeat(64);
    let to_unicode = p.add(stream(
        "",
        format!("1 begincodespacerange <00> <FF> endcodespacerange 1 beginbfchar <61> <{dst}> endbfchar")
            .as_bytes(),
    ));
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {to_unicode} 0 R >>"
    ));
    let shown = "61".repeat(10_000);
    let content = p.add(stream(
        "/Filter /ASCIIHexDecode",
        format!(
            "{}>",
            hex(format!("BT /F1 12 Tf <{shown}> Tj ET").as_bytes())
        )
        .as_bytes(),
    ));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let lim = Limits {
        max_decoded: 200_000,
        ..Limits::default()
    };
    let e = extract_text(&p.table(catalog, ""), &lim).unwrap_err();
    assert!(
        e.to_string().contains("its text is more than 200000 bytes"),
        "{e}"
    );
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn a_form_starts_in_the_state_of_its_do() {
    // Codex repro: the font is selected on the page, the form shows text with it
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let form = p.add(stream(
        "/Type /XObject /Subtype /Form",
        b"BT (Inside) Tj ET",
    ));
    let content = p.add(stream(
        "",
        b"BT /F1 12 Tf 72 700 Td (Page) Tj ET /F1 12 Tf /X Do",
    ));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> /XObject << /X {form} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let got = extract_text(&p.table(catalog, ""), &Limits::default()).unwrap();
    assert!(got.pages[0].contains("Inside"), "{:?}", got.pages[0]);
    assert!(got.pages[0].contains("Page"), "{:?}", got.pages[0]);
}

#[test]
fn an_ext_g_state_selects_a_font() {
    // Codex repro: /GS1 << /Font [F 12] >> selects the font that `Tj` shows with
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f = p.add(HELVETICA);
    let content = p.add(stream("", b"/GS1 gs BT 72 700 Td (Hello GS) Tj ET"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /ExtGState << /GS1 << /Font [{f} 0 R 12] >> >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let got = extract_text(&p.table(catalog, ""), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "Hello GS");
}

#[test]
fn budgets_keep_their_spend_on_a_refusal() {
    // a refused charge leaves the spend as it was, and the next charge that fits is counted
    let mut b = Budget::new(10, "test", "steps", "--test");
    b.take(7).unwrap();
    assert!(b.take(4).is_err());
    assert_eq!(b.used(), 7);
    assert_eq!(b.room(), 3);
    b.take(0).unwrap();
    assert_eq!(b.used(), 7);
    b.take(3).unwrap();
    assert_eq!(b.used(), 10);
    assert!(b.take(1).is_err());
    assert_eq!(b.used(), 10);
}

#[test]
fn the_default_work_budget_is_pinned() {
    assert_eq!(Limits::default().max_work, 20_000_000);
}

/// A page that selects `n` distinct simple fonts (each its own object) and shows a code in each.
fn many_fonts(n: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let mut names = Vec::new();
    let mut content = String::from("BT ");
    for i in 0..n {
        let f = p.add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
        names.push(format!("/F{i} {f} 0 R"));
        content.push_str(&format!("/F{i} 12 Tf (x) Tj "));
    }
    content.push_str("ET");
    let c = p.add(stream("", content.as_bytes()));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /MediaBox [0 0 612 792] /Contents {c} 0 R /Resources << /Font << {} >> >> >>",
        names.join(" ")
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn simple_font_tables_are_charged_to_the_object_budget() {
    // Codex repro: 2,000 distinct simple fonts, each keeping a 256-entry code table
    let file = many_fonts(2_000);
    assert!(file.len() < 300_000, "{}", file.len());
    let lim = Limits {
        max_decoded: 4 << 20,
        ..Limits::default()
    };
    let e = extract_text(&file, &lim).unwrap_err();
    assert!(
        e.to_string()
            .contains("its objects take more than 4194304 bytes"),
        "{e}"
    );
    // under the default limits the same page is read, and a few fonts fit the small budget
    let got = extract_text(&file, &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "x".repeat(2_000));
    let got = extract_text(&many_fonts(20), &lim).unwrap();
    assert_eq!(got.pages[0].trim(), "x".repeat(20));
}

/// The offset the last `startxref` of a file names.
fn last_startxref(file: &[u8]) -> u64 {
    let at = file
        .windows(9)
        .rposition(|w| w == b"startxref")
        .expect("a startxref")
        + 9;
    std::str::from_utf8(&file[at..])
        .ok()
        .and_then(|t| t.split_whitespace().next())
        .and_then(|t| t.parse().ok())
        .expect("its offset")
}

/// `base` with an incremental update appended: an xref section (classic table or xref stream)
/// whose entries are `entries` (object number, `None` for free or `Some(offset)`), chained to
/// the base file's own section by /Prev.
fn updated(
    base: &[u8],
    root: u32,
    size: u32,
    entries: &[(u32, Option<u64>)],
    as_stream: bool,
) -> Vec<u8> {
    let entries: Vec<(u32, Option<(u64, u16)>)> = entries
        .iter()
        .map(|&(num, off)| (num, off.map(|o| (o, 0))))
        .collect();
    updated_gen(base.to_vec(), root, size, &entries, as_stream)
}

/// `updated` for a file whose update appended objects already (`out` is `base` plus them),
/// with entries that give each in-use object its generation (`Some((offset, generation))`).
fn updated_gen(
    out: Vec<u8>,
    root: u32,
    size: u32,
    entries: &[(u32, Option<(u64, u16)>)],
    as_stream: bool,
) -> Vec<u8> {
    let prev = last_startxref(&out);
    let mut out = out;
    let at = out.len();
    if as_stream {
        // W [1 4 2], unfiltered, one row per entry
        let mut rows = Vec::new();
        let mut index = Vec::new();
        for (num, off) in entries {
            index.push(format!("{num} 1"));
            // type 1 at the offset with its generation, or type 0 (free, next generation 1)
            rows.push(u8::from(off.is_some()));
            rows.extend_from_slice(&(off.map_or(0, |o| o.0) as u32).to_be_bytes());
            rows.extend_from_slice(&off.map_or(1, |o| o.1).to_be_bytes());
        }
        out.extend_from_slice(format!("{size} 0 obj\n").as_bytes());
        out.extend_from_slice(&stream(
            &format!(
                "/Type /XRef /Size {} /W [1 4 2] /Index [{}] /Root {root} 0 R /Prev {prev}",
                size + 1,
                index.join(" ")
            ),
            &rows,
        ));
        out.extend_from_slice(b"\nendobj\n");
    } else {
        out.extend_from_slice(b"xref\n");
        for (num, off) in entries {
            let line = match off {
                Some((o, g)) => format!("{num} 1\n{o:010} {g:05} n\r\n"),
                None => format!("{num} 1\n0000000000 00001 f\r\n"),
            };
            out.extend_from_slice(line.as_bytes());
        }
        out.extend_from_slice(
            format!("trailer\n<< /Size {size} /Root {root} 0 R /Prev {prev} >>\n").as_bytes(),
        );
    }
    out.extend_from_slice(format!("startxref\n{at}\n%%EOF\n").as_bytes());
    out
}

#[test]
fn a_freed_object_stays_deleted() {
    // Codex repro: an update frees the second page's content stream (object 6)
    let (p, root) = doc(
        &[
            b"BT /F1 12 Tf (Kept) Tj ET",
            b"BT /F1 12 Tf (Deleted secret) Tj ET",
        ],
        HELVETICA,
        false,
    );
    let base = p.table(root, "");
    assert_eq!(text_of(&base).unwrap(), vec!["Kept", "Deleted secret"]);
    let size = p.objs.len() as u32 + 1;
    // freed in a classic table
    let file = updated(&base, root, size, &[(6, None)], false);
    assert_eq!(text_of(&file).unwrap(), vec!["Kept", ""]);
    // freed by a type-0 entry of an xref stream
    let file = updated(&base, root, size, &[(6, None)], true);
    assert_eq!(text_of(&file).unwrap(), vec!["Kept", ""]);
    // an update that keeps the object (an in-use entry at its old offset) still reads it
    let at = (base.windows(8).position(|w| w == b"\n6 0 obj").unwrap() + 1) as u64;
    let file = updated(&base, root, size, &[(6, Some(at))], false);
    assert_eq!(text_of(&file).unwrap(), vec!["Kept", "Deleted secret"]);
}

#[test]
fn a_stale_generation_never_reads_the_reused_number() {
    // Codex repro: an update frees object 6 (the second page's content stream) and reuses its
    // number as `6 1 obj`; the page still says `/Contents 6 0 R`, which must read as null (the
    // value of a reference to a missing object), not as the unrelated replacement
    let (p, root) = doc(
        &[b"BT /F1 12 Tf (Kept) Tj ET", b"BT /F1 12 Tf (Old) Tj ET"],
        HELVETICA,
        false,
    );
    let base = p.table(root, "");
    assert_eq!(text_of(&base).unwrap(), vec!["Kept", "Old"]);
    let size = p.objs.len() as u32 + 1;
    let page2 = 7u32;
    let page2_body = String::from_utf8(p.objs[page2 as usize - 1].clone()).unwrap();
    assert!(page2_body.contains("/Contents 6 0 R"));
    for as_stream in [false, true] {
        let mut out = base.clone();
        let new6 = out.len() as u64;
        out.extend_from_slice(b"6 1 obj\n");
        out.extend_from_slice(&stream("", b"BT /F1 12 Tf (Replacement) Tj ET"));
        out.extend_from_slice(b"\nendobj\n");
        // the stale reference reads null: the page is empty, the document is still read
        let file = updated_gen(out.clone(), root, size, &[(6, Some((new6, 1)))], as_stream);
        assert_eq!(
            text_of(&file).unwrap(),
            vec!["Kept", ""],
            "as_stream={as_stream}"
        );
        // a page updated to name the new generation reads the replacement
        let new7 = out.len() as u64;
        out.extend_from_slice(format!("{page2} 0 obj\n").as_bytes());
        out.extend_from_slice(page2_body.replace("6 0 R", "6 1 R").as_bytes());
        out.extend_from_slice(b"\nendobj\n");
        let file = updated_gen(
            out,
            root,
            size,
            &[(6, Some((new6, 1))), (page2, Some((new7, 0)))],
            as_stream,
        );
        assert_eq!(
            text_of(&file).unwrap(),
            vec!["Kept", "Replacement"],
            "as_stream={as_stream}"
        );
    }
    // an entry whose generation disagrees with the header at its offset reads null too: the
    // update says `6 0` sits where the file holds `6 1 obj`
    let mut out = base.clone();
    let new6 = out.len() as u64;
    out.extend_from_slice(b"6 1 obj\n");
    out.extend_from_slice(&stream("", b"BT /F1 12 Tf (Replacement) Tj ET"));
    out.extend_from_slice(b"\nendobj\n");
    let file = updated_gen(out.clone(), root, size, &[(6, Some((new6, 0)))], false);
    assert_eq!(text_of(&file).unwrap(), vec!["Kept", ""]);
    // with the cross-reference data lost, the scan finds `6 1 obj` last and the stale
    // reference still reads null
    let mut damaged = out;
    damaged.extend_from_slice(format!("trailer\n<< /Root {root} 0 R >>\n%%EOF\n").as_bytes());
    let cut = damaged.windows(9).position(|w| w == b"startxref").unwrap();
    damaged[cut..cut + 9].copy_from_slice(b"startxreg");
    assert_eq!(text_of(&damaged).unwrap(), vec!["Kept", ""]);
}

#[test]
fn objects_in_object_streams_have_generation_zero() {
    // the catalog, the page tree and the page sit in an object stream: `N 0 R` reads them,
    // while a reference of generation 1 to the packed page reads null
    let (mut p, root) = doc(&[b"BT /F1 12 Tf (Packed) Tj ET"], HELVETICA, false);
    let file = p.xref_stream(root, &[1, 2, 5]);
    assert_eq!(text_of(&file).unwrap(), vec!["Packed"]);
    let body = String::from_utf8(p.objs[1].clone()).unwrap();
    assert!(body.contains("/Kids [5 0 R]"));
    p.set(2, body.replace("/Kids [5 0 R]", "/Kids [5 1 R]"));
    let file = p.xref_stream(root, &[1, 2, 5]);
    // the page tree's only kid reads null: no page is left
    assert!(matches!(text_of(&file), Err(Fail::NoText { pages: 0 })));
}

#[test]
fn a_hybrid_tables_free_entries_yield_to_its_stream() {
    // a hybrid file: the table leaves the objects of the object stream free, and its /XRefStm
    // lists them in the stream
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Packed objects) Tj ET"],
        HELVETICA,
        true,
    );
    let mut file = p.xref_stream(root, &[1, 2, 3]);
    let stm = last_startxref(&file);
    let at = file.len();
    file.extend_from_slice(
        format!(
            "xref\n0 4\n0000000000 65535 f\r\n0000000000 00000 f\r\n0000000000 00000 f\r\n0000000000 00000 f\r\ntrailer\n<< /Size {} /Root {root} 0 R /XRefStm {stm} >>\nstartxref\n{at}\n%%EOF\n",
            p.objs.len() + 3
        )
        .as_bytes(),
    );
    assert_eq!(text_of(&file).unwrap(), vec!["Packed objects"]);
}

/// The heap `f` holds at its peak, as the allocator counts it on this thread.
fn peak_heap<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let meter = gaudium_base::heap_meter::Metered::start(u64::MAX);
    let got = f();
    let peak = gaudium_base::heap_meter::reading().expect("the meter is on").peak;
    drop(meter);
    (got, peak)
}

/// A one-page document (read through a classic table) whose newer cross-reference section is
/// a compressed xref stream of `258 * repeats + 1` one-byte rows of `byte`, for objects
/// numbered from 1000. With `/W [0 1 0]` each row is an object at an offset, with `/W [1 0 0]`
/// each row is its type (0: a free entry; any other byte: an entry kept nowhere).
fn xref_rows(w: &str, byte: u8, repeats: usize) -> Vec<u8> {
    let rows = 258 * repeats + 1;
    let (p, root) = doc(&[b"BT /F1 12 Tf (x) Tj ET"], HELVETICA, false);
    let mut file = p.table(root, "");
    let prev = last_startxref(&file);
    let at = file.len();
    file.extend_from_slice(format!("{} 0 obj\n", p.objs.len() + 1).as_bytes());
    file.extend_from_slice(&stream(
        &format!(
            "/Type /XRef /Size {} /W {w} /Index [1000 {rows}] /Root {root} 0 R /Prev {prev} /Filter /FlateDecode",
            1000 + rows
        ),
        &zlib_run(byte, repeats),
    ));
    file.extend_from_slice(format!("\nendobj\nstartxref\n{at}\n%%EOF\n").as_bytes());
    file
}

#[test]
fn xref_stream_rows_are_charged() {
    // third review, repro 1: about 10.3M one-byte rows in a 63 KB file; every entry the
    // cross-reference map keeps is charged to the object budget (here 16 MiB)
    let lim = Limits {
        max_decoded: 16 << 20,
        ..Limits::default()
    };
    for (w, byte) in [("[0 1 0]", b'a'), ("[1 0 0]", 0u8)] {
        let file = xref_rows(w, byte, 40_000);
        assert!(file.len() < 70_000, "{}", file.len());
        let start = cpu_start();
        let (got, peak) = peak_heap(|| extract_text(&file, &lim));
        quick("the xref rows", start);
        let e = got.unwrap_err();
        assert!(
            e.to_string()
                .contains("its objects take more than 16777216 bytes"),
            "{w}: {e}"
        );
        assert!(peak < 64 << 20, "{w}: {peak}");
    }
    // rows that keep no entry still cost a step each
    let file = xref_rows("[1 0 0]", b'a', 40_000);
    let e = extract_text(
        &file,
        &Limits {
            max_work: 1_000_000,
            ..Limits::default()
        },
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .contains("it costs more than 1000000 steps of work (--pdf-max-work)"),
        "{e}"
    );
    // a few rows: the document is read through its older section
    for (w, byte) in [("[0 1 0]", b'a'), ("[1 0 0]", 0u8), ("[1 0 0]", b'a')] {
        let got = extract_text(&xref_rows(w, byte, 4), &Limits::default()).unwrap();
        assert_eq!(got.pages[0].trim(), "x", "{w}");
    }
}

/// A page whose content is the first of `levels` streams, each holding an array of `items`
/// numbers in its dictionary and naming the next one as its /Length (a stream, so its data is
/// found by its `endstream`); reading the first stream reads every other one.
fn length_chain(levels: usize, items: usize) -> Vec<u8> {
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let first = p.objs.len() as u32 + 1;
    let array = vec!["0"; items].join(" ");
    for k in 0..levels as u32 {
        let length = if k + 1 < levels as u32 {
            format!("{} 0 R", first + k + 1)
        } else {
            "22".to_string()
        };
        let mut body = format!("<< /A [{array}] /Length {length} >>\nstream\n").into_bytes();
        body.extend_from_slice(b"BT /F1 12 Tf (x) Tj ET\nendstream");
        p.add(body);
    }
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {first} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn a_length_chain_is_charged_level_by_level() {
    // third review, repro 2: 31 streams, each holding 20,000 numbers (about 0.8 MB of objects,
    // under the 1 MiB budget alone), each one's /Length the next one; the objects a parse holds
    // are charged before it reads its /Length, so the next level has only the room left
    let file = length_chain(31, 20_000);
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    let (got, peak) = peak_heap(|| extract_text(&file, &lim));
    let e = got.unwrap_err();
    assert!(
        e.to_string()
            .contains("its objects take more than 1048576 bytes (--pdf-max-inflate-mb)"),
        "{e}"
    );
    assert!(peak < 6 << 20, "{peak}");
    // a short chain within the budget is read
    let got = extract_text(&length_chain(3, 10), &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "x");
}

/// A page that selects F1 (with `select`: `Tf`, or an ExtGState's /Font), a simple font whose
/// ToUnicode CMap keeps `entries` entries, then shows a string in an array of `items` numbers
/// that follows the selection right away.
fn font_then_operands(select: &str, entries: usize, items: usize) -> Vec<u8> {
    let mut cmap = b"1 begincodespacerange <00> <FF> endcodespacerange\n".to_vec();
    for chunk in (0..entries).collect::<Vec<_>>().chunks(100) {
        cmap.extend_from_slice(format!("{} beginbfchar\n", chunk.len()).as_bytes());
        for &k in chunk {
            cmap.extend_from_slice(format!("<{k:06X}> <0041>\n").as_bytes());
        }
        cmap.extend_from_slice(b"endbfchar\n");
    }
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let to_unicode = p.add(stream("", &cmap));
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode {to_unicode} 0 R >>"
    ));
    let content = format!("BT {select} [(x) {}] TJ ET", vec!["0"; items].join(" "));
    let content = p.add(stream("", content.as_bytes()));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> /ExtGState << /G << /Font [{f1} 0 R 12] >> >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn operands_after_a_font_have_the_room_it_leaves() {
    // third review, the content-stream case of repro 2: a font whose CMap keeps about 2.9 MB,
    // then an array of about 1.6 MB, each under the 4 MiB budget alone; the operands that
    // follow a font read have only the room the font leaves
    let lim = Limits {
        max_decoded: 4 << 20,
        ..Limits::default()
    };
    for select in ["/F1 12 Tf", "/G gs"] {
        let e = extract_text(&font_then_operands(select, 25_000, 40_000), &lim).unwrap_err();
        assert!(
            e.to_string()
                .contains("its objects take more than 4194304 bytes"),
            "{select}: {e}"
        );
        // each alone is read
        let got = extract_text(&font_then_operands(select, 25_000, 10), &lim).unwrap();
        assert_eq!(got.pages[0].trim(), "x", "{select}");
        let got = extract_text(&font_then_operands(select, 10, 40_000), &lim).unwrap();
        assert_eq!(got.pages[0].trim(), "x", "{select}");
    }
}

/// A page showing `258 * repeats + 1` one-byte codes in a composite font whose embedded CMap
/// has one one-byte codespace range and 255 four-byte ranges none of the codes is in. The
/// string is split over three content streams, the codes compressed.
fn composite_glyphs(repeats: usize) -> Vec<u8> {
    let mut space = String::from("256 begincodespacerange\n<00> <00>\n");
    for k in 0..255u32 {
        space.push_str(&format!("<{:08X}> <{:08X}>\n", 2 * k, 2 * k + 1));
    }
    space.push_str("endcodespacerange\n");
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let enc = p.add(stream("/Type /CMap", space.as_bytes()));
    let cid = p.add("<< /Type /Font /Subtype /CIDFontType2 /BaseFont /X >>");
    let f1 = p.add(format!(
        "<< /Type /Font /Subtype /Type0 /BaseFont /X /Encoding {enc} 0 R /DescendantFonts [{cid} 0 R] >>"
    ));
    let a = p.add(stream("", b"BT /F1 12 Tf ("));
    let b = p.add(stream("/Filter /FlateDecode", &zlib_run(b'a', repeats)));
    let c = p.add(stream("", b") Tj ET"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents [{a} 0 R {b} 0 R {c} 0 R] /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    p.table(catalog, "")
}

#[test]
fn composite_glyphs_cost_a_step_each() {
    // third review, repro 3: 5.2M codes in a 39 KB file, each tried against 256 codespace
    // ranges; the ranges are indexed, and each code is a step of work
    let file = composite_glyphs(20_000);
    assert!(file.len() < 45_000, "{}", file.len());
    let start = cpu_start();
    let e = extract_text(&file, &Limits::default()).unwrap_err();
    quick("the composite glyphs", start);
    assert!(matches!(e, Fail::NoText { pages: 1 }), "{e}");
    let e = extract_text(
        &file,
        &Limits {
            max_work: 1_000_000,
            ..Limits::default()
        },
    )
    .unwrap_err();
    assert!(
        e.to_string()
            .contains("it costs more than 1000000 steps of work (--pdf-max-work)"),
        "{e}"
    );
}

#[test]
fn indexed_codespace_ranges_give_the_lengths_a_scan_gives() {
    // overlapping and nested ranges of each length, against a scan of every range
    let ranges: Vec<(usize, u32, u32)> = vec![
        (1, 0x00, 0x1F),
        (1, 0x10, 0x18),
        (1, 0x80, 0x9F),
        (2, 0x8140, 0x9FFC),
        (2, 0x8000, 0x8150),
        (2, 0xE040, 0xFCFC),
        (3, 0x00A0_0000, 0x00A0_FFFF),
        (4, 0x2000_0000, 0x2FFF_FFFF),
        (4, 0x2100_0000, 0x2100_00FF),
    ];
    let mut src = format!("{} begincodespacerange\n", ranges.len());
    for &(n, lo, hi) in &ranges {
        let w = 2 * n;
        src.push_str(&format!("<{lo:0w$X}> <{hi:0w$X}>\n"));
    }
    src.push_str("endcodespacerange\n");
    let mut mem = Budget::new(u64::MAX, "test", "bytes", "--test");
    let mut work = Budget::new(u64::MAX, "test", "steps", "--test");
    let m = font::CMap::parse(src.as_bytes(), &mut mem, &mut work).unwrap();
    let scan = |b: &[u8]| -> Option<usize> {
        for n in 1..=4usize.min(b.len()) {
            let c = b[..n].iter().fold(0u32, |a, &x| a << 8 | u32::from(x));
            if ranges
                .iter()
                .any(|&(sn, lo, hi)| sn == n && (lo..=hi).contains(&c))
            {
                return Some(n);
            }
        }
        Some(1)
    };
    let mut x = 0x2545_F491u32;
    for _ in 0..20_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let b = x.to_be_bytes();
        for len in 1..=4 {
            assert_eq!(m.code_len(&b[..len]), scan(&b[..len]), "{:02X?}", &b[..len]);
        }
    }
    for b in [
        &[0x81u8, 0x40][..],
        &[0x20, 0, 0, 0],
        &[0x9F],
        &[0xA0, 0x00, 0x05],
    ] {
        assert_eq!(m.code_len(b), scan(b), "{b:02X?}");
    }
    let none = font::CMap::parse(b"", &mut mem, &mut work).unwrap();
    assert_eq!(none.code_len(b"ab"), None);
}

#[test]
fn the_heap_a_read_holds_is_capped() {
    // the backstop: a read that holds more heap than --pdf-max-heap-mb is refused at the next
    // charge, whatever path holds it (here a 1M-entry CMap, about 115 MB, within its budgets)
    let file = large_cmap(1_000_000);
    let lim = Limits {
        max_heap: 32 << 20,
        ..Limits::default()
    };
    let (got, peak) = peak_heap(|| extract_text(&file, &lim));
    let e = got.unwrap_err();
    assert!(
        e.to_string()
            .contains("reading it holds more than 33554432 bytes of memory (--pdf-max-heap-mb)"),
        "{e}"
    );
    // it may pass the cap by what is allocated between two charges (here a hash table that
    // doubles); unchecked, this read holds about 200 MB
    assert!(peak < 64 << 20, "{peak}");
    // the meter is on only while a PDF is read
    assert_eq!(gaudium_base::heap_meter::reading(), None);
    let got = extract_text(&file, &Limits::default()).unwrap();
    assert_eq!(got.pages[0].trim(), "x");
    assert_eq!(gaudium_base::heap_meter::reading(), None);
}

#[test]
fn the_default_heap_cap_is_pinned() {
    assert_eq!(Limits::default().max_heap, 1024 << 20);
    // above what the byte budgets may hold together
    let l = Limits::default();
    assert!(l.max_heap >= 3 * l.max_decoded);
}

#[test]
fn a_shared_filter_name_is_not_copied_per_use() {
    // Codex repro: a 64 KiB name, one indirect object, listed 1,000 times in /Filter
    let mut p = Pdf::new();
    let catalog = p.reserve();
    let pages = p.reserve();
    let f1 = p.add(HELVETICA);
    let name = p.add(format!("/{}", "N".repeat(65_536)));
    let filters = vec![format!("{name} 0 R"); 1_000].join(" ");
    let content = p.add(stream(&format!("/Filter [{filters}]"), b"x"));
    let page = p.add(format!(
        "<< /Type /Page /Parent {pages} 0 R /Contents {content} 0 R /Resources << /Font << /F1 {f1} 0 R >> >> >>"
    ));
    p.set(
        pages,
        format!("<< /Type /Pages /Kids [{page} 0 R] /Count 1 >>"),
    );
    p.set(catalog, format!("<< /Type /Catalog /Pages {pages} 0 R >>"));
    let file = p.table(catalog, "");
    assert!(file.len() < 80_000, "{}", file.len());
    let lim = Limits {
        max_decoded: 1 << 20,
        ..Limits::default()
    };
    let (got, peak) = peak_heap(|| extract_text(&file, &lim));
    // the unknown filter leaves the page without text; the names are never copied
    assert!(matches!(got, Err(Fail::NoText { pages: 1 })), "{got:?}");
    assert!(peak < 8 << 20, "{peak}");
}

/// A font whose printable glyphs are all 500 units wide.
fn wide_font() -> String {
    format!(
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /FirstChar 32 /LastChar 126 /Widths [{}] >>",
        vec!["500"; 95].join(" ")
    )
}

#[test]
fn rotated_text_splits_into_words_and_lines_like_unrotated() {
    // Codex repro: gaps measured on the page's axes merged rotated words ("HelloWorld")
    let font = wide_font();
    for m in [
        "1 0 0 1",
        "0 1 -1 0",
        "-1 0 0 -1",
        "0 -1 1 0",
        "0.7071 0.7071 -0.7071 0.7071",
    ] {
        let words = format!("BT /F1 12 Tf {m} 100 100 Tm (Hello) Tj 36 0 Td (World) Tj ET");
        let (p, root) = doc(&[words.as_bytes()], &font, false);
        assert_eq!(
            text_of(&p.table(root, "")).unwrap(),
            vec!["Hello World"],
            "{m}"
        );
        // a glyph's advance later on the same baseline: no space
        let joined = format!("BT /F1 12 Tf {m} 100 100 Tm (Hel) Tj 18 0 Td (lo) Tj ET");
        let (p, root) = doc(&[joined.as_bytes()], &font, false);
        assert_eq!(text_of(&p.table(root, "")).unwrap(), vec!["Hello"], "{m}");
        // a move across the baseline: a new line
        let lines = format!("BT /F1 12 Tf {m} 100 100 Tm (Hello) Tj 0 -14 Td (World) Tj ET");
        let (p, root) = doc(&[lines.as_bytes()], &font, false);
        assert_eq!(
            text_of(&p.table(root, "")).unwrap(),
            vec!["Hello\nWorld"],
            "{m}"
        );
    }
}

/// The text of a page that shows "Before", then the inline image `image`, then "After".
fn around_image(image: &[u8]) -> Vec<String> {
    let mut c = b"BT /F1 12 Tf 72 700 Td (Before) Tj ET\n".to_vec();
    c.extend_from_slice(image);
    c.extend_from_slice(b"\nBT /F1 12 Tf 72 680 Td (After) Tj ET");
    let (p, root) = doc(&[&c], HELVETICA, false);
    text_of(&p.table(root, "")).unwrap()
}

#[test]
fn inline_image_bytes_holding_ei_do_not_end_the_image() {
    let want = vec!["Before\nAfter".to_string()];
    // Codex repro: an unfiltered 8x1 8-bit gray image whose samples are " EI (xxx" ended at
    // the first " EI ", and the "(" left over swallowed the rest of the page
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS /G ID  EI (xxx\nEI"),
        want
    );
    // its size from its width, components and bits: rows padded to whole bytes
    assert_eq!(
        around_image(b"BI /W 20 /H 2 /BPC 1 /CS /DeviceGray ID  EI (x EI\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 1 /H 3 /BPC 8 /CS /RGB ID  EI (xxxx\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 40 /H 2 /IM true ID  EI (xxxxx\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS [/I /RGB 1 <000000ffffff>] ID  EI (xxx EI"),
        want
    );
    // a declared length (PDF 2.0), and the end markers of the ASCII filters
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS /G /F /Fl /L 8 ID  EI (xxx\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS /G /F /A85 ID  EI (xxx~>\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 1 /H 1 /BPC 8 /CS /G /F [/AHx] ID 41>\nEI"),
        want
    );
    // no framing the reader knows (a filter it cannot size): the first EI that operators
    // follow ends it, so the candidate inside the data is passed over
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS /G /F /DCT ID \xff\xd8 EI (xxx\xff\xd9\nEI"),
        want
    );
    assert_eq!(
        around_image(b"BI /W 8 /H 1 /BPC 8 /CS /CS0 ID  EI \x01\x02 EI  EI \nEI"),
        want
    );
    // a declared size that is wrong (no EI after it) falls back to the checked scan
    assert_eq!(
        around_image(b"BI /W 2 /H 1 /BPC 8 /CS /G ID abc EI (x EI"),
        want
    );
    // an image that runs to the end of the content
    let (p, root) = doc(
        &[b"BT /F1 12 Tf 72 700 Td (Only) Tj ET BI /W 99 /H 99 /BPC 8 /CS /G ID  EI (x"],
        HELVETICA,
        false,
    );
    assert_eq!(text_of(&p.table(root, "")).unwrap(), vec!["Only"]);
}

#[test]
fn the_check_of_an_inline_images_end_is_charged_to_the_work_budget() {
    // many candidate ends inside unsized data: each check is charged, so the work stops at
    // its cap
    let mut c = b"BI /W 8 /H 1 /BPC 8 /CS /CS0 ID ".to_vec();
    for _ in 0..20_000 {
        c.extend_from_slice(b" EI (");
    }
    let (p, root) = doc(&[&c], HELVETICA, false);
    let lim = Limits {
        max_work: 10_000,
        ..Limits::default()
    };
    let e = extract_text(&p.table(root, ""), &lim).unwrap_err();
    assert!(e.to_string().contains("--pdf-max-work"), "{e}");
}

#[test]
fn a_read_inside_a_request_counts_what_the_request_holds() {
    // a request that already holds 950 KB of its 1 MiB: a read that would hold more than the
    // rest is refused, though it is far under its own cap
    let big = format!("BT /F1 12 Tf 72 700 Td ({}) Tj ET", "A".repeat(120_000));
    let (p, root) = doc(&[big.as_bytes()], HELVETICA, false);
    let file = p.table(root, "");
    let lim = Limits {
        max_heap: 1 << 20,
        ..Limits::default()
    };
    let mut req = Request::new(&lim);
    let held = std::hint::black_box(vec![1u8; 950_000]);
    req.admit().unwrap();
    let mut own = lim;
    own.max_heap = 64 << 20;
    let e = extract_text(&file, &own).unwrap_err();
    assert!(
        e.to_string().contains(
            "reading it, with the request's documents before it, holds more than 1048576 bytes of memory (--pdf-max-heap-mb)"
        ),
        "{e}"
    );
    // with the request's memory released, the same read fits
    drop(held);
    assert!(extract_text(&file, &own).is_ok());
    drop(req);
    assert_eq!(gaudium_base::heap_meter::reading(), None);
}

#[test]
fn a_request_budget_counts_documents_and_text_together() {
    let lim = Limits {
        max_docs: 3,
        max_decoded: 100,
        ..Limits::default()
    };
    let mut req = Request::new(&lim);
    for _ in 0..3 {
        req.admit().unwrap();
    }
    let e = req.admit().unwrap_err();
    assert_eq!(
        e.to_string(),
        "the request's documents are too large together: there are more than 3 documents (--pdf-max-docs)"
    );
    req.keep(60).unwrap();
    let e = req.keep(41).unwrap_err();
    assert_eq!(
        e.to_string(),
        "the request's documents are too large together: their text is more than 100 bytes (--pdf-max-inflate-mb)"
    );
    req.keep(40).unwrap();
}

#[test]
fn the_default_document_count_is_pinned() {
    assert_eq!(Limits::default().max_docs, 100);
}
