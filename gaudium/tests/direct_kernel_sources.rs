//! Notices a kernel source edit that needs new Direct pins.
//!
//! A Direct engine launches a TPC object only when its text matches a digest in the Rust source.
//! Kernels build on the SDK host, so the ordinary suite never sees an object: an edit to a source
//! that a pinned object is built from passes every host check, and the engine then refuses the
//! rebuilt object at load. `kernels/tpc/direct_sources.txt` records which source each pinned
//! object was built from, and the digests of those sources and of the headers they include.
//! After an edit:
//!
//! 1. rebuild the kernels, and update the pins of the objects whose text changed;
//! 2. run the `--ignored` tests that take `GAUDIUM_KERNELS` against the rebuilt directory;
//! 3. `GAUDIUM_KERNELS=<dir> GAUDIUM_UPDATE_KERNEL_SOURCES=1 cargo test --test
//!    direct_kernel_sources`. It records nothing unless every object is built from the current
//!    source and has a pinned text.

use g2cf_exec::kernel::Kernel;
use g2cf_proto::crypto::sha384;
use gaudium::sha256::sha256_hex;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const UPDATE_VAR: &str = "GAUDIUM_UPDATE_KERNEL_SOURCES";
/// Named by a Direct test that checks it is absent, never launched.
const UNUSED: &str = "qsa_select_gaudi2.o";

/// The object names and the text digests in the Direct engines' sources.
fn literals(dir: &Path, objects: &mut BTreeSet<String>, pins: &mut BTreeSet<String>) {
    literals_in(dir, dir, objects, pins);
}

fn literals_in(
    root: &Path,
    dir: &Path,
    objects: &mut BTreeSet<String>,
    pins: &mut BTreeSet<String>,
) {
    for path in fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        if path.is_dir() {
            literals_in(root, &path, objects, pins);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = fs::read_to_string(&path).unwrap();
            let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy();
            let direct = rel.contains("direct")
                || rel.contains("lbf16")
                || rel.contains("nemochonk")
                || rel.contains("draft_shortlist");
            for s in text.split('"') {
                let name = |b: u8| b.is_ascii_alphanumeric() || b"_.".contains(&b);
                if direct && s.ends_with("_gaudi2.o") && s.bytes().all(name) {
                    objects.insert(s.to_string());
                } else if s.len() == 96 && s.bytes().all(|b| b.is_ascii_hexdigit()) {
                    pins.insert(s.to_string());
                }
            }
        }
    }
}

/// A named section of a 32-bit little-endian TPC object.
fn section<'a>(object: &'a [u8], name: &str, label: &str) -> &'a [u8] {
    let word = |at: usize| u32::from_le_bytes(object[at..at + 4].try_into().unwrap()) as usize;
    let half = |at: usize| u16::from_le_bytes(object[at..at + 2].try_into().unwrap()) as usize;
    let (table, entry, count, strings) = (word(32), half(46), half(48), half(50));
    let body = |i: usize| {
        let at = table + i * entry;
        &object[word(at + 16)..word(at + 16) + word(at + 20)]
    };
    let want = [name.as_bytes(), &[0]].concat();
    let found = (1..count).find(|i| body(strings)[word(table + i * entry)..].starts_with(&want));
    body(found.unwrap_or_else(|| panic!("{label}: no section {name}")))
}

/// Where the load or the store unit takes S0 in the instruction right behind a move into S0 by the
/// load unit. The card then sees S0 as it was before the move (measured: a kernel with the pair is
/// wrong, the same words with S3 are right). tpc-clang takes the short way for S0 as for the others,
/// and the simulator does not show the difference.
fn stale_s0(text: &[u8]) -> Option<usize> {
    const S0: u128 = 0x40;
    let mut moved = false;
    for (at, pair) in text.chunks_exact(32).enumerate() {
        let half = |i: usize| u128::from_le_bytes(pair[i..i + 16].try_into().unwrap());
        // one instruction of an arithmetic and a memory half, or two of a half each
        let memory = match (half(0), half(16)) {
            (loops, _) if loops & 1 == 0 && loops >> 2 & 63 == 0x22 => vec![None],
            (lo, hi) if lo & 1 == 0 => vec![Some(hi)],
            (lo, hi) => [lo, hi].map(|h| (h & 3 == 3).then_some(h)).to_vec(),
        };
        for m in memory.into_iter().map(Option::unwrap_or_default) {
            if moved && (m >> 2 & 255 == S0 || m >> 45 & 255 == S0) {
                return Some(32 * at);
            }
            moved = m >> 18 & 31 == 5 && m >> 10 & 255 == S0;
        }
    }
    None
}

#[test]
fn a_read_of_s0_right_behind_a_move_into_it_is_found() {
    let word = |lo: u128, hi: u128| [lo.to_le_bytes(), hi.to_le_bytes()].concat();
    // mov.f32 S0, S28 with a vector move beside it, then ld_l_v auto_inc=1 V4, S0 with a comparison
    let (move_lo, load_lo) = (0x18_0011_0000_0000_00fc, 0x3f_0000_0000_0007_e000_4dbf_9b24);
    let [move_s0, move_s3] = [0x3_e000_0000_0015_0170, 0x3_e000_0000_0015_0d70].map(|hi| word(move_lo, hi));
    let [load_s0, load_s3] = [0x3_e000_0040_0038_1100, 0x3_e000_0040_0038_110c].map(|hi| word(load_lo, hi));
    let store_s0 = word(0x7_e000_0000_00fc, 0x400_e008_0000_007c_0000);
    let idle = word(0x7_e000_0000_00fc, 0x3_e000_0000_007c_0000);
    assert_eq!(stale_s0(&[&idle[..], &move_s0, &load_s0].concat()), Some(64));
    assert_eq!(stale_s0(&[&move_s0[..], &store_s0].concat()), Some(32));
    for good in [[&move_s3, &load_s3, &idle], [&move_s0, &idle, &load_s0], [&move_s3, &load_s0, &store_s0]] {
        assert_eq!(stale_s0(&good.map(|w| &w[..]).concat()), None);
    }
}

/// The digests of the named sources and of every quoted include below them.
fn digests<'a>(dir: &Path, roots: impl Iterator<Item = &'a String>) -> BTreeSet<String> {
    let mut open: Vec<String> = roots.cloned().collect();
    let mut seen = BTreeSet::new();
    let mut out = BTreeSet::new();
    while let Some(file) = open.pop() {
        if !seen.insert(file.clone()) {
            continue;
        }
        let bytes = fs::read(dir.join(&file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        out.insert(format!("source {} {file}", sha256_hex(&bytes)));
        let text = String::from_utf8_lossy(&bytes);
        let quoted = text
            .lines()
            .filter_map(|l| l.trim_start().strip_prefix("#include \""));
        open.extend(quoted.filter_map(|r| Some(r.split_once('"')?.0.to_string())));
    }
    out
}

/// The source of each object in `kernels`, once its text is pinned and its source is current.
fn checked(
    kernels: &Path,
    dir: &Path,
    objects: &BTreeSet<String>,
    pins: &BTreeSet<String>,
) -> BTreeMap<String, String> {
    let sources: BTreeMap<Vec<u8>, String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.path().extension().is_some_and(|x| x == "c" || x == "s"))
        .map(|e| {
            let name = e.file_name().into_string().unwrap();
            (fs::read(e.path()).unwrap(), name)
        })
        .collect();
    let mut stale = vec![];
    let mut out = BTreeMap::new();
    for object in objects {
        let data = fs::read(kernels.join(object)).unwrap_or_else(|e| panic!("{object}: {e}"));
        if let Err(e) = Kernel::elf(&data, ".text") {
            stale.push(format!("{object}: Kernel::elf rejected .text: {e}"));
        }
        if let Some(at) = stale_s0(section(&data, ".text", object)) {
            stale.push(format!("{object}: {at:#x} reads S0 right behind a move into it"));
        }
        let text = sha384(section(&data, ".text", object));
        let text: String = text.iter().map(|b| format!("{b:02x}")).collect();
        match sources.get(section(&data, ".source", object)) {
            None => stale.push(format!("{object}: not built from the current source")),
            Some(_) if !pins.contains(&text) => stale.push(format!("{object}: text {text}")),
            Some(source) => _ = out.insert(object.clone(), source.clone()),
        }
    }
    assert!(stale.is_empty(), "unpinned objects:\n{}", stale.join("\n"));
    out
}

#[test]
fn direct_pins_were_checked_against_these_kernel_sources() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../kernels/tpc");
    let (mut objects, mut pins) = (BTreeSet::new(), BTreeSet::new());
    literals(&root.join("src/engine"), &mut objects, &mut pins);
    assert!(objects.remove(UNUSED));
    let list = dir.join("direct_sources.txt");
    if std::env::var(UPDATE_VAR).is_ok_and(|v| v == "1") {
        let kernels = std::env::var_os("GAUDIUM_KERNELS").expect("GAUDIUM_KERNELS");
        let built = checked(Path::new(&kernels), &dir, &objects, &pins);
        let lines = built.iter().map(|(o, s)| format!("object {o} {s}"));
        let text: Vec<String> = lines.chain(digests(&dir, built.values())).collect();
        fs::write(&list, text.join("\n") + "\n").unwrap();
    }
    let text = fs::read_to_string(&list).unwrap();
    let mut built = BTreeMap::new();
    let mut have = BTreeSet::new();
    for line in text.lines() {
        match *line.split(' ').collect::<Vec<_>>() {
            ["object", o, s] => _ = built.insert(o.to_string(), s.to_string()),
            _ => _ = have.insert(line.to_string()),
        }
    }
    let now = digests(&dir, built.values());
    let mut changed: BTreeSet<&str> = have
        .symmetric_difference(&now)
        .filter_map(|l| l.rsplit(' ').next())
        .collect();
    changed.extend(
        objects
            .iter()
            .filter(|o| !built.contains_key(*o))
            .map(String::as_str),
    );
    assert!(
        changed.is_empty(),
        "Direct kernels changed since their pins were checked: {changed:?}. Rebuild the kernels, \
         run the `--ignored` tests that take GAUDIUM_KERNELS, then rerun this test with \
         GAUDIUM_KERNELS=<dir> {UPDATE_VAR}=1"
    );
}

/// The code of a kernel without its comments, blanks and line continuations.
fn bare_code(text: &str) -> String {
    let mut code = String::new();
    let mut rest = text;
    while let Some(at) = rest.find("//").into_iter().chain(rest.find("/*")).min() {
        code.push_str(&rest[..at]);
        let end = if rest[at..].starts_with("//") { "\n" } else { "*/" };
        rest = rest[at + 2..].split_once(end).map_or("", |(_, r)| r);
        code.push('\n');
    }
    code.push_str(rest);
    code.retain(|c| !c.is_whitespace() && c != '\\');
    code
}

/// The marks `// kernel mode: <source>: <code>` below `dir`.
fn mode_marks(dir: &Path, marks: &mut Vec<(String, String, String)>) {
    for path in fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()) {
        if path.is_dir() {
            mode_marks(&path, marks);
        } else if path.extension().is_some_and(|e| e == "rs") {
            let text = fs::read_to_string(&path).unwrap();
            for mark in text.lines().filter_map(|l| l.trim_start().strip_prefix("// kernel mode: ")) {
                let (source, code) = mark.split_once(": ").unwrap_or_else(|| panic!("{}: {mark}", path.display()));
                marks.push((path.display().to_string(), source.to_string(), code.to_string()));
            }
        }
    }
}

/// A launch that selects a way of working by a shape or a flag is accepted by the Rust contract and
/// has a pinned text even when the kernel no longer knows that way: the pins then belong to the other
/// kernel. So the contract names the line of the kernel that knows it.
// TODO(proof #1217): every way of working a contract admits is one its pinned kernel has.
#[test]
fn every_mode_a_contract_admits_is_in_its_kernel_source() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut marks = vec![];
    mode_marks(&root.join("src/engine"), &mut marks);
    let lost: Vec<String> = marks
        .iter()
        .filter(|(_, source, code)| {
            let text = fs::read_to_string(root.join("../kernels/tpc").join(source)).unwrap_or_default();
            !bare_code(&text).contains(&bare_code(code))
        })
        .map(|(file, source, code)| format!("{file}: {source} has no `{code}`"))
        .collect();
    assert!(lost.is_empty(), "modes without a kernel:\n{}", lost.join("\n"));
    for source in ["mxfp4_deq_gaudi2.c", "nc_relu2_gaudi2.c"] {
        assert!(marks.iter().any(|m| m.1 == source), "{source}: the marks of its modes are gone");
    }
    assert_eq!(bare_code("a = /* b */ c; // d\n#define E \\\n  f"), "a=c;#defineEf");
}

#[test]
fn lbf16_c_and_assembly_kernels_are_covered_by_direct_sources() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let (mut objects, mut pins) = (BTreeSet::new(), BTreeSet::new());
    literals(&root.join("src/engine"), &mut objects, &mut pins);
    assert!(objects.contains("lbf16_4e_asm_pf_gaudi2.o"));
    assert!(objects.contains("lbf16_tile_join_gaudi2.o"));
}

#[test]
fn checkout_directory_named_direct_does_not_pull_in_non_direct_kernels() {
    let base = std::env::temp_dir().join(format!(
        "gaudium-direct-jsonl-lanes-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    let engine = base.join("src/engine");
    fs::create_dir_all(engine.join("qwen3/direct")).unwrap();
    fs::create_dir_all(engine.join("lbf16")).unwrap();
    fs::write(engine.join("synapse_only.rs"), r#"const K: &str = "synapse_only_gaudi2.o";"#).unwrap();
    fs::write(engine.join("qwen3/direct/k.rs"), r#"const K: &str = "direct_only_gaudi2.o";"#).unwrap();
    fs::write(engine.join("lbf16/k.rs"), r#"const K: &str = "lbf16_only_gaudi2.o";"#).unwrap();

    let (mut objects, mut pins) = (BTreeSet::new(), BTreeSet::new());
    literals(&engine, &mut objects, &mut pins);
    let _ = fs::remove_dir_all(&base);

    assert_eq!(
        objects,
        BTreeSet::from(["direct_only_gaudi2.o".to_string(), "lbf16_only_gaudi2.o".to_string()])
    );
}

#[test]
fn checked_rejects_an_object_that_kernel_elf_refuses_by_name() {
    let base = std::env::temp_dir().join(format!(
        "gaudium-direct-kernel-elf-gate-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&base);
    let kernels_dir = base.join("kernels");
    let src_dir = base.join("src");
    fs::create_dir_all(&kernels_dir).unwrap();
    fs::create_dir_all(&src_dir).unwrap();

    let src_bytes = b"// test kernel source\n";
    fs::write(src_dir.join("sqz_fixture_gaudi2.c"), src_bytes).unwrap();

    let bundle = |lo: u128, hi: u128| {
        let mut out = [0u8; 32];
        out[..16].copy_from_slice(&lo.to_le_bytes());
        out[16..].copy_from_slice(&hi.to_le_bytes());
        out
    };
    let alu_nop: u128 = (63 << 2) | (63 << 45);
    let mem_nop: u128 = (31 << 18) | (31 << 61);
    let halt_lo: u128 = (32 << 2) | (32 << 45);
    // Permitted bounded ST_TNSR (Store-slot opcode 11) with SW_PARTIAL (bit 74).
    let st_tnsr_partial_mem: u128 =
        (31 << 18) | (0x82 << 45) | (1 << 53) | (11 << 61) | (1 << 74);
    // Prohibited ST_TNSR_SQZ (Store-slot opcode 22 = 0x16).
    let st_tnsr_sqz_mem: u128 = (31 << 18) | (0x82 << 45) | (1 << 53) | (22 << 61);

    let make_elf = |text_bytes: &[u8], partial_store_mask: u16| -> Vec<u8> {
        let shstrtab = b"\0.shstrtab\0.text\0.source\0.tpc_metadata\0";
        let mut meta = [0u8; 262];
        meta[..4].copy_from_slice(&20u32.to_le_bytes());
        meta[42..44].copy_from_slice(&partial_store_mask.to_le_bytes());

        let mut elf = vec![0u8; 52];
        elf[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        elf[16..18].copy_from_slice(&1u16.to_le_bytes()); // ET_REL
        elf[20..24].copy_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf[40..42].copy_from_slice(&52u16.to_le_bytes());
        let shstr_off = elf.len() as u32;
        elf.extend_from_slice(shstrtab);
        while elf.len() % 4 != 0 {
            elf.push(0);
        }
        let text_off = elf.len() as u32;
        elf.extend_from_slice(text_bytes);
        let src_off = elf.len() as u32;
        elf.extend_from_slice(src_bytes);
        let meta_off = elf.len() as u32;
        elf.extend_from_slice(&meta);
        while elf.len() % 4 != 0 {
            elf.push(0);
        }
        let shoff = elf.len() as u32;
        let push_shdr =
            |buf: &mut Vec<u8>, name: u32, sh_type: u32, flags: u32, offset: u32, size: u32| {
                let start = buf.len();
                buf.resize(start + 40, 0);
                buf[start..start + 4].copy_from_slice(&name.to_le_bytes());
                buf[start + 4..start + 8].copy_from_slice(&sh_type.to_le_bytes());
                buf[start + 8..start + 12].copy_from_slice(&flags.to_le_bytes());
                buf[start + 16..start + 20].copy_from_slice(&offset.to_le_bytes());
                buf[start + 20..start + 24].copy_from_slice(&size.to_le_bytes());
            };
        push_shdr(&mut elf, 0, 0, 0, 0, 0);
        push_shdr(&mut elf, 1, 3, 0, shstr_off, shstrtab.len() as u32);
        push_shdr(&mut elf, 11, 1, 6, text_off, text_bytes.len() as u32); // .text (ALLOC|EXEC)
        push_shdr(&mut elf, 17, 1, 0, src_off, src_bytes.len() as u32); // .source
        push_shdr(&mut elf, 25, 1, 0, meta_off, meta.len() as u32); // .tpc_metadata
        elf[32..36].copy_from_slice(&shoff.to_le_bytes());
        elf[46..48].copy_from_slice(&40u16.to_le_bytes());
        elf[48..50].copy_from_slice(&5u16.to_le_bytes());
        elf[50..52].copy_from_slice(&1u16.to_le_bytes());
        elf
    };

    // 1. Bounded ST_TNSR partial store with non-zero `.tpc_metadata` partialStore=0x0004 is admitted.
    let ok_text = [
        &bundle(alu_nop, st_tnsr_partial_mem)[..],
        &bundle(halt_lo, mem_nop)[..],
    ]
    .concat();
    fs::write(kernels_dir.join("ok_partial_gaudi2.o"), make_elf(&ok_text, 0x0004)).unwrap();
    let ok_pin: String = sha384(&ok_text).iter().map(|b| format!("{b:02x}")).collect();
    let ok_built = checked(
        &kernels_dir,
        &src_dir,
        &BTreeSet::from(["ok_partial_gaudi2.o".to_string()]),
        &BTreeSet::from([ok_pin.clone()]),
    );
    assert_eq!(
        ok_built.get("ok_partial_gaudi2.o").map(String::as_str),
        Some("sqz_fixture_gaudi2.c")
    );

    // 2. Prohibited ST_TNSR_SQZ (opcode 0x16) is rejected by name even when partialStore == 0.
    let sqz_text = [
        &bundle(alu_nop, st_tnsr_sqz_mem)[..],
        &bundle(halt_lo, mem_nop)[..],
    ]
    .concat();
    fs::write(kernels_dir.join("bad_sqz_gaudi2.o"), make_elf(&sqz_text, 0x0000)).unwrap();
    let sqz_pin: String = sha384(&sqz_text).iter().map(|b| format!("{b:02x}")).collect();
    let objects = BTreeSet::from([
        "ok_partial_gaudi2.o".to_string(),
        "bad_sqz_gaudi2.o".to_string(),
    ]);
    let pins = BTreeSet::from([ok_pin, sqz_pin]);

    let panicked = std::panic::catch_unwind(|| {
        let _ = checked(&kernels_dir, &src_dir, &objects, &pins);
    });
    let _ = fs::remove_dir_all(&base);
    let err = panicked.expect_err("checked() must fail when Kernel::elf detects ST_TNSR_SQZ");
    let msg = err
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| err.downcast_ref::<&str>().copied())
        .unwrap_or("");
    assert!(
        msg.contains("bad_sqz_gaudi2.o")
            && !msg.contains("ok_partial_gaudi2.o")
            && msg.contains("ST_TNSR_SQZ")
            && msg.contains("0x16"),
        "expected named ST_TNSR_SQZ (0x16) rejection, got: {msg}"
    );
}

#[test]
#[ignore = "requires GAUDIUM_KERNELS pointing to built TPC objects"]
fn built_direct_objects_match_sources_and_pins() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dir = root.join("../kernels/tpc");
    let kernels = std::env::var_os("GAUDIUM_KERNELS").expect("GAUDIUM_KERNELS");
    let (mut objects, mut pins) = (BTreeSet::new(), BTreeSet::new());
    literals(&root.join("src/engine"), &mut objects, &mut pins);
    assert!(objects.remove(UNUSED));
    let built = checked(Path::new(&kernels), &dir, &objects, &pins);
    assert_eq!(
        built.get("lbf16_4e_asm_pf_gaudi2.o").map(String::as_str),
        Some("lbf16_4e_asm_pf_gaudi2.s"),
    );
    assert_eq!(
        built.get("lbf16_tile_join_gaudi2.o").map(String::as_str),
        Some("lbf16_tile_join_gaudi2.c"),
    );
    let recorded: BTreeSet<String> = fs::read_to_string(dir.join("direct_sources.txt"))
        .unwrap()
        .lines()
        .map(str::to_string)
        .collect();
    for line in built
        .iter()
        .map(|(o, s)| format!("object {o} {s}"))
        .chain(digests(&dir, built.values()))
    {
        assert!(
            recorded.contains(&line),
            "direct_sources.txt is missing `{line}`"
        );
    }
}
