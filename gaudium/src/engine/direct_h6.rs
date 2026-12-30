//! `--h6 auto`: the coefficient table (H6) out of the vendor's own graph library on this machine.
//!
//! The library is read as a file and never loaded. The table is a variable in it with a name of its own. It goes into a
//! file of this process alone, which the loads and their workers read like any other H6 file, and which goes with it.
use super::shared::private_dir::PrivateDir;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// In place of a file: look for the table on this machine.
pub const AUTO: &str = "auto";
const LIBRARY: &str = "libSynapse.so";
const INSTALLED: &str = "/usr/lib/habanalabs";
const TABLE: &[u8] = b"coefficientsTableH6";
const TABLE_BYTES: u64 = 819_200;
/// More than any library has, so that a damaged file cannot ask for all of the memory.
const LONGEST: u64 = 256 << 20;

/// `path`, or for [`AUTO`] the file with the table of this machine's library.
// TODO(rusty-bends-overhaul): what this returns for "auto" has the digest of the table this build runs.
pub fn resolve(path: PathBuf) -> Result<PathBuf, String> {
    if path.as_os_str() != AUTO {
        return Ok(path);
    }
    static FOUND: OnceLock<Result<(PathBuf, PrivateDir), String>> = OnceLock::new();
    let found = FOUND.get_or_init(|| {
        let library = library(std::env::var_os("LD_LIBRARY_PATH"), Path::new(INSTALLED))?;
        extract(&library, |file| super::direct_load::check_h6(file)).map_err(|e| {
            format!("the H6 table cannot be taken from {}: {e}. Name the file with the table instead (--h6 FILE or GAUDIUM_H6)", library.display())
        })
    });
    found.as_ref().map(|(file, _)| file.clone()).map_err(Clone::clone)
}

/// The library that the loader would find first.
fn library(search: Option<std::ffi::OsString>, installed: &Path) -> Result<PathBuf, String> {
    let named = search.iter().flat_map(std::env::split_paths).filter(|dir| dir.is_absolute());
    named.chain([installed.to_path_buf()]).map(|dir| dir.join(LIBRARY)).find(|file| file.is_file()).ok_or_else(|| {
        format!(
            "--h6 {AUTO}: no {LIBRARY} in {} or in a directory of LD_LIBRARY_PATH. It comes with the vendor's package \
             habanalabs-graph. Install it, or name the file with the table (--h6 FILE or GAUDIUM_H6)",
            installed.display()
        )
    })
}

fn extract(library: &Path, check: impl Fn(&Path) -> Result<(), String>) -> Result<(PathBuf, PrivateDir), String> {
    let table = table(&mut File::open(library).map_err(|e| e.to_string())?)?;
    let dir = PrivateDir::new("gaudium-h6-").map_err(|e| format!("a directory for the table: {e}"))?;
    let file = dir.path().join("h6.bin");
    std::fs::write(&file, table).map_err(|e| format!("write {}: {e}", file.display()))?;
    check(&file).map_err(|e| format!("{e}; the library may be of another SDK release than this program was built for"))?;
    Ok((file, dir))
}

/// The bytes of [`TABLE`] in the 64-bit x86 library `file`.
// TODO(rusty-bends-overhaul): the bytes are read only from one symbol of the right name, kind and size that lies within
// one section with data, and every offset is computed without a wrap.
fn table(file: &mut (impl Read + Seek)) -> Result<Vec<u8>, String> {
    let head = at(file, 0, 64)?;
    // ELF, 64 bit, little endian, version 1, x86-64, section headers of the usual size
    if head[..7] != *b"\x7fELF\x02\x01\x01" || half(&head, 18) != 62 || half(&head, 58) != 64 {
        return Err("it is not a 64-bit x86 library".into());
    }
    let sections: Vec<Section> = at(file, long(&head, 40), 64 * u64::from(half(&head, 60)))?
        .chunks_exact(64)
        .map(|s| Section { kind: word(s, 4), address: long(s, 16), offset: long(s, 24), size: long(s, 32), link: word(s, 40) })
        .collect();
    let mut found = Vec::new();
    // the full and the dynamic symbols: one variable may be in both
    for symbols in sections.iter().filter(|s| matches!(s.kind, 2 | 11)) {
        let names = sections.get(symbols.link as usize).filter(|s| s.kind == 3).ok_or("its symbols have no names")?;
        let names = at(file, names.offset, names.size)?;
        for symbol in at(file, symbols.offset, symbols.size)?.chunks_exact(24) {
            let name = names.get(word(symbol, 0) as usize..).and_then(|n| n.split(|&b| b == 0).next());
            if name == Some(TABLE) {
                let place = (symbol[4] & 15, half(symbol, 6), long(symbol, 8), long(symbol, 16));
                if !found.contains(&place) {
                    found.push(place);
                }
            }
        }
    }
    let &[(1, section, address, TABLE_BYTES)] = &found[..] else {
        return Err(if found.is_empty() { "it has no such table".into() } else { "its table is not the one variable of the known size".into() });
    };
    let outside = "its table is not within one section with data";
    let section = sections.get(usize::from(section)).filter(|s| s.kind == 1).ok_or(outside)?;
    let into = address.checked_sub(section.address).ok_or(outside)?;
    if into.checked_add(TABLE_BYTES).is_none_or(|end| end > section.size) {
        return Err(outside.into());
    }
    at(file, section.offset.checked_add(into).ok_or(outside)?, TABLE_BYTES)
}

struct Section {
    kind: u32,
    address: u64,
    offset: u64,
    size: u64,
    link: u32,
}

fn at(file: &mut (impl Read + Seek), offset: u64, bytes: u64) -> Result<Vec<u8>, String> {
    if bytes > LONGEST {
        return Err("a part of it is too long".into());
    }
    let mut out = Vec::new();
    file.seek(SeekFrom::Start(offset)).and_then(|_| file.take(bytes).read_to_end(&mut out)).map_err(|e| e.to_string())?;
    if out.len() as u64 != bytes {
        return Err("it ends too early".into());
    }
    Ok(out)
}

fn half(b: &[u8], i: usize) -> u16 {
    u16::from_le_bytes(b[i..i + 2].try_into().unwrap())
}

fn word(b: &[u8], i: usize) -> u32 {
    u32::from_le_bytes(b[i..i + 4].try_into().unwrap())
}

fn long(b: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(b[i..i + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::test_dir::TestDir;
    use std::io::Cursor;

    /// A library with the null section, data at address 0x1000 and file offset 64, symbols and their names.
    struct Made {
        kind: u8,
        section: u16,
        address: u64,
        size: u64,
        times: usize,
        data: u32,
    }

    const GOOD: Made = Made { kind: 1, section: 1, address: 0x1010, size: TABLE_BYTES, times: 1, data: 1 };

    impl Made {
        fn bytes(&self) -> Vec<u8> {
            let data: Vec<u8> = (0..TABLE_BYTES + 32).map(|i| (i % 251) as u8).collect();
            let names = [b"\0".as_slice(), b"notCoefficientsTableH6\0", TABLE, b"\0"].concat();
            let symbol = |name: u32, kind: u8, address: u64, size: u64| {
                [&name.to_le_bytes()[..], &[kind, 0], &self.section.to_le_bytes(), &address.to_le_bytes(), &size.to_le_bytes()].concat()
            };
            let mut symbols = [symbol(0, 0, 0, 0), symbol(1, 1, 0x1000, 8)].concat();
            for i in 0..self.times {
                symbols.extend(symbol(24, 0x10 | self.kind, self.address + i as u64, self.size));
            }
            let (at_symbols, at_names) = (64 + data.len(), 64 + data.len() + symbols.len());
            let headers = at_names + names.len();
            let section = |kind: u32, address: u64, offset: usize, size: usize, link: u32| {
                let mut s = [0; 64];
                s[4..8].copy_from_slice(&kind.to_le_bytes());
                s[16..24].copy_from_slice(&address.to_le_bytes());
                s[24..32].copy_from_slice(&(offset as u64).to_le_bytes());
                s[32..40].copy_from_slice(&(size as u64).to_le_bytes());
                s[40..44].copy_from_slice(&link.to_le_bytes());
                s
            };
            let mut head = [0; 64];
            head[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
            head[18] = 62;
            head[40..48].copy_from_slice(&(headers as u64).to_le_bytes());
            head[58] = 64;
            head[60] = 4;
            [
                &head[..],
                &data,
                &symbols,
                &names,
                &section(0, 0, 0, 0, 0),
                &section(self.data, 0x1000, 64, data.len(), 0),
                &section(2, 0, at_symbols, symbols.len(), 3),
                &section(3, 0, at_names, names.len(), 0),
            ]
            .concat()
        }
    }

    fn read(bytes: Vec<u8>) -> Result<Vec<u8>, String> {
        table(&mut Cursor::new(bytes))
    }

    #[test]
    fn the_table_is_read_from_its_own_place_and_nowhere_else() {
        let want: Vec<u8> = (16..TABLE_BYTES + 16).map(|i| (i % 251) as u8).collect();
        assert_eq!(read(GOOD.bytes()), Ok(want));
        assert!(read(Made { address: 0x1020, ..GOOD }.bytes()).is_ok(), "up to the last byte of the section");
        let outside = "within one section";
        for (what, made, why) in [
            ("no such variable", Made { times: 0, ..GOOD }, "no such table"),
            ("two of them", Made { times: 2, ..GOOD }, "not the one variable"),
            ("a function", Made { kind: 2, ..GOOD }, "not the one variable"),
            ("another size", Made { size: TABLE_BYTES - 1, ..GOOD }, "not the one variable"),
            ("past the end of its section", Made { address: 0x1021, ..GOOD }, outside),
            ("ahead of its section", Made { address: 0xfff, ..GOOD }, outside),
            ("at the end of all addresses", Made { address: u64::MAX, ..GOOD }, outside),
            ("in no section", Made { section: 0, ..GOOD }, outside),
            ("in a section that is not there", Made { section: 9, ..GOOD }, outside),
            ("in a section without data", Made { data: 8, ..GOOD }, outside),
        ] {
            let e = read(made.bytes()).unwrap_err();
            assert!(e.contains(why), "{what}: {e}");
        }
    }

    #[test]
    fn a_damaged_library_is_refused() {
        let good = GOOD.bytes();
        for (what, change, why) in [
            ("no library", (0, 0), "not a 64-bit"),
            ("32 bit", (4, 1), "not a 64-bit"),
            ("big endian", (5, 2), "not a 64-bit"),
            ("another machine", (18, 183), "not a 64-bit"),
            ("other headers", (58, 40), "not a 64-bit"),
            ("headers behind the end", (45, 1), "ends too early"),
            ("more headers than there are", (60, 5), "ends too early"),
        ] {
            let mut bytes = good.clone();
            bytes[change.0] = change.1;
            assert!(read(bytes).unwrap_err().contains(why), "{what}");
        }
        assert!(read(good[..63].to_vec()).unwrap_err().contains("ends too early"));
        let headers = long(&good, 40) as usize;
        for (what, at, value, why) in [
            ("names that are no names", headers + 2 * 64 + 40, 1, "no names"),
            ("names in no section", headers + 2 * 64 + 40, 200, "no names"),
            ("symbols longer than memory", headers + 2 * 64 + 32 + 5, 1, "too long"),
            ("data behind the end", headers + 64 + 24 + 4, 1, "ends too early"),
        ] {
            let mut bytes = good.clone();
            bytes[at] = value;
            let e = read(bytes).unwrap_err();
            assert!(e.contains(why), "{what}: {e}");
        }
    }

    #[test]
    fn the_library_is_the_first_one_and_its_table_is_checked() {
        let dir = TestDir::new("h6-library");
        let (first, second, none) = (dir.join("first"), dir.join("second"), dir.join("none"));
        for d in [&first, &second, &none] {
            std::fs::create_dir(d).unwrap();
        }
        let missing = library(None, &none).unwrap_err();
        assert!(missing.contains("habanalabs-graph") && missing.contains("--h6 FILE"), "{missing}");
        std::fs::write(second.join(LIBRARY), GOOD.bytes()).unwrap();
        assert_eq!(library(None, &second), Ok(second.join(LIBRARY)));
        std::fs::write(first.join(LIBRARY), "x").unwrap();
        let search = std::env::join_paths([&none, &first]).unwrap();
        assert_eq!(library(Some(search), &second), Ok(first.join(LIBRARY)));

        let (file, private) = extract(&second.join(LIBRARY), |_| Ok(())).unwrap();
        assert_eq!(std::fs::metadata(&file).unwrap().len(), TABLE_BYTES);
        drop(private);
        assert!(!file.exists());
        // the made-up bytes are not the table that this build runs
        let e = extract(&second.join(LIBRARY), |file| crate::engine::direct_load::check_h6(file)).map(drop).unwrap_err();
        assert!(e.contains("another SDK release"), "{e}");
        assert_eq!(resolve("table.bin".into()), Ok("table.bin".into()));
    }

    /// On a machine with the vendor's package. No card is opened and the library is not loaded.
    #[test]
    #[ignore = "reads the vendor's library on this machine"]
    fn the_installed_library_has_the_table_this_build_runs() {
        let file = resolve(AUTO.into()).unwrap();
        crate::engine::direct_load::check_h6(&file).unwrap();
    }
}
