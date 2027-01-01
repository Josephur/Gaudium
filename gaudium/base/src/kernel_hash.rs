//! The digest of a TPC kernel object, independent of the folder it was built in.

use crate::sha256::{sha256_hex, Sha256};

/// Sections whose contents depend on where and with which compiler build a kernel was built, not on
/// the kernel: `.tpc_compiler` carries the `tpc-clang` command line with absolute build paths, and
/// `.comment` the compiler identification string.
const ELF_BUILD_METADATA_SECTIONS: [&[u8]; 2] = [b".tpc_compiler", b".comment"];

/// Fingerprints a TPC-C kernel ELF so that the same kernel built in another directory (another
/// worktree, checkout or CI runner) gets the same hash, while any change to its code, data, symbols
/// or other sections changes it. States saved with the kernels are found again by this hash.
///
/// `tpc-clang` emits ELF32 relocatable objects; ELF64 is handled the same way. The hash covers the
/// ELF header (without the section-table offset), then every section in order: its name, type,
/// flags, address, link, info, alignment, entry size, and its size and bytes. File offsets are left
/// out, because a longer build path in `.tpc_compiler` moves every section after it. The build
/// metadata sections contribute only their header fields, and a symbol defined in one of them has
/// its size field zeroed. Anything this parser does not understand (not ELF, big-endian, program
/// headers, out-of-range tables) falls back to a SHA-256 of the raw bytes: stricter, never looser.
pub fn hash_tpc_elf_normalized(elf: &[u8]) -> String {
    normalized_elf_digest(elf).unwrap_or_else(|| sha256_hex(elf))
}

fn normalized_elf_digest(elf: &[u8]) -> Option<String> {
    if elf.len() < 16 || &elf[0..4] != b"\x7fELF" || elf[5] != 1 {
        return None; // not ELF, or not little-endian
    }
    let wide = match elf[4] {
        1 => false,
        2 => true,
        _ => return None,
    };
    let rd = |off: usize, n: usize| -> Option<u64> {
        let b = elf.get(off..off.checked_add(n)?)?;
        let mut v = [0u8; 8];
        v[..n].copy_from_slice(b);
        Some(u64::from_le_bytes(v))
    };
    // Word-sized e_entry, e_phoff and e_shoff, then e_flags, then the 16-bit fields from e_ehsize.
    let w = if wide { 8 } else { 4 };
    let (entry_off, shoff_off) = (24, 24 + 2 * w);
    let flags_off = shoff_off + w;
    let half_off = flags_off + 4;
    let e_type = rd(16, 2)?;
    let e_machine = rd(18, 2)?;
    let e_version = rd(20, 4)?;
    let e_entry = rd(entry_off, w)?;
    let e_shoff = usize::try_from(rd(shoff_off, w)?).ok()?;
    let e_flags = rd(flags_off, 4)?;
    let e_phnum = rd(half_off + 4, 2)?;
    let e_shentsize = rd(half_off + 6, 2)? as usize;
    let e_shnum = rd(half_off + 8, 2)? as usize;
    let e_shstrndx = rd(half_off + 10, 2)? as usize;
    let min_shentsize = if wide { 64 } else { 40 };
    if e_phnum != 0 || e_shentsize < min_shentsize || e_shnum == 0 || e_shstrndx >= e_shnum {
        return None;
    }

    struct Sec {
        name: u64,
        ty: u64,
        flags: u64,
        addr: u64,
        off: usize,
        size: usize,
        link: u64,
        info: u64,
        align: u64,
        entsize: u64,
    }
    let mut secs = Vec::with_capacity(e_shnum);
    for i in 0..e_shnum {
        let h = e_shoff.checked_add(i.checked_mul(e_shentsize)?)?;
        // Field order is the same in ELF32 and ELF64; flags, addr, offset, size, addralign and
        // entsize are word-sized, the others 32-bit.
        let flags = h + 8;
        let addr = flags + w;
        let off = addr + w;
        let size = off + w;
        let link = size + w;
        let align = link + 8;
        secs.push(Sec {
            name: rd(h, 4)?,
            ty: rd(h + 4, 4)?,
            flags: rd(flags, w)?,
            addr: rd(addr, w)?,
            off: usize::try_from(rd(off, w)?).ok()?,
            size: usize::try_from(rd(size, w)?).ok()?,
            link: rd(link, 4)?,
            info: rd(link + 4, 4)?,
            align: rd(align, w)?,
            entsize: rd(align + w, w)?,
        });
    }
    const SHT_SYMTAB: u64 = 2;
    const SHT_NOBITS: u64 = 8;
    let bytes_of = |s: &Sec| -> Option<&[u8]> {
        if s.ty == SHT_NOBITS {
            return Some(&[]);
        }
        elf.get(s.off..s.off.checked_add(s.size)?)
    };
    let shstrtab = bytes_of(&secs[e_shstrndx])?;
    let name_of = |s: &Sec| -> Option<&[u8]> {
        let rest = shstrtab.get(usize::try_from(s.name).ok()?..)?;
        Some(&rest[..rest.iter().position(|&b| b == 0)?])
    };
    let mut metadata = vec![false; secs.len()];
    for (i, s) in secs.iter().enumerate() {
        metadata[i] = ELF_BUILD_METADATA_SECTIONS.contains(&name_of(s)?);
    }

    let mut h = Sha256::new();
    h.update_str("gaudium-tpc-elf-v2");
    h.update(&elf[0..16]); // e_ident: class, byte order, version, ABI
    for v in [
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_flags,
        e_shnum as u64,
        e_shstrndx as u64,
    ] {
        h.update_u64(v);
    }
    for (i, s) in secs.iter().enumerate() {
        h.update(name_of(s)?);
        h.update_u64(u64::MAX); // name terminator that no length can equal
        for v in [s.ty, s.flags, s.addr, s.link, s.info, s.align, s.entsize] {
            h.update_u64(v);
        }
        if metadata[i] {
            continue;
        }
        let data = bytes_of(s)?;
        h.update_u64(s.size as u64);
        if s.ty == SHT_SYMTAB {
            // Elf32_Sym: name, value, size, info, other, shndx(16) ; Elf64_Sym: name, info,
            // other, shndx(16), value, size.
            let (ent, size_at, size_len, shndx_at) =
                if wide { (24, 16, 8, 6) } else { (16, 8, 4, 14) };
            if s.entsize != ent as u64 || data.len() % ent != 0 {
                return None;
            }
            let mut sym = data.to_vec();
            for e in sym.chunks_exact_mut(ent) {
                let shndx = u16::from_le_bytes([e[shndx_at], e[shndx_at + 1]]) as usize;
                if shndx < metadata.len() && metadata[shndx] {
                    e[size_at..size_at + size_len].fill(0);
                }
            }
            h.update(&sym);
        } else {
            h.update(data);
        }
    }
    Some(h.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal little-endian relocatable ELF: `.text`, `.tpc_compiler` (`path` as its bytes),
    /// `.comment`, `.symtab` (a symbol in `.text` of size `text_sym_size` and one in
    /// `.tpc_compiler` of the section's length) and `.shstrtab`; contents laid out in that order
    /// and the section table at the end, like `tpc-clang` output.
    fn synth_elf(wide: bool, text: &[u8], path: &[u8], text_sym_size: u64) -> Vec<u8> {
        let w = if wide { 8 } else { 4 };
        let put = |v: &mut Vec<u8>, x: u64, n: usize| v.extend_from_slice(&x.to_le_bytes()[..n]);
        let sym = |name: u64, size: u64, shndx: u64| {
            let mut e = Vec::new();
            if wide {
                put(&mut e, name, 4);
                put(&mut e, 0x11, 1);
                put(&mut e, 0, 1);
                put(&mut e, shndx, 2);
                put(&mut e, 0, 8);
                put(&mut e, size, 8);
            } else {
                put(&mut e, name, 4);
                put(&mut e, 0, 4);
                put(&mut e, size, 4);
                put(&mut e, 0x11, 1);
                put(&mut e, 0, 1);
                put(&mut e, shndx, 2);
            }
            e
        };
        let ent = if wide { 24 } else { 16 };
        let mut symtab = vec![0u8; ent];
        symtab.extend(sym(0, text_sym_size, 1));
        symtab.extend(sym(0, path.len() as u64, 2));
        let shstr = b"\0.text\0.tpc_compiler\0.comment\0.symtab\0.shstrtab\0".to_vec();
        // (name offset, type, flags, content, link, entsize)
        let secs: Vec<(u64, u64, u64, Vec<u8>, u64, u64)> = vec![
            (1, 1, 6, text.to_vec(), 0, 0),
            (7, 1, 2, path.to_vec(), 0, 0),
            (21, 1, 0x30, b"clang version x\0".to_vec(), 0, 1),
            (30, 2, 0, symtab, 5, ent as u64),
            (38, 3, 0, shstr, 0, 0),
        ];
        let ehsize = if wide { 64 } else { 52 };
        let mut body = Vec::new();
        let mut offs = Vec::new();
        for s in &secs {
            while (ehsize + body.len()) % 4 != 0 {
                body.push(0);
            }
            offs.push(ehsize + body.len());
            body.extend_from_slice(&s.3);
        }
        let shoff = ehsize + body.len();
        let mut f = vec![0x7f, b'E', b'L', b'F', if wide { 2 } else { 1 }, 1, 1, 0];
        f.resize(16, 0);
        put(&mut f, 1, 2); // ET_REL
        put(&mut f, 3, 2); // e_machine as tpc-clang writes it
        put(&mut f, 1, 4);
        put(&mut f, 0, w); // e_entry
        put(&mut f, 0, w); // e_phoff
        put(&mut f, shoff as u64, w);
        put(&mut f, 0, 4); // e_flags
        put(&mut f, ehsize as u64, 2);
        put(&mut f, 0, 2); // e_phentsize
        put(&mut f, 0, 2); // e_phnum
        put(&mut f, if wide { 64 } else { 40 }, 2);
        put(&mut f, secs.len() as u64 + 1, 2);
        put(&mut f, secs.len() as u64, 2); // e_shstrndx: last section
        assert_eq!(f.len(), ehsize);
        f.extend(body);
        f.extend(vec![0u8; if wide { 64 } else { 40 }]); // SHN_UNDEF
        for (s, off) in secs.iter().zip(&offs) {
            put(&mut f, s.0, 4);
            put(&mut f, s.1, 4);
            put(&mut f, s.2, w);
            put(&mut f, 0, w); // addr
            put(&mut f, *off as u64, w);
            put(&mut f, s.3.len() as u64, w);
            put(&mut f, s.4, 4);
            put(&mut f, 1, 4); // info
            put(&mut f, 4, w); // addralign
            put(&mut f, s.5, w);
        }
        f
    }

    #[test]
    fn kernel_hash_ignores_build_path_of_any_length() {
        for wide in [false, true] {
            let a = synth_elf(wide, b"KERNELCODE", b"-o /tmp/a/k.o", 10);
            let b = synth_elf(
                wide,
                b"KERNELCODE",
                b"-o /home/runner/work/a/much/longer/k.o",
                10,
            );
            assert_ne!(a, b);
            assert_ne!(
                a.len(),
                b.len(),
                "later sections must move for this test to mean anything"
            );
            assert_eq!(
                hash_tpc_elf_normalized(&a),
                hash_tpc_elf_normalized(&b),
                "wide={wide}"
            );
            assert_ne!(
                hash_tpc_elf_normalized(&a),
                sha256_hex(&a),
                "must not fall back to raw"
            );
        }
    }

    #[test]
    fn kernel_hash_changes_with_code_and_symbols() {
        for wide in [false, true] {
            let base = hash_tpc_elf_normalized(&synth_elf(wide, b"KERNELCODE", b"p", 10));
            let code = hash_tpc_elf_normalized(&synth_elf(wide, b"KERNELCODF", b"p", 10));
            let sym = hash_tpc_elf_normalized(&synth_elf(wide, b"KERNELCODE", b"p", 9));
            assert_ne!(base, code, "wide={wide}");
            assert_ne!(base, sym, "wide={wide}");
        }
        let narrow = hash_tpc_elf_normalized(&synth_elf(false, b"KERNELCODE", b"p", 10));
        let wide = hash_tpc_elf_normalized(&synth_elf(true, b"KERNELCODE", b"p", 10));
        assert_ne!(narrow, wide);
    }

    #[test]
    fn kernel_hash_falls_back_to_raw_bytes_when_unparsable() {
        let not_elf = b"not an elf file at all".to_vec();
        assert_eq!(hash_tpc_elf_normalized(&not_elf), sha256_hex(&not_elf));
        let mut truncated = synth_elf(false, b"KERNELCODE", b"p", 10);
        truncated.truncate(truncated.len() - 8);
        assert_eq!(hash_tpc_elf_normalized(&truncated), sha256_hex(&truncated));
        let mut big_endian = synth_elf(false, b"KERNELCODE", b"p", 10);
        big_endian[5] = 2;
        assert_eq!(
            hash_tpc_elf_normalized(&big_endian),
            sha256_hex(&big_endian)
        );
    }
}
