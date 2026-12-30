//! The digest of a TPC kernel object: independent of the folder it was built in, or of its code alone.

use super::sha256::{sha256_hex, Sha256};

// ============================================================================
// 2. Build-Path-Independent TPC-C Kernel ELF Hashing
// ============================================================================

/// Sections whose contents depend on where and with which compiler build a kernel was built, not on
/// the kernel: `.tpc_compiler` carries the `tpc-clang` command line with absolute build paths, and
/// `.comment` the compiler identification string.
const ELF_BUILD_METADATA_SECTIONS: [&[u8]; 2] = [b".tpc_compiler", b".comment"];

/// Fingerprints a TPC-C kernel ELF so that the same kernel built in another directory (another
/// worktree, checkout or CI runner) gets the same hash and shares its compiled Synapse recipes
/// (`AGENTS.md` §8), while any change to its code, data, symbols or other sections changes it.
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

/// Extracts the `.text` section from a little-endian ELF32/ELF64 TPC kernel object and returns
/// its lowercase SHA-256 hex digest. Used to bind `KERNEL_BASE_ADDRESS` program-data blobs inside
/// compiled Synapse `.recipe` files directly to the trusted on-disk kernel binaries.
pub fn elf_text_sha256_hex(elf: &[u8]) -> Result<String, String> {
    if elf.len() < 16 || &elf[0..4] != b"\x7fELF" || elf[5] != 1 {
        return Err("not a little-endian ELF file".into());
    }
    let wide = match elf[4] {
        1 => false,
        2 => true,
        other => return Err(format!("unsupported ELF class {other}")),
    };
    let rd = |off: usize, n: usize| -> Result<u64, String> {
        let end = off
            .checked_add(n)
            .ok_or_else(|| "ELF offset overflow".to_string())?;
        let b = elf
            .get(off..end)
            .ok_or_else(|| "ELF truncated".to_string())?;
        let mut v = [0u8; 8];
        v[..n].copy_from_slice(b);
        Ok(u64::from_le_bytes(v))
    };
    let w = if wide { 8 } else { 4 };
    let shoff_off = 24 + 2 * w;
    let half_off = shoff_off + w + 4;
    let e_shoff = usize::try_from(rd(shoff_off, w)?).map_err(|_| "ELF e_shoff overflow")?;
    let e_shentsize = rd(half_off + 6, 2)? as usize;
    let e_shnum = rd(half_off + 8, 2)? as usize;
    let e_shstrndx = rd(half_off + 10, 2)? as usize;
    let min_shentsize = if wide { 64 } else { 40 };
    if e_shentsize < min_shentsize || e_shnum == 0 || e_shstrndx >= e_shnum {
        return Err("invalid ELF section table".into());
    }
    let sec_fields = |i: usize| -> Result<(u64, u64, usize, usize), String> {
        let h = e_shoff
            .checked_add(
                i.checked_mul(e_shentsize)
                    .ok_or_else(|| "ELF section offset overflow".to_string())?,
            )
            .ok_or_else(|| "ELF section offset overflow".to_string())?;
        let name = rd(h, 4)?;
        let ty = rd(h + 4, 4)?;
        let off = usize::try_from(rd(h + 8 + 2 * w, w)?).map_err(|_| "ELF sh_offset overflow")?;
        let size = usize::try_from(rd(h + 8 + 3 * w, w)?).map_err(|_| "ELF sh_size overflow")?;
        Ok((name, ty, off, size))
    };
    let (_, str_ty, str_off, str_size) = sec_fields(e_shstrndx)?;
    if str_ty == 8 {
        return Err("ELF .shstrtab is SHT_NOBITS".into());
    }
    let str_end = str_off
        .checked_add(str_size)
        .ok_or_else(|| "ELF .shstrtab overflow".to_string())?;
    let shstrtab = elf
        .get(str_off..str_end)
        .ok_or_else(|| "ELF .shstrtab out of bounds".to_string())?;
    let mut found: Option<String> = None;
    for i in 0..e_shnum {
        let (name_off, ty, off, size) = sec_fields(i)?;
        let noff = usize::try_from(name_off).map_err(|_| "ELF section name offset overflow")?;
        let rest = shstrtab
            .get(noff..)
            .ok_or_else(|| "ELF section name out of bounds".to_string())?;
        let nul = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "ELF section name missing NUL".to_string())?;
        if &rest[..nul] == b".text" {
            if ty == 8 || size == 0 {
                return Err("ELF .text section is empty or SHT_NOBITS".into());
            }
            if found.is_some() {
                return Err("ELF contains multiple .text sections".into());
            }
            let end = off
                .checked_add(size)
                .ok_or_else(|| "ELF .text range overflow".to_string())?;
            let text = elf
                .get(off..end)
                .ok_or_else(|| "ELF .text out of bounds".to_string())?;
            found = Some(sha256_hex(text));
        }
    }
    found.ok_or_else(|| "ELF missing .text section".into())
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
