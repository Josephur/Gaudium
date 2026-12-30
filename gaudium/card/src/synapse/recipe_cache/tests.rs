//! Tests of SHA-256, of the kernel digests and of the recipe cache.

use std::collections::BTreeMap;
use std::fs;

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

#[test]
fn sha256_matches_nist_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn launch_binding_guard_catches_unbound_workspace_and_section_aliasing() {
    let t1 = RetrievedTensorDesc {
        name: "in_a".into(),
        tensor_id: 1,
        section_id: 10,
        offset_in_section: 0,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };
    let t2 = RetrievedTensorDesc {
        name: "in_b".into(),
        tensor_id: 2,
        section_id: 11,
        offset_in_section: 0,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };
    let t3 = RetrievedTensorDesc {
        name: "arena_slice".into(),
        tensor_id: 3,
        section_id: 10, // same section as t1 at different offset => valid!
        offset_in_section: 4096,
        is_input: true,
        dtype: 2,
        dims: vec![128],
    };

    let mut ok_map = BTreeMap::new();
    ok_map.insert("in_a".into(), 0x1000_0000);
    ok_map.insert("in_b".into(), 0x2000_0000);
    ok_map.insert("arena_slice".into(), 0x1000_1000);
    verify_launch_bindings(
        &[t1.clone(), t2.clone(), t3.clone()],
        &ok_map,
        4096,
        0x9000_0000,
    )
    .unwrap();

    // Missing workspace fails
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &ok_map, 4096, 0),
        Err(BindingViolation::MissingWorkspace { needed: 4096 })
    );

    // Unbound tensor fails
    let mut missing = ok_map.clone();
    missing.remove("in_b");
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &missing, 0, 0),
        Err(BindingViolation::UnboundTensor("in_b".into()))
    );

    // Two distinct persistent sections pointing at the same HBM base fails (synLaunch status 30 guard!)
    let mut aliased = ok_map.clone();
    aliased.insert("in_b".into(), 0x1000_0000);
    assert!(matches!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &aliased, 0, 0),
        Err(BindingViolation::DuplicatePersistentSectionAddress { .. })
    ));

    // Address smaller than offset_in_section is rejected instead of underflowing
    let mut underflow = ok_map.clone();
    underflow.insert("arena_slice".into(), 2048);
    assert_eq!(
        verify_launch_bindings(&[t1.clone(), t2.clone(), t3.clone()], &underflow, 0, 0),
        Err(BindingViolation::AddressBeforeSectionOffset {
            tensor_name: "arena_slice".into(),
            addr: 2048,
            offset_in_section: 4096,
        })
    );

    // Same persistent section resolving to two different base addresses is rejected
    let mut split_section = ok_map;
    split_section.insert("arena_slice".into(), 0x3000_1000);
    assert_eq!(
        verify_launch_bindings(&[t1, t2, t3], &split_section, 0, 0),
        Err(BindingViolation::MismatchedSectionBase {
            section: 10,
            first_base: 0x1000_0000,
            second_base: 0x3000_0000,
            tensor_name: "arena_slice".into(),
        })
    );
}

#[test]
fn concurrent_recipe_writers_publish_only_complete_entries() {
    let root = std::env::temp_dir().join(format!("gaudium-publish-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let cache = RecipeCache::at_dir(&root);
    let fp = "0123456789abcdef0123456789abcdef";
    let other = "fedcba9876543210fedcba9876543210";
    let writer = cache.test_compile_lock(fp);

    // A concurrent writer can lock another shard while this one is in use.
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert!(cache.try_compile_lock(fp).unwrap().is_none());
            let _other_writer = cache.test_compile_lock(other);
        }).join().unwrap();
    });

    // Seed an interrupted publication in this shard. The next publication clears it.
    let stage = root.join(".compile-locks/01.stage");
    fs::create_dir(&stage).unwrap();
    let orphan = stage.join("interrupted");
    fs::write(&orphan, b"partial").unwrap();
    cache.publish(&writer, "step", fp, |path| {
        assert!(!orphan.exists());
        fs::write(path, b"complete")?;
        assert!(cache.lookup_verified("step", fp).is_none());
        Ok(())
    }).unwrap();
    assert!(!stage.exists());

    let published = cache.lookup_verified("step", fp).unwrap();
    assert_eq!(fs::read(&published).unwrap(), b"complete");
    assert!(!cache.contains_verified("step", other));
    let failed = cache.publish(&writer, "step", fp, |path| {
        fs::write(path, b"partial")?;
        Err(std::io::Error::other("interrupted serialization"))
    });
    assert!(failed.is_err());
    assert!(!stage.exists());
    assert!(cache.contains_verified("step", fp));
    assert_eq!(fs::read(&published).unwrap(), b"complete");

    fs::write(&published, b"corrupt").unwrap();
    assert!(!cache.contains_verified("step", fp));
    drop(writer);
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn elf_text_sha256_extracts_exact_text_section() {
    // Minimal little-endian ELF32 with null, .text, and .shstrtab sections.
    let text = b"\x01\x02\x03\x04\xde\xad\xbe\xef";
    let shstrtab = b"\0.text\0.shstrtab\0";
    let text_off = 52usize;
    let str_off = text_off + text.len();
    let shoff = str_off + shstrtab.len();
    let mut elf = vec![0u8; shoff + 3 * 40];
    elf[0..4].copy_from_slice(b"\x7fELF");
    elf[4] = 1; // ELF32
    elf[5] = 1; // little-endian
    elf[32..36].copy_from_slice(&(shoff as u32).to_le_bytes()); // e_shoff
    elf[46..48].copy_from_slice(&40u16.to_le_bytes()); // e_shentsize
    elf[48..50].copy_from_slice(&3u16.to_le_bytes()); // e_shnum
    elf[50..52].copy_from_slice(&2u16.to_le_bytes()); // e_shstrndx
    elf[text_off..text_off + text.len()].copy_from_slice(text);
    elf[str_off..str_off + shstrtab.len()].copy_from_slice(shstrtab);
    // Section 1: .text (SHT_PROGBITS = 1)
    let s1 = shoff + 40;
    elf[s1..s1 + 4].copy_from_slice(&1u32.to_le_bytes());
    elf[s1 + 4..s1 + 8].copy_from_slice(&1u32.to_le_bytes());
    elf[s1 + 16..s1 + 20].copy_from_slice(&(text_off as u32).to_le_bytes());
    elf[s1 + 20..s1 + 24].copy_from_slice(&(text.len() as u32).to_le_bytes());
    // Section 2: .shstrtab (SHT_STRTAB = 3)
    let s2 = shoff + 80;
    elf[s2..s2 + 4].copy_from_slice(&7u32.to_le_bytes());
    elf[s2 + 4..s2 + 8].copy_from_slice(&3u32.to_le_bytes());
    elf[s2 + 16..s2 + 20].copy_from_slice(&(str_off as u32).to_le_bytes());
    elf[s2 + 20..s2 + 24].copy_from_slice(&(shstrtab.len() as u32).to_le_bytes());

    assert_eq!(elf_text_sha256_hex(&elf).unwrap(), sha256_hex(text));
    assert!(elf_text_sha256_hex(b"not an elf").is_err());
    // Changing .text type to SHT_NOBITS (8) must fail.
    let mut nobits = elf.clone();
    nobits[s1 + 4..s1 + 8].copy_from_slice(&8u32.to_le_bytes());
    assert!(elf_text_sha256_hex(&nobits).is_err());
}
