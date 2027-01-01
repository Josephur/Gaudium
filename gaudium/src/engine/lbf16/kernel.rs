//! Pinned `g2cf-exec` [`KernelSpec`] and strict tensor/index-space validator for
//! `lbf16_4e_asm_pf_gaudi2.o` (hand-scheduled Gaudi 2 VLIW `LBF16-4E` v7 decompressor).

use std::path::Path;

use g2cf_exec::{
    arena::CACHE_LINE,
    kernel::Kernel,
    packets::PacketError,
    tpc::{
        Authenticated, Element, IndexSpace, KernelSpec,
        Operand::{self, Input, Output},
        Tensor,
    },
};

use crate::engine::direct_abi::{admit, pin, TableKernel, CORES};

use super::{GRID_ELEMS, LBF16_MAX_ROWS, LBF16_WORKERS, ROWS_PER_GRID, ROW_ELEMS};

const _: () = assert!(LBF16_WORKERS == CORES as usize && CORES == 24);

/// Compiled TPC ELF filename produced by `kernels/tpc/kernels.mk`.
pub const LBF16_4E_KERNEL_FILE: &str = "lbf16_4e_asm_pf_gaudi2.o";

/// SHA-384 digest of the authenticated `.text` section of `lbf16_4e_asm_pf_gaudi2.o`.
pub const LBF16_4E_TEXT_SHA384_HEX: &str =
    "0c09c5cfb548d74cee676dcf69a848e6766b91cc7c803bc6b414375ace0674a7f6feb041b63eb7a07de209fe1ec48b71";

/// Binary SHA-384 pin of `lbf16_4e_asm_pf_gaudi2.o` `.text`.
pub const LBF16_4E_TEXT_SHA384: [u8; 48] = pin(LBF16_4E_TEXT_SHA384_HEX);

/// Exact 5-operand ABI of `lbf16_4e_asm_pf_gaudi2.o`:
/// `[t_e4, t_low, t_lut, t_esc_data, t_out]`.
pub const LBF16_4E_OPERANDS: [Operand; 5] = [
    Input(Element::U8),    // 0: t_e4       [256, rows]
    Input(Element::U8),    // 1: t_low      [512, rows]
    Input(Element::U8),    // 2: t_lut      [256]
    Input(Element::U32),   // 3: t_esc_data [2, max(1, n_esc)]
    Output(Element::Bf16), // 4: t_out      [512, rows]
];

/// Group quotient, remainder, then the 25 worker prefix offsets.
pub const LBF16_4E_SCALARS: usize = 2 + LBF16_WORKERS + 1;

pub(super) fn launch_scalars(
    groups: u32,
    offsets: &[u32; LBF16_WORKERS + 1],
) -> [u32; LBF16_4E_SCALARS] {
    let mut words = [0; LBF16_4E_SCALARS];
    words[0] = groups / CORES;
    words[1] = groups % CORES;
    words[2..].copy_from_slice(offsets);
    words
}

/// Pinned `g2cf-exec` kernel specification for `lbf16_4e_asm_pf_gaudi2.o`.
pub const LBF16_4E_SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: LBF16_4E_TEXT_SHA384,
    operands: &LBF16_4E_OPERANDS,
    scalar_words: LBF16_4E_SCALARS,
    validate: validate_lbf16_4e,
};

/// Shared [`TableKernel`] descriptor for Direct-SCAL kernel tables (`direct_abi::TableTexts`).
#[allow(dead_code)]
pub(crate) const LBF16_4E_TABLE_KERNEL: TableKernel = TableKernel {
    file: LBF16_4E_KERNEL_FILE,
    pin: LBF16_4E_TEXT_SHA384,
    operands: &LBF16_4E_OPERANDS,
    scalars: LBF16_4E_SCALARS,
    validate: validate_lbf16_4e,
};

/// Compiled TPC ELF filename for reassembling multi-tile PerTile MME BF16 outputs (`M > 1`).
pub const LBF16_TILE_JOIN_KERNEL_FILE: &str = "lbf16_tile_join_gaudi2.o";

/// SHA-384 digest of the authenticated `.text` section of `lbf16_tile_join_gaudi2.o`.
pub const LBF16_TILE_JOIN_TEXT_SHA384_HEX: &str =
    "19e20a20890dfe6ddb1b60f60892eb2cc5d9f594d02932ec5483991913cd7d276181ab4592e447c5db94f4795ece8acf";

/// Binary SHA-384 pin of `lbf16_tile_join_gaudi2.o` `.text`.
pub const LBF16_TILE_JOIN_TEXT_SHA384: [u8; 48] = pin(LBF16_TILE_JOIN_TEXT_SHA384_HEX);

/// Exact 2-operand ABI of `lbf16_tile_join_gaudi2.o`:
/// `[src: [128, (M * N) / 128] Bf16, dst: [N, M] Bf16]`.
pub const LBF16_TILE_JOIN_OPERANDS: [Operand; 2] = [
    Input(Element::Bf16),
    Output(Element::Bf16),
];

/// Pinned `g2cf-exec` kernel specification for `lbf16_tile_join_gaudi2.o`.
pub const LBF16_TILE_JOIN_SPEC: KernelSpec<'static> = KernelSpec {
    text_sha384: LBF16_TILE_JOIN_TEXT_SHA384,
    operands: &LBF16_TILE_JOIN_OPERANDS,
    scalar_words: 1,
    validate: validate_lbf16_tile_join,
};

/// Shared [`TableKernel`] descriptor for `lbf16_tile_join_gaudi2.o`.
#[allow(dead_code)]
pub(crate) const LBF16_TILE_JOIN_TABLE_KERNEL: TableKernel = TableKernel {
    file: LBF16_TILE_JOIN_KERNEL_FILE,
    pin: LBF16_TILE_JOIN_TEXT_SHA384,
    operands: &LBF16_TILE_JOIN_OPERANDS,
    scalars: 1,
    validate: validate_lbf16_tile_join,
};

/// Build the 24-TPC index space for `lbf16_tile_join_gaudi2.o` joining `[M, N]` BF16 outputs.
// TODO(proof #1217): grid covers every (col_vec, row) in [0..N/128) x [0..M) with <= CORES boxes.
pub fn lbf16_tile_join_index_space(m: u32, n: u32) -> Result<IndexSpace, PacketError> {
    if m == 0 || n == 0 || !n.is_multiple_of(128) {
        return Err(PacketError::Length);
    }
    let n_vecs = n / 128;
    let (box0, box1) = if m >= CORES {
        (n_vecs, m.div_ceil(CORES))
    } else {
        (n_vecs.div_ceil(CORES), m)
    };
    Ok(IndexSpace {
        base: [0; 5],
        grid: [n_vecs, m, 1, 1, 1],
        box_size: [box0, box1, 1, 1, 1],
        first_tpc: 0,
    })
}

/// Strict launch validator for `lbf16_tile_join_gaudi2.o`.
// TODO(proof #1217): src and dst hold exact M*N BF16 elements, are 128-byte aligned,
// disjoint, and main_w partitions N into 128-aligned tile widths with no 32-bit index overflow.
pub fn validate_lbf16_tile_join(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let [src, dst] = args else {
        return Err(PacketError::Job);
    };
    let [main_w] = scalars else {
        return Err(PacketError::Job);
    };
    let n = dst.size[0];
    let m = dst.size[1];
    if m == 0
        || n == 0
        || !n.is_multiple_of(128)
        || *main_w == 0
        || !main_w.is_multiple_of(128)
        || *main_w > n
    {
        return Err(PacketError::Job);
    }
    let elems = u64::from(m).checked_mul(u64::from(n)).ok_or(PacketError::Length)?;
    if elems > i32::MAX as u64 {
        return Err(PacketError::Length);
    }
    let total_vecs = u32::try_from(elems / 128).map_err(|_| PacketError::Length)?;
    check_dense(src, Element::Bf16, &[128, total_vecs])?;
    check_dense(dst, Element::Bf16, &[n, m])?;
    if src.buffer.overlaps(dst.buffer) {
        return Err(PacketError::Job);
    }
    if *space != lbf16_tile_join_index_space(m, n)? {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Authenticate a loaded `lbf16_tile_join_gaudi2.o` ELF blob against [`LBF16_TILE_JOIN_SPEC`].
pub fn authenticate_lbf16_tile_join(
    elf: &[u8],
) -> Result<Authenticated<'_>, Box<dyn std::error::Error>> {
    let kernel = Kernel::elf(elf, ".text")?;
    if kernel.text().len() >= 64 * 1024 {
        return Err("LBF16 tile-join kernel exceeds the instruction window".into());
    }
    let auth = admit(LBF16_TILE_JOIN_KERNEL_FILE, LBF16_TILE_JOIN_SPEC, kernel, None)?;
    if auth.needs_h6() || auth.small_vlm() {
        return Err(
            format!("{LBF16_TILE_JOIN_KERNEL_FILE} unexpectedly requires H6 or small VLM").into(),
        );
    }
    Ok(auth)
}

/// Read and authenticate `lbf16_tile_join_gaudi2.o` from `kernel_dir`.
pub fn load_lbf16_tile_join_elf(kernel_dir: &Path) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let path = kernel_dir.join(LBF16_TILE_JOIN_KERNEL_FILE);
    let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() > (2 << 20) {
        return Err(format!("invalid ELF size {} for {}", bytes.len(), path.display()).into());
    }
    let _ = authenticate_lbf16_tile_join(&bytes)?;
    Ok(bytes)
}

/// Issue one box for each active cyclic owner, starting on TPC zero.
// TODO(proof #1217): each two-row group g is visited once by worker g % CORES.
pub fn lbf16_index_space(lbf16_rows: u32) -> Result<IndexSpace, PacketError> {
    let rows = lbf16_rows as usize;
    if rows < ROWS_PER_GRID || rows % ROWS_PER_GRID != 0 || rows > LBF16_MAX_ROWS {
        return Err(PacketError::Length);
    }
    let grid1 = lbf16_rows / ROWS_PER_GRID as u32;
    Ok(IndexSpace {
        base: [0; 5],
        grid: [1, grid1.min(CORES), 1, 1, 1],
        box_size: [1; 5],
        first_tpc: 0,
    })
}

/// Check that `tensor` is an exact, 128-byte-aligned dense tensor of `dims` elements of `el`.
fn check_dense(tensor: &Tensor, el: Element, dims: &[u32]) -> Result<(), PacketError> {
    let bytes = dims
        .iter()
        .try_fold(el.bytes(), |acc, &d| acc.checked_mul(u64::from(d)))
        .ok_or(PacketError::Length)?;
    if !tensor.buffer.address().is_multiple_of(CACHE_LINE)
        || tensor.buffer.bytes() != bytes
        || *tensor != Tensor::dense(tensor.buffer, dims)?
    {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Strict launch validator for `lbf16_4e_asm_pf_gaudi2.o`.
///
/// Validate the dense tensors, cyclic distribution and per-worker capacities.
/// The upload path separately checks every patch coordinate against the E4 plane.
// TODO(proof #1217): accepted worker ranges partition the active pairs within the tensor.
pub fn validate_lbf16_4e(
    args: &[Tensor],
    scalars: &[u32],
    space: &IndexSpace,
) -> Result<(), PacketError> {
    let [t_e4, t_low, t_lut, t_esc_data, t_out] = args else {
        return Err(PacketError::Job);
    };
    // 1. Validate output shape [512, rows] BF16 first to derive `rows` and `grid1`.
    let rows = t_out.size[1];
    let rows_usize = rows as usize;
    if t_out.size[0] != ROW_ELEMS as u32
        || rows_usize < ROWS_PER_GRID
        || rows_usize % ROWS_PER_GRID != 0
        || rows_usize > LBF16_MAX_ROWS
    {
        return Err(PacketError::Job);
    }
    check_dense(t_out, Element::Bf16, &[ROW_ELEMS as u32, rows])?;
    let grid1 = rows / ROWS_PER_GRID as u32;

    // 2. Validate compressed input tensors against `rows` and `grid1`.
    let half_row = (ROW_ELEMS / 2) as u32; // 256
    check_dense(t_e4, Element::U8, &[half_row, rows])?;
    check_dense(t_low, Element::U8, &[ROW_ELEMS as u32, rows])?;
    check_dense(t_lut, Element::U8, &[half_row])?;
    let esc_slots = t_esc_data.size[1];
    let max_esc_slots = rows.checked_mul(half_row).ok_or(PacketError::Length)?;
    if t_esc_data.size[0] != 2 || esc_slots == 0 || esc_slots > max_esc_slots {
        return Err(PacketError::Job);
    }
    check_dense(t_esc_data, Element::U32, &[2, esc_slots])?;

    // 3. Output buffer must not overlap any input operand.
    if args[..4]
        .iter()
        .any(|inp| t_out.buffer.overlaps(inp.buffer))
    {
        return Err(PacketError::Job);
    }

    // Every prefix is bounded by the final count. Inactive workers own no pairs.
    if *space != lbf16_index_space(rows)?
        || scalars.len() != LBF16_4E_SCALARS
        || scalars[0] != grid1 / CORES
        || scalars[1] != grid1 % CORES
        || scalars[2] != 0
        || scalars[LBF16_4E_SCALARS - 1].max(1) != esc_slots
    {
        return Err(PacketError::Job);
    }
    for (owner, range) in scalars[2..].windows(2).enumerate() {
        let groups = scalars[0] + u32::from((owner as u32) < scalars[1]);
        if range[1] < range[0] || range[1] - range[0] > groups * (GRID_ELEMS as u32 / 2) {
            return Err(PacketError::Job);
        }
    }

    Ok(())
}

/// Authenticate a loaded `lbf16_4e_asm_pf_gaudi2.o` ELF blob against [`LBF16_4E_SPEC`].
pub fn authenticate_lbf16_4e(elf: &[u8]) -> Result<Authenticated<'_>, Box<dyn std::error::Error>> {
    let kernel = Kernel::elf(elf, ".text")?;
    if kernel.text().len() >= 64 * 1024 {
        return Err("LBF16 kernel exceeds the instruction window".into());
    }
    let auth = admit(LBF16_4E_KERNEL_FILE, LBF16_4E_SPEC, kernel, None)?;
    if auth.needs_h6() || auth.small_vlm() {
        return Err(format!("{LBF16_4E_KERNEL_FILE} unexpectedly requires H6 or small VLM").into());
    }
    Ok(auth)
}

/// Read and authenticate `lbf16_4e_asm_pf_gaudi2.o` from `kernel_dir`.
pub fn load_lbf16_4e_elf(kernel_dir: &Path) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let path = kernel_dir.join(LBF16_4E_KERNEL_FILE);
    let bytes = std::fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.len() > (2 << 20) {
        return Err(format!("invalid ELF size {} for {}", bytes.len(), path.display()).into());
    }
    let _ = authenticate_lbf16_4e(&bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::{Arena, SRAM_BYTES};

    fn build_valid_args(rows: u32, esc_slots: u32, sram_out: bool) -> ([Tensor; 5], IndexSpace) {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 64 << 20).unwrap();
        let e4 = hbm.persistent(u64::from(rows) * 256, CACHE_LINE).unwrap();
        let low = hbm.persistent(u64::from(rows) * 512, CACHE_LINE).unwrap();
        let lut = hbm.persistent(256, CACHE_LINE).unwrap();
        let data = hbm
            .persistent(u64::from(esc_slots) * 8, CACHE_LINE)
            .unwrap();
        let out_bytes = u64::from(rows) * 512 * 2;
        let out = if sram_out {
            let mut sram = Arena::sram(SRAM_BYTES).unwrap();
            sram.persistent(out_bytes, CACHE_LINE).unwrap()
        } else {
            hbm.persistent(out_bytes, CACHE_LINE).unwrap()
        };
        let tensors = [
            Tensor::dense(e4, &[256, rows]).unwrap(),
            Tensor::dense(low, &[512, rows]).unwrap(),
            Tensor::dense(lut, &[256]).unwrap(),
            Tensor::dense(data, &[2, esc_slots]).unwrap(),
            Tensor::dense(out, &[512, rows]).unwrap(),
        ];
        (tensors, lbf16_index_space(rows).unwrap())
    }

    #[test]
    fn validator_accepts_hbm_and_sram_outputs_for_valid_geometries() {
        for (rows, esc_slots, sram_out) in [
            (2, 1, false),
            (2, 1, true),
            (128, 37, true),
            (13_312, 1024, true), // Muse Glimmer q_proj tile [1024, 6656] = 13 MiB
            (21_632, 4096, true), // Muse Glimmer mlp_gate tile [1664, 6656] = 21.125 MiB
        ] {
            let (args, sp) = build_valid_args(rows, esc_slots, sram_out);
            let mut offsets = [esc_slots; LBF16_WORKERS + 1];
            offsets[0] = 0;
            assert_eq!(
                validate_lbf16_4e(&args, &launch_scalars(rows / 2, &offsets), &sp),
                Ok(())
            );
            if esc_slots == 1 {
                offsets.fill(0);
                assert_eq!(
                    validate_lbf16_4e(&args, &launch_scalars(rows / 2, &offsets), &sp),
                    Ok(())
                );
            }
        }
    }

    #[test]
    fn launch_rejects_wrong_worker_counts_ranges_and_inactive_patches() {
        for groups in [1, 23, 24, 25, 49] {
            let (args, sp) = build_valid_args(groups * 2, 16, true);
            assert_eq!(sp.grid[1], groups.min(CORES));
            let mut offsets = [16; LBF16_WORKERS + 1];
            offsets[0] = 0;
            let words = launch_scalars(groups, &offsets);
            assert_eq!(validate_lbf16_4e(&args, &words, &sp), Ok(()));
            for (idx, value) in [
                (0, 99),
                (1, 24),
                (2, 1),
                (4, 15),
                (LBF16_4E_SCALARS - 1, 17),
            ] {
                let mut bad = words;
                bad[idx] = value;
                assert_eq!(validate_lbf16_4e(&args, &bad, &sp), Err(PacketError::Job));
            }
            if groups < CORES {
                offsets[1..=groups as usize].fill(15);
                assert!(validate_lbf16_4e(&args, &launch_scalars(groups, &offsets), &sp).is_err());
            }
        }
        let (args, sp) = build_valid_args(48, 513, true);
        let mut offsets = [513; LBF16_WORKERS + 1];
        offsets[0] = 0;
        assert!(validate_lbf16_4e(&args, &launch_scalars(24, &offsets), &sp).is_err());
    }

    #[test]
    fn validator_rejects_bad_scalars_shapes_alignment_overlap_and_grid() {
        let (args, sp) = build_valid_args(128, 16, false);

        let mut offsets = [16; LBF16_WORKERS + 1];
        offsets[0] = 0;
        let words = launch_scalars(64, &offsets);
        // Bad scalars.
        assert_eq!(validate_lbf16_4e(&args, &[], &sp), Err(PacketError::Job));
        assert_eq!(validate_lbf16_4e(&args, &[2], &sp), Err(PacketError::Job));
        assert_eq!(
            validate_lbf16_4e(&args, &[0, 0], &sp),
            Err(PacketError::Job)
        );

        // Wrong operand count.
        assert_eq!(
            validate_lbf16_4e(&args[..4], &words, &sp),
            Err(PacketError::Job)
        );

        // Odd rows rejected.
        assert!(lbf16_index_space(3).is_err());
        assert!(lbf16_index_space(0).is_err());
        assert!(lbf16_index_space((LBF16_MAX_ROWS + 2) as u32).is_err());

        // Incorrect pair shape with the same byte count.
        let mut bad_data = args;
        bad_data[3] = Tensor::dense(args[3].buffer, &[4, 8]).unwrap();
        assert!(validate_lbf16_4e(&bad_data, &words, &sp).is_err());

        let mut stale = args;
        stale[1] = Tensor::dense(args[1].buffer, &[256, 128]).unwrap();
        assert!(validate_lbf16_4e(&stale, &words, &sp).is_err());

        // Misaligned buffer base (offset + 64 bytes).
        let mut misaligned = args;
        let big = Arena::hbm(0x1001_6000_9000_0000, 4096).unwrap().backing();
        let unaligned_lut = big.subspan(64, 256).unwrap();
        misaligned[2] = Tensor::dense(unaligned_lut, &[256]).unwrap();
        assert_eq!(
            validate_lbf16_4e(&misaligned, &words, &sp),
            Err(PacketError::Job)
        );

        // Output aliases input (shape-valid [512, 128] = 131,072 B span overlapping t_low).
        let mut alias = args;
        let alias_arena = Arena::hbm(alias[1].buffer.address(), 256 << 10).unwrap();
        let alias_out = alias_arena.backing().subspan(0, 128 * 512 * 2).unwrap();
        assert!(alias_out.overlaps(alias[1].buffer));
        alias[4] = Tensor::dense(alias_out, &[512, 128]).unwrap();
        assert_eq!(
            validate_lbf16_4e(&alias, &words, &sp),
            Err(PacketError::Job)
        );

        // Too many TPC boxes (> 24).
        let mut bad_sp = sp;
        bad_sp.grid[1] = 25;
        assert_eq!(
            validate_lbf16_4e(&args, &words, &bad_sp),
            Err(PacketError::Job)
        );

        // Non-zero base or first_tpc.
        let mut bad_base = sp;
        bad_base.base[1] = 1;
        assert_eq!(
            validate_lbf16_4e(&args, &words, &bad_base),
            Err(PacketError::Job)
        );
        let mut bad_first = sp;
        bad_first.first_tpc = 1;
        assert_eq!(
            validate_lbf16_4e(&args, &words, &bad_first),
            Err(PacketError::Job)
        );
    }

    #[test]
    fn tile_join_validator_checks_shapes_alignment_disjointness_and_main_w() {
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 128 << 20).unwrap();
        for (m, n, main_w) in [
            (16, 4096, 1536),
            (16, 6656, 2048),
            (16, 19968, 1536),
            (512, 19968, 1536),
            (512, 6656, 512),
        ] {
            let bytes = u64::from(m) * u64::from(n) * 2;
            let src = hbm.persistent(bytes, CACHE_LINE).unwrap();
            let dst = hbm.persistent(bytes, CACHE_LINE).unwrap();
            let args = [
                Tensor::dense(src, &[128, (m * n) / 128]).unwrap(),
                Tensor::dense(dst, &[n, m]).unwrap(),
            ];
            let sp = lbf16_tile_join_index_space(m, n).unwrap();
            assert_eq!(validate_lbf16_tile_join(&args, &[main_w], &sp), Ok(()));
            // Reject bad main_w, overlap, or wrong index space.
            assert!(validate_lbf16_tile_join(&args, &[0], &sp).is_err());
            assert!(validate_lbf16_tile_join(&args, &[main_w + 64], &sp).is_err());
            assert!(validate_lbf16_tile_join(&args, &[n + 128], &sp).is_err());
            let overlap = [args[0], Tensor::dense(src, &[n, m]).unwrap()];
            assert!(validate_lbf16_tile_join(&overlap, &[main_w], &sp).is_err());
        }
    }

    #[test]
    fn a_decoder_kernel_of_another_build_is_named_with_its_pin() {
        use crate::engine::direct_abi::fixtures::{is_pin_mismatch, object_of};
        let object = object_of(&[0; 32]);
        let why = authenticate_lbf16_4e(&object).err().unwrap().to_string();
        assert!(is_pin_mismatch(&why, LBF16_4E_KERNEL_FILE), "{why}");
        let why = authenticate_lbf16_tile_join(&object).err().unwrap().to_string();
        assert!(is_pin_mismatch(&why, LBF16_TILE_JOIN_KERNEL_FILE), "{why}");
    }

    /// Authenticates the freshly built LBF16 ELFs from `GAUDIUM_KERNELS`.
    /// Run via `.agents/tools/g2r test lbf16-glimmer --lib lbf16 -- --ignored`.
    #[test]
    #[ignore]
    fn compiled_kernel_elf_matches_pinned_sha384_and_contract() {
        let kdir = std::env::var_os("GAUDIUM_KERNELS")
            .expect("GAUDIUM_KERNELS must point to the built kernel directory");
        let elf = load_lbf16_4e_elf(Path::new(&kdir)).expect("load and authenticate ELF");
        assert!(Kernel::elf(&elf, ".text").unwrap().text().len() < 64 * 1024);
        let auth = authenticate_lbf16_4e(&elf).expect("authenticate");
        assert!(!auth.needs_h6());
        assert!(!auth.small_vlm());

        let join_elf =
            load_lbf16_tile_join_elf(Path::new(&kdir)).expect("load and authenticate tile_join");
        assert!(Kernel::elf(&join_elf, ".text").unwrap().text().len() < 64 * 1024);
        let join_auth = authenticate_lbf16_tile_join(&join_elf).expect("authenticate tile_join");
        assert!(!join_auth.needs_h6());
        assert!(!join_auth.small_vlm());
    }
}
