//! The native compiler has no AVX2 intrinsics. Cargo uses the same assembly only in tests.
use crate::vision::cpu::has_avx2;

#[cfg(all(test, not(feature = "openrattle-native")))]
std::arch::global_asm!(include_str!("encode_x86_64.S"), options(att_syntax));

unsafe extern "C" {
    fn gaudium_fp8_bf16(src: *const [u8; 2], dst: *mut u8, count: usize, scale: f32);
    fn gaudium_fp8_f32(src: *const f32, dst: *mut u8, count: usize, scale: f32);
}

// TODO(rusty-bends-overhaul): each leaf gets only whole groups in the common prefix, on a host that saves YMM.
fn prefix(input: usize, output: usize) -> usize {
    let n = input.min(output) / 16 * 16;
    if n != 0 && has_avx2() { n } else { 0 }
}

pub(super) fn encode(src: &[f32], scale: f32, out: &mut [u8]) -> usize {
    let n = prefix(src.len(), out.len());
    if n != 0 {
        // SAFETY: prefix checks AVX2 and both lengths. The borrows exclude overlap.
        unsafe { gaudium_fp8_f32(src.as_ptr(), out.as_mut_ptr(), n, scale) };
    }
    n
}

pub(super) fn encode_bf16(src: &[[u8; 2]], scale: f32, out: &mut [u8]) -> usize {
    let n = prefix(src.len(), out.len());
    if n != 0 {
        // SAFETY: the same checks, counting pairs of bytes on input and bytes on output.
        unsafe { gaudium_fp8_bf16(src.as_ptr(), out.as_mut_ptr(), n, scale) };
    }
    n
}
