//! Which wide instructions the host vision code may use: one answer for each process.
//!
//! A Cargo build asks the standard library. A native OpenRattle build for Linux x86-64 reads the
//! processor through an assembly leaf (`cpu_x86_64.S`) and judges it in [`decide`]. Both count
//! AVX2 only when the operating system keeps the registers that it uses. Any other build says no.

const AVX2: u8 = 1;
const FMA: u8 = 2;

/// Whether code written for AVX2 may run.
pub(crate) fn has_avx2() -> bool {
    level() & AVX2 != 0
}

/// Whether code written for AVX2 and FMA together may run.
pub(crate) fn has_avx2_fma() -> bool {
    has_avx2() && level() & FMA != 0
}

#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
fn level() -> u8 {
    // (the standard library reads the processor once and keeps the answer)
    if !std::arch::is_x86_feature_detected!("avx2") {
        return 0;
    }
    AVX2 | if std::arch::is_x86_feature_detected!("fma") { FMA } else { 0 }
}

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
fn level() -> u8 {
    static LEVEL: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *LEVEL.get_or_init(|| {
        decide(
            |leaf, part| {
                let mut registers = [0u32; 4];
                // SAFETY: every x86-64 processor has CPUID, and the leaf writes four words.
                unsafe { gaudium_vision_cpuid(leaf, part, &mut registers) };
                registers
            },
            // SAFETY: `decide` asks only after CPUID has reported XSAVE and OSXSAVE.
            || unsafe { gaudium_vision_xgetbv0() },
        )
    })
}

#[cfg(not(any(
    all(target_arch = "x86_64", not(feature = "openrattle-native")),
    all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")
)))]
fn level() -> u8 {
    0
}

#[cfg(all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64"))]
unsafe extern "C" {
    /// EAX, EBX, ECX and EDX of CPUID for `leaf` and `part`.
    fn gaudium_vision_cpuid(leaf: u32, part: u32, registers: *mut [u32; 4]);
    /// XCR0. Faults unless the operating system has enabled XGETBV (OSXSAVE).
    fn gaudium_vision_xgetbv0() -> u64;
}

/// The answer for a processor, from its CPUID registers (`cpuid(leaf, part)` gives EAX, EBX, ECX
/// and EDX) and its XCR0: the rule of the standard library.
// TODO(rusty-bends-overhaul): `xcr0` is read only after leaf 1 has reported XSAVE and OSXSAVE, and the
// answer holds AVX2 only if XCR0 keeps the XMM and YMM state and leaf 7 exists and reports AVX2.
#[cfg(any(
    all(test, target_arch = "x86_64"),
    all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")
))]
pub(crate) fn decide(cpuid: impl Fn(u32, u32) -> [u32; 4], xcr0: impl FnOnce() -> u64) -> u8 {
    const LEAF1_FMA: u32 = 1 << 12;
    const LEAF1_XSAVE: u32 = 1 << 26;
    const LEAF1_OSXSAVE: u32 = 1 << 27;
    const LEAF7_AVX2: u32 = 1 << 5;
    const XCR0_XMM_YMM: u64 = 0b110;
    if cpuid(0, 0)[0] < 7 {
        return 0;
    }
    let features = cpuid(1, 0)[2];
    if features & (LEAF1_XSAVE | LEAF1_OSXSAVE) != LEAF1_XSAVE | LEAF1_OSXSAVE {
        return 0;
    }
    if xcr0() & XCR0_XMM_YMM != XCR0_XMM_YMM || cpuid(7, 0)[1] & LEAF7_AVX2 == 0 {
        return 0;
    }
    AVX2 | if features & LEAF1_FMA != 0 { FMA } else { 0 }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    /// The judgement of this processor's own registers is the standard library's.
    #[test]
    fn this_processor_is_judged_as_the_standard_library_judges_it() {
        use std::arch::x86_64::{__cpuid_count, _xgetbv};
        let level = super::decide(
            |leaf, part| {
                let r = __cpuid_count(leaf, part);
                [r.eax, r.ebx, r.ecx, r.edx]
            },
            // SAFETY: `decide` asks only after CPUID has reported XSAVE and OSXSAVE.
            || unsafe { _xgetbv(0) },
        );
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        assert_eq!(level & super::AVX2 != 0, avx2);
        assert_eq!(level & super::FMA != 0, avx2 && std::arch::is_x86_feature_detected!("fma"));
    }
}
