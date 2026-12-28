//! Loops the compiler turns into wide lanes on a host that has them.

/// Functions whose body is also compiled for AVX2, and runs that way on a host with it. The body
/// is plain Rust, so both ways give the same bits.
///
/// Only code that is inlined into the body gets the wide lanes. `collect` and `extend` are not: they
/// call library functions compiled for any host. So a body writes into a buffer of its caller, in a
/// `for` loop, and one that returns a value with memory of its own does not build.
#[macro_export]
macro_rules! wide {
    ($(#[$doc:meta])* $name:ident($($arg:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$doc])*
        pub fn $name($($arg: $t),*) $(-> $r)? {
            #[inline(always)]
            fn plain($($arg: $t),*) $(-> $r)? $body
            $(const { assert!(!std::mem::needs_drop::<$r>(), "a wide loop writes into a buffer of its caller") };)?
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                unsafe fn avx2($($arg: $t),*) $(-> $r)? { plain($($arg),*) }
                if std::is_x86_feature_detected!("avx2") {
                    // SAFETY: the feature was detected at run time; the body is the plain loop.
                    return unsafe { avx2($($arg),*) };
                }
            }
            plain($($arg),*)
        }
    };
}
pub use crate::wide;
