//! Loops the compiler turns into wide lanes on a host that has them.

/// Functions whose body is also compiled for AVX2, and runs that way on a host with it. The body
/// is plain Rust, so both ways give the same bits.
macro_rules! wide {
    ($(#[$doc:meta])* $name:ident($($arg:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $t),*) $(-> $r)? {
            #[inline(always)]
            fn plain($($arg: $t),*) $(-> $r)? $body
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
pub(crate) use wide;
