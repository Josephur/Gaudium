//! CPU-only contract for the same vision resize and processor check source in both frontends.
#[path = "../src/vision/cpu.rs"]
mod cpu;
#[path = "../src/vision/resize.rs"]
mod resize;

use resize::{column, make_weights, resize_across, resize_down, resize_rgb, row_across};

/// FNV-1a 64 of every byte that the plain passes gave: the same number in both frontends.
struct Sum(u64);

impl Sum {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Any bytes, only the two ends of a byte, or only the largest byte.
    fn bytes(&mut self, len: usize, kind: usize) -> Vec<u8> {
        (0..len)
            .map(|_| match kind % 3 {
                0 => self.next() as u8,
                1 => (self.next() & 1) as u8 * 255,
                _ => 255,
            })
            .collect()
    }
}

/// The rows of `src` resampled plainly, which the pass that the processor selects has to give too.
fn across(src: &[u8], w: usize, h: usize, ow: usize, sum: &mut Sum) -> Vec<u8> {
    let ax = make_weights(w, ow);
    let mut plain = vec![0u8; ow * h * 3];
    for (row, out) in src.chunks_exact(3 * w).zip(plain.chunks_exact_mut(3 * ow)) {
        row_across(row, &ax, out);
    }
    assert!(resize_across(src, w, h, &ax) == plain, "{w}x{h} to {ow} pixels a row");
    sum.add(&plain);
    plain
}

/// The same for the columns of `h` rows of `len` bytes.
fn down(src: &[u8], len: usize, h: usize, oh: usize, sum: &mut Sum) -> Vec<u8> {
    let ax = make_weights(h, oh);
    let mut plain = vec![0u8; len * oh];
    for (y, out) in plain.chunks_exact_mut(len).enumerate() {
        let k = &ax.w[y * ax.ksize..][..ax.n[y]];
        column(&src[ax.lo[y] * len..][..k.len() * len], k, ax.precision, 0, out);
    }
    assert!(resize_down(src, len, h, &ax) == plain, "{h} rows of {len} bytes to {oh} rows");
    sum.add(&plain);
    plain
}

/// The passes for AVX2 and the plain ones give the same bytes: at every row length on both sides of
/// a block of 16 bytes and a group of four pixels, with odd and even numbers of rows, at both ends
/// of a row and with the largest swings a picture can hold. The bytes are the pinned ones.
#[cfg_attr(test, test)]
fn wide_resize_passes_give_the_bytes_of_the_plain_ones() {
    let (mut random, mut sum) = (Random(0x9e37_79b9_7f4a_7c15), Sum::new());
    for w in 1..=40 {
        for ow in 1..=40 {
            across(&random.bytes(w * 2 * 3, w + ow), w, 2, ow, &mut sum);
        }
    }
    for len in 1..=70 {
        for h in 1..=8 {
            for oh in 1..=8 {
                down(&random.bytes(len * h, len + h + oh), len, h, oh, &mut sum);
            }
        }
    }
    let sizes = [1, 2, 3, 4, 5, 7, 8, 13, 16, 17, 31, 48, 65, 97, 160];
    for round in 0..400 {
        let [w, h, ow, oh] = [(); 4].map(|()| sizes[random.next() as usize % sizes.len()]);
        let rows = across(&random.bytes(w * h * 3, round), w, h, ow, &mut sum);
        down(&rows, 3 * ow, h, oh, &mut sum);
    }
    // the shapes of the reference fingerprints: up, down and mixed, and one side unchanged
    for (w, h, ow, oh) in [(70, 50, 320, 224), (333, 517, 320, 512), (1000, 700, 992, 704), (640, 256, 640, 224), (96, 64, 96, 64)] {
        let src = random.bytes(w * h * 3, 0);
        let rows = if ow == w { src.clone() } else { across(&src, w, h, ow, &mut sum) };
        let both = if oh == h { rows } else { down(&rows, 3 * ow, h, oh, &mut sum) };
        assert!(resize_rgb(&src, w, h, ow, oh) == both, "{w}x{h} to {ow}x{oh}");
    }
    assert_eq!(sum.0, PLAIN_BYTES, "the plain passes gave other bytes: {:#018x}", sum.0);
}

const PLAIN_BYTES: u64 = 0x3fb0_d7de_9223_fbd9;

/// Memory between two pages that fault: a load or store outside a slice that touches a fence ends
/// the process.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod fenced {
    const PAGE: usize = 4096;
    const READ_WRITE: i32 = 3;
    const PRIVATE_ANONYMOUS: i32 = 0x22;

    unsafe extern "C" {
        fn mmap(at: *mut u8, len: usize, protection: i32, flags: i32, file: i32, offset: i64) -> *mut u8;
        fn mprotect(at: *mut u8, len: usize, protection: i32) -> i32;
        fn munmap(at: *mut u8, len: usize) -> i32;
    }

    pub struct Fenced {
        map: *mut u8,
        pages: usize,
        len: usize,
        at_end: bool,
    }

    impl Fenced {
        /// `len` bytes that end at the fence behind them, or begin at the fence before them.
        pub fn new(len: usize, at_end: bool) -> Self {
            let pages = len.div_ceil(PAGE).max(1);
            // SAFETY: a new private mapping of which only the pages between the fences can be accessed.
            let map = unsafe {
                let map = mmap(std::ptr::null_mut(), (pages + 2) * PAGE, 0, PRIVATE_ANONYMOUS, -1, 0);
                assert!(map as isize != -1 && mprotect(map.add(PAGE), pages * PAGE, READ_WRITE) == 0);
                map
            };
            Self { map, pages, len, at_end }
        }

        pub fn bytes(&mut self) -> &mut [u8] {
            let before = if self.at_end { self.pages * PAGE - self.len } else { 0 };
            // SAFETY: `len` bytes of the accessible pages, borrowed with the mapping.
            unsafe { std::slice::from_raw_parts_mut(self.map.add(PAGE + before), self.len) }
        }

        pub fn holding(bytes: &[u8], at_end: bool) -> Self {
            let mut fenced = Self::new(bytes.len(), at_end);
            fenced.bytes().copy_from_slice(bytes);
            fenced
        }
    }

    impl Drop for Fenced {
        fn drop(&mut self) {
            // SAFETY: the mapping of `new`, which nothing borrows any more.
            assert!(unsafe { munmap(self.map, (self.pages + 2) * PAGE) } == 0);
        }
    }
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
fn wide_row_accepts_the_exact_reach() {
    if !cpu::has_avx2() {
        return;
    }
    let windows = resize::wide::Quads::of(&make_weights(17, 4), 17);
    let pixels = vec![42; windows.reach];
    // SAFETY: the processor supports AVX2, and `pixels` has `windows.reach` bytes.
    unsafe { windows.row(&pixels, &mut [0; 12]) };
}

#[cfg(all(test, target_os = "linux", target_arch = "x86_64"))]
#[test]
#[should_panic(expected = "row.len() >= self.reach")]
fn wide_row_rejects_one_byte_short_of_the_last_load() {
    let windows = resize::wide::Quads::of(&make_weights(17, 4), 17);
    let short = vec![42; windows.reach - 1];
    // SAFETY: Quads::row checks `row.len() >= self.reach` before entering the AVX2 routine.
    unsafe { windows.row(&short, &mut [0; 12]) };
}

/// The passes for AVX2 load and store nothing outside their slices: every slice lies against a page
/// that faults, first with its end and then with its beginning.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[cfg_attr(test, test)]
fn wide_resize_passes_stay_inside_fenced_slices() {
    use fenced::Fenced;
    use resize::wide::{column_avx2, row_avx2, Quads};
    if !cpu::has_avx2() {
        return;
    }
    let mut random = Random(0x2545_f491_4f6c_dd1d);
    for at_end in [true, false] {
        for len in [16, 17, 31, 32, 33, 47, 48, 63, 64, 100] {
            for taps in 1..=7usize {
                let mut rows = Fenced::holding(&random.bytes(taps * len, taps), at_end);
                let k: Vec<i16> = (0..taps).map(|_| (random.next() % 16_384) as i16 - 4_096).collect();
                let mut weights = Fenced::new(2 * taps, at_end);
                // SAFETY: both ends of the bytes lie at even addresses, and any two bytes are a weight.
                let (_, fenced_k, _) = unsafe { weights.bytes().align_to_mut::<i16>() };
                fenced_k.copy_from_slice(&k);
                let mut out = Fenced::new(len, at_end);
                // SAFETY: the processor has AVX2.
                unsafe { column_avx2(rows.bytes(), fenced_k, 14, out.bytes()) };
                let mut plain = vec![0u8; len];
                column(rows.bytes(), &k, 14, 0, &mut plain);
                assert!(out.bytes() == plain, "{taps} rows of {len} bytes");
            }
        }
        for (w, ow) in [(1, 1), (3, 5), (4, 4), (5, 2), (8, 3), (16, 16), (17, 4), (64, 9), (97, 160), (160, 7)] {
            let ax = make_weights(w, ow);
            let quads = Quads::of(&ax, w);
            let mut pixels = random.bytes(3 * w, w);
            pixels.resize(3 * w + Quads::BEHIND, 0);
            // (no more of the row than its windows read, which is what the row is held against, once)
            assert_eq!(quads.reach, quads.lo.iter().max().unwrap() + 12 * quads.each + 4);
            assert!(quads.reach <= pixels.len());
            let mut row = Fenced::holding(&pixels[..quads.reach], at_end);
            let mut starts = Fenced::new(8 * ow, at_end);
            let mut groups = Fenced::new(8 * quads.w.len(), at_end);
            // SAFETY: both ends of each lie at addresses that 8 divides, and any 8 bytes are a `usize` or a group.
            let ((_, lo, _), (_, k, _)) = unsafe { (starts.bytes().align_to_mut::<usize>(), groups.bytes().align_to_mut::<[i16; 4]>()) };
            lo.copy_from_slice(&quads.lo);
            k.copy_from_slice(&quads.w);
            let mut out = Fenced::new(3 * ow, at_end);
            // SAFETY: the processor has AVX2, and the row is as long as the windows reach.
            unsafe { row_avx2(lo, k, quads.each, quads.precision, row.bytes(), out.bytes()) };
            let mut plain = vec![0u8; 3 * ow];
            row_across(&pixels[..3 * w], &ax, &mut plain);
            assert!(out.bytes() == plain, "{w} to {ow} pixels");
        }
    }
}

/// What a processor and its system report, and whether AVX2 and FMA may then be used.
#[cfg(any(
    all(test, target_arch = "x86_64"),
    all(feature = "openrattle-native", target_os = "linux", target_arch = "x86_64")
))]
#[cfg_attr(test, test)]
fn processors_are_judged_by_what_they_and_their_system_report() {
    const FMA: u32 = 1 << 12;
    const XSAVE: u32 = 1 << 26;
    const OSXSAVE: u32 = 1 << 27;
    const AVX2: u32 = 1 << 5;
    const SAVED: u32 = XSAVE | OSXSAVE;
    const OTHERS: u32 = !(FMA | SAVED);
    // (largest leaf, ECX of leaf 1, XCR0 or none where reading it would fault, EBX of leaf 7, AVX2, FMA)
    let processors: [(&str, u32, u32, Option<u64>, u32, bool, bool); 13] = [
        ("AVX2 and FMA, kept by the system", 13, SAVED | FMA, Some(0b111), AVX2, true, true),
        ("the same with every other bit set", u32::MAX, u32::MAX, Some(u64::MAX), u32::MAX, true, true),
        ("AVX2 without FMA", 13, SAVED | OTHERS, Some(0b111), AVX2, true, false),
        ("the system has not enabled XSAVE", 13, XSAVE | FMA | OTHERS, None, u32::MAX, false, false),
        ("OSXSAVE reported without XSAVE", 13, OSXSAVE | FMA | OTHERS, None, u32::MAX, false, false),
        ("the system keeps no YMM registers", 13, SAVED | FMA, Some(0b011), AVX2, false, false),
        ("the system keeps YMM without XMM", 13, SAVED | FMA, Some(0b101), AVX2, false, false),
        ("the system keeps neither", 13, SAVED | FMA, Some(!0b110), AVX2, false, false),
        ("FMA without AVX2", 13, SAVED | FMA, Some(0b111), !AVX2, false, false),
        ("leaf 7 is the last one", 7, SAVED | FMA, Some(0b110), AVX2, true, true),
        ("no leaf 7, whatever a read of it gives", 6, u32::MAX, None, u32::MAX, false, false),
        ("no leaf 1", 0, u32::MAX, None, u32::MAX, false, false),
        ("nothing", 13, 0, None, 0, false, false),
    ];
    for (name, largest, leaf1, xcr0, leaf7, avx2, fma) in processors {
        let level = cpu::decide(
            |leaf, part| match (leaf, part) {
                (0, 0) => [largest, 0, 0, 0],
                (1, 0) => [0, 0, leaf1, 0],
                (7, 0) => [0, leaf7, 0, 0],
                _ => panic!("{name}: CPUID leaf {leaf}, part {part} is not needed"),
            },
            || xcr0.unwrap_or_else(|| panic!("{name}: XGETBV would fault or is not needed")),
        );
        assert_eq!((level & 1 != 0, level & 2 != 0), (avx2, fma), "{name}");
    }
}

/// On Linux the kernel lists what it lets programs use: the answers here are the kernel's.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[cfg_attr(test, test)]
fn this_processor_is_judged_as_the_kernel_lists_it() {
    let text = std::fs::read_to_string("/proc/cpuinfo").expect("/proc/cpuinfo");
    let flags = text.lines().find(|line| line.starts_with("flags")).expect("a flags line");
    let listed = |flag: &str| flags.split_whitespace().any(|word| word == flag);
    assert_eq!(cpu::has_avx2(), listed("avx2"));
    assert_eq!(cpu::has_avx2_fma(), listed("avx2") && listed("fma"));
}

#[cfg(not(test))]
fn main() {
    wide_resize_passes_give_the_bytes_of_the_plain_ones();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        wide_resize_passes_stay_inside_fenced_slices();
        processors_are_judged_by_what_they_and_their_system_report();
        this_processor_is_judged_as_the_kernel_lists_it();
    }
    println!("vision resize passed, AVX2 passes {}, AVX2 with FMA {}", cpu::has_avx2(), cpu::has_avx2_fma());
}
