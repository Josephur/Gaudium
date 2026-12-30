//! Tests of the heap meter, the limits of a PDF file and an orderly stop, as the native build runs them.
//!
//! One process for signal dispositions. Compile this file as an integration
//! test with Cargo or as the entry point of the native OpenRattle host check.
use gaudium_base::heap_meter::{reading, Meter, Metered};
use gaudium_pictures::pdf::{extract_text, Fail, Limits};
use std::hint::black_box;

#[global_allocator]
static ALLOCATOR: Meter = Meter;

// TODO(rusty-bends-overhaul): a successful resize keeps the original owner.
// A failed request changes neither the original block nor its charge.
fn nested_allocations() {
    assert!(reading().is_none());
    let mut block = black_box(Vec::<u8>::with_capacity(256));
    let outer = Metered::start(64 << 20);
    assert_eq!(reading().unwrap().live, 0);
    let first = black_box(vec![0u8; 2048]);
    assert!(first.iter().all(|&b| b == 0));
    let initial = reading().unwrap();
    assert!(initial.live > 2048); // Includes the block table.
    let mut inside = {
        let _inner = Metered::start(8192);
        assert_eq!(reading().unwrap().outer.unwrap().held, initial.live);
        drop(first);
        assert_eq!(reading().unwrap().outer.unwrap().held, initial.live - 2048);
        let before = block.capacity();
        block.reserve_exact(4096);
        let added = (block.capacity() - before) as u64;
        assert_eq!(reading().unwrap().live, added);
        let mut v = black_box(Vec::<u8>::with_capacity(16));
        v.extend_from_slice(b"abc");
        v.reserve_exact(3200);
        assert_eq!(reading().unwrap().live, added + v.capacity() as u64);
        let charged = reading();
        assert!(v.try_reserve_exact(usize::MAX).is_err());
        // A valid size below isize::MAX, but larger than a Linux x86-64
        // address space. This exercises allocator refusal as well as overflow.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        assert!(v.try_reserve_exact(1 << 60).is_err());
        assert_eq!(reading(), charged);
        assert_eq!(v.as_slice(), b"abc");
        v
    };
    drop(block);
    let table = initial.live - 2048;
    assert_eq!(reading().unwrap().live, table + inside.capacity() as u64);
    inside.shrink_to_fit();
    assert_eq!(reading().unwrap().live, table + inside.capacity() as u64);
    drop(inside);
    assert_eq!(reading().unwrap().live, table);
    drop(outer);
    assert!(reading().is_none());
}

fn separate_threads() {
    let _outer = Metered::start(1 << 20);
    std::thread::spawn(|| {
        assert!(reading().is_none());
        let _inner = Metered::start(8 << 20);
        let a = black_box(Vec::<u8>::with_capacity(4 << 20));
        assert!(reading().unwrap().live >= 4 << 20);
        drop(a);
    })
    .join()
    .unwrap();
    let here = reading().unwrap();
    assert_eq!(here.cap, 1 << 20);
    assert!(here.peak < here.cap);
}

fn pdf() -> Vec<u8> {
    let mut file = String::from("%PDF-1.4\n");
    let stream = "BT /F 12 Tf 30 50 Td (Paper) Tj ET\n";
    let text = format!("<< /Length {} >>\nstream\n{stream}endstream", stream.len());
    let mut entries = String::from("0000000000 65535 f \n");
    for (i, obj) in [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R /Resources << /Font << /F 5 0 R >> >> >>",
        &text,
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ].iter().enumerate() {
        entries.push_str(&format!("{:010} 00000 n \n", file.len()));
        file.push_str(&format!("{} 0 obj\n{obj}\nendobj\n", i + 1));
    }
    let offset = file.len();
    file.push_str(&format!(
        "xref\n0 6\n{entries}trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{offset}\n%%EOF\n"
    ));
    file.into_bytes()
}

fn document_limits() {
    let file = pdf();
    let limits = Limits::default();
    assert_eq!(
        extract_text(&file, &limits).unwrap().text().trim(),
        "--- Page 1 ---\nPaper"
    );
    let tight = Limits {
        max_heap: 1,
        ..Limits::default()
    };
    assert!(matches!(extract_text(&file, &tight),
        Err(Fail::TooLarge(why)) if why.contains("--pdf-max-heap-mb")));
    {
        let _request = Metered::start(1);
        assert!(matches!(extract_text(&file, &limits),
            Err(Fail::TooLarge(why)) if why.contains("request") && why.contains("--pdf-max-heap-mb")));
    }
    assert!(reading().is_none());
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn shutdown() {
    use gaudium_both::signals;
    unsafe extern "C" {
        fn raise(signal: i32) -> i32;
    }
    signals::install();
    signals::reassert();
    // SAFETY: signal constants on this target. This process owns its dispositions.
    unsafe {
        assert_eq!(raise(13), 0);
        assert!(!signals::term_requested());
        assert_eq!(raise(15), 0);
        assert!(signals::term_requested());
        assert_eq!(signals::stops_asked(), 1);
        signals::reassert();
        assert_eq!(raise(2), 0);
        assert_eq!(signals::stops_asked(), 2);
    }
}

#[cfg_attr(test, test)]
fn host_contract() {
    nested_allocations();
    separate_threads();
    document_limits();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    shutdown();
}

#[cfg(not(test))]
fn main() {
    host_contract();
    println!("heap, PDF and shutdown checks passed");
}
