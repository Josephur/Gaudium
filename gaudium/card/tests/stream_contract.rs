//! Tests of the copy that goes past the processor's caches.
//!
//! Run against the exported Cargo routine or its native OpenRattle build.
#[cfg(test)]
use gaudium_card::synapse::xfer::stream_copy;
#[cfg(not(test))]
use gaudium_stream::stream_copy;

fn check(src: &[u8], dst: &mut [u8], from: usize, to: usize, len: usize) {
    let expected = &src[from..from + len];
    dst.fill(0xa5);
    // SAFETY: separate allocations, with at least len bytes after each offset.
    unsafe { stream_copy(expected.as_ptr(), dst[to..to + len].as_mut_ptr(), len) };
    assert_eq!(&dst[to..to + len], expected);
    assert!(dst[..to].iter().all(|&b| b == 0xa5));
    assert!(dst[to + len..].iter().all(|&b| b == 0xa5));
}

#[cfg_attr(test, test)]
fn stream_contract() {
    const CUT: usize = 16 * 1024;
    let src: Vec<u8> = (0..CUT + 256).map(|i| (i % 251) as u8).collect();
    let mut dst = vec![0; src.len()];
    for len in [0, 1, 15, 16, 63, 64, 65, CUT - 1, CUT, CUT + 1, CUT + 63] {
        check(&src, &mut dst, 19, 67, len);
    }
    // Cover every source and destination residue. Sweep all tail sizes
    // at each destination alignment, with extra guard bytes on both sides.
    for to in 64..128 {
        for from in 0..64 {
            check(&src, &mut dst, from, to, CUT + from);
        }
    }
    let large: Vec<u8> = (0..(1 << 20) + 256).map(|i| (i % 239) as u8).collect();
    let mut buf = vec![0; large.len()];
    check(&large, &mut buf, 17, 31, 256 * 1024);
    check(&large, &mut buf, 39, 95, (1 << 20) + 9);
}

#[cfg(not(test))]
fn main() {
    stream_contract();
    println!("stream copy checks passed");
}
