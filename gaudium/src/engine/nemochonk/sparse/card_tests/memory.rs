//! Copies between the host and the memory of the card.

use g2cf_exec::arena::Span;
use g2cf_exec::runtime::dag::{DagSession, ResidentBuffer};

pub(super) fn upload_bytes(session: &mut DagSession, buf: ResidentBuffer, dst: Span, bytes: &[u8]) {
    assert_eq!(bytes.len() as u64, dst.bytes());
    let base = dst.address() - buf.address();
    let chunk = 16usize << 20;
    let mut off = 0usize;
    while off < bytes.len() {
        let end = (off + chunk).min(bytes.len());
        session
            .upload_range(buf, base + off as u64, &bytes[off..end])
            .unwrap();
        off = end;
    }
}

pub(super) fn put_f32(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[f32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

pub(super) fn put_u32(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[u32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

pub(super) fn put_i32(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[i32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

pub(super) fn put_u16(session: &mut DagSession, buf: ResidentBuffer, dst: Span, data: &[u16]) {
    let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    upload_bytes(session, buf, dst, &bytes);
}

pub(super) fn poison_span(session: &mut DagSession, buf: ResidentBuffer, dst: Span) {
    let n = (dst.bytes() / 4) as usize;
    let words = vec![0x7fc0_1234u32; n];
    put_u32(session, buf, dst, &words);
}

fn get_bytes(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<u8> {
    session
        .download_range(buf, src.address() - buf.address(), src.bytes())
        .unwrap()
}

pub(super) fn get_i32(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<i32> {
    get_bytes(session, buf, src)
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) fn get_f32(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<f32> {
    get_bytes(session, buf, src)
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) fn get_u16(session: &mut DagSession, buf: ResidentBuffer, src: Span) -> Vec<u16> {
    get_bytes(session, buf, src)
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}
