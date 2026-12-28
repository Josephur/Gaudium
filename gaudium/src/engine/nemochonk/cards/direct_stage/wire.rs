//! Numbers, strings and arrays on the socket between the reference check and its workers.

use super::*;

pub(super) fn w_u64(s: &mut UnixStream, v: u64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
pub(super) fn r_u64(s: &mut UnixStream) -> Result<u64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
pub(super) fn w_f64(s: &mut UnixStream, v: f64) -> Result<(), String> {
    s.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
pub(super) fn r_f64(s: &mut UnixStream) -> Result<f64, String> {
    let mut b = [0u8; 8];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
pub(super) fn w_str(s: &mut UnixStream, v: &str) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    s.write_all(v.as_bytes()).map_err(|e| e.to_string())
}
pub(super) fn r_str(s: &mut UnixStream) -> Result<String, String> {
    let n = r_u64(s)? as usize;
    if n > (4 << 20) {
        return Err("ref-worker string too large".into());
    }
    let mut b = vec![0u8; n];
    s.read_exact(&mut b).map_err(|e| e.to_string())?;
    String::from_utf8(b).map_err(|e| e.to_string())
}
pub(super) fn w_i32_vec(s: &mut UnixStream, v: &[i32]) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    for &x in v {
        s.write_all(&x.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}
pub(super) fn r_i32_vec(s: &mut UnixStream) -> Result<Vec<i32>, String> {
    let n = r_u64(s)? as usize;
    let mut raw = vec![0u8; n * 4];
    s.read_exact(&mut raw).map_err(|e| e.to_string())?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
pub(super) fn w_f32_vec(s: &mut UnixStream, v: &[f32]) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    let mut raw = Vec::with_capacity(v.len() * 4);
    for &x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    s.write_all(&raw).map_err(|e| e.to_string())
}
pub(super) fn r_f32_vec(s: &mut UnixStream) -> Result<Vec<f32>, String> {
    let n = r_u64(s)? as usize;
    let mut raw = vec![0u8; n * 4];
    s.read_exact(&mut raw).map_err(|e| e.to_string())?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
pub(super) fn w_u16_vec(s: &mut UnixStream, v: &[u16]) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    let mut raw = Vec::with_capacity(v.len() * 2);
    for &x in v {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    s.write_all(&raw).map_err(|e| e.to_string())
}
pub(super) fn r_u16_vec(s: &mut UnixStream) -> Result<Vec<u16>, String> {
    let n = r_u64(s)? as usize;
    let mut raw = vec![0u8; n * 2];
    s.read_exact(&mut raw).map_err(|e| e.to_string())?;
    Ok(raw
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}
pub(super) fn w_bytes(s: &mut UnixStream, v: &[u8]) -> Result<(), String> {
    w_u64(s, v.len() as u64)?;
    s.write_all(v).map_err(|e| e.to_string())
}
pub(super) fn r_bytes(s: &mut UnixStream) -> Result<Vec<u8>, String> {
    let n = r_u64(s)? as usize;
    if n > (16 << 20) {
        return Err(format!("ref-worker byte payload too large ({n} B)"));
    }
    let mut buf = vec![0u8; n];
    s.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(buf)
}

pub(super) const RC_OP_RESET: u64 = 1;
pub(super) const RC_OP_FORWARD: u64 = 2;
pub(super) const RC_OP_MTP: u64 = 3;
pub(super) const RC_OP_CLOSE: u64 = 4;
pub(super) const RC_OK: u64 = 20;
pub(super) const RC_ERR: u64 = 21;
