//! Shared arena bump allocator, `.npy`/byte conversion, diff metrics, and DAG timing helpers.

use super::*;

/// Peak Gaudi 2 HBM2e bandwidth (GB/s) for scorecard percentages (AGENTS.md §1, §5).
pub(super) const GAUDI2_PEAK_HBM_GBPS: f64 = 2450.0;

pub(super) struct Bump {
    pub(super) base: Span,
    pub(super) used: u64,
}

impl Bump {
    pub(super) fn new(buf: ResidentBuffer) -> Self {
        Self { base: buf.span(), used: 0 }
    }

    pub(super) fn alloc(&mut self, bytes: u64) -> Result<Span, String> {
        let aligned = self.used.next_multiple_of(CACHE_LINE);
        let span = self
            .base
            .subspan(aligned, bytes)
            .map_err(|e| format!("HBM bump alloc {bytes} B at {aligned}: {e}"))?;
        self.used = aligned
            .checked_add(bytes)
            .ok_or("HBM bump overflow")?
            .next_multiple_of(CACHE_LINE);
        Ok(span)
    }

    pub(super) fn offset(&self, s: Span) -> u64 {
        s.address() - self.base.address()
    }
}

pub(super) fn read_npy_raw(path: &Path, want_descr: &str) -> Result<Vec<u8>, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if raw.len() < 10 || &raw[..6] != b"\x93NUMPY" {
        return Err(format!("{}: invalid NPY magic", path.display()));
    }
    let (hdr_len, data_off) = match raw[6] {
        1 => {
            let hl = u16::from_le_bytes([raw[8], raw[9]]) as usize;
            (hl, 10 + hl)
        }
        2 | 3 => {
            if raw.len() < 12 {
                return Err(format!("{}: truncated v2 NPY header", path.display()));
            }
            let hl = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
            (hl, 12 + hl)
        }
        v => return Err(format!("{}: unsupported NPY version {v}", path.display())),
    };
    if data_off > raw.len() {
        return Err(format!("{}: truncated NPY payload", path.display()));
    }
    let hdr = std::str::from_utf8(&raw[data_off - hdr_len..data_off])
        .map_err(|e| format!("{}: non-UTF8 NPY header: {e}", path.display()))?;
    if !hdr.contains(want_descr) {
        return Err(format!("{}: expected dtype {want_descr}, header: {hdr}", path.display()));
    }
    Ok(raw[data_off..].to_vec())
}

pub(super) fn read_npy_f32(path: &Path) -> Result<Vec<f32>, String> {
    let payload = read_npy_raw(path, "<f4")?;
    if payload.len() % 4 != 0 {
        return Err(format!("{}: f32 payload len {} not divisible by 4", path.display(), payload.len()));
    }
    Ok(payload
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn read_npy_i32(path: &Path) -> Result<Vec<i32>, String> {
    let payload = read_npy_raw(path, "<i4")?;
    if payload.len() % 4 != 0 {
        return Err(format!("{}: i32 payload len {} not divisible by 4", path.display(), payload.len()));
    }
    Ok(payload
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

pub(super) fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter()
        .flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes())
        .collect()
}

pub(super) fn i32s_to_bytes(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

pub(super) fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

pub(super) fn u16s_to_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|&x| x.to_le_bytes()).collect()
}

pub(super) fn bytes_to_u16s(b: &[u8]) -> Vec<u16> {
    b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub(super) fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) fn bytes_to_i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub(super) struct DiffStats {
    pub(super) cos: f64,
    pub(super) max_abs: f32,
    pub(super) rel_l2: f64,
    pub(super) nans: usize,
}

pub(super) fn compare_f32_slices(got: &[f32], want: &[f32]) -> Result<DiffStats, String> {
    if got.len() != want.len() {
        return Err(format!("length mismatch: got {} != want {}", got.len(), want.len()));
    }
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nw = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut nans = 0usize;
    for (&g, &w) in got.iter().zip(want) {
        if !g.is_finite() {
            nans += 1;
            continue;
        }
        let d = (g - w).abs();
        max_abs = max_abs.max(d);
        let gf = f64::from(g);
        let wf = f64::from(w);
        dot += gf * wf;
        ng += gf * gf;
        nw += wf * wf;
        diff_sq += (gf - wf) * (gf - wf);
    }
    let cos = if ng > 0.0 && nw > 0.0 {
        dot / (ng * nw).sqrt()
    } else {
        0.0
    };
    let rel_l2 = if nw > 0.0 { (diff_sq / nw).sqrt() } else { diff_sq.sqrt() };
    Ok(DiffStats { cos, max_abs, rel_l2, nans })
}

pub(super) fn compare_bf16_vs_f32(got_u16: &[u16], want: &[f32]) -> Result<DiffStats, String> {
    let got: Vec<f32> = got_u16.iter().map(|&b| bf16_to_f32(b)).collect();
    compare_f32_slices(&got, want)
}

pub(super) fn upload(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
    bytes: &[u8],
) -> Result<(), String> {
    if bytes.len() as u64 != span.bytes() {
        return Err(format!("upload mismatch: {} != {}", bytes.len(), span.bytes()));
    }
    direct_load::upload(session, buf, bump.offset(span), bytes).map_err(|e| e.to_string())
}

pub(super) fn download(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
) -> Result<Vec<u8>, String> {
    session
        .download_range(buf, bump.offset(span), span.bytes())
        .map_err(|e| e.to_string())
}

pub(super) fn upload_spec_f32_vec(
    session: &mut DagSession,
    buf: ResidentBuffer,
    bump: &Bump,
    span: Span,
    store: &SafetensorsStore,
    spec: &TensorSpec,
) -> Result<(), String> {
    upload_f32_vector(
        session,
        buf,
        0,
        SpanSlice { offset: bump.offset(span), bytes: span.bytes() },
        store,
        spec,
    )
}

pub(super) fn run_one_dag(
    session: &mut DagSession,
    build: impl FnOnce(&g2cf_exec::runtime::dag::DagBinder<'_>) -> Result<Vec<Node>, String>,
) -> Result<(), String> {
    let dag = session
        .prepare(|b| build(b).map_err(|e| -> Box<dyn std::error::Error> { e.into() }))
        .map_err(|e| format!("prepare DAG: {e}"))?;
    let run_res = session.run_sequence(&[&dag]).map_err(|e| format!("run DAG: {e}"));
    let rel_res = session.release(dag).map_err(|e| format!("release DAG: {e}"));
    run_res?;
    rel_res
}

pub(super) fn time_dag_us(session: &mut DagSession, dag: &PreparedDag) -> Result<f64, String> {
    session.run_sequence(&[dag]).map_err(|e| e.to_string())?;
    let mut best = [f64::MAX; 2];
    for (idx, count) in [8usize, 40usize].into_iter().enumerate() {
        let seq: Vec<&PreparedDag> = vec![dag; count];
        for _ in 0..3 {
            let t0 = Instant::now();
            session
                .run_sequence_streamed(&seq)
                .map_err(|e| e.to_string())?;
            best[idx] = best[idx].min(t0.elapsed().as_secs_f64() * 1e6);
        }
    }
    Ok(((best[1] - best[0]) / 32.0).max(0.0))
}

pub(super) fn time_one_dag_us(
    session: &mut DagSession,
    build: impl FnOnce(&g2cf_exec::runtime::dag::DagBinder<'_>) -> Result<Vec<Node>, String>,
) -> Result<f64, String> {
    let dag = session
        .prepare(|b| build(b).map_err(|e| -> Box<dyn std::error::Error> { e.into() }))
        .map_err(|e| format!("prepare timed DAG: {e}"))?;
    let us = time_dag_us(session, &dag);
    let rel = session.release(dag).map_err(|e| format!("release timed DAG: {e}"));
    let us = us?;
    rel?;
    Ok(us)
}

pub(super) fn time_reused_dag_us(
    session: &mut DagSession,
    reuse: &[Span],
    build: impl FnOnce(&g2cf_exec::runtime::dag::DagBinder<'_>) -> Result<Vec<Node>, String>,
) -> Result<f64, String> {
    let dag = session
        .prepare_tiled_windows_reusing(reuse, |b| {
            let nodes = build(b).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
            b.with_tiled_reuse(nodes, reuse)
                .map_err(|e| -> Box<dyn std::error::Error> { format!("with_tiled_reuse: {e:?}").into() })
        })
        .map_err(|e| format!("prepare reused timed DAG: {e}"))?;
    let us = time_dag_us(session, &dag);
    let rel = session.release(dag).map_err(|e| format!("release reused timed DAG: {e}"));
    let us = us?;
    rel?;
    Ok(us)
}


pub(super) fn save_bit_records(path: &Path, recs: &[(String, Vec<u16>)]) -> Result<(), String> {
    let mut out = Vec::new();
    out.extend_from_slice(&(recs.len() as u32).to_le_bytes());
    for (k, v) in recs {
        out.extend_from_slice(&(k.len() as u32).to_le_bytes());
        out.extend_from_slice(k.as_bytes());
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for &u in v {
            out.extend_from_slice(&u.to_le_bytes());
        }
    }
    fs::write(path, out).map_err(|e| format!("write ref file {}: {e}", path.display()))
}

pub(super) fn load_bit_records(path: &Path) -> Result<HashMap<String, Vec<u16>>, String> {
    let raw = fs::read(path).map_err(|e| format!("read ref file {}: {e}", path.display()))?;
    let mut at = 0usize;
    let take_u32 = |at: &mut usize| -> Result<u32, String> {
        if *at + 4 > raw.len() {
            return Err("truncated ref file".into());
        }
        let v = u32::from_le_bytes([raw[*at], raw[*at + 1], raw[*at + 2], raw[*at + 3]]);
        *at += 4;
        Ok(v)
    };
    let n = take_u32(&mut at)? as usize;
    let mut map = HashMap::with_capacity(n);
    for _ in 0..n {
        let klen = take_u32(&mut at)? as usize;
        if at + klen > raw.len() {
            return Err("truncated ref key".into());
        }
        let key = std::str::from_utf8(&raw[at..at + klen])
            .map_err(|e| format!("bad utf8 key: {e}"))?
            .to_string();
        at += klen;
        let vlen = take_u32(&mut at)? as usize;
        if at + vlen * 2 > raw.len() {
            return Err("truncated ref payload".into());
        }
        let mut v = Vec::with_capacity(vlen);
        for _ in 0..vlen {
            v.push(u16::from_le_bytes([raw[at], raw[at + 1]]));
            at += 2;
        }
        map.insert(key, v);
    }
    Ok(map)
}

pub(super) fn time_single_seq_us(session: &mut DagSession, dags: &[&PreparedDag], warm: usize, iters: usize) -> Result<f64, String> {
    for _ in 0..warm {
        session.run_sequence_streamed(dags).map_err(|e| format!("warm run: {e}"))?;
    }
    let t0 = Instant::now();
    for _ in 0..iters {
        session.run_sequence_streamed(dags).map_err(|e| format!("timed run: {e}"))?;
    }
    Ok(t0.elapsed().as_secs_f64() * 1e6 / iters as f64)
}

pub(super) fn time_streamed_seq_delta_us(session: &mut DagSession, dags: &[&PreparedDag], short_n: usize, long_n: usize) -> Result<f64, String> {
    let mut seq_w = Vec::with_capacity(2 * dags.len());
    for _ in 0..2 {
        seq_w.extend_from_slice(dags);
    }
    session.run_sequence_streamed(&seq_w).map_err(|e| format!("stream warm: {e}"))?;
    let mut seq_s = Vec::with_capacity(short_n * dags.len());
    for _ in 0..short_n {
        seq_s.extend_from_slice(dags);
    }
    let t0 = Instant::now();
    session.run_sequence_streamed(&seq_s).map_err(|e| format!("stream short: {e}"))?;
    let dt_s = t0.elapsed().as_secs_f64() * 1e6;
    let mut seq_l = Vec::with_capacity(long_n * dags.len());
    for _ in 0..long_n {
        seq_l.extend_from_slice(dags);
    }
    let t1 = Instant::now();
    session.run_sequence_streamed(&seq_l).map_err(|e| format!("stream long: {e}"))?;
    let dt_l = t1.elapsed().as_secs_f64() * 1e6;
    Ok((dt_l - dt_s) / (long_n - short_n) as f64)
}

