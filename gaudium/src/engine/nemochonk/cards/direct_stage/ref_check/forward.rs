//! Sends one request to all stages and collects their replies.

use super::*;

pub(super) fn run_reset(socks: &mut [UnixStream], lane: usize) -> Result<(), String> {
    for s in socks.iter_mut() {
        w_u64(s, RC_OP_RESET)?;
        w_u64(s, lane as u64)?;
    }
    for (r, s) in socks.iter_mut().enumerate() {
        match r_u64(s)? {
            RC_OK => {}
            RC_ERR => return Err(format!("stage {r} reset failed: {}", r_str(s)?)),
            other => return Err(format!("stage {r} bad reset reply {other}")),
        }
    }
    Ok(())
}

/// One coordinated forward step across all N stages.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(super) fn run_forward(
    socks: &mut [UnixStream],
    rings_ref: &[Arc<ShmRingMapping>],
    seq: u64,
    lane: usize,
    start_pos: u64,
    rows: u32,
    tokens: &[i32],
    want_all_logits: bool,
    want_last_head: bool,
    dump_b: bool,
) -> Result<(Vec<i32>, Vec<f32>, Vec<u16>, BTreeMap<usize, Vec<u16>>, Vec<f64>), String> {
    for (rank, s) in socks.iter_mut().enumerate() {
        w_u64(s, RC_OP_FORWARD)?;
        w_u64(s, seq)?;
        w_u64(s, lane as u64)?;
        w_u64(s, start_pos)?;
        w_u64(s, u64::from(rows))?;
        w_u64(s, u64::from(want_all_logits))?;
        w_u64(s, u64::from(want_last_head))?;
        w_u64(s, u64::from(dump_b))?;
        if rank == 0 {
            w_i32_vec(s, tokens)?;
        } else {
            w_i32_vec(s, &[])?;
        }
    }
    let replies: Vec<Result<(f64, Vec<i32>, Vec<f32>, Vec<u16>, BTreeMap<usize, Vec<u16>>), String>> =
        crate::threads::scope(|sc| {
            let mut joins = Vec::with_capacity(socks.len());
            for (rank, sock) in socks.iter_mut().enumerate() {
                joins.push(sc.spawn(move || {
                    let res = (|| {
                        match r_u64(sock)? {
                            RC_OK => {
                                let us = r_f64(sock)?;
                                let toks = r_i32_vec(sock)?;
                                let logits = r_f32_vec(sock)?;
                                let h = r_u16_vec(sock)?;
                                let nb = r_u64(sock)? as usize;
                                let mut bmap = BTreeMap::new();
                                for _ in 0..nb {
                                    let bidx = r_u64(sock)? as usize;
                                    let vals = r_u16_vec(sock)?;
                                    bmap.insert(bidx, vals);
                                }
                                Ok((us, toks, logits, h, bmap))
                            }
                            RC_ERR => Err(format!(
                                "stage {rank} forward failed: {}",
                                r_str(sock).unwrap_or_default()
                            )),
                            other => Err(format!("stage {rank} unexpected forward reply {other}")),
                        }
                    })();
                    if res.is_err() {
                        for r in rings_ref {
                            r.abort();
                        }
                    }
                    res
                }));
            }
            joins
                .into_iter()
                .map(|j| crate::threads::wait(j).unwrap_or_else(|_| Err("forward wait panicked".into())))
                .collect()
        })?;

    let mut compute_us = Vec::with_capacity(replies.len());
    let mut out_toks = Vec::new();
    let mut out_logits = Vec::new();
    let mut out_h = Vec::new();
    let mut all_blocks = BTreeMap::new();
    let last_rank = replies.len() - 1;
    for (rank, rep) in replies.into_iter().enumerate() {
        let (us, toks, logits, h, bmap) = rep?;
        compute_us.push(us);
        all_blocks.extend(bmap);
        if rank == last_rank {
            out_toks = toks;
            out_logits = logits;
            out_h = h;
        }
    }
    Ok((out_toks, out_logits, out_h, all_blocks, compute_us))
}
