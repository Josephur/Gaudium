//! Built-in MTP priming while a prompt is read, alone and after a restored checkpoint.

use super::*;
use crate::engine::nemochonk::cards::direct_stage::{pending_row_range, unprimed_rows};

#[derive(Default)]
struct PrimeAudit {
    first_draft_prime_lens: Vec<usize>,
    peak_pending_h_rows: usize,
    online_primed_total: usize,
    draft_primed_total: usize,
    /// Slots primed right after a restore, before the prompt was read on.
    gap_primed: Vec<usize>,
    /// Slots before the restored position that were primed again although they were right.
    primed_again: usize,
}

struct OnlineMtpStage {
    rank: usize,
    world_size: usize,
    vocab: usize,
    row_bytes: usize,
    rx_buf: Arc<Mutex<Vec<u8>>>,
    tx_buf: Arc<Mutex<Vec<u8>>>,
    lane_tokens: Vec<Vec<i32>>,
    /// Simulated MTP KV slots on rank `N - 1`: `pos -> (shifted_token, hidden_digest_of_pos)`.
    mtp_kv: Vec<BTreeMap<u64, (i32, u64)>>,
    pending_base: Vec<u64>,
    pending_h: Vec<Vec<u64>>,
    /// `pos -> (tokens, first position of the kept hidden rows, those rows)`.
    checkpoints: Vec<BTreeMap<u64, (Vec<i32>, u64, Vec<u64>)>>,
    restored_pos: Vec<u64>,
    saw_draft_on_turn: Vec<bool>,
    audit: Arc<Mutex<PrimeAudit>>,
}

impl OnlineMtpStage {
    fn hidden_digest(history: &[i32]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for (i, &t) in history.iter().enumerate() {
            h ^= (t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(i as u64);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h
    }

    fn next_tok(&self, history: &[i32]) -> i32 {
        let h = Self::hidden_digest(history);
        ((h as usize) % (self.vocab - 2) + 2) as i32
    }

    fn prime_slot(&mut self, lane: usize, pos: u64, slot: (i32, u64)) {
        if self.mtp_kv[lane].insert(pos, slot) == Some(slot) && pos < self.restored_pos[lane] {
            self.audit.lock().unwrap().primed_again += 1;
        }
    }

    fn record_pending(&mut self, lane: usize, h_start_pos: u64, rows: &[u64]) {
        if h_start_pos >= self.pending_base[lane] {
            let keep = (h_start_pos - self.pending_base[lane]) as usize;
            if keep <= self.pending_h[lane].len() {
                self.pending_h[lane].truncate(keep);
            } else {
                self.pending_base[lane] = h_start_pos;
                self.pending_h[lane].clear();
            }
        } else {
            self.pending_base[lane] = h_start_pos;
            self.pending_h[lane].clear();
        }
        self.pending_h[lane].extend_from_slice(rows);
        let mut a = self.audit.lock().unwrap();
        a.peak_pending_h_rows = a.peak_pending_h_rows.max(self.pending_h[lane].len());
    }
}

impl CardStageBackend for OnlineMtpStage {
    fn hbm_used_bytes(&self) -> u64 {
        1 << 30
    }
    fn rx_span(&self, rows: u32) -> Result<CardSpan, String> {
        CardSpan::checked_hbm(
            HBM_BASE + HBM_GUARD_BYTES + 4096,
            0,
            0,
            u64::from(rows.max(1)) * self.row_bytes as u64,
        )
    }
    fn tx_span(&self, rows: u32) -> Result<CardSpan, String> {
        CardSpan::checked_hbm(
            HBM_BASE + HBM_GUARD_BYTES + (64 << 20),
            1,
            0,
            u64::from(rows.max(1)) * self.row_bytes as u64,
        )
    }
    fn exec_step(
        &mut self,
        input_tokens: &[i32],
        slices: &[LaneStepSlice],
        _snap: bool,
    ) -> Result<Vec<i32>, String> {
        let is_first = self.rank == 0;
        let is_last = self.rank + 1 == self.world_size;
        let mut out = Vec::new();
        let mut cursor = 0usize;
        for s in slices {
            let rows = s.row_count as usize;
            let mut hs = Vec::with_capacity(rows);
            for r in 0..rows {
                let off = (cursor + r) * self.row_bytes;
                let tok = if is_first {
                    input_tokens[cursor + r]
                } else {
                    let rx = self.rx_buf.lock().unwrap();
                    i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
                };
                if !is_last {
                    let mut tx = self.tx_buf.lock().unwrap();
                    tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
                }
                let pos = (s.start_pos + r as u64) as usize;
                self.lane_tokens[s.lane].truncate(pos);
                self.lane_tokens[s.lane].push(tok);
                hs.push(Self::hidden_digest(&self.lane_tokens[s.lane]));
                if is_last {
                    out.push(self.next_tok(&self.lane_tokens[s.lane]));
                }
            }
            if is_last {
                self.record_pending(s.lane, s.start_pos, &hs);
            }
            cursor += rows;
        }
        Ok(out)
    }

    fn exec_tile(&mut self, input_tokens: &[i32], tile: TileArgs) -> Result<Option<i32>, String> {
        let is_first = self.rank == 0;
        let is_last = self.rank + 1 == self.world_size;
        let rows = tile.active_rows as usize;
        // Exact mirror of `DirectStageBackend::exec_tile_with_breaks` zero-wire-change split!
        let (trunk_tokens, mtp_prime_tokens): (&[i32], &[i32]) = if !is_first && is_last {
            if input_tokens.len() > rows {
                return Err(format!(
                    "last-stage mtp_prime_tokens len {} > active_rows {rows}",
                    input_tokens.len()
                ));
            }
            (&[], input_tokens)
        } else if is_first && is_last {
            if input_tokens.len() == rows + 1 {
                (&input_tokens[..rows], &input_tokens[1..rows + 1])
            } else {
                (input_tokens, &[])
            }
        } else {
            (input_tokens, &[])
        };

        let mut hs = Vec::with_capacity(rows);
        for r in 0..rows {
            let off = r * self.row_bytes;
            let tok = if is_first {
                trunk_tokens[r]
            } else {
                let rx = self.rx_buf.lock().unwrap();
                i32::from_le_bytes(rx[off..off + 4].try_into().unwrap())
            };
            if !is_last {
                let mut tx = self.tx_buf.lock().unwrap();
                tx[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
            let pos = (tile.start_pos + r as u64) as usize;
            self.lane_tokens[tile.lane].truncate(pos);
            self.lane_tokens[tile.lane].push(tok);
            hs.push(Self::hidden_digest(&self.lane_tokens[tile.lane]));
        }

        if is_last {
            // Online HBM prime directly from `hs[0..n_prime]`, retaining only trailing rows!
            let n_prime = mtp_prime_tokens.len();
            for (i, &ptok) in mtp_prime_tokens.iter().enumerate() {
                let mpos = tile.start_pos + i as u64;
                self.prime_slot(tile.lane, mpos, (ptok, hs[i]));
            }
            if n_prime > 0 {
                self.audit.lock().unwrap().online_primed_total += n_prime;
            }
            // (the last row always stays, like in `unprimed_tail`)
            let first = n_prime.min(rows - 1);
            self.record_pending(tile.lane, tile.start_pos + first as u64, &hs[first..]);
            Ok(Some(self.next_tok(&self.lane_tokens[tile.lane])))
        } else {
            Ok(None)
        }
    }

    fn mtp_draft(
        &mut self,
        lane: usize,
        prime_tokens: &[i32],
        anchor_pos: u64,
        anchor_token: i32,
        depth: usize,
        _eos: &[i32],
        _sample: Option<DraftSampleSpec>,
    ) -> Result<Vec<i32>, String> {
        if depth == 0 {
            // Exact mirror of `DirectStageBackend::prime_mtp_before`.
            let n = prime_tokens.len();
            let range = pending_row_range(self.pending_base[lane], self.pending_h[lane].len(), anchor_pos, n)
                .ok_or_else(|| format!("no hidden rows for the {n} slots before {anchor_pos}"))?;
            for (i, (&tok, r)) in prime_tokens.iter().zip(range).enumerate() {
                let h = self.pending_h[lane][r];
                self.prime_slot(lane, anchor_pos - (n - i) as u64, (tok, h));
            }
            self.audit.lock().unwrap().gap_primed.push(n);
            return Ok(Vec::new());
        }
        if !self.saw_draft_on_turn[lane] {
            self.saw_draft_on_turn[lane] = true;
            self.audit
                .lock()
                .unwrap()
                .first_draft_prime_lens
                .push(prime_tokens.len());
        }
        self.audit.lock().unwrap().draft_primed_total += prime_tokens.len();

        let base = self.pending_base[lane];
        let anchor_h_pos = anchor_pos - 1;
        if anchor_h_pos < base {
            return Err(format!("anchor_h_pos {anchor_h_pos} < base {base}"));
        }
        let anchor_idx = (anchor_h_pos - base) as usize;
        if anchor_idx >= self.pending_h[lane].len() {
            return Err(format!(
                "missing h for pos {anchor_h_pos}: base={base} avail={}",
                self.pending_h[lane].len()
            ));
        }
        if prime_tokens.len() > anchor_idx {
            return Err(format!(
                "prime_tokens len {} > anchor_idx {anchor_idx}",
                prime_tokens.len()
            ));
        }
        let prime_start = anchor_idx - prime_tokens.len();
        let prime_base = base + prime_start as u64;
        for (i, &ptok) in prime_tokens.iter().enumerate() {
            self.prime_slot(lane, prime_base + i as u64, (ptok, self.pending_h[lane][prime_start + i]));
        }
        // Bit-exact MTP KV invariant check: EVERY slot `0..anchor_pos - 1` must match
        // `(lane_tokens[p + 1], hidden_digest(lane_tokens[..=p]))`!
        for p in 0..(anchor_pos - 1) {
            let expected_tok = self.lane_tokens[lane][p as usize + 1];
            let expected_h = Self::hidden_digest(&self.lane_tokens[lane][..=p as usize]);
            let got = self.mtp_kv[lane].get(&p).copied();
            if got != Some((expected_tok, expected_h)) {
                return Err(format!(
                    "MTP KV mismatch at slot {p} (anchor_pos={anchor_pos}): got {got:?}, expected Some(({expected_tok}, {expected_h:#x}))"
                ));
            }
        }
        // Commit depth-0 `(anchor_token, h_{anchor_pos - 1})`.
        self.mtp_kv[lane].insert(anchor_h_pos, (anchor_token, self.pending_h[lane][anchor_idx]));

        // Propose 3 drafts matching depth 0 and 1, deliberately missing depth 2 to exercise
        // partial-accept rollbacks alongside online prefill priming!
        let mut sim = self.lane_tokens[lane][..anchor_pos as usize].to_vec();
        sim.push(anchor_token);
        let mut drafts = Vec::with_capacity(depth);
        for d in 0..depth {
            let true_next = self.next_tok(&sim);
            let pred = if d < 2 {
                true_next
            } else {
                ((true_next + 1) % (self.vocab as i32 - 2)) + 2
            };
            drafts.push(pred);
            sim.push(pred);
        }
        let drop_rows = (anchor_pos - base) as usize;
        let drain_n = drop_rows.min(self.pending_h[lane].len());
        self.pending_h[lane].drain(..drain_n);
        self.pending_base[lane] = anchor_pos;
        Ok(drafts)
    }

    fn reset_lane(&mut self, lane: usize) -> Result<(), String> {
        self.lane_tokens[lane].clear();
        self.mtp_kv[lane].clear();
        self.pending_base[lane] = 0;
        self.pending_h[lane].clear();
        self.checkpoints[lane].clear();
        self.restored_pos[lane] = 0;
        self.saw_draft_on_turn[lane] = false;
        Ok(())
    }
    fn rollback_lane(&mut self, lane: usize, accepted_pos: u64) -> Result<(), String> {
        self.lane_tokens[lane].truncate(accepted_pos as usize);
        if accepted_pos >= self.pending_base[lane] {
            let keep = (accepted_pos - self.pending_base[lane]) as usize;
            self.pending_h[lane].truncate(keep);
        } else {
            self.pending_base[lane] = accepted_pos;
            self.pending_h[lane].clear();
        }
        Ok(())
    }
    fn save_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        if self.lane_tokens[lane].len() as u64 != pos {
            return Err(format!(
                "save_lane_checkpoint mismatch: {} != {pos}",
                self.lane_tokens[lane].len()
            ));
        }
        let kept = (self.lane_tokens[lane].clone(), self.pending_base[lane], self.pending_h[lane].clone());
        self.checkpoints[lane].insert(pos, kept);
        prune_checkpoint_keys(&mut self.checkpoints[lane], MAX_LANE_READ_CHECKPOINTS);
        Ok(())
    }
    fn restore_lane_checkpoint(&mut self, lane: usize, pos: u64) -> Result<(), String> {
        let (tokens, h_base, h) = self.checkpoints[lane]
            .get(&pos)
            .cloned()
            .ok_or_else(|| format!("missing checkpoint at {pos}"))?;
        self.checkpoints[lane].retain(|&k, _| k <= pos);
        self.lane_tokens[lane] = tokens;
        self.pending_base[lane] = h_base;
        self.pending_h[lane] = h;
        self.restored_pos[lane] = pos;
        self.saw_draft_on_turn[lane] = false;
        Ok(())
    }
    fn drain_and_close(&mut self) -> Result<(), String> {
        Ok(())
    }
}

fn make_cluster(pci_list: &str, tile_rows: u32, audit: Arc<Mutex<PrimeAudit>>) -> CardCluster {
    let pcis = crate::engine::nemochonk::cards::pci::parse_pci_list(pci_list).unwrap();
    let n = pcis.len();
    let row_bytes = 16usize;
    let max_slot = (tile_rows as usize).max(16) * row_bytes;
    let (rings, per_rank) = build_chain_rings(n, 4, max_slot).unwrap();
    let mut launched = Vec::with_capacity(n);
    for (rank, (pci, (tx_map, rx_map))) in pcis.into_iter().zip(per_rank).enumerate() {
        let (parent_sock, mut child_sock) = UnixStream::pair().unwrap();
        let spec = WorkerOpenSpec {
            rank,
            world_size: n,
            pci,
            accel_index: rank as u32,
            module_id: Some(rank as u8),
            block_start: rank * 2,
            block_end: (rank + 1) * 2,
            has_embedding: rank == 0,
            has_vision: false,
            has_final_head: rank + 1 == n,
            has_drafter: rank + 1 == n,
            max_ctx: 4096,
            lanes: 1,
            max_step_rows: 8,
            tile_rows,
            border_token_bytes: row_bytes as u64,
            planned_hbm_bytes: 16 << 30,
            transport_kind: if n == 1 {
                TransportKind::SingleCard
            } else {
                TransportKind::HostMemory
            },
            allow_network_firmware: false,
            ring_slots: 4,
            max_slot_bytes: max_slot,
            kv_format_tag: 0,
            indexer_format_tag: 0,
            vision_max_patches: 0,
            model_dir: PathBuf::from("/model"),
            kernels_dir: PathBuf::from("/kernels"),
        };
        let audit_c = Arc::clone(&audit);
        let handle = std::thread::spawn(move || {
            let open = read_open_spec(&mut child_sock).map_err(|e| e.to_string())?;
            let rx_buf = Arc::new(Mutex::new(vec![0u8; max_slot]));
            let tx_buf = Arc::new(Mutex::new(vec![0u8; max_slot]));
            let io = SimIo { rx_buf: Arc::clone(&rx_buf), tx_buf: Arc::clone(&tx_buf) };
            let backend = OnlineMtpStage {
                rank,
                world_size: n,
                vocab: 64,
                row_bytes,
                rx_buf,
                tx_buf,
                lane_tokens: vec![Vec::new()],
                mtp_kv: vec![BTreeMap::new()],
                pending_base: vec![0],
                pending_h: vec![Vec::new()],
                checkpoints: vec![BTreeMap::new()],
                restored_pos: vec![0],
                saw_draft_on_turn: vec![false],
                audit: audit_c,
            };
            let tag = open.live_tag("online-mtp");
            if n == 1 {
                serve_card_worker(&mut child_sock, &open, &tag, backend, SingleCardTransport::new())
            } else {
                let t = HostMemoryTransport::new(
                    CardRank(rank),
                    n,
                    Duration::from_secs(5),
                    io,
                    tx_map,
                    rx_map,
                );
                serve_card_worker(&mut child_sock, &open, &tag, backend, t)
            }
        });
        launched.push((spec, parent_sock, WorkerHandle::Thread(Some(handle))));
    }
    CardCluster::start_with(launched, rings, Teardown::default(), Duration::from_secs(5)).unwrap()
}

fn run_one(
    cluster: &mut CardCluster,
    prefix: &mut PrefixTracker,
    cfg: SchedulerConfig,
    prompt: Vec<i32>,
    max_new: u64,
    non_spec: bool,
) -> GenReport {
    let out = Arc::new(Mutex::new(None::<GenReport>));
    let oc = Arc::clone(&out);
    let job = LaneJob {
        id: 1,
        prompt,
        params: GenParams {
            max_new,
            stop_on_eos: false,
            non_speculative: non_spec,
            ..GenParams::default()
        },
        images: None,
        audio: None,
        cancel: Arc::new(AtomicBool::new(false)),
        out: Box::new(move |ev| {
            if let LaneOut::Done(d) = ev {
                *oc.lock().unwrap() = Some(d.report.unwrap());
            }
        }),
    };
    serve_single_with_prefix(cluster, &mut NullDrafter, cfg, job, prefix).unwrap();
    let rep = out.lock().unwrap().take().unwrap();
    rep
}

/// End-to-end 4-stage (Flash topology) and 1-stage (Nano topology) differential verification
/// of online HBM prefill MTP priming:
/// - Verifies 0 token differences vs K=0 across multi-tile unaligned (`L=100`), exact-tile
///   (`L=64`), 1-token-tail (`L=33`), 1-token (`L=1`), multi-turn prefix reuse (`Turn 1 ->
///   Turn 2` with stripped think AND `Turn 1 K=0 -> Turn 2 MTP-3`), and speculative rollbacks.
/// - Verifies on 4-stage Flash that the VERY FIRST `MtpDraft` receives `prime_tokens.len() == 0`
///   (eliminating the 3.3–8.2 s linear-in-prompt-length decode stall!), that EVERY MTP KV slot
///   `0..anchor_pos-1` holds the exact shifted `(tok[p+1], hidden_hash[p])` pair, and that
///   `pending_mtp_h` stays O(1) (`<= 4` rows peak instead of `O(prompt_len)`).
/// - Verifies on 1-stage Nano (`L=70`, `tile_rows=16`) that non-last tiles (`0..64`) prime
///   online and `MtpDraft` primes ONLY the `5`-token last-tile tail (not `69` tokens!).
#[test]
fn online_prefill_mtp_priming_matches_k0_with_zero_decode_prime_stall() {
    // 1. 4-stage Flash topology across unaligned multi-tile (100), exact multiple (64),
    //    1-token tail (33), and single-token prompt (1) — every prompt must match K=0
    //    token-for-token with ZERO prime tokens on the first `MtpDraft` and O(1) `pending_h`!
    let pci4 = "61:00.0,62:00.0,63:00.0,64:00.0";
    for &plen in &[100usize, 64, 33, 1] {
        let prompt: Vec<i32> = (0..plen).map(|i| ((i * 7 + 3) % 60 + 2) as i32).collect();
        let audit_mtp = Arc::new(Mutex::new(PrimeAudit::default()));
        let mut c_mtp = make_cluster(pci4, 16, Arc::clone(&audit_mtp));
        let mut p_mtp = PrefixTracker::new(1, 16);
        let mut cfg_mtp = SchedulerConfig::for_cluster(1, 4096, 16, 4)
            .with_builtin_mtp(3, 4)
            .with_adaptive_depth(false);
        cfg_mtp.vocab_size = 64;
        let rep_mtp = run_one(&mut c_mtp, &mut p_mtp, cfg_mtp, prompt.clone(), 14, false);
        c_mtp.close_all().unwrap();

        let mut c_k0 = make_cluster(pci4, 16, Arc::new(Mutex::new(PrimeAudit::default())));
        let mut p_k0 = PrefixTracker::new(1, 16);
        let mut cfg_k0 = SchedulerConfig::for_cluster(1, 4096, 16, 4);
        cfg_k0.vocab_size = 64;
        let rep_k0 = run_one(&mut c_k0, &mut p_k0, cfg_k0, prompt, 14, true);
        c_k0.close_all().unwrap();

        assert_eq!(
            rep_mtp.generated_tokens, rep_k0.generated_tokens,
            "4-stage online-primed MTP-3 must match K=0 token-for-token at plen={plen}"
        );
        assert!(rep_mtp.drafted > 0 && rep_mtp.draft_accepted > 0);
        let a = audit_mtp.lock().unwrap();
        assert_eq!(
            a.first_draft_prime_lens,
            vec![0],
            "4-stage first MtpDraft must receive 0 prime_tokens at plen={plen} (got {:?})",
            a.first_draft_prime_lens
        );
        assert_eq!(
            a.online_primed_total,
            plen.saturating_sub(1),
            "4-stage prefill must prime exactly plen-1 rows online"
        );
        assert!(
            a.peak_pending_h_rows <= 4,
            "pending_mtp_h must stay O(1) (<= 4 rows), got peak={} at plen={plen}",
            a.peak_pending_h_rows
        );
    }

    // 2a. 4-stage multi-turn prefix reuse: Turn 1 MTP-3 -> Turn 2 MTP-3 (strict audit of
    //     EVERY slot `0..L2 - 1` including boundary slot `L1 - 1`, zero prime tokens on both turns!).
    let audit_reuse_mtp = Arc::new(Mutex::new(PrimeAudit::default()));
    let mut c_reuse_mtp = make_cluster(pci4, 16, Arc::clone(&audit_reuse_mtp));
    let mut p_reuse_mtp = PrefixTracker::new(1, 16);
    let mut cfg_reuse = SchedulerConfig::for_cluster(1, 4096, 16, 4)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    cfg_reuse.vocab_size = 64;
    let p1: Vec<i32> = (0..50).map(|i| ((i * 5 + 4) % 60 + 2) as i32).collect();
    let r1_mtp = run_one(&mut c_reuse_mtp, &mut p_reuse_mtp, cfg_reuse, p1.clone(), 6, false);
    let mut p2 = p1.clone();
    p2.push(r1_mtp.generated_tokens[0]);
    p2.extend((0..45).map(|i| ((i * 11 + 9) % 60 + 2) as i32));
    let r2_mtp = run_one(&mut c_reuse_mtp, &mut p_reuse_mtp, cfg_reuse, p2.clone(), 12, false);
    c_reuse_mtp.close_all().unwrap();
    assert_eq!(r2_mtp.reused_tokens, 50);

    let mut c_fresh = make_cluster(pci4, 16, Arc::new(Mutex::new(PrimeAudit::default())));
    let mut p_fresh = PrefixTracker::new(1, 16);
    let mut cfg_fresh = SchedulerConfig::for_cluster(1, 4096, 16, 4);
    cfg_fresh.vocab_size = 64;
    let r_fresh = run_one(&mut c_fresh, &mut p_fresh, cfg_fresh, p2.clone(), 12, true);
    c_fresh.close_all().unwrap();
    assert_eq!(
        r2_mtp.generated_tokens, r_fresh.generated_tokens,
        "4-stage prefix-reused MTP-3 -> MTP-3 must match fresh K=0 token-for-token"
    );
    {
        let a = audit_reuse_mtp.lock().unwrap();
        assert_eq!(
            a.first_draft_prime_lens,
            vec![0, 0],
            "Both Turn 1 and Turn 2 first MtpDraft calls must have 0 prime_tokens"
        );
        assert!(a.peak_pending_h_rows <= 4, "MTP-3 multi-turn pending_mtp_h must stay O(1)");
    }

    // 2b. 4-stage multi-turn prefix reuse: Turn 1 K=0 (online-primes `0..49` during prefill!)
    //     -> Turn 2 MTP-3 (reuses `50`, online-primes `50..95`, zero decode prime stall!).
    let audit_reuse = Arc::new(Mutex::new(PrimeAudit::default()));
    let mut c_reuse = make_cluster(pci4, 16, Arc::clone(&audit_reuse));
    let mut p_reuse = PrefixTracker::new(1, 16);
    let _r1 = run_one(&mut c_reuse, &mut p_reuse, cfg_reuse, p1, 6, true);
    // Reset peak after Turn 1's 6 K=0 decode steps (which accumulate 1+6 rows without drafting)
    // so we verify Turn 2's prefill + MTP-3 decode keeps `pending_mtp_h` strictly O(1).
    audit_reuse.lock().unwrap().peak_pending_h_rows = 0;
    let r2 = run_one(&mut c_reuse, &mut p_reuse, cfg_reuse, p2, 12, false);
    c_reuse.close_all().unwrap();
    assert_eq!(r2.reused_tokens, 50);
    assert_eq!(
        r2.generated_tokens, r_fresh.generated_tokens,
        "4-stage prefix-reused MTP-3 after Turn 1 K=0 must match fresh K=0 token-for-token"
    );
    {
        let a = audit_reuse.lock().unwrap();
        assert_eq!(a.first_draft_prime_lens, vec![0], "Turn 2 first MtpDraft must have 0 prime_tokens");
        assert_eq!(a.gap_primed, vec![1], "K=0 never drafted slot 49, so the restore must prime it");
        assert!(
            a.peak_pending_h_rows <= 4,
            "Turn 2 pending_mtp_h must stay O(1), got {}",
            a.peak_pending_h_rows
        );
    }

    // 3. 1-stage Nano topology (`L=70`, `tile_rows=16`): non-last tiles `0..64` prime online,
    //    so first `MtpDraft` primes ONLY the `5`-token last-tile tail (not `69`!) and matches K=0.
    let pci1 = "65:00.0";
    let prompt_1c: Vec<i32> = (0..70).map(|i| ((i * 13 + 5) % 60 + 2) as i32).collect();
    let audit_1c = Arc::new(Mutex::new(PrimeAudit::default()));
    let mut c1_mtp = make_cluster(pci1, 16, Arc::clone(&audit_1c));
    let mut p1_mtp = PrefixTracker::new(1, 16);
    let mut cfg1_mtp = SchedulerConfig::for_cluster(1, 4096, 16, 1)
        .with_builtin_mtp(3, 0)
        .with_adaptive_depth(false);
    cfg1_mtp.vocab_size = 64;
    let r1_mtp = run_one(&mut c1_mtp, &mut p1_mtp, cfg1_mtp, prompt_1c.clone(), 12, false);
    c1_mtp.close_all().unwrap();

    let mut c1_k0 = make_cluster(pci1, 16, Arc::new(Mutex::new(PrimeAudit::default())));
    let mut p1_k0 = PrefixTracker::new(1, 16);
    let mut cfg1_k0 = SchedulerConfig::for_cluster(1, 4096, 16, 1);
    cfg1_k0.vocab_size = 64;
    let r1_k0 = run_one(&mut c1_k0, &mut p1_k0, cfg1_k0, prompt_1c, 12, true);
    c1_k0.close_all().unwrap();

    assert_eq!(r1_mtp.generated_tokens, r1_k0.generated_tokens);
    let a1 = audit_1c.lock().unwrap();
    assert_eq!(a1.online_primed_total, 64, "1-stage must prime all 4 full tiles (64 rows) online");
    assert_eq!(
        a1.first_draft_prime_lens,
        vec![5],
        "1-stage first MtpDraft must prime ONLY the 5-token last-tile tail (not 69)"
    );
}

/// The chunk of a prompt before its last tokens, shared by the requests of one lane.
fn numbers(n: usize, mul: usize, add: usize) -> Vec<i32> {
    (0..n).map(|i| ((i * mul + add) % 60 + 2) as i32).collect()
}

/// Restored READ checkpoints and online MTP priming together, on 4 stages and on 1. The mock checks
/// at every draft that each MTP slot before the anchor holds its own token and hidden row.
#[test]
fn restored_checkpoints_prime_only_the_mtp_slots_they_lack_and_match_k0() {
    for (pcis, n) in [("61:00.0,62:00.0,63:00.0,64:00.0", 4usize), ("65:00.0", 1)] {
        let mut cfg = SchedulerConfig::for_cluster(1, 4096, 64, n).with_builtin_mtp(3, 0).with_adaptive_depth(false);
        cfg.vocab_size = 64;
        let fresh_k0 = |prompt: &[i32]| {
            let mut c = make_cluster(pcis, 64, Arc::default());
            let mut k0 = SchedulerConfig::for_cluster(1, 4096, 64, n);
            k0.vocab_size = 64;
            let rep = run_one(&mut c, &mut PrefixTracker::new(1, 64), k0, prompt.to_vec(), 12, true);
            c.close_all().unwrap();
            rep.generated_tokens
        };
        // 100 = 64 + 36, so its pre-end checkpoint is at 99.
        let prompt = numbers(100, 7, 3);
        let plain = fresh_k0(&prompt);

        // (a) MTP-3, K=0, MTP-3 of one prompt: the repeats start at 99 and prime no slot again.
        let audit = Arc::new(Mutex::new(PrimeAudit::default()));
        let mut c = make_cluster(pcis, 64, Arc::clone(&audit));
        let mut p = PrefixTracker::new(1, 64);
        let mut primed = Vec::new();
        for (turn, non_spec) in [false, true, false].into_iter().enumerate() {
            let rep = run_one(&mut c, &mut p, cfg, prompt.clone(), 12, non_spec);
            assert_eq!(rep.reused_tokens, if turn == 0 { 0 } else { 99 }, "{n} stages, turn {turn}");
            assert_eq!(rep.generated_tokens, plain, "{n} stages, turn {turn}");
            assert_eq!(rep.drafted > 0, !non_spec);
            primed.push(audit.lock().unwrap().online_primed_total);
        }
        {
            let a = audit.lock().unwrap();
            assert_eq!(primed, vec![99; 3], "{n} stages: only the first request primes");
            assert_eq!(a.first_draft_prime_lens, vec![0, 0]);
            assert_eq!((a.gap_primed.len(), a.primed_again), (0, 0), "{n} stages");
        }
        c.close_all().unwrap();

        // (b) K=0 first. It never drafts slot 99, so no later request may take it as primed.
        let audit = Arc::new(Mutex::new(PrimeAudit::default()));
        let mut c = make_cluster(pcis, 64, Arc::clone(&audit));
        let mut p = PrefixTracker::new(1, 64);
        assert_eq!(run_one(&mut c, &mut p, cfg, prompt.clone(), 12, true).generated_tokens, plain);
        let mut on = prompt.clone();
        on.extend(numbers(50, 11, 9));
        let mut branch = prompt.clone();
        branch.extend(numbers(50, 13, 30));
        assert_ne!(on[100], branch[100]);
        // The prompt again (from 99), gone on with (from its end, 100), and gone on with another
        // token there: slot 99 then holds the token of the request before.
        for (what, next, reused, gap) in [
            ("again", &prompt, 99, 0),
            ("on", &on, 100, 1),
            ("branch", &branch, 100, 1),
            ("branch again", &branch, 149, 0),
        ] {
            let before = audit.lock().unwrap().gap_primed.iter().sum::<usize>();
            let rep = run_one(&mut c, &mut p, cfg, next.clone(), 12, false);
            assert_eq!(rep.reused_tokens, reused, "{n} stages, {what}");
            assert_eq!(rep.generated_tokens, fresh_k0(next), "{n} stages, {what}");
            assert!(rep.drafted > 0 && rep.draft_accepted > 0);
            let a = audit.lock().unwrap();
            assert_eq!(a.gap_primed.iter().sum::<usize>() - before, gap, "{n} stages, {what}");
            assert_eq!(a.primed_again, 0, "{n} stages, {what}");
        }
        c.close_all().unwrap();

        // K=0 straight before an extension by MTP-3: nothing but the checkpoint knows of the gap.
        let audit = Arc::new(Mutex::new(PrimeAudit::default()));
        let mut c = make_cluster(pcis, 64, Arc::clone(&audit));
        let mut p = PrefixTracker::new(1, 64);
        for (next, non_spec) in [(&prompt, true), (&on, false)] {
            let rep = run_one(&mut c, &mut p, cfg, next.clone(), 12, non_spec);
            assert_eq!(rep.generated_tokens, fresh_k0(next), "{n} stages");
        }
        // One card primes no row of a last tile while it reads it.
        assert_eq!(audit.lock().unwrap().gap_primed, vec![1], "{n} stages");
        c.close_all().unwrap();
    }
}

#[test]
fn a_checkpoint_counts_only_the_mtp_slots_its_requests_wrote() {
    let mut p = PrefixTracker::new(1, 16);
    let prompt = numbers(10, 7, 3);
    p.save_lane(0, Some(prompt[..6].to_vec()));
    p.save_lane(0, Some(prompt[..9].to_vec()));
    let reads = |p: &PrefixTracker, to: &[i32]| (p.mtp_primed(0, 6, to), p.mtp_primed(0, 9, to));
    assert_eq!(reads(&p, &prompt), (0, 0), "nothing is primed until a request says so");
    // K=0 over 9 rows: slots 0..8.
    p.note_mtp_slots(0, 8, &prompt);
    assert_eq!(reads(&p, &prompt), (6, 8));
    // A draft at the prompt's end wrote slot 8 with the token at 9.
    p.note_mtp_slots(0, 9, &prompt);
    assert_eq!(reads(&p, &prompt), (6, 9));
    let mut other = prompt.clone();
    other[9] += 1;
    assert_eq!(reads(&p, &other), (6, 8), "slot 8 holds the token of another reply");
    assert_eq!(p.mtp_primed(0, 9, &prompt[..9]), 8);
    assert_eq!((p.mtp_primed(0, 7, &prompt), p.mtp_primed(3, 6, &prompt)), (0, 0));

    let cfg = SchedulerConfig::for_cluster(1, 4096, 16, 4).with_builtin_mtp(3, 0);
    assert_eq!(mtp_gap_after_restore(&cfg, &p, 0, 9, &other), vec![other[9]]);
    assert!(mtp_gap_after_restore(&cfg, &p, 0, 9, &prompt).is_empty());
    assert!(mtp_gap_after_restore(&cfg, &p, 0, 0, &prompt).is_empty());
    p.note_mtp_slots(0, 5, &prompt);
    assert_eq!(mtp_gap_after_restore(&cfg, &p, 0, 9, &prompt), prompt[6..=9].to_vec());
    let k0 = SchedulerConfig::for_cluster(1, 4096, 16, 4);
    assert!(mtp_gap_after_restore(&k0, &p, 0, 9, &prompt).is_empty());
}

#[test]
fn hidden_rows_of_a_gap_are_found_or_refused() {
    assert_eq!(unprimed_rows(16, 16), Ok((15, 1)));
    assert_eq!(unprimed_rows(16, 15), Ok((15, 1)));
    assert_eq!(unprimed_rows(16, 0), Ok((0, 16)));
    assert!(unprimed_rows(0, 0).is_err() && unprimed_rows(4, 5).is_err());
    assert_eq!(pending_row_range(90, 10, 100, 1), Some(9..10));
    assert_eq!(pending_row_range(90, 10, 100, 10), Some(0..10));
    assert_eq!(pending_row_range(90, 12, 100, 3), Some(7..10));
    assert_eq!(pending_row_range(90, 10, 100, 11), None);
    assert_eq!(pending_row_range(90, 9, 100, 1), None);
    assert_eq!(pending_row_range(101, 5, 100, 0), None);
}
