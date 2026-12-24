//! The device table and its gather recipes are shared by prefill, decode and lanes.
//! Resolve their capacity after compiling the model so the actual workspace is reserved.
use super::*;
use crate::engine::qwen4_ple_cache::{Batch, HotCache, Stats, FIXED, ROW, SLOT_META};
use crate::hostmem::HostMemory;

#[derive(Default)]
pub(super) struct Tier {
    hbm: u64,
    ram: u64,
    flat_ram: bool,
    max_rows: u64,
    heads: u64,
    table: u64,
    indices: u64,
    host: u64,
    recipes: BTreeMap<u64, CompiledRecipe>,
    hot: Option<HotCache>,
    stats: Stats,
}

fn aligned(n: u64) -> u64 {
    n.div_ceil(IO_ALIGN as u64) * IO_ALIGN as u64
}

impl Tier {
    fn buffers(&self) -> u64 {
        if self.hbm == 0 {
            return 0;
        }
        self.hbm * ROW as u64
            + aligned(self.max_rows * self.heads * 4)
            + aligned(self.max_rows * self.heads * ROW as u64)
    }

    fn host_charge(&self, table: &Qwen4Ple) -> u64 {
        if self.flat_ram {
            return table.resident_bytes().unwrap_or(u64::MAX);
        }
        if self.hbm == table.rows() || self.hbm + self.ram == 0 {
            return 0;
        }
        FIXED + SLOT_META * (self.hbm + self.ram) + self.ram * ROW as u64
    }

    fn prepare(
        &mut self,
        table: &Qwen4Ple,
        inputs: &[(&[i32], &PleContext)],
        promotion_limit: usize,
    ) -> Result<Batch, String> {
        let n = inputs
            .iter()
            .try_fold(0u64, |sum, (ids, _)| {
                crate::core::qwen4::ple_prefix_add(sum, ids.len() as u64)
            })
            .filter(|&n| n <= self.max_rows)
            .ok_or("PLE batch exceeds allocated row count")?;
        let bytes = crate::core::qwen4::ple_batch_bytes(n, table.config().ple_embed_dim)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or("PLE batch exceeds host address space")?;
        if self.hbm == 0 && self.hot.is_none() {
            let mut out = Batch {
                host: vec![0; bytes],
                ..Batch::default()
            };
            if inputs.len() > 1 {
                table.request(inputs.iter().filter(|(ids, _)| ids.len() <= 8).map(|&(ids, ctx)| (ctx, ids)));
            }
            let mut slices = out.host.as_mut_slice();
            for &(ids, ctx) in inputs {
                let (dst, next) =
                    slices.split_at_mut(ids.len() * table.config().ple_embed_dim as usize * 2);
                table.lookup_bf16_bytes(ctx, ids, dst)?;
                slices = next;
            }
            let hits = n * table.config().ngram_heads();
            if self.flat_ram {
                self.stats.ram_hits += hits;
            } else {
                self.stats.nvme_hits += hits;
            }
            return Ok(out);
        }
        let mut rows = Vec::new();
        for &(ids, ctx) in inputs {
            for row in table.ngram_rows(ctx, ids) {
                if row >= table.rows() || row > i32::MAX as u64 {
                    return Err("PLE row exceeds table bounds".into());
                }
                rows.push(row as u32);
            }
        }
        if let Some(cache) = &mut self.hot {
            return cache.lookup_prefetched(
                &rows,
                |r| table.prefetch_cached_row(r),
                |r, dst| table.read_cached_row(r, dst),
                promotion_limit,
            );
        }
        self.stats.hbm_hits += rows.len() as u64;
        if let Some(high) = rows.iter().max() {
            self.stats.max_hbm_slot = self.stats.max_hbm_slot.max(*high);
        }
        Ok(Batch {
            indices: rows.into_iter().map(|i| i as i32).collect(),
            ..Batch::default()
        })
    }

    fn gather(&self, dev: &HpuDevice, t: u64, output: u64) -> Result<(), String> {
        if self.hbm == 0 {
            return Ok(());
        }
        let recipe = self
            .recipes
            .get(&t)
            .ok_or_else(|| format!("no PLE gather for {t} tokens"))?;
        let bindings = BTreeMap::from([
            ("table".into(), self.table),
            ("host".into(), self.host),
            ("idx".into(), self.indices),
            ("out".into(), output),
        ]);
        recipe
            .launch_checked(dev, &bindings)
            .map_err(|e| format!("launch PLE gather: {e}"))
    }
}

/// Unused host prompt-cache budget passed from parent to Direct workers (bytes).
pub(crate) const DIRECT_CACHE_RAM_ENV: &str = crate::engine::direct_host::BUDGET;

// TODO(rusty-bends-overhaul): check both host and cgroup bounds before charging PLE and reserve the unused prefix budget.
pub(crate) fn ram_available(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    let available = memory.available();
    let reserve = prefix.unwrap_or_else(|| crate::verified::hc_default_budget(available));
    available.saturating_sub(reserve).saturating_sub(2 << 30)
}

/// Host memory available for Direct Qwen4 PLE: the table comes first while keeping at least
/// `hostmem::ROOM` (16 GiB) free for model loads and OS work, plus any prompt-cache budget
/// (`prefix`, set by `direct_host::tell` via `GAUDIUM_DIRECT_CACHE_RAM`).
// TODO(rusty-bends-overhaul): Direct PLE checks host and cgroup bounds, keeps hostmem::ROOM free, and honors the shared prompt-cache reservation.
pub(crate) fn direct_ram_available(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    let available = memory.available();
    available
        .saturating_sub(prefix.unwrap_or(0))
        .saturating_sub(crate::hostmem::ROOM)
}

/// Prompt-cache reservation (bytes) for Direct PLE budgeting.
///
/// Honors `GAUDIUM_DIRECT_CACHE_RAM` when set by `direct_host::tell` in the parent,
/// else the parent's explicit reservation (`ple_prefix_reserve`), else `prefix_ram_reservation`,
/// else `Some(0)`.
pub(crate) fn direct_prefix_reserve(cfg: &EngineConfig) -> Option<u64> {
    if let Ok(raw) = std::env::var(DIRECT_CACHE_RAM_ENV) {
        if let Ok(bytes) = raw.trim().parse::<u64>() {
            return Some(bytes);
        }
    }
    cfg.ple_prefix_reserve
        .or_else(|| {
            cfg.cache_ram_asked.then(|| {
                cfg.host_cache.as_ref().map_or(0, |c| {
                    let s = c.stats();
                    s.budget_bytes.saturating_sub(s.held_bytes)
                })
            })
        })
        .or(cfg.prefix_ram_reservation)
        .or(Some(0))
}

/// Total host memory reserved beside Direct PLE (prompt cache + `hostmem::ROOM`).
pub(crate) fn direct_reserved_bytes(memory: &HostMemory, prefix: Option<u64>) -> u64 {
    if !memory.limits_known() {
        return 0;
    }
    prefix
        .unwrap_or(0)
        .saturating_add(crate::hostmem::ROOM)
}

fn host_budget(cfg: &EngineConfig) -> u64 {
    let reserve = cfg
        .host_cache
        .as_ref()
        .map(|c| {
            let s = c.stats();
            s.budget_bytes.saturating_sub(s.held_bytes)
        })
        .or(cfg.prefix_ram_reservation);
    ram_available(&HostMemory::read(), reserve)
}

impl HostPle {
    fn table_and_gather_bytes(&self, max_rows: u64) -> Result<(u64, u64), String> {
        let total = self
            .tables
            .iter()
            .try_fold(0u64, |acc, (_, t)| {
                acc.checked_add(t.rows().checked_mul(t.row_width() as u64)?)
            })
            .ok_or("PLE table size overflow")?;
        let all_scratch: u64 = self
            .tables
            .iter()
            .map(|(_, table)| {
                let n = max_rows * table.config().ngram_heads();
                aligned(n * 4) + aligned(n * ROW as u64)
            })
            .sum();
        Ok((total, all_scratch))
    }

    pub(super) fn minimum_device_bytes(
        &self,
        cfg: &EngineConfig,
        max_rows: u64,
    ) -> Result<u64, String> {
        let (total, scratch) = self.table_and_gather_bytes(max_rows)?;
        let required = cfg.ple_tier.unwrap_or_default().minimum_hbm(total);
        if required > 0 && required == total {
            required
                .checked_add(scratch)
                .ok_or_else(|| "PLE gather allocation overflows".into())
        } else {
            Ok(required)
        }
    }

    pub(super) fn resolve_tiers(
        &mut self,
        cfg: &EngineConfig,
        free: u64,
        max_rows: u64,
    ) -> Result<u64, String> {
        let host_free = host_budget(cfg);
        let (total, all_scratch) = self.table_and_gather_bytes(max_rows)?;
        let spec = cfg.ple_tier.unwrap_or_default();
        // Auto HBM falls through to the next tier when HBM is a few staging pages short of full residency.
        let fit = if spec.automatic_hbm()
            && total <= free
            && total.saturating_add(all_scratch) > free
        {
            free.saturating_sub(all_scratch)
        } else {
            free
        };
        let (device_budget, ram_budget) = spec.budgets(total, fit, host_free)?;
        let all_device = device_budget == total;
        let all_host = device_budget == 0 && ram_budget == total;
        let full_ram_bytes = self
            .tables
            .iter()
            .try_fold(0u64, |acc, (_, t)| acc.checked_add(t.resident_bytes()?))
            .ok_or("resident PLE size overflow")?;
        let flat_ram_fits =
            full_ram_bytes <= host_free && (spec.automatic_ram() || full_ram_bytes <= ram_budget);
        self.verbose = cfg.verbose;
        self.tiers.clear();
        for (_, table) in &self.tables {
            let bytes = table.rows() * table.row_width() as u64;
            let share =
                |budget: u64| ((u128::from(budget) * u128::from(bytes)) / u128::from(total)) as u64;
            let mut tier = Tier {
                heads: table.config().ngram_heads(),
                max_rows,
                ..Tier::default()
            };
            if table.row_width() != ROW || table.rows() > i32::MAX as u64 {
                if spec != Default::default() && device_budget > 0 {
                    return Err(
                        "--ple-tier HBM needs 128 BF16 values per row and i32 row indices".into(),
                    );
                }
                if spec != Default::default() && ram_budget > 0 && !all_host {
                    return Err(
                        "--ple-tier partial RAM needs 128 BF16 values per row and i32 row indices"
                            .into(),
                    );
                }
                tier.flat_ram = flat_ram_fits && (all_host || spec == Default::default());
            } else if all_host {
                tier.flat_ram = flat_ram_fits;
            } else {
                let scratch = aligned(max_rows * tier.heads * 4)
                    + aligned(max_rows * tier.heads * ROW as u64);
                let device = share(device_budget);
                tier.hbm = if all_device {
                    table.rows()
                } else {
                    device.saturating_sub(scratch) / ROW as u64
                };
                if tier.hbm < table.rows() && (ram_budget > 0 || tier.hbm > 0) {
                    // A partial HBM-only cache needs a host index even with zero RAM row slots.
                    let requested_ram_rows = if spec == Default::default() {
                        table.rows() - tier.hbm
                    } else {
                        share(ram_budget) / ROW as u64
                    };
                    let metadata_budget = if ram_budget > 0 && !spec.automatic_ram() {
                        share(ram_budget)
                    } else {
                        share(host_free)
                    };
                    let after_fixed = metadata_budget.saturating_sub(FIXED);
                    tier.hbm = tier.hbm.min(after_fixed / SLOT_META);
                    let left = after_fixed - tier.hbm * SLOT_META;
                    if ram_budget > 0 {
                        tier.ram = (left / (ROW as u64 + SLOT_META))
                            .min(requested_ram_rows)
                            .min(table.rows() - tier.hbm);
                    }
                }
            }
            self.tiers.push(tier);
        }
        let charge = self.tiers.iter().map(Tier::buffers).sum::<u64>();
        if charge > free {
            return Err(format!(
                "--ple-tier needs {:.3} GiB HBM including gather inputs; {:.3} GiB free after model and reserves",
                gib(charge),
                gib(free)
            ));
        }
        let host_charge = self
            .tables
            .iter()
            .zip(&self.tiers)
            .map(|((_, table), tier)| tier.host_charge(table))
            .sum::<u64>();
        if host_charge > host_free {
            return Err(format!(
                "PLE needs {:.3} GiB host memory, {:.3} GiB available",
                gib(host_charge),
                gib(host_free)
            ));
        }
        Ok(charge)
    }

    pub(super) fn bind_tiers(
        &mut self,
        base: u64,
        widths: &BTreeSet<u64>,
        env: &KernelEnv,
        compile: &impl Fn(&GraphBuilder, &str) -> Result<CompiledRecipe, String>,
    ) -> Result<(), String> {
        let mut addr = base;
        for tier in &mut self.tiers {
            if tier.hbm == 0 {
                continue;
            }
            tier.table = addr;
            tier.indices = addr + tier.hbm * ROW as u64;
            tier.host = tier.indices + aligned(tier.max_rows * tier.heads * 4);
            addr += tier.buffers();
            let hashes = env.fingerprint_hashes(&["GAUDIUM_PLEGATHER_ELF"])?;
            for &t in widths {
                let g = graphs::ple_gather_graph(tier.hbm, tier.heads, t, &hashes);
                let recipe = compile(&g, "PLE gather")?;
                tier.recipes.insert(t, recipe);
            }
        }
        Ok(())
    }

    pub(super) fn start_tiers(
        &mut self,
        cfg: &EngineConfig,
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
    ) -> Result<(), String> {
        // Weight upload and concurrent host users can change the available RAM since graph planning.
        let mut available = host_budget(cfg);
        for ((l, table), tier) in self.tables.iter_mut().zip(&mut self.tiers) {
            for r in tier.recipes.values_mut() {
                r.bind_shared_workspace(dev)
                    .map_err(|e| format!("PLE gather workspace: {e}"))?;
            }
            if tier.flat_ram && tier.host_charge(table) > available {
                tier.flat_ram = false;
            }
            let needed = tier.host_charge(table);
            available = available.checked_sub(needed).ok_or_else(|| {
                format!(
                    "PLE needs {:.3} GiB host memory after weight upload, {:.3} GiB available after reserves",
                    gib(needed), gib(available)
                )
            })?;
            let before = Instant::now();
            let mode = if tier.hbm == table.rows() {
                let mut block = vec![0u8; stage.len().min(8 << 20)];
                table.stream_device(&mut block, |bytes, off| {
                    stage.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
                    dev.copy_h2d_pinned_sync(stage, bytes.len(), tier.table + off)
                        .map_err(|e| format!("upload PLE table: {e}"))
                })?;
                table.close_backing();
                "flat HBM"
            } else if tier.flat_ram {
                let bytes = table
                    .resident_bytes()
                    .ok_or("PLE resident mapping size overflow")?;
                let memory = HostMemory::read();
                let mut budget = memory.admit("resident PLE", bytes)?;
                table.load_resident(&mut budget)?;
                "flat RAM"
            } else if tier.hbm + tier.ram > 0 {
                tier.hot = Some(HotCache::new(tier.hbm as usize, tier.ram as usize)?);
                "exclusive TinyLFU"
            } else {
                "positioned reads"
            };
            if self.verbose {
                let total = table.rows() as f64;
                let ram = if tier.flat_ram {
                    table.rows()
                } else {
                    tier.ram
                };
                eprintln!(
                    "[gaudium] PLE L{l} {mode}: HBM {:.3} GiB ({:.2}%), RAM rows {:.3} GiB ({:.2}%), total host allocation <= {:.3} GiB, NVMe backing {}, sketch {} MiB, load {:.2}s",
                    gib(tier.hbm * ROW as u64),
                    100. * tier.hbm as f64 / total,
                    gib(ram * table.row_width() as u64),
                    100. * ram as f64 / total,
                    gib(tier.host_charge(table)),
                    tier.hbm < table.rows() && !tier.flat_ram,
                    if tier.hot.is_some() { 2 } else { 0 },
                    before.elapsed().as_secs_f64()
                );
            }
        }
        Ok(())
    }

    pub(super) fn prepare_rows(
        &mut self,
        inputs: &[(&[i32], &PleContext)],
    ) -> Result<Vec<Batch>, String> {
        let mut limit = crate::engine::qwen4_ple_cache::MAX_PROMOTIONS;
        self.tables
            .iter()
            .zip(&mut self.tiers)
            .map(|((_, table), tier)| {
                let batch = tier.prepare(table, inputs, limit)?;
                limit -= batch.uploads.len();
                Ok(batch)
            })
            .collect()
    }

    /// Uploads all promotion sources, indices and host fallback rows on the compute stream.
    /// Callers drain and invalidate published device slots when staging or enqueue fails.
    pub(super) fn upload_rows(
        &self,
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
        mut off: usize,
        mut xfers: Vec<(usize, usize, u64)>,
        batches: &[Batch],
        outputs: &[u64],
        t: u64,
    ) -> Result<(), String> {
        if batches.len() != self.tiers.len() || outputs.len() != batches.len() {
            return Err("incomplete PLE batch".into());
        }
        let buf = stage.as_mut_slice();
        for ((tier, batch), &output) in self.tiers.iter().zip(batches).zip(outputs) {
            if !batch.host.is_empty() {
                let end = off
                    .checked_add(batch.host.len())
                    .ok_or("PLE staging overflow")?;
                buf.get_mut(off..end)
                    .ok_or("PLE host rows exceed staging")?
                    .copy_from_slice(&batch.host);
                if tier.hbm == 0 {
                    xfers.push((off, batch.host.len(), output));
                } else {
                    if batch.indices.iter().any(|&i| i < 0) {
                        xfers.push((off, batch.host.len(), tier.host));
                    }
                    for &(k, slot) in &batch.uploads {
                        xfers.push((
                            off + k * ROW,
                            ROW,
                            tier.table + u64::from(slot) * ROW as u64,
                        ));
                    }
                }
                off = end.next_multiple_of(IO_ALIGN);
            }
            if tier.hbm > 0 {
                let end = off
                    .checked_add(batch.indices.len() * 4)
                    .ok_or("PLE indices overflow")?;
                for (dst, i) in buf
                    .get_mut(off..end)
                    .ok_or("PLE indices exceed staging")?
                    .chunks_exact_mut(4)
                    .zip(&batch.indices)
                {
                    dst.copy_from_slice(&i.to_le_bytes());
                }
                xfers.push((off, end - off, tier.indices));
                off = end.next_multiple_of(IO_ALIGN);
            }
        }
        dev.enqueue_h2d_compute_batch(stage, &xfers)
            .map_err(|e| format!("enqueue PLE inputs: {e}"))?;
        for (tier, &output) in self.tiers.iter().zip(outputs) {
            tier.gather(dev, t, output)?;
        }
        Ok(())
    }

    pub(super) fn invalidate(&mut self) {
        for tier in &mut self.tiers {
            if let Some(hot) = &mut tier.hot {
                hot.invalidate_device();
            }
        }
    }
    pub(super) fn log_stats(&self) {
        if self.verbose {
            for ((l, _), tier) in self.tables.iter().zip(&self.tiers) {
                eprintln!(
                    "[gaudium] PLE L{l} {:?}",
                    tier.hot.as_ref().map_or(&tier.stats, |c| &c.stats)
                );
            }
        }
    }
    pub(super) fn preserve_gathers(&mut self) {
        for tier in &mut self.tiers {
            for r in tier.recipes.values_mut() {
                r.leak_for_device_teardown();
            }
        }
    }
}
