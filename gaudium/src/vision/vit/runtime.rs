use std::collections::BTreeMap;
use std::time::Instant;

use crate::safetensors::SafetensorsStore;
use crate::synapse::device::{HpuDevice, PinnedBuf};
use crate::synapse::recipe_cache::RecipeCache;
use crate::vision::host_vit::{HostEncodeOutcome, HostVision};
use crate::vision::packer::{pos_embed, vit_rope_tables, VisionPacker};
use crate::vision::preprocess::PreparedImage;

use super::plan::VisionTower;
use super::VISION_STAGE_BYTES;

impl VisionTower {
    /// After the engine sealed its allocations: workspaces and launch descriptors of the
    /// precompiled sets, and the pinned staging buffer.
    pub fn finish_load(&mut self, dev: &HpuDevice) -> Result<(), String> {
        if !self.is_host() {
            let mut sets = std::mem::take(&mut self.sets);
            let res = sets
                .values_mut()
                .try_for_each(|set| self.finish_set(dev, set));
            self.sets = sets;
            res?;
        }
        self.stage = Some(
            dev.alloc_pinned(VISION_STAGE_BYTES)
                .map_err(|e| format!("alloc pinned vision stage: {e}"))?,
        );
        Ok(())
    }

    /// Uploads every tower weight to HBM (in `VisCard` mode) or loads compact BF16 weights into
    /// host RAM (in `VisHost` mode, returning 0 HBM bytes uploaded).
    pub fn upload_weights(
        &mut self,
        dev: &HpuDevice,
        store: &SafetensorsStore,
        stage: &mut PinnedBuf,
    ) -> Result<u64, String> {
        if self.is_host() {
            self.host = Some(HostVision::load(store, &self.vs, self.host_budget_bytes)?);
            return Ok(0);
        }
        let packer = VisionPacker::new(store, &self.vs);
        let mut total = 0u64;
        for (name, &addr) in &self.weights_addr {
            let data = packer.pack(name)?;
            let expected = self.plan.weights[name];
            if data.len() as u64 != expected {
                return Err(format!(
                    "vision weight '{name}' packed size {} != graph tensor size {expected}",
                    data.len()
                ));
            }
            dev.upload_h2d_chunked(&data, addr, stage)
                .map_err(|e| format!("upload vision weight '{name}': {e}"))?;
            total += expected;
        }
        self.pos_table = packer.pos_table()?;
        Ok(total)
    }

    /// Recipes for images of `n` patches: compiled on first use into the shared workspace.
    pub fn ensure(
        &mut self,
        dev: &HpuDevice,
        cache: &RecipeCache,
        driver_version: &str,
        n: u64,
    ) -> Result<(), String> {
        if self.sets.contains_key(&n) {
            return Ok(());
        }
        let ppt = self.vs.patches_per_token();
        if n == 0 || !n.is_multiple_of(ppt) {
            return Err(format!("image of {n} patches is not a multiple of {ppt}"));
        }
        if n > self.max_patches {
            return Err(format!(
                "image of {n} patches exceeds the {} patches the vision buffers were planned for (--vision-max-patches)",
                self.max_patches
            ));
        }
        let t0 = Instant::now();
        let mut set = Self::compile_set(&self.vs, n, dev.api(), cache, driver_version)?;
        self.finish_set(dev, &mut set)?;
        self.compile_ms += t0.elapsed().as_secs_f64() * 1000.0;
        self.sets.insert(n, set);
        Ok(())
    }

    fn upload<T: Copy>(
        dev: &HpuDevice,
        stage: &mut PinnedBuf,
        data: &[T],
        addr: u64,
        what: &str,
    ) -> Result<(), String> {
        // SAFETY: `T` is a plain numeric type (u16 / f32) without padding; the host is little
        // endian (asserted at compile time), which is the device byte order.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        dev.upload_h2d_chunked(bytes, addr, stage)
            .map_err(|e| format!("upload vision {what}: {e}"))
    }

    /// Prepares per-request host embedding storage for `total_tokens` image tokens (`VisHost`
    /// only; no-op in `VisCard` mode).
    pub fn begin_request(&mut self, total_tokens: usize) -> Result<(), String> {
        self.begin_request_with_reuse(total_tokens, &[])
    }

    /// Prepares per-request host embedding storage while preserving any live matching rows in
    /// `reusable_spans` (`(emb_row, n_tokens, pixel_digest)`).
    pub fn begin_request_with_reuse(
        &mut self,
        total_tokens: usize,
        reusable_spans: &[(usize, usize, [u64; 2])],
    ) -> Result<(), String> {
        if let Some(host) = self.host.as_mut() {
            host.begin_request_with_reuse(total_tokens, reusable_spans)?;
        }
        Ok(())
    }

    /// Releases per-request host embedding storage back to zero bytes (`VisHost` only).
    pub fn release_host_embeddings(&mut self) {
        if let Some(host) = self.host.as_mut() {
            host.release_request_embeddings();
        }
    }

    /// Reads the last request's image embeddings (`total_tokens * out_hidden` BF16 bytes).
    pub fn read_embeddings(&self, dev: &HpuDevice, total_tokens: usize) -> Result<Vec<u8>, String> {
        if let Some(host) = self.host.as_ref() {
            return Ok(host.embeddings_bytes_slice(0, total_tokens)?.to_vec());
        }
        let mut out = vec![0u8; total_tokens * (self.vs.out_hidden as usize) * 2];
        dev.copy_d2h_sync(self.emb_addr, &mut out)
            .map_err(|e| format!("read image embeddings D2H: {e}"))?;
        Ok(out)
    }

    /// Overwrites rows of `dst_hbm` (`{HID, tile_len}` BF16, feature-fastest) whose shifted
    /// prompt slot `pos + r + shift` lies in an image/video span.
    ///
    /// In `VisCard` mode, enqueues device-to-device copies on the compute stream.
    /// In `VisHost` mode, synchronizes the compute stream once (draining the preceding `embed`
    /// launch) and uploads only the overlapping embedding rows directly from host RAM into
    /// `dst_hbm` via H2D DMA.
    pub fn splice_tile_runs(
        &mut self,
        dev: &HpuDevice,
        runs: &[(usize, usize, usize)],
        pos: usize,
        shift: usize,
        dst_hbm: u64,
    ) -> Result<usize, String> {
        if runs.is_empty() {
            return Ok(0);
        }
        let row_bytes = self.vs.out_hidden * 2;
        if self.is_host() {
            // Drain the tile's `embed` recipe on the compute stream before H2D overwrites `dst_hbm`.
            // SAFETY: the compute stream belongs to `dev`.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync before host vision splice (shift {shift}): {e}"))?;
            let mut stage = self.stage.take().ok_or("vision tower is not loaded")?;
            let host = self.host.as_ref().ok_or("host vision tower is not loaded")?;
            let mut total = 0usize;
            let res = (|| -> Result<(), String> {
                for &(emb_row, first, n) in runs {
                    let bytes = host.embeddings_bytes_slice(emb_row, n)?;
                    let dst = dst_hbm + ((first - pos) as u64) * row_bytes;
                    dev.upload_h2d_chunked(bytes, dst, &mut stage)
                        .map_err(|e| {
                            format!(
                                "upload host image embeddings into prefill tile at slot {first} (shift {shift}): {e}"
                            )
                        })?;
                    total += n;
                }
                Ok(())
            })();
            self.stage = Some(stage);
            res?;
            return Ok(total);
        }
        let mut total = 0usize;
        for &(emb_row, first, n) in runs {
            let src = self.emb_addr + (emb_row as u64) * row_bytes;
            let dst = dst_hbm + ((first - pos) as u64) * row_bytes;
            if let Err(e) = dev.copy_d2d_compute(src, (n as u64) * row_bytes, dst) {
                // the tile's embedding gather is already queued: drain before reporting
                // SAFETY: the compute stream belongs to `dev`.
                let _ = unsafe { dev.sync_stream(dev.compute_stream()) };
                return Err(format!(
                    "copy image embeddings into prefill tile at slot {first} (shift {shift}): {e}"
                ));
            }
            total += n;
        }
        Ok(total)
    }

    /// Enqueues one image on the compute stream (`VisCard`) or encodes it on the host CPU
    /// (`VisHost`), leaving its merged rows at `emb_row`. Returns `(prep_ms, cancelled)`.
    /// Polls `is_cancelled` before starting and (in `VisHost` mode) at block/strip/tile
    /// boundaries so cancelled requests release the engine promptly.
    pub fn encode_image(
        &mut self,
        dev: &HpuDevice,
        cache: &RecipeCache,
        driver_version: &str,
        img: &PreparedImage,
        emb_row: usize,
        is_cancelled: &(dyn Fn() -> bool + Sync),
    ) -> Result<(f64, bool), String> {
        if is_cancelled() {
            return Ok((0.0, true));
        }
        if self.is_host() {
            let host = self
                .host
                .as_mut()
                .ok_or("host vision tower is not loaded")?;
            let cancelled =
                host.encode_image(img, emb_row, is_cancelled)? == HostEncodeOutcome::Cancelled;
            return Ok((0.0, cancelled));
        }
        let n = img.n_patches() as u64;
        if img.row_len as u64 != self.vs.patch_row()
            || img.pixels.len() != img.n_patches() * img.row_len
        {
            return Err("prepared image does not match this model's patch layout".into());
        }
        if (emb_row + img.n_tokens()) as u64 > self.max_tokens {
            return Err(format!(
                "request needs {} image tokens, the vision embedding buffer holds {}",
                emb_row + img.n_tokens(),
                self.max_tokens
            ));
        }
        self.ensure(dev, cache, driver_version, n)?;
        // the previous image's launches read the shared input buffers
        self.sync(dev)?;

        let t0 = Instant::now();
        let mut stage = self.stage.take().ok_or("vision tower is not loaded")?;
        let grid = (img.grid_h, img.grid_w);
        // position rows and rotary tables depend on the grid only: an image with the grid of
        // the previous one reuses what is already in the device buffers
        let need_tables = self.tables_grid != Some(grid);
        let a_pix = self.addr_of("v_pix")?;
        let a_pos = self.addr_of("v_pos")?;
        let a_rot = [
            self.addr_of("v_cq")?,
            self.addr_of("v_sq")?,
            self.addr_of("v_ck")?,
            self.addr_of("v_sk")?,
        ];
        let (vs, pos_table) = (&self.vs, &self.pos_table);
        let up = (|| -> Result<(), String> {
            Self::upload(dev, &mut stage, &img.pixels, a_pix, "pixels")?;
            if need_tables {
                let pos = pos_embed(vs, pos_table, grid.0, grid.1)?;
                Self::upload(dev, &mut stage, &pos, a_pos, "position rows")?;
                let t = vit_rope_tables(vs, grid.0, grid.1);
                Self::upload(dev, &mut stage, &t.cos_q, a_rot[0], "rotary table")?;
                Self::upload(dev, &mut stage, &t.sin_q, a_rot[1], "rotary table")?;
                Self::upload(dev, &mut stage, &t.cos_k, a_rot[2], "rotary table")?;
                Self::upload(dev, &mut stage, &t.sin_k, a_rot[3], "rotary table")?;
            }
            Ok(())
        })();
        self.stage = Some(stage);
        if need_tables {
            self.tables_grid = up.is_ok().then_some(grid);
        }
        up?;
        let prep_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let depth = self.vs.depth as usize;
        let out = self.emb_addr + (emb_row as u64) * self.vs.out_hidden * 2;
        let set = &self.sets[&n];
        let mut mb = BTreeMap::new();
        for t in set.merge.tensors() {
            let addr = match t.name.as_str() {
                "vm_x_in" => self.xbuf[depth & 1],
                "v_merged" => out,
                name => self.addr_of(name)?,
            };
            mb.insert(t.name.clone(), addr);
        }
        let merge_launch = set
            .merge
            .prepare_launch(&mb)
            .map_err(|e| format!("prepare vision merge launch: {e}"))?;

        self.compute_pending = true;
        let patch_launch = set
            .patch_launch
            .as_ref()
            .ok_or("vision recipes not bound")?;
        set.patch
            .launch_prepared(dev, patch_launch)
            .map_err(|e| format!("launch vision patch embedding: {e}"))?;
        for (l, bl) in set.block_launches.iter().enumerate() {
            set.block
                .launch_prepared(dev, bl)
                .map_err(|e| format!("launch vision block {l}: {e}"))?;
        }
        set.merge
            .launch_prepared(dev, &merge_launch)
            .map_err(|e| format!("launch vision merger: {e}"))?;
        Ok((prep_ms, false))
    }

    /// Waits for every queued tower launch.
    pub fn sync(&mut self, dev: &HpuDevice) -> Result<(), String> {
        if self.compute_pending {
            // SAFETY: the compute stream belongs to `dev` and lives as long as it.
            unsafe { dev.sync_stream(dev.compute_stream()) }
                .map_err(|e| format!("sync vision tower: {e}"))?;
            self.compute_pending = false;
        }
        Ok(())
    }

    pub fn compile_ms(&self) -> f64 {
        self.compile_ms
    }

    /// Abandons host staging and compiled vision recipe handles when device teardown could not
    /// confirm stream drainage.
    pub fn preserve_for_teardown(&mut self) {
        if let Some(stage) = self.stage.as_mut() {
            stage.leak_for_device_teardown();
        }
        for set in self.sets.values_mut() {
            set.patch.leak_for_device_teardown();
            set.block.leak_for_device_teardown();
            set.merge.leak_for_device_teardown();
        }
    }
}
