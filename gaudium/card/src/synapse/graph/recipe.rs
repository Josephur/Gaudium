//! [`CompiledRecipe`] metadata, verified launch preparation/execution (`PreparedLaunch`),
//! parallel cached-recipe loading, and `Drop` teardown.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use crate::core::lifecycle::RecipeGuard;
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::{
    syn_check, SynLaunchTensorInfoExt, SynRecipeHandle, SynRetrievedLaunchTensorInfoExt,
    SynapseApi, SynapseError, HABANA_DIM_MAX,
};
use crate::synapse::recipe_cache::{verify_launch_bindings, RecipeCache, RetrievedTensorDesc};

use super::GraphBuilder;

/// Compiled SynapseAI recipe with verified Bend 2 `RecipeGuard` and retrieved launch metadata.
pub struct CompiledRecipe {
    pub(super) api: Arc<SynapseApi>,
    pub(super) handle: SynRecipeHandle,
    guard: RecipeGuard,
    pub name: String,
    pub fingerprint: String,
    pub from_cache: bool,
    pub ws_size: u64,
    ws_addr: u64,
    tensors: Vec<RetrievedTensorDesc>,
    raw_infos: Vec<SynRetrievedLaunchTensorInfoExt>,
    /// Set on first launch to the owning device's sticky undrained flag so teardown skips
    /// `synRecipeDestroy` while an undrained stream could still reference this recipe.
    dev_undrained: OnceLock<Arc<AtomicBool>>,
}

impl CompiledRecipe {
    /// Abandons the compiled recipe handle on unconfirmed device teardown so `Drop` will not
    /// call `synRecipeDestroy` while device streams could still reference it.
    pub fn leak_for_device_teardown(&mut self) {
        self.handle = std::ptr::null_mut();
    }
    pub fn from_handle(
        api: Arc<SynapseApi>,
        handle: SynRecipeHandle,
        guard: RecipeGuard,
        name: String,
        fingerprint: String,
        from_cache: bool,
    ) -> Result<Self, SynapseError> {
        let mut ws_size = 0u64;
        syn_check("synWorkspaceGetSize", unsafe {
            (api.syn_workspace_get_size)(&mut ws_size, handle)
        })?;

        let mut count = 0u32;
        syn_check("synTensorRetrieveLaunchAmount", unsafe {
            (api.syn_tensor_retrieve_launch_amount)(handle, &mut count)
        })?;

        let mut ids = vec![0u64; count as usize];
        if count > 0 {
            syn_check("synTensorRetrieveLaunchIds", unsafe {
                (api.syn_tensor_retrieve_launch_ids)(handle, ids.as_mut_ptr(), count)
            })?;
        }

        let mut raw_infos = vec![SynRetrievedLaunchTensorInfoExt::default(); count as usize];
        for (info, &id) in raw_infos.iter_mut().zip(&ids) {
            info.tensor_id = id;
        }
        if count > 0 {
            syn_check("synTensorRetrieveLaunchInfoByIdExt", unsafe {
                (api.syn_tensor_retrieve_launch_info_by_id_ext)(
                    handle,
                    count,
                    raw_infos.as_mut_ptr(),
                )
            })?;
        }

        let tensors: Vec<RetrievedTensorDesc> = raw_infos
            .iter()
            .map(|r| RetrievedTensorDesc {
                name: r.name_str(),
                tensor_id: r.tensor_id,
                section_id: r.tensor_section_id,
                offset_in_section: r.tensor_offset_in_section,
                is_input: r.is_input != 0,
                dtype: r.tensor_data_type,
                dims: r.tensor_max_size[..(r.tensor_dims as usize).min(HABANA_DIM_MAX)].to_vec(),
            })
            .collect();

        Ok(Self {
            api,
            handle,
            guard,
            name,
            fingerprint,
            from_cache,
            ws_size,
            ws_addr: 0,
            tensors,
            raw_infos,
            dev_undrained: OnceLock::new(),
        })
    }

    pub fn tensors(&self) -> &[RetrievedTensorDesc] {
        &self.tensors
    }

    /// Binds this recipe to the device's pre-planned shared workspace pool (verified via `RecipeGuard`).
    pub fn bind_shared_workspace(&mut self, dev: &HpuDevice) -> Result<(), SynapseError> {
        let (pool_addr, pool_size) = dev.shared_workspace();
        self.guard
            .bind_shared_workspace(self.ws_size, pool_size)
            .map_err(|e| {
                SynapseError::Guard(format!("recipe {} workspace bind failed: {e:?}", self.name))
            })?;
        self.ws_addr = if self.ws_size > 0 { pool_addr } else { 0 };
        Ok(())
    }

    /// Pre-validates a fixed binding map once (`verify_launch_bindings`) and materializes the
    /// `SynLaunchTensorInfoExt` array so hot decode loops launch with zero per-step map lookups
    /// or heap allocations.
    pub fn prepare_launch(
        &self,
        bindings: &BTreeMap<String, u64>,
    ) -> Result<PreparedLaunch, SynapseError> {
        verify_launch_bindings(&self.tensors, bindings, self.ws_size, self.ws_addr).map_err(
            |e| SynapseError::Guard(format!("recipe {} binding check failed: {e:?}", self.name)),
        )?;
        let mut launch_infos: Vec<SynLaunchTensorInfoExt> =
            Vec::with_capacity(self.raw_infos.len());
        for (raw, desc) in self.raw_infos.iter().zip(&self.tensors) {
            let addr = *bindings.get(&desc.name).expect("verified bound");
            launch_infos.push(SynLaunchTensorInfoExt {
                tensor_name: std::ptr::null(),
                tensor_address: addr,
                tensor_type: raw.tensor_type,
                tensor_size: raw.tensor_max_size,
                tensor_id: raw.tensor_id,
            });
        }
        Ok(PreparedLaunch {
            recipe_name: self.name.clone(),
            launch_infos,
        })
    }

    /// Launches a pre-validated `PreparedLaunch` (zero map lookups, zero allocations), still
    /// enforcing live `DeviceGuard` and `RecipeGuard` checks.
    pub fn launch_prepared(
        &self,
        dev: &HpuDevice,
        prepared: &PreparedLaunch,
    ) -> Result<(), SynapseError> {
        if dev.is_undrained() {
            return Err(SynapseError::Guard(format!(
                "recipe {} launch refused: device stream drainage is unconfirmed",
                self.name
            )));
        }
        dev.guard()
            .check_launch()
            .map_err(|e| SynapseError::Guard(format!("device launch refused: {e:?}")))?;
        self.guard.check_launch().map_err(|e| {
            SynapseError::Guard(format!("recipe {} launch refused: {e:?}", self.name))
        })?;
        if self.dev_undrained.get().is_none() {
            let _ = self.dev_undrained.set(dev.undrained_flag());
        }
        debug_assert_eq!(prepared.recipe_name, self.name);
        syn_check("synLaunchWithExternalEventsExt", unsafe {
            (self.api.syn_launch_with_external_events_ext)(
                dev.compute_stream(),
                prepared.launch_infos.as_ptr(),
                prepared.launch_infos.len() as u32,
                self.ws_addr,
                self.handle,
                std::ptr::null_mut(),
                0,
                0,
            )
        })
    }

    /// Checked launch enforcing `DeviceGuard`, `RecipeGuard`, complete bindings, and section exclusivity.
    pub fn launch_checked(
        &self,
        dev: &HpuDevice,
        bindings: &BTreeMap<String, u64>,
    ) -> Result<(), SynapseError> {
        let prepared = self.prepare_launch(bindings)?;
        self.launch_prepared(dev, &prepared)
    }

    /// Serializes this live `self.handle` directly into a newly created private (`0700`) temporary
    /// directory and reads back the exact bytes corresponding to the compiled recipe being launched
    /// (avoiding both cache-file TOCTOU and predictable shared-temp-file races).
    pub fn serialized_bytes(&self) -> Result<Vec<u8>, SynapseError> {
        use std::os::unix::fs::DirBuilderExt;

        struct TempDirGuard(std::path::PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        let mut dir_path = None;
        for attempt in 0..64u32 {
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0u128, |d| d.as_nanos());
            let cand = base.join(format!("gaudium-mme-rec-{pid}-{seq}-{nanos}-{attempt}"));
            match std::fs::DirBuilder::new().mode(0o700).create(&cand) {
                Ok(()) => {
                    dir_path = Some(cand);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(SynapseError::InvalidArg(format!(
                        "create private temp dir for recipe serialization: {e}"
                    )));
                }
            }
        }
        let guard = TempDirGuard(dir_path.ok_or_else(|| {
            SynapseError::InvalidArg(
                "failed to create unique private temp dir for recipe serialization".into(),
            )
        })?);
        let tmp = guard.0.join("recipe.bin");
        let cpath = CString::new(tmp.to_string_lossy().as_bytes())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let st = unsafe { (self.api.syn_recipe_serialize)(self.handle, cpath.as_ptr()) };
        if st != 0 {
            syn_check("synRecipeSerialize", st)?;
        }
        std::fs::read(&tmp)
            .map_err(|e| SynapseError::InvalidArg(format!("read serialized recipe: {e}")))
    }
}

// SAFETY: a `CompiledRecipe` exclusively owns its recipe handle and launch metadata; the
// SynapseAI calls made through it are thread-safe, so the owner may move to another thread.
unsafe impl Send for CompiledRecipe {}

/// One cache lookup: the recipe, `None` on a miss, or the error of a failed load.
pub type CachedRecipe = Result<Option<CompiledRecipe>, SynapseError>;

/// Loads the recipes of `n` graphs from `cache` on up to `threads` threads; `build(i)` describes
/// graph `i`. Entry `i` is `Ok(None)` when that recipe is not in the cache. Nothing is compiled.
///
/// Graph description, fingerprint, file verification and deserialization of one recipe are
/// independent of every other recipe's, so a start-up that takes hundreds of cached recipes does
/// not have to do them one after another.
pub fn load_cached_parallel<F>(
    n: usize,
    threads: usize,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    build: F,
) -> Vec<CachedRecipe>
where
    F: Fn(usize) -> GraphBuilder + Sync,
{
    load_cached_parallel_held(n, threads, api, cache, driver_version, build, |_| true)
}

/// Like [`load_cached_parallel`], but registers an entry as held in `IN_USE` and updates its
/// recency sidecar only when `hold(i)` is true (non-resident inspection entries stay evictable).
pub fn load_cached_parallel_held<F, H>(
    n: usize,
    threads: usize,
    api: &Arc<SynapseApi>,
    cache: &RecipeCache,
    driver_version: &str,
    build: F,
    hold: H,
) -> Vec<CachedRecipe>
where
    F: Fn(usize) -> GraphBuilder + Sync,
    H: Fn(usize) -> bool + Sync,
{
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;
    let slots: Vec<Mutex<Option<CachedRecipe>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        if i >= n {
            break;
        }
        let res = build(i).load_cached_with_hold(api, cache, driver_version, hold(i));
        *slots[i].lock().unwrap_or_else(|p| p.into_inner()) = Some(res);
    };
    let threads = threads.clamp(1, n.max(1));
    if threads == 1 {
        work();
    } else {
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(work);
            }
        });
    }
    slots
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(|p| p.into_inner())
                .unwrap_or(Ok(None))
        })
        .collect()
}

/// Threads for [`load_cached_parallel`] on this host.
pub fn recipe_load_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

/// Pre-validated launch descriptor for zero-allocation hot-path recipe launches.
pub struct PreparedLaunch {
    recipe_name: String,
    launch_infos: Vec<SynLaunchTensorInfoExt>,
}

impl Drop for CompiledRecipe {
    fn drop(&mut self) {
        if !self.handle.is_null()
            && !self
                .dev_undrained
                .get()
                .is_some_and(|u| u.load(Ordering::Acquire))
        {
            unsafe {
                (self.api.syn_recipe_destroy)(self.handle);
            }
            self.guard.destroy();
        }
    }
}
