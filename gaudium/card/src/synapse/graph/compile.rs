//! Deterministic [`GraphBuilder`] SHA-256 fingerprinting, recipe-cache load/save, and
//! SynapseAI `synGraphCreate`/`synGraphCompile`/`synGraphDestroy` execution.

use std::ffi::CString;
use std::sync::Arc;

use crate::core::lifecycle::RecipeGuard;
use crate::synapse::device::HpuDevice;
use crate::synapse::ffi::{
    syn_check, SynGeometryType, SynGraphHandle, SynNodeId, SynRecipeHandle, SynSectionHandle,
    SynTensor, SynTensorGeometry, SynUserExecOrder, SynUserProgrammability, SynapseApi,
    SynapseError, HABANA_DIM_MAX,
};
use crate::synapse::placement;
use crate::synapse::recipe_cache::{self, RecipeCache, Sha256};

use super::*;

impl GraphBuilder {
    /// Computes a deterministic SHA-256 fingerprint covering 100% of sections, tensors, nodes,
    /// params, dependencies, compiler attributes, and normalized kernel ELF hashes.
    pub fn fingerprint(&self, driver_version: &str) -> String {
        let g = self.as_graph();
        let mut h = Sha256::new();
        h.update_str("gaudium-rust-graph-fp-v1");
        h.update_str(driver_version);
        h.update_u64(g.device_type() as u64);
        h.update_u64(u64::from(g.no_pipeline_mgmt()));
        // (the decision, not the request or the marks: a graph without kept tensors keeps the key
        // it had before the marks existed)
        h.update_u64(u64::from(g.persistent_reuse_off()));

        let attrs = g.graph_attrs();
        h.update_u64(attrs.len() as u64);
        for &(a, v) in attrs {
            h.update_u64(a as u64);
            h.update_u64(v);
        }

        let sections = g.sections();
        h.update_u64(sections.len() as u64);
        for s in sections {
            h.update_u64(u64::from(s.persistent()));
            h.update_u64(u64::from(s.rmw()));
        }

        let tensors = g.tensors();
        h.update_u64(tensors.len() as u64);
        for t in tensors {
            h.update_str(t.name());
            h.update_u64(t.dtype() as u64);
            h.update_u64(t.tensor_type() as u64);
            h.update_u64(u64::from(t.allow_permutation()));
            h.update_u64(t.dims().len() as u64);
            for &d in t.dims() {
                h.update_u64(d);
            }
            match t.section() {
                None => h.update_u64(0),
                Some((sid, off)) => {
                    h.update_u64(1);
                    h.update_u64(sid.0 as u64);
                    h.update_u64(off);
                }
            }
        }

        let nodes = g.nodes();
        h.update_u64(nodes.len() as u64);
        for n in nodes {
            h.update_str(n.guid());
            h.update_str(n.name());
            h.update_u64(n.inputs().len() as u64);
            for &i in n.inputs() {
                h.update_u64(i.0 as u64);
            }
            h.update_u64(n.outputs().len() as u64);
            for &o in n.outputs() {
                h.update_u64(o.0 as u64);
            }
            h.update_u64(n.params().len() as u64);
            h.update(n.params());
        }

        let deps = g.deps();
        h.update_u64(deps.len() as u64);
        for &(a, b) in deps {
            h.update_u64(a.0 as u64);
            h.update_u64(b.0 as u64);
        }

        let uses_wave = g.uses_mme_wave_rtr();
        let elfs: Vec<&(String, String)> = g
            .kernel_elf_hashes()
            .iter()
            .filter(|(k, _)| uses_wave || !crate::mme::layout::is_mme_wave_only_hash_key(k))
            .collect();
        h.update_u64(elfs.len() as u64);
        for (k, d) in elfs {
            h.update_str(k);
            h.update_str(d);
        }
        if let Some(group) = g.user_exec_group() {
            h.update_str("user-exec-order");
            h.update_u64(u64::from(group));
        }
        let orders = g.node_exec_orders();
        if !orders.is_empty() {
            h.update_str("node-exec-orders");
            h.update_u64(orders.len() as u64);
            for &(n, group, i) in orders {
                h.update_u64(n.0 as u64);
                h.update_u64(u64::from(group));
                h.update_u64(u64::from(i));
            }
        }
        // graphs without extra compiler settings keep the keys they had before the field existed
        let gc_settings = g.gc_settings();
        if !gc_settings.is_empty() {
            h.update_str("gc-settings");
            h.update_u64(gc_settings.len() as u64);
            for (k, v) in gc_settings {
                h.update_str(k);
                h.update_str(v);
            }
        }
        let dep_groups = g.dep_groups();
        if !dep_groups.is_empty() {
            h.update_str("dep-groups");
            h.update_u64(dep_groups.len() as u64);
            for (blk, bld) in dep_groups {
                h.update_u64(blk.len() as u64);
                for &n in blk {
                    h.update_u64(n.0 as u64);
                }
                h.update_u64(bld.len() as u64);
                for &n in bld {
                    h.update_u64(n.0 as u64);
                }
            }
        }
        h.finalize_hex()
    }

    /// Compiles (or loads from `cache`) this graph into a `CompiledRecipe`, immediately calling
    /// `synGraphDestroy` so compiler IR is never retained in host RAM (`AGENTS.md` §8).
    pub fn compile(
        &self,
        api: Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<CompiledRecipe, SynapseError> {
        self.refuse_failed_build()?;
        let recipe_name = self.recipe_name();
        let fp = self.fingerprint(driver_version);
        if let Some(recipe) = self.load_cached_fp(&api, cache, &fp, true)? {
            return Ok(recipe);
        }
        let writer = if cache.is_enabled() {
            let lock = if cache.requires_writes() {
                cache.compile_lock_until(
                    &fp,
                    std::time::Instant::now() + std::time::Duration::from_secs(2),
                    crate::signals::term_requested,
                )
            } else {
                cache.try_compile_lock(&fp)
            };
            match lock {
                Ok(lock) => lock,
                Err(e) if cache.requires_writes() => {
                    return Err(SynapseError::InvalidArg(format!(
                        "recipe cache lock for {recipe_name}: {e}"
                    )));
                }
                Err(e) => {
                    eprintln!("[gaudium] recipe cache lock for {recipe_name}: {e}");
                    None
                }
            }
        } else {
            None
        };
        // Another writer may have published between the two observations. On contention
        // the foreground compiles immediately and uses its handle without publishing.
        if cache.is_enabled() {
            if let Some(recipe) = self.load_cached_fp(&api, cache, &fp, true)? {
                return Ok(recipe);
            }
        }
        if writer.is_none() && cache.requires_writes() {
            let reason = if crate::signals::term_requested() {
                "off-card build interrupted while waiting for a recipe writer"
            } else {
                "recipe cache writer still busy after two seconds; retry the off-card build"
            };
            return Err(SynapseError::InvalidArg(format!("{recipe_name}: {reason}")));
        }
        let recipe = self.compile_graph(api, fp)?;
        if let Some(writer) = writer {
            match self.save_recipe(cache, &writer, &recipe) {
                Ok(()) => cache.mark_in_use(recipe_name, &recipe.fingerprint),
                Err(e) if cache.requires_writes() => {
                    return Err(SynapseError::InvalidArg(format!("save recipe {recipe_name}: {e}")));
                }
                Err(e) => eprintln!("[gaudium] save recipe {recipe_name}: {e}"),
            }
        }
        Ok(recipe)
    }

    /// Preparation leaves cache entries evictable. It verifies existing files without
    /// deserializing them and checks the sealed workspace before publishing a new recipe.
    pub fn prepare_cache(
        &self,
        dev: &HpuDevice,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<PreparedDecodeRecipe, SynapseError> {
        use PreparedDecodeRecipe::*;
        let recipe_name = self.recipe_name();
        let cache_error = |e| SynapseError::InvalidArg(format!("recipe cache for {recipe_name}: {e}"));
        let fp = self.fingerprint(driver_version);
        if cache.contains_verified(recipe_name, &fp) {
            return Ok(Cached);
        }
        if !cache.is_enabled() {
            return Err(SynapseError::InvalidArg("recipe cache is disabled".into()));
        }
        let Some(writer) = cache.try_compile_lock(&fp).map_err(cache_error)? else {
            return Ok(Contended);
        };
        if cache.contains_verified(recipe_name, &fp) {
            return Ok(Cached);
        }
        let mut recipe = self.compile_graph(Arc::clone(dev.api()), fp)?;
        recipe.bind_shared_workspace(dev)?;
        self.save_recipe(cache, &writer, &recipe).map_err(cache_error)?;
        Ok(Built)
    }

    fn save_recipe(
        &self,
        cache: &RecipeCache,
        writer: &recipe_cache::CompileLock,
        recipe: &CompiledRecipe,
    ) -> std::io::Result<()> {
        cache.publish(writer, self.recipe_name(), &recipe.fingerprint, |path| {
            let path = CString::new(path.as_os_str().as_encoded_bytes())?;
            let st = unsafe { (recipe.api.syn_recipe_serialize)(recipe.handle, path.as_ptr()) };
            if st == 0 {
                Ok(())
            } else {
                Err(std::io::Error::other(format!("synRecipeSerialize returned {st}")))
            }
        })
    }

    fn compile_graph(&self, api: Arc<SynapseApi>, fp: String) -> Result<CompiledRecipe, SynapseError> {
        let g = self.as_graph();
        let recipe_name = g.recipe_name();
        let placement_since = std::time::SystemTime::now();
        let mut guard = RecipeGuard::new();

        // 2. Cache miss: check GC_KERNEL_PATH before invoking graph compiler so failures are actionable
        if std::env::var("GC_KERNEL_PATH")
            .map(|v| v.trim().is_empty())
            .unwrap_or(true)
        {
            return Err(SynapseError::InvalidArg(
                "GC_KERNEL_PATH is unset; set GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so (plus any custom TPC glue .so)".into(),
            ));
        }

        // Apply compiler settings, construct graph, compile, and DESTROY graph immediately
        let no_persistent_reuse = g.persistent_reuse_off();
        let no_pipeline_mgmt = g.no_pipeline_mgmt();
        let gc_settings = g.gc_settings();
        let use_exp = no_pipeline_mgmt || no_persistent_reuse || !gc_settings.is_empty();
        if use_exp {
            let k = CString::new("ENABLE_EXPERIMENTAL_FLAGS").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if no_pipeline_mgmt {
            let k = CString::new("ENABLE_PIPELINE_MANAGEMENT").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        // extra settings: remember what each one was, so the next compile sees the defaults again
        let mut gc_saved: Vec<(CString, Option<CString>)> = Vec::new();
        for (key, value) in gc_settings {
            let (Ok(k), Ok(v)) = (CString::new(key.as_str()), CString::new(value.as_str())) else {
                continue;
            };
            let mut buf = vec![0u8; 256];
            let st = unsafe {
                (api.syn_configuration_get)(k.as_ptr(), buf.as_mut_ptr().cast(), buf.len() as u64)
            };
            let old = (st == 0)
                .then(|| buf.iter().position(|&b| b == 0).map(|n| buf[..n].to_vec()))
                .flatten()
                .and_then(|b| CString::new(b).ok());
            let st = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
            if st != 0 {
                eprintln!("[gaudium] graph compiler setting {key}={value} was refused (status {st})");
            } else if std::env::var_os("GAUDIUM_GC_TRACE").is_some() {
                eprintln!(
                    "[gaudium] graph compiler setting {key}: {} -> {value} ({recipe_name})",
                    old.as_ref().map(|c| c.to_string_lossy().into_owned()).unwrap_or_else(|| "?".into()),
                );
            }
            gc_saved.push((k, old));
        }
        // after the extra settings, so that none of them (`GAUDIUM_GC_SET`) turns the reuse back on
        // for a graph the verified rule keeps it off for
        if no_persistent_reuse {
            let k = CString::new("ENABLE_PERSISTENT_OUTPUT_REUSE").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        let mut graph: SynGraphHandle = std::ptr::null_mut();
        let compile_result = syn_check("synGraphCreate", unsafe {
            (api.syn_graph_create)(&mut graph, g.device_type() as u32)
        })
        .and_then(|()| {
            let result = self.build_and_compile_graph(&api, graph);
            // Always destroy the graph before doing anything else with the recipe.
            unsafe { (api.syn_graph_destroy)(graph) };
            result
        });

        // Restore compiler toggles if modified
        for (k, old) in gc_saved.iter().rev() {
            if let Some(v) = old {
                let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
            }
        }
        if no_pipeline_mgmt {
            let k = CString::new("ENABLE_PIPELINE_MANAGEMENT").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if no_persistent_reuse {
            let k = CString::new("ENABLE_PERSISTENT_OUTPUT_REUSE").unwrap();
            let v = CString::new("true").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }
        if use_exp {
            let k = CString::new("ENABLE_EXPERIMENTAL_FLAGS").unwrap();
            let v = CString::new("false").unwrap();
            let _ = unsafe { (api.syn_configuration_set)(k.as_ptr(), v.as_ptr()) };
        }

        let handle = compile_result?;
        // `--check-placement`: no workspace tensor of the compiler's inside a kept tensor
        if let Some(dir) = placement::dir() {
            let kept = g.kept_names();
            if let Err(e) =
                placement::check_compiled(dir, recipe_name, &kept, placement_since)
            {
                unsafe {
                    (api.syn_recipe_destroy)(handle);
                }
                return Err(SynapseError::InvalidArg(e));
            }
        }
        guard.compile();

        match CompiledRecipe::from_handle(Arc::clone(&api), handle, guard, recipe_name.to_owned(), fp, false) {
            Ok(recipe) => Ok(recipe),
            Err(e) => {
                unsafe { (api.syn_recipe_destroy)(handle) };
                Err(e)
            }
        }
    }

    /// Loads this graph's recipe from `cache` when it is there (verified file), without ever
    /// invoking the graph compiler: `Ok(None)` on a miss. For recipes that are worth having ready
    /// but not worth a compile now.
    pub fn load_cached(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        self.load_cached_with_hold(api, cache, driver_version, true)
    }

    pub fn load_cached_with_hold(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        driver_version: &str,
        hold: bool,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        self.refuse_failed_build()?;
        self.load_cached_fp(api, cache, &self.fingerprint(driver_version), hold)
    }

    fn load_cached_fp(
        &self,
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        fp: &str,
        hold: bool,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        Self::load_named(api, cache, self.recipe_name(), fp, hold)
    }

    /// Inspect a fingerprint supplied by the graph planner without compiling,
    /// pinning the recipe or changing its recency.
    pub fn cached_workspace(
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        name: &str,
        fp: &str,
    ) -> Result<Option<u64>, SynapseError> {
        Self::load_named(api, cache, name, fp, false).map(|recipe| recipe.map(|r| r.ws_size))
    }

    fn load_named(
        api: &Arc<SynapseApi>,
        cache: &RecipeCache,
        recipe_name: &str,
        fp: &str,
        hold: bool,
    ) -> Result<Option<CompiledRecipe>, SynapseError> {
        if placement::dir().is_some() {
            return Ok(None);
        }
        let Some(cached_path) = (if hold {
            cache.lookup_verified(recipe_name, fp)
        } else {
            cache.lookup_verified_readonly(recipe_name, fp)
        }) else {
            return Ok(None);
        };
        let cpath = CString::new(cached_path.to_string_lossy().as_bytes())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let mut handle: SynRecipeHandle = std::ptr::null_mut();
        // A trim in another process may remove the file after `lookup_verified` checked it: the
        // load then fails and this is a cache miss (the caller compiles), never a partial read.
        let st = unsafe { (api.syn_recipe_deserialize)(&mut handle, cpath.as_ptr()) };
        if st != 0 || handle.is_null() {
            return Ok(None);
        }
        let mut guard = RecipeGuard::new();
        guard.compile();
        CompiledRecipe::from_handle(
            Arc::clone(api),
            handle,
            guard,
            recipe_name.to_owned(),
            fp.to_owned(),
            true,
        )
        .map(Some)
    }

    fn build_and_compile_graph(
        &self,
        api: &SynapseApi,
        graph: SynGraphHandle,
    ) -> Result<SynRecipeHandle, SynapseError> {
        let g = self.as_graph();
        let graph_attrs = g.graph_attrs();
        if !graph_attrs.is_empty() {
            let attrs: Vec<u32> = graph_attrs.iter().map(|&(a, _)| a as u32).collect();
            let vals: Vec<u64> = graph_attrs.iter().map(|&(_, v)| v).collect();
            syn_check("synGraphSetAttribute", unsafe {
                (api.syn_graph_set_attribute)(
                    graph,
                    attrs.as_ptr(),
                    vals.as_ptr(),
                    attrs.len() as u32,
                )
            })?;
        }

        let sections = g.sections();
        let mut sec_handles: Vec<SynSectionHandle> = Vec::with_capacity(sections.len());
        for s in sections {
            let mut sh: SynSectionHandle = std::ptr::null_mut();
            syn_check("synSectionCreate", unsafe {
                (api.syn_section_create)(&mut sh, 0, graph)
            })?;
            syn_check("synSectionSetPersistent", unsafe {
                (api.syn_section_set_persistent)(sh, s.persistent())
            })?;
            if s.rmw() {
                syn_check("synSectionSetRMW", unsafe {
                    (api.syn_section_set_rmw)(sh, true)
                })?;
            }
            sec_handles.push(sh);
        }

        let tensors = g.tensors();
        let mut tensor_handles: Vec<SynTensor> = Vec::with_capacity(tensors.len());
        for t in tensors {
            if t.dims().is_empty() || t.dims().len() > HABANA_DIM_MAX {
                return Err(SynapseError::InvalidArg(format!(
                    "tensor {} invalid rank {}",
                    t.name(),
                    t.dims().len()
                )));
            }
            let cname = CString::new(t.name())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let mut th: SynTensor = std::ptr::null_mut();
            syn_check("synTensorHandleCreate", unsafe {
                (api.syn_tensor_handle_create)(&mut th, graph, t.tensor_type() as u32, cname.as_ptr())
            })?;

            let mut geom = SynTensorGeometry {
                sizes: [0; HABANA_DIM_MAX],
                dims: t.dims().len() as u32,
            };
            for (i, &d) in t.dims().iter().enumerate() {
                geom.sizes[i] = d;
            }
            syn_check("synTensorSetGeometry", unsafe {
                (api.syn_tensor_set_geometry)(th, &geom, SynGeometryType::MaxSizes as u32)
            })?;

            syn_check("synTensorSetDeviceDataType", unsafe {
                (api.syn_tensor_set_device_data_type)(th, t.dtype() as u32)
            })?;

            syn_check("synTensorSetAllowPermutation", unsafe {
                (api.syn_tensor_set_allow_permutation)(th, i8::from(t.allow_permutation()))
            })?;

            if let Some((sid, off)) = t.section() {
                syn_check("synTensorAssignToSection", unsafe {
                    (api.syn_tensor_assign_to_section)(th, sec_handles[sid.0], off)
                })?;
            }
            tensor_handles.push(th);
        }

        let nodes = g.nodes();
        let mut node_ids: Vec<SynNodeId> = Vec::with_capacity(nodes.len());
        for n in nodes {
            let cguid = CString::new(n.guid())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let cname = CString::new(n.name())
                .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
            let ins: Vec<SynTensor> = n.inputs().iter().map(|i| tensor_handles[i.0]).collect();
            let outs: Vec<SynTensor> = n.outputs().iter().map(|o| tensor_handles[o.0]).collect();
            let mut nid: SynNodeId = 0;
            let params = n.params();
            let p_ptr = if params.is_empty() {
                std::ptr::null()
            } else {
                params.as_ptr() as *const std::ffi::c_void
            };
            syn_check("synNodeCreateWithId", unsafe {
                (api.syn_node_create_with_id)(
                    graph,
                    ins.as_ptr(),
                    outs.as_ptr(),
                    ins.len() as u32,
                    outs.len() as u32,
                    p_ptr,
                    params.len() as std::ffi::c_uint,
                    cguid.as_ptr(),
                    cname.as_ptr(),
                    &mut nid,
                    std::ptr::null(),
                    std::ptr::null(),
                )
            })?;
            node_ids.push(nid);
        }

        let orders = g.node_exec_orders();
        if g.user_exec_group().is_some() || !orders.is_empty() {
            let set = api.syn_node_set_user_programmability.ok_or_else(|| {
                SynapseError::InvalidArg(
                    "this SDK has no synNodeSetUserProgrammability (user execution order)".into(),
                )
            })?;
            let whole = g
                .user_exec_group()
                .into_iter()
                .flat_map(|group| (0..node_ids.len()).map(move |i| (NodeId(i), group, i as u32)));
            for (node, group, index) in whole.chain(orders.iter().copied()) {
                let order = SynUserExecOrder {
                    group_id: group,
                    execution_ordered_index: index,
                };
                let up = SynUserProgrammability {
                    user_exec_order: &order,
                    user_bundling: std::ptr::null(),
                };
                syn_check("synNodeSetUserProgrammability", unsafe {
                    set(graph, node_ids[node.0], &up)
                })?;
            }
        }

        for &(blocking, blocked) in g.deps() {
            let b0 = node_ids[blocking.0];
            let b1 = node_ids[blocked.0];
            syn_check("synNodeDependencySet", unsafe {
                (api.syn_node_dependency_set)(graph, &b0, &b1, 1, 1)
            })?;
        }
        for (blk, bld) in g.dep_groups() {
            let b0: Vec<SynNodeId> = blk.iter().map(|n| node_ids[n.0]).collect();
            let b1: Vec<SynNodeId> = bld.iter().map(|n| node_ids[n.0]).collect();
            syn_check("synNodeDependencySet", unsafe {
                (api.syn_node_dependency_set)(
                    graph,
                    b0.as_ptr(),
                    b1.as_ptr(),
                    b0.len() as u32,
                    b1.len() as u32,
                )
            })?;
        }

        let cname = CString::new(g.recipe_name())
            .map_err(|e| SynapseError::InvalidArg(e.to_string()))?;
        let mut recipe: SynRecipeHandle = std::ptr::null_mut();
        // the live record shows this compile while it runs (`busy`): a card-lock watchdog stops
        // an engine whose one compile runs far past any real one
        let busy = crate::live_report::busy(format!("compile recipe {}", g.recipe_name()));
        let compile_st = unsafe {
            (api.syn_graph_compile)(&mut recipe, graph, cname.as_ptr(), std::ptr::null())
        };
        drop(busy);

        // Clean up temporary tensor and section handles before returning (graph itself is destroyed by caller)
        for th in tensor_handles {
            unsafe {
                (api.syn_tensor_destroy)(th);
            }
        }
        for sh in sec_handles {
            unsafe {
                (api.syn_section_destroy)(sh);
            }
        }

        syn_check("synGraphCompile", compile_st)?;
        Ok(recipe)
    }
}
