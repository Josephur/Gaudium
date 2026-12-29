//! SynapseAI recipe compiler, deterministic recipe fingerprinter, immediate `synGraphDestroy`
//! enforcement, and checked launcher layered over the pure neutral graph description in
//! [`gaudium_base::graph`].
//!
//! Pure graph construction, tensor views, typed operator parameters, and structural validation
//! live in `gaudium_base::graph`. This module adds only Synapse recipe compilation, caching,
//! fingerprinting, and launch runtime methods on its thin [`GraphBuilder`] wrapper.

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedDecodeRecipe {
    Cached,
    Built,
    Contended,
}

#[cfg(test)]
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
#[cfg(test)]
use std::sync::Arc;

#[cfg(test)]
use crate::core::lifecycle::RecipeGuard;
use crate::synapse::ffi::SynapseError;
#[cfg(test)]
use crate::synapse::ffi::SynRecipeHandle;
#[cfg(test)]
use crate::synapse::recipe_cache::RecipeCache;

mod compile;
mod recipe;

#[cfg(test)]
mod tests;

pub use gaudium_base::graph::{
    NodeId, NodeIoView, PersistentPlace, SectionId, TensorId, TensorView,
};
pub use recipe::{
    load_cached_parallel, load_cached_parallel_held, recipe_load_threads, CachedRecipe,
    CompiledRecipe, PreparedLaunch,
};

/// Synapse recipe-compilation wrapper around the neutral [`gaudium_base::graph::GraphBuilder`].
///
/// Derefs transparently to the neutral graph IR for construction and inspection, while isolating
/// Synapse recipe fingerprinting, cache lookup, `synGraphCompile`, and `synGraphDestroy` in
/// `gaudium-card`.
#[derive(Debug, Clone)]
pub struct GraphBuilder(gaudium_base::graph::GraphBuilder);

impl GraphBuilder {
    pub fn new(recipe_name: impl Into<String>) -> Self {
        Self(gaudium_base::graph::GraphBuilder::new(recipe_name))
    }

    /// Wraps an already constructed neutral graph description for Synapse recipe compilation.
    pub fn from_graph(graph: gaudium_base::graph::GraphBuilder) -> Self {
        Self(graph)
    }

    /// Unwraps the underlying device-independent neutral graph description.
    pub fn into_graph(self) -> gaudium_base::graph::GraphBuilder {
        self.0
    }

    /// Borrows the underlying device-independent neutral graph description.
    pub fn as_graph(&self) -> &gaudium_base::graph::GraphBuilder {
        &self.0
    }

    /// Mutably borrows the underlying device-independent neutral graph description.
    pub fn as_graph_mut(&mut self) -> &mut gaudium_base::graph::GraphBuilder {
        &mut self.0
    }

    pub(super) fn refuse_failed_build(&self) -> Result<(), SynapseError> {
        self.0.validate_build().map_err(SynapseError::InvalidArg)
    }
}

impl Deref for GraphBuilder {
    type Target = gaudium_base::graph::GraphBuilder;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl DerefMut for GraphBuilder {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

impl From<gaudium_base::graph::GraphBuilder> for GraphBuilder {
    fn from(graph: gaudium_base::graph::GraphBuilder) -> Self {
        Self(graph)
    }
}

impl From<GraphBuilder> for gaudium_base::graph::GraphBuilder {
    fn from(gb: GraphBuilder) -> Self {
        gb.0
    }
}

impl AsRef<gaudium_base::graph::GraphBuilder> for GraphBuilder {
    fn as_ref(&self) -> &gaudium_base::graph::GraphBuilder {
        &self.0
    }
}

impl AsMut<gaudium_base::graph::GraphBuilder> for GraphBuilder {
    fn as_mut(&mut self) -> &mut gaudium_base::graph::GraphBuilder {
        &mut self.0
    }
}
