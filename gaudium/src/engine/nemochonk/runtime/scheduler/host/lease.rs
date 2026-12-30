//! Holds a kept prompt in host memory while somebody reads it.
//!
//! A host read pin lasts through the last file block or concurrent restore.
use super::*;

#[derive(Debug)]
pub(super) struct Lease {
    pub shared: Arc<SharedCache>,
    id: u64,
    body: *const u8,
    pub layout: Layout,
    pub sum: u64,
    pub valid: usize,
    pub ids: Arc<Vec<i32>>,
}

// SAFETY: begin_read pins the immutable row mapping against eviction and
// modification. Only the final Arc releases that read, under the cache lock.
unsafe impl Send for Lease {}
unsafe impl Sync for Lease {}

impl Lease {
    // TODO(rusty-bends-overhaul): a pinned lease covers exactly one checked row block, released once on every exit.
    pub(super) fn pin(
        shared: &Arc<SharedCache>,
        store: &mut HostCache,
        id: u64,
        layout: &Layout,
        ids: &[i32],
        valid: usize,
    ) -> Option<Arc<Self>> {
        let sum = store
            .copy_out(id, ids, &[], 1, Some(0), 0, &mut [])
            .ok()??;
        store.snapshot_body(id, layout.total)?;
        let view = store.begin_read(id, 1)?;
        Some(Arc::new(Self {
            shared: shared.clone(),
            id,
            body: view.rows[0],
            sum,
            valid,
            layout: layout.clone(),
            ids: Arc::new(view.tokens),
        }))
    }

    pub(super) fn bytes(&self) -> &[u8] {
        // SAFETY: snapshot_body checked this exact length before begin_read
        // under the same lock. The read pin outlives every borrow of self.
        unsafe { std::slice::from_raw_parts(self.body, self.layout.total as usize) }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        let mut store = self.shared.inner.lock().unwrap_or_else(|e| e.into_inner());
        store.end_read(self.id, true);
        self.shared.publish(&store);
    }
}
