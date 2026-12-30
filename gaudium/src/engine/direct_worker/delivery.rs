//! Runs the next block while the results of the last one are delivered.
//!
//! A worker can verify the successor while the previous block's readouts
//! run on staged rows. The parent alone decides when to display proposals.
use super::{InsightTap, Remote};
use crate::engine::insight::direct::Delivery;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Remote {
    pub(crate) fn while_delivering<T>(
        &self,
        pending: Delivery<'_>,
        ids: &[i32],
        drafted: u64,
        insight: Option<&InsightTap>,
        compute: impl FnOnce(&Sender<Vec<u32>>) -> Result<T>,
    ) -> Result<Option<T>> {
        while_delivering(
            move || {
                pending.finish()?;
                self.block(ids, drafted, insight).map_err(|e| e.to_string())
            },
            |inputs| self.preview(inputs),
            compute,
        )
    }
}

use std::sync::mpsc::{channel, Sender};

// TODO(rusty-bends-overhaul): only the compute owner touches the DAG.
// The reader publishes its pending block first and waits for the parent's
// acknowledgment before sending a new preview. At most one drained result
// can be discarded, and no reader outlives the step or its staging buffer.
fn while_delivering<T>(
    deliver: impl FnOnce() -> std::result::Result<bool, String> + Send,
    preview: impl FnOnce(&[u32]) -> std::io::Result<()> + Send,
    compute: impl FnOnce(&Sender<Vec<u32>>) -> Result<T>,
) -> Result<Option<T>> {
    crate::threads::scope_result(|scope| {
        let (send, receive) = channel::<Vec<u32>>();
        let builder = std::thread::Builder::new().name("direct-readouts".into());
        let reader = crate::threads::spawn_scoped_on(builder, scope, move || -> std::result::Result<bool, String> {
            if deliver()? {
                return Ok(true);
            }
            if let Ok(ids) = crate::threads::recv(&receive) {
                preview(&ids).map_err(|e| e.to_string())?;
            }
            Ok(false)
        })?;
        // Unblock a waiting reader on K=0 and also when the drafter
        // fails. Always join before propagating either error.
        let result = compute(&send);
        drop(send);
        let stop = crate::threads::wait(reader)
            .map_err(|_| "Direct readout thread panicked")??;
        let result = result?;
        Ok((!stop).then_some(result))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn overlap_orders_the_ack_and_preview_and_drains_before_the_next_block() -> Result<()> {
        use std::sync::{
            atomic::{AtomicUsize, Ordering::SeqCst},
            Barrier,
        };
        let phase = AtomicUsize::new(0);
        let ready = Barrier::new(2);
        let result = while_delivering(
            || {
                ready.wait();
                assert_eq!(phase.swap(2, SeqCst), 1);
                Ok(false)
            },
            |inputs| {
                assert_eq!(inputs, [10, 11]);
                assert_eq!(phase.swap(3, SeqCst), 2);
                Ok(())
            },
            |tx| {
                tx.send(vec![10, 11])?;
                assert_eq!(phase.swap(1, SeqCst), 0);
                ready.wait();
                Ok(42)
            },
        )?;
        assert_eq!(phase.load(SeqCst), 3);
        assert_eq!(result, Some(42));
        Ok(())
    }

    #[test]
    fn cancellation_discards_the_successor_and_suppresses_its_preview() -> Result<()> {
        use std::sync::Barrier;
        let queued = Barrier::new(2);
        let result = while_delivering(
            || {
                queued.wait();
                Ok(true)
            },
            |_| panic!("unacknowledged preview"),
            |tx| {
                tx.send(vec![8, 9])?;
                queued.wait();
                Ok(123)
            },
        )?;
        assert_eq!(result, None);
        Ok(())
    }

    #[test]
    fn reader_and_compute_failures_propagate_even_at_cancel_or_no_preview() {
        let unwritten = |_: &[u32]| panic!("no preview on K=0");
        assert_eq!(
            while_delivering(|| Ok(false), unwritten, |_| Ok(8)).unwrap(),
            Some(8)
        );
        for stop in [false, true] {
            let err = while_delivering::<()>(|| Ok(stop), unwritten, |_| Err("compute".into()))
                .unwrap_err();
            assert_eq!(err.to_string(), "compute");
        }
        let err = while_delivering(|| Err("probe".into()), unwritten, |_| Ok(42)).unwrap_err();
        assert_eq!(err.to_string(), "probe");
        let err = while_delivering(
            || Ok(false),
            |_| Err(std::io::Error::other("preview")),
            |tx| {
                tx.send(vec![1, 2])?;
                Ok(1)
            },
        )
        .unwrap_err();
        assert_eq!(err.to_string(), "preview");
    }
}
