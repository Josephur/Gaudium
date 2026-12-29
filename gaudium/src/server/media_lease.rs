//! Borrow the resident model's device for a hardware media decode. The
//! request has already checked the container, token budget and card turn.

use super::{
    tokenize_prompt_with_media, AppState, ChatPrompt, DecodePass, Lifecycle, RequestMedia,
};
use crate::media::MediaRuntime;
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Duration;

/// Held while a request's media is on the decoder cores, by the request that has the card's turn or
/// by one that still waits for it. Whoever needs `card_op` too takes that first.
static DECODING: Mutex<()> = Mutex::new(());

/// The decoder for one request, or `None` when nobody waits for that request any more.
fn decoder_turn(gone: &dyn Fn() -> bool) -> Option<MutexGuard<'static, ()>> {
    loop {
        match DECODING.try_lock() {
            Ok(g) => return Some(g),
            Err(TryLockError::Poisoned(p)) => return Some(p.into_inner()),
            Err(TryLockError::WouldBlock) if gone() => return None,
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

struct Binding<'a>(&'a Mutex<MediaRuntime>);

impl<'a> Binding<'a> {
    // TODO(rusty-bends-overhaul): A codec borrows exactly one live device
    // with a representable id. Never convert an invalid id to a new open.
    fn attach(media: &'a Mutex<MediaRuntime>, id: Option<u32>, direct: bool) -> Result<Self, String> {
        let mut rt = media.lock().unwrap();
        if rt.is_bound() {
            return Err("media decoder already bound".into());
        }
        if direct {
            rt.borrow_cores()?;
        } else {
            let id = id.ok_or("hardware media decode requires a resident Synapse device")?;
            i32::try_from(id).map_err(|_| "invalid media device id")?;
            rt.set_shared_device_id(Some(id));
        }
        Ok(Self(media))
    }
}

impl Drop for Binding<'_> {
    fn drop(&mut self) {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .unbind();
        // The media library operates independently of the Direct SDK.
        crate::signals::reassert();
    }
}

// TODO(rusty-bends-overhaul): The materialized inputs must agree with
// admission, including prompt positions and tower budgets.
fn confirm(
    admitted: (&[i32], &RequestMedia),
    actual: (&[i32], &RequestMedia),
) -> Result<(), String> {
    if actual.0 != admitted.0 || !admitted.1.matches_pixels(actual.1) {
        return Err("decoded media differs from the admitted prompt or tower sizes".into());
    }
    Ok(())
}

impl AppState {
    /// Decodes a request's media. An error comes with its HTTP status: 503 when the card or the
    /// model is the reason, 400 when the media is. `gone` tells that nobody waits
    /// for the request any more, which ends the work.
    pub(super) fn decode_on_resident(
        &self,
        idx: usize,
        prompt: &ChatPrompt,
        ids: &[i32],
        sizes: &RequestMedia,
        gone: &dyn Fn() -> bool,
    ) -> Result<RequestMedia, (u16, String)> {
        let busy = |e: String| (503, e);
        // Hold the same exclusion as generation and park. Release the slot
        // mutex promptly so status and cancellation remain responsive.
        let _op = self.card_op.lock().unwrap();
        let id = {
            let slot = self.slot.lock().unwrap();
            if slot.lifecycle != Lifecycle::Ready(idx) || slot.resident_idx != Some(idx) {
                return Err(busy("model is no longer resident for media decode".into()));
            }
            slot.engine.as_ref().and_then(|e| e.media_device_id())
        };
        let _turn = decoder_turn(gone).ok_or_else(|| busy("the request was cancelled".into()))?;
        let _binding = Binding::attach(&self.media, id, self.is_direct(idx)).map_err(busy)?;
        self.decode_bound(idx, prompt, ids, sizes, gone, "in")
    }

    /// [`Self::decode_on_resident`] for a request that does not have the card's turn yet: the
    /// decoder cores work beside the engines that write another reply. `None` when it has to wait
    /// for its turn: the model is not loaded, it does not lend its cores this way, or its card is
    /// being closed.
    // TODO(rusty-bends-overhaul): takes neither the card's turn nor `card_op`, so it never holds up
    // a reply, and a model being closed waits for at most one picture.
    pub(super) fn decode_beside(
        &self,
        idx: usize,
        prompt: &ChatPrompt,
        ids: &[i32],
        sizes: &RequestMedia,
        gone: &dyn Fn() -> bool,
    ) -> Result<Option<RequestMedia>, (u16, String)> {
        let here = || self.slot.lock().unwrap().resident_idx == Some(idx);
        if !self.is_direct(idx) || !here() {
            return Ok(None);
        }
        let Some(_turn) = decoder_turn(gone) else { return Ok(None) };
        let Ok(_binding) = Binding::attach(&self.media, None, true) else { return Ok(None) };
        match self.decode_bound(idx, prompt, ids, sizes, gone, "before") {
            Ok(pixels) => Ok(Some(pixels)),
            Err((400, e)) => Err((400, e)),
            Err(_) => Ok(None),
        }
    }

    /// Decodes with the decoder that is bound to the resident model's card.
    fn decode_bound(
        &self,
        idx: usize,
        prompt: &ChatPrompt,
        ids: &[i32],
        sizes: &RequestMedia,
        gone: &dyn Fn() -> bool,
        when: &str,
    ) -> Result<RequestMedia, (u16, String)> {
        let busy = |e: String| (503, e);
        let (actual, pixels, _) = tokenize_prompt_with_media(
            &self.models[idx],
            prompt,
            true,
            Some(DecodePass::Routed(&self.media, gone)),
        )
        .map_err(|e| (if self.media.lock().unwrap().card_failed() { 503 } else { 400 }, e))?;
        let pixels = pixels.ok_or_else(|| busy("missing media after hardware decode".into()))?;
        confirm((ids, sizes), (&actual, &pixels)).map_err(busy)?;
        if self.cfg.verbose {
            crate::log_behind!(
                "[server] media prepared on the resident model's card {when} its turn, {} tower inputs, {:.0} ms",
                pixels.counts().inputs,
                pixels.host_ms
            );
        }
        Ok(pixels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_request_at_a_time_decodes_and_a_cancelled_one_stops_waiting() {
        let first = decoder_turn(&|| false).unwrap();
        assert!(decoder_turn(&|| true).is_none());
        std::thread::scope(|s| {
            let next = s.spawn(|| decoder_turn(&|| false).is_some());
            std::thread::sleep(Duration::from_millis(20));
            assert!(!next.is_finished());
            drop(first);
            assert!(next.join().unwrap());
        });
    }

    #[test]
    fn device_binding_is_exclusive_and_clears_on_error() {
        let cfg = crate::media::VdecConfig {
            mode: crate::verified::VdecMode::VdecModeCpu,
            ..Default::default()
        };
        let rt = Mutex::new(MediaRuntime::init(&cfg, Some(0), 32).unwrap());
        assert!(Binding::attach(&rt, None, false).is_err());
        // no Direct worker has a card open here
        assert!(Binding::attach(&rt, None, true).is_err());
        assert!(Binding::attach(&rt, Some(u32::MAX), false).is_err());
        assert_eq!(rt.lock().unwrap().shared_syn_device_id, None);
        let failed_decode = || -> Result<(), String> {
            let _binding = Binding::attach(&rt, Some(0), false)?;
            assert!(Binding::attach(&rt, Some(1), false).is_err());
            assert_eq!(
                rt.lock().unwrap().session_options().shared_syn_device_id,
                Some(0)
            );
            Err("decode failed".into())
        };
        assert_eq!(failed_decode().unwrap_err(), "decode failed");
        assert_eq!(rt.lock().unwrap().shared_syn_device_id, None);
        drop(Binding::attach(&rt, Some(1), false).unwrap());
        assert_eq!(rt.lock().unwrap().shared_syn_device_id, None);
    }

    #[test]
    fn materialization_may_not_change_tokens_or_media_budgets() {
        use crate::vision::media::MediaItem;
        use crate::vision::preprocess::PreparedImage;
        let image = |h, w, pixels| RequestMedia {
            items: vec![MediaItem::Image(PreparedImage {
                src_width: w * 16,
                src_height: h * 16,
                width: w * 16,
                height: h * 16,
                grid_h: h,
                grid_w: w,
                row_len: 1,
                merge: 2,
                pixels,
            })],
            ..Default::default()
        };
        let sizes = image(2, 4, Vec::new());
        let pixels = image(2, 4, vec![0; 8]);
        let expected = (&[5, 6][..], &sizes);
        assert!(confirm(expected, (&[5, 6], &pixels)).is_ok());
        assert!(confirm(expected, (&[5, 7], &pixels)).is_err());
        assert!(confirm(expected, expected).is_err());
        let transposed = image(4, 2, vec![0; 8]);
        assert_eq!(sizes.counts(), transposed.counts());
        assert!(confirm(expected, (&[5, 6], &transposed)).is_err());
    }
}
