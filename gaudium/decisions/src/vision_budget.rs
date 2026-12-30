//! Images and video in a request: allowed sources, sizes, pixel budgets and frames.

/// Where the bytes of an image, a frame or an animation come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaSource {
    MsInline,
    MsRemote,
}

/// Inline bytes (base64, a data: URL) are always taken. Anything the server would have to fetch
/// is taken only when the operator allowed it.
#[inline]
pub fn media_source_allowed(s: MediaSource, allow_remote: bool) -> bool {
    match s {
        MediaSource::MsInline => true,
        MediaSource::MsRemote => allow_remote,
    }
}

/// The drafter a served model decodes with.
///   VdNone       plain decode (no drafter)
///   VdDSpine     a DSpine block drafter
///   VdBlock      a DFlash2 block drafter of a dense Qwen3.5 / 3.8 model
///   VdMtp        the own MTP head of a dense Qwen3.5 / 3.8 model
///   VdMtpMoe     the own MTP head of a mixture-of-experts Qwen3.5 / 3.6 model
///   VdBlockMoe   a DFlash2 block drafter of a mixture-of-experts Qwen3.5 / 3.6 model
///   VdBlockQwen4    a DFlash2 block drafter of a Qwen4-MoE model
///   VdMtpQwen4      the own MTP head of a Qwen4-MoE model
///   VdBlockMtpQwen4 a DFlash2 block drafter with native MTP gate of a Qwen4-MoE model
///   VdStates     a block drafter that takes its context from the target model's hidden states
///                (Inkling 2's own drafter)
///   VdAssistant  a Gemma 4 model's own `-assistant` drafter checkpoint
///   VdOther      any other pairing of a drafter and a model family
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisDrafter {
    VdNone,
    VdDSpine,
    VdBlock,
    VdMtp,
    VdStates,
    VdMtpMoe,
    VdBlockMoe,
    VdBlockQwen4,
    VdMtpQwen4,
    VdBlockMtpQwen4,
    VdAssistant,
    VdOther,
}

/// Whether a model with this drafter may be loaded with its vision tower. Plain decode is the
/// exactness reference and always may. A drafter may once it reads vision embeddings (never
/// image-pad embeddings) at image positions AND has passed the vision regression suite on the card
/// (`gaudium --vision-suite`): today the DSpine block drafter of a dense model, the DFlash2 block
/// drafter and the MTP head of a dense or mixture-of-experts model, whose context is the target
/// model's hidden states or which embeds the image's own rows (`engine/mtp.rs`), Inkling 2's own drafter (`VdStates`), and Gemma 4's `-assistant` drafter
/// (`VdAssistant`: it embeds no prompt row, it reads the target's hidden state and keys only; token-
/// identical to K=0 with images on the card, its suite rows are in the suite file). A pairing this
/// table does not know (a Gemma 4 block drafter among them) is always served text only.
#[inline]
pub fn vis_drafter_ok(d: VisDrafter) -> bool {
    match d {
        VisDrafter::VdNone => true,
        VisDrafter::VdDSpine => true,
        VisDrafter::VdBlock => true,
        VisDrafter::VdMtp => true,
        VisDrafter::VdStates => true,
        VisDrafter::VdMtpMoe => true,
        VisDrafter::VdBlockMoe => true,
        VisDrafter::VdBlockQwen4 => true,
        VisDrafter::VdMtpQwen4 => true,
        VisDrafter::VdBlockMtpQwen4 => true,
        VisDrafter::VdAssistant => true,
        VisDrafter::VdOther => false,
    }
}

/// An encoded file: not empty and within the byte limit.
#[inline]
pub fn media_bytes_ok(bytes: u64, max_bytes: u64) -> bool {
    ((((bytes) > (0_u64))) && (((bytes) <= (max_bytes))))
}

/// A canvas read from a file header: both sides positive, the area within the pixel limit.
/// The area test is h <= max_pixels / w (w > 0 here), the same as w * h <= max_pixels for whole
/// numbers, written so that no header size can overflow it.
#[inline]
pub fn media_canvas_ok(w: u64, h: u64, max_pixels: u64) -> bool {
    ((((((w) > (0_u64))) && (((h) > (0_u64))))) && (((h) <= ({ let __a = max_pixels; let __b = w; if __b == 0_u64 { 0_u64 } else { __a / __b } }))))
}

/// Media items (images + videos) of one request against the request limit.
#[inline]
pub fn media_count_ok(count: u64, max_items: u64) -> bool {
    ((count) <= (max_items))
}

/// Pixel cap of one image: the model's own cap, lowered to the largest image the tower holds.
#[inline]
pub fn vis_pixel_cap(model_max_pixels: u64, tower_patches: u64, patch_pixels: u64) -> u64 {
    (model_max_pixels).min((tower_patches).checked_mul(patch_pixels).expect("a number past 64 bits"))
}

/// Pixel budget of a whole video (all kept frames together): the model's own budget, lowered so
/// that no single frame exceeds the per-frame cap.
#[inline]
pub fn vid_pixel_budget(model_max_pixels: u64, frames: u64, frame_cap: u64) -> u64 {
    (model_max_pixels).min((frames).checked_mul(frame_cap).expect("a number past 64 bits"))
}

/// Pixel budget of a whole video that keeps its tokens inside `rows_left` embedding rows:
/// `kept` frames in `groups` temporal patches, one token per `cell_pixels` pixels of a patch
/// (0 for a video without temporal patches).
#[inline]
pub fn vid_rows_pixel_budget(rows_left: u64, kept: u64, groups: u64, cell_pixels: u64) -> u64 {
    { let __a = ((rows_left).checked_mul(cell_pixels).expect("a number past 64 bits")).checked_mul(kept).expect("a number past 64 bits"); let __b = groups; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// A resized patch grid against the tower's largest image.
#[inline]
pub fn vis_grid_fits(grid_h: u64, grid_w: u64, tower_patches: u64) -> bool {
    (((grid_h).checked_mul(grid_w).expect("a number past 64 bits")) <= (tower_patches))
}

/// Decoder tokens of a patch grid under an m x m merger (0 for a zero merge size).
#[inline]
pub fn vis_grid_tokens(grid_h: u64, grid_w: u64, merge: u64) -> u64 {
    ({ let __a = grid_h; let __b = merge; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul({ let __a = grid_w; let __b = merge; if __b == 0_u64 { 0_u64 } else { __a / __b } }).expect("a number past 64 bits")
}

/// Image tokens the server plans for per request: never more than the context can hold.
#[inline]
pub fn vis_token_cap(configured: u64, ctx_tokens: u64) -> u64 {
    (configured).min(ctx_tokens)
}

/// `add` more rows fit behind `used` rows of a buffer of `cap` rows.
#[inline]
pub fn vis_rows_fit(used: u64, add: u64, cap: u64) -> bool {
    (((used).checked_add(add).expect("a number past 64 bits")) <= (cap))
}

/// Rows in use after taking `add` (the caller refuses the request when they do not fit; the
/// count itself never leaves the buffer).
#[inline]
pub fn vis_rows_take(used: u64, add: u64, cap: u64) -> u64 {
    ((used).checked_add(add).expect("a number past 64 bits")).min(cap)
}

/// Rows still free.
#[inline]
pub fn vis_rows_left(used: u64, cap: u64) -> u64 {
    (cap).saturating_sub(used)
}

/// Frames kept from a video of `total` frames: the count its duration asks for (`by_rate`),
/// raised to the model's minimum, then held to the model's maximum and to the frames there are.
#[inline]
pub fn vid_keep_count(by_rate: u64, min_frames: u64, max_frames: u64, total: u64) -> u64 {
    (max_frames).min((total).min((by_rate).max(min_frames)))
}

/// A sampled frame index held inside the video.
#[inline]
pub fn vid_frame_index(raw: u64, total: u64) -> u64 {
    (raw).min((total).saturating_sub(1_u64))
}

/// Temporal patches of `frames` frames, `temporal` frames each (the last one padded).
#[inline]
pub fn vid_groups(frames: u64, temporal: u64) -> u64 {
    { let __a = (frames).checked_add((temporal).saturating_sub(1_u64)).expect("a number past 64 bits"); let __b = temporal; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// The frame shown in place `slot` of temporal patch `group`: past the end, the last frame again.
#[inline]
pub fn vid_group_frame(group: u64, slot: u64, temporal: u64, frames: u64) -> u64 {
    (((group).checked_mul(temporal).expect("a number past 64 bits")).checked_add(slot).expect("a number past 64 bits")).min((frames).saturating_sub(1_u64))
}

/// Index `i` of an axis of `n` entries, mirrored.
#[inline]
pub fn orient_mirror(i: u64, n: u64) -> u64 {
    ((n).saturating_sub(1_u64)).saturating_sub(i)
}

/// First slot of the run.
#[inline]
pub(crate) fn vis_run_from(start: u64, lo: u64, shift: u64) -> u64 {
    (start).max((shift).checked_add(lo).expect("a number past 64 bits"))
}

/// End of the run (one past its last slot).
#[inline]
pub(crate) fn vis_run_to(start: u64, len: u64, hi: u64, shift: u64) -> u64 {
    ((start).checked_add(len).expect("a number past 64 bits")).min((shift).checked_add(hi).expect("a number past 64 bits"))
}

/// Rows of the run (0: the tile takes nothing from this image).
#[inline]
pub fn vis_run_rows(start: u64, len: u64, lo: u64, hi: u64, shift: u64) -> u64 {
    (vis_run_to(start, len, hi, shift)).saturating_sub(vis_run_from(start, lo, shift))
}

/// The run's first slot; an empty run sits at its end, so it never points past the tile.
#[inline]
pub(crate) fn vis_run_first(start: u64, len: u64, lo: u64, hi: u64, shift: u64) -> u64 {
    (vis_run_from(start, lo, shift)).min(vis_run_to(start, len, hi, shift))
}

/// Tile row (0 = row lo) that embeds the run's first slot.
#[inline]
pub fn vis_run_tile_row(start: u64, len: u64, lo: u64, hi: u64, shift: u64) -> u64 {
    (vis_run_first(start, len, lo, hi, shift)).saturating_sub((shift).checked_add(lo).expect("a number past 64 bits"))
}

/// The run's first slot as a row of the image's own embeddings (0 = the image's first token).
#[inline]
pub fn vis_run_emb_off(start: u64, len: u64, lo: u64, hi: u64, shift: u64) -> u64 {
    (vis_run_first(start, len, lo, hi, shift)).saturating_sub(start)
}

/// Image tokens of one request: the tokens counted so far plus one more image's.
#[inline]
pub fn vis_request_tokens(counted: u64, image: u64) -> u64 {
    (counted).checked_add(image).expect("a number past 64 bits")
}

/// The tower of a run with several image requests is planned for its largest image and for the
/// request holding the most image tokens: the plan so far, raised to one more request's or
/// image's need.
#[inline]
pub fn vis_plan_raise(planned: u64, need: u64) -> u64 {
    (planned).max(need)
}
