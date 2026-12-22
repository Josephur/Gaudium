//! The decoder's prefill recipes a request launches, and `--build-cache` (child module of
//! `gemma4`).
//!
//! A load compiles the recipes every request needs (the readout head, the first decode step, the
//! drafter's first steps, the image path at its largest size). Other recipes depend on a
//! request: the rows of its last prefill tile, the tiles that hold image rows, the units of
//! two-way image blocks, the chunk count its context reaches, the patch count of each image.
//! They compile on first use. The prefill picks them through the functions below, and so does
//! `--build-cache`, which compiles them for the requests on its command line without the card.

use std::collections::BTreeSet;

use super::units::{plan_unit, split_tiles, text_tile_at, Tile, VisLoad, VisRecipe};
use super::vision::graphs::build_embed_vis_graph;
use super::vision::run::G4Vision;
use super::*;
use crate::engine::BuildRequest;
use crate::verified::{g4u_embed_image, g4u_layer_plain, ikv_feat_row};

/// A recipe of the decoder's prefill, by kind and tile rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum PfRecipe {
    /// The embedding stage of a text tile.
    Embed(u64),
    /// The final norm over the last tile.
    Final(u64),
    /// A layer kind's recipe: `(kind, rows, chunks a global layer reads)`.
    Layer(G4LayerKind, u64, u64),
    /// The image path's decoder recipes (the embedding of image rows, the two-way sliding layer
    /// and its key write).
    Vis(VisRecipe, u64),
}

/// The key a load keeps a layer recipe under: a sliding layer reads no global chunks, so one
/// recipe serves every chunk count.
pub(super) fn layer_key(kind: G4LayerKind, t: u64, nch: u64) -> (G4LayerKind, u64, u64) {
    (kind, t, if kind.is_global() { nch } else { 0 })
}

impl PfRecipe {
    /// The key a load keeps the recipe under (`layer_key` for a layer).
    fn key(self) -> Self {
        match self {
            Self::Layer(kind, t, nch) => {
                let (k, t, n) = layer_key(kind, t, nch);
                Self::Layer(k, t, n)
            }
            r => r,
        }
    }
}

/// Chunks of the global caches a prefill tile that ends at row `end` reads (the verified
/// `g4u_tile_chunks`: the chunks of its keys, at least one, at most the cache's).
pub(super) fn tile_chunks(end: u64, max_chunks: u64) -> u64 {
    crate::verified::g4u_tile_chunks(end, G4_CHUNK, max_chunks)
}

/// The embedding stage of a tile of `t` rows: the image one when it holds image rows (the
/// verified `g4u_embed_image`).
pub(super) fn embed_recipe(has_img: bool, t: u64) -> PfRecipe {
    if g4u_embed_image(has_img) {
        PfRecipe::Vis(VisRecipe::Embed, t)
    } else {
        PfRecipe::Embed(t)
    }
}

/// Whether a layer of kind `kind` in a unit runs the plain layer recipe (the verified
/// `g4u_layer_plain`); otherwise it runs the image recipes (the later tiles' key write and the
/// extended softmax).
pub(super) fn layer_plain(two_way: bool, kind: G4LayerKind) -> bool {
    g4u_layer_plain(two_way, !kind.is_global())
}

/// The layer recipes of a tile of `t` rows that reads `nch` chunks: each layer kind's plain
/// recipe or the image recipes, as `layer_plain` says.
pub(super) fn layer_recipes(kinds: &[G4LayerKind], t: u64, nch: u64, two_way: bool) -> Vec<PfRecipe> {
    let mut v: Vec<PfRecipe> = kinds
        .iter()
        .filter(|&&k| layer_plain(two_way, k))
        .map(|&k| PfRecipe::Layer(k, t, nch))
        .collect();
    if kinds.iter().any(|&k| !layer_plain(two_way, k)) {
        v.push(PfRecipe::Vis(VisRecipe::SlidingExt, t));
        v.push(PfRecipe::Vis(VisRecipe::SlidingKv, t));
    }
    v
}

/// Whether the tile `tl` holds image rows (`fidx`: every prompt row's feature column).
pub(super) fn tile_has_image(fidx: &[i32], tl: Tile) -> bool {
    let text_col = ikv_feat_row(false, 0) as i32;
    let (p0, t) = (tl.pos as usize, tl.t as usize);
    fidx[p0..p0 + t].iter().any(|&f| f != text_col)
}

/// The graph of a prefill recipe (`elf`: the decoder's kernel fingerprints; `vis`: the feature
/// buffer's columns and the image path's fingerprints, which its decoder recipes carry too).
pub(super) fn pf_graph(
    d: &G4Dims,
    lmax: u64,
    elf: &[(String, String)],
    vis: Option<(u64, &[(String, String)])>,
    r: PfRecipe,
) -> Result<GraphBuilder, String> {
    Ok(match r {
        PfRecipe::Embed(t) => build_embed_graph(d, t, elf),
        PfRecipe::Final(t) => build_final_graph(d, t, elf),
        PfRecipe::Layer(kind, t, nch) => build_layer_graph(d, kind, t, lmax, nch, elf),
        PfRecipe::Vis(kind, t) => {
            let (cols, vis_elf) = vis.ok_or("an image recipe without image input")?;
            let mut e = elf.to_vec();
            e.extend_from_slice(vis_elf);
            match kind {
                VisRecipe::Embed => build_embed_vis_graph(d, cols, t, &e),
                VisRecipe::SlidingExt => build_sliding_vis_graph(d, t, lmax, false, &e),
                VisRecipe::SlidingKv => build_sliding_vis_graph(d, t, lmax, true, &e),
            }
        }
    })
}

/// The decode-step buckets of a context of `max_chunks` chunks (every rung a decode can reach).
pub(in crate::engine) fn step_buckets(max_chunks: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (1..=max_chunks).map(|n| step_bucket(n, max_chunks)).collect();
    v.dedup();
    v
}

/// Every `(tile width, chunks)` a text prefill of a prompt of up to `max_ctx` rows runs, by the
/// prefill's own tile picker (`text_tile_at`, `tile_chunks`).
pub(super) fn text_tile_keys(max_ctx: u64, tile: u64, max_chunks: u64) -> BTreeSet<(u64, u64)> {
    crate::engine::prefill_shapes::every_prompt(
        max_ctx,
        crate::engine::prefill_shapes::Starts::Zero { cap: tile },
        |pos, left| {
            let (rows, t) = text_tile_at(pos, left, tile, max_ctx, true);
            (rows, (t, tile_chunks(pos + t, max_chunks)))
        },
    )
}

/// A text prompt's tiles as the prefill runs them: each tile's first row and width (a padded tail
/// is wider than the rows it takes).
fn text_tiles(len: u64, tile: u64, max_ctx: u64) -> Vec<Tile> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < len {
        let (rows, t) = text_tile_at(pos, len - pos, tile, max_ctx, true);
        out.push(Tile { pos, t });
        pos += rows;
    }
    out
}

/// What the decoder's prefill planning of a request needs to know.
pub(super) struct PrefillShape<'a> {
    pub kinds: &'a [G4LayerKind],
    pub tile: u64,
    /// The context (a text prompt's last tile is padded when the padding fits in it).
    pub max_ctx: u64,
    pub max_chunks: u64,
    /// The image path's decoder side and the pad id of image rows (`None`: text only).
    pub vis: Option<(&'a VisLoad, i32)>,
}

/// The prefill recipes of one request: every tile's embedding and layer recipes, the units of
/// its two-way image blocks, and the final norm over its last tile. Added to `out`; the tile
/// rows go to `rows` (a block drafter's context pass covers each tile).
pub(super) fn request_recipes(
    s: &PrefillShape,
    prompt: &[i32],
    has_images: bool,
    out: &mut BTreeSet<PfRecipe>,
    rows: &mut BTreeSet<u64>,
) -> Result<(), String> {
    let tiles = if has_images {
        split_tiles(prompt.len() as u64, s.tile)
    } else {
        text_tiles(prompt.len() as u64, s.tile, s.max_ctx)
    };
    let Some(last) = tiles.last() else {
        return Ok(());
    };
    out.insert(PfRecipe::Final(last.t));
    match (has_images, s.vis) {
        (false, _) => {
            for tl in &tiles {
                out.insert(embed_recipe(false, tl.t));
                out.extend(layer_recipes(s.kinds, tl.t, tile_chunks(tl.end(), s.max_chunks), false));
                rows.insert(tl.t);
            }
        }
        (true, Some((vl, pad))) => {
            let blocks = super::vision::run::pad_runs(prompt, pad);
            let fidx = super::vision::run::feature_rows(prompt.len(), &blocks);
            let mut i = 0usize;
            while i < tiles.len() {
                let u = plan_unit(&tiles, &blocks, i, vl.bidir, vl.unit_tiles)?;
                for &j in &u.tiles {
                    let tl = tiles[j];
                    out.insert(embed_recipe(tile_has_image(&fidx, tl), tl.t));
                    out.extend(layer_recipes(s.kinds, tl.t, tile_chunks(tl.end(), s.max_chunks), u.two_way));
                }
                i = u.next;
            }
        }
        (true, None) => return Err("a request with images for a load without image input".into()),
    }
    Ok(())
}

/// What a `--build-cache` run compiles beside the load's own recipes.
pub(super) struct BuildCtx<'a> {
    pub api: &'a Arc<SynapseApi>,
    pub cache: &'a RecipeCache,
    pub driver: &'a str,
    pub dims: &'a G4Dims,
    pub max_ctx: u64,
    pub max_chunks: u64,
    pub tile: u64,
    pub elf: &'a [(String, String)],
    /// Sampler kernel fingerprints when the on-card sampler is available (`None`: host sampler).
    pub samp_elf: Option<&'a [(String, String)]>,
    pub vision: Option<(&'a G4Vision, &'a VisLoad)>,
    pub specrt: Option<&'a spec::G4SpecRt>,
    pub lane_plan: Option<&'a lanes_rt::G4LanePlan>,
    pub spec_cfg: Option<&'a spec::G4SpecCfg>,
    /// The shared workspace the load plans (a further recipe that needs more is reported).
    pub ws_bytes: u64,
    pub verbose: bool,
}

/// `--build-cache`: compiles into the recipe cache the recipes a load of this configuration
/// compiles on first use, without the card:
/// - the decode steps of every chunk bucket (the plain step, and a drafter's steps and first
///   blocks);
/// - the full-tile prefill recipes of every chunk count (and the two-way image recipes of a full
///   tile);
/// - the recipes of the given requests: their last tiles, their image tiles and units, the image
///   path at their images' sizes.
pub(super) fn build_further(c: &BuildCtx, requests: &[BuildRequest]) -> Result<(), String> {
    let t0 = Instant::now();
    let d = c.dims;
    let kinds = d.kinds();
    let shape = PrefillShape {
        kinds: &kinds,
        tile: c.tile,
        max_ctx: c.max_ctx,
        max_chunks: c.max_chunks,
        vis: c.vision.map(|(v, vl)| (vl, v.spec().image_token_id)),
    };
    let mut pf: BTreeSet<PfRecipe> = BTreeSet::new();
    let mut rows: BTreeSet<u64> = BTreeSet::new();
    // the configuration: full tiles at every chunk count
    pf.insert(PfRecipe::Final(c.tile));
    pf.insert(embed_recipe(false, c.tile));
    rows.insert(c.tile);
    for nch in 1..=c.max_chunks {
        pf.extend(layer_recipes(&kinds, c.tile, nch, false));
        if let Some((_, vl)) = c.vision {
            pf.insert(embed_recipe(true, c.tile));
            if vl.bidir {
                pf.extend(layer_recipes(&kinds, c.tile, nch, true));
            }
        }
    }
    // the requests
    let mut sizes: BTreeSet<u64> = BTreeSet::new();
    for r in requests {
        request_recipes(&shape, r.prompt, !r.images.is_empty(), &mut pf, &mut rows)?;
        if let Some((v, _)) = c.vision {
            sizes.extend(r.images.iter().map(|im| v.image_rows(im)));
        }
    }
    // every text tile a prompt runs: the ladder widths at each chunk count. What is left to a
    // first use: the unpadded tails of prompts that end within one tile of the context (their
    // padding would pass it), unless a request above runs them
    let mut req_keys: BTreeSet<(u64, u64)> = BTreeSet::new();
    for r in requests.iter().filter(|r| r.images.is_empty()) {
        for tl in text_tiles(r.prompt.len() as u64, c.tile, c.max_ctx) {
            req_keys.insert((tl.t, tile_chunks(tl.end(), c.max_chunks)));
        }
    }
    let every = text_tile_keys(c.max_ctx, c.tile, c.max_chunks);
    let ladder = |t: u64| crate::engine::prefill_shapes::padded_width(t, c.tile, u64::MAX) == t;
    let (ready, later): (BTreeSet<_>, BTreeSet<_>) =
        every.into_iter().partition(|k| ladder(k.0) || req_keys.contains(k));
    for &(t, nch) in &ready {
        pf.insert(embed_recipe(false, t));
        pf.insert(PfRecipe::Final(t));
        pf.extend(layer_recipes(&kinds, t, nch, false));
        rows.insert(t);
    }
    let (mut hits, mut built, mut ws) = (0u64, 0u64, 0u64);
    let mut note = |r: &CompiledRecipe| {
        if r.from_cache {
            hits += 1;
        } else {
            built += 1;
        }
        ws = ws.max(r.ws_size);
        if c.verbose {
            eprintln!("[gaudium] recipe {} cache_hit={} ws={:.2} MiB", r.name, r.from_cache, mib(r.ws_size));
        }
    };
    let compile = |gb: GraphBuilder, what: &str| -> Result<CompiledRecipe, String> {
        gb.compile(Arc::clone(c.api), c.cache, c.driver)
            .map_err(|e| format!("compile {what}: {e}"))
    };
    let vis_elf = c.vision.map(|(v, _)| (v.geo.feat_cols, v.elf()));
    let mut seen: BTreeSet<PfRecipe> = BTreeSet::new();
    for &r in &pf {
        if seen.insert(r.key()) {
            note(&compile(pf_graph(d, c.max_ctx, c.elf, vis_elf, r)?, &format!("{r:?}"))?);
        }
    }
    let buckets = step_buckets(c.max_chunks);
    for &b in &buckets {
        note(&compile(build_step_graph(d, c.max_ctx, b, c.elf), &format!("decode step ({b} chunks)"))?);
    }
    if let Some(self_elf) = c.samp_elf {
        note(&compile(build_head_samp_graph(d, self_elf), "sampled head")?);
        for &b in &buckets {
            note(&compile(
                build_step_samp_graph(d, c.max_ctx, b, self_elf),
                &format!("sampled decode step ({b} chunks)"),
            )?);
        }
    }
    if let Some(rt) = c.specrt {
        let rows: Vec<u64> = rows.iter().copied().collect();
        spec::build_cache_recipes(rt, d, c.max_ctx, &buckets, &rows, c.api, c.cache, c.driver, &mut note)?;
    }
    if let Some(lp) = c.lane_plan {
        lanes_rt::G4LaneRt::build_cache_recipes(
            lp,
            d,
            c.spec_cfg,
            c.max_ctx,
            c.max_chunks,
            c.api,
            c.cache,
            c.driver,
            &mut note,
        )?;
    }
    if let Some((v, _)) = c.vision {
        for &n in &sizes {
            for gb in v.geo.graphs(n, v.elf()) {
                note(&compile(gb, &format!("vision recipe for {n}"))?);
            }
        }
    }
    eprintln!(
        "[gaudium] build-cache: {} further recipes ({} prefill, {} decode buckets{}, {} image sizes): {hits} from the cache, {built} compiled ({:.1}s); largest workspace {:.2} MiB (the load plans {:.2} MiB)",
        hits + built,
        seen.len(),
        buckets.len(),
        if c.specrt.is_some() { " with the drafter's" } else { "" },
        sizes.len(),
        t0.elapsed().as_secs_f64(),
        mib(ws),
        mib(c.ws_bytes)
    );
    crate::engine::prefill_shapes::report(
        "gemma4 text",
        c.max_ctx,
        ready.len(),
        &[(
            later.len(),
            format!(
                "unpadded last tiles of prompts that end within {} rows of the context (one recipe set per width and chunk count; an image prompt's last tiles run unpadded too)",
                c.tile
            ),
        )],
    );
    if ws > c.ws_bytes {
        eprintln!(
            "[gaudium] build-cache: a further recipe needs a workspace of {ws} bytes, more than the {} bytes the load plans: a request that launches it is refused",
            c.ws_bytes
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The key set is every `(width, chunks)` a text prefill runs: each prompt's tiles, for every
    /// length up to the context. Every width is a ladder width, except the unpadded tails of
    /// prompts that end within one tile of the context; a padded tile takes exactly the prompt's
    /// rows, ends inside the context, and is the narrowest ladder width that holds them.
    #[test]
    fn text_tile_keys_are_every_tile_a_prompt_runs() {
        for (max_ctx, tile, max_chunks) in [(2 * G4_CHUNK, 256u64, 2u64), (3 * G4_CHUNK, 128, 3), (G4_CHUNK, 200, 1)] {
            let keys = text_tile_keys(max_ctx, tile, max_chunks);
            let ladder = |t: u64| crate::engine::prefill_shapes::padded_width(t, tile, u64::MAX) == t;
            let mut run = BTreeSet::new();
            for len in 1..=max_ctx {
                let mut pos = 0;
                for tl in text_tiles(len, tile, max_ctx) {
                    assert_eq!(tl.pos, pos);
                    let rows = (len - pos).min(tile);
                    assert!(tl.t >= rows && tl.t <= tile.max(rows) && tl.end() <= max_ctx, "len {len}: {tl:?}");
                    if ladder(rows) || tl.t != rows {
                        assert!(ladder(tl.t) && (tl.t == 8 || tl.t == tile || tl.t / 2 < rows), "len {len}: {tl:?}");
                    } else {
                        // an unpadded tail: its padding would pass the context
                        assert!(pos + crate::engine::prefill_shapes::padded_width(rows, tile, u64::MAX) > max_ctx);
                    }
                    let k = (tl.t, tile_chunks(tl.end(), max_chunks));
                    assert!(keys.contains(&k), "len {len}: {k:?}");
                    run.insert(k);
                    pos += rows;
                }
                assert_eq!(pos, len);
            }
            assert_eq!(keys, run);
            // a prompt's tails are a handful of widths, not one per row count
            let widths: BTreeSet<u64> = keys.iter().map(|k| k.0).filter(|&t| ladder(t)).collect();
            assert!(widths.len() as u64 <= 64 - tile.leading_zeros() as u64, "{widths:?}");
        }
    }

    /// Rows a padded tile writes past the prompt's end are never read: simulated on the two
    /// stores a prefill tile writes (a windowed layer's ring of the load's size, and the global
    /// cache), a decode that then runs from the prompt's end sees in every slot it reads the row
    /// it expects.
    #[test]
    fn padded_rows_are_never_read_by_the_decode_that_follows() {
        for (window, tile) in [(16u64, 8u64), (16, 32), (24, 16)] {
            let ring = (window + tile - 1).next_power_of_two();
            assert!(super::super::units::ring_keeps_window(ring, window, tile));
            assert!(!super::super::units::ring_keeps_window(window + tile - 2, window, tile));
            let max_ctx = 6 * tile + 5;
            for len in 1..=max_ctx {
                // `Some(r)`: the slot holds row r's keys (`None`: unwritten); a padded row holds
                // a stranger's (`u64::MAX`)
                let mut ring_slots = vec![None; ring as usize];
                let mut global = vec![None; max_ctx as usize];
                let mut pos = 0;
                while pos < len {
                    let (rows, t) = text_tile_at(pos, len - pos, tile, max_ctx, true);
                    // within the tile, every real row reads the window behind it before the
                    // padded rows matter (causal: they come after it)
                    for r in pos..pos + rows {
                        for q in r.saturating_sub(window - 1)..=r {
                            if q < pos {
                                assert_eq!(ring_slots[(q % ring) as usize], Some(q), "len {len} row {r}");
                            }
                        }
                    }
                    for r in pos..pos + t {
                        let who = if r < len { r } else { u64::MAX };
                        ring_slots[(r % ring) as usize] = Some(who);
                        global[r as usize] = Some(who);
                    }
                    pos += rows;
                }
                // decode: each step writes its row, then reads the window and the whole cache
                for p in len..max_ctx.min(len + 2 * tile) {
                    ring_slots[(p % ring) as usize] = Some(p);
                    global[p as usize] = Some(p);
                    for q in p.saturating_sub(window - 1)..=p {
                        assert_eq!(ring_slots[(q % ring) as usize], Some(q), "len {len} step {p} ring");
                    }
                    for q in 0..=p {
                        assert_eq!(global[q as usize], Some(q), "len {len} step {p} cache");
                    }
                }
            }
        }
    }

    #[test]
    fn a_text_request_takes_its_tiles_and_its_last_tile_s_final_norm() {
        let kinds = [G4LayerKind::Sliding, G4LayerKind::Global];
        let s = PrefillShape {
            kinds: &kinds,
            tile: 256,
            max_ctx: 2 * G4_CHUNK,
            max_chunks: 2,
            vis: None,
        };
        let (mut out, mut rows) = (BTreeSet::new(), BTreeSet::new());
        request_recipes(&s, &vec![7; 300], false, &mut out, &mut rows).unwrap();
        // the 44-row tail runs at the ladder's 64
        let want: BTreeSet<PfRecipe> = [
            PfRecipe::Embed(256),
            PfRecipe::Embed(64),
            PfRecipe::Layer(G4LayerKind::Sliding, 256, 1),
            PfRecipe::Layer(G4LayerKind::Global, 256, 1),
            PfRecipe::Layer(G4LayerKind::Sliding, 64, 1),
            PfRecipe::Layer(G4LayerKind::Global, 64, 1),
            PfRecipe::Final(64),
        ]
        .into_iter()
        .collect();
        assert_eq!(out, want);
        assert_eq!(rows, [64, 256].into_iter().collect());
        // a tile past the first chunk reads two
        let (mut out, mut rows) = (BTreeSet::new(), BTreeSet::new());
        request_recipes(&s, &vec![7; 4097], false, &mut out, &mut rows).unwrap();
        assert!(out.contains(&PfRecipe::Layer(G4LayerKind::Global, 8, 2)));
        assert!(out.contains(&PfRecipe::Layer(G4LayerKind::Global, 256, 1)));
        assert!(out.contains(&PfRecipe::Final(8)));
        // a tail whose padding would pass the context runs unpadded (31 tiles, then 153 rows
        // with 156 rows of room)
        let s = PrefillShape { max_ctx: 2 * G4_CHUNK - 100, ..s };
        let (mut out, mut rows) = (BTreeSet::new(), BTreeSet::new());
        request_recipes(&s, &vec![7; 2 * G4_CHUNK as usize - 103], false, &mut out, &mut rows).unwrap();
        assert!(out.contains(&PfRecipe::Final(153)));
    }

    #[test]
    fn a_two_way_unit_runs_its_sliding_layers_with_the_image_recipes() {
        let kinds = [G4LayerKind::Sliding, G4LayerKind::Global];
        assert_eq!(
            layer_recipes(&kinds, 64, 3, true),
            vec![
                PfRecipe::Layer(G4LayerKind::Global, 64, 3),
                PfRecipe::Vis(VisRecipe::SlidingExt, 64),
                PfRecipe::Vis(VisRecipe::SlidingKv, 64),
            ]
        );
        assert_eq!(layer_recipes(&kinds, 64, 3, false).len(), 2);
        // a sliding layer is kept under one key whatever the chunk count
        assert_eq!(PfRecipe::Layer(G4LayerKind::Sliding, 8, 5).key(), PfRecipe::Layer(G4LayerKind::Sliding, 8, 0));
        assert_eq!(PfRecipe::Layer(G4LayerKind::Global, 8, 5).key(), PfRecipe::Layer(G4LayerKind::Global, 8, 5));
    }

    #[test]
    fn a_tile_reads_the_chunks_of_its_keys() {
        assert_eq!(tile_chunks(1, 64), 1);
        assert_eq!(tile_chunks(G4_CHUNK, 64), 1);
        assert_eq!(tile_chunks(G4_CHUNK + 1, 64), 2);
        assert_eq!(tile_chunks(64 * G4_CHUNK, 64), 64);
        // never past the cache, never none
        assert_eq!(tile_chunks(65 * G4_CHUNK, 64), 64);
        assert_eq!(tile_chunks(0, 64), 1);
        for end in [1, 255, 4095, 4096, 4097, 8192, 8193, 100_000] {
            assert_eq!(tile_chunks(end, 64), end.div_ceil(G4_CHUNK).clamp(1, 64));
        }
    }

    #[test]
    fn the_step_buckets_are_the_ladder_s_rungs() {
        assert_eq!(step_buckets(1), vec![1]);
        assert_eq!(step_buckets(8), vec![1, 2, 3, 4, 6, 8]);
        assert_eq!(step_buckets(64), vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]);
    }
}
