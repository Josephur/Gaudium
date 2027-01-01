//! Tests of the order in which programs give up their command pages.
//!
//! The production retry and the production order on a pool that only counts pages. The page counts
//! are those one card logged for Nano in BF16 with tiles of 2,048 rows, rounded.

use super::*;

const PAGES: usize = 31_533;
const FIXED: usize = 760;

struct Pool {
    guard: SramFlightGuard,
    used: usize,
    wide: PreparedProgramCache<WideMoeCacheKey, usize>,
    prompt: PreparedProgramCache<PrefillProgramKey, usize>,
    decode: PreparedProgramCache<DecodeProgramKey, usize>,
    mtp: PreparedProgramCache<MtpProgramKey, usize>,
}

fn step(ctx_bucket: u32, sub_rows: u32, expert_class: ExpertClass) -> DecodeProgramKey {
    DecodeProgramKey { lane: 0, sub_rows, border_row_offset: 0, ctx_bucket, want_all_logits: true, expert_class }
}

fn tile(ctx_bucket: u32, sub_rows: u32) -> PrefillProgramKey {
    PrefillProgramKey {
        full_only: false, lane: 0, sub_rows, border_row_offset: 0, ctx_bucket, state_parity: 0, conv_slot_in: 0,
        want_all_hidden: true, want_last_row_head: true, expert_class: ExpertClass::Reading,
    }
}

fn expert(block_idx: usize, sub_rows: u32) -> WideMoeCacheKey {
    WideMoeCacheKey {
        block_idx, sub_rows, expert_class: ExpertClass::Reading,
        r_block_in_addr: 1, r_post_mixer_addr: 2, r_out_addr: 3, scratch_addr: 4,
    }
}

fn draft(ctx_bucket: u32) -> MtpProgramKey {
    let kind = MtpProgramKind::DraftChain { depth: 3, head_mode: MtpDraftHeadMode::FullBf16, searched: false };
    MtpProgramKey { lane: 0, ctx_bucket, kind }
}

fn sum<K: Ord + Copy>(cache: &PreparedProgramCache<K, usize>) -> usize {
    cache.iter().map(|(_, n)| n).sum()
}

impl Pool {
    fn new() -> Self {
        Self {
            guard: SramFlightGuard::new(),
            used: FIXED,
            wide: PreparedProgramCache::new(64),
            prompt: PreparedProgramCache::new(8),
            decode: PreparedProgramCache::new(48),
            mtp: PreparedProgramCache::new(32),
        }
    }

    fn free(&self) -> usize {
        PAGES - self.used
    }

    fn hot(&self) -> (Vec<DecodeProgramKey>, Vec<MtpProgramKey>) {
        (self.decode.iter().map(|(k, _)| *k).filter(hot).collect(), self.mtp.iter().map(|(k, _)| *k).collect())
    }

    fn reclaim(&mut self, mode: ReclaimMode, step: bool) {
        let give = |used: &mut usize, pages: usize| *used = used.checked_sub(pages).unwrap();
        idle(
            mode, &self.guard, &mut self.used, |used, goal| PAGES - used >= goal, step,
            &mut self.wide, &mut self.prompt, &mut self.decode, &mut self.mtp, &[], &[], give, give, give, give,
        )
        .unwrap();
        self.check();
    }

    /// Every page is either fixed or held by one entry.
    fn check(&self) {
        let held = sum(&self.wide) + sum(&self.prompt) + sum(&self.decode) + sum(&self.mtp);
        assert_eq!(self.used, FIXED + held);
        assert!(self.used <= PAGES);
    }

    fn bind(&mut self, pages: usize, step: bool, tiers: &[usize]) -> Result<usize, String> {
        let mut seen = 0;
        try_single_or_flush(
            self,
            |s| &s.guard,
            Self::free,
            |s| if pages <= s.free() { Ok(pages) } else { Err(PrepareError::Full("command pages".into())) },
            |s, mode| {
                if tiers.contains(&seen) {
                    s.reclaim(mode, step);
                }
                seen += 1;
                Ok(true)
            },
        )
        .map(Option::unwrap)
    }

    fn run_step(&mut self, key: DecodeProgramKey, pages: usize, tiers: &[usize]) {
        if self.decode.get_hit(&key).is_none() {
            self.used += self.bind(pages, true, tiers).unwrap();
            self.decode.insert_miss(key, pages, |_| panic!("count"));
        }
    }

    fn run_draft(&mut self, key: MtpProgramKey, pages: usize, tiers: &[usize]) {
        if self.mtp.get_hit(&key).is_none() {
            self.used += self.bind(pages, true, tiers).unwrap();
            self.mtp.insert_miss(key, pages, |_| panic!("count"));
        }
    }

    fn run_tile(&mut self, key: PrefillProgramKey, pages: usize, each: usize, tiers: &[usize]) {
        if self.prompt.get_hit(&key).is_none() {
            self.used += self.bind(pages, false, tiers).unwrap();
            self.prompt.insert_miss(key, pages, |_| panic!("count"));
        }
        self.prompt.pin(key);
        for block in 0..28 {
            let expert = expert(block, key.sub_rows);
            if self.wide.get_hit(&expert).is_none() {
                self.used += self.bind(each, false, tiers).unwrap();
                let used = &mut self.used;
                self.wide.insert_miss(expert, each, |old| *used -= old);
            }
            self.check();
        }
        assert!(self.prompt.contains(&key) && self.prompt.unpin(key));
    }
}

const STEP_PAGES: [usize; 5] = [306, 560, 514, 648, 740];
const ALL_TIERS: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

/// The programs a load prepares, then two rounds of 8K, 31,744 and 31,743 tokens, each answered with
/// drafts and without. Returns the hot programs lost on the way.
fn serve(tiers: &[usize]) -> usize {
    let mut pool = Pool::new();
    for bucket in [512, 2_048, 8_192, 32_768] {
        for rows in [4, 3, 1, 2, 5] {
            pool.run_step(step(bucket, rows, ExpertClass::Writing), STEP_PAGES[rows as usize - 1], tiers);
        }
        pool.run_draft(draft(bucket), 250, tiers);
    }
    let before = pool.hot();
    assert_eq!((before.0.len(), before.1.len()), (12, 4));
    let mut lost = 0;
    for tokens in [8_192u32, 31_744, 31_743, 8_192, 31_744, 31_743] {
        for drafts in [true, false] {
            for (at, rows, wide) in packed_prompt_segments(0, tokens, 2_048).unwrap() {
                let bucket = ctx_bucket_for(at + u64::from(rows), 65_536).unwrap().max(8_192);
                match rows {
                    2_048 => pool.run_tile(tile(bucket, rows), if bucket == 8_192 { 7_194 } else { 7_290 }, 242, tiers),
                    _ if wide => pool.run_tile(tile(bucket, rows), 1_000 + 3 * rows as usize, 255, tiers),
                    _ => pool.run_step(step(bucket, rows, ExpertClass::Reading), 958, tiers),
                }
            }
            let now = pool.hot();
            lost += before.0.iter().filter(|k| !now.0.contains(k)).count();
            lost += before.1.iter().filter(|k| !now.1.contains(k)).count();
            let bucket = tokens.next_power_of_two();
            for rows in if drafts { &[4, 3, 1][..] } else { &[1] } {
                pool.run_step(step(bucket, *rows, ExpertClass::Writing), STEP_PAGES[*rows as usize - 1], tiers);
            }
            if drafts {
                pool.run_draft(draft(bucket), 250, tiers);
            }
        }
    }
    lost
}

#[test]
fn long_prompts_never_cost_the_writing_and_draft_programs() {
    assert_eq!(serve(&ALL_TIERS), 0);
    // (the order before: the oldest until a goal is met, then everything at once)
    assert!(serve(&[6, 7]) > 0);
}

/// What one card logged for Nano with FP8 experts and tiles of 1,024 rows: 250,000 tokens end in a
/// tile of 144 rows, which finds 429 pages free. The 8K prompt after them must find its programs.
/// `used`: other prompts came before and left decode programs and experts of their own widths.
fn eight_k_after_a_long_prompt(tiers: &[usize], used: bool) -> usize {
    let mut pool = Pool::new();
    for bucket in [512, 2_048, 8_192, 32_768, 65_536, 131_072, 196_608, 262_144] {
        for (rows, pages) in [(4, 525), (3, 457), (1, 338), (2, 414), (5, 600)] {
            if bucket <= 32_768 || used && (rows == 4 || rows == 1) && bucket < 262_144 {
                pool.run_step(step(bucket, rows, ExpertClass::Writing), pages, tiers);
            }
        }
    }
    for rows in if used { &[48, 176][..] } else { &[] } {
        let rows = *rows;
        pool.run_tile(tile(2_048, rows), 700, 164, tiers);
        pool.prompt.evict_lru(|pages| pool.used -= pages);
    }
    // (the part all context lengths share is counted once, with the first)
    let full = [(2_048, 3_750), (8_192, 56), (32_768, 88), (65_536, 520), (131_072, 1_032), (262_144, 2_000)];
    for (bucket, pages) in full {
        pool.run_tile(tile(bucket, 1_024), pages, 162, tiers);
    }
    assert!(if used { pool.free() < 1_000 } else { (9_000..10_000).contains(&pool.free()) }, "{}", pool.free());
    let common = pool.hot();
    pool.run_tile(tile(262_144, 144), 6_994, 113, tiers);
    for (rows, pages) in [(4, 535), (3, 459), (2, 418), (1, 339)] {
        pool.run_step(step(262_144, rows, ExpertClass::Writing), pages, tiers);
    }
    assert!(!tiers.contains(&0) || common.0.iter().all(|k| pool.decode.contains(k)));
    let misses = |p: &Pool| p.prompt.stats().misses + p.wide.stats().misses;
    let before = misses(&pool);
    for (bucket, pages) in &full[..2] {
        pool.run_tile(tile(*bucket, 1_024), *pages, 162, tiers);
    }
    (misses(&pool) - before) as usize
}

#[test]
fn the_rest_of_a_long_prompt_leaves_the_programs_of_full_tiles() {
    assert_eq!(eight_k_after_a_long_prompt(&ALL_TIERS, true), 0);
    assert_eq!(eight_k_after_a_long_prompt(&ALL_TIERS, false), 0);
    // (without the tiers for tails, and with the oldest and then everything)
    assert!(eight_k_after_a_long_prompt(&[2, 3, 4, 5, 6, 7], true) >= 28);
    assert!(eight_k_after_a_long_prompt(&[6, 7], true) >= 28);
    assert!(eight_k_after_a_long_prompt(&[6, 7], false) > 0);
}

/// The same sequence where the rest is masked: 144 rows run in a tile of 256. The load prepares each
/// full tile twice, masked and for complete tiles alone. The pages up to a context of 65,536 are
/// logged ones, those of the rest are the logged ones of an unmasked tile of 144 rows.
fn eight_k_after_a_masked_rest(tiers: &[usize]) -> (usize, usize) {
    let mut pool = Pool { wide: PreparedProgramCache::new(192), prompt: PreparedProgramCache::new(24), ..Pool::new() };
    for bucket in [512, 2_048, 8_192, 32_768] {
        for (rows, pages) in [(4, 525), (3, 457), (1, 338), (2, 414), (5, 600)] {
            pool.run_step(step(bucket, rows, ExpertClass::Writing), pages, tiers);
        }
    }
    let plain = |bucket| PrefillProgramKey { full_only: true, ..tile(bucket, 1_024) };
    // (the pages that all context lengths share leave with the last program that holds them)
    for (key, pages) in [
        (tile(2_048, 1_024), 128), (tile(8_192, 1_024), 128), (tile(32_768, 1_024), 4_119),
        (plain(2_048), 56), (plain(8_192), 56), (plain(32_768), 3_726),
    ] {
        pool.run_tile(key, pages, 162, tiers);
    }
    let common = pool.hot();
    let full = |pool: &mut Pool, bucket, pages| {
        let key = super::super::prefill::select_prompt(tile(bucket, 1_024), 1_024, |k| pool.prompt.contains(k));
        pool.run_tile(key, pages, 162, tiers);
    };
    for (bucket, pages) in [
        (2_048, 128), (8_192, 128),
        (2_048, 128), (8_192, 128), (32_768, 4_119), (65_536, 560), (131_072, 1_104), (262_144, 2_100),
    ] {
        full(&mut pool, bucket, pages);
    }
    assert!((4_000..6_000).contains(&pool.free()), "{}", pool.free());
    pool.run_tile(tile(262_144, 256), 6_994, 120, tiers);
    assert!(!tiers.contains(&2) || common.0.iter().all(|k| pool.decode.contains(k)));
    let misses = |p: &Pool| (p.prompt.stats().misses + p.wide.stats().misses) as usize;
    let before = misses(&pool);
    for bucket in [2_048, 8_192] {
        full(&mut pool, bucket, 128);
    }
    (misses(&pool) - before, pool.prompt.iter().filter(|(k, _)| k.full_only).count())
}

#[test]
fn a_masked_rest_costs_the_programs_that_others_replace() {
    // (nothing is built again; the masked programs do the work of the ones that left)
    assert_eq!(eight_k_after_a_masked_rest(&ALL_TIERS), (0, 0));
    // (without that tier)
    assert!(eight_k_after_a_masked_rest(&[0, 1, 3, 4, 5, 6, 7]).0 > 0);
}

/// Two full widths are resident in a larger command area. The rest of a prompt goes before either.
#[test]
fn a_second_full_width_is_not_the_rest_of_a_prompt() {
    for (full, narrow) in [(2_048, 1_024), (4_096, 1_024), (4_096, 2_048), (8_192, 1_024), (8_192, 4_096)] {
        let mut pool = Pool::new();
        for rows in [narrow, full, 144] {
            let (key, block) = (tile(8_192, rows), expert(0, rows));
            pool.used += 1_100;
            pool.prompt.insert_miss(key, 1_000, |_| panic!("count"));
            pool.wide.insert_miss(block, 100, |_| panic!("count"));
        }
        for mode in [ReclaimMode::Tails(PAGES), ReclaimMode::TailsAll] {
            pool.reclaim(mode, false);
            for rows in [narrow, full] {
                assert!(pool.prompt.contains(&tile(8_192, rows)) && pool.wide.contains(&expert(0, rows)), "{full} {rows}");
            }
            assert!(!pool.prompt.contains(&tile(8_192, 144)) && !pool.wide.contains(&expert(0, 144)));
        }
    }
}

/// Resident programs of any mix, some of them running: a hot one goes only when no other may.
#[test]
fn a_hot_program_goes_only_when_nothing_else_can() {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut draw = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let (mut kept, mut gone, mut refused) = (0, 0, 0);
    for _ in 0..4_000 {
        let mut pool = Pool::new();
        for _ in 0..draw(60) {
            let (pages, bucket) = (1 + draw(1_500), [512, 2_048, 8_192, 32_768][draw(4)]);
            if pages > pool.free() {
                break;
            }
            let class = if draw(3) == 0 { ExpertClass::Reading } else { ExpertClass::Writing };
            let pin = draw(12) == 0;
            macro_rules! put {
                ($cache:ident, $key:expr) => {{
                    let key = $key;
                    if !pool.$cache.contains(&key) {
                        pool.used += pages;
                        pool.$cache.try_insert_miss(key, pages, &[], |_| panic!("count")).unwrap();
                        if pin {
                            pool.$cache.pin(key);
                        }
                    }
                }};
            }
            match draw(4) {
                0 if pool.prompt.stats().entries < 8 => {
                    let (rows, twin) = [(992, false), (1_024, false), (1_024, true), (2_048, false)][draw(4)];
                    put!(prompt, PrefillProgramKey { full_only: twin, ..tile(bucket, rows) })
                }
                1 => put!(mtp, draft(bucket)),
                2 => put!(wide, expert(draw(28), 2_048)),
                _ => put!(decode, step(bucket, 1 + draw(8) as u32, class)),
            }
        }
        let before = pool.hot();
        let masked = |p: &Pool| p.prompt.iter().filter(|(k, _)| !k.full_only && k.sub_rows != 992).count();
        let had = masked(&pool);
        let running = pool.wide.pinned_count() + pool.prompt.pinned_count();
        let pages = 1 + draw(PAGES);
        let fits = pool.bind(pages, draw(2) == 0, &ALL_TIERS);
        pool.check();
        // The program that a complete tile falls back to stays while the optional one could go.
        assert!(masked(&pool) == had || pool.prompt.iter().all(|(k, _)| !k.full_only || pool.prompt.is_pinned(k)));
        let now = pool.hot();
        if now == before {
            kept += 1;
        } else {
            gone += 1;
            assert!(pool.wide.iter().all(|(k, _)| pool.wide.is_pinned(k)));
            assert!(pool.prompt.iter().all(|(k, _)| pool.prompt.is_pinned(k)));
            assert!(pool.decode.iter().all(|(k, _)| hot(k) || pool.decode.is_pinned(k)));
        }
        assert!(running <= pool.wide.stats().entries + pool.prompt.stats().entries, "a running program left");
        if fits.is_err() {
            refused += 1;
            assert!(pool.free() < pages);
            assert!(pool.decode.iter().all(|(k, _)| pool.decode.is_pinned(k)));
            assert!(pool.mtp.iter().all(|(k, _)| pool.mtp.is_pinned(k)));
        }
    }
    assert!(kept > 100 && gone > 100 && refused > 100, "{kept} {gone} {refused}");
}

/// A kernel that needs the top of the pool cannot say how many pages that takes.
#[test]
fn a_blocked_code_window_frees_prompts_before_writing_programs() {
    let mut pool = Pool::new();
    for rows in [1, 2, 4] {
        pool.run_step(step(32_768, rows, ExpertClass::Writing), 600, &ALL_TIERS);
    }
    pool.run_draft(draft(32_768), 250, &ALL_TIERS);
    pool.run_tile(tile(8_192, 2_048), 7_194, 242, &ALL_TIERS);
    let refusal = crate::engine::direct_refusal::CODE_WINDOW_REFUSALS[0];
    let mut tries = 0;
    let staged = try_single_or_flush(
        &mut pool,
        |s| &s.guard,
        Pool::free,
        |s| {
            tries += 1;
            if s.prompt.is_empty() { Ok(()) } else { Err(format!("stage kernel top.o: {refusal}").into()) }
        },
        |s, mode| {
            s.reclaim(mode, false);
            Ok(true)
        },
    );
    assert_eq!(staged, Ok(Some(())));
    assert!(tries <= 3, "{tries}");
    assert_eq!((pool.decode.stats().evictions, pool.mtp.stats().evictions), (0, 0));
}

#[test]
fn compact_table_reclaim_finishes_selected_bundle_and_stops_all_further_victims_on_error() {
    use crate::engine::direct_close::both;
    use crate::engine::direct_refusal::left_something;
    use crate::engine::nemochonk::cards::decode_stage_join::packed::{
        PackedLaneSlice, PackedProgramKey,
    };

    #[derive(Clone, Debug)]
    struct DagPiece {
        id: &'static str,
        runs: usize,
        fail: Option<&'static str>,
    }

    #[derive(Clone, Debug)]
    struct Bundle {
        holds_table: bool,
        pieces: Vec<DagPiece>,
    }

    impl Bundle {
        fn table(pieces: &[(&'static str, usize, Option<&'static str>)]) -> Self {
            Self {
                holds_table: true,
                pieces: pieces
                    .iter()
                    .map(|&(id, runs, fail)| DagPiece { id, runs, fail })
                    .collect(),
            }
        }

        fn stock(id: &'static str) -> Self {
            Self {
                holds_table: false,
                pieces: vec![DagPiece {
                    id,
                    runs: 0,
                    fail: None,
                }],
            }
        }
    }

    #[derive(Default)]
    struct TableOwner {
        free_runs: usize,
        largest_runs: usize,
        attempted_pieces: Vec<&'static str>,
    }

    impl TableOwner {
        fn release_bundle(&mut self, bundle: Bundle) -> Result<(), Box<dyn std::error::Error>> {
            let mut ended = Ok(());
            for p in bundle.pieces {
                self.attempted_pieces.push(p.id);
                let step: Result<(), Box<dyn std::error::Error>> = match p.fail {
                    Some(msg) => Err(msg.into()),
                    None => {
                        self.free_runs += p.runs;
                        self.largest_runs = self.largest_runs.max(self.free_runs.min(512));
                        Ok(())
                    }
                };
                ended = both(ended, step);
            }
            ended
        }
    }

    let packed_key = |r0: u32, r1: u32| {
        PackedProgramKey::from_slices(
            &[
                PackedLaneSlice {
                    lane: 0,
                    start_pos: 0,
                    row_offset: 0,
                    row_count: r0,
                    ctx_bucket: 2048,
                },
                PackedLaneSlice {
                    lane: 1,
                    start_pos: 0,
                    row_offset: r0,
                    row_count: r1,
                    ctx_bucket: 2048,
                },
            ],
            0,
            false,
            ExpertClass::Writing,
        )
        .unwrap()
    };

    // 1. Flight protection: active in-flight guard refuses eviction before touching ANY victim,
    //    even under ReadingAll, Cold, and Full.
    for mode in [
        ReclaimMode::TailsAll,
        ReclaimMode::ReadingAll,
        ReclaimMode::Cold,
        ReclaimMode::Full,
    ] {
        let mut guard = SramFlightGuard::new();
        let _flight = guard.begin_submit("in-flight", &[]).unwrap();
        let mut owner = TableOwner::default();
        let mut wide = PreparedProgramCache::new(16);
        let mut prompt = PreparedProgramCache::new(16);
        let mut decode = PreparedProgramCache::new(16);
        let mut mtp = PreparedProgramCache::new(16);
        let mut packed: PreparedProgramCache<PackedProgramKey, Bundle> =
            PreparedProgramCache::new(16);
        wide.insert_miss(expert(0, 144), Bundle::table(&[("w0", 256, None)]), |_| {});
        let err = compact_tables_across_caches(
            mode,
            (0, 0),
            &guard,
            &mut owner,
            |o| (o.free_runs, o.largest_runs),
            &mut wide,
            &mut prompt,
            &mut decode,
            &mut mtp,
            &[],
            &[],
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            |b: &Bundle| b.holds_table,
            |f, m, s, r, rel| packed.make_room_matching_if_idle(f, &[], |_, v| m(v), s, r, rel),
            TableOwner::release_bundle,
        )
        .expect_err("in-flight guard must refuse Compact-table eviction");
        assert!(err.contains("in flight"), "{err}");
        assert!(owner.attempted_pieces.is_empty());
        assert_eq!(wide.stats().evictions, 0);
    }

    // 2. Failure on the FIRST `wide` victim across ALL all-draining modes (`TailsAll`,
    //    `ReadingAll`, `Cold`, `Full`) AND goal modes (`Reading(0)`, `Incremental(0)`):
    //    must finish all 3 DAGs of `w1`, NEVER evict the second eligible idle `w2` in `wide`,
    //    and NEVER traverse `prompt`, `decode`, `mtp`, or `packed`.
    for mode in [
        ReclaimMode::TailsAll,
        ReclaimMode::Reading(0),
        ReclaimMode::ReadingAll,
        ReclaimMode::Cold,
        ReclaimMode::Incremental(0),
        ReclaimMode::Full,
    ] {
        let guard = SramFlightGuard::new();
        let mut owner = TableOwner::default();
        let mut wide = PreparedProgramCache::new(16);
        let mut prompt = PreparedProgramCache::new(16);
        let mut decode = PreparedProgramCache::new(16);
        let mut mtp = PreparedProgramCache::new(16);
        let mut packed: PreparedProgramCache<PackedProgramKey, Bundle> =
            PreparedProgramCache::new(16);

        // Include widest=1024 pinned so 144 is a true tail for `TailsAll` as well as eligible in all other modes.
        let p_pinned = tile(8192, 1024);
        prompt.insert_miss(p_pinned, Bundle::table(&[("p_pin", 128, None)]), |_| {});
        prompt.pin(p_pinned);

        let w1 = expert(0, 144);
        let w2 = expert(1, 144);
        let w_stock = expert(2, 144);
        wide.insert_miss(
            w1,
            Bundle::table(&[
                ("w1_dag0", 128, None),
                ("w1_dag1", 128, Some("w1 dag1 busy")),
                ("w1_dag2", 128, None),
            ]),
            |_| {},
        );
        wide.insert_miss(w2, Bundle::table(&[("w2_dag0", 256, None)]), |_| {});
        wide.insert_miss(w_stock, Bundle::stock("w_stock"), |_| {});

        let p_spare = tile(2048, 144);
        let p1 = tile(8192, 144);
        let p2 = tile(32768, 144);
        prompt.insert_miss(p_spare, Bundle::table(&[("p_spare", 128, None)]), |_| {});
        prompt.insert_miss(p1, Bundle::table(&[("p1_dag0", 128, None)]), |_| {});
        prompt.insert_miss(p2, Bundle::table(&[("p2_dag0", 128, None)]), |_| {});

        let d_cold1 = step(8192, 2, ExpertClass::Writing);
        let d_cold2 = step(8192, 5, ExpertClass::Writing);
        decode.insert_miss(d_cold1, Bundle::table(&[("d_cold1", 128, None)]), |_| {});
        decode.insert_miss(d_cold2, Bundle::table(&[("d_cold2", 128, None)]), |_| {});

        let m_spare = draft(2048);
        let m1 = draft(8192);
        mtp.insert_miss(m_spare, Bundle::table(&[("m_spare", 128, None)]), |_| {});
        mtp.insert_miss(m1, Bundle::table(&[("m1", 128, None)]), |_| {});

        let pk1 = packed_key(4, 4);
        let pk2 = packed_key(2, 4);
        packed.insert_miss(pk1, Bundle::table(&[("pk1", 128, None)]), |_| {});
        packed.insert_miss(pk2, Bundle::table(&[("pk2", 128, None)]), |_| {});

        let err = compact_tables_across_caches(
            mode,
            (0, 0),
            &guard,
            &mut owner,
            |o| (o.free_runs, o.largest_runs),
            &mut wide,
            &mut prompt,
            &mut decode,
            &mut mtp,
            &[p_spare],
            &[m_spare],
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            |b: &Bundle| b.holds_table,
            |f, m, s, r, rel| packed.make_room_matching_if_idle(f, &[], |_, v| m(v), s, r, rel),
            TableOwner::release_bundle,
        )
        .unwrap_err();
        assert!(left_something(&err) && err.contains("w1 dag1 busy"), "mode={mode:?} err={err}");
        assert_eq!(
            owner.attempted_pieces,
            vec!["w1_dag0", "w1_dag1", "w1_dag2"],
            "mode={mode:?}: must finish selected w1 bundle and select zero further victims"
        );
        assert!(wide.contains(&w2), "mode={mode:?}: second idle wide entry w2 must survive");
        assert!(wide.contains(&w_stock), "mode={mode:?}: zero-table wide entry must survive");
        assert_eq!(prompt.stats().evictions, 0, "mode={mode:?}: prompt cache must not be touched");
        assert_eq!(decode.stats().evictions, 0, "mode={mode:?}: decode cache must not be touched");
        assert_eq!(mtp.stats().evictions, 0, "mode={mode:?}: mtp cache must not be touched");
        assert_eq!(packed.stats().evictions, 0, "mode={mode:?}: packed cache must not be touched");
    }

    // 3. Failure in `prompt` (after `wide` succeeds) during `ReadingAll`, `Cold`, and `Full`,
    //    and failure in `packed` first victim `pk1` during `Full` when `pk2` is also eligible,
    //    plus steady-state `Full` verifying spare/pin/stock preservation across all 5 caches.
    for (fail_at, mode, want_pieces) in [
        (
            "p1",
            ReclaimMode::ReadingAll,
            vec!["w1", "w2", "p1_a", "p1_b"],
        ),
        (
            "d_cold1",
            ReclaimMode::Cold,
            vec!["w1", "w2", "p1_a", "p1_b", "p2", "dc1_a", "dc1_b"],
        ),
        (
            "pk1",
            ReclaimMode::Full,
            vec![
                "w1", "w2", "p1_a", "p1_b", "p2", "dc1_a", "dc1_b", "dc2", "m1", "dh1", "pk1_a",
                "pk1_b",
            ],
        ),
        (
            "none",
            ReclaimMode::Full,
            vec![
                "w1", "w2", "p1_a", "p1_b", "p2", "dc1_a", "dc1_b", "dc2", "m1", "dh1", "pk1_a",
                "pk1_b", "pk2",
            ],
        ),
    ] {
        let guard = SramFlightGuard::new();
        let mut owner = TableOwner::default();
        let mut wide = PreparedProgramCache::new(16);
        let mut prompt = PreparedProgramCache::new(16);
        let mut decode = PreparedProgramCache::new(16);
        let mut mtp = PreparedProgramCache::new(16);
        let mut packed: PreparedProgramCache<PackedProgramKey, Bundle> =
            PreparedProgramCache::new(16);

        let w_pin = expert(9, 1024);
        wide.insert_miss(w_pin, Bundle::table(&[("w_pin", 128, None)]), |_| {});
        wide.pin(w_pin);
        wide.insert_miss(expert(0, 512), Bundle::table(&[("w1", 128, None)]), |_| {});
        wide.insert_miss(expert(1, 512), Bundle::table(&[("w2", 128, None)]), |_| {});
        wide.insert_miss(expert(2, 512), Bundle::stock("w_stock"), |_| {});

        let p_spare = tile(2048, 512);
        let p_pin = tile(512, 1024);
        let p1 = tile(8192, 512);
        let p2 = tile(32768, 512);
        prompt.insert_miss(p_spare, Bundle::table(&[("p_spare", 128, None)]), |_| {});
        prompt.insert_miss(p_pin, Bundle::table(&[("p_pin", 128, None)]), |_| {});
        prompt.pin(p_pin);
        prompt.insert_miss(
            p1,
            Bundle::table(&[
                ("p1_a", 64, if fail_at == "p1" { Some("p1 busy") } else { None }),
                ("p1_b", 64, None),
            ]),
            |_| {},
        );
        prompt.insert_miss(p2, Bundle::table(&[("p2", 128, None)]), |_| {});
        prompt.insert_miss(tile(65536, 512), Bundle::stock("p_stock"), |_| {});

        let dc1 = step(8192, 2, ExpertClass::Writing);
        let dc2 = step(8192, 5, ExpertClass::Writing);
        let dh1 = step(8192, 1, ExpertClass::Writing);
        let dh_stock = step(8192, 4, ExpertClass::Writing);
        decode.insert_miss(
            dc1,
            Bundle::table(&[
                ("dc1_a", 64, if fail_at == "d_cold1" { Some("dc1 busy") } else { None }),
                ("dc1_b", 64, None),
            ]),
            |_| {},
        );
        decode.insert_miss(dc2, Bundle::table(&[("dc2", 128, None)]), |_| {});
        decode.insert_miss(dh1, Bundle::table(&[("dh1", 128, None)]), |_| {});
        decode.insert_miss(dh_stock, Bundle::stock("dh_stock"), |_| {});

        let m_spare = draft(2048);
        let m1 = draft(8192);
        mtp.insert_miss(m_spare, Bundle::table(&[("m_spare", 128, None)]), |_| {});
        mtp.insert_miss(m1, Bundle::table(&[("m1", 128, None)]), |_| {});
        mtp.insert_miss(draft(32768), Bundle::stock("m_stock"), |_| {});

        let pk1 = packed_key(4, 4);
        let pk2 = packed_key(2, 4);
        let pk_pin = packed_key(1, 4);
        packed.insert_miss(pk_pin, Bundle::table(&[("pk_pin", 128, None)]), |_| {});
        packed.pin(pk_pin);
        packed.insert_miss(
            pk1,
            Bundle::table(&[
                ("pk1_a", 64, if fail_at == "pk1" { Some("pk1 busy") } else { None }),
                ("pk1_b", 64, None),
            ]),
            |_| {},
        );
        packed.insert_miss(pk2, Bundle::table(&[("pk2", 128, None)]), |_| {});
        packed.insert_miss(packed_key(3, 4), Bundle::stock("pk_stock"), |_| {});

        let res = compact_tables_across_caches(
            mode,
            (0, 0),
            &guard,
            &mut owner,
            |o| (o.free_runs, o.largest_runs),
            &mut wide,
            &mut prompt,
            &mut decode,
            &mut mtp,
            &[p_spare],
            &[m_spare],
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            |b: &Bundle| b.holds_table,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            TableOwner::release_bundle,
            |b: &Bundle| b.holds_table,
            |f, m, s, r, rel| packed.make_room_matching_if_idle(f, &[], |_, v| m(v), s, r, rel),
            TableOwner::release_bundle,
        );
        assert_eq!(owner.attempted_pieces, want_pieces, "case={fail_at}");
        // Pinned, spared, and zero-table stock entries always survive in every cache!
        assert!(wide.contains(&w_pin) && wide.contains(&expert(2, 512)));
        assert!(
            prompt.contains(&p_pin)
                && prompt.contains(&p_spare)
                && prompt.contains(&tile(65536, 512))
        );
        assert!(decode.contains(&dh_stock));
        assert!(mtp.contains(&m_spare) && mtp.contains(&draft(32768)));
        assert!(packed.contains(&pk_pin) && packed.contains(&packed_key(3, 4)));

        if fail_at == "none" {
            assert_eq!(res, Ok(true));
        } else {
            let err = res.unwrap_err();
            assert!(left_something(&err), "case={fail_at} err={err}");
            if fail_at == "p1" {
                assert!(prompt.contains(&p2), "p2 must survive after p1 failure");
                assert_eq!(decode.stats().evictions, 0);
            } else if fail_at == "d_cold1" {
                assert!(decode.contains(&dc2) && decode.contains(&dh1));
                assert_eq!(mtp.stats().evictions, 0);
            } else if fail_at == "pk1" {
                assert!(packed.contains(&pk2), "pk2 must survive after pk1 failure in Full");
            }
        }
    }
}
