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

fn sum<K: Ord + Clone>(cache: &PreparedProgramCache<K, usize>) -> usize {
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
        (self.decode.iter().map(|(k, _)| *k).filter(hot).collect(), self.mtp.iter().map(|(k, _)| k.clone()).collect())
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
                        pool.$cache.try_insert_miss(key.clone(), pages, &[], |_| panic!("count")).unwrap();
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
