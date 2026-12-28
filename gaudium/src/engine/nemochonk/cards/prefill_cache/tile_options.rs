//! How a stage reads prompt tiles beyond their width: what runs in pieces of 1,024 rows, what the
//! command pages are kept for, and which programs the users share.
use crate::engine::nemochonk::cards::direct_stage::PREFILL_MIXER_CHUNK_ROWS;
use crate::engine::nemochonk::cards::stage_loader::StageFormats;
use crate::engine::nemochonk::experts::weights::DensePrecision;
use crate::engine::nemochonk::experts::wide::{
    parse_prefill_slot_h, DEFAULT_PREFILL_SLOT_H, MAX_WIDE_MOE_ROWS, PREFILL_SLOT_H_ENV, V2_MAX_WIDE_MOE_ROWS,
};
use crate::engine::nemochonk::runtime::engine::{
    parse_prefill_pool_pin, NEMOCHONK_TILE_ROWS, PREFILL_POOL_PIN_ENV, PREFILL_TILE_ENV,
};
use super::page_budget::{pool_pages, POOL_PAGES};
use std::path::PathBuf;

/// A larger pool for several lanes keeps the measured programs. The one-lane
/// wide defaults would also change the mixers, slot height and tile selection.
pub(crate) const LANE_TILES: [(&str, &str); 4] = [
    (PREFILL_TILE_ENV, "1024"),
    (PREFILL_SLOT_H_ENV, "32"),
    (PREFILL_POOL_PIN_ENV, "0"),
    (SPLIT_ENV, "0"),
];

const SPLIT_ENV: &str = "GAUDIUM_NEMO_PREFILL_SPLIT_MIXER";
const HOIST_ENV: &str = "GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS";
const ZERO_EDMA_ENV: &str = "GAUDIUM_NEMO_PREFILL_ZERO_EDMA";
const ADAPTIVE_ENV: &str = "GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE";
const SHORT_TILE_ENV: &str = "GAUDIUM_NEMO_PREFILL_SHORT_TILE";
const SHARE_LANES_ENV: &str = "GAUDIUM_NEMO_CROSS_LANE_CACHE";

/// The rows of an expert slot the engine chooses in the wide command area, for tiles wider than
/// 1,024 rows ([`TileOptions::slot_rows`]).
const WIDE_SLOT_H: u32 = 64;
/// The narrowest tile of a short prompt on several cards.
pub(crate) const SHORT_TILE_ROWS: u32 = 512;
/// The most pieces of 1,024 rows a tile has.
pub(crate) const MAX_PIECES: usize = 8;

/// Which hoisted mixers address the pieces of a tile in place, where the others copy each piece
/// into a staging buffer and back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum ZeroEdma {
    #[default]
    Off,
    /// Every kind of mixer whose pages fit.
    All,
    /// The recurrent mixers alone.
    Gdp,
    /// As `All` up to 8K, where the programs are prepared at the start; above it only what adds at
    /// most [`super::page_budget::AUTO_LONG_CTX_PAGES`].
    Auto,
}

/// How a tile wider than 1,024 rows runs its mixers and dense layers. The wide experts always take
/// the whole tile.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum MixerSplit {
    /// One program for each piece of 1,024 rows.
    #[default]
    Off,
    /// One program of 1,024 rows that runs once for each piece.
    Loop,
    /// The products that no row depends on another in run over the whole tile, outside the loop.
    Hoisted(ZeroEdma),
}

impl MixerSplit {
    /// The pieces of a tile of `rows` when it runs in a loop.
    // TODO(rusty-bends-overhaul): the pieces are whole, cover the tile and are at most MAX_PIECES.
    pub(crate) fn pieces(self, rows: u32) -> Option<u32> {
        let n = rows / PREFILL_MIXER_CHUNK_ROWS;
        (self != Self::Off && n > 1 && n as usize <= MAX_PIECES && rows.is_multiple_of(PREFILL_MIXER_CHUNK_ROWS))
            .then_some(n)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TileOptions {
    pub split: MixerSplit,
    /// The rows of an expert slot of the wide experts.
    pub slot_h: u32,
    /// Drop the programs of other context lengths before any expert or decode program.
    pub pool_pin: bool,
    /// On several cards the tile width follows the length of the prompt, and this is the width of
    /// the short ones.
    pub short_tile: Option<u32>,
    /// Programs that touch no user's state serve every user.
    pub share_lanes: bool,
    /// The command pages of a stage's session: those of the common area, or of the wide one where
    /// the process runs on that profile ([`crate::engine::direct_owner::wide_commands_of`]). The
    /// plan of a load and the stage that opens the card read it from the same two names.
    pub pool_pages: u64,
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            split: MixerSplit::Off,
            slot_h: DEFAULT_PREFILL_SLOT_H,
            pool_pin: false,
            short_tile: None,
            share_lanes: false,
            pool_pages: POOL_PAGES,
        }
    }
}

impl TileOptions {
    // TODO(rusty-bends-overhaul): a setting that needs another one is refused without it, never dropped.
    #[cfg(test)]
    pub(super) fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        Self::parse_in(get, None)
    }

    /// [`Self::parse`] with the command area of the load: `area` where the parent of a load chose
    /// it for the load it is starting, else that of the profile the process itself runs on (a
    /// worker's is the one its parent started it on).
    // TODO(rusty-bends-overhaul): a parent plans with its choice and a worker with the patch it was
    // started on, which is the one its parent planned with.
    pub(super) fn parse_in(get: impl Fn(&str) -> Option<String>, area: Option<u64>) -> Result<Self, String> {
        let word = |name: &str| get(name).map(|v| v.trim().to_owned()).filter(|v| !v.is_empty());
        let on = |name: &str| match word(name).as_deref() {
            None | Some("0") => Ok(false),
            Some("1") => Ok(true),
            Some(other) => Err(format!("{name} is 0 or 1, not {other:?}")),
        };
        let direct = match word(ZERO_EDMA_ENV).map(|v| v.to_ascii_lowercase()).as_deref() {
            None | Some("0") => ZeroEdma::Off,
            Some("1") => ZeroEdma::All,
            Some("gdp") => ZeroEdma::Gdp,
            Some("auto") => ZeroEdma::Auto,
            Some(other) => return Err(format!("{ZERO_EDMA_ENV} is 0, 1, gdp or auto, not {other:?}")),
        };
        let pool_pages = {
            let [config, images] = ["SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH"].map(|name| get(name).map(PathBuf::from));
            pool_pages(area.unwrap_or_else(|| crate::engine::direct_owner::wide_commands_of(config.as_deref(), images.as_deref())))
        };
        // In the wide command area the engine chooses what a wide tile needs, each where its name is
        // unset: mixers in pieces, expert slots of 64 rows and the pin. A name that is set, to 0 as
        // well, keeps its meaning, and so does a load in the common area.
        let chosen = |names: &[&str]| pool_pages > POOL_PAGES && names.iter().all(|name| word(name).is_none());
        let hoist = on(HOIST_ENV)?;
        let pieces = on(SPLIT_ENV)? || (chosen(&[SPLIT_ENV]) && !hoist && direct == ZeroEdma::Off);
        let split = match (pieces, hoist, direct) {
            (true, true, direct) => MixerSplit::Hoisted(direct),
            (_, _, direct) if direct != ZeroEdma::Off => {
                return Err(format!("{ZERO_EDMA_ENV} needs {SPLIT_ENV}=1 and {HOIST_ENV}=1"));
            }
            (false, true, _) => return Err(format!("{HOIST_ENV}=1 needs {SPLIT_ENV}=1")),
            (true, false, _) => MixerSplit::Loop,
            (false, false, _) => MixerSplit::Off,
        };
        let short = match word(SHORT_TILE_ENV).as_deref() {
            None | Some("1024") => NEMOCHONK_TILE_ROWS,
            Some("512") => SHORT_TILE_ROWS,
            Some(other) => return Err(format!("{SHORT_TILE_ENV} is 512 or 1024, not {other:?}")),
        };
        let adaptive = on(ADAPTIVE_ENV)?;
        if short == SHORT_TILE_ROWS && !adaptive {
            return Err(format!("{SHORT_TILE_ENV}=512 needs {ADAPTIVE_ENV}=1"));
        }
        Ok(Self {
            split,
            slot_h: if chosen(&[PREFILL_SLOT_H_ENV]) { WIDE_SLOT_H } else { parse_prefill_slot_h(get(PREFILL_SLOT_H_ENV).as_deref())? },
            pool_pin: chosen(&[PREFILL_POOL_PIN_ENV]) || parse_prefill_pool_pin(get(PREFILL_POOL_PIN_ENV).as_deref())?,
            short_tile: adaptive.then_some(short),
            share_lanes: on(SHARE_LANES_ENV)?,
            pool_pages,
        })
    }

    /// Whether a stage keeps two tile widths resident: the one its cards were opened with and
    /// 1,024 rows, for short prompts and the rest of long ones. Only the wide command area has
    /// the pages for both, and only the pin keeps other context lengths out of them.
    pub(crate) const fn two_resident(&self) -> bool {
        self.pool_pin && self.wide_commands() > 0
    }

    /// The widest tile whose load on `cards` cards takes the chained schedule without being asked:
    /// on one card the widest one the engine admits by itself, on more cards 1,024 rows, the
    /// widest their chain was measured with.
    // TODO(rusty-bends-overhaul): the plan of a load and the stage that opens the card name the same
    // width, so a chain the plan kept scratch for is the chain the stage runs.
    pub(crate) const fn auto_chain_rows(&self, cards: usize) -> u32 {
        if cards == 1 && self.two_resident() { MAX_WIDE_MOE_ROWS } else { NEMOCHONK_TILE_ROWS }
    }

    /// The width of a prompt's tiles on cards opened with tiles of `full`, where the length of
    /// the prompt asks for `rows`: with two resident widths, one of those two.
    // TODO(rusty-bends-overhaul): with two resident widths no prompt asks for a third one.
    pub(crate) fn resident_width(&self, rows: u32, full: u32) -> u32 {
        if self.two_resident() && rows < full { NEMOCHONK_TILE_ROWS.min(full) } else { rows.min(full) }
    }

    /// The rows a masked prompt cuts its rest into below a full tile of `full`: with two resident
    /// widths the narrow one, which is prepared at the start, so the rest never asks for a third
    /// width. Without them `None`, and the rest takes its largest power of two.
    // TODO(rusty-bends-overhaul): `Some` only where the narrow width is resident beside a wider full one.
    pub(crate) const fn rest_rows(&self, full: u32) -> Option<usize> {
        if self.two_resident() && full > NEMOCHONK_TILE_ROWS { Some(NEMOCHONK_TILE_ROWS as usize) } else { None }
    }

    /// The bytes of commands a stage with these settings asks for beyond the common ones.
    pub(crate) const fn wide_commands(&self) -> u64 {
        self.pool_pages.saturating_sub(POOL_PAGES) * 4096
    }

    /// The slot height of the experts of a tile of `rows`. In the wide command area the height that
    /// was asked for is that of tiles wider than 1,024 rows, and narrower tiles keep the common one:
    /// their experts have few rows each, so slots of 64 rows are mostly padding (a tile of 1,024
    /// rows ran 280 ms with them and 247 to 251 ms with slots of 32).
    // TODO(rusty-bends-overhaul): the height a program is built with is the one its pages and its
    // scratch were counted with; outside the wide command area it is the one asked for.
    pub(crate) const fn slot_rows(&self, rows: u32) -> u32 {
        if self.wide_commands() > 0 && rows <= NEMOCHONK_TILE_ROWS { DEFAULT_PREFILL_SLOT_H } else { self.slot_h }
    }

    /// The widest tile these settings run.
    pub(crate) fn max_rows(&self) -> u32 {
        if self.slot_h >= 64 && self.split != MixerSplit::Off && self.pool_pin {
            V2_MAX_WIDE_MOE_ROWS
        } else {
            MAX_WIDE_MOE_ROWS
        }
    }

    // TODO(rusty-bends-overhaul): no card opens with tiles above 4,096 rows unless the experts have
    // slots of 64 rows, the mixers run in pieces and one context length is resident at a time.
    pub(crate) fn check_rows(&self, rows: u32) -> Result<(), String> {
        if rows == 0 || rows > V2_MAX_WIDE_MOE_ROWS {
            return Err(format!("requested prefill tile_rows {rows} outside NemoChonk range 1..={V2_MAX_WIDE_MOE_ROWS}"));
        }
        if rows > self.max_rows() {
            return Err(format!(
                "{PREFILL_TILE_ENV}={rows} needs {PREFILL_SLOT_H_ENV}=64, {SPLIT_ENV}=1 and {PREFILL_POOL_PIN_ENV}=1"
            ));
        }
        Ok(())
    }

    /// Refuses, before a card opens, the weight formats and attention settings these have no programs for.
    // TODO(rusty-bends-overhaul): a load that runs in pieces has a program for each of its formats.
    pub(crate) fn check_formats(&self, rows: u32, formats: &StageFormats) -> Result<(), String> {
        if self.split == MixerSplit::Off || rows <= PREFILL_MIXER_CHUNK_ROWS {
            return Ok(());
        }
        if formats.checked_tiles(rows) {
            return Err(format!("{SPLIT_ENV}=1 needs FP8 experts (GAUDIUM_NEMO_MOE_V2=1), not a load all in BF16"));
        }
        let bf16 = [formats.recurrent_mixers, formats.attention_mixers] == [DensePrecision::Bf16; 2];
        if !bf16 && matches!(self.split, MixerSplit::Hoisted(_)) {
            return Err(format!("{HOIST_ENV}=1 runs BF16 mixers only, not GAUDIUM_NEMO_MIXERS=fp8 or GAUDIUM_NEMO_FULL_FP8=1"));
        }
        Ok(())
    }

    /// The width of the tiles of a prompt with `left` unread rows on `cards` cards that hold tiles
    /// of `rows`.
    ///
    /// Short prompts need enough tiles to keep every card busy: twice as many as there are cards.
    /// With 512 as the short width there are only two widths, so no prompt waits for a third set
    /// of programs.
    // TODO(rusty-bends-overhaul): a width in 512..=rows; one card or no setting keeps `rows`.
    pub(crate) fn prompt_width(&self, left: usize, rows: u32, cards: usize) -> u32 {
        let Some(short) = self.short_tile.filter(|_| cards > 1 && rows > SHORT_TILE_ROWS) else {
            return rows;
        };
        let (unit, tiles) = (NEMOCHONK_TILE_ROWS as usize, cards.saturating_mul(2));
        if short == SHORT_TILE_ROWS {
            return if left <= tiles.saturating_mul(unit) { short } else { rows };
        }
        let mut width = rows;
        while width > NEMOCHONK_TILE_ROWS {
            if left / width as usize >= tiles {
                return width;
            }
            width /= 2;
        }
        if left <= cards.saturating_mul(unit) { SHORT_TILE_ROWS } else { NEMOCHONK_TILE_ROWS.min(rows) }
    }

    /// Prompts up to 8K run in tiles of 512 rows, beside the full width for the longer ones.
    pub(crate) fn two_widths(&self, rows: u32, cards: usize) -> bool {
        self.short_tile == Some(SHORT_TILE_ROWS) && cards > 1 && rows > SHORT_TILE_ROWS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(vars: &[(&str, &str)]) -> Result<TileOptions, String> {
        TileOptions::parse(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()))
    }

    #[test]
    fn slots_of_64_rows_are_for_tiles_wider_than_1024_rows_in_the_wide_command_area() {
        let wide = TileOptions { slot_h: 64, pool_pages: pool_pages(96 << 20), ..Default::default() };
        assert_eq!([512, 1_024, 2_048, 4_096, 8_192].map(|rows| wide.slot_rows(rows)), [32, 32, 64, 64, 64]);
        // Elsewhere, and with the common height, every width has the height that was asked for.
        let common = TileOptions { slot_h: 64, ..Default::default() };
        assert_eq!([512, 1_024, 4_096].map(|rows| common.slot_rows(rows)), [64; 3]);
        let low = TileOptions { pool_pages: wide.pool_pages, ..Default::default() };
        assert_eq!([512, 1_024, 4_096].map(|rows| low.slot_rows(rows)), [32; 3]);
    }

    #[test]
    fn the_wide_command_area_chooses_what_is_unset_and_keeps_what_is_set() {
        let wide = [("SCAL_CFG_OVERRIDE_PATH", "/p/config-wide.json"), ("HABANA_SCAL_BIN_PATH", "/p/images")];
        let with = |more: &[(&'static str, &'static str)]| set(&[&wide[..], more].concat());
        let o = with(&[]).unwrap();
        assert_eq!((o.split, o.slot_h, o.pool_pin), (MixerSplit::Loop, 64, true));
        assert!(o.two_resident() && o.auto_chain_rows(1) == 4_096 && o.auto_chain_rows(4) == 1_024 && o.check_rows(4_096).is_ok());
        assert_eq!([512, 1_024, 4_096].map(|rows| o.slot_rows(rows)), [32, 32, 64]);
        // Each name that is set keeps its meaning, also when it says 0, and leaves the others chosen.
        for (name, value, want) in [
            (SPLIT_ENV, "0", (MixerSplit::Off, 64, true)),
            (SPLIT_ENV, "1", (MixerSplit::Loop, 64, true)),
            (PREFILL_SLOT_H_ENV, "32", (MixerSplit::Loop, 32, true)),
            (PREFILL_POOL_PIN_ENV, "0", (MixerSplit::Loop, 64, false)),
            (PREFILL_POOL_PIN_ENV, "1", (MixerSplit::Loop, 64, true)),
        ] {
            let o = with(&[(name, value)]).unwrap();
            assert_eq!((o.split, o.slot_h, o.pool_pin), want, "{name}={value}");
        }
        assert_eq!(with(&[(SPLIT_ENV, "1"), (HOIST_ENV, "1")]).unwrap().split, MixerSplit::Hoisted(ZeroEdma::Off));
        // A setting that needs another one is refused as in the common area, never completed.
        assert!(with(&[(HOIST_ENV, "1")]).unwrap_err().contains(SPLIT_ENV));
        assert!(with(&[(ZERO_EDMA_ENV, "1")]).unwrap_err().contains(SPLIT_ENV));
        assert_eq!(with(&[(HOIST_ENV, "0"), (ZERO_EDMA_ENV, "0")]).unwrap().split, MixerSplit::Loop);
        // Without the pin one width is resident, and the chain keeps its range.
        let loose = with(&[(PREFILL_POOL_PIN_ENV, "0")]).unwrap();
        assert!(!loose.two_resident() && loose.auto_chain_rows(1) == 1_024);
        // The common area chooses nothing.
        let common = set(&[]).unwrap();
        assert_eq!(common, TileOptions::default());
        assert!(!common.two_resident() && common.auto_chain_rows(1) == 1_024);
        let pinned = set(&[(PREFILL_POOL_PIN_ENV, "1")]).unwrap();
        assert!(!pinned.two_resident() && pinned.auto_chain_rows(1) == 1_024);
    }

    #[test]
    fn a_parents_choice_and_else_the_profile_give_the_command_area() {
        let wide = [("SCAL_CFG_OVERRIDE_PATH", "/p/config-wide.json"), ("HABANA_SCAL_BIN_PATH", "/p/images")];
        let pages = |vars: &[(&str, &str)], area| {
            TileOptions::parse_in(|name| vars.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()), area).map(|o| o.pool_pages)
        };
        let (common, more) = (POOL_PAGES, POOL_PAGES + 24_576);
        for (vars, area, want) in [
            // A process by itself, and a worker: the patch it was started on.
            (&[][..], None, common),
            (&wide[..], None, more),
            // A parent plans with its choice, whatever its own profile says.
            (&[][..], Some(96 << 20), more),
            (&wide[..], Some(0), common),
        ] {
            assert_eq!(pages(vars, area), Ok(want), "{vars:?} {area:?}");
        }
        // The engine's other choices follow the area that was chosen, not the profile.
        let chosen = TileOptions::parse_in(|_| None, Some(96 << 20)).unwrap();
        assert_eq!((chosen.split, chosen.slot_h, chosen.pool_pin), (MixerSplit::Loop, 64, true));
        let kept = TileOptions::parse_in(|name| wide.iter().find(|(n, _)| *n == name).map(|(_, v)| (*v).to_owned()), Some(0)).unwrap();
        assert_eq!((kept.split, kept.slot_h, kept.pool_pin), (MixerSplit::Off, TileOptions::default().slot_h, false));
    }

    #[test]
    fn with_two_resident_widths_no_prompt_asks_for_a_third() {
        let two = TileOptions { pool_pin: true, pool_pages: pool_pages(96 << 20), ..Default::default() };
        for full in [1_024, 2_048, 4_096] {
            for rows in [1_024, 2_048, 4_096, 8_192] {
                let got = two.resident_width(rows, full);
                assert_eq!(got, if rows >= full { full } else { 1_024 }, "{rows} of {full}");
                // One resident width: the width the length asked for, never above the cards'.
                for one in [TileOptions { pool_pin: true, ..Default::default() }, TileOptions { pool_pages: two.pool_pages, ..Default::default() }] {
                    assert_eq!(one.resident_width(rows, full), rows.min(full));
                }
            }
        }
    }

    #[test]
    fn only_the_wide_patch_of_the_process_own_images_gives_more_command_pages() {
        let (config, images) = ("SCAL_CFG_OVERRIDE_PATH", "HABANA_SCAL_BIN_PATH");
        let wide = set(&[(config, "/p/config-wide.json"), (images, "/p/images")]).unwrap();
        assert_eq!((wide.pool_pages, wide.wide_commands()), (POOL_PAGES + 24_576, 96 << 20));
        for vars in [
            vec![],
            vec![(config, "/p/config-wide.json")],
            vec![(images, "/p/images")],
            vec![(config, "/p/config.json"), (images, "/p/images")],
            vec![(config, "/p/mme-sram-wide.json"), (images, "/p/images")],
            vec![(config, "/p/config-wide.json"), (images, "/q/images")],
            vec![(config, "config-wide.json"), (images, "images")],
        ] {
            let o = set(&vars).unwrap();
            assert_eq!((o.pool_pages, o.wide_commands()), (POOL_PAGES, 0), "{vars:?}");
        }
    }

    #[test]
    fn a_setting_without_the_one_it_needs_is_refused() {
        assert_eq!(set(&[]), Ok(TileOptions::default()));
        let (split, hoist) = ((SPLIT_ENV, "1"), (HOIST_ENV, "1"));
        assert_eq!(set(&[split]).unwrap().split, MixerSplit::Loop);
        for (word, direct) in [("0", ZeroEdma::Off), ("1", ZeroEdma::All), ("GDP", ZeroEdma::Gdp), ("auto", ZeroEdma::Auto)] {
            assert_eq!(set(&[split, hoist, (ZERO_EDMA_ENV, word)]).unwrap().split, MixerSplit::Hoisted(direct));
            for less in [vec![], vec![split], vec![hoist]] {
                let vars: Vec<_> = less.into_iter().chain([(ZERO_EDMA_ENV, word)]).collect();
                let refused = direct != ZeroEdma::Off || vars.contains(&hoist);
                assert_eq!(set(&vars).is_err(), refused, "{vars:?}");
            }
        }
        assert!(set(&[(SHORT_TILE_ENV, "512")]).unwrap_err().contains(ADAPTIVE_ENV));
        assert_eq!(set(&[(ADAPTIVE_ENV, "1"), (SHORT_TILE_ENV, "512")]).unwrap().short_tile, Some(512));
        assert_eq!(set(&[(ADAPTIVE_ENV, "1")]).unwrap().short_tile, Some(1_024));
        assert!(set(&[(SHARE_LANES_ENV, "1")]).unwrap().share_lanes);
        for name in [SPLIT_ENV, HOIST_ENV, ZERO_EDMA_ENV, ADAPTIVE_ENV, SHORT_TILE_ENV, SHARE_LANES_ENV, PREFILL_SLOT_H_ENV, PREFILL_POOL_PIN_ENV] {
            assert!(set(&[(name, "2")]).unwrap_err().contains(name), "{name}");
        }
    }

    #[test]
    fn tiles_of_8192_rows_need_all_three_settings() {
        for bits in 0..8u32 {
            let on = |b: u32| bits & (1 << b) != 0;
            let o = TileOptions {
                split: if on(0) { MixerSplit::Loop } else { MixerSplit::Off },
                slot_h: if on(1) { 64 } else { 32 },
                pool_pin: on(2),
                ..Default::default()
            };
            assert_eq!(o.check_rows(8_192).is_ok(), bits == 7, "{o:?}");
            assert!(o.check_rows(4_096).is_ok() && o.check_rows(0).is_err() && o.check_rows(16_384).is_err());
        }
        for rows in [512, 1_024, 1_536, 16_384] {
            assert_eq!(MixerSplit::Loop.pieces(rows), None);
        }
        for n in [2, 3, 4, 8] {
            assert_eq!(MixerSplit::Loop.pieces(n * 1_024), Some(n));
            assert_eq!(MixerSplit::Off.pieces(n * 1_024), None);
        }
    }

    #[test]
    fn short_prompts_on_several_cards_take_narrow_tiles() {
        let o = |short_tile| TileOptions { short_tile, ..Default::default() };
        for left in [1usize, 4_096, 8_192, 262_144] {
            assert_eq!(o(None).prompt_width(left, 4_096, 4), 4_096);
            assert_eq!(o(Some(512)).prompt_width(left, 4_096, 1), 4_096);
            assert_eq!(o(Some(512)).prompt_width(left, 512, 4), 512);
        }
        for (left, by_length, two) in [
            (1usize, 512, 512),
            (4_096, 512, 512),
            (4_097, 1_024, 512),
            (8_192, 1_024, 512),
            (8_193, 1_024, 4_096),
            (16_384, 2_048, 4_096),
            (32_767, 2_048, 4_096),
            (32_768, 4_096, 4_096),
            (262_144, 4_096, 4_096),
        ] {
            assert_eq!(o(Some(1_024)).prompt_width(left, 4_096, 4), by_length, "{left}");
            assert_eq!(o(Some(512)).prompt_width(left, 4_096, 4), two, "{left}");
        }
        assert!(o(Some(512)).two_widths(4_096, 4) && !o(Some(512)).two_widths(4_096, 1) && !o(Some(1_024)).two_widths(4_096, 4));
    }

    #[test]
    fn pieces_run_only_in_formats_that_have_their_programs() {
        let flash = crate::engine::nemochonk::spec::tests::flash_spec_for_tests();
        let formats = |full: Option<&str>, v2: &str| {
            StageFormats::resolve(&flash, crate::engine::nemochonk::cards::stage_loader::FormatVars {
                moe_v2: Some(v2),
                full_fp8: full,
                ..Default::default()
            })
            .unwrap()
        };
        let (bf16, hybrid, full) = (formats(None, "0"), formats(None, "1"), formats(Some("1"), "1"));
        for (split, ok) in [
            (MixerSplit::Off, [true, true, true]),
            (MixerSplit::Loop, [false, true, true]),
            (MixerSplit::Hoisted(ZeroEdma::Auto), [false, true, false]),
        ] {
            let o = TileOptions { split, ..Default::default() };
            assert_eq!([&bf16, &hybrid, &full].map(|f| o.check_formats(4_096, f).is_ok()), ok, "{split:?}");
            assert!([&bf16, &hybrid, &full].iter().all(|f| o.check_formats(1_024, f).is_ok()));
        }
    }
}
