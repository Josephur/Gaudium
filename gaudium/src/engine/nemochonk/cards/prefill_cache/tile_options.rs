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

const SPLIT_ENV: &str = "GAUDIUM_NEMO_PREFILL_SPLIT_MIXER";
const HOIST_ENV: &str = "GAUDIUM_NEMO_PREFILL_HOIST_MIXER_GEMMS";
const ZERO_EDMA_ENV: &str = "GAUDIUM_NEMO_PREFILL_ZERO_EDMA";
const ADAPTIVE_ENV: &str = "GAUDIUM_NEMO_PREFILL_ADAPTIVE_TILE";
const SHORT_TILE_ENV: &str = "GAUDIUM_NEMO_PREFILL_SHORT_TILE";
const SHARE_LANES_ENV: &str = "GAUDIUM_NEMO_CROSS_LANE_CACHE";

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
}

impl Default for TileOptions {
    fn default() -> Self {
        Self {
            split: MixerSplit::Off,
            slot_h: DEFAULT_PREFILL_SLOT_H,
            pool_pin: false,
            short_tile: None,
            share_lanes: false,
        }
    }
}

impl TileOptions {
    // TODO(rusty-bends-overhaul): a setting that needs another one is refused without it, never dropped.
    pub(super) fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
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
        let split = match (on(SPLIT_ENV)?, on(HOIST_ENV)?, direct) {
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
            slot_h: parse_prefill_slot_h(get(PREFILL_SLOT_H_ENV).as_deref())?,
            pool_pin: parse_prefill_pool_pin(get(PREFILL_POOL_PIN_ENV).as_deref())?,
            short_tile: adaptive.then_some(short),
            share_lanes: on(SHARE_LANES_ENV)?,
        })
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
