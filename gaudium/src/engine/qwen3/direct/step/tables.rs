//! The run tables of the programs that route experts. The firmware reads the runs of plain and
//! routed descriptors of such a program from a table in HBM, and the SDK keeps a small pool for all of
//! them. A load counts the runs before it lowers the programs it can do without.
use super::*;

/// The runs the SDK's pool holds (its `COMPACT_TABLE_PAGES`, 64 bytes a run).
pub(super) const POOL: usize = 128 * 4096 / 64;
/// The runs of a cache line, which no two tables share.
const LINE: usize = 2;

/// The tables so far. Programs with the same runs share one.
#[derive(Clone, Default)]
pub(in super::super) struct Tables {
    seen: BTreeSet<Vec<String>>,
    taken: usize,
}

impl Tables {
    /// The runs its tables take.
    #[cfg(test)]
    pub(super) const fn taken(&self) -> usize {
        self.taken
    }
    /// Counts `runs` runs of other tables.
    #[cfg(test)]
    pub(super) fn fill(&mut self, runs: usize) {
        self.taken += runs;
    }

    /// Counts the table of a section's program.
    pub(in super::super) fn add(&mut self, part: &Section) -> Result<()> {
        let table = runs(part)?;
        let taken = table.len().next_multiple_of(LINE);
        if !table.is_empty() && self.seen.insert(table) {
            self.taken += taken;
        }
        Ok(())
    }

    /// Counts the tables of `parts` if the pool still holds them all.
    // TODO(rusty-bends-overhaul): the tables of the programs counted never exceed the pool, and
    // those of `parts` are counted all or none.
    pub(super) fn fit<'a>(&mut self, parts: impl IntoIterator<Item = &'a Section>) -> Result<bool> {
        let mut all = self.clone();
        parts.into_iter().try_for_each(|p| all.add(p))?;
        let fit = all.taken <= POOL;
        if fit {
            *self = all;
        }
        Ok(fit)
    }
}

/// Whether the SDK refused a program for want of a table (it has no error of its own for that).
pub(super) fn full(e: &(dyn std::error::Error + 'static)) -> bool {
    e.to_string().contains("Compact MME table pages")
}

/// The runs of a program, one text each, and none for a program without experts. What the SDK
/// compares are the runs and the place of the route words; the text of a train shows both.
pub(super) fn runs(part: &Section) -> Result<Vec<String>> {
    let mut table: Vec<String> = vec![];
    if part.routed() == 0 {
        return Ok(table);
    }
    let mut plain = 0;
    for c in &part.calls {
        let Call::Routed(train, _) = c else {
            plain += c.tiles();
            continue;
        };
        if plain > 0 {
            table.push(format!("{plain}"));
        }
        plain = 0;
        let text = format!("{train:?}");
        let field = |from: &str, to: &str| text.split_once(from).and_then(|(_, t)| t.split_once(to)).map(|(p, _)| p).ok_or("a train without its runs");
        let place = field("routes: ", ", runs:")?;
        table.extend(field("runs: [", ", plans:")?.split("G2cfMmeCompactRun").skip(1).map(|r| format!("{place} {r}")));
    }
    if plain > 0 {
        table.push(format!("{plain}"));
    }
    Ok(table)
}
