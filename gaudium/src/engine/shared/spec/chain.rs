//! The accept rule of a chain of drafts, in its host form: which rows of a verify step are emitted.

/// Host twin of the chain branch of `gaudium_accept_t`: accepted draft count for one step.
pub fn chain_accept(ids: &[i32], tokens: &[i32]) -> usize {
    // the tokens run out at row `i`: every row before it matched its draft
    match chain_emit(ids, |i| tokens.get(i).copied().ok_or(i)) {
        Ok(toks) => toks.len().saturating_sub(1),
        Err(i) => i,
    }
}

/// The tokens a chain verify step of rows `ids` (`ids[0]` the last token, `ids[1..]` the drafts)
/// emits: row `i`'s token, `pick(i)`, for each row up to and including the first whose token is
/// not the next draft, or the last row. `pick` is called in row order and only for the rows
/// emitted, so a host sampler reads no row past the first miss. The one host form of the accept
/// rule (`chain_accept` is its count of accepted drafts).
// TODO(rusty-bends-overhaul): len(emit) == 1 + the longest i with ids[1..=i] == picks[0..i], at most ids.len().
pub fn chain_emit<E>(ids: &[i32], mut pick: impl FnMut(usize) -> Result<i32, E>) -> Result<Vec<i32>, E> {
    let mut toks = Vec::with_capacity(ids.len());
    for i in 0..ids.len() {
        let tok = pick(i)?;
        toks.push(tok);
        if i + 1 >= ids.len() || ids[i + 1] != tok {
            break;
        }
    }
    Ok(toks)
}

/// [host picks] The tokens a chain verify step emits for a host-picked request (penalties,
/// `logit_bias`, a grammar): [`chain_emit`] over the step's rows `ids` (at most the rows the step
/// computed and the tokens the budget leaves), each row's token from `pick(i)`, the shared
/// per-position pick (`Readout::pick` on row `i`'s logits). An end token ends the step: no row
/// after it is picked, so the grammar and the penalty ledger never see a token past it.
#[cfg(test)]
pub(crate) fn host_chain_emit(
    ids: &[i32],
    is_end: impl Fn(i32) -> bool,
    mut pick: impl FnMut(usize) -> Result<i32, String>,
) -> Result<Vec<i32>, String> {
    let mut ended = false;
    let mut toks = chain_emit(ids, |i| {
        if ended {
            // (only reached when the next draft is the end token too: no row is read)
            return Ok::<i32, String>(-1);
        }
        let tok = pick(i)?;
        ended = is_end(tok);
        Ok(tok)
    })?;
    if let Some(e) = toks.iter().position(|&t| t < 0) {
        toks.truncate(e);
    }
    Ok(toks)
}

/// [host picks] What the host's tokens `host` of a step at `cursor` change in the inputs the
/// card left for the next step, whose accept emitted `card`: `None` when they agree; otherwise
/// the row the next step resumes from (`a_in`, the host's accepted drafts), its cursor and its
/// row 0 (the host's last token).
// TODO(rusty-bends-overhaul): a fix resumes from a row the step computed (a < rows) and moves the cursor by exactly the tokens emitted.
#[cfg(test)]
pub(crate) fn host_fix(card: &[i32], host: &[i32], cursor: u64, rows: u64) -> Result<Option<(u64, u64, i32)>, String> {
    let Some(&last) = host.last() else {
        return Err("host pick: a verify step emitted no token".into());
    };
    let a = host.len() as u64 - 1;
    if a >= rows {
        return Err(format!("host pick: {} tokens from a step of {rows} rows", host.len()));
    }
    if card == host {
        return Ok(None);
    }
    let next = cursor
        .checked_add(host.len() as u64)
        .ok_or("host pick: the next cursor overflows")?;
    Ok(Some((a, next, last)))
}
