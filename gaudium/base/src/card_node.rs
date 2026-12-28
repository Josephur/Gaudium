//! Which of the machine's cards this process means: its control node and the driver's number of it.
//!
//! A machine may have several cards: [`control_node`] says which one is meant, and it never guesses.
//! It opens no card. The three texts it reads (a card's number, a card's path, a control node's name)
//! are read by [`Readers`], so that a caller with checked readers of its own shares the choice.

use crate::card_meter;
use std::path::{Path, PathBuf};

/// Where the driver puts the nodes of its cards.
pub const NODES: &str = "/dev/accel";
/// Names the card of this process by its control node, on a machine with several.
pub const CARD_CONTROL_ENV: &str = "GAUDIUM_CARD_CONTROL";
/// The driver's number of that card: it names the card too, where no control node is named.
pub const ACCEL_INDEX_ENV: &str = "GAUDI_CARD_ACCEL_INDEX";

/// What reads the texts that name a card.
pub struct Readers {
    /// The number in [`ACCEL_INDEX_ENV`].
    pub index: fn(&str) -> Option<u32>,
    /// `/dev/accel/accel5` -> `/dev/accel/accel_controlD5`.
    pub control_beside: fn(&str) -> Option<PathBuf>,
    /// The card's number in the path of its control node.
    pub number_of: fn(&Path) -> Option<u32>,
}

/// The readers of this crate.
pub const READERS: Readers = Readers {
    index: |s| s.trim().parse().ok(),
    control_beside,
    number_of: |node| control_number(node.file_name()?.to_str()?),
};

/// The control node of the card this process has open; before it opens one, the node that
/// `GAUDIUM_CARD_CONTROL` names or whose number `GAUDI_CARD_ACCEL_INDEX` is, or the only one of this
/// machine. `Ok(None)`: no card is here.
/// An error says why it is not known which of several cards is meant.
pub fn control_node(by: &Readers) -> Result<Option<PathBuf>, String> {
    let open = card_meter::handles("self").map_err(|e| format!("cannot tell which card this process has open: {e}"))?;
    let named = name_of(std::env::var(CARD_CONTROL_ENV).ok(), std::env::var(ACCEL_INDEX_ENV).ok(), by);
    node_of(open.into_iter().map(|(_, card)| card).collect(), named.as_deref(), Path::new(NODES), by)
}

/// The driver's number of the card of [`control_node`].
pub fn card_number() -> Result<Option<u32>, String> {
    Ok(control_node(&READERS)?.and_then(|n| (READERS.number_of)(&n)))
}

/// The control node that the environment names: `node`, else that of the card with this `number`.
pub fn name_of(node: Option<String>, number: Option<String>, by: &Readers) -> Option<String> {
    let node = node.filter(|n| !n.is_empty() && !n.starts_with("scan:"));
    node.or_else(|| Some(format!("{NODES}/accel_controlD{}", (by.index)(&number?)?)))
}

/// `/dev/accel/accel5` -> `/dev/accel/accel_controlD5`.
pub fn control_beside(card: &str) -> Option<PathBuf> {
    let digits = card.trim_start_matches(|c: char| !c.is_ascii_digit());
    card_meter::is_card(card).then(|| PathBuf::from(format!("{}_controlD{digits}", &card[..card.len() - digits.len()])))
}

/// The card's number in the file name of its control node.
pub fn control_number(file_name: &str) -> Option<u32> {
    file_name.rsplit_once("_controlD")?.1.parse().ok()
}

// TODO(rusty-bends-overhaul): a node is returned only if it is the open card's, or none is open and it is
// the named one, or none is named and it is the only one; an open card that is not the named one is an error.
pub fn node_of(mut open: Vec<String>, named: Option<&str>, nodes: &Path, by: &Readers) -> Result<Option<PathBuf>, String> {
    let named = named.map(PathBuf::from);
    open.sort();
    open.dedup();
    match &open[..] {
        [] => {}
        [card] => {
            let node = (by.control_beside)(card).ok_or_else(|| format!("{card} is not a card"))?;
            let real = |p: &Path| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
            return match named {
                Some(n) if real(&n) != real(&node) => Err(format!("this process has {card} open, but {} was named as its card", n.display())),
                _ => Ok(Some(node)),
            };
        }
        cards => return Err(format!("this process has {} cards open ({}), so a question must name its card", cards.len(), cards.join(", "))),
    }
    if named.is_some() {
        return Ok(named);
    }
    let mut here: Vec<PathBuf> = std::fs::read_dir(nodes).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| (by.number_of)(p).is_some()).collect();
    here.sort();
    if here.len() > 1 {
        let list = here.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(", ");
        return Err(format!("this machine has {} cards ({list}): name the control node of the one to use in {CARD_CONTROL_ENV}", here.len()));
    }
    Ok(here.pop())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_readers_of_this_crate_find_the_open_the_named_and_the_only_card() {
        let number = |node: Option<PathBuf>| node.and_then(|n| (READERS.number_of)(&n));
        let missing = Path::new("/nonexistent/accel");
        let of = |open: &[&str], named: Option<&str>| node_of(open.iter().map(|s| s.to_string()).collect(), named, missing, &READERS).map(number);
        assert_eq!(of(&["/dev/accel/accel7", "/dev/accel/accel7"], None), Ok(Some(7)));
        assert!(of(&["/dev/accel/accel7", "/dev/accel/accel1"], None).is_err());
        assert!(of(&["/dev/accel/accel7"], Some("/dev/accel/accel_controlD1")).is_err());
        assert!(of(&["/dev/null"], None).is_err());
        assert_eq!(of(&[], None), Ok(None));
        let named = |node: Option<&str>, n: Option<&str>| name_of(node.map(Into::into), n.map(Into::into), &READERS);
        assert_eq!(of(&[], named(None, Some(" 12 ")).as_deref()), Ok(Some(12)));
        assert_eq!(of(&[], named(Some("/dev/accel/accel_controlD3"), Some("12")).as_deref()), Ok(Some(3)));
        assert_eq!((named(Some(""), None), named(None, Some("two"))), (None, None));

        let one = std::env::temp_dir().join(format!("gaudium-card-node-{}", std::process::id()));
        std::fs::create_dir_all(&one).unwrap();
        for file in ["accel4", "accel_controlD4"] {
            std::fs::write(one.join(file), "").unwrap();
        }
        assert_eq!(node_of(vec![], None, &one, &READERS).map(number), Ok(Some(4)));
        std::fs::remove_dir_all(&one).unwrap();
    }
}
