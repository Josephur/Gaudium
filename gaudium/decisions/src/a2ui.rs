//! Whether a reply may use the agent-to-user-interface format, and where its instructions go in the conversation.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A2uiDecision {
    A2Off,
    A2Refused,
    A2NoCatalog,
    A2On,
}

/// requested: the request declares renderer capabilities
/// enabled:   the server was started with A2UI on
/// common:    one of the request's catalogs is one this server writes for
#[inline]
pub fn a2ui_decide(requested: bool, enabled: bool, common: bool) -> A2uiDecision {
    match requested {
        false => A2uiDecision::A2Off,
        true => match enabled {
        false => A2uiDecision::A2Refused,
        true => match common {
        false => A2uiDecision::A2NoCatalog,
        true => A2uiDecision::A2On,
    },
    },
    }
}

/// The A2UI instructions are added to the conversation.
#[inline]
pub fn a2ui_injects(d: A2uiDecision) -> bool {
    match d {
        A2uiDecision::A2On => true,
        _ => false,
    }
}

/// The request is refused (it asked for what this server does not offer).
#[inline]
pub fn a2ui_refuses(d: A2uiDecision) -> bool {
    match d {
        A2uiDecision::A2Refused => true,
        _ => false,
    }
}

/// The request runs, and the reply says its A2UI declaration was not applied.
#[inline]
pub fn a2ui_notes(d: A2uiDecision) -> bool {
    match d {
        A2uiDecision::A2NoCatalog => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A2uiPlace {
    A2Append,
    A2Insert,
}

/// A conversation that opens with a system message keeps one system message (the instructions are
/// appended to it); otherwise a system message is put first.
#[inline]
pub fn a2ui_place(first_is_system: bool) -> A2uiPlace {
    match first_is_system {
        true => A2uiPlace::A2Append,
        false => A2uiPlace::A2Insert,
    }
}

/// Messages in the conversation after the instructions went in.
#[inline]
pub fn a2ui_msg_count(n: u64, p: A2uiPlace) -> u64 {
    match p {
        A2uiPlace::A2Append => n,
        A2uiPlace::A2Insert => (1_u64).checked_add(n).expect("a number past 64 bits"),
    }
}

/// A request may list any number of catalog identifiers; only the first `limit` are compared.
#[inline]
pub fn a2ui_ids_scanned(listed: u64, limit: u64) -> u64 {
    (listed).min(limit)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A2PromptPick {
    A2PkKeep,
    A2PkLoad,
    A2PkReject,
}

/// changed: the stamp differs from the one seen last; valid: the new text passed every check
#[inline]
pub fn a2ui_prompt_pick(changed: bool, valid: bool) -> A2PromptPick {
    match changed {
        false => A2PromptPick::A2PkKeep,
        true => match valid {
        true => A2PromptPick::A2PkLoad,
        false => A2PromptPick::A2PkReject,
    },
    }
}

/// The new text replaces the served one.
#[inline]
pub fn a2ui_prompt_loads(p: A2PromptPick) -> bool {
    match p {
        A2PromptPick::A2PkLoad => true,
        _ => false,
    }
}

/// The server reports that the file was not taken.
#[inline]
pub fn a2ui_prompt_warns(p: A2PromptPick) -> bool {
    match p {
        A2PromptPick::A2PkReject => true,
        _ => false,
    }
}

/// The size check: a file with something in it, and no larger than the cap.
#[inline]
pub fn a2ui_prompt_size_ok(len: u64, cap: u64) -> bool {
    ((((len) > (0_u64))) && (((len) <= (cap))))
}
