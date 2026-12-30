//! Reading a reply that is written as typed message blocks.

/// Where the reader is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MbState {
    MsOutside,
    MsHeader,
    MsThink,
    MsText,
    MsCall,
    MsDone,
}

/// What arrives next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MbEvent {
    MeHeader,
    MeOpenThink,
    MeOpenText,
    MeOpenCall,
    MeEnd,
    MeWords,
    MeStop,
    MeFinish,
}

/// What becomes of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MbAct {
    MaNone,
    MaReasoning,
    MaContent,
    MaName,
    MaCallText,
    MaReadCall,
    MaCutCall,
}

#[inline]
pub fn mb_next(s: MbState, e: MbEvent) -> MbState {
    match (s, e) {
        (MbState::MsDone, _) => MbState::MsDone,
        (_, MbEvent::MeStop) => MbState::MsDone,
        (_, MbEvent::MeFinish) => MbState::MsDone,
        (_, MbEvent::MeHeader) => MbState::MsHeader,
        (_, MbEvent::MeOpenThink) => MbState::MsThink,
        (_, MbEvent::MeOpenText) => MbState::MsText,
        (_, MbEvent::MeOpenCall) => MbState::MsCall,
        (_, MbEvent::MeEnd) => MbState::MsOutside,
        (st, MbEvent::MeWords) => st,
    }
}

/// Reasoning text is reasoning when the request splits it out, else visible content.
#[inline]
pub(crate) fn mb_think_act(split: bool) -> MbAct {
    match split {
        true => MbAct::MaReasoning,
        false => MbAct::MaContent,
    }
}

#[inline]
pub fn mb_act(s: MbState, e: MbEvent, split: bool) -> MbAct {
    match (s, e) {
        (MbState::MsDone, _) => MbAct::MaNone,
        (MbState::MsCall, MbEvent::MeWords) => MbAct::MaCallText,
        (MbState::MsCall, MbEvent::MeEnd) => MbAct::MaReadCall,
        (MbState::MsCall, _) => MbAct::MaCutCall,
        (MbState::MsThink, MbEvent::MeWords) => mb_think_act(split),
        (MbState::MsText, MbEvent::MeWords) => MbAct::MaContent,
        (MbState::MsOutside, MbEvent::MeWords) => MbAct::MaContent,
        (MbState::MsHeader, MbEvent::MeWords) => MbAct::MaName,
        (_, _) => MbAct::MaNone,
    }
}

/// The reader's state when the prompt ends inside a reasoning block (`reasoning_open`), or between blocks.
#[inline]
pub fn mb_start(reasoning_open: bool) -> MbState {
    match reasoning_open {
        true => MbState::MsThink,
        false => MbState::MsOutside,
    }
}

/// What a transition starts empty: nothing, the block's name, or the call's text (and a new call
/// in the reply's call lifecycle).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MbFresh {
    MfNone,
    MfName,
    MfCall,
}

#[inline]
pub(crate) fn mb_fresh_of(e: MbEvent, next: MbState) -> MbFresh {
    match (e, next) {
        (MbEvent::MeHeader, MbState::MsHeader) => MbFresh::MfName,
        (MbEvent::MeOpenCall, MbState::MsCall) => MbFresh::MfCall,
        (_, _) => MbFresh::MfNone,
    }
}

/// What the event `e` read in state `s` starts empty.
#[inline]
pub fn mb_fresh(s: MbState, e: MbEvent) -> MbFresh {
    mb_fresh_of(e, mb_next(s, e))
}

/// The tool-call content type opens a call only when the request offers tools; without tools the
/// block is read as text (its JSON is plain content).
#[inline]
pub fn mb_call_event(tools_on: bool) -> MbEvent {
    match tools_on {
        true => MbEvent::MeOpenCall,
        false => MbEvent::MeOpenText,
    }
}
