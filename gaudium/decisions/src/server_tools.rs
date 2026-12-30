//! Tools that the server runs itself: admission, routing, the call budget and what happens to a result.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvAdmit {
    SvNone,
    SvRun,
    SvProxyOff,
    SvForeign,
    SvTooMany,
}

/// The request names at most `most` servers.
#[inline]
pub(crate) fn sv_admit_fits(fits: bool) -> SvAdmit {
    match fits {
        true => SvAdmit::SvRun,
        false => SvAdmit::SvTooMany,
    }
}

/// asked:    tool servers the request names
/// proxy_on: the server offers the MCP proxy (its outbound connections go through the proxy's
///           allow rules, so without it there is nothing they may reach)
/// site_ok:  px_site_ok of the request that names the servers (a page of another site, open in a
///           browser that can reach the server, may not drive the proxy through this route either)
/// most:     servers one request may name
#[inline]
pub fn sv_admit(asked: u64, proxy_on: bool, site_ok: bool, most: u64) -> SvAdmit {
    match asked {
        0_u64 => SvAdmit::SvNone,
        __rb_n0 @ 1_u64..=u64::MAX => { let ap = __rb_n0 - 1_u64; match proxy_on {
        false => SvAdmit::SvProxyOff,
        true => match site_ok {
        false => SvAdmit::SvForeign,
        true => sv_admit_fits((((1_u64).checked_add(ap).expect("a number past 64 bits")) <= (most))),
    },
    } },
    }
}

/// The request runs with its tool servers.
#[inline]
pub fn sv_admit_runs(a: SvAdmit) -> bool {
    match a {
        SvAdmit::SvRun => true,
        _ => false,
    }
}

/// The request names no tool server (it runs as any other request).
#[inline]
pub fn sv_admit_is_none(a: SvAdmit) -> bool {
    match a {
        SvAdmit::SvNone => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvRoute {
    SvClient,
    SvServer,
    SvClash,
}

/// server_named: the name is one of the server-side tools of the request
/// client_named: the name is one of the client's own tools
/// A name of neither goes back to the client, as any call of an unknown tool does.
#[inline]
pub fn sv_route(server_named: bool, client_named: bool) -> SvRoute {
    match server_named {
        true => match client_named {
        true => SvRoute::SvClash,
        false => SvRoute::SvServer,
    },
        false => SvRoute::SvClient,
    }
}

/// The server runs the call.
#[inline]
pub fn sv_route_server(r: SvRoute) -> bool {
    match r {
        SvRoute::SvServer => true,
        _ => false,
    }
}

/// The name is both: the request is refused before it runs.
#[inline]
pub fn sv_route_clash(r: SvRoute) -> bool {
    match r {
        SvRoute::SvClash => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SvNext {
    SvStop,
    SvRunGoOn,
    SvRunStop,
    SvRunPause,
}

/// Rounds are left: generate again; none: stop, and the client may resume the turn.
#[inline]
pub(crate) fn sv_next_room(room: bool) -> SvNext {
    match room {
        true => SvNext::SvRunGoOn,
        false => SvNext::SvRunPause,
    }
}

/// After a generation round. ended: the round ended where the model ended it (end of sequence,
/// the call limit), not cut by the length limit, a stop string or a cancel; server / client: the
/// round's calls of server-side and of client tools; done: rounds generated so far, this one
/// included; most: rounds one request may generate.
///   SvStop      the reply ends with the round's own stop reason
///   SvRunGoOn   the server runs its calls and generates again
///   SvRunStop   the server runs its calls and stops: client calls wait for the client
///   SvRunPause  the server runs its calls and stops: no round is left
#[inline]
pub fn sv_next(ended: bool, server: u64, client: u64, done: u64, most: u64) -> SvNext {
    match ended {
        false => SvNext::SvStop,
        true => match server {
        0_u64 => SvNext::SvStop,
        __rb_n0 @ 1_u64..=u64::MAX => { let sp = __rb_n0 - 1_u64; match client {
        __rb_n0 @ 1_u64..=u64::MAX => { let cp = __rb_n0 - 1_u64; SvNext::SvRunStop },
        0_u64 => sv_next_room(((done) < (most))),
    } },
    },
    }
}

/// The server runs the round's server-side calls.
#[inline]
pub fn sv_runs(n: SvNext) -> bool {
    match n {
        SvNext::SvStop => false,
        _ => true,
    }
}

/// The reply stops for the client's own calls (`tool_use`), not because the rounds ran out.
#[inline]
pub fn sv_waits_client(n: SvNext) -> bool {
    match n {
        SvNext::SvRunStop => true,
        _ => false,
    }
}

/// Another round is generated.
#[inline]
pub(crate) fn sv_goes_on(n: SvNext) -> bool {
    match n {
        SvNext::SvRunGoOn => true,
        _ => false,
    }
}

/// Calls of a round the server runs, with `done` run before in this request and `most` allowed
/// per request; the rest are answered with an error result.
#[inline]
pub fn sv_calls_take(done: u64, asked: u64, most: u64) -> u64 {
    (asked).min((most).saturating_sub(done))
}

/// Bytes of one tool result put back into the prompt.
#[inline]
pub fn sv_result_keep(len: u64, cap: u64) -> u64 {
    (len).min(cap)
}

/// Whether another page of a server's tool list is asked for: the server gave a cursor, and
/// fewer than `most` pages were read.
#[inline]
pub fn sv_list_more(cursor: bool, pages: u64, most: u64) -> bool {
    match cursor {
        false => false,
        true => ((pages) < (most)),
    }
}

/// The output tokens the next round may generate: what is left of the request's limit `most`
/// after the `used` tokens of the rounds before.
#[inline]
pub fn sv_tokens_left(most: u64, used: u64) -> u64 {
    (most).saturating_sub(used)
}

/// Whether the loop generates another round: the round's decision goes on (`sv_goes_on`), and the
/// request has output tokens left. `limited`: the request set an output limit; `left`: what is
/// left of it (`sv_tokens_left`).
#[inline]
pub(crate) fn sv_round_goes_on(n: SvNext, limited: bool, left: u64) -> bool {
    match limited {
        false => sv_goes_on(n),
        true => ((sv_goes_on(n)) && (((left) > (0_u64)))),
    }
}

/// The round's decision goes on, but the request's output limit is spent: the reply stops there,
/// for the limit (`max_tokens`).
#[inline]
pub fn sv_budget_spent(n: SvNext, limited: bool, left: u64) -> bool {
    match limited {
        false => false,
        true => ((sv_goes_on(n)) && (((left) == (0_u64)))),
    }
}

/// Whether call `i` (0 first) of a round's server-side calls is sent to its server. whole: the model
/// finished the call (the parser did not close it at the end of generation); cancelled: the reply
/// was cancelled, or its client went away; take: the calls the round may run (sv_calls_take).
/// A call that does not run is answered with an error result.
#[inline]
pub fn sv_call_runs(whole: bool, cancelled: bool, i: u64, take: u64) -> bool {
    ((((whole) && ((!(cancelled))))) && (((i) < (take))))
}

/// After a round's calls ran: another round is generated only when the round's decision and the
/// output limit let it (sv_round_goes_on) and the reply was not cancelled.
#[inline]
pub fn sv_goes_on_live(cancelled: bool, n: SvNext, limited: bool, left: u64) -> bool {
    (((!(cancelled))) && (sv_round_goes_on(n, limited, left)))
}
