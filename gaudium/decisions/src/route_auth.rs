//! Whether a request without a key may reach a route.
//!
//! Closed by default: a request the route table does not list needs the key, unless it is a read
//! outside the API's paths (a Web UI file). Only the Web UI's files and the liveness probe are
//! served without the key; every route that reads server state, runs inference, or operates the
//! server needs it.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    RouteUiAsset,
    RouteLiveness,
    RouteStatus,
    RouteInference,
    RouteAdmin,
    RouteUnlisted,
}

/// The kind of route a request reaches.
/// listed:   the kind the caller's route table gives the request's method and path (RouteUnlisted
///           when the table lists none)
/// api_path: the path is one the API owns (its namespaces, or a path the table lists under another
///           method)
/// read:     the method only reads (GET or HEAD)
#[inline]
pub fn route_kind_of(listed: RouteKind, api_path: bool, read: bool) -> RouteKind {
    match listed {
        RouteKind::RouteUnlisted => match api_path {
        true => RouteKind::RouteUnlisted,
        false => match read {
        true => RouteKind::RouteUiAsset,
        false => RouteKind::RouteUnlisted,
    },
    },
        _ => listed,
    }
}

/// A route of this kind is served without the key.
#[inline]
pub fn route_kind_public(k: RouteKind) -> bool {
    match k {
        RouteKind::RouteUiAsset => true,
        RouteKind::RouteLiveness => true,
        _ => false,
    }
}

/// The request is answered (False: it is refused with 401).
/// listed, api_path, read: as for route_kind_of
/// key_set: the server was started with an API key
/// key_ok:  the request carries the configured key (true when none is configured)
#[inline]
pub fn route_admit(listed: RouteKind, api_path: bool, read: bool, key_set: bool, key_ok: bool) -> bool {
    match key_set {
        false => true,
        true => match key_ok {
        true => true,
        false => route_kind_public(route_kind_of(listed, api_path, read)),
    },
    }
}
