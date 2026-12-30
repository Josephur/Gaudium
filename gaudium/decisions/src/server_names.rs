//! Whether the host names in a request are names of this server.
//!
//! Why: a page on any domain can point its own name at this server's address (DNS rebinding).
//! Its requests then carry an origin and a Host that agree with each other, and the browser calls
//! them same-origin, so comparing the two says nothing. The Host names the page's domain, though,
//! and that is not one of the server's names. An address literal cannot be rebound: a browser
//! sends one only to the machine that holds it. Port numbers and the brackets of IPv6 literals
//! are taken off by the caller, which also reads the bytes of each name from the request.

/// A linked list, as the functions that walk a list take it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum List<T> {
    Nil,
    Con(T, Box<List<T>>),
}

/// One host a request names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HnHost {
    HnAddr,
    HnName(List<u64>),
    HnBad,
}

/// A byte of a name as it is compared: ASCII capitals as small letters, every other byte as it is.
#[inline]
pub fn hn_fold(b: u64) -> u64 {
    if ((((65_u64) <= (b))) && (((b) <= (90_u64)))) { (32_u64).checked_add(b).expect("a number past 64 bits") } else { b }
}

/// Two names are the same name: as long as each other, and byte for byte the same once folded.
#[inline]
pub fn hn_same(a: List<u64>, b: List<u64>) -> bool {
    match a {
        List::Nil => match b.clone() {
        List::Nil => true,
        List::Con(y, __rb_box0) => { let ys = *__rb_box0; false },
    },
        List::Con(x, __rb_box0) => { let xs = *__rb_box0; match b.clone() {
        List::Nil => false,
        List::Con(y, __rb_box0) => { let ys = *__rb_box0; ((((hn_fold(x)) == (hn_fold(y)))) && (hn_same(xs, ys))) },
    } },
    }
}

/// ns: the server's own names; n: a name the request carries
#[inline]
pub fn hn_listed(ns: List<List<u64>>, n: List<u64>) -> bool {
    match ns {
        List::Nil => false,
        List::Con(m, __rb_box0) => { let rest = *__rb_box0; ((hn_same(n.clone(), m)) || (hn_listed(rest, n.clone()))) },
    }
}

#[inline]
pub fn hn_host_ours(h: HnHost, ns: List<List<u64>>) -> bool {
    match h {
        HnHost::HnAddr => true,
        HnHost::HnName(name) => hn_listed(ns, name),
        HnHost::HnBad => false,
    }
}

#[inline]
pub fn hn_all_ours(hs: List<HnHost>, ns: List<List<u64>>) -> bool {
    match hs {
        List::Nil => true,
        List::Con(h, __rb_box0) => { let rest = *__rb_box0; ((hn_host_ours(h, ns.clone())) && (hn_all_ours(rest, ns.clone()))) },
    }
}

/// host: the request's Host header (HnBad when it has none)
/// fwd:  the hosts a front end names (X-Forwarded-Host, Forwarded host=)
/// ns:   the server's own names
#[inline]
pub fn hn_request_ours(host: HnHost, fwd: List<HnHost>, ns: List<List<u64>>) -> bool {
    ((hn_host_ours(host, ns.clone())) && (hn_all_ours(fwd, ns.clone())))
}

/// hosts_ours: hn_request_ours of the request
/// site_ok:    px_site_ok of the request
#[inline]
pub fn hn_site_ok(hosts_ours: bool, site_ok: bool) -> bool {
    ((hosts_ours) && (site_ok))
}

/// The hosts a request names are few enough to be read: the front-end headers name at most
/// max_hosts hosts, and the names the request carries (its Host included) hold at most max_bytes
/// bytes between them. The caller builds the lists hn_request_ours reads only for a request
/// that fits, so a request naming thousands of hosts is refused before any is read.
/// hosts: the number of hosts the front-end headers name
/// bytes: the bytes of every name the request carries
#[inline]
pub fn hn_hosts_fit(hosts: u64, bytes: u64, max_hosts: u64, max_bytes: u64) -> bool {
    ((((hosts) <= (max_hosts))) && (((bytes) <= (max_bytes))))
}

/// fits: hn_hosts_fit of the request
/// ours: hn_request_ours of the request (of nothing it names, when it does not fit)
#[inline]
pub fn hn_hosts_ours(fits: bool, ours: bool) -> bool {
    ((fits) && (ours))
}

#[inline]
pub fn hn_name_cat(a: List<u64>, b: List<u64>) -> List<u64> {
    match a {
        List::Nil => b.clone(),
        List::Con(x, __rb_box0) => { let xs = *__rb_box0; List::Con(x, Box::new(hn_name_cat(xs, b.clone()))) },
    }
}
