//! Which certificate files one run writes and how long they are valid.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgPlan {
    CgHalfCa,
    CgServerExists,
    CgReuseCa,
    CgNewCa,
}

/// The server's two files may be written: neither exists, or the operator asked for them to be
/// replaced.
#[inline]
pub(crate) fn cg_server_free(srv_cert: bool, srv_key: bool, overwrite: bool) -> bool {
    ((overwrite) || ((!(((srv_cert) || (srv_key))))))
}

#[inline]
pub(crate) fn cg_plan_server(free: bool, write: CgPlan) -> CgPlan {
    match free {
        true => write,
        false => CgPlan::CgServerExists,
    }
}

/// ca_cert, ca_key:   the authority's certificate file / key file exists
/// srv_cert, srv_key: the server's certificate file / key file exists
/// overwrite:         the operator asked for the server's files to be replaced
#[inline]
pub fn cg_plan(ca_cert: bool, ca_key: bool, srv_cert: bool, srv_key: bool, overwrite: bool) -> CgPlan {
    match (ca_cert, ca_key) {
        (true, false) => CgPlan::CgHalfCa,
        (false, true) => CgPlan::CgHalfCa,
        (true, true) => cg_plan_server(cg_server_free(srv_cert, srv_key, overwrite), CgPlan::CgReuseCa),
        (false, false) => cg_plan_server(cg_server_free(srv_cert, srv_key, overwrite), CgPlan::CgNewCa),
    }
}

/// The run writes the server's certificate and key.
#[inline]
pub fn cg_writes_server(p: CgPlan) -> bool {
    match p {
        CgPlan::CgReuseCa => true,
        CgPlan::CgNewCa => true,
        _ => false,
    }
}

/// The run makes the authority (writes its certificate and key).
#[inline]
pub fn cg_writes_ca(p: CgPlan) -> bool {
    match p {
        CgPlan::CgNewCa => true,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgValid {
    CgNoDaysAsked,
    CgCaSpent,
    CgValidFor(u64),
}

/// asked:   whole days the operator asked the server certificate to be valid for
/// ca_left: whole days the authority that signs it is still valid from now
#[inline]
pub fn cg_validity(asked: u64, ca_left: u64) -> CgValid {
    match (asked, ca_left) {
        (0_u64, _) => CgValid::CgNoDaysAsked,
        (__rb_n0 @ 1_u64..=u64::MAX, 0_u64) => { let a = __rb_n0 - 1_u64; CgValid::CgCaSpent },
        (__rb_n0 @ 1_u64..=u64::MAX, __rb_n1 @ 1_u64..=u64::MAX) => { let a = __rb_n0 - 1_u64; let l = __rb_n1 - 1_u64; CgValid::CgValidFor(((1_u64).checked_add(a).expect("a number past 64 bits")).min((1_u64).checked_add(l).expect("a number past 64 bits"))) },
    }
}

/// The days the certificate that is made is valid for (0 when none is made).
#[inline]
pub fn cg_valid_days(v: CgValid) -> u64 {
    match v {
        CgValid::CgValidFor(d) => d,
        _ => 0_u64,
    }
}

/// No certificate is made.
#[inline]
pub fn cg_valid_refused(v: CgValid) -> bool {
    match v {
        CgValid::CgValidFor(d) => false,
        _ => true,
    }
}
