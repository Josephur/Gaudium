//! Tests of `gaudium --make-cert` (`tls_cert.rs`): the files, their modes and names, the refusals
//! to overwrite, the authority's limits, and TLS with the certificate it makes. Each test works in
//! its own directory under the system temp directory and needs the system's OpenSSL 3.

use super::*;
use crate::tls::{TlsClient, TlsServer};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use crate::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

/// A directory name that does not exist yet (the run creates it); removed with this value.
struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

static SEQ: AtomicU64 = AtomicU64::new(0);

fn temp_dir() -> TempDir {
    TempDir(std::env::temp_dir().join(format!(
        "gaudium-cert-test-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    )))
}

fn require_crypto() {
    crypto().unwrap_or_else(|e| panic!("Certificate tests require OpenSSL 3 (libcrypto.so.3): {e}"));
}

fn opts(dir: &Path, names: &str) -> MakeCertOptions {
    MakeCertOptions {
        dir: dir.to_path_buf(),
        names: parse_names(names).unwrap(),
        days: DEFAULT_SERVER_DAYS,
        overwrite: false,
        ca_days: CA_DAYS,
    }
}

fn mode(p: &Path) -> u32 {
    fs::metadata(p).unwrap().permissions().mode() & 0o777
}

fn bytes(dir: &Path) -> Vec<Vec<u8>> {
    [CA_CERT, CA_KEY, SERVER_CERT, SERVER_KEY]
        .iter()
        .map(|f| fs::read(dir.join(f)).unwrap())
        .collect()
}

/// Read the certificate independently with the openssl command.
fn openssl_text(path: &Path) -> String {
    crate::tls::test_util::openssl(Command::new("openssl").args(["x509", "-noout", "-text", "-in"]).arg(path))
}

fn server_covers(dir: &Path, name: &str) -> bool {
    let c = crypto().unwrap();
    let cert = c.read_cert(&dir.join(SERVER_CERT)).unwrap();
    c.covers(&cert, &parse_name(name).unwrap()).unwrap()
}

#[test]
fn names_are_parsed_checked_and_completed() {
    let n = parse_names(" Gaudium.Example.LAN. ,192.168.7.20,[fd00::7], nas ,,").unwrap();
    assert_eq!(
        n,
        vec![
            CertName::Dns("gaudium.example.lan".into()),
            CertName::Ip("192.168.7.20".parse().unwrap()),
            CertName::Ip("fd00::7".parse().unwrap()),
            CertName::Dns("nas".into()),
        ]
    );
    for bad in [
        "*.example.lan",
        "a..b",
        "-a.lan",
        "a_b.lan",
        "192.168.7",
        "0.0.0.0",
        "::",
        "224.0.0.1",
        "é.lan",
    ] {
        assert!(parse_name(bad).is_err(), "{bad}");
    }
    assert!(parse_name(&"a".repeat(64)).is_err());
    // localhost and the loopback addresses come first, and each name only once
    let all =
        with_local_names(&parse_names("localhost,gaudium.lan,127.0.0.1,gaudium.lan").unwrap());
    let shown: Vec<String> = all.iter().map(ToString::to_string).collect();
    assert_eq!(shown, ["localhost", "127.0.0.1", "::1", "gaudium.lan"]);
}

#[test]
fn public_looking_names_are_told_apart() {
    for (name, public) in [
        ("gaudium.lan", false),
        ("nas", false),
        ("box.home.arpa", false),
        ("gaudium.example.com", true),
        ("10.9.8.7", false),
        ("100.100.1.1", false),
        ("fd12::1", false),
        ("fe80::1", false),
        ("203.0.113.9", true),
        ("2001:db8::1", true),
    ] {
        assert_eq!(parse_name(name).unwrap().looks_public(), public, "{name}");
    }
}

#[test]
fn name_constraints_cover_the_names_and_the_local_ranges() {
    let nc = name_constraints(&with_local_names(
        &parse_names("gaudium.lan,192.168.7.20,203.0.113.9").unwrap(),
    ));
    assert!(nc.starts_with("critical,"), "{nc}");
    assert!(nc.contains("permitted;DNS:localhost"), "{nc}");
    assert!(nc.contains("permitted;DNS:gaudium.lan"), "{nc}");
    assert!(nc.contains("permitted;IP:192.168.0.0/255.255.0.0"), "{nc}");
    // an address outside the local ranges is permitted on its own, a local one is not repeated
    assert!(
        nc.contains("permitted;IP:203.0.113.9/255.255.255.255"),
        "{nc}"
    );
    assert!(!nc.contains("192.168.7.20"), "{nc}");
    // no DNS name beyond those given: a stolen key cannot make a certificate for another site
    assert_eq!(nc.matches("DNS:").count(), 2, "{nc}");
}

#[test]
fn a_first_run_makes_the_authority_and_the_server_files() {
    require_crypto();
    let t = temp_dir();
    let r = make_cert(&opts(&t.0, "gaudium.example.lan,192.168.7.20,fd00::7")).unwrap();
    assert!(r.made_ca && !r.replaced_server);
    // the directory is the owner's only; the keys are 0600, the certificates readable
    assert_eq!(mode(&t.0), 0o700);
    assert_eq!(mode(&t.0.join(CA_KEY)), 0o600);
    assert_eq!(mode(&t.0.join(SERVER_KEY)), 0o600);
    assert_eq!(mode(&t.0.join(SERVER_CERT)) & 0o600, 0o600);
    // no temporary file is left
    let mut left: Vec<String> = fs::read_dir(&t.0)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    left.sort();
    assert_eq!(left, [CA_CERT, CA_KEY, SERVER_CERT, SERVER_KEY]);
    // the server file is the chain: the server's certificate, then the authority's
    let chain = fs::read_to_string(t.0.join(SERVER_CERT)).unwrap();
    assert_eq!(chain.matches("BEGIN CERTIFICATE").count(), 2);
    // its DNS names, as the server reads them for the names it is opened by
    assert_eq!(
        cert_file_dns_names(&t.0.join(SERVER_CERT)).unwrap(),
        ["localhost", "gaudium.example.lan"]
    );
    let key = fs::read_to_string(t.0.join(SERVER_KEY)).unwrap();
    assert!(key.contains("BEGIN PRIVATE KEY"));
    // the report holds no key material
    let report = format!("{r:?}");
    assert!(!report.contains(key.lines().nth(1).unwrap()));
    // every name, as a TLS client checks it
    for n in [
        "localhost",
        "127.0.0.1",
        "::1",
        "gaudium.example.lan",
        "192.168.7.20",
        "fd00::7",
    ] {
        assert!(server_covers(&t.0, n), "{n}");
    }
    assert!(!server_covers(&t.0, "other.example.lan"));
    // the validity: what was asked, less the clock allowance
    assert!(
        (824..=825).contains(&r.server.days_left),
        "{}",
        r.server.days_left
    );
    assert!(r.ca.days_left >= 3649, "{}", r.ca.days_left);
    assert_eq!(r.server.sha256.len(), 32 * 3 - 1);
    assert_ne!(r.server.sha256, r.ca.sha256);
    assert!(
        r.ca.subject
            .contains("Gaudium local CA gaudium.example.lan"),
        "{}",
        r.ca.subject
    );
    let text = openssl_text(&t.0.join(SERVER_CERT));
    assert!(text.contains("DNS:localhost"), "{text}");
    assert!(text.contains("DNS:gaudium.example.lan"), "{text}");
    assert!(text.contains("IP Address:127.0.0.1"), "{text}");
    assert!(text.contains("IP Address:192.168.7.20"), "{text}");
    assert!(text.contains("TLS Web Server Authentication"), "{text}");
    assert!(text.contains("CA:FALSE"), "{text}");
    let text = openssl_text(&t.0.join(CA_CERT));
    assert!(text.contains("CA:TRUE"), "{text}");
    assert!(text.contains("Name Constraints: critical"), "{text}");
    assert!(text.contains("DNS:gaudium.example.lan"), "{text}");
}

#[test]
fn existing_files_are_never_overwritten_without_the_flag() {
    require_crypto();
    let t = temp_dir();
    make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap();
    let before = bytes(&t.0);

    // the same run again: refused, nothing changed
    let e = make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap_err();
    assert!(e.contains("--cert-overwrite"), "{e}");
    assert_eq!(bytes(&t.0), before);

    // a key alone is enough to refuse
    fs::remove_file(t.0.join(SERVER_CERT)).unwrap();
    let e = make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap_err();
    assert!(e.contains("--cert-overwrite"), "{e}");
    assert!(!t.0.join(SERVER_CERT).exists());

    // with the flag: new server files for a new name, the authority untouched
    let mut o = opts(&t.0, "gaudium.example.lan,10.20.30.40");
    o.overwrite = true;
    let r = make_cert(&o).unwrap();
    assert!(!r.made_ca && r.replaced_server);
    let after = bytes(&t.0);
    assert_eq!(after[0], before[0], "{CA_CERT} kept");
    assert_eq!(after[1], before[1], "{CA_KEY} kept");
    assert_ne!(after[3], before[3], "{SERVER_KEY} replaced");
    assert_eq!(mode(&t.0.join(SERVER_KEY)), 0o600);
    assert!(server_covers(&t.0, "10.20.30.40"));
}

#[test]
fn half_an_authority_is_refused() {
    require_crypto();
    let t = temp_dir();
    make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap();
    for f in [CA_KEY, SERVER_CERT, SERVER_KEY] {
        fs::remove_file(t.0.join(f)).unwrap();
    }
    let mut o = opts(&t.0, "gaudium.example.lan");
    o.overwrite = true;
    let e = make_cert(&o).unwrap_err();
    assert!(e.contains("only one of"), "{e}");
    assert!(!t.0.join(SERVER_CERT).exists() && !t.0.join(SERVER_KEY).exists());
    assert!(!t.0.join(CA_KEY).exists());
}

#[test]
fn a_reused_authority_signs_only_inside_its_constraints() {
    require_crypto();
    let t = temp_dir();
    make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap();
    let before = bytes(&t.0);
    let renew = |names: &str| {
        let mut o = opts(&t.0, names);
        o.overwrite = true;
        make_cert(&o)
    };
    // another site's name: refused before anything is written
    let e = renew("www.example.com").unwrap_err();
    assert!(e.contains("cannot sign for these names"), "{e}");
    assert_eq!(bytes(&t.0), before);
    // a new local address, a name under the one given: no new authority needed
    renew("gaudium.example.lan,172.20.1.5,box.gaudium.example.lan").unwrap();
    assert!(server_covers(&t.0, "172.20.1.5"));
    assert!(server_covers(&t.0, "box.gaudium.example.lan"));
    assert_eq!(bytes(&t.0)[0], before[0]);
}

#[test]
fn the_server_certificate_never_outlives_its_authority() {
    require_crypto();
    let t = temp_dir();
    let mut o = opts(&t.0, "gaudium.example.lan");
    o.ca_days = 10;
    let r = make_cert(&o).unwrap();
    assert!(r.server.days_left <= r.ca.days_left, "{r:?}");
    assert!(r.server_days < 10 && r.server.days_left >= 8, "{r:?}");
    // asked for exactly the authority's days: still ends no later than the authority
    let t2 = temp_dir();
    let mut o2 = opts(&t2.0, "gaudium.example.lan");
    o2.ca_days = 5;
    o2.days = 5;
    let r2 = make_cert(&o2).unwrap();
    let c = crypto().unwrap();
    let (ca, srv) = (
        c.read_cert(&t2.0.join(CA_CERT)).unwrap(),
        c.read_cert(&t2.0.join(SERVER_CERT)).unwrap(),
    );
    // SAFETY: both certificates are live; the times belong to them.
    let (mut day, mut sec) = (0, 0);
    let ok = unsafe {
        (c.asn1_time_diff)(
            &mut day,
            &mut sec,
            (c.x509_get0_not_after)(srv.1),
            (c.x509_get0_not_after)(ca.1),
        )
    };
    assert_eq!(ok, 1);
    assert!(
        day > 0 || (day == 0 && sec >= 0),
        "server ends after its authority: {day} d {sec} s, {r2:?}"
    );
    // renewed with the same authority: bounded by what the authority has left
    o.overwrite = true;
    o.ca_days = CA_DAYS;
    let r = make_cert(&o).unwrap();
    assert!(!r.made_ca);
    assert!(
        r.server.days_left <= r.ca.days_left && r.server.days_left >= 8,
        "{r:?}"
    );
    // the start-up line's reading of the file agrees
    let (_, left) = cert_file_expiry(&t.0.join(SERVER_CERT)).unwrap();
    assert_eq!(left, r.server.days_left);
}

/// A TLS server on `addr` that answers one connection: reads up to a newline and writes it back
/// in upper case.
fn echo_server(server: TlsServer, l: TcpListener) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let (tcp, _) = l.accept().unwrap();
        let Ok(mut s) = server.accept(tcp) else {
            return;
        };
        let mut got = Vec::new();
        let mut b = [0u8; 64];
        while !got.contains(&b'\n') {
            match s.read(&mut b) {
                Ok(0) | Err(_) => return,
                Ok(n) => got.extend_from_slice(&b[..n]),
            }
        }
        let _ = s.write_all(&got.to_ascii_uppercase());
    })
}

fn echo(
    client: &TlsClient,
    server: TlsServer,
    bind: &str,
    name: &str,
) -> Option<Result<String, String>> {
    let l = TcpListener::bind(bind).ok()?;
    let addr: SocketAddr = l.local_addr().unwrap();
    let t = echo_server(server, l);
    let r = client
        .connect(TcpStream::connect(addr).unwrap(), name)
        .map_err(|e| e.to_string())
        .map(|mut s| {
            s.write_all(b"hello\n").unwrap();
            let mut out = String::new();
            let _ = s.read_to_string(&mut out);
            out
        });
    t.join().unwrap();
    Some(r)
}

#[test]
fn clients_that_trust_the_authority_accept_the_server() {
    require_crypto();
    let t = temp_dir();
    make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap();
    let server = || TlsServer::new(&t.0.join(SERVER_CERT), &t.0.join(SERVER_KEY)).unwrap();
    // a client that trusts only the authority (as a device that installed ca.crt)
    let client = TlsClient::new(Some(&t.0.join(CA_CERT))).unwrap();
    for name in ["localhost", "127.0.0.1", "gaudium.example.lan"] {
        let got = echo(&client, server(), "127.0.0.1:0", name).unwrap();
        assert_eq!(got.as_deref(), Ok("HELLO\n"), "{name}");
    }
    match echo(&client, server(), "[::1]:0", "::1") {
        Some(got) => assert_eq!(got.as_deref(), Ok("HELLO\n"), "::1"),
        None => eprintln!("no IPv6 loopback here: ::1 skipped"),
    }
    // a name the certificate was not made for, and a client without the authority: refused
    let e = echo(&client, server(), "127.0.0.1:0", "other.example.lan")
        .unwrap()
        .unwrap_err();
    assert!(e.contains("was not accepted"), "{e}");
    let strict = TlsClient::new(None).unwrap();
    let e = echo(&strict, server(), "127.0.0.1:0", "localhost")
        .unwrap()
        .unwrap_err();
    assert!(e.contains("was not accepted"), "{e}");
}

#[test]
fn certificate_publication_explains_missing_hard_link_support() {
    let dir = temp_dir();
    fs::create_dir(&dir.0).unwrap();
    let path = dir.0.join(SERVER_CERT);
    let tmp = beside(&path, "tmp");
    fs::write(&tmp, "candidate").unwrap();
    let mut staged = Staged {
        tmp,
        path: path.clone(),
        replace: false,
        committed: false,
        created: false,
        backup: None,
    };
    let error = staged.commit_with_link(|_, _| Err(io::ErrorKind::Unsupported.into())).unwrap_err();
    assert!(error.contains(path.to_str().unwrap()) && error.contains("supports and permits hard links"), "{error}");
    assert!(!path.exists());
    fs::write(&path, "already there").unwrap();
    assert!(staged.commit().is_err());
    assert_eq!(fs::read_to_string(path).unwrap(), "already there");
}

#[test]
fn a_run_that_fails_while_putting_files_in_place_leaves_the_directory_as_it_was() {
    require_crypto();
    let fail_at = |p: Option<PathBuf>| FAIL_COMMIT.with(|f| *f.borrow_mut() = p);
    let names_in = |dir: &Path| {
        let mut v: Vec<String> = fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    };
    // a renewal whose certificate cannot be put in place: the old key and certificate stay
    let t = temp_dir();
    make_cert(&opts(&t.0, "gaudium.example.lan")).unwrap();
    let before = bytes(&t.0);
    let mut o = opts(&t.0, "gaudium.example.lan,10.20.30.40");
    o.overwrite = true;
    fail_at(Some(t.0.join(SERVER_CERT)));
    let e = make_cert(&o).unwrap_err();
    fail_at(None);
    assert!(e.contains("refused (test)"), "{e}");
    assert_eq!(bytes(&t.0), before, "the old pair is back");
    assert_eq!(mode(&t.0.join(SERVER_KEY)), 0o600);
    assert_eq!(names_in(&t.0), [CA_CERT, CA_KEY, SERVER_CERT, SERVER_KEY]);
    // and the same renewal then succeeds
    make_cert(&o).unwrap();
    assert!(server_covers(&t.0, "10.20.30.40"));
    assert_eq!(names_in(&t.0), [CA_CERT, CA_KEY, SERVER_CERT, SERVER_KEY]);

    // a first run that fails at its last file: nothing of it is left
    let t = temp_dir();
    fail_at(Some(t.0.join(SERVER_CERT)));
    assert!(make_cert(&opts(&t.0, "gaudium.example.lan")).is_err());
    fail_at(None);
    assert!(names_in(&t.0).is_empty(), "{:?}", names_in(&t.0));

    // two runs that both found the name free: the first keeps it, whatever the second does afterwards
    let path = t.0.join(SERVER_KEY);
    let mut runs = ["1", "2"].map(|run| {
        let tmp = t.0.join(run);
        fs::write(&tmp, run).unwrap();
        Staged { tmp, path: path.clone(), replace: false, committed: false, created: false, backup: None }
    });
    runs[0].commit().unwrap();
    assert!(runs[1].commit().is_err());
    runs[1].undo();
    drop(runs);
    assert_eq!(fs::read_to_string(&path).unwrap(), "1");
    assert_eq!(names_in(&t.0), [SERVER_KEY]);

    // a file that is in place counts, and can be undone, also when its other name cannot be removed
    let (path, held) = (t.0.join(SERVER_CERT), t.0.join("held"));
    fs::create_dir(&held).unwrap();
    let tmp = held.join("tmp");
    fs::write(&tmp, "whole").unwrap();
    fs::set_permissions(&held, fs::Permissions::from_mode(0o555)).unwrap();
    let mut run = Staged { tmp, path: path.clone(), replace: false, committed: false, created: false, backup: None };
    let done = run.commit();
    let kept = fs::read_to_string(&path);
    run.undo();
    drop(run);
    fs::set_permissions(&held, fs::Permissions::from_mode(0o755)).unwrap();
    done.unwrap();
    assert_eq!(kept.unwrap(), "whole");
    assert!(!path.exists());
}
