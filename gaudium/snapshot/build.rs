//! Puts the decision functions where the crate includes them from.

fn main() {
    #[cfg(feature = "rusty-bends")]
    {
        rusty_bends_build::write_nat_lemmas("../verified").expect("write ../verified/nat_lemmas.bend");
        let cfg = rusty_bends_build::Config {
            verified_dir: "../verified".into(),
            lock_file: "../rusty-bends.lock".into(),
            pin_file: "../bend.pin".into(),
            emit_rust: true,
            ..Default::default()
        };
        if let Err(err) = rusty_bends_build::run(&cfg) {
            for line in err.lines() {
                println!("cargo:error={line}");
            }
            std::process::exit(1);
        }
    }

    #[cfg(not(feature = "rusty-bends"))]
    {
        println!("cargo:rerun-if-changed=src/verified_snapshot.rs");
        let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by Cargo");
        std::fs::copy(
            "src/verified_snapshot.rs",
            std::path::Path::new(&out_dir).join("verified.rs"),
        )
        .expect("copy src/verified_snapshot.rs -> OUT_DIR/verified.rs");
    }
}
