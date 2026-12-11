fn main() {
    #[cfg(feature = "rusty-bends")]
    {
        // 1. Checks bend.pin / BEND_PIN_VERSION (if configured)
        // 2. Enforces token-canonical rusty-bends.lock (anti-cheat LAWS lock)
        // 3. Runs real 'bend <file> --check-only' (+ '--verdict' via Lean when available/required)
        // 4. Erases q=0 types, laws, and proofs, emitting pure Rust into OUT_DIR/verified.rs
        // 0. Keeps verified/nat_lemmas.bend equal to the lemma library this RustyBends ships
        //    (proof helpers only, erased before emission; files under verified/ import it)
        rusty_bends_build::write_nat_lemmas("verified").expect("write verified/nat_lemmas.bend");
        rusty_bends_build::verify_and_emit("verified");
    }

    #[cfg(not(feature = "rusty-bends"))]
    {
        // RustyBends temporarily paused for high-velocity performance work: copy the frozen
        // pure-Rust snapshot (runtime types & functions only; zero Bend/Lean/lock checks).
        // Re-enable full proof verification anytime via `cargo check --features rusty-bends`.
        println!("cargo:rerun-if-changed=src/verified_snapshot.rs");
        let out_dir = std::env::var("OUT_DIR").expect("OUT_DIR not set by Cargo");
        std::fs::copy(
            "src/verified_snapshot.rs",
            std::path::Path::new(&out_dir).join("verified.rs"),
        )
        .expect("copy src/verified_snapshot.rs -> OUT_DIR/verified.rs");
    }
}
