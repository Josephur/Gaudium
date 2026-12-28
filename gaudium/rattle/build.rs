//! Links the object that names the Rattle library's functions. Its code joins each program after the link
//! (`tools/rattle/link`), so only `tools/rattle/cargo` can build this crate.
use std::{env, path::Path, process::Command};

fn main() {
    println!("cargo:rerun-if-env-changed=GAUDIUM_RATTLE_OUT");
    // `GAUDIUM_RATTLE_CHECK=1 cargo check --features rattle` finds a border that no longer fits the engine, on a machine
    // without a Rattle compiler. No program links that way: the library's functions are missing.
    println!("cargo:rerun-if-env-changed=GAUDIUM_RATTLE_CHECK");
    if env::var_os("GAUDIUM_RATTLE_CHECK").is_some() {
        return;
    }
    let Ok(built) = env::var("GAUDIUM_RATTLE_OUT") else {
        println!("cargo:error=the feature `rattle` needs the Rattle compiler: build with tools/rattle/cargo in place of cargo");
        std::process::exit(1);
    };
    let (imports, out) = (Path::new(&built).join("imports.o"), env::var("OUT_DIR").expect("OUT_DIR"));
    println!("cargo:rerun-if-changed={}", imports.display());
    let library = Path::new(&out).join("libgaudium_rt_imports.a");
    let _ = std::fs::remove_file(&library);
    let done = Command::new("ar").arg("crs").arg(&library).arg(&imports).status().expect("ar");
    assert!(done.success(), "ar: {done}");
    println!("cargo:rustc-link-search=native={out}");
    println!("cargo:rustc-link-lib=static=gaudium_rt_imports");
}
