//! Cargo host coverage of startup callers. No SDK library or device is opened.
use gaudium::engine::direct_load::packing;
use gaudium::kernels::{all_elf_mappings, KernelEnv};
use gaudium::synapse::{comm_layer, placement, profiler};
use std::{env, fs, process::Command};

fn main() {
    if env::args().nth(1).as_deref() != Some("startup") {
        let dir = env::temp_dir().join(format!("gaudium-env-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let status = Command::new(env::current_exe().unwrap())
            .arg("startup")
            .current_dir(&dir)
            .env_clear()
            .env(packing::ENV, "3")
            .env("GC_KERNEL_PATH", "/existing")
            .env("HABANA_SCAL_BIN_PATH", "/images")
            .env("HABANA_PLUGINS_LIB_PATH", "/plugins")
            .env(&all_elf_mappings()[0].0, "/override")
            .status()
            .unwrap();
        fs::remove_dir_all(dir).unwrap();
        assert!(status.success());
        println!("vendor environment checks passed");
        return;
    }

    let dir = env::current_dir().unwrap();
    let mut args = vec!["gaudium".into(), packing::FLAG.into(), "7".into()];
    let threads = packing::take_flag(&mut args).unwrap().unwrap();
    assert_eq!(threads, 7);
    assert_eq!(packing::configured(), None);
    packing::configure(threads).unwrap();
    assert_eq!(packing::configured(), Some(7));
    assert_eq!(env::var(packing::ENV).unwrap(), "3");
    comm_layer::switch_off().unwrap();
    profiler::setup_env().unwrap();
    placement::configure(dir.clone()).unwrap();
    let mappings = all_elf_mappings();
    fs::write(dir.join("libgaudium_tpc.so"), []).unwrap();
    for (_, file) in &mappings[..2] {
        fs::write(dir.join(file), []).unwrap();
    }
    let kernels = KernelEnv::configure_from_dir(&dir).unwrap();
    gaudium_base::environment::ScalImages::for_graph(".", false)
        .before_graph(&[])
        .freeze_for_server()
        .unwrap();
    assert!(kernels.gc_kernel_path.contains(":/existing:"));
    let child = Command::new("/usr/bin/env").output().unwrap();
    assert!(child.status.success());
    let env = String::from_utf8(child.stdout).unwrap();
    for (key, value) in comm_layer::SETTINGS.into_iter().chain([
        // An ordinary child inherits the original value. Only workers get the CLI override.
        (packing::ENV, "3"),
        (placement::DUMP_VAR, dir.to_str().unwrap()),
        ("HABANA_PROFILE", profiler::TEMPLATE),
        ("GC_KERNEL_PATH", &kernels.gc_kernel_path),
        ("HABANA_SCAL_BIN_PATH", "/images"),
        ("HABANA_PLUGINS_LIB_PATH", "/plugins"),
        (&mappings[0].0, "/override"),
        (&mappings[1].0, dir.join(&mappings[1].1).to_str().unwrap()),
    ]) {
        let pair = format!("{key}={value}");
        assert!(env.lines().any(|line| line == pair), "{key}");
    }
    // A lazy load can reread the same settings, never install a new ELF.
    KernelEnv::configure_from_dir(&dir).unwrap();
    fs::write(dir.join(&mappings[2].1), []).unwrap();
    assert!(KernelEnv::configure_from_dir(&dir).is_err());
    assert!(env::var_os(&mappings[2].0).is_none());
}
