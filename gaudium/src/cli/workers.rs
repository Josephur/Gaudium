//! Early worker, Direct-SCAL replay/batch, NIC profile, DFusion, and observatory dispatches.
//!
//! Handled before global front-option parsing so worker and replay processes never stage
//! conflicting runtime overrides.

use std::path::Path;
use std::process;

pub(super) fn try_dispatch(args: &[String]) -> bool {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if let Some(code) = args.get(1).filter(|_| args.len() == 2).and_then(|a| gaudium::engine::serve_direct_worker(a)) {
        if code != 0 {
            process::exit(code);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::live_bench::TRANSPORT_WORKER_FLAG) {
        gaudium::signals::install();
        if let Err(e) = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::nemochonk::cards::live_bench::serve_transport_worker(&args[2..]))
        {
            gaudium::engine::direct_left::tell_fault();
            eprintln!("NemoChonk transport worker: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::live_bench::TRANSPORT_BENCH_FLAG) {
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::nemochonk::cards::live_bench::run_transport_bench(&args[2..])
        });
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::multi_card::transport::ROCE_BORDER_QUAL_FLAG) {
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::multi_card::transport::run_roce_border_qual(&args[2..])
        });
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::stage_loader::LOAD_WORKER_FLAG) {
        gaudium::signals::install();
        if let Err(e) = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::nemochonk::cards::stage_loader::live::serve_load_worker(&args[2..]))
        {
            gaudium::engine::direct_left::tell_fault();
            eprintln!("NemoChonk load worker: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::stage_loader::LOAD_CHECK_FLAG) {
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::nemochonk::cards::stage_loader::live::run_load_check(&args[2..])
        });
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::direct_stage::REF_WORKER_FLAG) {
        gaudium::signals::install();
        if let Err(e) = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::nemochonk::cards::direct_stage::serve_ref_worker(&args[2..]))
        {
            gaudium::engine::direct_left::tell_fault();
            eprintln!("NemoChonk ref worker: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::direct_stage::REF_CHECK_FLAG) {
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::nemochonk::cards::direct_stage::run_ref_check(&args[2..])
        });
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::worker::CARD_WORKER_FLAG) {
        gaudium::signals::install();
        if let Err(e) = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::nemochonk::cards::direct_stage::serve_live_card_worker(&args[2..]))
        {
            gaudium::engine::direct_left::tell_fault();
            eprintln!("NemoChonk card worker: {e}");
            process::exit(2);
        }
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == gaudium::engine::nemochonk::cards::direct_stage::PIPELINE_CHECK_FLAG) {
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::nemochonk::cards::direct_stage::run_pipeline_check(&args[2..])
        });
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    if args.get(1).is_some_and(|a| matches!(a.as_str(), "--dfusion-inspect" | "--dfusion-export")) {
        let result = match (&*args[1], &args[2..]) {
            ("--dfusion-inspect", [src]) => gaudium::dfusion::inspect(Path::new(src)).map(|s| println!("{s}")),
            ("--dfusion-export", [src, dst]) => gaudium::dfusion::export(Path::new(src), Path::new(dst)),
            _ => Err("usage: --dfusion-inspect PATH or --dfusion-export PATH OUTPUT".into()),
        };
        if let Err(e) = result {
            eprintln!("DFusion: {e}");
            process::exit(2);
        }
        return true;
    }
    if args.get(1).is_some_and(|a| a == "--observatory-report") {
        match gaudium::observatory::report_file(&args[2..]) {
            Ok(report) => println!("{report}"),
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        return true;
    }
    if args.get(1).is_some_and(|a| matches!(a.as_str(), "--direct-nic-profile" | "--q3-nic-profile")) {
        #[cfg(all(target_os = "linux",target_arch = "x86_64"))]
        let result = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::qwen3::direct::nic_profile(&args[2..]));
        #[cfg(not(all(target_os = "linux",target_arch = "x86_64")))]
        let result:Result<(),String>=Err("Direct NIC profiles require Linux x86-64".into());
        if let Err(e)=result{eprintln!("FAIL: {e}");process::exit(2)}
        return true;
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use gaudium::engine::insight::nic_selftest as selftest;
        if args.len() == 3 && args[1] == selftest::WORKER {
            gaudium::signals::install();
            if let Err(e) = gaudium::own_card::accept_env_thunks().and_then(|()| selftest::serve(Path::new(&args[2]))) {
                gaudium::engine::direct_left::tell_fault();
                eprintln!("NIC SELFTEST FAIL: {e}");
                process::exit(1);
            }
            return true;
        }
    }
    if args.get(1).is_some_and(|a| a == "--q4-nic-profile") {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            gaudium::engine::qwen4::direct::nic_profile(&args[2..])
        });
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err("--q4-nic-profile requires Linux x86-64".into());
        if let Err(e) = result {
            eprintln!("NIC PROFILE FAIL: {e}");
            process::exit(2);
        }
        return true;
    }
    if let Some(command @ ("--q3-direct-batch" | "--q4-direct-batch" | "--g4-direct-batch" | "--ik2-direct-batch" | "--mg-direct-batch")) = args.get(1).map(String::as_str) {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = gaudium::own_card::accept_env_thunks().and_then(|()| {
            use gaudium::engine::{gemma4, inkling2, muse_glimmer, qwen3, qwen4};
            let options = &args[2..];
            match command {
                "--q3-direct-batch" => qwen3::direct::batch::run_cli(options),
                "--q4-direct-batch" => qwen4::direct::multi::batch::run_cli(options),
                "--g4-direct-batch" => gemma4::direct::run_cli(options),
                "--ik2-direct-batch" => inkling2::direct::cli::run_cli(options),
                _ => gaudium::signals::run_direct_command(|| {
                    muse_glimmer::direct::batch::run_cli(options).map_err(|e| e.to_string())
                }),
            }
        });
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err(format!("{command} requires Linux x86-64"));
        if let Err(e) = result {
            eprintln!("{command} failed: {e}");
            process::exit(1);
        }
        return true;
    }
    // The direct process must never stage an image override or load Synapse.
    if args
        .get(1)
        .is_some_and(|a| matches!(a.as_str(), "--q4-direct-w12" | "--q4-direct-experts" | "--q4-direct-dag" | "--q4-direct-hot" | "--q4-direct-hc" | "--q4-v5-experts" | "--q4-v5-readout" | "--mg-direct-verify" | "--nc-direct-check"))
    {
        let mode = args[1].as_str();
        let count = match mode {
            "--q4-direct-hc" | "--mg-direct-verify" | "--nc-direct-check" => 6,
            "--q4-v5-experts" | "--q4-v5-readout" => 5,
            "--q4-direct-w12" => 3,
            _ => 4,
        };
        if args.len() != count {
            eprintln!("FAIL: direct replay requires the capture and arguments shown in --help");
            process::exit(2);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        let result = gaudium::signals::run_direct_command(|| {
            gaudium::own_card::accept_env_thunks()?;
            use gaudium::engine::qwen4::direct;
            let path = |i: usize| Path::new(&args[i]);
            match mode {
                "--q4-v5-readout" => direct::replay_v5_readout(path(2), path(3), path(4)),
                "--q4-v5-experts" => direct::replay_v5_experts(&args[2], path(3), path(4)),
                "--q4-direct-hc" => direct::replay_hc(path(2), path(3), path(4), path(5)),
                "--q4-direct-hot" => direct::replay_hot(path(2), path(3)),
                "--q4-direct-dag" => direct::replay_dag(path(2), path(3)),
                "--q4-direct-experts" => direct::replay_experts(path(2), path(3)),
                "--q4-direct-w12" => direct::replay(path(2)),
                "--mg-direct-verify" => {
                    gaudium::engine::muse_glimmer::direct::verify_stage3_and_4(path(2), path(3), path(4), path(5))
                        .map_err(|e| e.to_string())
                }
                "--nc-direct-check" => {
                    gaudium::engine::nemochonk::experts::card_check::run_card_check(
                        &args[2],
                        path(3),
                        path(4),
                        path(5),
                    )
                }
                _ => Err("unknown Direct-SCAL replay".into()),
            }
        });
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        let result: Result<(), String> = Err("Direct expert execution requires Linux x86-64".into());
        if let Err(e) = result {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return true;
    }
    false
}
