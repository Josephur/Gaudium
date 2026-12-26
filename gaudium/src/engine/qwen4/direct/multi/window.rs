//! Instruction grouping for a single fully bound target width.
use super::*;
use g2cf_exec::tpc::{KernelWindow, WindowPacking};

const REVIEWED: &[(&str,[u8;48])]=&[
    ("accept_t_gaudi2.o",abi::pin("4687379d1cd6af4690daef8586c17d6ff0b80c1361271578cd08f372f8a611dd455ca9ef7d205924a193a68c2db89d45")),
("attn_post_f32_fp8_g2q8_gaudi2.o",abi::pin("7c22b739c0d5bbe52d206467f2f8931bd85ccc4834862a6b083433cbe1c2ceb6a0486f0c1cf1b093d1cf1bdcc3829dbd")),
("attn_post_f32_g2q8_gaudi2.o",abi::pin("cbcf6544252939a7aea78611f32393bce553ade229470fe43cd5d2fe8684c20b1c545def48342c0c05b5b3c8bc9271a1")),
("attn_prepo_g2q8_gaudi2.o",abi::pin("af2d5568da5b30f60cde1d4876fc3f2767b898974e542a36a6a0048f2e35aec72fd774b2cee55ff897f7bd6a42e5439f")),
("df_attn_prep_g2q8_gaudi2.o",abi::pin("beb4f4342fcd2b48fdbfdd3297d73fbaed5dc06c1df66bee1ad28a24f874032ae7afa9fdfe02dd29e7ccb359659fb2b1")),
("df_conv_gaudi2.o",abi::pin("ba586edf02547e9146d3e0b22e87361be18a1dda88ee61a8d8d974f9da98039ff6208e42ac7e7e96b1a5e383cf06930b")),
("df_ctx_gaudi2.o",abi::pin("2c544ef32307d00f474bfa1955571d6f0949beb60ca81d2e1b5e978746bd50a3b6b1b67a0d54d7e8f581cf4c8253faf2")),
("df_ids_gaudi2.o",abi::pin("943dbaafa851ec38a2a43bedd089f8da37c950cb40222cd5be5976bb573588d827cafcccb3a66a2a5970f809313340f3")),
("df_next_gaudi2.o",abi::pin("c5156e9ee59fe3375671b27c9a3c5da76dd976403a54d3b3680bd3803ae5ea34e4dc4e91e9112cd7dd487748ec906391")),
("df_post_g2q8_gaudi2.o",abi::pin("2f1b8cc6c4b1b6fce03b9ddf9e0124f2c5d76dca04f9957982ecdff03e2349c8fa6daa900720b039b71f36d3bc129172")),
("df_score_gaudi2.o",abi::pin("e42ffc994401261e43c96efd57139a310d705a221f539c91d06477be6a430c66364a3db0ba4d9e9e159e0d4b31d653da")),
("df_topk1_gaudi2.o",abi::pin("1ab33abc82b2424e0702c39621a2b144ddd035a585a9cda2a0b210b53b92cae8f074de096468dca87bb6d0071a8aaab8")),
("df_topk2_gaudi2.o",abi::pin("90f44fd35632e484f7dd21726d99d60445e0f754c1ac80ca64346124a58bc2e040ed2aa63c15180c7e3a31c3f4ee9ca7")),
("df_walk_gaudi2.o",abi::pin("dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951")),
("direct_chscale_gaudi2.o",abi::pin("a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db")),
("direct_df_add_gaudi2.o",abi::pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d")),
("direct_df_cast_gaudi2.o",abi::pin("5540fba62054fd1f16cd7fb8cc03d27d6f343749d32861dbf925220a96903fa8b2a03fdb884beb786b6f47c099735e6f")),
("direct_df_dvmap_gaudi2.o",abi::pin("8ce60d4fda3cacc86c493f3d6b2db3b58d94dcc0a49296387f9cda7f2e29ca36179bec1f69c4f4ae9f98b77fa4195313")),
("direct_df_embed_gaudi2.o",abi::pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f")),
("direct_df_fold_sum_gaudi2.o",abi::pin("d1799d9f281433d26f4f3ca1d7ffd7da0f91032c911f2b9246e6165d467d77e7d62e4b8d827ed98b1fab5d6eda828520")),
("direct_df_mul_gaudi2.o",abi::pin("b6aabfe3c9ecaf8ebfa32402c4961d420252ca4c74b1f4ec4b34f5447bd631eb98f8421e606a32b1717f4992d1663cb9")),
("direct_embedp_gaudi2.o",abi::pin("4e5c1d4124fa58ee843b61901c73aaafbd49f085b0f7c9643ac13810b9c6bb8ff95590c89ff057a7652ccd37d0741fe5")),
("direct_q4_taps_gaudi2.o",abi::pin("46a3f3aa579ad711ef8a55717883251050e3a2e4f869bddc1d299d0e1cde9726f32b1972ee7e1feb0d89e7c3b06685ae")),
("direct_rows_plan8_gaudi2.o",abi::pin("f9b28c31f41a5d339889c05352f9e6e6c4039baee34aeeefb330a4c77647d67f5d4698f16700f1f4d8e2027c0a3b3eae")),
("direct_rows_plan_gaudi2.o",abi::pin("a0aca04e085280b1fbba07d82d218c608961645225ae08a70ed8216615e9ccda80856493b0b70ddcb0fdf766a945069c")),
("direct_silu_gaudi2.o",abi::pin("22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5")),
("direct_swiglu_fp8_gaudi2.o",abi::pin("dd25607c0ac673e627f9937c557e85648e1a7858a79224c2289e6175d7c5988d31a157d1fe658cd221a1e1abcaa3ac0e")),
("direct_wave_plan_gaudi2.o",abi::pin("95845a76afcba4641e4c2082e1824a3662bc0476002765ab42548c2cee2a0d69c914b6430d3e25a193da962ce749061f")),
("ds_ctxr_gaudi2.o",abi::pin("67a4d8a838ad407ac1c6741f30ed712dac0c872aa554ae45701c56dc01faeda1ff76d4125ef914afba369c7da4c7420b")),
("ds_softmax_gaudi2.o",abi::pin("4041bf0aba283b3352613da0c90b9cd4b8338f7fec1be0d2647e511450b0a7e655980075989354cc4810069cbc765a82")),
("ds_softr_gaudi2.o",abi::pin("0d0483d7c39f52c1a84963993e2b0c2391fb6231c198842147371471fc4e2b48bcfc1bba6c1a5eea17990daf90a42cfe")),
("ga_argmax_gaudi2.o",abi::pin("b3513d245953dc9f0cc2bb95b6315a408ab0c4a724cd52ea53d9295c932aab7266f474def25090d02089f81498380c4f")),
("ga_rmsnorm_gaudi2.o",abi::pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161")),
("gdn_gate_gaudi2.o",abi::pin("6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03")),
("gdn_postd_fp8_k16r2s_gaudi2.o",abi::pin("2fe01932c9249a8f578cc662f2445ca33b3a105594376d07fe2090f985e3b6eb671d09581572d264a0371b2db4aa4a8f")),
("gdn_postd_k16r2s_gaudi2.o",abi::pin("69f218cdde89803062c96b190494495d834f1bf3d51359956d730e72117da8acb4891d32fcf505c6788812d4fc166bcb")),
("gdn_prepg_k16r2_gaudi2.o",abi::pin("a8cfdcaafcb5eeaa7152eb3389a6419b36934aec77b0f5e001ac3496c3453b2b8145777b4ed482e1ceebcdbb469bbcf5")),
("hc_comb_norm_fp8_gaudi2.o",abi::pin("be1f97a64b656f7daa899a5c0ba59e6baf4e9e31bb49fee380aa6b6dc545cdb0afd65f771b59077366330a91895cbbc9")),
("hc_comb_norm_gaudi2.o",super::super::hc::COMBINE_TEXT),
("hc_mix_gaudi2.o",super::super::hc::MIX_TEXT),
("hc_norm_gaudi2.o",super::super::hc::NORM_TEXT),
("moe_act_fp8_gaudi2.o",abi::pin("e906d2f4256c21e94d248353b0c5cd557f0143a99445ba1106a6ace4a773aeca947cd88e9a7892b4b3c0c274e4bcae1a")),
("moe_act_gaudi2.o",abi::pin("d5196a5458272b725ea8f970d58120f7abc07db47bb7d0e500c936a6afe622b203be848b3c19fd301cc3d87975ee811f")),
("moe_mcomb_gaudi2.o",abi::pin("82720268f6f68894b58c7081af2c11ebfbf282be413f8ab9408ed7e20bd8d9b593ee2b08b0f8c4612844058f306fd465")),
("moe_mgather_gaudi2.o",abi::pin("f895ad1cad77fb941a6c286c30519f5096d8e808caa7a57f134403d49b4a393ac10c44e1be6d7b23144b941920684d45")),
("moe_routesg_gaudi2.o",abi::pin("ed6e7b9fea82745a6b42d389a9ee83af4ac7eeb0d4428aa814d728fd5dcc13e34fc99aeae6ed2657cab566e204bfe742")),
("moe_wave_comb_fp8_gaudi2.o",abi::pin("bcdf808447996e667a2bc8812c33f990a34b22890a857b1277c9d0593c826add35860bf1ee3e04ddb245bc1e2fa56db3")),
("moe_wave_gather_fp8_gaudi2.o",abi::pin("5cfef12de06168c810546f66aa12030e8906a64b505cbb8c76eb8d097065a069f053c5dbac4df6dead95cc84a8f38915")),
("moe_wave_swiglu_gaudi2.o",abi::pin("f490163041f267ea3cd9bb6826a28a72ca685c5a0f9c2d1a2a2cfff47f06a1a12ca0bbb0857efbd8c36b23b710ee0486")),
("ple_conv_gaudi2.o",abi::pin("420a65b3b8616e2a0bccba0620cbe3acb52dbcdb8587186986cd098a96945a19767acd0cef22cbc6295c521f73e323fd")),
("ple_gate_gaudi2.o",abi::pin("eff13bcb965110e7ebd0db86b5760dff9e6f047466e8baac1a5a26f2f952043011c1bf4cef5854624a1d68520b0130f6")),
("qsa_gather_gaudi2.o",abi::pin("a623d324db52d974fd99809fca86ea24a5b3a727005d6c84a5692d52a00b72ff40cd585b851d7b6047a359dde3e991b4")),
("qsa_prepo_gaudi2.o",abi::pin("6ba074f4bcf70cbfa3301709b6ff607fb6da184e99320933560d88d1496adde7f4eb67f12fe02574d98c237b7c157a70")),
("qsa_score_gaudi2.o",abi::pin("5168b19b96bb4a4c4c813c1a402b17f8ef99d5bd90e3fb1968a69d32ba0c8cbc35fce8746d06d06952a44f9f07f565eb")),
("qsa_selectb_gaudi2.o",abi::pin("fd137745826482b5039e29cfc39c5d3b6a928762524f6ed01f86ca6dda639f28aae50c8759fcc0a60df59e44388653f7")),
("qsa_sp_out_gaudi2.o",abi::pin("961747b6eb6d55ff62f9098bb49c8e50a119f0ba31251bed086c6005da892ae1244724d7a41694f49ad6b397404cfb5d")),
("qsa_sp_softmax_gaudi2.o",abi::pin("3e0f641edc9e3b7618d6474eed70afe5b2ea58ea8add36687aefc22fc8c5f7277f1be290a726361ba370e52475bc30f0")),
];

// Prompt-only and standalone recurrence kernels are authenticated and staged
// as standalone texts without modifying the REVIEWED decode windows.
pub(super) fn standalone(name: &str) -> bool {
    matches!(
        name,
        group::GROUP
            | group::GROUP_FROM
            | rows::PLAN_FROM
            | rows::PLAN8_FROM
            | group::GROUP_TRIM
            | group::COMB_PAD
            | replay::GDN_STEP_FILE
            | replay::GDN_TILE_FILE
            | group::COPY
            | "gdn_postdp_k16r2s_gaudi2.o"
    ) || super::super::fp8::cast_lanes(name).is_some()
        || group::share::FILES.contains(&name)
        || super::super::wide_prompt::is_wide_build(name)
        || direct_gdn::is_kernel(name)
        || in_place::is_kernel(name)
        || groups::is_kernel(name)
        || sum::is_kernel(name)
        || idle::FILES.contains(&name)
        || super::super::values::is_kernel(name)
        || name == replay::SCORE_PLANES
        || name == crate::engine::direct_steer::STEER_KERNEL.file
}

/// Whether `p` launches a text that shares windows with others as it was reviewed.
fn reviewed(p: &Program) -> bool {
    REVIEWED.contains(&(p.file, p.spec.text_sha384))
}

pub(super) struct Placement {
    #[cfg_attr(test, allow(dead_code))]
    pub(super) members: Vec<&'static str>,
    packed: KernelWindow,
}

// TODO(rusty-bends-overhaul): authentication is checked against the linked
// image and the entry preserves the original grid, operands and lookup mode.
pub(super) fn pack<'w>(ops: impl IntoIterator<Item = &'w Work>, auth: &Auth<'_>) -> Result<Vec<Placement>> {
    let names = auth
        .keys()
        .copied()
        .filter(|&s| !standalone(s))
        .collect::<Vec<_>>();
    let kernels = names.iter().map(|n| &auth[n]).collect::<Vec<_>>();
    let mut visits = vec![];
    for op in ops {
        if let Work::Kernel(p, _, _) = op {
            if standalone(p.file) {
                continue;
            }
            let idx = names
                .binary_search(&p.file)
                .map_err(|_| "missing program")?;
            if !reviewed(p) {
                return Err(format!("unreviewed text {}", p.file).into());
            }
            let n = p
                .space
                .grid
                .into_iter()
                .zip(p.space.box_size)
                .try_fold(1u32, |w, (a, b)| {
                    (b > 0 && a >= b)
                        .then(|| w.checked_mul(a.div_ceil(b)))
                        .flatten()
                })
                .ok_or("empty TPC grid")?;
            if p.space.first_tpc != 0 || n > 24 {
                return Err("worker range not covered".into());
            }
            visits.push((idx, n));
        }
    }
    let mut result = vec![];
    for (members, packed) in KernelWindow::pack(&kernels, &[&visits], WindowPacking::Mixed32)? {
        result.push(Placement {
            members: members.into_iter().map(|i| names[i]).collect(),
            packed,
        });
    }
    Ok(result)
}

pub(super) fn entries<'a>(
    plan: &'a [Placement],
    auth: &'a Auth<'a>,
) -> Result<BTreeMap<&'static str, (usize, Authenticated<'a>)>> {
    let mut shared = BTreeMap::new();
    for (i, p) in plan.iter().enumerate() {
        for &name in &p.members {
            let k = &auth[name];
            let entry = p.packed.entry(k)?;
            if entry.small_vlm() != k.small_vlm() || shared.insert(name, (i, entry)).is_some() {
                return Err("bad TPC window".into());
            }
        }
    }
    Ok(shared)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A step of any width launches texts that are staged by themselves or reviewed: a load refuses
    /// the others.
    #[test]
    fn every_width_launches_known_texts() {
        let resolved = super::super::super::decode::resolved_fp8_spec;
        for spec in [crate::engine::qwen4::tests::spec_35b(), resolved(false), resolved(true)] {
            let steps = [1, 2, 4, 8, 32, 64].map(|t| RowsPlan::build_replay_ctx(&spec, t, 8192));
            let tiles = [128, 256, 512].map(|t| RowsPlan::build_wide_prompt_ctx(&spec, t, 8192));
            let lanes = (!spec.fp8_weights && !spec.fp8_moe_experts).then(|| RowsPlan::build_batched_ctx(&spec, 2, 8192));
            for p in steps.into_iter().chain(tiles).chain(lanes) {
                let p = &p.unwrap();
                let [model, scratch, id_lines, routes] = storage(p).unwrap();
                let bound = Bound { p, b: p.bind(model, scratch).unwrap(), odd: false, id_lines, prefill_commit: p.rows >= 32 };
                for op in &bound.lower(routes).unwrap().ops {
                    if let Work::Kernel(k, ..) = op {
                        assert!(standalone(k.file) || reviewed(k), "T{}: {}", p.rows, k.file);
                    }
                }
            }
        }
    }

    #[test]
    #[ignore = "authenticates the release objects in GAUDIUM_KERNELS"]
    fn packed_entry_accepts_the_measured_step_on_both_parities() {
        let spec = crate::engine::qwen4::tests::spec_35b();
        let r = std::env::var("GAUDIUM_KERNELS").unwrap();
        let a = Arena::hbm(0x1001_6000_0000_0000, 100 << 30)
            .unwrap()
            .backing();
        for t in [1, 2, 4, 8, 32, 64] {
            let p = RowsPlan::build(&spec, t).unwrap();
            let lib = proof(&p, Path::new(&r), false).unwrap();
            let auth = lib
                .authenticate(rows::Rows::new(t.min(8) as u32).unwrap())
                .unwrap();
            let model = a.subspan(0, p.layout.bytes()).unwrap();
            let scratch = a.subspan(80 << 30, p.scratch_bytes).unwrap();
            let id_lines = a.subspan(98 << 30, line_bytes(t)).unwrap();
            let storage = a.subspan(99 << 30, ROUTES).unwrap();
            let mut last = None;
            for odd in [false, true] {
                let mut seq = Bound {
                    p: &p,
                    b: p.bind(model, scratch).unwrap(),
                    odd,
                    id_lines,
                    prefill_commit: false,
                }
                .lower(storage)
                .unwrap();
                let plan = pack(&seq.ops, &auth).unwrap();
                let map = entries(&plan, &auth).unwrap();
                let members = plan.iter().map(|p| p.members.clone()).collect::<Vec<_>>();
                if let Some(prev) = last.replace(members.clone()) {
                    assert_eq!(prev, members)
                }
                eprintln!(
                    "window t={t} odd={odd} grouped={}/{} windows={}",
                    map.len(),
                    auth.len(),
                    plan.len()
                );
                assert!(map.len() > plan.len() + 8);
                if let Some(Work::Kernel(p, _, _)) =
                    seq.ops.iter_mut().find(|x| matches!(x, Work::Kernel(..)))
                {
                    p.spec.text_sha384[0] ^= 255;
                }
                assert!(pack(&seq.ops, &auth).is_err());
            }
        }
    }
}
