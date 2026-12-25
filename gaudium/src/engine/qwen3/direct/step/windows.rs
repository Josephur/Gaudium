//! Reuse instruction windows across consecutive work on the same cores.
//! Keep every unreviewed text in its own slot and preserve H6 bindings.
use super::super::abi::pin;
use super::{Authenticated, BTreeMap, Call, Kernel, Library, Quant, Result, Section};
use g2cf_exec::tpc::{KernelWindow, WindowPacking};
#[derive(Clone, Copy, Debug, Eq, Ord, PartialOrd, PartialEq)]
pub(super) enum Member {
    Elf([u8; 48]),
    Cast(u32),
}
#[derive(Default)]
pub(super) struct Bank {
    slot: BTreeMap<Member, usize>,
    windows: Vec<KernelWindow>,
}
#[derive(Clone, Copy, Eq, Ord, PartialOrd, PartialEq)]
pub(super) enum Destination {
    Shared(usize),
    Single(Member),
}
impl Bank {
    pub(super) fn resolve<'a>(
        &'a self,
        key: Member,
        k: Authenticated<'a>,
    ) -> Result<(Destination, Authenticated<'a>)> {
        if let Some(&i) = self.slot.get(&key) {
            return Ok((Destination::Shared(i), self.windows[i].entry(&k)?));
        }
        Ok((Destination::Single(key), k))
    }
}
// Deliberately separate from the shape catalog. Pinning a replacement
// object for standalone use does not qualify its control flow for packing.
// TODO(rusty-bends-overhaul): every entry, loop and jump of each packed
// object stays inside its own authenticated text.
fn checked(text: [u8; 48]) -> bool {
    const PINS:&[[u8;48]]=&[
        pin("4687379d1cd6af4690daef8586c17d6ff0b80c1361271578cd08f372f8a611dd455ca9ef7d205924a193a68c2db89d45"),
        pin("e3017ee882dadcc6c067c33119f506fbcdec2f42c7aacf364064b50559f8e83608349e432f6754071d3b2f7aedc74c22"),
        pin("a4b193b16bce4a9ee1e990b19830fd7775c701844ebb4db6535543367ec25013f3b1c534feb4526bd881c8b46d171e87"),
        pin("7182392e70ef66bfa9ca88068e017a8394fda0af144706325a3607727417dd89bef6f2e3cc207960541046f1922d955a"),
        pin("5064c6b4ad906792520bb75a06dbf96591be8e5e7695e8a8438da4b2d1f85740ca85305fe845a9c88ef7845d3facd6f0"),
        pin("03d583defd28277747dd4aae1d49c0b24802a225a06d21424e687ec20439cfbbed64a549856bde04b808263f76542fb8"),
        pin("5b22baf82c03d6598c2d4ead2ca1a741eb693820a3c21948e3439ffee7693606fdbbe8650dc8d32170871f83c827e128"),
        pin("29b93d4862ef2f686b620a8681a56ebfa00b05c9ebe37a00b1f353592d41cb5967288ba3f4823c39217d70ddb7754378"),
        pin("b6ba598921e917a7cff9da93f7aa86927833eada1935a775d27f1080256d5099236345119537f7517f2bedf77d450bfb"),
        pin("99ed7852bf1900f10836d191d37f854fb8d948df4ebb89bbc15b2b67370ef8d431ba54881bb53199a0bc0e8be22e39e0"),
        pin("2c544ef32307d00f474bfa1955571d6f0949beb60ca81d2e1b5e978746bd50a3b6b1b67a0d54d7e8f581cf4c8253faf2"),
        pin("943dbaafa851ec38a2a43bedd089f8da37c950cb40222cd5be5976bb573588d827cafcccb3a66a2a5970f809313340f3"),
        pin("c5156e9ee59fe3375671b27c9a3c5da76dd976403a54d3b3680bd3803ae5ea34e4dc4e91e9112cd7dd487748ec906391"),
        pin("6bbd2afc23d057ba31f99c2373fbfa6f5c6fa35dcbb81b90d140be17a2b565ee716c196d0ebfc96d0440ccb7b611d5e5"),
        pin("1ab33abc82b2424e0702c39621a2b144ddd035a585a9cda2a0b210b53b92cae8f074de096468dca87bb6d0071a8aaab8"),
        pin("90f44fd35632e484f7dd21726d99d60445e0f754c1ac80ca64346124a58bc2e040ed2aa63c15180c7e3a31c3f4ee9ca7"),
        pin("dd56b5d0630084a7b20f930fdf552900183a6b6e39ddef126b4990ea9ebc0f44f8dd87dac6b2a9e00865100694149951"),
        pin("a0b08a7521498eb5716d4b5bbbab5c177ba5403e349026a33b014f6bd1b0e4f2ff27cd127f139f525197cc6aca79c2db"),
        pin("16d49ab0209ccb98965f7732fd15980c4c6d3b50bc68238f47372f47f5327671f83681b64b889e0bd1d24d9a91d90d3d"),
        pin("f5e4497ecdbf9f854aba49249b7def6875f543492c9fe7e78d2572926c99baae5e7eb730140df400e3a7dccfb1ff794f"),
        pin("b6aabfe3c9ecaf8ebfa32402c4961d420252ca4c74b1f4ec4b34f5447bd631eb98f8421e606a32b1717f4992d1663cb9"),
        pin("992937a1f30b21c9ec0f77ad2cb127fecc2458f002a5a8fdb744777485c9b9bc60873a2640cade823b26763e81a92660"),
        pin("22a0fb90dda7325eac362797a87549a84d97bf114720cea60118adac832b741ed73527abc9c6512e73d955ba8887e8e5"),
        pin("9664f4a4043d016ba7199156e5f4c49a86a87154f658e8f6ec7333d2081062b2ec6137d7b32ae689ba906a57a86d550b"),
        pin("2c2191d8bc40a440a39f1315710c2d3bbdb6885bd633ef0c3510a4cf93a9882d2ffc05e09eae6ace96a67140f7d8235f"),
        pin("62068e95b885142aab91b48b24b6633b9e7cc6b40bbe71bad893e0fde551cad36b0130491a46298530f085f919aac22f"),
        pin("e8330e3d69527b6ff104d13fbf4b2bc72a4ac0e884a5beb0cc9ee7696c5a1bb64bbb44da29c6418458e0f8128ea9ef79"),
        pin("116794f95d135be712c0c47269cdd5f219a4342743a193941f3aed47e1ea174962dde5f7c4f1f8f1a739c3391357d9e9"),
        pin("dc33565a87d2bfc8031586a417215653c81d722054f024dc6c674ab280317b6c5456294510f27013ba5aa0f9fb50de69"),
        pin("4041bf0aba283b3352613da0c90b9cd4b8338f7fec1be0d2647e511450b0a7e655980075989354cc4810069cbc765a82"),
        pin("b3513d245953dc9f0cc2bb95b6315a408ab0c4a724cd52ea53d9295c932aab7266f474def25090d02089f81498380c4f"),
        pin("e7cdcda1e4e4f4e10512235a939cd204a83e28a9dbcd7a79ac88aa8305476d0ac884fbb3af7c0db25e74b8e9477c1161"),
        pin("8a82c40d7f92b99648dff28d657efe46e450a4b1091159017d6cb8c57ba182087481f647eec859729fbc28343befd19b"),
        pin("722e5f6eb47db4839a54b3d129bc49bc8402ff52a4028e698a252a73e23acc5d0db0e3ff8b1b185180f396f6c68160cf"),
        pin("6f544cadf9be6c74a00dc1f56e7a7f19dcf5aa6d22d6f870acbb21b85f6a60dd0b7733c17b90a00ec2816d4e3c758c03"),
        pin("89879bf762abc91e72ba43d633a6ad0f82d700937c03a6cce67f3a204fe2dbf2589d1f9e39279ed4fa72dd2eb03765cd"),
        pin("bec672981c27dbb04c98164f8abffc6eea7937eeae609561f41e4ae251b22ea4e6f811be177cfa173bd6757d6beb03de"),
        pin("e3561f51ff345cd10557b30d7c06fafd3766c4911a6a1d0662e751ef3c6ab77b5190f473a6a8af562f7ff3476554bf0c"),
    ];
    PINS.contains(&text)
}
impl Library {
    pub(super) fn remember(&mut self, section: &Section) -> Result<()> {
        let mut list = Vec::new();
        for call in &section.calls {
            let (member, grid) = match call {
                Call::Cast(lanes, g, _) => (Member::Cast(*lanes), *g),
                Call::Kernel(i, _) => {
                    let p = self.texts.programs[*i];
                    (Member::Elf(p.spec.text_sha384), p.sig.space)
                }
                Call::Expert(i, ..) => {
                    let p = self.texts.pinned[*i].0;
                    (Member::Elf(p.spec.text_sha384), p.space)
                }
                Call::Project(_) | Call::Routed(..) | Call::Waiting(_) => continue,
            };
            let workers = grid
                .grid
                .into_iter()
                .zip(grid.box_size)
                .try_fold(1u32, |v, (n, b)| {
                    if b == 0 || n < b {
                        None
                    } else {
                        v.checked_mul(n.div_ceil(b))
                    }
                })
                .ok_or("grid")?;
            if grid.first_tpc != 0 || workers > 24 {
                return Err("unexpected window coverage".into());
            }
            list.push((member, workers));
        }
        if !list.is_empty() {
            self.visits.push(list);
        }
        Ok(())
    }
    /// The kernels that take code windows once staged, as `stage` places
    /// them: the members of each shared window, then every other text.
    #[cfg(test)]
    pub(in super::super) fn window_kernels(&self) -> Result<Vec<Vec<String>>> {
        let bank = self.pack_windows()?;
        let mut windows = vec![vec![]; bank.windows.len()];
        let mut single = BTreeMap::new();
        let texts = self.texts.programs.iter().map(|p| (Member::Elf(p.spec.text_sha384), p.file.to_string()));
        let texts = texts.chain(self.texts.pinned.iter().map(|(p, _)| (Member::Elf(p.spec.text_sha384), p.file.to_string())));
        let casts = self.casts.keys().map(|&l| (Member::Cast(l), format!("cast of {l} lanes")));
        for (key, name) in texts.chain(casts) {
            let list = match bank.slot.get(&key) {
                Some(&i) => &mut windows[i],
                None => single.entry(key).or_default(),
            };
            if !list.contains(&name) {
                list.push(name);
            }
        }
        windows.extend(single.into_values());
        Ok(windows)
    }
    pub(super) fn pack_windows(&self) -> Result<Bank> {
        let mut kernels = BTreeMap::new();
        for &p in &self.texts.programs {
            if checked(p.spec.text_sha384) {
                kernels
                    .entry(Member::Elf(p.spec.text_sha384))
                    .or_insert(p.authenticate(&self.texts.files[p.file])?);
            }
        }
        for (&lanes, (p, file)) in &self.casts {
            // Plan::authenticate checks the native pin and canonical text.
            if p.kernel != Quant::Bf16Quant || p.unroll != 1 || p.lanes != lanes {
                return Err("native plan".into());
            }
            kernels.insert(Member::Cast(lanes), p.authenticate(Kernel::binary(file)?)?);
        }
        let keys = kernels.keys().copied().collect::<Vec<_>>();
        let input = kernels.values().collect::<Vec<_>>();
        let mut lists = Vec::new();
        for visits in &self.visits {
            let mut list = Vec::new();
            for &(key, count) in visits {
                if let Ok(id) = keys.binary_search(&key) {
                    list.push((id, count));
                } else if !list.is_empty() {
                    lists.push(std::mem::take(&mut list));
                }
            }
            if !list.is_empty() {
                lists.push(list);
            }
        }
        if lists.is_empty() {
            return Err("no reviewed visits".into());
        }
        let refs = lists.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let mut result = Bank::default();
        let groups = KernelWindow::pack(&input, &refs, WindowPacking::Mixed32)?;
        for (ids, w) in groups {
            for i in ids {
                let _ = w.offset_of(input[i])?;
                if result.slot.insert(keys[i], result.windows.len()).is_some() {
                    return Err("duplicate member".into());
                }
            }
            result.windows.push(w);
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_reviewed_texts_can_share_a_window() {
        use super::super::super::{catalog, sampler};
        let pins: std::collections::BTreeSet<_> = catalog::entries()
            .map(|e| e.program.spec.text_sha384)
            .filter(|&pin| checked(pin))
            .collect();
        assert_eq!(pins.len(), 35);
        assert!(!checked([0; 48]));
        assert!(sampler::entries().all(|e| !checked(e.program.spec.text_sha384)));
    }
}
