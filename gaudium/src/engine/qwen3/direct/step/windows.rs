//! The instruction windows of a load, by the launches of its programs (`direct_windows`).
use super::{Authenticated, BTreeMap, Call, Kernel, Library, Quant, Result, Section};
use crate::engine::direct_windows::{Text, Windows};
use g2cf_proto::crypto::sha384;

impl Library {
    /// Takes the launches of a program into the order that the windows go by.
    pub(super) fn remember(&mut self, section: &Section) -> Result<()> {
        let mut launches = Vec::new();
        for call in &section.calls {
            launches.push(match call {
                Call::Cast(lanes, grid, _) => (cast_text(&self.casts.get(lanes).ok_or("a cast without its kernel")?.1), *grid),
                Call::Kernel(i, _) => {
                    let p = self.texts.programs[*i];
                    (p.spec.text_sha384, p.sig.space)
                }
                Call::Expert(i, ..) => {
                    let p = self.texts.pinned[*i].0;
                    (p.spec.text_sha384, p.space)
                }
                Call::Project(_) | Call::Routed(..) | Call::Waiting(_) => continue,
            });
        }
        self.order.program(launches)
    }

    /// The kernels that take code windows once staged, as `stage` places
    /// them: the members of each shared window, then every other text.
    #[cfg(test)]
    pub(in super::super) fn window_kernels(&self) -> Result<Vec<Vec<String>>> {
        let (windows, kernels) = (self.pack_windows()?, self.kernels()?);
        let mut names: BTreeMap<Text, String> = self.casts.iter().map(|(lanes, (_, code))| (cast_text(code), format!("cast of {lanes} lanes"))).collect();
        names.extend(self.texts.programs.iter().map(|p| (p.spec.text_sha384, p.file.to_string())));
        names.extend(self.texts.pinned.iter().map(|(p, _)| (p.spec.text_sha384, p.file.to_string())));
        let mut lists: BTreeMap<(Option<usize>, Text), Vec<String>> = BTreeMap::new();
        for (text, k) in kernels {
            lists.entry(match windows.entry(&text, &k)? {
                Some((i, _)) => (Some(i), [0; 48]),
                None => (None, text),
            }).or_default().push(names[&text].clone());
        }
        Ok(lists.into_values().collect())
    }

    fn kernels(&self) -> Result<BTreeMap<Text, Authenticated<'_>>> {
        let mut kernels = self.texts.kernels()?;
        for (&lanes, (plan, code)) in &self.casts {
            // Plan::authenticate checks the native pin and canonical text.
            if plan.kernel != Quant::Bf16Quant || plan.unroll != 1 || plan.lanes != lanes {
                return Err("native plan".into());
            }
            kernels.insert(cast_text(code), plan.authenticate(Kernel::binary(code)?)?);
        }
        Ok(kernels)
    }

    pub(super) fn pack_windows(&self) -> Result<Windows> {
        Windows::pack(&self.kernels()?, &self.order)
    }
}

/// The text of a native cast, which is its whole code.
pub(super) fn cast_text(code: &[u8]) -> Text {
    sha384(code)
}
