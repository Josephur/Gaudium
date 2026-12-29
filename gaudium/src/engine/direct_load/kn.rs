//! Stream transposed weight banks to their device destinations.
use super::packing::{Pool, Source};
use crate::engine::shared::weight_pack::Bank;
use g2cf_exec::arena::Span;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

impl Bank {
    fn check(self, src: &[u8]) -> std::result::Result<(), String> {
        if self.bytes() == Some(src.len()) && !src.is_empty() && matches!(self.code, 1 | 2) {
            return Ok(());
        }
        Err(format!("{} bytes for {self:?}", src.len()))
    }
}

impl<'env> Pool<'_, 'env> {
    /// The bank at `dst`, from the rows `src` of a checkpoint. `check` sees every finished piece.
    pub(crate) fn pack_kn(
        &self,
        name: &str,
        dst: Span,
        src: impl Into<Source<'env>>,
        bank: Bank,
        check: fn(&[u8]) -> std::result::Result<(), String>,
    ) -> Result<()> {
        let src = src.into();
        bank.check(src.bytes()).map_err(|e| format!("{name}: {e}"))?;
        if dst.bytes() != src.bytes().len() as u64 {
            return Err(format!("{name}: {} bytes for {bank:?}", dst.bytes()).into());
        }
        self.pack(name, dst, bank.n * bank.code, move |at, out| {
            bank.rows(src.bytes(), at, out);
            check(out)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_source_of_another_size_is_refused() {
        for (k, n, count, code) in [(2, 2, 1, 4), (0, 2, 1, 2), (2, 2, 0, 2), (usize::MAX, 2, 1, 2), (2, 2, 1, 2)] {
            assert!(Bank { k, n, count, code }.check(&[0; 16]).is_err());
        }
        assert!(Bank { k: 2, n: 2, count: 2, code: 2 }.check(&[0; 16]).is_ok());
    }
}
