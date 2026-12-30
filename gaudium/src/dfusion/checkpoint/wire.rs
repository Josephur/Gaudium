//! Writes and reads the plain fields of a DFusion checkpoint.

pub(crate) struct Writer(pub(super) Vec<u8>);
impl Writer {
    pub(super) fn u8(&mut self, n: u8) {
        self.0.push(n)
    }
    pub(crate) fn u32(&mut self, n: u32) {
        self.0.extend(n.to_le_bytes())
    }
    pub(super) fn u64(&mut self, n: u64) {
        self.0.extend(n.to_le_bytes())
    }
    pub(crate) fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.0.extend(b)
    }
}
pub(crate) struct Reader<'a>(pub(super) &'a [u8]);
impl<'a> Reader<'a> {
    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let (b, left) = self
            .0
            .split_at_checked(n)
            .ok_or("truncated DFusion checkpoint")?;
        self.0 = left;
        Ok(b)
    }
    pub(super) fn array<const N: usize>(&mut self) -> Result<[u8; N], String> {
        self.take(N)?
            .try_into()
            .map_err(|_| "DFusion field length".into())
    }
    pub(super) fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    pub(super) fn flag(&mut self) -> Result<bool, String> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err("invalid DFusion flag".into()),
        }
    }
    pub(crate) fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.array()?))
    }
    pub(super) fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.array()?))
    }
    pub(crate) fn bytes(&mut self) -> Result<&'a [u8], String> {
        let n = usize::try_from(self.u64()?).map_err(|_| "DFusion length overflow")?;
        self.take(n)
    }
    pub(super) fn metric(&mut self, max: f64) -> Result<Option<f64>, String> {
        let f = f64::from_bits(self.u64()?);
        if f == -1.0 {
            Ok(None)
        } else if f.is_finite() && (0.0..=max).contains(&f) {
            Ok(Some(f))
        } else {
            Err("invalid DFusion metric".into())
        }
    }
}
