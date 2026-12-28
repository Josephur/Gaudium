//! Decoded pictures and the decoders of picture files.

use std::path::Path;

pub mod decode;

/// Uncompressed 8-bit RGB image, rows top to bottom, 3 bytes per pixel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub fn from_raw(width: usize, height: usize, data: Vec<u8>) -> Result<Self, String> {
        if width == 0 || height == 0 {
            return Err("image has zero size".into());
        }
        let want = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or("image dimensions overflow")?;
        if data.len() != want {
            return Err(format!(
                "raw RGB8 image {width}x{height} needs {want} bytes, got {}",
                data.len()
            ));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Parses a binary PPM (`P6`, maxval 255). Header comments (`# ...`) are accepted.
    pub fn parse_ppm(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 2 || &bytes[..2] != b"P6" {
            return Err(
                "not a binary PPM (P6) file; convert the image to PPM or pass raw RGB8".into(),
            );
        }
        let mut pos = 2usize;
        let mut fields = [0usize; 3];
        for f in &mut fields {
            // whitespace and comments before each header number
            loop {
                match bytes.get(pos) {
                    Some(b'#') => {
                        while pos < bytes.len() && bytes[pos] != b'\n' {
                            pos += 1;
                        }
                    }
                    Some(c) if c.is_ascii_whitespace() => pos += 1,
                    Some(_) => break,
                    None => return Err("truncated PPM header".into()),
                }
            }
            let start = pos;
            while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                pos += 1;
            }
            if start == pos || pos - start > 9 {
                return Err("malformed PPM header number".into());
            }
            *f = std::str::from_utf8(&bytes[start..pos])
                .ok()
                .and_then(|s| s.parse().ok())
                .ok_or("malformed PPM header number")?;
        }
        let [width, height, maxval] = fields;
        if maxval != 255 {
            return Err(format!(
                "PPM maxval {maxval} is not supported (8-bit, maxval 255 only)"
            ));
        }
        // exactly one whitespace byte separates the header from the pixel data
        if !bytes.get(pos).is_some_and(u8::is_ascii_whitespace) {
            return Err("malformed PPM header (no separator before pixel data)".into());
        }
        pos += 1;
        let want = width
            .checked_mul(height)
            .and_then(|p| p.checked_mul(3))
            .ok_or("PPM dimensions overflow")?;
        if bytes.len() - pos < want {
            return Err(format!(
                "PPM {width}x{height} needs {want} pixel bytes, file holds {}",
                bytes.len() - pos
            ));
        }
        Self::from_raw(width, height, bytes[pos..pos + want].to_vec())
    }

    pub fn load_ppm(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        Self::parse_ppm(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// Loads `WIDTHxHEIGHT:path` raw RGB8 (no header).
    pub fn load_raw_rgb(spec: &str) -> Result<Self, String> {
        let (dims, path) = spec
            .split_once(':')
            .ok_or("raw image spec must be WIDTHxHEIGHT:path")?;
        let (w, h) = dims
            .split_once(['x', 'X'])
            .ok_or("raw image spec must be WIDTHxHEIGHT:path")?;
        let width: usize = w
            .parse()
            .map_err(|_| format!("invalid raw image width '{w}'"))?;
        let height: usize = h
            .parse()
            .map_err(|_| format!("invalid raw image height '{h}'"))?;
        let data = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_raw(width, height, data).map_err(|e| format!("{path}: {e}"))
    }
}
