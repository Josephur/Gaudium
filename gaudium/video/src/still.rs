//! CPU still-image decoding and JPEG SOF inspection for hardware VDEC routing.

use gaudium_base::core::vdec::VdecCodec;
use gaudium_pictures::image::decode::{decode_image, DecodeLimits};

use crate::{MediaError, MediaFrame};

/// CPU still-image decoder bridging directly to [`gaudium_pictures::image::decode::decode_image`]
/// so `vision/decode/*` behavior and exact pixel output remain 100% unchanged.
#[derive(Debug, Clone)]
pub struct CpuImageDecoder {
    limits: DecodeLimits,
}

impl CpuImageDecoder {
    pub fn new(limits: DecodeLimits) -> Self {
        Self { limits }
    }

    pub fn decode_still(&self, bytes: &[u8]) -> Result<MediaFrame, MediaError> {
        let rgb = decode_image(bytes, &self.limits).map_err(MediaError::Decode)?;
        let width = u32::try_from(rgb.width)
            .map_err(|_| MediaError::Decode("image width overflows u32".to_string()))?;
        let height = u32::try_from(rgb.height)
            .map_err(|_| MediaError::Decode("image height overflows u32".to_string()))?;
        MediaFrame::from_rgb8(width, height, rgb.data, 0)
    }
}

/// Inspects a JPEG bitstream header to classify baseline 8-bit (`VdecCodecJpegBaseline`) vs
/// extended/progressive/lossless/12-bit (`VdecCodecJpegOther`) alongside `(width, height)`.
///
/// Returns `None` when `bytes` does not start with JPEG SOI or lacks a valid SOF segment.
pub fn inspect_jpeg_for_vdec(bytes: &[u8]) -> Option<(VdecCodec, u64, u64)> {
    if bytes.get(0..2) != Some(&[0xFF, 0xD8]) {
        return None;
    }
    let mut pos = 2usize;
    while pos < bytes.len() {
        while *bytes.get(pos)? != 0xFF {
            pos += 1;
        }
        while *bytes.get(pos)? == 0xFF {
            pos += 1;
        }
        let marker = *bytes.get(pos)?;
        pos += 1;

        match marker {
            // Standalone markers with no length field (SOI, RST0..7, TEM)
            0xD8 | 0x01 | 0xD0..=0xD7 => continue,
            // EOI / SOS end header scanning
            0xD9 | 0xDA => return None,
            _ => {}
        }

        let seg_len = usize::from(u16::from_be_bytes([*bytes.get(pos)?, *bytes.get(pos + 1)?]));
        if seg_len < 2 {
            return None;
        }
        let seg_end = pos.checked_add(seg_len)?;
        let payload = bytes.get(pos + 2..seg_end)?;

        // SOF markers: 0xC0..=0xCF except DHT (0xC4), JPG (0xC8), DAC (0xCC).
        if (0xC0..=0xCF).contains(&marker) && !matches!(marker, 0xC4 | 0xC8 | 0xCC) {
            if payload.len() < 5 {
                return None;
            }
            let precision = payload[0];
            let height = u16::from_be_bytes([payload[1], payload[2]]) as u64;
            let width = u16::from_be_bytes([payload[3], payload[4]]) as u64;
            let codec = if marker == 0xC0 && precision == 8 {
                VdecCodec::VdecCodecJpegBaseline
            } else {
                VdecCodec::VdecCodecJpegOther
            };
            return Some((codec, width, height));
        }
        pos = seg_end;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_jpeg_with_sof(marker: u8, precision: u8, width: u16, height: u16) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8, 0xFF, marker, 0x00, 11, precision];
        out.extend_from_slice(&height.to_be_bytes());
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0, 0xFF, 0xD9]);
        out
    }

    #[test]
    fn jpeg_sof_inspector_separates_baseline_from_progressive() {
        let baseline = minimal_jpeg_with_sof(0xC0, 8, 1920, 1080);
        assert_eq!(
            inspect_jpeg_for_vdec(&baseline),
            Some((VdecCodec::VdecCodecJpegBaseline, 1920, 1080))
        );

        let progressive = minimal_jpeg_with_sof(0xC2, 8, 800, 600);
        assert_eq!(
            inspect_jpeg_for_vdec(&progressive),
            Some((VdecCodec::VdecCodecJpegOther, 800, 600))
        );

        let ten_bit = minimal_jpeg_with_sof(0xC0, 12, 640, 480);
        assert_eq!(
            inspect_jpeg_for_vdec(&ten_bit),
            Some((VdecCodec::VdecCodecJpegOther, 640, 480))
        );

        assert_eq!(inspect_jpeg_for_vdec(b"not a jpeg"), None);
    }

    #[test]
    fn cpu_image_decoder_is_bit_exact_with_vision_decode_image() {
        let mut ppm = b"P6\n3 2\n255\n".to_vec();
        ppm.extend_from_slice(&[
            10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180,
        ]);

        let limits = DecodeLimits {
            max_pixels: 4096 * 4096,
        };
        let direct = decode_image(&ppm, &limits).unwrap();
        let via_media = CpuImageDecoder::new(limits).decode_still(&ppm).unwrap();

        assert_eq!(via_media.surface.width, direct.width as u32);
        assert_eq!(via_media.surface.height, direct.height as u32);
        assert_eq!(via_media.surface.backing.as_host_slice(), Some(direct.data.as_slice()));
    }
}
