//! WAV decoding: RIFF / WAVE files with integer PCM (8, 16, 24 or 32 bits) or IEEE float (32 or
//! 64 bits) samples, plain or in the extensible header, any channel count. The channels are
//! averaged to one; samples are scaled to [-1, 1) as the common audio loaders scale them
//! (integer value / 2^(bits - 1), 8-bit samples centred on 128).

/// A decoded clip: one channel at its file's rate.
#[derive(Debug, Clone, PartialEq)]
pub struct Wav {
    pub rate: u32,
    pub samples: Vec<f32>,
}

/// Format codes of the `fmt ` chunk.
const PCM: u16 = 1;
const FLOAT: u16 = 3;
const EXTENSIBLE: u16 = 0xFFFE;

fn u16_at(b: &[u8], o: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(o..o + 2)?.try_into().ok()?))
}

fn u32_at(b: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
}

/// Where the samples of a file lie and how they are stored: what its `fmt ` and `data` chunks say.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Framing {
    tag: u16,
    channels: u16,
    rate: u32,
    /// The bytes of one sample of one channel.
    width: usize,
    /// The samples, as bytes of the file.
    data: std::ops::Range<usize>,
    /// The whole frames among them.
    frames: usize,
}

#[cfg(feature = "rattle")]
gaudium_both::same_bits_by_eq!(Framing);

fn shape_refused(channels: u16, rate: u32) -> String {
    format!("WAV file with {channels} channels at {rate} Hz (one or more channels at {MIN_RATE} to {MAX_RATE} Hz)")
}

fn format_refused(tag: u16, bits: u16) -> String {
    format!("unsupported WAV sample format (format {tag}, {bits} bits): integer PCM of 8 to 32 bits or float of 32 or 64 bits")
}

/// The framing of a file, read by the language that `GAUDIUM_RATTLE` names.
// TODO(rusty-bends-overhaul): a framing that is accepted has its samples inside the file, one channel or more and
// samples of 1 to 8 bytes (`gr_wav` in gaudium/rattle/rt/src/media/wav.rt proves it of the Rattle text).
#[cfg_attr(feature = "rattle", track_caller)]
fn framing(bytes: &[u8]) -> Result<Framing, String> {
    #[cfg(feature = "rattle")]
    return gaudium_both::both::run(gaudium_both::both::Part::Media, bytes.len(), || framing_in_rust(bytes), || framing_in_rattle(bytes));
    #[cfg(not(feature = "rattle"))]
    framing_in_rust(bytes)
}

#[cfg(feature = "rattle")]
#[doc(hidden)]
pub fn framing_in_rattle(bytes: &[u8]) -> Result<Framing, String> {
    let w = gaudium_rattle::media::wav::head(bytes);
    Err(match w.code {
        0 => return Ok(Framing { tag: w.tag, channels: w.channels, rate: w.rate, width: w.width, data: w.data..w.end, frames: w.frames }),
        1 => "not a WAV file (no RIFF / WAVE header)".into(),
        2 => "fmt chunk too short".into(),
        3 => "extensible fmt chunk too short".into(),
        4 => "WAV file without a fmt chunk".into(),
        5 => "WAV file without a data chunk".into(),
        6 => shape_refused(w.channels, w.rate),
        _ => format_refused(w.tag, w.bits),
    })
}

#[doc(hidden)]
pub fn framing_in_rust(bytes: &[u8]) -> Result<Framing, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("not a WAV file (no RIFF / WAVE header)".into());
    }
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<std::ops::Range<usize>> = None;
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let id = &bytes[at..at + 4];
        let size = u32_at(bytes, at + 4).ok_or("truncated chunk header")? as usize;
        let body_start = at + 8;
        // a data chunk may claim more than the file holds (a stream written before its length
        // was known): take what is there
        let body_end = body_start.saturating_add(size).min(bytes.len());
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => {
                let tag = u16_at(body, 0).ok_or("fmt chunk too short")?;
                let channels = u16_at(body, 2).ok_or("fmt chunk too short")?;
                let rate = u32_at(body, 4).ok_or("fmt chunk too short")?;
                let bits = u16_at(body, 14).ok_or("fmt chunk too short")?;
                // the extensible header names the real format in its sub-format GUID
                let tag = if tag == EXTENSIBLE {
                    u16_at(body, 24).ok_or("extensible fmt chunk too short")?
                } else {
                    tag
                };
                fmt = Some((tag, channels, rate, bits));
            }
            b"data" => data = Some(body_start..body_end),
            _ => {}
        }
        // chunks are padded to an even size
        at = body_start.saturating_add(size).saturating_add(size & 1);
    }
    let (tag, channels, rate, bits) = fmt.ok_or("WAV file without a fmt chunk")?;
    let data = data.ok_or("WAV file without a data chunk")?;
    if channels == 0 || !(MIN_RATE..=MAX_RATE).contains(&rate) {
        return Err(shape_refused(channels, rate));
    }
    let width = match (tag, bits) {
        (PCM, 8 | 16 | 24 | 32) | (FLOAT, 32 | 64) => usize::from(bits / 8),
        _ => return Err(format_refused(tag, bits)),
    };
    let frames = data.len() / (width * usize::from(channels));
    Ok(Framing { tag, channels, rate, width, data, frames })
}

/// Decodes a WAV file.
#[cfg_attr(feature = "rattle", track_caller)]
pub fn decode(bytes: &[u8]) -> Result<Wav, String> {
    let Framing { tag, channels, rate, width, data, frames: n } = framing(bytes)?;
    let data = &bytes[data];
    let ch = usize::from(channels);
    let frame = width * ch;
    let sample = |s: &[u8]| -> f32 {
        match (tag, width) {
            (PCM, 1) => (f32::from(s[0]) - 128.0) / 128.0,
            (PCM, 2) => f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0,
            (PCM, 3) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
            (PCM, 4) => (f64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]])) / 2_147_483_648.0) as f32,
            (FLOAT, 4) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
            _ => f64::from_le_bytes(s[..8].try_into().unwrap()) as f32,
        }
    };
    let mut samples = Vec::with_capacity(n);
    for f in data.chunks_exact(frame) {
        if ch == 1 {
            samples.push(sample(f));
        } else {
            let sum: f32 = f.chunks_exact(width).map(sample).sum();
            samples.push(sum / ch as f32);
        }
    }
    Ok(Wav { rate, samples })
}

/// The sample rates a file may have: telephone quality to studio rates (outside them the
/// resampler's work per output sample is unbounded or the clip holds nothing worth hearing).
pub const MIN_RATE: u32 = 4_000;
pub const MAX_RATE: u32 = 192_000;

/// The first `max_out` samples of `samples` at `from` Hz resampled to `to` Hz: band-limited
/// interpolation with a Hann-windowed sinc of 32 zero crossings on each side, the cut-off at the
/// lower of the two Nyquist rates. Only the input those output samples need is read.
pub fn resample(samples: &[f32], from: u32, to: u32, max_out: usize) -> Vec<f32> {
    if from == to || samples.is_empty() {
        let n = gaudium_base::verified::af_samples(samples.len() as u64, max_out as u64) as usize;
        return samples[..n].to_vec();
    }
    let ratio = f64::from(from) / f64::from(to);
    let fc = (1.0 / ratio).min(1.0);
    let half = 32.0 / fc;
    let n_out = gaudium_base::verified::af_resampled(
        samples.len() as u64,
        u64::from(from),
        u64::from(to),
        max_out as u64,
    ) as usize;
    let mut out = Vec::with_capacity(n_out);
    for j in 0..n_out {
        let t = j as f64 * ratio;
        let lo = (t - half).ceil().max(0.0) as usize;
        let hi = ((t + half).floor() as usize).min(samples.len() - 1);
        let mut acc = 0.0f64;
        for (k, &x) in samples.iter().enumerate().take(hi + 1).skip(lo) {
            let d = t - k as f64;
            let arg = std::f64::consts::PI * d * fc;
            let sinc = if arg.abs() < 1e-12 { 1.0 } else { arg.sin() / arg };
            let win = 0.5 + 0.5 * (std::f64::consts::PI * d / half).cos();
            acc += f64::from(x) * fc * sinc * win;
        }
        out.push(acc as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(tag: u16, channels: u16, rate: u32, bits: u16, data: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(b"RIFF");
        b.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
        b.extend_from_slice(b"WAVEfmt ");
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&tag.to_le_bytes());
        b.extend_from_slice(&channels.to_le_bytes());
        b.extend_from_slice(&rate.to_le_bytes());
        let align = channels * bits / 8;
        b.extend_from_slice(&(rate * u32::from(align)).to_le_bytes());
        b.extend_from_slice(&align.to_le_bytes());
        b.extend_from_slice(&bits.to_le_bytes());
        b.extend_from_slice(b"data");
        b.extend_from_slice(&(data.len() as u32).to_le_bytes());
        b.extend_from_slice(data);
        b
    }

    #[test]
    fn integer_and_float_samples_scale_as_the_audio_loaders_do() {
        let d16: Vec<u8> = [0i16, 16384, -32768, 32767].iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = decode(&wav(PCM, 1, 16000, 16, &d16)).unwrap();
        assert_eq!(w.rate, 16000);
        assert_eq!(w.samples, vec![0.0, 0.5, -1.0, 32767.0 / 32768.0]);
        let w8 = decode(&wav(PCM, 1, 8000, 8, &[128, 192, 0])).unwrap();
        assert!(decode(&wav(PCM, 1, 1, 8, &[128])).is_err(), "a 1 Hz file");
        assert_eq!(w8.samples, vec![0.0, 0.5, -1.0]);
        let d24 = [0x00, 0x00, 0x40, 0x00, 0x00, 0x80];
        assert_eq!(decode(&wav(PCM, 1, 16000, 24, &d24)).unwrap().samples, vec![0.5, -1.0]);
        let df: Vec<u8> = [0.25f32, -0.75].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(&wav(FLOAT, 1, 16000, 32, &df)).unwrap().samples, vec![0.25, -0.75]);
    }

    #[test]
    fn channels_are_averaged_and_bad_files_refused() {
        let st: Vec<u8> = [16384i16, 0, -16384, -16384].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(decode(&wav(PCM, 2, 16000, 16, &st)).unwrap().samples, vec![0.25, -0.5]);
        assert!(decode(b"not a wav file at all").is_err());
        assert!(decode(&wav(PCM, 1, 16000, 12, &[0, 0])).is_err());
        assert!(decode(&wav(PCM, 0, 16000, 16, &[0, 0])).is_err());
        // a data chunk claiming more than the file holds: what is there is read
        let mut b = wav(PCM, 1, 16000, 16, &[0, 64, 0, 192]);
        let n = b.len();
        b[n - 8..n - 4].copy_from_slice(&1000u32.to_le_bytes());
        assert_eq!(decode(&b).unwrap().samples, vec![0.5, -0.5]);
    }

    #[test]
    fn resampling_keeps_a_tone_and_the_length() {
        let tone: Vec<f32> = (0..48000).map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin()).collect();
        let r = resample(&tone, 48000, 16000, usize::MAX);
        assert_eq!(r.len(), 16000);
        // away from the edges the 440 Hz tone comes through within 1 %
        for (j, &v) in r.iter().enumerate().skip(200).take(15600) {
            let want = (2.0 * std::f64::consts::PI * 440.0 * j as f64 / 16000.0).sin();
            assert!((f64::from(v) - want).abs() < 0.01, "{j}: {v} vs {want}");
        }
        assert_eq!(resample(&tone, 16000, 16000, usize::MAX), tone);
        // only what is kept is made
        assert_eq!(resample(&tone, 48000, 16000, 100).len(), 100);
        assert_eq!(resample(&tone, 48000, 16000, 100), r[..100]);
        assert_eq!(resample(&tone, 16000, 16000, 7).len(), 7);
    }
}
