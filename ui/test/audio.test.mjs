// Unit tests of the pure audio parts: limits and estimates, mono mix, resampling, the WAV writer, levels and the quiet-clip
// warning and lift (no DOM, no Web Audio): node --test ui/test/
import test from 'node:test';
import assert from 'node:assert/strict';
import {
  AUDIO_RATE, AUDIO_MAX_S, isAudioFile, fmtDuration, estimateAudio, audioSecondsOfBase64, checkDuration, mixMono, resample,
  encodeWav, base64OfBuffer, clipLevels, levelWarning, liftGain, SILENT_DB, QUIET_DB, LIFT_MAX_DB, recordUnavailable,
} from '../js/lib/audio.js';

const sine = (n, amp, rate = AUDIO_RATE, hz = 440) => Float32Array.from({ length: n }, (_, i) => amp * Math.sin((2 * Math.PI * hz * i) / rate));

test('audio files by type, or by name when the browser gives no type', () => {
  assert.equal(isAudioFile({ type: 'audio/mpeg', name: 'x' }), true);
  assert.equal(isAudioFile({ type: '', name: 'talk.FLAC' }), true);
  assert.equal(isAudioFile({ type: 'application/octet-stream', name: 'a.opus' }), true);
  assert.equal(isAudioFile({ type: 'video/mp4', name: 'a.mp3' }), false);
  assert.equal(isAudioFile({ type: '', name: 'notes.txt' }), false);
});

test('durations, the clip limit and the token estimate', () => {
  assert.equal(fmtDuration(3.54), '0:03.5');
  assert.equal(fmtDuration(59.94), '0:59.9');
  assert.equal(fmtDuration(67), '1:07');
  assert.equal(fmtDuration(-1), '');
  assert.equal(checkDuration(0), 'The clip is empty.');
  assert.equal(checkDuration(AUDIO_MAX_S), null);
  assert.match(checkDuration(AUDIO_MAX_S + 1), /at most 5:00/);
  assert.equal(estimateAudio(0), 2);                                 // the begin and end markers
  assert.equal(estimateAudio(1), 25 + 2);                            // 40 ms a token
  assert.equal(estimateAudio(10 * AUDIO_MAX_S), estimateAudio(AUDIO_MAX_S), 'the server cuts at the limit');
  // a stored WAV part: 44-byte header + 2 bytes a sample
  const wav = base64OfBuffer(encodeWav(new Float32Array(AUDIO_RATE)));
  assert.equal(audioSecondsOfBase64(wav), 1);
  assert.equal(audioSecondsOfBase64(`data:audio/wav;base64,${wav}`), 1);
  assert.equal(audioSecondsOfBase64(''), 0);
});

test('mono mix averages the channels; one channel passes through', () => {
  const a = Float32Array.from([1, 0, -1]), b = Float32Array.from([0, 1, 1]);
  assert.equal(mixMono([a]), a);
  assert.deepEqual(Array.from(mixMono([a, b])), [0.5, 0.5, 0]);
});

test('resampling keeps the length ratio and a tone below the cut-off', () => {
  const x = sine(48000, 0.5, 48000, 440);
  assert.equal(resample(x, 16000, 16000), x);
  const y = resample(x, 48000, 16000);
  assert.equal(y.length, 16000);
  const lv = clipLevels(y.subarray(1000, 15000));
  assert.ok(Math.abs(lv.peak - 20 * Math.log10(0.5)) < 0.3, `peak ${lv.peak}`);
  // a tone above the new Nyquist frequency is filtered out
  const hi = resample(sine(48000, 0.5, 48000, 12000), 48000, 16000);
  assert.ok(clipLevels(hi.subarray(1000, 15000)).peak < -30);
  assert.equal(resample(new Float32Array(3), 16000, 48000).length, 9);
});

test('the WAV writer: a 16-bit mono PCM header, clipped samples', () => {
  const buf = encodeWav(Float32Array.from([0, 1, -1, 2, -2, 0.5]), 22050);
  const v = new DataView(buf);
  const s = (o, n) => String.fromCharCode(...new Uint8Array(buf, o, n));
  assert.equal(buf.byteLength, 44 + 12);
  assert.equal(s(0, 4), 'RIFF');
  assert.equal(v.getUint32(4, true), 36 + 12);
  assert.equal(s(8, 8), 'WAVEfmt ');
  assert.equal(v.getUint16(20, true), 1);                             // PCM
  assert.equal(v.getUint16(22, true), 1);                             // mono
  assert.equal(v.getUint32(24, true), 22050);
  assert.equal(v.getUint32(28, true), 44100);                         // byte rate
  assert.equal(v.getUint16(34, true), 16);
  assert.equal(s(36, 4), 'data');
  assert.deepEqual([0, 1, 2, 3, 4, 5].map((i) => v.getInt16(44 + 2 * i, true)), [0, 32767, -32768, 32767, -32768, 16384]);
  assert.equal(Buffer.from(base64OfBuffer(buf), 'base64').equals(Buffer.from(buf)), true);
});

test('levels, the silent and quiet warnings, and the lift of a quiet clip', () => {
  const silent = clipLevels(new Float32Array(AUDIO_RATE));
  assert.equal(silent.peak, -Infinity);
  assert.equal(levelWarning(silent).kind, 'silent');
  assert.equal(liftGain(silent), 0, 'a silent clip is not raised');
  const quiet = clipLevels(sine(AUDIO_RATE, 10 ** (-50 / 20)));
  assert.ok(quiet.loud < QUIET_DB && quiet.loud > SILENT_DB);
  assert.equal(levelWarning(quiet).kind, 'quiet');
  assert.match(levelWarning(quiet, 12).text, /raised by 12 dB/);
  assert.equal(liftGain(quiet), LIFT_MAX_DB, 'raised by at most the limit');
  const soft = clipLevels(sine(AUDIO_RATE, 10 ** (-30 / 20)));
  assert.equal(levelWarning(soft), null);
  assert.ok(Math.abs(liftGain(soft) - 29) < 0.1, 'the peak goes to -1 dBFS');
  const loud = clipLevels(sine(AUDIO_RATE, 0.5));
  assert.equal(liftGain(loud), 0);
  assert.equal(levelWarning(null), null);
  // the loudest 100 ms, not the average, says whether anyone spoke
  const burst = new Float32Array(AUDIO_RATE * 5); burst.set(sine(1600, 0.5), 0);
  const lv = clipLevels(burst);
  assert.ok(lv.loud > lv.rms + 10);
});

test('recording needs a secure context, getUserMedia and Web Audio', () => {
  assert.match(recordUnavailable({ isSecureContext: false }), /HTTPS/);
  assert.match(recordUnavailable({ isSecureContext: true, navigator: {} }), /does not offer the microphone/);
  assert.match(recordUnavailable({ isSecureContext: true, navigator: { mediaDevices: { getUserMedia() {} } } }), /no Web Audio/);
  assert.equal(recordUnavailable({ isSecureContext: true, navigator: { mediaDevices: { getUserMedia() {} } }, AudioContext: class {} }), null);
});

test('the clip limit follows /props', async () => {
  const { setAudioLimits, audioMaxS, checkDuration: cd, estimateAudio: ea, AUDIO_MAX_S: def } = await import('../js/lib/audio.js');
  setAudioLimits({ audio: { max_clip_s: 30 } });
  assert.equal(audioMaxS(), 30);
  assert.match(cd(31), /at most 0:30\.0/);
  assert.equal(ea(60), ea(30), 'the server cuts at the clip limit');
  setAudioLimits({});
  assert.equal(audioMaxS(), def);
});
