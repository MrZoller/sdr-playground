# HONESTY.md — from-scratch vs. verified-against ledger

The one rule of this project: **implement the DSP yourself, then verify it
against a trusted reference, every time.** This file is the running record of
that discipline — per module, what was hand-rolled, what reference it was
checked against, and the *measured* agreement. No faked decodes, no
"close enough" without a number.

Legend:
- **From scratch** — written in numpy from the math, no DSP-library shortcut.
- **Reference** — the trusted thing we pin it to.
- **Agreement** — the actual measured error / result, with the test that produces it.

---

## Stage 0 — Raw IQ flowing

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `.cf32` interleaved float32 I/O (`capture.save/load_cf32`) | format handling | numpy round-trip | exact (`complex64` bit-identical) | `tests/test_capture.py::test_cf32_roundtrip` |
| `.npy` IQ I/O | format handling | numpy round-trip | exact | `tests/test_capture.py::test_npy_roundtrip` |
| `synthetic_iq` tone generator | yes | spectrum peak location | peak within < 200 Hz of requested offset (bin spacing ≈ 31 Hz) | `tests/test_capture.py::test_synthetic_tone_lands_in_right_bin` |
| RTL-SDR device wrapper (`RtlSdrSource`) | N/A — hardware I/O (library allowed) | `rtl_test` / on-air capture | _pending real hardware_ | manual |

**Hardware acceptance (Stage 0):** capture a known-strong local FM broadcast
station and show clear energy at its offset.
**Status:** _pending — requires the NESDR dongle (this dev container has no
hardware)._ The synthetic-tone path stands in for the IQ→disk→plot pipeline and
is fully verified above.

## Stage 1 — DFT → spectrum → waterfall

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `dft` (vectorized matrix DFT) | yes | `numpy.fft.fft` | **max_abs_error = 3.49e-11**, rel_error = 2.87e-13 (random complex, N up to 1024) | `tests/test_transforms.py::test_dft_matches_numpy_fft`, `::test_dft_agreement_is_logged` |
| `dft_naive` (explicit per-bin loop) | yes | `numpy.fft.fft` | matches to < 1e-9 (N up to 64) | `::test_dft_naive_matches_numpy_fft` |
| `idft` (inverse) | yes | `numpy.fft.ifft` + round-trip | matches to < 1e-9; `idft(dft(x)) == x` | `::test_idft_matches_numpy_ifft`, `::test_idft_inverts_dft` |
| `hann` / `hamming` / `blackman` windows | yes | `numpy.hanning/hamming/blackman` | matches to < 1e-12 | `::test_windows_match_numpy` |
| `psd` spectrum helper | yes (windowing + power norm) | self-consistent w/ `fft` path | tone lands in correct bin | `tests/test_capture.py::test_synthetic_tone_lands_in_right_bin` |
| `fft`/`ifft` fast path | N/A — numpy library (allowed *after* from-scratch verified) | — | wraps `numpy.fft` | — |

**Acceptance (Stage 1):** a live waterfall tunable across the band.
**Status:** `apps/waterfall.py` implemented (numpy.fft fast path, as agreed —
the from-scratch DFT is too slow for real time but is kept and verified above).
Runs against hardware *or* a `--synthetic` source. Live on-air tuning is
_pending real hardware_; the synthetic source drives the display for
development.

## Stage 2 — Analog demodulation

All demodulators are hand-rolled in `sdrkit/analog.py`; the modulators in
`sdrkit/mod.py` provide the round-trip reference (modulation/demodulation are an
exact inverse pair without noise). Filters and de-emphasis are pinned against
explicit references.

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `analytic_signal` (Hilbert via FFT) | yes | `scipy.signal.hilbert` | matches to < 1e-9 (N up to 257, even & odd) | `test_demod.py::test_analytic_signal_matches_scipy_hilbert` |
| `lowpass_taps` (windowed-sinc FIR) | yes | unity DC gain + stopband attenuation | DC gain == 1 to 1e-12; >20× stopband rejection | `::test_lowpass_has_unity_dc_gain`, `::test_lowpass_attenuates_above_cutoff` |
| `fir_filter` | convolution (numpy.convolve) | hand-written 'same' convolution | matches to < 1e-12 | `::test_fir_filter_matches_manual_convolution` |
| `decimate` / `decimate_multistage` | yes | anti-alias property + rate/length | low tone preserved, 20 kHz alias < 5% | `::test_decimate_preserves_low_tone_rejects_high` |
| `fm_discriminator` | yes | `diff(unwrap(angle(x)))` | matches to < 1e-9 | `::test_fm_discriminator_matches_unwrapped_phase_diff` |
| `fm_demod` (full chain) | yes | round-trip vs `mod.fm_modulate` | recovers message to 1e-4; audio tone within 50 Hz | `::test_fm_roundtrip_recovers_message`, `::test_fm_demod_full_chain_recovers_audio_tone` |
| `am_demod` (envelope) | yes | round-trip vs `mod.am_modulate` | correlation with message > 0.99 | `::test_am_roundtrip_recovers_message` |
| `ssb_demod` (product detector) | yes | round-trip vs `mod.ssb_modulate` (USB & LSB, w/ carrier offset) | recovered tone within 30 Hz | `::test_ssb_roundtrip_recovers_tone`, `::test_ssb_with_carrier_offset` |
| `deemphasis` (one-pole IIR) | yes | `scipy.signal.lfilter` (equiv. coeffs) | matches to < 1e-9 | `::test_deemphasis_matches_scipy_lfilter` |

**Acceptance (Stage 2):** listen to broadcast FM in real time.
**Status:** `apps/fm_radio.py` implemented (live / file-replay / synthetic, with
WAV output for verification). The synthetic WBFM path demodulates a 1 kHz + 3 kHz
tone pair and the recovered audio's dominant bins land exactly on 1000/3000 Hz.
Real-time on-air listening is _pending real hardware_ (this container has no
dongle and no audio device).
*Stretch (NOAA APT decode):* not started.

## Stage 3 — Digital demodulation + first real decode

Digital receiver building blocks in `sdrkit/digital.py`, verified by round-trip
(modulate known bits with `mod.py`, impair, recover, check SER -> 0). The ADS-B
decoder in `apps/adsb.py` is pinned against published Mode S reference messages.

### Digital DSP core

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `rrc_taps` (root-raised-cosine) | yes | symmetry, unit energy, ISI-free cascade | RRC*RRC < 0.02 at nonzero symbol instants; unit peak | `test_digital.py::test_rrc_*` |
| `matched_filter` + pulse shaping | yes | exact round-trip (no impairment) | BER == 0 for BPSK & QPSK | `::test_matched_filter_roundtrip_exact` |
| `costas_loop` (carrier recovery) | yes | round-trip with CFO + AWGN | SER < 0.01 (BPSK @20 dB, QPSK @25 dB) | `::test_costas_*` |
| `gardner_recovery` (timing) | yes | round-trip with fractional delay | SER < 0.02 (BPSK @25 dB) | `::test_gardner_*` |
| `mueller_muller_recovery` (timing) | yes | round-trip with fractional delay | SER < 0.02 (QPSK @30 dB) | `::test_mueller_muller_*` |
| `slice_bpsk` / `slice_qpsk` | yes | bit round-trip through the mapper | exact | `::test_slice_*` |

### ADS-B decoder

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `crc24` (Mode S CRC) | yes | 4 published DF17 frames | remainder == 0 on all; nonzero on 1-bit corruption | `test_adsb.py::test_crc_*` |
| `icao_address` | yes | known ICAOs | 4840D6 / 40621D / 485020 exact | `::test_downlink_format_and_icao` |
| `decode_callsign` | yes | known ident msg | "KLM1023" exact | `::test_identification_callsign` |
| `decode_altitude` | yes | known position msg | 38000 ft exact | `::test_airborne_altitude` |
| `cpr_global_position` | yes | published even/odd pair | (52.2572, 3.91937) to 1e-3 | `::test_cpr_global_position` |
| `decode_velocity` | yes | published velocity msg | 159 kt / 182.88° / -832 fpm | `::test_velocity_decode` |
| PPM signal path (preamble detect, demod) | yes | synthesize -> receive round-trip | recovers exact hex; rejects noise | `::test_demod_*`, `::test_process_iq_*` |

**Acceptance (Stage 3):** decode live aircraft and cross-check tail numbers /
positions against FlightRadar24.
**Status:** decoder complete and verified against published ground-truth
messages (CRC, ICAO, callsign, altitude, CPR position, velocity) and a
synthesize->decode DSP loop. Live on-air decoding + FlightRadar24 cross-check is
_pending real hardware_ (this container has no 1090 MHz front end).
*Stretch (POCSAG/AIS):* not started.

## Stage 4 — Constellation & eye-diagram visualizer

The interactive artifact (`apps/constellation_viz/`) reimplements the DSP in
JavaScript so it runs live in a browser. To keep the one rule, the JS port is
pinned against the verified numpy code: `gen_reference.py` exports golden vectors
from `sdrkit`, and both `verify.mjs` (node) and a pytest check assert the JS
reproduces them. The page shows a live "✓ matches numpy" badge from the same
self-check.

| Component | From scratch? | Reference | Agreement | Test |
|---|---|---|---|---|
| `mod.bits_to_qam16` | yes (numpy) | unit avg power, Gray code, distinct points | power == 1; neighbors differ 1 bit; 16 points | `test_mod.py::test_qam16_*` |
| `digital.slice_qam16` | yes (numpy) | bit round-trip through the mapper | exact over 4000 random bits | `::test_qam16_roundtrip_through_slicer` |
| `metrics.evm` | yes (numpy) | closed-form value + monotonic in noise | 10% on a known error; grows as SNR drops | `::test_evm_*` |
| `dsp.js` constellation maps (BPSK/QPSK/16-QAM) | JS port | numpy `mod.*` via golden.json | max error < 1e-9 | `test_constellation_viz.py::test_js_dsp_matches_numpy_via_node` |
| `dsp.js` `rrcTaps` | JS port | numpy `rrc_taps` via golden.json | max error < 1e-9 | `verify.mjs` + node test |
| `dsp.js` `pulseShape` | JS port | numpy `pulse_shape` via golden.json | max error < 1e-9 | `verify.mjs` + node test |
| `golden.json` | exported from numpy | live rebuild from `sdrkit` | bit-identical (no drift) | `::test_golden_json_matches_numpy` |

**Acceptance (Stage 4):** interactive constellation + eye diagram with SNR and
timing-error sliders; clusters smear and the eye closes as you drag them.
**Status:** complete. Static web app served by `sdr-constellation`; sliders for
modulation, SNR, timing error, roll-off, and oversampling; live EVM/SER
readouts. The browser DSP is verified against numpy (badge + node test). AWGN and
the timing offset are visual-only (not part of the golden cross-check).

## Stage 5 — Neural modulation classifier (capstone)

A PyTorch CNN (`ml/model.py`) classifies modulation from raw IQ. The training
data closes the loop: it is synthesized by the *verified* `sdrkit.mod`
modulators (`ml/datasets.py`), so the whole data pipeline is hand-rolled and
already pinned. `ml/eval.py` produces the confusion matrix and accuracy-vs-SNR
curve. torch lives in the optional `[ml]` extra (lazy-imported), so tests skip
cleanly where it's absent.

| Component | From scratch? | Reference / check | Result | Test |
|---|---|---|---|---|
| `make_frame` / `SyntheticModulationDataset` | yes (wraps verified mod.py) | frame shape + unit-power normalization | (2,128) frames, power ≈ 1 | `test_ml.py::test_make_frame_*`, `::test_dataset_*` |
| `ModulationCNN` | yes (PyTorch) | forward shape; overfits a fixed batch | (B,6) logits; loss halves in 60 steps | `::test_model_*` |
| Closed loop (train on our own signals) | yes | accuracy >> chance on held-out synth | val_acc > 0.75 on 3 easy classes (high SNR) | `::test_closed_loop_learns_easy_classes` |
| `_confusion_matrix`, `accuracy_vs_snr` | yes (numpy) | hand-checked counts | exact | `::test_confusion_matrix_counts`, `::test_accuracy_vs_snr_*` |

**Acceptance (Stage 5):** sensible accuracy curve vs SNR, plus correct
classification of a few captured signals.
**Status:** pipeline complete and verified end to end on CPU. A 12-epoch
synthetic run (6 classes: BPSK/QPSK/QAM16/AM-DSB/AM-SSB/WBFM, SNR -6..18 dB)
reached **~90% overall**, with the textbook accuracy-vs-SNR curve (~57% at
-6 dB → ~100% by +14 dB) and a clean confusion matrix whose only notable error
is QAM16↔QPSK (the densest constellation, hardest at low SNR). RadioML
training/eval and classification of self-captured signals are _pending_ the
Legion GPU box + a dongle (loader implemented; not run here).

## Stage 6 — Compression-based baseline (research thread)

Normalized Compression Distance lives in `sdrkit/metrics.py` (stdlib compressors
only, no heavy deps); `ml/ncd_baseline.py` builds a torch-free NCD k-NN
classifier and races it against the Stage 5 CNN on the same synthetic data.

| Component | From scratch? | Reference / check | Result | Test |
|---|---|---|---|---|
| `compressed_size`, `ncd` | yes (zlib/bz2/lzma) | defining properties | identity < 0.2, unrelated ~1, ~symmetric | `test_ncd.py::test_ncd_*`, `::test_compressed_size_*` |
| `frame_to_bytes` (int8 quantize) | yes | byte length | 2N bytes (I/Q int8) | `::test_frame_to_bytes_length` |
| `NCDClassifier` (k-NN) | yes | beats chance on distinct classes | 100% on 3 easy classes @ high SNR | `::test_ncd_classifier_beats_chance_on_easy_classes` |

**The open question — how far does "compression as similarity" get on RF vs. a
learned model?** Measured head-to-head on 6 classes, SNR -6..18 dB:

| Classifier | Overall accuracy |
|---|---|
| NCD k-NN (zlib, k=3) | **~0.36** |
| CNN (Stage 5) | **~0.88** |

NCD lands well above chance (1/6 ≈ 0.17) and its accuracy trends upward with
SNR, so the compressor genuinely picks up modulation structure (especially
digital-vs-analog compressibility) -- but the learned model wins decisively, and
NCD is noisy on the short 128-sample frames (only ~256 bytes for the compressor
to work with). Reproduce the race figure with `python -m ml.ncd_baseline
--cnn-checkpoint runs/synth.pt` (the checkpoint written by the Stage 5 README
flow).
**Status:** complete and verified.

## Stage 7 — HF exploration (scaffold)

`apps/hf_listen.py` is the plumbing that points the verified DSP at HF through
the Ham It Up upconverter. The DSP is reused, not reimplemented (Stage 1
waterfall, Stage 2 AM/SSB), so this stage's own checks are the upconverter
tuning math and AM/SSB recovery routed through the HF path.

| Component | From scratch? | Reference / check | Result | Test |
|---|---|---|---|---|
| `dongle_center_freq` / `hf_tune_plan` (upconverter offset) | yes | +125 MHz IF math | exact (14.0956 → 139.0956 MHz; passthrough unchanged) | `test_hf.py::test_upconvert_offset`, `::test_passthrough_no_offset`, `::test_tune_plan_fields` |
| `demodulate` (AM/SSB router) | reuses verified `sdrkit.analog` | synthesize → recover tone | AM & SSB (USB/LSB) recover the tone within 40 Hz | `::test_hf_am_recovers_tone`, `::test_hf_ssb_recovers_tone` |
| `wspr_dial` / `WSPR_DIAL_FREQS_HZ` | yes | known dial frequencies | 20m=14.0956, 40m=7.0386 MHz | `::test_wspr_dial_frequencies` |
| `decode_wspr` | **intentionally not implemented** | refuses rather than faking | raises `NotImplementedError` | `::test_wspr_decode_is_pending_not_faked` |

**Acceptance (Stage 7):** decode a WSPR transmission and confirm it against
wsprnet.org, or cleanly resolve a shortwave broadcast.
**Status — pending real hardware (alongside the other on-air items below):**
- live WSPR decode confirmed against wsprnet.org — the 4-FSK demod + sync + FEC
  decoder is deliberately left as the hardware-verified step (not faked);
- clean on-air shortwave broadcast (AM) / amateur SSB resolution.
The scaffold (upconverter tuning, band survey via the waterfall, AM/SSB listen,
WSPR dial plan) is implemented and verified on synthetic/file input.

---

## Pending hardware (the on-air verification items)

These are wired and tested on synthetic/file input; each needs the NESDR dongle
(and, for Stage 7, the upconverter + an HF antenna) to complete its on-air
acceptance:

- **Stage 0/1:** capture a real local FM station; live-tune the waterfall on-air.
- **Stage 2:** listen to broadcast FM in real time (live audio device); NOAA APT
  stretch.
- **Stage 3:** decode live aircraft and cross-check tail numbers/positions
  against FlightRadar24.
- **Stage 5:** RadioML training on the GPU box; classify a few signals captured
  with the dongle.
- **Stage 7:** WSPR decode confirmed against wsprnet.org; clean shortwave/SSB
  resolution (and the WSPR decoder itself).

---

## Notes on the fast-path rule

Per the working agreement, when a from-scratch routine is too slow for real
time we keep it (and its test) and add a clearly-labeled fast path beside it:

- `sdrkit.transforms.dft` / `dft_naive` — the lesson, O(N²), verified.
- `sdrkit.transforms.fft` / `ifft` — `numpy.fft` wrappers, used by
  `apps/waterfall.py`. Allowed *only because* the from-scratch version exists
  and is pinned to it.

## How to reproduce the numbers

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -q            # the [HONESTY] line prints the live DFT-vs-FFT error
```
