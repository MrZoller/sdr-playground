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
