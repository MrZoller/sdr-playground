# SDR Playground — "DSP: Zero to Hero"

A from-scratch software-defined-radio and digital-signal-processing learning
project.

## North star

Build a Python project that takes me from raw IQ samples off a cheap USB dongle
all the way to a neural-net modulation classifier — implementing every core DSP
concept from scratch so I actually understand it, the same way `neural-viz`
rebuilt neural nets with no ML libraries.

This is a personal learning sandbox. There is no deadline. The point is
comprehension, correctness, and a couple of genuinely good interactive artifacts
at the end — not a polished product.

## The one rule: refuse the black boxes (on the learning path)

GNU Radio, SDR++, and SDRangel already exist and are excellent. I am
deliberately not using them for the concepts I'm trying to learn. The
discipline:

* **Implement it yourself first.** DFT, windowing, FM/AM/SSB demodulation,
  symbol timing recovery, carrier recovery, pulse shaping, the classifier's
  data pipeline — all hand-rolled in numpy.
* **Then verify against a reference, every time.** A hand-rolled DFT must match
  `numpy.fft` to floating-point tolerance. A hand-rolled ADS-B decoder must
  agree with FlightRadar24 / `dump1090` ground truth. No exceptions, no faked
  decodes.
* **Libraries are allowed only for what isn't the lesson:** hardware I/O
  (`librtlsdr`/`pyrtlsdr`), audio output, plotting/GUI, and — once a
  from-scratch version is written and verified — swapping in the fast library
  version for real-time performance.

A short `HONESTY.md` tracks, per module: what was implemented from scratch, what
reference it was verified against, and the measured agreement.

## Hardware & environment

* **SDR:** NooElec NESDR SMArt HF Bundle (R820T2/RTL2832U, receive-only). Pairs
  the SMArt v5 dongle with a Ham It Up v1.3 upconverter, a 9:1 balun, and
  adapters.
  * Native tuning ~25 MHz–1.75 GHz; the upconverter extends down to ~100 kHz for HF.
  * 0.5 PPM TCXO for tight frequency stability + aluminum enclosure/heatsink for
    low thermal drift — helps carrier recovery / Costas loop in Stage 3.
  * 8-bit ADC, ~2.4 MS/s usable bandwidth (USB 2.0 bound). No transmit.
  * Upconverter: passthrough for the whole core ladder (Stages 0–5, VHF/UHF).
    Only switch to upconvert mode (software offset −125 MHz) for HF in Stage 7.
* **Capture/dev machine:** Mac mini M4 for everything except the ML capstone.
* **ML capstone machine:** Lenovo Legion / Ubuntu (NVIDIA GPU) for training.
* **Sample-rate default:** 2.048 MS/s (2.56 tends to drop samples on USB 2.0).

System prerequisites:

* macOS: `brew install librtlsdr`
* Ubuntu: install `rtl-sdr` / `librtlsdr-dev`, and blacklist the DVB-T kernel
  module (`dvb_usb_rtl28xxu`) via `/etc/modprobe.d/blacklist-rtl.conf`.
* Verify the dongle with `rtl_test` before any Python runs. Confirm the
  upconverter is in passthrough for VHF/UHF testing.

## Python dependencies

* Core: `numpy`, `pyrtlsdr`
* DSP reference/verification only: `scipy`
* Live tooling: `pyqtgraph` + `PyQt6` (real-time waterfall), `sounddevice`
* Tests: `pytest`
* Capstone: `torch` (+ CUDA on the Legion box)
* `pyproject.toml` with a `uv`/`pip` install path; keep capstone deps in an
  optional `[ml]` extra so the Mac mini install stays lean.

## The milestone ladder

Each stage ships a working, verified deliverable before moving on.

* **Stage 0 — Raw IQ flowing.** Wrap `librtlsdr` in `capture.py`. Capture IQ to
  disk, replay from disk. Plot raw I/Q vs. time + complex-plane cloud.
  *Acceptance:* capture a known strong local FM station and show clear energy at
  its offset.
* **Stage 1 — DFT → spectrum → live waterfall.** Naive DFT in `transforms.py`,
  verified bit-for-bit (to tolerance) against `numpy.fft`. Hann/Hamming windows.
  Then `numpy.fft` drives a real-time `pyqtgraph` waterfall. *Acceptance:* live
  waterfall tunable across the band.
* **Stage 2 — Analog demodulation.** FM polar discriminator
  (`angle(x[n]*conj(x[n-1]))`), decimation, audio via `sounddevice`. Then AM
  (envelope) and SSB. *Acceptance:* listen to broadcast FM in real time.
  *Stretch:* decode a NOAA APT image.
* **Stage 3 — Digital demod + first real decode.** Matched filtering, symbol
  timing recovery (Gardner/Mueller–Müller), carrier recovery (Costas loop).
  First target: ADS-B at 1090 MHz (PPM, CRC-24). *Acceptance:* decode live
  aircraft, cross-check against FlightRadar24. *Stretch:* POCSAG or AIS.
* **Stage 4 — Constellation & eye-diagram visualizer (the artifact).** In
  `mod.py`, synthesize BPSK/QPSK/16-QAM with RRC pulse shaping + injectable
  AWGN. Interactive viz with SNR / timing-error sliders.
* **Stage 5 — Neural modulation classifier (capstone, Legion GPU).** PyTorch CNN
  classifying modulation from raw IQ. Train on DeepSig RadioML + signals from my
  own `mod.py`. Confusion matrix across SNR.
* **Stage 6 — Compression-based baseline (stretch).** Normalized Compression
  Distance in `metrics.py`; nearest-neighbor classifier over IQ. Race it against
  the CNN.
* **Stage 7 — HF exploration (optional).** Use the Ham It Up in upconvert mode
  (offset −125 MHz), longwire/dipole through the 9:1 balun. Targets: WSPR (self-
  verifying against wsprnet.org), shortwave AM, amateur SSB/CW.

## Working agreements

* Small, verifiable commits — one milestone per PR-sized chunk.
* Every from-scratch DSP routine gets a test pinning it to a trusted reference;
  update `HONESTY.md` when you do.
* Keep `sdrkit/` import-clean and dependency-light; heavy/GUI/ML deps live in
  `apps/` and `ml/`.
* Prefer clarity over cleverness in the DSP core — comment the *why* (the math).
* When a from-scratch version is too slow for real time, keep it (and its test)
  and add a clearly-labeled fast path beside it.
