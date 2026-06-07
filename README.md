# sdr-playground — "DSP: Zero to Hero"

A from-scratch software-defined-radio and digital-signal-processing learning
project. The goal is comprehension: take raw IQ samples off a cheap RTL-SDR
dongle and work all the way up to a neural-net modulation classifier, **building
every core DSP concept by hand in numpy** before reaching for a library.

> **The one rule:** implement it yourself first, then verify it against a
> trusted reference, every time. A hand-rolled DFT must match `numpy.fft` to
> floating-point tolerance; a hand-rolled ADS-B decoder must agree with
> ground-truth flight data. See [`HONESTY.md`](HONESTY.md) for the ledger.

Libraries are allowed only for what *isn't* the lesson: hardware I/O
(`pyrtlsdr`), audio out, plotting/GUI, and — once a from-scratch version is
written and verified — a clearly-labeled fast path for real-time performance.

## Status

- **Stage 0 — Raw IQ flowing** ✅ capture/replay (`.cf32`/`.npy`), quick-look
  plots. On-air FM acceptance pending hardware.
- **Stage 1 — DFT → spectrum → waterfall** ✅ from-scratch DFT verified against
  `numpy.fft` (max abs error ≈ 3.5e-11), windows, live pyqtgraph waterfall.
- **Stage 2 — Analog demodulation** ✅ hand-rolled FM discriminator, windowed-sinc
  FIRs, multistage decimation, de-emphasis, AM envelope + SSB product detector —
  each round-trip/reference verified. `sdr-fm` plays broadcast FM.
- **Stage 3 — Digital demod + first real decode** ✅ RRC matched filter, Costas
  carrier recovery, Gardner/Mueller–Müller timing recovery, and a from-scratch
  ADS-B decoder (`sdr-adsb`) verified against published Mode S messages (CRC,
  ICAO, callsign, altitude, CPR position, velocity).
- **Stage 4 — Constellation & eye-diagram visualizer** ✅ interactive web app
  (`sdr-constellation`): BPSK/QPSK/16-QAM with SNR / timing-error / roll-off
  sliders, live EVM. The browser DSP is a port of the numpy code, pinned to it
  by golden vectors (node + pytest verified).
- **Stage 5 — Neural modulation classifier** ✅ PyTorch CNN (`ml/`) trained on
  IQ synthesized by the verified `sdrkit.mod` (closed loop) — ~90% over 6
  classes with the textbook accuracy-vs-SNR curve; RadioML loader included.
- **Stage 6 — Compression baseline** ✅ Normalized Compression Distance in
  `metrics.py` + a torch-free NCD k-NN classifier raced against the CNN
  (`python -m ml.ncd_baseline`): ~0.36 vs ~0.88 — compression captures real
  structure but the learned model wins.
- **Stage 7 — HF exploration** ◑ scaffold (`sdr-hf`): upconverter offset tuning
  + AM/SSB listening + WSPR dial plan, reusing the verified DSP and tested on
  synthetic/file. The on-air WSPR decode (vs wsprnet.org) and shortwave
  resolution are pending hardware — see [`HONESTY.md`](HONESTY.md).

## Install

Uses `pyproject.toml` with a `uv`/`pip` path. The core (`sdrkit`) stays lean —
only `numpy` + `pyrtlsdr`. Heavy GUI/ML deps live in optional extras.

```bash
# core only (lean)
uv venv && source .venv/bin/activate
uv pip install -e .

# everything except the ML capstone (scipy, GUI, audio, pytest, matplotlib)
uv pip install -e ".[dev]"

# capstone ML stack (on the GPU box)
uv pip install -e ".[ml]"
```

Extras: `ref` (scipy, verification only), `live` (pyqtgraph + PyQt6 +
sounddevice), `test` (pytest), `ml` (torch), `dev` (everything but torch).

## Hardware setup (NESDR SMArt HF Bundle — R820T2/RTL2832U)

The core ladder (Stages 0–5) is all VHF/UHF: **leave the Ham It Up upconverter
in passthrough and offset tuning off** — treat it as if it isn't there. Only
switch to upconvert mode (software offset −125 MHz) for the HF stretch in
Stage 7.

**macOS (capture/dev — Mac mini M4):**
```bash
brew install librtlsdr
rtl_test            # confirm the dongle enumerates before any Python
```

**Ubuntu (ML capstone box):**
```bash
sudo apt install rtl-sdr librtlsdr-dev
# Blacklist the DVB-T kernel driver so it doesn't grab the dongle:
echo 'blacklist dvb_usb_rtl28xxu' | sudo tee /etc/modprobe.d/blacklist-rtl.conf
sudo reboot         # (or unplug/replug the dongle)
rtl_test
```

Sample rate defaults to **2.048 MS/s** (2.56 tends to drop samples on USB 2.0).
The NESDR SMArt's 0.5 PPM TCXO means you can usually run with little/no PPM
correction — pass `--ppm` if you measure an offset.

> This repo's dev/CI container has **no dongle**. Every tool accepts a
> `--synthetic` path that fabricates IQ (a tone + AWGN) so the whole pipeline —
> capture I/O, DFT, plots, waterfall — is exercisable and tested without
> hardware.

## Quickstart

```bash
# Capture 2 s of broadcast FM to disk (.cf32 + self-describing .json sidecar)
sdr-capture --freq 100.3e6 --rate 2.048e6 --gain auto --seconds 2 captures/fm.cf32

# No dongle? Synthesize a tone instead:
sdr-capture --synthetic --seconds 1 captures/synthetic_tone.cf32

# Quick-look: I/Q vs time, complex-plane cloud, and spectrum
sdr-plot captures/fm.cf32                 # writes captures/fm.png
sdr-plot captures/fm.cf32 --show          # interactive window

# Live spectrum + waterfall (tune with --freq; --synthetic for no hardware)
# Installed console script, or `python -m apps.waterfall` from the source tree.
sdr-waterfall --freq 100.3e6 --rate 2.048e6
sdr-waterfall --synthetic

# Listen to broadcast FM (live), or replay/synthesize and save audio to WAV
sdr-fm --freq 100.3e6 --gain 40
sdr-fm --file captures/fm.cf32 --wav fm_audio.wav
sdr-fm --synthetic --seconds 2 --wav tone.wav --no-audio

# Decode ADS-B aircraft: live on 1090 MHz, from a capture, or a single hex msg
sdr-adsb --gain 40                                   # live, cross-check on FlightRadar24
sdr-adsb --file captures/adsb.cf32
sdr-adsb --decode-hex 8D4840D6202CC371C32CE0576098   # -> KLM1023

# HF via the Ham It Up upconverter (adds the +125 MHz IF automatically)
sdr-hf --freq 7.135e6 --mode ssb --sideband lsb      # 40m amateur SSB (live)
sdr-hf --mode wspr --band 20m                         # WSPR tuning plan
sdr-hf --synthetic --mode am --wav hf.wav --no-audio  # no hardware

# Interactive constellation & eye-diagram visualizer (opens in a browser)
sdr-constellation                                    # serves apps/constellation_viz/

# Train + evaluate the modulation classifier (needs the [ml] extra: torch)
python -m ml.train --epochs 30 --out runs/synth.pt   # closed loop on sdrkit.mod
python -m ml.eval --checkpoint runs/synth.pt --out-dir runs   # confusion + acc-vs-SNR

# Race the compression baseline (NCD k-NN) against the CNN (torch only for the CNN)
python -m ml.ncd_baseline --cnn-checkpoint runs/synth.pt --out-dir runs
```

## Verify the from-scratch DSP

```bash
pytest -q
# prints, e.g.:
#   [HONESTY] dft vs numpy.fft: max_abs_error=3.488e-11  rel_error=2.871e-13
```

## Layout

```
sdrkit/            from-scratch library (numpy-only, import-clean)
  capture.py       librtlsdr wrapper, .cf32/.npy IQ I/O, synthetic source
  transforms.py    naive + matrix DFT, IDFT, windows, PSD, analytic signal
  analog.py        FM/AM/SSB demod, windowed-sinc FIRs, decimation, de-emphasis
  digital.py       RRC matched filter, Costas + Gardner/M&M recovery, slicers
  mod.py           signal synthesis (FM/AM/SSB + BPSK/QPSK pulse shaping)
  metrics.py       SNR, BER/SER + verification helpers (EVM/NCD land later)
  plot_capture.py  the sdr-plot quick-look tool
apps/              GUI/hardware apps (heavier deps live here, not in sdrkit)
  waterfall.py     live pyqtgraph spectrum + waterfall
  fm_radio.py      demodulate + play broadcast FM (sdr-fm)
  adsb.py          decode ADS-B aircraft at 1090 MHz (sdr-adsb)
  hf_listen.py     HF via the upconverter: AM/SSB/WSPR plan (sdr-hf)
  constellation_viz/  interactive web app: constellation + eye (sdr-constellation)
ml/                Stage 5 capstone (PyTorch)
  datasets.py      synthetic IQ from sdrkit.mod + RadioML loader
  model.py         the modulation-classifier CNN
  train.py         training loop (synthetic or RadioML)
  eval.py          confusion matrix + accuracy-vs-SNR
  ncd_baseline.py  compression (NCD) k-NN classifier + race vs the CNN
tests/             reference-pinned tests (DFT == FFT, demod round-trips, …)
captures/          gitignored raw IQ
```

See [`PROMPT.md`](PROMPT.md) for the full milestone ladder and project rules,
and [`HONESTY.md`](HONESTY.md) for the from-scratch / verified-against ledger.
