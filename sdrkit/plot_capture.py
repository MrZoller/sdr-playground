"""Quick-look plots for a capture: I/Q vs. time and the complex-plane cloud.

Stage 0 deliverable #3. This is a learning/inspection tool, so it's allowed to
use matplotlib. It renders three panels:

  * I and Q vs. time -- the two real channels of complex baseband.
  * The IQ "cloud" in the complex plane -- a scatter of I vs. Q. For noise it's
    a fuzzy blob at the origin; for a strong off-center tone it's a ring.
  * The power spectrum (via sdrkit.transforms.psd) -- where the energy sits,
    in Hz relative to the capture's center frequency.

Usage::

    sdr-plot captures/fm.cf32                 # save to captures/fm.png
    sdr-plot captures/fm.cf32 --show          # interactive window
    sdr-plot captures/fm.cf32 --max-samples 200000
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from . import transforms
from .capture import load_cf32, load_npy


def _load(path: str):
    if path.endswith(".npy"):
        return load_npy(path)
    return load_cf32(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sdr-plot",
        description="Plot I/Q vs time, the complex-plane cloud, and the spectrum.",
    )
    parser.add_argument("capture", help="path to a .cf32 or .npy capture")
    parser.add_argument("--out", default=None, help="output image path (default: alongside capture)")
    parser.add_argument("--show", action="store_true", help="show an interactive window")
    parser.add_argument("--max-samples", type=int, default=100_000,
                        help="cap samples used for the time/cloud plots (default 100k)")
    parser.add_argument("--window", default="hann", help="window for the spectrum (default hann)")
    args = parser.parse_args(argv)

    try:
        import matplotlib
        if not args.show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("error: matplotlib is required for plotting "
              "(pip install matplotlib).", file=sys.stderr)
        return 1

    iq, meta = _load(args.capture)
    if iq.size == 0:
        print("error: capture is empty", file=sys.stderr)
        return 1

    fs = meta.sample_rate if meta else 2.048e6
    fc = meta.center_freq if meta else 0.0

    # Subsample for the time-domain / cloud plots so they stay responsive.
    n_plot = min(args.max_samples, iq.size)
    seg = iq[:n_plot]
    t = np.arange(n_plot) / fs

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Panel 1: I and Q vs time.
    axes[0].plot(t * 1e3, seg.real, label="I", lw=0.6)
    axes[0].plot(t * 1e3, seg.imag, label="Q", lw=0.6, alpha=0.8)
    axes[0].set_xlabel("time (ms)")
    axes[0].set_ylabel("amplitude")
    axes[0].set_title(f"I/Q vs time (first {n_plot} samples)")
    axes[0].legend(loc="upper right")

    # Panel 2: complex-plane cloud. Subsample further so the scatter isn't a blob.
    step = max(1, n_plot // 20_000)
    axes[1].scatter(seg.real[::step], seg.imag[::step], s=1, alpha=0.3)
    axes[1].set_aspect("equal", "box")
    axes[1].set_xlabel("I")
    axes[1].set_ylabel("Q")
    axes[1].set_title("complex-plane cloud")

    # Panel 3: spectrum (use whole capture for resolution, cap to a power-ish size).
    n_fft = min(iq.size, 1 << 16)
    freqs, pdb = transforms.psd(iq[:n_fft], fs, window_name=args.window)
    axes[2].plot((fc + freqs) / 1e6, pdb, lw=0.6)
    axes[2].set_xlabel("frequency (MHz)")
    axes[2].set_ylabel("power (dB)")
    axes[2].set_title(f"spectrum ({args.window} window)")

    title = f"{args.capture}"
    if meta:
        title += (f"   fc={fc/1e6:.4f} MHz  fs={fs/1e6:.3f} MS/s  gain={meta.gain}")
    fig.suptitle(title)
    fig.tight_layout()

    if args.show:
        plt.show()
    else:
        out = args.out
        if out is None:
            # splitext only splits the basename, so a dotted directory name
            # (data.v2/capture) can't hijack the output path.
            out = os.path.splitext(args.capture)[0] + ".png"
        fig.savefig(out, dpi=120)
        print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
