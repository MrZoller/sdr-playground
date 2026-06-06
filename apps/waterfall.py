"""Real-time spectrum + waterfall display (Stage 1 deliverable).

Uses pyqtgraph/PyQt6 for the GUI and numpy.fft for the transform -- the
from-scratch DFT is far too slow for a live display, so per the working
agreement we keep it (verified) in sdrkit.transforms and use the fast path here.

Run against hardware::

    python -m apps.waterfall --freq 100.3e6 --rate 2.048e6 --gain auto

Run with no dongle (synthetic tone sweeping across the band)::

    python -m apps.waterfall --synthetic

Controls: the freq spinbox retunes the dongle live; the band shown spans
fc +/- rate/2 (complex baseband, so the full sample rate is usable bandwidth).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# sdrkit stays dependency-light; the GUI imports live here in the app layer.
from sdrkit import transforms
from sdrkit.capture import RtlSdrSource, synthetic_iq


class _SyntheticSource:
    """Drop-in stand-in for RtlSdrSource that fabricates IQ (no hardware).

    Produces a tone that slowly drifts in offset so the waterfall visibly
    scrolls -- handy for developing the display itself.
    """

    def __init__(self, center_freq, sample_rate, **_):
        self.center_freq = float(center_freq)
        self.sample_rate = float(sample_rate)
        self._phase = 0.0

    def open(self):
        return self

    def read(self, n):
        # Drift the tone offset between -300 kHz and +300 kHz over time.
        self._phase += 0.02
        offset = 300e3 * np.sin(self._phase)
        return synthetic_iq(n, sample_rate=self.sample_rate, tones_hz=(offset,), snr_db=25.0)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="waterfall",
        description="Live spectrum + waterfall display over an RTL-SDR.",
    )
    parser.add_argument("--freq", type=float, default=100.3e6, help="center freq (Hz)")
    parser.add_argument("--rate", type=float, default=2.048e6, help="sample rate (S/s)")
    parser.add_argument("--gain", default="auto", help="gain (dB) or 'auto'")
    parser.add_argument("--ppm", type=int, default=None, help="freq correction PPM")
    parser.add_argument("--nfft", type=int, default=2048, help="FFT size / spectrum width")
    parser.add_argument("--window", default="hann", help="window function")
    parser.add_argument("--history", type=int, default=300, help="waterfall rows kept")
    parser.add_argument("--synthetic", action="store_true",
                        help="no hardware: drive the display with a synthetic tone")
    args = parser.parse_args(argv)

    try:
        import pyqtgraph as pg
        from pyqtgraph.Qt import QtCore, QtWidgets
    except ImportError:
        print("error: pyqtgraph + PyQt6 are required for the waterfall "
              "(pip install '.[live]').", file=sys.stderr)
        return 1

    gain: float | str = args.gain
    if isinstance(gain, str) and gain != "auto":
        gain = float(gain)

    SourceCls = _SyntheticSource if args.synthetic else RtlSdrSource
    src = SourceCls(center_freq=args.freq, sample_rate=args.rate, gain=gain,
                    freq_correction_ppm=args.ppm)
    try:
        src.open()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: pass --synthetic to run the display without a dongle.",
              file=sys.stderr)
        return 1

    nfft = args.nfft
    win = transforms.window(args.window, nfft)
    win_power = np.sum(win**2)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    pg.setConfigOptions(antialias=False)

    widget = pg.GraphicsLayoutWidget(title="sdrkit waterfall")
    widget.resize(1000, 700)

    # --- live spectrum (top) ---
    spec_plot = widget.addPlot(row=0, col=0, title="spectrum")
    spec_plot.setLabel("bottom", "frequency", units="Hz")
    spec_plot.setLabel("left", "power", units="dB")
    spec_curve = spec_plot.plot(pen=pg.mkPen("y", width=1))

    # --- waterfall (bottom) ---
    wf_plot = widget.addPlot(row=1, col=0, title="waterfall (time scrolls down)")
    wf_plot.setLabel("bottom", "frequency", units="Hz")
    wf_plot.setLabel("left", "time")
    wf_img = pg.ImageItem()
    wf_plot.addItem(wf_img)
    wf_data = np.full((args.history, nfft), -120.0, dtype=np.float32)

    # Frequency axis: absolute Hz across fc +/- rate/2.
    base_freqs = transforms.fftshift_freqs(nfft, args.rate)

    def _set_axes():
        f0 = src.center_freq - args.rate / 2
        f1 = src.center_freq + args.rate / 2
        spec_plot.setXRange(f0, f1, padding=0)
        wf_img.setRect(QtCore.QRectF(f0, 0, args.rate, args.history))

    _set_axes()
    widget.show()

    def update():
        try:
            iq = src.read(nfft)
        except Exception as exc:  # pragma: no cover - hardware hiccup
            print(f"read error: {exc}", file=sys.stderr)
            return
        if iq.size < nfft:
            return
        block = iq[:nfft] * win
        X = transforms.fft(block)
        power = (np.abs(X) ** 2) / (win_power * args.rate)
        pdb = 10.0 * np.log10(np.fft.fftshift(power) + 1e-20)

        freqs_abs = src.center_freq + base_freqs
        spec_curve.setData(freqs_abs, pdb)

        # Scroll the waterfall: newest row on top.
        nonlocal wf_data
        wf_data = np.roll(wf_data, 1, axis=0)
        wf_data[0, :] = pdb
        wf_img.setImage(wf_data.T, autoLevels=False, levels=(-120, -20))

    timer = QtCore.QTimer()
    timer.timeout.connect(update)
    timer.start(30)  # ~33 Hz refresh

    try:
        app.exec()
    finally:
        src.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
