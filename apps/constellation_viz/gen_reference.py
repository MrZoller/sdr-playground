"""Generate golden.json: reference DSP vectors from the *verified* numpy code.

The web visualizer reimplements the DSP in JavaScript (dsp.js) so it can run
live in the browser. To keep the project's one rule -- verify against a trusted
reference -- this script exports the deterministic outputs of the numpy
implementation in sdrkit, and verify.mjs (plus tests/test_constellation_viz.py)
asserts the JS port reproduces them to floating-point tolerance. Regenerate with:

    python apps/constellation_viz/gen_reference.py
"""

from __future__ import annotations

import json
import os

import numpy as np

from sdrkit import digital, mod

HERE = os.path.dirname(os.path.abspath(__file__))

# Fixed parameters the JS side must match exactly.
BETA = 0.35
SPS = 8
SPAN = 8


def _complex_list(x: np.ndarray) -> dict:
    x = np.asarray(x)
    return {"re": x.real.astype(float).tolist(), "im": x.imag.astype(float).tolist()}


def build_reference() -> dict:
    # A fixed bit pattern, enough for each scheme (lcm of 1,2,4 = 4 bits/sym).
    bits = np.array(
        [int(c) for c in "0110100011010010110100101101001011010010"], dtype=np.uint8
    )

    ref = {
        "params": {"beta": BETA, "sps": SPS, "span": SPAN},
        "bits": bits.tolist(),
        "constellations": {
            "bpsk": _complex_list(mod.bits_to_bpsk(bits)),
            "qpsk": _complex_list(mod.bits_to_qpsk(bits)),
            "qam16": _complex_list(mod.bits_to_qam16(bits)),
        },
        "rrc_taps": mod.rrc_taps(BETA, SPS, SPAN).astype(float).tolist(),
        # Pulse-shaped QPSK waveform (full-precision, before any float32 cast).
        "pulse_shaped_qpsk": _complex_list(
            mod.pulse_shape(mod.bits_to_qpsk(bits), SPS, mod.rrc_taps(BETA, SPS, SPAN))
        ),
        # Slicer round-trip witness: these symbols must slice back to `bits`.
        "qam16_slicer_bits": digital.slice_qam16(mod.bits_to_qam16(bits)).tolist(),
    }
    return ref


def main() -> int:
    ref = build_reference()
    out = os.path.join(HERE, "golden.json")
    with open(out, "w") as f:
        json.dump(ref, f, indent=2)
    print(f"wrote {out} "
          f"({len(ref['rrc_taps'])} rrc taps, "
          f"{len(ref['pulse_shaped_qpsk']['re'])} waveform samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
