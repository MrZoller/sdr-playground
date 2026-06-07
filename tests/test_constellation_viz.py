"""Keep the Stage 4 web artifact honest.

Two checks:
  1. golden.json is in sync with the current numpy code (so the reference the
     browser pins itself to can't silently drift from sdrkit).
  2. The JavaScript DSP port actually matches that reference -- run via node, if
     available, by executing verify.mjs.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess

import numpy as np
import pytest

from apps.constellation_viz import gen_reference

HERE = os.path.dirname(os.path.abspath(gen_reference.__file__))
GOLDEN = os.path.join(HERE, "golden.json")


def test_golden_json_matches_numpy():
    """The committed golden.json equals a fresh build from sdrkit (no drift)."""
    with open(GOLDEN) as f:
        committed = json.load(f)
    fresh = gen_reference.build_reference()

    assert committed["params"] == fresh["params"]
    assert committed["bits"] == fresh["bits"]
    assert committed["qam16_slicer_bits"] == fresh["qam16_slicer_bits"]
    assert np.allclose(committed["rrc_taps"], fresh["rrc_taps"], atol=1e-12)
    for scheme in ("bpsk", "qpsk", "qam16"):
        for part in ("re", "im"):
            assert np.allclose(committed["constellations"][scheme][part],
                               fresh["constellations"][scheme][part], atol=1e-12)
    for part in ("re", "im"):
        assert np.allclose(committed["pulse_shaped_qpsk"][part],
                           fresh["pulse_shaped_qpsk"][part], atol=1e-12)


def test_qam16_slicer_witness_round_trips():
    """The slicer witness in golden.json really inverts the mapping."""
    with open(GOLDEN) as f:
        committed = json.load(f)
    assert committed["qam16_slicer_bits"] == committed["bits"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_dsp_matches_numpy_via_node():
    """Run the JS verifier; it pins dsp.js against golden.json to 1e-9."""
    result = subprocess.run(
        ["node", os.path.join(HERE, "verify.mjs")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
