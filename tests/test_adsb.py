"""Pin the from-scratch ADS-B decoder against published Mode S reference
messages with known decodes (Sun, "The 1090 MHz Riddle" / pyModeS docs), and
check the DSP path end-to-end by synthesizing a frame and decoding it back.

Every real message below has a valid Mode S CRC -- ``test_crc_zero_on_real_messages``
independently confirms the from-scratch CRC-24 is correct, since a wrong CRC
would not divide these evenly.
"""

from __future__ import annotations

import numpy as np
import pytest

from apps import adsb

# Canonical reference messages and their published decodes.
IDENT = "8D4840D6202CC371C32CE0576098"          # KLM1023, ICAO 4840D6
POS_EVEN = "8D40621D58C382D690C8AC2863A7"        # ICAO 40621D, even frame
POS_ODD = "8D40621D58C386435CC412692AD6"         # ICAO 40621D, odd frame
VELOCITY = "8D485020994409940838175B284F"        # ICAO 485020


@pytest.mark.parametrize("hexmsg", [IDENT, POS_EVEN, POS_ODD, VELOCITY])
def test_crc_zero_on_real_messages(hexmsg):
    """Real DF17 frames must divide evenly -> CRC remainder 0."""
    assert adsb.crc24(adsb.hex_to_bits(hexmsg)) == 0


def test_crc_detects_corruption():
    bits = adsb.hex_to_bits(IDENT)
    bits[40] ^= 1  # flip one data bit
    assert adsb.crc24(bits) != 0


def test_hex_bits_roundtrip():
    assert adsb.bits_to_hex(adsb.hex_to_bits(IDENT)) == IDENT


def test_downlink_format_and_icao():
    assert adsb.downlink_format(adsb.hex_to_bits(IDENT)) == 17
    assert adsb.icao_address(adsb.hex_to_bits(IDENT)) == "4840D6"
    assert adsb.icao_address(adsb.hex_to_bits(POS_EVEN)) == "40621D"
    assert adsb.icao_address(adsb.hex_to_bits(VELOCITY)) == "485020"


def test_identification_callsign():
    msg = adsb.decode(IDENT)
    assert msg.type_code == 4
    assert msg.callsign == "KLM1023"


def test_airborne_altitude():
    msg = adsb.decode(POS_EVEN)
    assert 9 <= msg.type_code <= 18
    assert msg.altitude_ft == 38000


def test_cpr_global_position():
    """Even/odd pair decodes to the published location near the Netherlands."""
    lat, lon = adsb.cpr_global_position(
        adsb.hex_to_bits(POS_EVEN), adsb.hex_to_bits(POS_ODD), most_recent="even")
    assert lat == pytest.approx(52.2572, abs=1e-3)
    assert lon == pytest.approx(3.91937, abs=1e-3)


def test_velocity_decode():
    v = adsb.decode(VELOCITY).velocity
    assert v is not None
    assert v["speed_kt"] == pytest.approx(159, abs=1)
    assert v["heading_deg"] == pytest.approx(182.88, abs=0.5)
    assert v["vert_rate_fpm"] == pytest.approx(-832, abs=1)


def test_velocity_subtype2_uses_4kt_resolution():
    """Flipping subtype 1 -> 2 quadruples the reported speed (4-kt steps)."""
    bits = adsb.hex_to_bits(VELOCITY)
    v1 = adsb.decode_velocity(bits)
    bits2 = bits.copy()
    # ME subtype is bits 38-40 (me[5:8]); set it to 2 (0b010).
    bits2[37], bits2[38], bits2[39] = 0, 1, 0
    v2 = adsb.decode_velocity(bits2)
    assert v2["speed_kt"] == pytest.approx(4 * v1["speed_kt"], rel=1e-6)


def test_velocity_zero_vertical_rate_is_none():
    """All-zero vertical-rate field means 'not available', not a ±64 fpm climb."""
    bits = adsb.hex_to_bits(VELOCITY).copy()
    bits[36 + 32:46 + 32] = 0  # me[36:46] -> absolute bits 68:78
    v = adsb.decode_velocity(bits)
    assert v["vert_rate_fpm"] is None


# --------------------------------------------------------------------------- #
# DSP path: synthesize -> receive -> decode
# --------------------------------------------------------------------------- #

def test_demod_clean_frame_roundtrip():
    """PPM-modulate a known frame and recover its exact bits (no noise)."""
    iq = adsb.modulate_frame(IDENT)
    mag = np.abs(iq)
    offs = adsb.find_preambles(mag)
    assert len(offs) == 1
    bits = adsb.demod_bits(mag, offs[0])
    assert adsb.bits_to_hex(bits) == IDENT


def test_process_iq_end_to_end():
    """Full receiver on a synthetic burst recovers the decoded message."""
    iq = adsb.modulate_frame(POS_EVEN, noise_db=-20, seed=7)
    msgs = adsb.process_iq(iq)
    assert len(msgs) == 1
    assert msgs[0].icao == "40621D"
    assert msgs[0].altitude_ft == 38000


def test_process_iq_rejects_noise_only():
    """Pure noise should not produce a CRC-valid frame."""
    rng = np.random.default_rng(0)
    iq = (rng.standard_normal(8000) + 1j * rng.standard_normal(8000)).astype(np.complex64)
    assert adsb.process_iq(iq) == []


def test_process_iq_resamples_non_2mhz_capture():
    """A capture at a different rate decodes after internal resampling to 2 MS/s."""
    iq = adsb.modulate_frame(POS_EVEN, pad=20)
    # Simulate a 4 MS/s capture by holding each half-chip for two samples
    # (a realistic flat-top envelope, not interpolated ramps).
    cap = np.repeat(iq, 2).astype(np.complex64)
    fs = 2 * adsb.ADSB_RATE
    # Treated as native 2 MS/s the timing is wrong and nothing decodes...
    assert adsb.process_iq(cap) == []
    # ...but with the true rate it resamples to 2 MS/s and decodes.
    msgs = adsb.process_iq(cap, fs=fs)
    assert len(msgs) == 1 and msgs[0].icao == "40621D"


def _capture_at(hexmsg: str, fs: float, phase: float) -> np.ndarray:
    """Point-sample the continuous PPM envelope of ``hexmsg`` at rate ``fs``,
    offset by ``phase`` (fractions of an input sample) -- i.e. what a real
    dongle at that rate would hand us, with arbitrary chip alignment."""
    env = list(adsb.PREAMBLE)
    for b in adsb.hex_to_bits(hexmsg):
        env += [1, 0] if b else [0, 1]
    env = np.array([0.0] * 40 + env + [0.0] * 40)
    n = int(env.size * 0.5e-6 * fs)
    t = (np.arange(n) + phase) / fs
    idx = np.minimum((t / 0.5e-6).astype(int), env.size - 1)
    return env[idx].astype(np.complex64)


@pytest.mark.parametrize("phase", [0.0, 0.25, 0.5, 0.75])
def test_process_iq_decodes_2_048_msps_at_any_chip_phase(phase):
    """The repo's default capture rate, swept across sub-sample alignments.

    The 2.048 MS/s grid beats against the 0.5 us half-chips, so point-sampled
    resampling decoded essentially nothing; the fine-timing search must
    recover the frame at every alignment, exactly once."""
    cap = _capture_at(POS_EVEN, 2.048e6, phase)
    msgs = adsb.process_iq(cap, fs=2.048e6)
    assert [m.hex for m in msgs] == [POS_EVEN]


def test_preamble_mask_matches_scalar_score():
    """The vectorized candidate gate must agree with _preamble_score exactly
    (it pre-filters what the scalar check then confirms)."""
    rng = np.random.default_rng(1)
    win = rng.random(2000)
    lim = win.size - (adsb.PREAMBLE_LEN + adsb.LONG_FRAME_SAMPLES - 1)
    expect = [t for t in range(lim) if adsb._preamble_score(win, t)]
    assert list(adsb._preamble_mask(win, 1)) == expect


def test_gnss_height_tc20_is_plain_meters_not_q_bit():
    """TC 20-22 carry GNSS height: a plain 12-bit value in metres, no Q bit
    (ICAO Doc 9871) -- decoding it barometrically reports wildly wrong
    altitudes (this exact field read with a Q bit would claim 38000 ft)."""
    bits = adsb.hex_to_bits(POS_EVEN).copy()
    bits[32:37] = [1, 0, 1, 0, 0]  # type code 11 -> 20
    height_m = 3128
    bits[40:52] = [int(c) for c in format(height_m, "012b")]
    msg = adsb.decode(adsb.bits_to_hex(bits))
    assert msg.type_code == 20
    assert msg.altitude_ft == 10262  # 3128 m -> ft


def test_find_preambles_at_final_offset():
    """A burst that ends exactly on the last sample (no trailing pad) is still found."""
    iq = adsb.modulate_frame(IDENT, pad=0)
    mag = np.abs(iq)
    assert mag.size == adsb.PREAMBLE_LEN + adsb.LONG_FRAME_SAMPLES
    assert adsb.find_preambles(mag) == [0]


def test_decode_resampled_chunking_handles_boundary_frames():
    """The chunked search must decode a frame straddling a chunk boundary
    exactly once (the overlap re-sees it; position-dedup must drop the copy)."""
    fs = 2.048e6
    cap = np.concatenate([
        _capture_at(POS_EVEN, fs, 0.3),
        _capture_at(IDENT, fs, 0.6),
    ])
    full = [m.hex for m in adsb._decode_resampled(np.abs(cap), fs)]
    assert full == [POS_EVEN, IDENT]
    # Force tiny chunks so frames cross several chunk boundaries.
    chunked = [m.hex for m in adsb._decode_resampled(np.abs(cap), fs, chunk=300)]
    assert chunked == [POS_EVEN, IDENT]
