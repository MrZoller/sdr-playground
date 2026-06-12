"""ADS-B decoder (Stage 3's first real-world target).

Aircraft on 1090 MHz continuously broadcast Mode S Extended Squitter messages.
This decodes them from raw IQ, all from scratch: preamble detection, PPM bit
demodulation, the Mode S CRC-24, and the ADS-B message parsers (identification,
airborne position via CPR, velocity).

Signal facts:
  * 1 Mbit/s pulse-position modulation (PPM). Each data bit is 1 us, split into
    two 0.5 us halves: a 1 has the pulse in the first half, a 0 in the second.
  * An 8 us preamble of pulses at 0, 1.0, 3.5, 4.5 us precedes either a 56-bit
    (short) or 112-bit (extended squitter) frame.
  * Sampled at 2 MS/s, 1 us = 2 samples, so a bit is 2 samples and each half is
    one sample -- demodulating a bit is just "is the first sample louder than
    the second?".

Verification (the one rule): there is no library doing the work here, so the
pure-logic half is pinned against published Mode S reference messages with known
decodes (see tests/test_adsb.py) -- including that the CRC of every real frame
is zero -- and the DSP half is checked end-to-end by synthesizing a frame with
``modulate_frame`` and decoding it back. On hardware, live decodes are
cross-checked against FlightRadar24 / dump1090.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field

import numpy as np

# ADS-B sampled at 2 MS/s: 2 samples per bit, 16 samples of preamble.
ADSB_RATE = 2_000_000
SAMPLES_PER_BIT = 2
PREAMBLE_LEN = 16
LONG_FRAME_BITS = 112
LONG_FRAME_SAMPLES = LONG_FRAME_BITS * SAMPLES_PER_BIT

# Pulse pattern of the preamble at 2 MS/s (1 = pulse half-chip, 0 = quiet).
PREAMBLE = np.array([1, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0], dtype=float)

# Mode S CRC-24 generator polynomial (25 bits, x^24 + ... + 1).
_GENERATOR = "1111111111111010000001001"

# 6-bit character set for the ADS-B identification (callsign) message.
_CALLSIGN_CHARS = "#ABCDEFGHIJKLMNOPQRSTUVWXYZ#####_###############0123456789######"


# --------------------------------------------------------------------------- #
# Bit / hex helpers
# --------------------------------------------------------------------------- #

def hex_to_bits(hexstr: str) -> np.ndarray:
    """Convert a hex Mode S message to a 0/1 bit array (MSB first)."""
    hexstr = hexstr.strip().replace(" ", "")
    n = len(hexstr) * 4
    val = int(hexstr, 16)
    return np.array([(val >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_hex(bits: np.ndarray) -> str:
    """Convert a bit array back to an uppercase hex string."""
    bits = np.asarray(bits).astype(int)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return format(val, "0{}X".format(len(bits) // 4))


def _bits_to_int(bits: np.ndarray) -> int:
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


# --------------------------------------------------------------------------- #
# CRC-24
# --------------------------------------------------------------------------- #

def crc24(bits: np.ndarray) -> int:
    """Mode S 24-bit CRC remainder over a 56- or 112-bit message.

    Polynomial division over GF(2): for every leading 1 in the message (above
    the trailing 24 parity bits) we XOR in the generator. A frame is valid when
    the remainder is 0 -- for DF17/18 the transmitter computes parity with no
    address overlay, so a clean reception divides evenly.
    """
    msg = list(np.asarray(bits).astype(int))
    for i in range(len(msg) - 24):
        if msg[i]:
            for j, g in enumerate(_GENERATOR):
                msg[i + j] ^= int(g)
    return _bits_to_int(np.array(msg[-24:]))


def crc_ok(bits: np.ndarray) -> bool:
    return crc24(bits) == 0


# --------------------------------------------------------------------------- #
# Field decoders
# --------------------------------------------------------------------------- #

def downlink_format(bits: np.ndarray) -> int:
    """DF: the first 5 bits (17/18 are ADS-B extended squitter)."""
    return _bits_to_int(bits[0:5])


def icao_address(bits: np.ndarray) -> str:
    """24-bit ICAO aircraft address (bits 9-32), as 6 hex digits."""
    return format(_bits_to_int(bits[8:32]), "06X")


def type_code(bits: np.ndarray) -> int:
    """ADS-B type code: the first 5 bits of the 56-bit ME field (bits 33-37)."""
    return _bits_to_int(bits[32:37])


def decode_callsign(bits: np.ndarray) -> str:
    """Aircraft identification / callsign (type codes 1-4).

    The ME field carries 8 characters of 6 bits each (bits 41-88), indexing a
    fixed 64-entry character set. Trailing pad characters are stripped.
    """
    me = bits[32:88]
    chars = []
    for i in range(8):
        idx = _bits_to_int(me[8 + i * 6: 8 + i * 6 + 6])
        chars.append(_CALLSIGN_CHARS[idx])
    return "".join(chars).replace("#", "").strip("_ ").rstrip()


def decode_altitude(bits: np.ndarray) -> int | None:
    """Barometric altitude (ft) from an airborne-position message (TC 9-18).

    The 12-bit altitude field (bits 41-52) uses a Q bit (bit 48): when set,
    altitude is encoded in 25 ft increments, which is the common case.
    """
    alt_bits = bits[40:52]  # 12 bits
    q_bit = alt_bits[7]
    if q_bit == 1:
        # Drop the Q bit and read the remaining 11 bits as 25 ft steps.
        n = _bits_to_int(np.concatenate([alt_bits[:7], alt_bits[8:]]))
        return n * 25 - 1000
    return None  # Gillham-coded (Mode C) altitudes not handled here.


def decode_gnss_height(bits: np.ndarray) -> int:
    """GNSS height (ft) from a TC 20-22 airborne-position message.

    TC 20-22 reports GNSS height above the WGS-84 ellipsoid, not barometric
    altitude: the same 12-bit field (bits 41-52) is a plain unsigned value in
    *metres* with no Q bit (ICAO Doc 9871). Returned in feet to match the
    barometric decoder.
    """
    return int(round(_bits_to_int(bits[40:52]) * 3.28084))


# --------------------------------------------------------------------------- #
# CPR position (global decoding from an even/odd frame pair)
# --------------------------------------------------------------------------- #

def _nl(lat: float) -> int:
    """Number of longitude zones at a given latitude (the CPR 'NL' function)."""
    if abs(lat) < 1e-9:
        return 59
    if abs(abs(lat) - 87.0) < 1e-9:
        return 2
    if abs(lat) > 87.0:
        return 1
    nz = 15
    a = 1 - np.cos(np.pi / (2 * nz))
    b = np.cos(np.pi / 180.0 * abs(lat)) ** 2
    return int(np.floor(2 * np.pi / np.arccos(1 - a / b)))


def _cpr_fields(bits: np.ndarray) -> tuple[int, int, int]:
    """Return (cpr_format F, lat_cpr, lon_cpr) from an airborne-position ME."""
    f = int(bits[53])          # 0 = even frame, 1 = odd frame
    lat_cpr = _bits_to_int(bits[54:71])
    lon_cpr = _bits_to_int(bits[71:88])
    return f, lat_cpr, lon_cpr


def cpr_global_position(even_bits: np.ndarray, odd_bits: np.ndarray,
                        most_recent: str = "even") -> tuple[float, float]:
    """Globally unambiguous lat/lon from a matched even+odd position pair.

    Compressed Position Reporting splits the world into latitude bands and
    longitude zones; one frame alone is ambiguous, but an even/odd pair pins the
    band index and yields an absolute position. ``most_recent`` selects which
    frame's fractional coordinate to evaluate (use whichever arrived last).
    """
    _, lat_e_i, lon_e_i = _cpr_fields(even_bits)
    _, lat_o_i, lon_o_i = _cpr_fields(odd_bits)
    lat_e, lon_e = lat_e_i / 2**17, lon_e_i / 2**17
    lat_o, lon_o = lat_o_i / 2**17, lon_o_i / 2**17

    nz = 15
    dlat_e = 360.0 / (4 * nz)        # 6.0
    dlat_o = 360.0 / (4 * nz - 1)    # 360/59

    j = int(np.floor(59 * lat_e - 60 * lat_o + 0.5))  # latitude zone index
    lat_even = dlat_e * (j % 60 + lat_e)
    lat_odd = dlat_o * (j % 59 + lat_o)
    if lat_even >= 270:
        lat_even -= 360
    if lat_odd >= 270:
        lat_odd -= 360

    if _nl(lat_even) != _nl(lat_odd):
        raise ValueError("even/odd frames straddle a latitude band; can't solve")

    if most_recent == "even":
        lat = lat_even
        nl = _nl(lat_even)
        ni = max(nl, 1)
        m = int(np.floor(lon_e * (nl - 1) - lon_o * nl + 0.5))
        lon = (360.0 / ni) * (m % ni + lon_e)
    else:
        lat = lat_odd
        nl = _nl(lat_odd)
        ni = max(nl - 1, 1)
        m = int(np.floor(lon_e * (nl - 1) - lon_o * nl + 0.5))
        lon = (360.0 / ni) * (m % ni + lon_o)

    if lon >= 180:
        lon -= 360
    return lat, lon


# --------------------------------------------------------------------------- #
# Velocity (type code 19)
# --------------------------------------------------------------------------- #

def decode_velocity(bits: np.ndarray) -> dict | None:
    """Ground-speed/heading/vertical-rate from a velocity message (TC 19).

    Subtypes 1 and 2 are both ground-speed reports over the same fields, but
    subtype 1 encodes velocity in 1-kt steps and subtype 2 (supersonic) in 4-kt
    steps. Each component is a sign bit plus a magnitude where 0 means "no
    information" and N>=1 means value N-1; the same convention applies to the
    vertical rate.
    """
    me = bits[32:88]
    subtype = _bits_to_int(me[5:8])
    if subtype not in (1, 2):
        return None  # airspeed subtypes (3/4) not handled here
    resolution = 4 if subtype == 2 else 1  # kt per step
    # East-west and north-south velocity components (sign + magnitude, 0 = N/A).
    s_ew = int(me[13])
    v_ew = _bits_to_int(me[14:24])
    s_ns = int(me[24])
    v_ns = _bits_to_int(me[25:35])
    if v_ew == 0 or v_ns == 0:
        speed = None
        heading = None
    else:
        vx = (v_ew - 1) * resolution * (-1 if s_ew else 1)
        vy = (v_ns - 1) * resolution * (-1 if s_ns else 1)
        speed = float(np.hypot(vx, vy))
        heading = float((np.degrees(np.arctan2(vx, vy))) % 360.0)
    # Vertical rate: 9 bits, 64 ft/min steps, sign bit; raw 0 means not available.
    vr_sign = int(me[36])
    vr_raw = _bits_to_int(me[37:46])
    vert_rate = None if vr_raw == 0 else (vr_raw - 1) * 64 * (-1 if vr_sign else 1)
    return {"speed_kt": speed, "heading_deg": heading, "vert_rate_fpm": vert_rate}


# --------------------------------------------------------------------------- #
# High-level message decode
# --------------------------------------------------------------------------- #

@dataclass
class AdsbMessage:
    hex: str
    df: int
    icao: str
    type_code: int
    callsign: str | None = None
    altitude_ft: int | None = None
    velocity: dict | None = None
    cpr_format: int | None = None
    fields: dict = field(default_factory=dict)


def decode(hexstr: str) -> AdsbMessage:
    """Decode a single Mode S hex message into the fields we understand."""
    bits = hex_to_bits(hexstr)
    msg = AdsbMessage(
        hex=hexstr.upper().replace(" ", ""),
        df=downlink_format(bits),
        icao=icao_address(bits),
        type_code=type_code(bits),
    )
    tc = msg.type_code
    if 1 <= tc <= 4:
        msg.callsign = decode_callsign(bits)
    elif 9 <= tc <= 18:
        msg.altitude_ft = decode_altitude(bits)
        msg.cpr_format = int(bits[53])
    elif 20 <= tc <= 22:
        msg.altitude_ft = decode_gnss_height(bits)
        msg.cpr_format = int(bits[53])
    elif tc == 19:
        msg.velocity = decode_velocity(bits)
    return msg


# --------------------------------------------------------------------------- #
# Signal path: synthesis + preamble detection + PPM demod
# --------------------------------------------------------------------------- #

def modulate_frame(hexstr: str, noise_db: float | None = None,
                   pad: int = 40, seed: int | None = None) -> np.ndarray:
    """Synthesize a complex-baseband IQ burst for a Mode S frame (for testing).

    Builds the magnitude envelope (preamble + PPM data) at 2 MS/s, optionally
    adds noise, and returns it as complex IQ (the receiver only looks at
    magnitude, so phase is arbitrary).
    """
    bits = hex_to_bits(hexstr)
    env = list(PREAMBLE)
    for b in bits:
        env += [1, 0] if b else [0, 1]   # PPM: 1 -> pulse-first, 0 -> pulse-second
    rng = np.random.default_rng(seed)
    pre = np.zeros(pad)
    post = np.zeros(pad)
    mag = np.concatenate([pre, np.array(env, dtype=float), post])
    iq = mag.astype(np.complex128)
    if noise_db is not None:
        sigma = 10 ** (noise_db / 20.0)
        iq = iq + sigma * (rng.standard_normal(iq.size) + 1j * rng.standard_normal(iq.size))
    return iq.astype(np.complex64)


def _preamble_score(mag: np.ndarray, i: int) -> bool:
    """dump1090-style preamble check at sample offset i.

    Relational checks confirm the pulse/quiet shape (pulses at 0, 1.0, 3.5,
    4.5 us each louder than their surroundings); absolute checks require the
    inter-pulse gap (samples 4-5) and the run-in to the first data bit
    (samples 11-14) to sit below 2/3 of the average pulse level. Half-chips
    adjacent to pulse edges (1, 3, 8, 10, 15) deliberately get no absolute
    threshold: band-limiting and resampling smear pulse energy into them, and
    sample 15 always catches the leading edge of the first data bit (DF17/18
    starts with a 1), so thresholding them rejects perfectly decodable frames.
    """
    if i + PREAMBLE_LEN >= mag.size:
        return False
    m = mag
    if not (m[i] > m[i + 1] and m[i + 1] < m[i + 2] and m[i + 2] > m[i + 3]
            and m[i + 3] < m[i] and m[i + 4] < m[i] and m[i + 5] < m[i]
            and m[i + 6] < m[i] and m[i + 7] > m[i + 8] and m[i + 8] < m[i + 9]
            and m[i + 9] > m[i + 6]):
        return False
    high = (m[i] + m[i + 2] + m[i + 7] + m[i + 9]) / 6.0
    if m[i + 4] >= high or m[i + 5] >= high:
        return False
    if m[i + 11] >= high or m[i + 12] >= high or m[i + 13] >= high or m[i + 14] >= high:
        return False
    return True


def find_preambles(mag: np.ndarray) -> list[int]:
    """Return candidate sample offsets where a preamble appears."""
    offsets = []
    i = 0
    # Last offset where a full preamble + frame still fits (inclusive), so a
    # capture that ends exactly on the final frame's last sample is still seen.
    n = mag.size - (PREAMBLE_LEN + LONG_FRAME_SAMPLES)
    while i <= n:
        if _preamble_score(mag, i):
            offsets.append(i)
            i += PREAMBLE_LEN + LONG_FRAME_SAMPLES  # skip past this frame
        else:
            i += 1
    return offsets


def demod_bits(mag: np.ndarray, start: int, nbits: int = LONG_FRAME_BITS) -> np.ndarray:
    """PPM-demodulate ``nbits`` starting at the data offset (after the preamble)."""
    data = start + PREAMBLE_LEN
    bits = np.empty(nbits, dtype=np.uint8)
    for k in range(nbits):
        first = mag[data + k * 2]
        second = mag[data + k * 2 + 1]
        bits[k] = 1 if first > second else 0
    return bits


def demod_bits_soft(mag: np.ndarray, start: int,
                    nbits: int = LONG_FRAME_BITS) -> tuple[np.ndarray, np.ndarray]:
    """Like ``demod_bits`` but also returns per-bit confidence.

    Confidence is the margin of the PPM decision, ``|first half - second
    half|`` -- a bit whose two halves carry nearly equal energy was a coin
    flip and is the first candidate for CRC-guided repair.
    """
    data = start + PREAMBLE_LEN
    pairs = mag[data: data + 2 * nbits].reshape(nbits, 2)
    bits = (pairs[:, 0] > pairs[:, 1]).astype(np.uint8)
    return bits, np.abs(pairs[:, 0] - pairs[:, 1])


def _crc_repair(bits: np.ndarray, confidence: np.ndarray,
                n_weakest: int = 8) -> np.ndarray | None:
    """Soft-decision repair: flip up to two of the weakest bits until CRC passes.

    Demodulating a fractional-rate capture leaves the occasional marginal bit
    even at the best timing offset (interpolation splits a pulse's energy
    almost evenly across the two halves). Those bits are exactly the ones
    with the smallest decision margin, so trying single and pair flips over
    the ``n_weakest`` of them recovers the frame -- the same trick dump1090
    uses. Restricting the search keeps a genuinely damaged frame rejected:
    ~37 trials against a 24-bit CRC leaves negligible false-accept odds.
    """
    from itertools import combinations

    weakest = np.argsort(confidence)[:n_weakest]
    for flips in list(combinations(weakest, 1)) + list(combinations(weakest, 2)):
        repaired = bits.copy()
        for i in flips:
            repaired[i] ^= 1
        if downlink_format(repaired) in (17, 18) and crc_ok(repaired):
            return repaired
    return None


def _decode_halfchip_envelope(mag: np.ndarray) -> list[AdsbMessage]:
    """Decode every CRC-valid DF17/18 frame from a half-chip-rate (2 MS/s) envelope."""
    messages = []
    for off in find_preambles(mag):
        bits = demod_bits(mag, off, LONG_FRAME_BITS)
        if downlink_format(bits) in (17, 18) and crc_ok(bits):
            messages.append(decode(bits_to_hex(bits)))
    return messages


def _preamble_mask(win: np.ndarray, L: int) -> np.ndarray:
    """Vectorized ``_preamble_score`` over every start offset of ``win``.

    ``win[t + k*L]`` is half-chip ``k`` of a candidate frame starting at
    offset ``t`` (``L`` fine samples per half-chip; ``L=1`` is the plain
    half-chip envelope). Returns the offsets where a full frame fits and the
    preamble checks pass -- the same conditions as ``_preamble_score``, which
    re-confirms each candidate so the two can't silently drift apart.
    """
    M = win.size - (PREAMBLE_LEN + LONG_FRAME_SAMPLES - 1) * L
    if M <= 0:
        return np.empty(0, dtype=int)
    a = [win[k * L: k * L + M] for k in range(PREAMBLE_LEN)]
    mask = ((a[0] > a[1]) & (a[1] < a[2]) & (a[2] > a[3]) & (a[3] < a[0])
            & (a[4] < a[0]) & (a[5] < a[0]) & (a[6] < a[0])
            & (a[7] > a[8]) & (a[8] < a[9]) & (a[9] > a[6]))
    high = (a[0] + a[2] + a[7] + a[9]) / 6.0
    mask &= ((a[4] < high) & (a[5] < high)
             & (a[11] < high) & (a[12] < high) & (a[13] < high) & (a[14] < high))
    return np.flatnonzero(mask)


def _decode_resampled_block(mag: np.ndarray, fs: float,
                            oversample: int) -> list[tuple[int, AdsbMessage]]:
    """Fine-timing search over one block; returns ``(fine_offset, message)``.

    The demodulator wants one envelope value per 0.5 us half-chip, aligned to
    the chip boundaries. Simply interpolating the capture onto a 0.5 us grid
    does *not* achieve that: a 2.048 MS/s input grid beats against the
    half-chips with a ~21 us period, so point samples smear pulse energy into
    the wrong bit half, and the grid's constant sub-half-chip misalignment
    can't be corrected after the fact. Instead this (1) interpolates the
    envelope onto a fine grid of ``oversample`` points per half-chip,
    (2) box-car integrates every possible 0.5 us window (a sliding matched
    filter for the rectangular PPM chips), and (3) searches *every fine
    offset* for a preamble, so each frame is demodulated on a half-chip grid
    locked to its own measured timing (to 1/oversample of a half-chip). CRC
    keeps false positives out.
    """
    L = oversample
    half_chip = fs / ADSB_RATE                      # input samples per half-chip
    n_fine = int(mag.size / half_chip) * L
    if n_fine < L:
        return []
    fine_t = np.arange(n_fine) * (half_chip / L)
    fine = np.interp(fine_t, np.arange(mag.size), mag)
    # Sliding half-chip integral: win[t] = mean of fine[t : t + L].
    c = np.concatenate([[0.0], np.cumsum(fine)])
    win = (c[L:] - c[:-L]) / L

    frame_len = (PREAMBLE_LEN + LONG_FRAME_SAMPLES) * L
    found = []
    next_t = 0
    for t in _preamble_mask(win, L):
        if t < next_t:
            continue
        halfchips = win[t: t + frame_len: L]
        if not _preamble_score(halfchips, 0):
            continue
        bits, conf = demod_bits_soft(halfchips, 0, LONG_FRAME_BITS)
        if not (downlink_format(bits) in (17, 18) and crc_ok(bits)):
            bits = _crc_repair(bits, conf)
            if bits is None:
                continue
        found.append((int(t), decode(bits_to_hex(bits))))
        next_t = t + frame_len   # skip the other fine offsets of this frame
    return found


def _decode_resampled(mag: np.ndarray, fs: float, oversample: int = 16,
                      chunk: int = 1 << 18) -> list[AdsbMessage]:
    """Decode a capture at any sample rate via the fine-timing search, chunked.

    The search materializes a fine grid of ``oversample`` points per half-chip
    (plus its cumulative sum and sliding-window integrals), so running it over
    a whole multi-second capture at once would cost gigabytes. Instead the
    capture is processed in ``chunk``-input-sample blocks (~100 MB of
    transient arrays at the defaults), each extended by one frame's worth of
    overlap so a frame straddling a block boundary is still seen whole; a
    frame decoded in both a block and the next block's overlap is dropped by
    its absolute position (two genuinely distinct frames can't carry the same
    bits within one 120 us frame span).
    """
    mag = np.asarray(mag, dtype=float)
    half_chip = fs / ADSB_RATE
    # Input samples spanned by one preamble + long frame (plus a margin for
    # interpolation/quantization at the edges).
    frame_in = int(np.ceil((PREAMBLE_LEN + LONG_FRAME_SAMPLES) * half_chip)) + 2
    fine_step = half_chip / oversample
    messages: list[AdsbMessage] = []
    accepted: list[tuple[float, str]] = []   # (absolute input position, hex)
    for start in range(0, max(mag.size - frame_in, 0) + 1, chunk):
        block = mag[start: start + chunk + frame_in]
        for t, msg in _decode_resampled_block(block, fs, oversample):
            pos = start + t * fine_step
            if any(h == msg.hex and abs(pos - p) < frame_in for p, h in accepted):
                continue   # the same frame, found again in an overlap region
            accepted.append((pos, msg.hex))
            messages.append(msg)
    return messages


def process_iq(iq: np.ndarray, fs: float = ADSB_RATE) -> list[AdsbMessage]:
    """Full receiver: magnitude -> preamble search -> PPM demod -> CRC -> decode.

    At exactly 2 MS/s the envelope already has one sample per half-chip; any
    other rate (e.g. this repo's 2.048 MS/s capture default) goes through the
    fine-timing search in ``_decode_resampled``.
    """
    mag = np.abs(np.asarray(iq))
    if abs(fs - ADSB_RATE) < 1.0:
        return _decode_halfchip_envelope(mag)
    return _decode_resampled(mag, fs)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _format(msg: AdsbMessage) -> str:
    parts = [f"ICAO {msg.icao}", f"DF{msg.df}", f"TC{msg.type_code}"]
    if msg.callsign:
        parts.append(f"callsign={msg.callsign}")
    if msg.altitude_ft is not None:
        parts.append(f"alt={msg.altitude_ft}ft")
    if msg.cpr_format is not None:
        parts.append(f"cpr={'odd' if msg.cpr_format else 'even'}")
    if msg.velocity:
        v = msg.velocity
        if v["speed_kt"] is not None:
            parts.append(f"spd={v['speed_kt']:.0f}kt hdg={v['heading_deg']:.0f}")
        if v["vert_rate_fpm"] is not None:
            parts.append(f"vr={v['vert_rate_fpm']}fpm")
    return "  ".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="adsb", description="Decode ADS-B (1090 MHz) from IQ or hex.")
    parser.add_argument("--decode-hex", default=None,
                        help="decode a single Mode S hex message and exit")
    parser.add_argument("--file", default=None, help="decode a .cf32/.npy IQ capture")
    parser.add_argument("--gain", default="auto", help="gain (dB) or 'auto' (live)")
    parser.add_argument("--ppm", type=int, default=None, help="freq correction PPM")
    parser.add_argument("--seconds", type=float, default=10.0, help="live capture seconds")
    args = parser.parse_args(argv)

    if args.decode_hex:
        print(_format(decode(args.decode_hex)))
        return 0

    if args.file:
        from sdrkit.capture import load_cf32, load_npy
        iq, meta = (load_npy(args.file) if args.file.endswith(".npy")
                    else load_cf32(args.file))
        # Honor the capture's real sample rate (resampled to 2 MS/s internally).
        fs = meta.sample_rate if meta else ADSB_RATE
        if meta and abs(fs - ADSB_RATE) >= 1.0:
            print(f"note: capture is {fs/1e6:.3f} MS/s; resampling to "
                  f"{ADSB_RATE/1e6:.3f} MS/s for ADS-B.")
        msgs = process_iq(iq, fs=fs)
        print(f"Decoded {len(msgs)} valid ADS-B frame(s):")
        for m in msgs:
            print("  " + _format(m))
        return 0

    # Live: tune to 1090 MHz @ 2 MS/s and decode continuously.
    try:
        from sdrkit.capture import RtlSdrSource
        src = RtlSdrSource(center_freq=1090e6, sample_rate=ADSB_RATE,
                           gain=args.gain, freq_correction_ppm=args.ppm).open()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        print("hint: use --file to decode a capture, or --decode-hex for one message.",
              file=sys.stderr)
        return 1
    print("Listening on 1090 MHz. Cross-check decodes against FlightRadar24. Ctrl-C to stop.")
    seen = 0
    try:
        import time
        t_end = time.time() + args.seconds
        while time.time() < t_end:
            iq = src.read(256 * 1024)
            for m in process_iq(iq):
                seen += 1
                print("  " + _format(m))
    except KeyboardInterrupt:
        pass
    finally:
        src.close()
    print(f"done; {seen} frames decoded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
