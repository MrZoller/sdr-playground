// From-scratch DSP for the constellation / eye-diagram visualizer.
//
// This is a faithful JavaScript port of the verified numpy routines in
// sdrkit (mod.py / digital.py). Keeping the math here (rather than calling a
// Python backend) is what makes the visualizer live and offline-capable -- but
// it means the port itself must be verified. The deterministic pieces
// (constellation maps, RRC taps, pulse shaping) are pinned against numpy-
// generated golden vectors in golden.json by verify.mjs / a pytest check, so a
// drift between this file and sdrkit fails CI. AWGN and the timing offset are
// visual-only and not part of the golden check.
//
// A signal is { re: Float64Array, im: Float64Array }.

export const QAM16_NORM = Math.sqrt(10.0);

// Gray-coded 2-bit -> PAM level on one axis (matches sdrkit _GRAY2_TO_LEVEL).
const GRAY2 = { "00": -3, "01": -1, "11": 1, "10": 3 };

// ---- constellation maps -------------------------------------------------- //

export function bpskSymbols(bits) {
  const re = new Float64Array(bits.length);
  const im = new Float64Array(bits.length);
  for (let k = 0; k < bits.length; k++) re[k] = bits[k] ? 1 : -1;
  return { re, im };
}

export function qpskSymbols(bits) {
  const n = bits.length >> 1;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  const s = Math.SQRT1_2;
  for (let k = 0; k < n; k++) {
    re[k] = (1 - 2 * bits[2 * k]) * s;
    im[k] = (1 - 2 * bits[2 * k + 1]) * s;
  }
  return { re, im };
}

export function qam16Symbols(bits) {
  const n = bits.length >> 2;
  const re = new Float64Array(n);
  const im = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    const iLvl = GRAY2[`${bits[4 * k]}${bits[4 * k + 1]}`];
    const qLvl = GRAY2[`${bits[4 * k + 2]}${bits[4 * k + 3]}`];
    re[k] = iLvl / QAM16_NORM;
    im[k] = qLvl / QAM16_NORM;
  }
  return { re, im };
}

// The ideal constellation points (for reference markers + decisions).
export function idealPoints(scheme) {
  if (scheme === "bpsk") return [{ re: -1, im: 0 }, { re: 1, im: 0 }];
  if (scheme === "qpsk") {
    const s = Math.SQRT1_2;
    return [
      { re: s, im: s }, { re: s, im: -s },
      { re: -s, im: s }, { re: -s, im: -s },
    ];
  }
  const pts = [];
  for (const i of [-3, -1, 1, 3])
    for (const q of [-3, -1, 1, 3])
      pts.push({ re: i / QAM16_NORM, im: q / QAM16_NORM });
  return pts;
}

export function bitsPerSymbol(scheme) {
  return scheme === "bpsk" ? 1 : scheme === "qpsk" ? 2 : 4;
}

export function mapSymbols(scheme, bits) {
  if (scheme === "bpsk") return bpskSymbols(bits);
  if (scheme === "qpsk") return qpskSymbols(bits);
  return qam16Symbols(bits);
}

// ---- root-raised-cosine matched filter ----------------------------------- //

export function rrcTaps(beta, sps, span) {
  let N = span * sps;
  if (N % 2 === 0) N += 1;
  const h = new Float64Array(N);
  for (let i = 0; i < N; i++) {
    const t = (i - (N - 1) / 2) / sps;
    if (Math.abs(t) < 1e-10) {
      h[i] = 1 + beta * (4 / Math.PI - 1);
    } else if (beta > 0 && Math.abs(Math.abs(t) - 1 / (4 * beta)) < 1e-10) {
      h[i] = (beta / Math.SQRT2) *
        ((1 + 2 / Math.PI) * Math.sin(Math.PI / (4 * beta)) +
         (1 - 2 / Math.PI) * Math.cos(Math.PI / (4 * beta)));
    } else {
      const num = Math.sin(Math.PI * t * (1 - beta)) +
                  4 * beta * t * Math.cos(Math.PI * t * (1 + beta));
      const den = Math.PI * t * (1 - (4 * beta * t) ** 2);
      h[i] = num / den;
    }
  }
  let e = 0;
  for (let i = 0; i < N; i++) e += h[i] * h[i];
  const s = Math.sqrt(e);
  for (let i = 0; i < N; i++) h[i] /= s;
  return h;
}

// ---- pulse shaping + filtering ------------------------------------------- //

// Upsample by sps (zero-stuff) then full convolution with the (real) pulse.
export function pulseShape(sym, sps, taps) {
  const M = sym.re.length * sps;
  const upRe = new Float64Array(M);
  const upIm = new Float64Array(M);
  for (let k = 0; k < sym.re.length; k++) {
    upRe[k * sps] = sym.re[k];
    upIm[k * sps] = sym.im[k];
  }
  return convolveFull(upRe, upIm, taps);
}

// Matched filter == full convolution with the same symmetric RRC.
export function matchedFilter(sig, taps) {
  return convolveFull(sig.re, sig.im, taps);
}

function convolveFull(re, im, taps) {
  const M = re.length, L = taps.length, out = M + L - 1;
  const outRe = new Float64Array(out);
  const outIm = new Float64Array(out);
  for (let n = 0; n < M; n++) {
    const r = re[n], ii = im[n];
    if (r === 0 && ii === 0) continue;
    for (let j = 0; j < L; j++) {
      outRe[n + j] += r * taps[j];
      outIm[n + j] += ii * taps[j];
    }
  }
  return { re: outRe, im: outIm };
}

// ---- channel impairments (visual only) ----------------------------------- //

// Deterministic PRNG (mulberry32) so a given seed reproduces a figure.
export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  // Box-Muller.
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

// Add complex AWGN of a given total per-sample power (variance), split evenly
// across I and Q. This is the primitive; addAwgn derives the power from a
// target SNR relative to the signal, while callers that need an SNR defined at
// a specific point in the chain (e.g. post-matched-filter Es/N0) compute the
// power themselves and call this directly.
export function addAwgnPower(sig, noisePower, rng) {
  const sigma = Math.sqrt(noisePower / 2);
  const re = new Float64Array(sig.re.length);
  const im = new Float64Array(sig.im.length);
  for (let i = 0; i < sig.re.length; i++) {
    re[i] = sig.re[i] + sigma * gaussian(rng);
    im[i] = sig.im[i] + sigma * gaussian(rng);
  }
  return { re, im };
}

// Add complex AWGN at a target SNR (dB) relative to the signal's power.
export function addAwgn(sig, snrDb, rng) {
  let p = 0;
  for (let i = 0; i < sig.re.length; i++) p += sig.re[i] ** 2 + sig.im[i] ** 2;
  p /= sig.re.length;
  return addAwgnPower(sig, p / Math.pow(10, snrDb / 10), rng);
}

// Linear interpolation at a fractional sample index.
export function interpAt(sig, idx) {
  const i0 = Math.floor(idx);
  const f = idx - i0;
  if (i0 < 0) return { re: sig.re[0], im: sig.im[0] };
  if (i0 >= sig.re.length - 1) return { re: sig.re[sig.re.length - 1], im: sig.im[sig.im.length - 1] };
  return {
    re: sig.re[i0] * (1 - f) + sig.re[i0 + 1] * f,
    im: sig.im[i0] * (1 - f) + sig.im[i0 + 1] * f,
  };
}
