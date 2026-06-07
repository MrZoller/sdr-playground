// Constellation / eye-diagram visualizer UI.
//
// Pipeline (all from-scratch in dsp.js, a verified port of sdrkit):
//   bits -> map -> RRC pulse shape -> AWGN -> RRC matched filter
//        -> sample at symbol instants (+ timing error) -> constellation / eye

import * as dsp from "./dsp.js";

const SPAN = 8;        // RRC span in symbols (fixed; matches golden.json)
const N_SYMBOLS = 700; // symbols generated per redraw

const state = {
  scheme: "qpsk",
  snrDb: 20,
  timing: 0.0,   // fraction of a symbol
  beta: 0.35,
  sps: 8,
  seed: 12345,
};

const els = {
  scheme: document.getElementById("scheme"),
  snr: document.getElementById("snr"),
  snrVal: document.getElementById("snr-val"),
  timing: document.getElementById("timing"),
  timingVal: document.getElementById("timing-val"),
  beta: document.getElementById("beta"),
  betaVal: document.getElementById("beta-val"),
  sps: document.getElementById("sps"),
  spsVal: document.getElementById("sps-val"),
  evm: document.getElementById("evm"),
  ser: document.getElementById("ser"),
  regen: document.getElementById("regen"),
  badge: document.getElementById("verify-badge"),
  constellation: document.getElementById("constellation"),
  eye: document.getElementById("eye"),
};

// ---- DSP pipeline -------------------------------------------------------- //

function randomBits(n, rng) {
  const b = new Uint8Array(n);
  for (let i = 0; i < n; i++) b[i] = rng() < 0.5 ? 0 : 1;
  return b;
}

function nearest(point, ideal) {
  let best = 0, bd = Infinity;
  for (let i = 0; i < ideal.length; i++) {
    const d = (point.re - ideal[i].re) ** 2 + (point.im - ideal[i].im) ** 2;
    if (d < bd) { bd = d; best = i; }
  }
  return best;
}

function runPipeline() {
  const { scheme, snrDb, timing, beta, sps, seed } = state;
  const rng = dsp.mulberry32(seed);
  const bps = dsp.bitsPerSymbol(scheme);
  const bits = randomBits(N_SYMBOLS * bps, rng);

  const txSyms = dsp.mapSymbols(scheme, bits);
  const taps = dsp.rrcTaps(beta, sps, SPAN);
  const shaped = dsp.pulseShape(txSyms, sps, taps);

  // Define SNR as the post-matched-filter symbol SNR (Es/N0), independent of
  // oversampling. With unit-energy TX+RX RRC, the MF output symbol has power Es
  // and noise variance equal to the per-sample noise power, so setting the
  // per-sample noise power to Es / 10^(snr/10) yields exactly that SNR for any
  // samples/symbol. (Deriving noise from the zero-stuffed sample power would
  // instead make the constellation cleaner as sps grows.)
  let es = 0;
  for (let k = 0; k < txSyms.re.length; k++) es += txSyms.re[k] ** 2 + txSyms.im[k] ** 2;
  es /= txSyms.re.length;
  const noisePower = es / Math.pow(10, snrDb / 10);
  const noisy = dsp.addAwgnPower(shaped, noisePower, rng);
  const mf = dsp.matchedFilter(noisy, taps);

  // Combined TX+RX RRC group delay is (len(taps)-1); symbols every sps samples.
  const delay = taps.length - 1;
  const nSym = txSyms.re.length;
  const ideal = dsp.idealPoints(scheme);

  const rx = { re: new Float64Array(nSym), im: new Float64Array(nSym) };
  let errPow = 0, refPow = 0, symErrors = 0, counted = 0;
  // Skip a few edge symbols where the filter ramps up/down.
  const guard = SPAN;
  for (let k = 0; k < nSym; k++) {
    const idx = delay + k * sps + timing * sps;
    const s = dsp.interpAt(mf, idx);
    rx.re[k] = s.re; rx.im[k] = s.im;
    if (k >= guard && k < nSym - guard) {
      // Data-aided EVM: measure error against the *transmitted* symbol, not the
      // nearest decided point. Otherwise a symbol pushed across a decision
      // boundary would look like a small error to the wrong point, hiding the
      // degradation this visualizer exists to show.
      const txPoint = { re: txSyms.re[k], im: txSyms.im[k] };
      errPow += (s.re - txPoint.re) ** 2 + (s.im - txPoint.im) ** 2;
      refPow += txPoint.re ** 2 + txPoint.im ** 2;
      // Symbol error: decided point vs the transmitted symbol's point.
      if (nearest(s, ideal) !== nearest(txPoint, ideal)) symErrors++;
      counted++;
    }
  }
  const evm = counted ? 100 * Math.sqrt(errPow / (refPow || 1)) : 0;
  const ser = counted ? symErrors / counted : 0;

  return { rx, mf, taps, delay, sps, nSym, ideal, evm, ser };
}

// ---- rendering ----------------------------------------------------------- //

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 460;
  const cssH = canvas.clientHeight || 460;
  canvas.width = cssW * dpr;
  canvas.height = cssH * dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: cssW, h: cssH };
}

function drawConstellation(result) {
  const { ctx, w, h } = setupCanvas(els.constellation);
  ctx.clearRect(0, 0, w, h);
  const pad = 28;
  const R = 1.7; // plot range (covers 16-QAM corner ~0.95 + noise)
  const X = (re) => pad + (re + R) / (2 * R) * (w - 2 * pad);
  const Y = (im) => h - pad - (im + R) / (2 * R) * (h - 2 * pad);

  // grid + axes
  ctx.strokeStyle = "#1f2733"; ctx.lineWidth = 1;
  for (let g = -1.5; g <= 1.5; g += 0.5) {
    ctx.beginPath(); ctx.moveTo(X(g), Y(-R)); ctx.lineTo(X(g), Y(R)); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(X(-R), Y(g)); ctx.lineTo(X(R), Y(g)); ctx.stroke();
  }
  ctx.strokeStyle = "#39414f";
  ctx.beginPath(); ctx.moveTo(X(0), Y(-R)); ctx.lineTo(X(0), Y(R)); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(X(-R), Y(0)); ctx.lineTo(X(R), Y(0)); ctx.stroke();

  // received cloud
  ctx.fillStyle = "rgba(47,129,247,0.5)";
  for (let k = 0; k < result.nSym; k++) {
    ctx.beginPath();
    ctx.arc(X(result.rx.re[k]), Y(result.rx.im[k]), 1.6, 0, 2 * Math.PI);
    ctx.fill();
  }
  // ideal points
  ctx.fillStyle = "#f0883e";
  for (const p of result.ideal) {
    ctx.beginPath();
    ctx.arc(X(p.re), Y(p.im), 4, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = "rgba(240,136,62,0.35)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(X(p.re), Y(p.im), 7, 0, 2 * Math.PI); ctx.stroke();
  }
}

function drawEye(result) {
  const { ctx, w, h } = setupCanvas(els.eye);
  ctx.clearRect(0, 0, w, h);
  const pad = 28;
  const { mf, delay, sps, nSym } = result;
  const win = 2 * sps;            // two symbols wide
  const A = 1.7;                  // amplitude range
  const X = (t) => pad + (t + 1) / 2 * (w - 2 * pad);   // t in [-1, 1] symbols
  const Y = (v) => h - pad - (v + A) / (2 * A) * (h - 2 * pad);

  // grid
  ctx.strokeStyle = "#1f2733"; ctx.lineWidth = 1;
  for (let g = -1.5; g <= 1.5; g += 0.5) {
    ctx.beginPath(); ctx.moveTo(X(-1), Y(g)); ctx.lineTo(X(1), Y(g)); ctx.stroke();
  }
  ctx.strokeStyle = "#39414f";
  ctx.beginPath(); ctx.moveTo(X(0), Y(-A)); ctx.lineTo(X(0), Y(A)); ctx.stroke();

  // overlay traces of the in-phase MF output, centered on each symbol instant
  ctx.strokeStyle = "rgba(47,129,247,0.18)"; ctx.lineWidth = 1;
  const guard = SPAN;
  for (let k = guard; k < nSym - guard; k++) {
    const center = delay + k * sps;
    const start = center - sps;
    if (start < 0 || start + win >= mf.re.length) continue;
    ctx.beginPath();
    for (let j = 0; j <= win; j++) {
      const t = (j - sps) / sps;       // -1 .. 1 symbols
      const v = mf.re[start + j];
      if (j === 0) ctx.moveTo(X(t), Y(v)); else ctx.lineTo(X(t), Y(v));
    }
    ctx.stroke();
  }

  // sampling-instant marker (moves with the timing-error slider)
  ctx.strokeStyle = "rgba(240,136,62,0.9)"; ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath(); ctx.moveTo(X(state.timing), Y(-A)); ctx.lineTo(X(state.timing), Y(A)); ctx.stroke();
  ctx.setLineDash([]);
}

function render() {
  const result = runPipeline();
  drawConstellation(result);
  drawEye(result);
  els.evm.textContent = `${result.evm.toFixed(1)} %`;
  els.ser.textContent = result.ser === 0
    ? "0"
    : result.ser.toExponential(1).replace("e", "×10^");
  els.evm.style.color = result.evm < 10 ? "var(--accent-2)"
    : result.evm < 25 ? "var(--warn)" : "var(--err)";
}

// ---- controls ------------------------------------------------------------ //

els.scheme.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-scheme]");
  if (!btn) return;
  state.scheme = btn.dataset.scheme;
  for (const b of els.scheme.children) b.classList.toggle("active", b === btn);
  render();
});

function bindSlider(input, label, key, fmt) {
  input.addEventListener("input", () => {
    state[key] = parseFloat(input.value);
    label.textContent = fmt(state[key]);
    render();
  });
}
bindSlider(els.snr, els.snrVal, "snrDb", (v) => `${v.toFixed(1)} dB`);
bindSlider(els.timing, els.timingVal, "timing", (v) => `${v.toFixed(2)} sym`);
bindSlider(els.beta, els.betaVal, "beta", (v) => v.toFixed(2));
bindSlider(els.sps, els.spsVal, "sps", (v) => `${v | 0}`);

els.regen.addEventListener("click", () => {
  state.seed = (Math.random() * 2 ** 31) | 0;
  render();
});

window.addEventListener("resize", render);

// ---- verification badge (self-check against numpy golden) ---------------- //

async function verifyAgainstGolden() {
  try {
    const golden = await (await fetch("golden.json")).json();
    const { beta, sps, span } = golden.params;
    const bits = golden.bits;
    let maxErr = 0;
    const tapsJs = dsp.rrcTaps(beta, sps, span);
    for (let i = 0; i < golden.rrc_taps.length; i++)
      maxErr = Math.max(maxErr, Math.abs(tapsJs[i] - golden.rrc_taps[i]));
    for (const scheme of ["bpsk", "qpsk", "qam16"]) {
      const s = dsp.mapSymbols(scheme, bits);
      const g = golden.constellations[scheme];
      for (let i = 0; i < g.re.length; i++)
        maxErr = Math.max(maxErr, Math.abs(s.re[i] - g.re[i]), Math.abs(s.im[i] - g.im[i]));
    }
    const wave = dsp.pulseShape(dsp.qpskSymbols(bits), sps, tapsJs);
    const gw = golden.pulse_shaped_qpsk;
    for (let i = 0; i < gw.re.length; i++)
      maxErr = Math.max(maxErr, Math.abs(wave.re[i] - gw.re[i]), Math.abs(wave.im[i] - gw.im[i]));

    if (maxErr < 1e-9) {
      els.badge.textContent = "✓ matches numpy";
      els.badge.className = "badge badge-ok";
      els.badge.title = `verified against numpy reference (max error ${maxErr.toExponential(1)})`;
    } else {
      els.badge.textContent = "✗ drift vs numpy";
      els.badge.className = "badge badge-fail";
      els.badge.title = `max error ${maxErr.toExponential(2)}`;
    }
  } catch (err) {
    els.badge.textContent = "no reference";
    els.badge.className = "badge badge-pending";
    els.badge.title = "golden.json not served (run via a local web server)";
  }
}

render();
verifyAgainstGolden();
