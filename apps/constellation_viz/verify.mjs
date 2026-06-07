// Verify the JavaScript DSP port (dsp.js) against numpy golden vectors.
//
// Run with:  node apps/constellation_viz/verify.mjs
//
// This is the "one rule" for the browser visualizer: the from-scratch JS must
// reproduce the verified numpy reference (golden.json) to floating-point
// tolerance. Exits non-zero on any mismatch so it can gate CI.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import * as dsp from "./dsp.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const golden = JSON.parse(readFileSync(join(HERE, "golden.json"), "utf8"));
const TOL = 1e-9;

let failures = 0;
function check(name, cond, detail = "") {
  if (cond) {
    console.log(`  ok   ${name}`);
  } else {
    console.error(`  FAIL ${name} ${detail}`);
    failures++;
  }
}

function maxErrComplex(a, gold) {
  let m = 0;
  for (let i = 0; i < gold.re.length; i++) {
    m = Math.max(m, Math.abs(a.re[i] - gold.re[i]), Math.abs(a.im[i] - gold.im[i]));
  }
  return m;
}

function maxErrReal(a, gold) {
  let m = 0;
  for (let i = 0; i < gold.length; i++) m = Math.max(m, Math.abs(a[i] - gold[i]));
  return m;
}

const bits = golden.bits;
const { beta, sps, span } = golden.params;

console.log("Verifying dsp.js against numpy golden.json:");

// Constellation maps.
for (const scheme of ["bpsk", "qpsk", "qam16"]) {
  const syms = dsp.mapSymbols(scheme, bits);
  const err = maxErrComplex(syms, golden.constellations[scheme]);
  check(`${scheme} constellation`, err < TOL, `max_err=${err.toExponential(2)}`);
}

// RRC taps.
const taps = dsp.rrcTaps(beta, sps, span);
const tapsErr = maxErrReal(taps, golden.rrc_taps);
check("rrc taps", tapsErr < TOL, `max_err=${tapsErr.toExponential(2)}`);

// Pulse-shaped QPSK waveform.
const wave = dsp.pulseShape(dsp.qpskSymbols(bits), sps, taps);
const waveErr = maxErrComplex(wave, golden.pulse_shaped_qpsk);
check("pulse-shaped qpsk waveform", waveErr < TOL, `max_err=${waveErr.toExponential(2)}`);

if (failures === 0) {
  console.log("\nAll checks passed: JS DSP matches the numpy reference.");
  process.exit(0);
} else {
  console.error(`\n${failures} check(s) FAILED.`);
  process.exit(1);
}
