// Checks for docs/atlas/lib.js, the page's pure helpers.  Run: node tests/test_atlas_lib.mjs
// Projection references are from pyproj 3 (EPSG:32605; +proj=aeqd +R=6371008.8 centred on the event).
import assert from "node:assert/strict";
import { utmFwd, utmInv, aeqd, envelope, normalise, clearFraction, taper } from "../docs/atlas/lib.js";

const UTM = [[-151.1904, 63.1455, 591195.392, 7003085.543], [-151.48805557, 63.28000001, 575844.175, 7017680.534],
  [-150.893, 63.011, 606670.636, 6988562.836], [-147.8053, 64.6453, 747992.63, 7179093.626], [-153.0, 60.0, 500000.0, 6651411.19]];
for (const [lon, lat, e, n] of UTM) {
  const [x, y] = utmFwd(lon, lat);
  assert.ok(Math.abs(x - e) < 0.01 && Math.abs(y - n) < 0.01, `utmFwd(${lon}, ${lat}) = ${x}, ${y}; pyproj ${e}, ${n}`);
  const [lo, la] = utmInv(e, n);
  assert.ok(Math.abs(lo - lon) < 1e-8 && Math.abs(la - lat) < 1e-8, `utmInv(${e}, ${n}) = ${lo}, ${la}`);
}
const P = aeqd(-151.1904, 63.1455);
for (const [lon, lat, x0, y0] of [[-150.893, 63.011, 15007.5, -14921.0], [-147.8053, 64.6453, 161127.85, 171036.88],
                                  [-153.0, 60.0, -100646.91, -348359.17]]) {
  const [x, y] = P.fwd(lon, lat);
  assert.ok(Math.abs(x - x0) < 0.1 && Math.abs(y - y0) < 0.1, `aeqd.fwd(${lon}, ${lat}) = ${x}, ${y}; pyproj ${x0}, ${y0}`);
  const [lo, la] = P.inv(x0, y0);
  assert.ok(Math.abs(lo - lon) < 1e-6 && Math.abs(la - lat) < 1e-6, `aeqd.inv round trip ${lo}, ${la}`);
}

// Envelope: a 3 Hz sine of amplitude 1000 counts (in the 1-5 Hz band) reads about 1000; a 0.1 Hz sine and a
// 15 Hz sine of the same amplitude read under 5 % of that. 50 Hz sampling, 120 s.
const fs = 50, sine = f => Int32Array.from({ length: 120 * fs }, (_, i) => Math.round(1000 * Math.sin(2 * Math.PI * f * i / fs)));
const mid = e => e[60];
assert.ok(Math.abs(mid(envelope(sine(3), fs, [1, 5])) - 1000) < 30, `in band: ${mid(envelope(sine(3), fs, [1, 5]))}`);
assert.ok(mid(envelope(sine(0.1), fs, [1, 5])) < 50, `below band: ${mid(envelope(sine(0.1), fs, [1, 5]))}`);
assert.ok(mid(envelope(sine(15), fs, [1, 5])) < 50, `above band: ${mid(envelope(sine(15), fs, [1, 5]))}`);
assert.equal(envelope(sine(3), fs, [1, 5]).length, 120);
// gaps (the int32 fill value) do not blow up the envelope
const gappy = sine(3); gappy.fill(-2147483648, 1000, 1500);
assert.ok(Math.max(...envelope(gappy, fs, [1, 5])) < 1500, "fill values are treated as gaps");

// Normalisation: flat noise of 1 with one arrival of 100 -> the arrival is 255, the noise 10 % of the 10 x median scale
const e = new Float32Array(1000).fill(1); e[700] = 100;
const u = normalise(e, [0, 300]);
assert.equal(u[700], 255); assert.equal(u[0], 26);

assert.equal(clearFraction(Uint8Array.from([0, 4, 4, 9, 11])), 0.75);   // 0 = no data is ignored, 9 = cloud
// rate and band are checked; the taper runs from exactly 0 to exactly 1
assert.throws(() => envelope(sine(3), 49.5, [1, 5]), /whole number/);
assert.throws(() => envelope(sine(3), 2, [1, 5]), /empty/);
for (const nt of [2, 5, 1000]) { const w = taper(nt); assert.equal(w[0], 0); assert.equal(w[nt - 1], 1); }

console.log("ok - atlas lib: projections, envelopes, normalisation, scene classes");
