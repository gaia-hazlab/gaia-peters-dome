// Pure helpers for the atlas page: map projections and waveform envelopes. No DOM, no three.js, so
// tests/test_atlas_lib.mjs can check them in Node against pyproj and scipy reference values.

// ---- UTM zone 5N (EPSG:32605), WGS84; Krüger series to third order (sub-millimetre at this scale).
const A_WGS = 6378137, F_WGS = 1 / 298.257223563, K0 = 0.9996, E0 = 500000, LON0 = -153;
const N = F_WGS / (2 - F_WGS), N2 = N * N, N3 = N2 * N;
const AR = A_WGS / (1 + N) * (1 + N2 / 4 + N2 * N2 / 64) * K0;
const ALPHA = [N / 2 - 2 * N2 / 3 + 5 * N3 / 16, 13 * N2 / 48 - 3 * N3 / 5, 61 * N3 / 240];
const BETA = [N / 2 - 2 * N2 / 3 + 37 * N3 / 96, N2 / 48 + N3 / 15, 17 * N3 / 480];
const DELTA = [2 * N - 2 * N2 / 3 - 2 * N3, 7 * N2 / 3 - 8 * N3 / 5, 56 * N3 / 15];
const ECC = 2 * Math.sqrt(N) / (1 + N), RAD = Math.PI / 180;

/** lon/lat (degrees) to UTM 5N easting/northing (m). */
export function utmFwd(lon, lat) {
  const phi = lat * RAD, lam = (lon - LON0) * RAD, s = Math.sin(phi);
  const t = Math.sinh(Math.atanh(s) - ECC * Math.atanh(ECC * s));
  const xi1 = Math.atan2(t, Math.cos(lam)), eta1 = Math.atanh(Math.sin(lam) / Math.sqrt(1 + t * t));
  let xi = xi1, eta = eta1;
  for (let j = 1; j <= 3; j++) { xi += ALPHA[j - 1] * Math.sin(2 * j * xi1) * Math.cosh(2 * j * eta1);
    eta += ALPHA[j - 1] * Math.cos(2 * j * xi1) * Math.sinh(2 * j * eta1); }
  return [E0 + AR * eta, AR * xi];
}

/** UTM 5N easting/northing (m) to lon/lat (degrees). */
export function utmInv(e, n) {
  const xi = n / AR, eta = (e - E0) / AR;
  let xi1 = xi, eta1 = eta;
  for (let j = 1; j <= 3; j++) { xi1 -= BETA[j - 1] * Math.sin(2 * j * xi) * Math.cosh(2 * j * eta);
    eta1 -= BETA[j - 1] * Math.cos(2 * j * xi) * Math.sinh(2 * j * eta); }
  const chi = Math.asin(Math.sin(xi1) / Math.cosh(eta1));
  let phi = chi; for (let j = 1; j <= 3; j++) phi += DELTA[j - 1] * Math.sin(2 * j * chi);
  return [LON0 + Math.atan2(Math.sinh(eta1), Math.cos(xi1)) / RAD, phi / RAD];
}

// ---- Azimuthal equidistant on a sphere (mean radius), centred on the event: the network view's frame.
// Distances match the ellipsoid to about 0.3 % at 400 km, well under a marker's size on screen.
const R_EARTH = 6371008.8;
export function aeqd(lon0, lat0) {
  const p0 = lat0 * RAD, sp0 = Math.sin(p0), cp0 = Math.cos(p0);
  return {
    fwd(lon, lat) {                                    // -> metres east, north
      const p = lat * RAD, dl = (lon - lon0) * RAD, sp = Math.sin(p), cp = Math.cos(p);
      const c = Math.acos(Math.min(1, sp0 * sp + cp0 * cp * Math.cos(dl)));
      const k = c < 1e-12 ? 1 : c / Math.sin(c);
      return [R_EARTH * k * cp * Math.sin(dl), R_EARTH * k * (cp0 * sp - sp0 * cp * Math.cos(dl))];
    },
    inv(x, y) {                                        // metres east, north -> lon, lat
      const r = Math.hypot(x, y); if (r < 1e-6) return [lon0, lat0];
      const c = r / R_EARTH, sc = Math.sin(c), cc = Math.cos(c);
      const lat = Math.asin(cc * sp0 + y * sc * cp0 / r);
      return [lon0 + Math.atan2(x * sc, r * cp0 * cc - y * sp0 * sc) / RAD, lat / RAD];
    },
  };
}

// ---- Envelopes: 4th-order Butterworth band-pass (high-pass and low-pass, each two biquads), run forward
// and backward (zero phase), then the RMS in 1 s bins times sqrt(2), which equals the mean Hilbert
// envelope for a narrow-band signal. Same band, bin and normalisation as the bundle it replaces.
const Q4 = [0.5411961, 1.3065630];
const TAPER_S = 20;                                    // s at each end of a trace                     // pole-pair Qs of a 4th-order Butterworth
function biquad(type, f0, fs, q) {
  const w = 2 * Math.PI * f0 / fs, cw = Math.cos(w), al = Math.sin(w) / (2 * q), a0 = 1 + al;
  const b = type === "lp" ? [(1 - cw) / 2, 1 - cw, (1 - cw) / 2] : [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2];
  return [b[0] / a0, b[1] / a0, b[2] / a0, -2 * cw / a0, (1 - al) / a0];
}
function runBiquad(c, x, reverse) {
  const [b0, b1, b2, a1, a2] = c; let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  const n = x.length;
  for (let k = 0; k < n; k++) { const i = reverse ? n - 1 - k : k, v = x[i];
    const y = b0 * v + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = v; y2 = y1; y1 = y; x[i] = y; }
}
export function bandpass(x, fs, [f1, f2]) {
  const y = Float64Array.from(x), secs = [];
  for (const q of Q4) { secs.push(biquad("hp", f1, fs, q), biquad("lp", Math.min(f2, 0.45 * fs), fs, q)); }
  for (const c of secs) runBiquad(c, y, false);
  for (const c of secs) runBiquad(c, y, true);
  return y;
}

/**
 * Envelope of one trace at 1 sample/s.
 * counts: Int32Array (fill value -2147483648 marks a gap); fs: Hz; band: [f1, f2] Hz.
 * Returns Float32Array of length floor(counts.length / fs): bin k covers [k, k+1) s from the first sample.
 */
/** Half-cosine ramp of nt samples: 0 at the trace edge, exactly 1 at its inner end. */
export function taper(nt) { return Float64Array.from({ length: nt }, (_, i) => 0.5 - 0.5 * Math.cos(Math.PI * i / (nt - 1))); }

/** Throws unless fs is a whole number of samples per second and the band survives capping at 0.45 fs. */
export function checkRateAndBand(fs, [f1, f2]) {
  if (!(fs > 0) || Math.abs(fs - Math.round(fs)) > 1e-9) throw new RangeError(`fs = ${fs} Hz is not a whole number of samples per second`);
  const hi = Math.min(f2, 0.45 * fs);
  if (!(f1 > 0 && f1 < hi)) throw new RangeError(`band ${f1}-${f2} Hz is empty at fs = ${fs} Hz (upper edge capped at ${0.45 * fs} Hz)`);
}

export function envelope(counts, fs, band) {
  checkRateAndBand(fs, band);
  const n = counts.length; let s = 0, m = 0;
  for (let i = 0; i < n; i++) if (counts[i] !== -2147483648) { s += counts[i]; m++; }
  const mean = m ? s / m : 0, x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = counts[i] === -2147483648 ? 0 : counts[i] - mean;
  // cosine taper over the first and last TAPER_S seconds, so the filter does not ring at the window edges
  const nt = Math.min(Math.round(TAPER_S * fs), n >> 2);
  if (nt > 1) { const w = taper(nt); for (let i = 0; i < nt; i++) { x[i] *= w[i]; x[n - 1 - i] *= w[i]; } }
  const y = bandpass(x, fs, band), step = Math.round(fs), nb = Math.floor(n / step), e = new Float32Array(nb);
  for (let k = 0; k < nb; k++) { let ss = 0; for (let i = k * step; i < (k + 1) * step; i++) ss += y[i] * y[i];
    e[k] = Math.sqrt(2 * ss / step); }
  const edge = Math.ceil(TAPER_S); e.fill(0, 0, edge); e.fill(0, Math.max(0, nb - edge));   // the tapered seconds carry no signal
  return e;
}

/**
 * Scale an envelope to 0-1 by max(99.9th percentile, 10 x median of a pre-event noise window), so noise
 * sits near 0.1 and arrivals stand out; a trace with no clear arrival stays low.
 * noise: [k0, k1) bin indices of the noise window.
 */
export function normalise(e, [k0, k1]) {
  const sorted = Float32Array.from(e).sort(), p999 = sorted[Math.min(sorted.length - 1, Math.floor(0.999 * (sorted.length - 1)))];
  const pre = Float32Array.from(e.subarray(Math.max(0, k0), Math.max(0, k1))).sort();
  const med = pre.length ? pre[pre.length >> 1] : 0, scale = Math.max(p999, 10 * med) || 1;
  const out = new Uint8Array(e.length);
  for (let k = 0; k < e.length; k++) out[k] = Math.round(Math.min(Math.max(e[k] / scale, 0), 1) * 255);
  return out;
}

/** Sentinel-2 scene classes that count as a clear view of the ground (vegetation, bare, water, snow/ice, dark). */
export const SCL_CLEAR = new Set([2, 4, 5, 6, 11]);
export function clearFraction(scl) {
  let c = 0, v = 0; for (const s of scl) { if (s === 0) continue; v++; if (SCL_CLEAR.has(s)) c++; }
  return v ? c / v : 0;
}
