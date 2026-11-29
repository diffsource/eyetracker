// Pure gaze math: feature extraction, ridge-regression model with cross-validated model selection,
// One Euro filter. No DOM access, so it runs in the renderer and in `node --test`.

const L = { outer: 33, inner: 133, top: 159, bottom: 145, iris: 468 };
const R = { outer: 263, inner: 362, top: 386, bottom: 374, iris: 473 };
export const BLINK_THRESHOLD = 0.18;

// Feature vector layout. 16+ are derived both-eye averages (see withDerived).
export const F = {
  eye: [0, 1, 2, 3], lids: [4, 5], head: [6, 7, 8, 9, 10, 11], blend: [12, 13, 14, 15],
  avg: [16, 17], lidAvg: [18], blendAvg: [19, 20],
};

// Both eyes' frames point toward the nose, so the right eye's axes are flipped: average with a minus sign.
export function withDerived(x) {
  if (x.length > 16) return x;
  return [...x, (x[0] - x[2]) / 2, (x[1] - x[3]) / 2, (x[4] + x[5]) / 2, (x[12] + x[14]) / 2, (x[13] + x[15]) / 2];
}

// Iris position in the eye's own coordinate frame (corner-to-corner axis), so head roll does not shift it.
function eye(lm, e, aspect) {
  const P = (i) => [lm[i].x * aspect, lm[i].y];
  const [o, n, t, b, iris] = [P(e.outer), P(e.inner), P(e.top), P(e.bottom), P(e.iris)];
  const w = Math.max(Math.hypot(n[0] - o[0], n[1] - o[1]), 1e-6);
  const u = [(n[0] - o[0]) / w, (n[1] - o[1]) / w];
  const v = [-u[1], u[0]];
  const c = [(o[0] + n[0]) / 2, (o[1] + n[1]) / 2];
  const d = [iris[0] - c[0], iris[1] - c[1]];
  return {
    x: (d[0] * u[0] + d[1] * u[1]) / w,
    y: (d[0] * v[0] + d[1] * v[1]) / w,
    open: Math.hypot(b[0] - t[0], b[1] - t[1]) / w,
  };
}

// 4x4 face pose matrix; the packing order is not documented, so detect where the translation sits.
export function headPose(m) {
  const a = m.data;
  const rowMajor = Math.abs(a[3]) + Math.abs(a[7]) + Math.abs(a[11]) > Math.abs(a[12]) + Math.abs(a[13]) + Math.abs(a[14]);
  const r = (i, j) => (rowMajor ? a[i * 4 + j] : a[j * 4 + i]);
  const t = rowMajor ? [a[3], a[7], a[11]] : [a[12], a[13], a[14]];
  return {
    yaw: Math.asin(Math.max(-1, Math.min(1, -r(2, 0)))),
    pitch: Math.atan2(r(2, 1), r(2, 2)),
    roll: Math.atan2(r(1, 0), r(0, 0)),
    t,
  };
}

function blendSignals(blend) {
  if (!blend) return [0, 0, 0, 0];
  const s = Object.fromEntries(blend.categories.map((c) => [c.categoryName, c.score]));
  const g = (k) => s[k] ?? 0;
  return [
    g('eyeLookOutLeft') - g('eyeLookInLeft'),
    g('eyeLookUpLeft') - g('eyeLookDownLeft'),
    g('eyeLookInRight') - g('eyeLookOutRight'),
    g('eyeLookUpRight') - g('eyeLookDownRight'),
  ];
}

// lm: 478 normalized landmarks; opts.matrix: face pose matrix; opts.blend: blendshapes; opts.aspect: width/height.
// Returns quality info always; `feat` is null while blinking.
export function extractFeatures(lm, { matrix = null, blend = null, aspect = 16 / 9 } = {}) {
  const l = eye(lm, L, aspect);
  const r = eye(lm, R, aspect);
  const faceW = Math.hypot(lm[234].x - lm[454].x, lm[234].y - lm[454].y);
  const nose = { x: lm[1].x, y: lm[1].y };
  const pose = matrix ? headPose(matrix) : null;
  // Without a pose matrix fall back to 2D proxies for head position.
  const head = pose ? [pose.yaw, pose.pitch, pose.roll, ...pose.t] : [0, 0, 0, nose.x, nose.y, faceW];
  const blink = l.open < BLINK_THRESHOLD && r.open < BLINK_THRESHOLD;
  return {
    feat: blink ? null : withDerived([l.x, l.y, r.x, r.y, l.open, r.open, ...head, ...blendSignals(blend)]),
    open: Math.min(l.open, r.open),
    faceW,
    nose,
    blink,
  };
}

// ---------- Model ----------

// Candidate designs: which features get quadratic terms, which linear, which pairwise products.
// Picked from offline evaluation of real sessions (scripts/evaluate.mjs); richer designs overfit 13 points.
export const DESIGNS = {
  'eye²+head': { poly: F.eye, lin: [...F.lids, ...F.head], cross: [] },
  'avg²+head': { poly: F.avg, lin: [...F.lidAvg, ...F.head], cross: [] },
  'avg²+blend+head': { poly: F.avg, lin: [...F.lidAvg, ...F.blendAvg, ...F.head], cross: [] },
  'linear': { poly: [], lin: [...F.avg, ...F.lidAvg, ...F.blendAvg, ...F.head], cross: [] },
};
const LAMBDAS = [0.03, 0.1, 0.3, 1, 3];
const HEAD_MARGIN = 0.1; // head features are clamped to the calibrated range ± 10 %

function expand(x, d) {
  const out = [1];
  for (const i of d.poly) out.push(x[i]);
  for (let a = 0; a < d.poly.length; a++)
    for (let b = a; b < d.poly.length; b++) out.push(x[d.poly[a]] * x[d.poly[b]]);
  for (const i of d.lin) out.push(x[i]);
  for (const [i, j] of d.cross) out.push(x[i] * x[j]);
  return out;
}

// Solves A·W = B (A: n×n, B: n×k) by Gauss-Jordan elimination with partial pivoting.
function solve(A, B) {
  const n = A.length;
  const M = A.map((row, i) => [...row, ...B[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    const d = M[c][c];
    if (Math.abs(d) < 1e-12) throw new Error('singular matrix');
    for (let k = c; k < M[c].length; k++) M[c][k] /= d;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = M[r][c];
      if (f) for (let k = c; k < M[r].length; k++) M[r][k] -= f * M[c][k];
    }
  }
  return M.map((row) => row.slice(n));
}

const zeros = (r, c) => Array.from({ length: r }, () => new Array(c).fill(0));

// Weighted normal equations per group: G = Σ w φφᵀ, B = Σ w φ yᵀ.
function gram(Phi, Y, w, idx, p) {
  const G = zeros(p, p);
  const B = zeros(p, 2);
  for (const n of idx) {
    const f = Phi[n];
    for (let i = 0; i < p; i++) {
      const wi = w[n] * f[i];
      for (let j = i; j < p; j++) G[i][j] += wi * f[j];
      B[i][0] += wi * Y[n][0];
      B[i][1] += wi * Y[n][1];
    }
  }
  for (let i = 0; i < p; i++) for (let j = 0; j < i; j++) G[i][j] = G[j][i];
  return { G, B };
}

function ridge(G, B, lambda) {
  const A = G.map((row, i) => row.map((v, j) => v + (i === j && i > 0 ? lambda : 0))); // intercept unpenalized
  return solve(A, B);
}

const apply = (phi, W) => [0, 1].map((k) => phi.reduce((s, v, i) => s + v * W[i][k], 0));

export function dist(a, b) {
  return Math.hypot(a[0] - b[0], a[1] - b[1]);
}

function median(a) {
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

// Drops samples whose eye features are far from the group's median (saccades, half blinks).
export function rejectOutliers(X, groups) {
  const keep = new Array(X.length).fill(true);
  for (const g of new Set(groups)) {
    const idx = groups.flatMap((v, n) => (v === g ? [n] : []));
    for (const f of F.eye) {
      const vals = idx.map((n) => X[n][f]);
      const med = median(vals);
      const mad = median(vals.map((v) => Math.abs(v - med))) * 1.4826 + 1e-4;
      idx.forEach((n, k) => Math.abs(vals[k] - med) > 3 * mad && (keep[n] = false));
    }
    // Keep everything if rejection would leave too little for this point.
    if (idx.filter((n) => keep[n]).length < idx.length / 2) idx.forEach((n) => (keep[n] = true));
  }
  return keep;
}

// Mean prediction per held-out point vs its target, averaged over points (px).
function holdoutError(predict, H) {
  const ids = [...new Set(H.groups)];
  const errs = ids.map((g) => {
    const idx = H.groups.flatMap((v, n) => (v === g ? [n] : []));
    const preds = idx.map((n) => predict(H.X[n]));
    const mean = [0, 1].map((k) => preds.reduce((s, p) => s + p[k], 0) / preds.length);
    return dist(mean, H.Y[idx[0]]);
  });
  return errs.reduce((a, b) => a + b, 0) / errs.length;
}

export class GazeModel {
  // X: samples × features, Y: samples × 2 (screen px), groups: calibration point id per sample.
  // Picks design and ridge strength: by error on `holdout` points ({X, Y, groups}) if given — offline
  // this matched real accuracy far better — else by leave-one-point-out cross-validation. Returns a report.
  fit(X, Y, groups, { design = null, lambda = null, holdout = null } = {}) {
    X = X.map(withDerived);
    if (holdout) holdout = { ...holdout, X: holdout.X.map(withDerived) };
    const keep = rejectOutliers(X, groups);
    const idx = X.flatMap((_, n) => (keep[n] ? [n] : []));
    const Xk = idx.map((n) => X[n]);
    const Yk = idx.map((n) => Y[n]);
    const Gk = idx.map((n) => groups[n]);

    const d = X[0].length;
    this.mean = Array.from({ length: d }, (_, j) => Xk.reduce((s, x) => s + x[j], 0) / Xk.length);
    this.std = this.mean.map((m, j) => {
      const s = Math.sqrt(Xk.reduce((a, x) => a + (x[j] - m) ** 2, 0) / Xk.length);
      return s < 1e-8 ? 1 : s;
    });
    this.lo = this.mean.map((_, j) => Math.min(...Xk.map((x) => x[j])));
    this.hi = this.mean.map((_, j) => Math.max(...Xk.map((x) => x[j])));
    const Xn = Xk.map((x) => this.#norm(x));

    // Every calibration point counts equally, however many frames it got.
    const ids = [...new Set(Gk)];
    const count = Object.fromEntries(ids.map((g) => [g, Gk.filter((v) => v === g).length]));
    const w = Gk.map((g) => 1 / count[g]);
    const members = Object.fromEntries(ids.map((g) => [g, Gk.flatMap((v, n) => (v === g ? [n] : []))]));

    const designs = design ? { [design]: DESIGNS[design] } : DESIGNS;
    const lambdas = lambda !== null ? [lambda] : LAMBDAS;
    let best = null;
    for (const [name, des] of Object.entries(designs)) {
      const Phi = Xn.map((x) => expand(x, des));
      const p = Phi[0].length;
      const per = Object.fromEntries(ids.map((g) => [g, gram(Phi, Yk, w, members[g], p)]));
      const total = gram(Phi, Yk, w, Xn.map((_, n) => n), p);
      for (const lam of lambdas) {
        let cv = 0;
        if (holdout) {
          const W = ridge(total.G, total.B, lam);
          cv = holdoutError((x) => apply(expand(this.#norm(this.#clampHead(x)), des), W), holdout);
        } else if (ids.length > 2) {
          for (const g of ids) {
            const G = total.G.map((row, i) => row.map((v, j) => v - per[g].G[i][j]));
            const B = total.B.map((row, i) => row.map((v, k) => v - per[g].B[i][k]));
            const W = ridge(G, B, lam);
            cv += members[g].reduce((s, n) => s + dist(apply(Phi[n], W), Yk[n]), 0) / members[g].length;
          }
          cv /= ids.length;
        }
        if (!best || cv < best.cv) best = { name, des, lam, cv, total };
      }
    }
    this.design = best.des;
    this.W = ridge(best.total.G, best.total.B, best.lam);
    const train = Xk.reduce((s, x, n) => s + dist(this.predict(x), Yk[n]), 0) / Xk.length;
    this.report = {
      design: best.name, lambda: best.lam, trainError: train, kept: idx.length, total: X.length,
      ...(holdout ? { holdoutError: best.cv } : { cvError: best.cv }),
    };
    return this.report;
  }

  predict(x) {
    return apply(expand(this.#norm(this.#clampHead(withDerived(x))), this.design), this.W);
  }

  // How far the head is outside the calibrated range: 1 = 0.1 rad (~6°) rotation or 3 cm shift; 0 = inside.
  headDeviation(x) {
    return Math.max(
      ...F.head.map((j, k) => Math.max(this.lo[j] - x[j], x[j] - this.hi[j], 0) / (k < 3 ? 0.1 : 3)),
    );
  }

  // Linear head terms extrapolate wildly when the user sits differently than during calibration.
  #clampHead(x) {
    return x.map((v, j) => {
      if (j < F.head[0] || j > F.head.at(-1)) return v;
      const m = HEAD_MARGIN * (this.hi[j] - this.lo[j]);
      return Math.min(this.hi[j] + m, Math.max(this.lo[j] - m, v));
    });
  }

  #norm(x) {
    return x.map((v, j) => (v - this.mean[j]) / this.std[j]);
  }
}

export class OneEuroFilter {
  constructor(minCutoff = 1.0, beta = 0.007, dCutoff = 1.0) {
    Object.assign(this, { minCutoff, beta, dCutoff, x: null, dx: 0, t: null });
  }

  static #alpha(te, cutoff) {
    const r = 2 * Math.PI * cutoff * te;
    return r / (r + 1);
  }

  // t in seconds
  filter(x, t) {
    if (this.t === null) {
      Object.assign(this, { x, dx: 0, t });
      return x;
    }
    const te = Math.max(t - this.t, 1e-4);
    const ad = OneEuroFilter.#alpha(te, this.dCutoff);
    this.dx = ad * ((x - this.x) / te) + (1 - ad) * this.dx;
    const a = OneEuroFilter.#alpha(te, this.minCutoff + this.beta * Math.abs(this.dx));
    this.x = a * x + (1 - a) * this.x;
    this.t = t;
    return this.x;
  }
}

// Points as fractions of the screen: 3×3 grid plus 4 inner points.
export const CALIBRATION_POINTS = [
  ...[0.08, 0.5, 0.92].flatMap((y) => [0.08, 0.5, 0.92].map((x) => [x, y])),
  [0.29, 0.29], [0.71, 0.29], [0.29, 0.71], [0.71, 0.71],
];
export const VALIDATION_POINTS = [
  [0.3, 0.5],
  [0.7, 0.5],
  [0.5, 0.25],
  [0.5, 0.75],
  [0.15, 0.15],
];
