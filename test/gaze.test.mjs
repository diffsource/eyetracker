import test from 'node:test';
import assert from 'node:assert/strict';
import { CALIBRATION_POINTS, GazeModel, OneEuroFilter, extractFeatures, headPose, rejectOutliers, dist } from '../src/gaze.js';

function rng(seed) {
  return () => ((seed = (seed * 1664525 + 1013904223) % 2 ** 32) / 2 ** 32);
}

// Synthetic eye: target (fractions of screen) + small head yaw/pitch -> nonlinear iris offsets, noisy frames.
function features([tx, ty], yaw, pitch, rand) {
  const n = () => (rand() - 0.5) * 0.004;
  const ex = 0.12 * (tx - 0.5) + 0.04 * (tx - 0.5) ** 2 - 0.3 * yaw;
  const ey = 0.06 * (ty - 0.5) + 0.03 * (tx - 0.5) * (ty - 0.5) - 0.3 * pitch;
  const x = new Array(16).fill(0);
  x[0] = ex + n(); x[2] = ex + n(); x[1] = ey + n(); x[3] = ey + n();
  x[4] = 0.3 - 0.1 * (ty - 0.5) + n(); x[5] = x[4] + n();
  x[6] = yaw; x[7] = pitch; x[8] = n(); x[9] = n(); x[10] = n(); x[11] = -45 + n();
  x[12] = 2 * ex + n(); x[13] = 3 * ey + n(); x[14] = 2 * ex + n(); x[15] = 3 * ey + n();
  return x;
}

function session(rand, targets, perPoint = 30) {
  const X = [];
  const Y = [];
  const groups = [];
  targets.forEach((t, g) => {
    const yaw = (rand() - 0.5) * 0.06;
    const pitch = (rand() - 0.5) * 0.06;
    for (let s = 0; s < perPoint; s++) {
      X.push(features(t, yaw, pitch, rand));
      Y.push([t[0] * 1920, t[1] * 1080]);
      groups.push(g);
    }
  });
  return { X, Y, groups };
}

test('model selection: learns the mapping and generalizes to unseen fixations', () => {
  const rand = rng(7);
  const { X, Y, groups } = session(rand, CALIBRATION_POINTS);
  const m = new GazeModel();
  const rep = m.fit(X, Y, groups);
  assert.ok(rep.cvError < 0.05 * 1920, `cv error ${rep.cvError}`);
  const unseen = Array.from({ length: 20 }, () => [0.15 + 0.7 * rand(), 0.15 + 0.7 * rand()]);
  const t = session(rand, unseen, 1);
  const err = t.X.reduce((s, x, n) => s + dist(m.predict(x), t.Y[n]), 0) / t.X.length;
  assert.ok(err < 0.03 * 1920, `test error ${err} (${rep.design}, λ=${rep.lambda})`);
});

test('outliers (saccade frames) are rejected per point', () => {
  const X = Array.from({ length: 20 }, () => new Array(16).fill(0.1));
  X[3] = X[3].map(() => 0.9);
  const keep = rejectOutliers(X.map((x, n) => (n === 3 ? x : x.map((v) => v + n * 1e-4))), new Array(20).fill(0));
  assert.equal(keep[3], false);
  assert.equal(keep.filter(Boolean).length, 19);
});

test('one euro filter converges to a constant', () => {
  const f = new OneEuroFilter();
  f.filter(0, 0);
  let v = 0;
  for (let i = 1; i <= 100; i++) v = f.filter(500, i / 30);
  assert.ok(Math.abs(v - 500) < 1, `got ${v}`);
});

test('head pose: detects matrix packing and extracts yaw', () => {
  const yaw = 0.3;
  const [c, s] = [Math.cos(yaw), Math.sin(yaw)];
  // Rotation about y, translation (1, 2, -40); row-major and column-major packings.
  const Rm = [[c, 0, s], [0, 1, 0], [-s, 0, c]];
  const t = [1, 2, -40];
  const rowMajor = [...Rm[0], t[0], ...Rm[1], t[1], ...Rm[2], t[2], 0, 0, 0, 1];
  const colMajor = [0, 1, 2, 3].flatMap((j) => [0, 1, 2, 3].map((i) => rowMajor[i * 4 + j]));
  for (const data of [rowMajor, colMajor]) {
    const p = headPose({ rows: 4, columns: 4, data });
    assert.ok(Math.abs(p.yaw - yaw) < 1e-9, `yaw ${p.yaw}`);
    assert.ok(Math.abs(p.pitch) < 1e-9 && Math.abs(p.roll) < 1e-9);
    assert.deepEqual(p.t, t);
  }
});

test('features: centered iris ~0, rotation-invariant, closed eyes flagged as blink', () => {
  const make = (angle) => {
    const lm = Array.from({ length: 478 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
    const rot = (x, y) => {
      const [c, s] = [Math.cos(angle), Math.sin(angle)];
      const dx = x - 0.5;
      const dy = y - 0.5;
      return { x: 0.5 + c * dx - s * dy, y: 0.5 + s * dx + c * dy, z: 0 };
    };
    const set = (i, x, y) => (lm[i] = rot(x, y));
    set(33, 0.3, 0.47); set(133, 0.4, 0.47); set(159, 0.35, 0.45); set(145, 0.35, 0.49); set(468, 0.36, 0.47);
    set(362, 0.6, 0.47); set(263, 0.7, 0.47); set(386, 0.65, 0.45); set(374, 0.65, 0.49); set(473, 0.66, 0.47);
    set(234, 0.2, 0.5); set(454, 0.8, 0.5);
    return lm;
  };
  const a = extractFeatures(make(0), { aspect: 1 });
  const b = extractFeatures(make(0.2), { aspect: 1 });
  assert.equal(a.blink, false);
  assert.ok(Math.abs(Math.abs(a.feat[0]) - 0.1) < 1e-9 && Math.abs(a.feat[1]) < 1e-9, `iris ${a.feat.slice(0, 2)}`);
  for (let i = 0; i < 6; i++) assert.ok(Math.abs(a.feat[i] - b.feat[i]) < 1e-9, `feature ${i} changed under roll`);

  const lm = make(0);
  lm[145] = { x: 0.35, y: 0.455, z: 0 };
  lm[374] = { x: 0.65, y: 0.455, z: 0 };
  const c = extractFeatures(lm, { aspect: 1 });
  assert.equal(c.blink, true);
  assert.equal(c.feat, null);
});
