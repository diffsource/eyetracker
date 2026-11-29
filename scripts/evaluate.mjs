// Offline evaluation of saved calibration sessions: node scripts/evaluate.mjs [sessionDir]
// For each session: fit on calibration points, measure error on the separate validation points.
import fs from 'node:fs';
import path from 'node:path';
import { DESIGNS, GazeModel, dist } from '../src/gaze.js';

const dir = process.argv[2] ?? path.join(process.env.APPDATA, 'eyetracker', 'sessions');
const sessions = fs.readdirSync(dir).filter((f) => f.endsWith('.json')).map((f) => ({ f, ...JSON.parse(fs.readFileSync(path.join(dir, f))) }));

function valError(model, s) {
  const errs = s.val.map((v) => {
    const preds = v.samples.map((x) => model.predict(x));
    const mean = [0, 1].map((k) => preds.reduce((a, p) => a + p[k], 0) / preds.length);
    return dist(mean, v.target);
  });
  return errs.reduce((a, b) => a + b, 0) / errs.length;
}

for (const s of sessions) {
  const { X, Y, groups } = s.cal;
  const W = s.screen[0];
  console.log(`\n${s.f}  screen ${s.screen.join('x')}  camera ${s.camera}  samples ${X.length}  saved val error ${s.validationError.toFixed(0)}px`);
  const auto = new GazeModel();
  const rep = auto.fit(X, Y, groups);
  console.log(`  auto (LOPO-CV): ${rep.design} λ=${rep.lambda} cv=${rep.cvError.toFixed(0)} val=${valError(auto, s).toFixed(0)}px (${((valError(auto, s) / W) * 100).toFixed(1)}%)`);
  const holdout = { X: [], Y: [], groups: [] };
  s.val.forEach((v, i) => v.samples.forEach((x) => (holdout.X.push(x), holdout.Y.push(v.target), holdout.groups.push(i))));
  const ho = new GazeModel();
  const hr = ho.fit(X, Y, groups, { holdout });
  console.log(`  auto (holdout, used by app): ${hr.design} λ=${hr.lambda} val=${hr.holdoutError.toFixed(0)}px (${((hr.holdoutError / W) * 100).toFixed(1)}%)`);
  for (const name of Object.keys(DESIGNS)) {
    const row = [];
    for (const lambda of [0.03, 0.1, 0.3, 1, 3]) {
      const m = new GazeModel();
      const r = m.fit(X, Y, groups, { design: name, lambda });
      row.push(`λ${lambda}: cv ${r.cvError.toFixed(0)} val ${valError(m, s).toFixed(0)}`);
    }
    console.log(`  ${name.padEnd(26)} ${row.join(' | ')}`);
  }
}

// Cross-session: train on one session, test on the other's validation points (head moved in between).
for (const a of sessions)
  for (const b of sessions) {
    if (a === b || a.screen.join() !== b.screen.join()) continue;
    const m = new GazeModel();
    m.fit(a.cal.X, a.cal.Y, a.cal.groups);
    console.log(`\ntrain ${a.f} -> test ${b.f}: ${valError(m, b).toFixed(0)}px`);
  }
