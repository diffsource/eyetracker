import { FaceLandmarker, FilesetResolver } from '../node_modules/@mediapipe/tasks-vision/vision_bundle.mjs';
import { CALIBRATION_POINTS, GazeModel, OneEuroFilter, VALIDATION_POINTS, dist, extractFeatures } from './gaze.js';

const $ = (id) => document.getElementById(id);
const video = $('video');
const preview = $('preview');
const pctx = preview.getContext('2d');
const lumaCtx = new OffscreenCanvas(64, 36).getContext('2d', { willReadFrequently: true });
const stage = $('stage');
const sctx = $('stageCanvas').getContext('2d');
const RING = 2 * Math.PI * 44;
const EYE_L = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
const EYE_R = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
const CANCEL = Symbol('cancel');

const state = {
  landmarker: null,
  stream: null,
  error: null, // sticky banner text
  info: { lm: null, feat: null },
  light: null,
  fps: 0,
  model: null,
  screen: null,
  fx: null,
  fy: null,
  busy: false,
  cancel: false,
  testView: false,
  overlay: false,
};

// ---------- UI helpers ----------

function banner(text, kind = 'info') {
  const b = $('banner');
  b.className = `banner ${text ? kind : 'hidden'}`;
  b.textContent = text || '';
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const mean = (pts) => [0, 1].map((k) => pts.reduce((s, p) => s + p[k], 0) / pts.length);

function updateButtons() {
  const ready = !!(state.landmarker && state.stream) && !state.busy;
  $('calibrate').disabled = !ready;
  $('overlay').disabled = !state.model;
  $('testView').disabled = !state.model || state.busy;
  $('overlay').textContent = state.overlay ? 'Desktop-Overlay aus' : 'Desktop-Overlay an';
}

// ---------- Camera ----------

const BLOCKED = Symbol('blocked');
let blockedRetry = 0;

async function blockedMessage() {
  const { inUse, running } = await window.api.cameraUsers();
  const auto = 'Sobald sie frei ist, verbindet sich der Eyetracker automatisch.';
  if (inUse.length) return `Die Kamera wird gerade benutzt von: ${inUse.join(', ')}. Schließe das Programm. ${auto}`;
  if (running.length)
    return `Die Kamera ist von einem anderen Programm belegt. Laufende Programme, die die Kamera nutzen können: ${running.join(', ')}. Schließe sie nacheinander. ${auto}`;
  return `Die Kamera ist von einem anderen Programm belegt, es ließ sich aber nicht ermitteln, von welchem. ${auto}`;
}

function cameraError(e) {
  switch (e.name) {
    case 'NotAllowedError':
      return 'Kamerazugriff verweigert. Prüfe Windows-Einstellungen › Datenschutz › Kamera („Desktop-Apps Zugriff erlauben“).';
    case 'NotReadableError':
    case 'AbortError':
      return BLOCKED;
    case 'NotFoundError':
    case 'OverconstrainedError':
      return 'Diese Kamera wurde nicht gefunden. Wähle oben eine andere.';
    default:
      return `Kamera-Fehler: ${e.name}: ${e.message}`;
  }
}

async function startCamera(deviceId) {
  state.stream?.getTracks().forEach((t) => t.stop());
  state.stream = null;
  updateButtons();
  const constraints = {
    width: { ideal: 1280 },
    height: { ideal: 720 },
    frameRate: { ideal: 30 },
    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
  };
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: constraints, audio: false });
    video.srcObject = stream;
    await video.play();
    state.stream = stream;
    state.error = null;
    const track = stream.getVideoTracks()[0];
    track.onended = () => {
      state.stream = null;
      state.error = 'Die Kamera wurde getrennt. Schließe sie wieder an oder wähle oben eine andere.';
      updateButtons();
    };
    const id = track.getSettings().deviceId;
    localStorage.setItem('cameraId', id);
    updateButtons();
    return id;
  } catch (e) {
    const err = cameraError(e);
    state.error = err === BLOCKED ? await blockedMessage() : err;
    if (err === BLOCKED && !blockedRetry) {
      // Retry until the other app releases the camera.
      blockedRetry = setTimeout(async () => {
        blockedRetry = 0;
        if (state.stream) return;
        const id = await startCamera($('camera').value || deviceId);
        if (id) await refreshCameraList(id);
      }, 3000);
    }
    updateButtons();
    return null;
  }
}

async function refreshCameraList(activeId) {
  const sel = $('camera');
  const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
  sel.replaceChildren(...cams.map((c, i) => new Option(c.label || `Kamera ${i + 1}`, c.deviceId)));
  if (!cams.length) {
    sel.add(new Option('Keine Kamera gefunden', ''));
    sel.disabled = true;
    return;
  }
  sel.disabled = false;
  if (activeId) sel.value = activeId;
}

$('camera').addEventListener('change', async (e) => {
  const id = await startCamera(e.target.value);
  if (state.model) {
    state.model = null;
    setOverlay(false);
    $('accuracy').textContent = 'Kamera gewechselt – bitte neu kalibrieren.';
    updateButtons();
  }
  if (id) await refreshCameraList(id);
});

navigator.mediaDevices.addEventListener('devicechange', () =>
  refreshCameraList(state.stream?.getVideoTracks()[0].getSettings().deviceId),
);

// ---------- Face landmarker ----------

async function loadLandmarker() {
  const fileset = await FilesetResolver.forVisionTasks(
    new URL('../node_modules/@mediapipe/tasks-vision/wasm', import.meta.url).href,
  );
  const opts = (delegate) => ({
    baseOptions: { modelAssetPath: new URL('../models/face_landmarker.task', import.meta.url).href, delegate },
    runningMode: 'VIDEO',
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  try {
    return await FaceLandmarker.createFromOptions(fileset, opts('GPU'));
  } catch (e) {
    console.warn('GPU delegate failed, falling back to CPU', e);
    return FaceLandmarker.createFromOptions(fileset, opts('CPU'));
  }
}

// ---------- Frame loop ----------

let lastVideoTime = -1;
let lastTs = 0;
let frameWaiters = [];
let fpsCount = 0;
let fpsT0 = performance.now();
let lastChecks = 0;

function measureLight() {
  lumaCtx.drawImage(video, 0, 0, 64, 36);
  const d = lumaCtx.getImageData(0, 0, 64, 36).data;
  let s = 0;
  let s2 = 0;
  for (let i = 0; i < d.length; i += 4) {
    const y = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
    s += y;
    s2 += y * y;
  }
  const n = d.length / 4;
  state.light = { mean: s / n, std: Math.sqrt(Math.max(0, s2 / n - (s / n) ** 2)) };
}

// setInterval instead of requestAnimationFrame so tracking keeps running while the window is minimized.
function tick() {
  if (!state.landmarker || !state.stream || video.readyState < 2 || video.currentTime === lastVideoTime) return;
  lastVideoTime = video.currentTime;
  const ts = Math.max(performance.now(), lastTs + 1);
  lastTs = ts;
  const res = state.landmarker.detectForVideo(video, ts);
  const lm = res.faceLandmarks?.[0] ?? null;
  const info = lm
    ? {
        lm,
        ...extractFeatures(lm, {
          matrix: res.facialTransformationMatrixes?.[0],
          blend: res.faceBlendshapes?.[0],
          aspect: video.videoWidth / video.videoHeight,
        }),
      }
    : { lm: null, feat: null };
  info.t = ts / 1000;
  state.info = info;

  fpsCount++;
  if (fpsCount % 10 === 1) measureLight();
  if (ts - fpsT0 >= 1000) {
    state.fps = Math.round((fpsCount * 1000) / (ts - fpsT0));
    fpsCount = 0;
    fpsT0 = ts;
    $('fps').textContent = `${state.fps} FPS`;
  }

  const checks = evaluate(info);
  drawPreview(info, checks);
  if (ts - lastChecks > 250) {
    lastChecks = ts;
    renderChecks(checks);
  }
  if (state.model && !state.busy) track(info);
  frameWaiters.splice(0).forEach((resolve) => resolve(info));
}

const nextFrame = () => new Promise((resolve) => frameWaiters.push(resolve));

// ---------- Feedback ----------

function evaluate(info) {
  const c = [];
  const add = (label, status, hint) => c.push({ label, status, hint });

  if (!state.stream) add('Kamera', 'bad', 'Keine Kamera aktiv');
  else if (state.fps && state.fps < 15) add('Kamera', 'warn', `${state.fps} Bilder/s – mehr Licht erhöht oft die Bildrate`);
  else add('Kamera', 'ok', `${video.videoWidth}×${video.videoHeight}`);

  const L = state.light;
  if (!L) add('Licht', 'pending', '–');
  else if (L.mean < 45) add('Licht', 'bad', 'Zu dunkel – Licht von vorne einschalten');
  else if (L.std < 15) add('Licht', 'bad', 'Kaum Kontrast – ist die Kamera abgedeckt oder die Linse verschmutzt?');
  else if (L.mean < 75) add('Licht', 'warn', 'Etwas dunkel – mehr Licht verbessert die Genauigkeit');
  else if (L.mean > 210) add('Licht', 'warn', 'Überbelichtet – Gegenlicht (Fenster hinter dir) vermeiden');
  else add('Licht', 'ok', 'Gut');

  if (!info.lm) {
    add('Gesicht', 'bad', 'Nicht erkannt – setz dich mittig vor die Kamera und schau hinein');
    for (const l of ['Abstand', 'Position', 'Augen']) add(l, 'pending', '–');
    return c;
  }
  add('Gesicht', 'ok', 'Erkannt');

  if (info.faceW < 0.13) add('Abstand', 'warn', 'Zu weit weg – näher an die Kamera (ca. 40–70 cm)');
  else if (info.faceW > 0.5) add('Abstand', 'warn', 'Zu nah – etwas zurücklehnen');
  else add('Abstand', 'ok', 'Gut');

  const { x, y } = info.nose;
  if (x < 0.3 || x > 0.7 || y < 0.25 || y > 0.75) add('Position', 'warn', 'Kopf Richtung Bildmitte bewegen');
  else add('Position', 'ok', 'Mittig');

  if (info.blink) add('Augen', 'warn', 'Geschlossen');
  else if (info.open < 0.2) add('Augen', 'warn', 'Kaum sichtbar – Kopf leicht anheben, Brillenspiegelung vermeiden');
  else add('Augen', 'ok', 'Offen, Iris erkannt');

  if (state.model && info.feat) {
    if (state.model.headDeviation(info.feat) > 1)
      add('Kopfhaltung', 'warn', 'Anders als beim Kalibrieren – zurück in die alte Position oder neu kalibrieren');
    else add('Kopfhaltung', 'ok', 'Wie beim Kalibrieren');
  }
  return c;
}

function renderChecks(checks) {
  $('checks').replaceChildren(
    ...checks.map(({ label, status, hint }) => {
      const li = document.createElement('li');
      li.className = status;
      li.innerHTML = '<span class="dot"></span><span class="label"></span><span class="hint"></span>';
      li.querySelector('.label').textContent = label;
      li.querySelector('.hint').textContent = hint;
      return li;
    }),
  );
  const problem = checks.find((c) => c.status === 'bad') || checks.find((c) => c.status === 'warn');
  $('previewHint').textContent = problem && problem.status === 'bad' ? problem.hint : '';
  if (state.busy) return;
  if (state.error) banner(state.error, 'error');
  else if (!state.landmarker) banner('Lade Gesichtserkennung…', 'info');
  else if (problem) banner(`${problem.label}: ${problem.hint}`, problem.status === 'bad' ? 'error' : 'warn');
  else if (!state.model) banner('Alles bereit – klicke auf „Kalibrieren“.', 'ok');
  else banner(null);
}

function drawPreview(info, checks) {
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (preview.width !== w || preview.height !== h) Object.assign(preview, { width: w, height: h });
  pctx.save();
  pctx.translate(w, 0);
  pctx.scale(-1, 1); // mirror, so moving left moves left
  pctx.drawImage(video, 0, 0, w, h);
  if (info.lm) {
    const P = (i) => [info.lm[i].x * w, info.lm[i].y * h];
    const allOk = checks.every((c) => c.status === 'ok');
    const color = allOk ? '#3ccf7f' : '#f2b84b';
    let [x0, y0, x1, y1] = [w, h, 0, 0];
    for (const p of info.lm) {
      x0 = Math.min(x0, p.x * w);
      y0 = Math.min(y0, p.y * h);
      x1 = Math.max(x1, p.x * w);
      y1 = Math.max(y1, p.y * h);
    }
    pctx.lineWidth = Math.max(2, w / 500);
    pctx.strokeStyle = color;
    pctx.strokeRect(x0, y0, x1 - x0, y1 - y0);
    pctx.strokeStyle = 'rgba(255,255,255,.7)';
    for (const ring of [EYE_L, EYE_R]) {
      pctx.beginPath();
      ring.forEach((i, k) => pctx[k ? 'lineTo' : 'moveTo'](...P(i)));
      pctx.closePath();
      pctx.stroke();
    }
    pctx.strokeStyle = info.blink ? '#ef5b5b' : color;
    pctx.fillStyle = pctx.strokeStyle;
    for (const [c, edge] of [[468, 469], [473, 474]]) {
      const [cx, cy] = P(c);
      const r = Math.hypot(cx - P(edge)[0], cy - P(edge)[1]);
      pctx.beginPath();
      pctx.arc(cx, cy, r, 0, 2 * Math.PI);
      pctx.stroke();
      pctx.beginPath();
      pctx.arc(cx, cy, Math.max(2, r / 4), 0, 2 * Math.PI);
      pctx.fill();
    }
  }
  pctx.restore();
}

// ---------- Tracking ----------

function track(info) {
  const { w, h } = state.screen;
  if (!info.feat) {
    if (!info.lm) {
      $('miniDot').classList.add('hidden');
      if (state.overlay) window.api.sendGaze(null);
    }
    return; // blink: keep last point
  }
  const [px, py] = state.model.predict(info.feat);
  const gx = clamp(state.fx.filter(px, info.t), 0, w);
  const gy = clamp(state.fy.filter(py, info.t), 0, h);
  const dot = $('miniDot');
  dot.classList.remove('hidden');
  dot.style.left = `${(gx / w) * 100}%`;
  dot.style.top = `${(gy / h) * 100}%`;
  if (state.overlay) window.api.sendGaze([gx, gy]);
  if (state.testView) drawTestView(gx, gy);
}

function resetFilters() {
  state.fx = new OneEuroFilter(1.0, 0.007);
  state.fy = new OneEuroFilter(1.0, 0.007);
}

function setOverlay(on) {
  state.overlay = on;
  window.api.setOverlay(on);
  updateButtons();
}

$('overlay').addEventListener('click', () => setOverlay(!state.overlay));
window.api.onOverlayClosed(() => {
  state.overlay = false;
  updateButtons();
});

function drawTestView(gx, gy) {
  const { width: W, height: H } = sctx.canvas;
  sctx.clearRect(0, 0, W, H);
  sctx.fillStyle = 'rgba(255,255,255,.18)';
  for (const fy of [0.1, 0.3, 0.5, 0.7, 0.9]) {
    for (const fx of [0.1, 0.3, 0.5, 0.7, 0.9]) {
      sctx.beginPath();
      sctx.arc(fx * W, fy * H, 6, 0, 2 * Math.PI);
      sctx.fill();
    }
  }
  sctx.strokeStyle = '#3ccf7f';
  sctx.fillStyle = 'rgba(60,207,127,.25)';
  sctx.lineWidth = 3;
  sctx.beginPath();
  sctx.arc(gx, gy, 22, 0, 2 * Math.PI);
  sctx.fill();
  sctx.stroke();
}

async function openStage() {
  state.busy = true;
  state.cancel = false;
  updateButtons();
  await window.api.setFullscreen(true);
  stage.classList.remove('hidden', 'show-cursor');
  Object.assign(sctx.canvas, { width: innerWidth, height: innerHeight });
  sctx.clearRect(0, 0, innerWidth, innerHeight);
  return [innerWidth, innerHeight];
}

async function closeStage() {
  for (const id of ['target', 'result', 'stageWarn']) $(id).classList.add('hidden');
  $('stageMsg').textContent = '';
  stage.classList.add('hidden');
  state.testView = false;
  await window.api.setFullscreen(false);
  state.busy = false;
  updateButtons();
}

$('testView').addEventListener('click', async () => {
  await openStage();
  $('stageMsg').textContent = 'Vollbild-Test: schau auf die Punkte und prüf, ob der grüne Kreis folgt. Esc beendet.';
  state.busy = false; // keep tracking running
  state.testView = true;
  resetFilters();
});

// ---------- Calibration ----------

function checkCancel() {
  if (state.cancel) throw CANCEL;
}

function shuffle(a) {
  const b = [...a];
  for (let i = b.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [b[i], b[j]] = [b[j], b[i]];
  }
  return b;
}

// Shows a target and collects `ms` worth of frames with valid eye features (pauses while the face is lost).
async function collect([x, y], ms, settleMs) {
  const target = $('target');
  const ring = $('ring');
  const warn = $('stageWarn');
  target.style.left = `${x}px`;
  target.style.top = `${y}px`;
  ring.style.strokeDashoffset = RING;
  target.classList.add('settle');
  target.classList.remove('hidden');
  await sleep(settleMs);
  checkCancel();
  target.classList.remove('settle');

  const samples = [];
  let done = 0;
  let last = performance.now();
  let lostSince = null;
  while (done < ms) {
    const info = await nextFrame();
    checkCancel();
    const now = performance.now();
    const dt = Math.min(now - last, 100);
    last = now;
    if (info.feat) {
      samples.push(info.feat);
      done += dt;
      lostSince = null;
      warn.classList.add('hidden');
    } else if (!info.lm) {
      lostSince ??= now;
      if (now - lostSince > 300) {
        warn.textContent = 'Kein Gesicht erkannt – Kopf ins Kamerabild, dann geht es automatisch weiter';
        warn.classList.remove('hidden');
      }
    }
    ring.style.strokeDashoffset = RING * (1 - Math.min(1, done / ms));
  }
  return samples;
}

function showResult(val, err, W, H, report) {
  $('target').classList.add('hidden');
  $('stageMsg').textContent = '';
  sctx.clearRect(0, 0, W, H);
  sctx.lineWidth = 2;
  for (const { target, pred } of val) {
    sctx.strokeStyle = 'rgba(255,255,255,.35)';
    sctx.beginPath();
    sctx.moveTo(...target);
    sctx.lineTo(...pred);
    sctx.stroke();
    sctx.strokeStyle = '#fff';
    sctx.beginPath();
    sctx.arc(...target, 14, 0, 2 * Math.PI);
    sctx.stroke();
    sctx.fillStyle = dist(target, pred) < 0.05 * W ? '#3ccf7f' : dist(target, pred) < 0.1 * W ? '#f2b84b' : '#ef5b5b';
    sctx.beginPath();
    sctx.arc(...pred, 8, 0, 2 * Math.PI);
    sctx.fill();
  }
  const pct = (err / W) * 100;
  const [title, tip] =
    pct < 5
      ? ['Gute Genauigkeit', '']
      : pct < 10
        ? ['Brauchbare Genauigkeit', 'Tipp: Kopf ruhiger halten und mehr Licht von vorne.']
        : ['Ungenau', 'Tipp: mehr Licht von vorne, näher an die Kamera, Kopf ruhig halten, Brillenspiegelung vermeiden – dann wiederholen.'];
  $('resultTitle').textContent = title;
  $('resultText').textContent =
    `Mittlere Abweichung: ${Math.round(err)} px (${pct.toFixed(1)} % der Bildschirmbreite). ` +
    `Weiß = Zielpunkt, farbig = geschätzter Blick. ${tip} ` +
    `(Modell „${report.design}“, ${report.kept} von ${report.total} Bildern genutzt)`;
  $('result').classList.remove('hidden');
  stage.classList.add('show-cursor');
  return new Promise((resolve) => {
    const done = (choice) => () => {
      $('result').classList.add('hidden');
      stage.classList.remove('show-cursor');
      resolve(choice);
    };
    $('accept').onclick = done('accept');
    $('retry').onclick = done('retry');
    $('cancel').onclick = done('cancel');
    state.onResultCancel = done('cancel');
  });
}

async function runCalibration() {
  const [W, H] = await openStage();
  try {
    for (;;) {
      sctx.clearRect(0, 0, W, H);
      const X = [];
      const Y = [];
      const groups = [];
      const pts = shuffle(CALIBRATION_POINTS);
      for (const [i, [fx, fy]] of pts.entries()) {
        $('stageMsg').textContent = `Kalibrierung – Punkt ${i + 1} von ${pts.length}: schau auf den Punkt, bis der Ring voll ist`;
        const p = [fx * W, fy * H];
        for (const f of await collect(p, 1200, 900)) {
          X.push(f);
          Y.push(p);
          groups.push(i);
        }
      }
      const val = [];
      for (const [i, [fx, fy]] of VALIDATION_POINTS.entries()) {
        $('stageMsg').textContent = `Überprüfung – Punkt ${i + 1} von ${VALIDATION_POINTS.length}`;
        const target = [fx * W, fy * H];
        val.push({ target, samples: await collect(target, 900, 800) });
      }
      $('stageMsg').textContent = 'Berechne Modell…';
      await sleep(30); // let the message paint before the fit blocks the thread
      // The validation points pick the model variant; their error is therefore slightly optimistic.
      const holdout = { X: [], Y: [], groups: [] };
      val.forEach((v, i) => v.samples.forEach((f) => (holdout.X.push(f), holdout.Y.push(v.target), holdout.groups.push(i))));
      const model = new GazeModel();
      const report = model.fit(X, Y, groups, { holdout });
      for (const v of val) v.pred = mean(v.samples.map((f) => model.predict(f)));
      const err = report.holdoutError;

      window.api.saveSession({
        date: new Date().toISOString(),
        screen: [W, H],
        camera: $('camera').selectedOptions[0]?.text,
        report,
        validationError: err,
        cal: { X, Y, groups },
        val: val.map(({ target, samples }) => ({ target, samples })),
      });
      const choice = await showResult(val, err, W, H, report);
      if (choice === 'retry') continue;
      if (choice === 'accept') {
        val.forEach((v, i) => v.samples.forEach((f) => (X.push(f), Y.push(v.target), groups.push(100 + i))));
        // Final model also learns from the validation points, keeping the chosen variant.
        model.fit(X, Y, groups, { design: report.design, lambda: report.lambda });
        state.model = model;
        state.screen = { w: W, h: H };
        resetFilters();
        $('accuracy').textContent = `Letzte Kalibrierung: ± ${Math.round(err)} px (${((err / W) * 100).toFixed(1)} % der Breite)`;
      }
      break;
    }
  } catch (e) {
    if (e !== CANCEL) {
      state.error = `Kalibrierung fehlgeschlagen: ${e.message}`;
      console.error(e);
    }
  } finally {
    await closeStage();
  }
}

$('calibrate').addEventListener('click', runCalibration);

addEventListener('keydown', (e) => {
  if (e.key !== 'Escape' || stage.classList.contains('hidden')) return;
  if (state.testView) return void closeStage();
  state.cancel = true;
  state.onResultCancel?.();
  frameWaiters.splice(0).forEach((resolve) => resolve({}));
});

// ---------- Start ----------

async function init() {
  banner('Starte Kamera und lade Gesichtserkennung…', 'info');
  const landmarkerPromise = loadLandmarker();
  const saved = localStorage.getItem('cameraId');
  let id = await startCamera(saved || undefined);
  if (!id && saved) id = await startCamera(undefined);
  if (!saved) {
    // Virtual cameras often show a placeholder image; prefer a real one on first start.
    const virtual = /virtual|poly camera|obs|snap camera|manycam|broadcast|ir camera/i;
    const cams = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'videoinput');
    const active = cams.find((c) => c.deviceId === id);
    const real = cams.find((c) => !virtual.test(c.label));
    if (active && real && virtual.test(active.label)) id = (await startCamera(real.deviceId)) ?? id;
  }
  await refreshCameraList(id);
  try {
    state.landmarker = await landmarkerPromise;
  } catch (e) {
    state.error = `Gesichtserkennung konnte nicht geladen werden: ${e.message}`;
    console.error(e);
  }
  updateButtons();
  setInterval(tick, 10);
  setInterval(() => !state.landmarker || !state.stream ? renderChecks(evaluate(state.info)) : null, 500);
}

init();
