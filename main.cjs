const { app, BrowserWindow, ipcMain, net, protocol, screen, session } = require('electron');
const path = require('node:path');
const fs = require('node:fs');
const { cameraUsers } = require('./camera-users.cjs');
const { pathToFileURL } = require('node:url');

const ROOT = __dirname;

// fetch() of the MediaPipe wasm/model fails on file://, so the app is served from app://local/.
protocol.registerSchemesAsPrivileged([
  { scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true } },
]);

let mainWin = null;
let overlayWin = null;

function serveApp() {
  protocol.handle('app', (req) => {
    const rel = decodeURIComponent(new URL(req.url).pathname);
    const file = path.normalize(path.join(ROOT, rel));
    if (!file.startsWith(ROOT + path.sep)) return new Response('forbidden', { status: 403 });
    return net.fetch(pathToFileURL(file).toString());
  });
}

function allowCameraOnly() {
  const ses = session.defaultSession;
  const isOwnPage = (url) => url && url.startsWith('app://local/');
  ses.setPermissionRequestHandler((wc, permission, cb, details) => {
    const types = details.mediaTypes || [];
    cb(permission === 'media' && isOwnPage(details.requestingUrl) && !types.includes('audio'));
  });
  ses.setPermissionCheckHandler((wc, permission, origin) => permission === 'media' && isOwnPage(origin + '/'));
}

const webPreferences = {
  preload: path.join(ROOT, 'preload.cjs'),
  contextIsolation: true,
  nodeIntegration: false,
  sandbox: true,
};

function createMain() {
  mainWin = new BrowserWindow({
    width: 1320,
    height: 840,
    minWidth: 980,
    minHeight: 640,
    backgroundColor: '#0f1115',
    title: 'Eyetracker',
    autoHideMenuBar: true,
    webPreferences: { ...webPreferences, backgroundThrottling: false },
  });
  mainWin.loadURL('app://local/src/index.html');
  // Renderer errors show up in the terminal that started the app.
  mainWin.webContents.on('console-message', (e) => console.log('[renderer]', e.message));
  mainWin.on('closed', () => {
    mainWin = null;
    if (overlayWin) overlayWin.close();
  });
}

function showOverlay() {
  if (overlayWin) return;
  const { bounds } = screen.getDisplayMatching(mainWin.getBounds());
  overlayWin = new BrowserWindow({
    ...bounds,
    transparent: true,
    frame: false,
    resizable: false,
    movable: false,
    focusable: false,
    skipTaskbar: true,
    hasShadow: false,
    alwaysOnTop: true,
    webPreferences,
  });
  overlayWin.setAlwaysOnTop(true, 'screen-saver');
  overlayWin.setIgnoreMouseEvents(true);
  overlayWin.loadURL('app://local/src/overlay.html');
  overlayWin.on('closed', () => {
    overlayWin = null;
    mainWin?.webContents.send('overlay-closed');
  });
}

ipcMain.handle('fullscreen', (_e, on) => {
  if (!mainWin || mainWin.isFullScreen() === on) return;
  return new Promise((resolve) => {
    mainWin.once(on ? 'enter-full-screen' : 'leave-full-screen', () => setTimeout(resolve, 150));
    mainWin.setFullScreen(on);
  });
});

ipcMain.handle('camera-users', async () => {
  const users = await cameraUsers(path.basename(process.execPath));
  console.log('[camera-users]', JSON.stringify(users));
  return users;
});

// Calibration data (eye features only, no images) for offline tuning of the algorithm.
ipcMain.on('save-session', (_e, data) => {
  const dir = path.join(app.getPath('userData'), 'sessions');
  fs.mkdirSync(dir, { recursive: true });
  const file = path.join(dir, `${data.date.replace(/[:.]/g, '-')}.json`);
  fs.writeFile(file, JSON.stringify(data), (err) => console.log('[session]', err ? err.message : file));
});

ipcMain.on('overlay',(_e, on) => (on ? showOverlay() : overlayWin?.close()));
ipcMain.on('gaze', (_e, pt) => overlayWin?.webContents.send('gaze', pt));

app.whenReady().then(() => {
  serveApp();
  allowCameraOnly();
  createMain();
});

app.on('window-all-closed', () => app.quit());
