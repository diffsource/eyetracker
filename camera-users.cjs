// Finds which programs block the webcam (Windows only).
const path = require('node:path');
const { execFile } = require('node:child_process');

const KEY = 'Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\webcam';

// shortcut: fixed list of common camera apps; extend when users report others.
const CAMERA_APPS = {
  'ms-teams.exe': 'Microsoft Teams', 'teams.exe': 'Microsoft Teams', 'msteams': 'Microsoft Teams', 'zoom.exe': 'Zoom',
  'discord.exe': 'Discord', 'obs64.exe': 'OBS Studio', 'skype.exe': 'Skype', 'windowscamera.exe': 'Windows Kamera',
  'microsoft.windowscamera': 'Windows Kamera', 'python.exe': 'Python', 'pythonw.exe': 'Python', 'slack.exe': 'Slack',
  'webexmta.exe': 'Webex', 'ciscocollabhost.exe': 'Webex', 'whatsapp.exe': 'WhatsApp', '5319275a.whatsappdesktop': 'WhatsApp',
  'telegram.exe': 'Telegram', 'manycam.exe': 'ManyCam', 'nvidia broadcast.exe': 'NVIDIA Broadcast', 'logitune.exe': 'Logi Tune',
  'logicapture.exe': 'Logi Capture', 'chrome.exe': 'Google Chrome', 'msedge.exe': 'Microsoft Edge', 'firefox.exe': 'Firefox',
  'zen.exe': 'Zen Browser', 'brave.exe': 'Brave', 'opera.exe': 'Opera', 'vivaldi.exe': 'Vivaldi',
};

const run = (cmd, args) =>
  new Promise((resolve) =>
    execFile(cmd, args, { windowsHide: true, maxBuffer: 8 << 20 }, (err, out) => resolve(err ? '' : out)),
  );

const friendly = (n) => CAMERA_APPS[n.toLowerCase()] ?? n;

// Parses `reg query ... /s` output. Windows logs camera use per app; LastUsedTimeStop = 0 means "in use right now".
function parseRegistry(text, ownExe = '') {
  const users = [];
  let current = null;
  let started = false;
  for (const line of text.split(/\r?\n/)) {
    if (line.startsWith('HKEY_')) {
      current = line.split('\\').pop();
      started = false;
      continue;
    }
    const m = line.match(/^\s+(LastUsedTimeStart|LastUsedTimeStop)\s+REG_QWORD\s+0x([0-9a-f]+)/i);
    if (!m || !current) continue;
    if (m[1] === 'LastUsedTimeStart') started = m[2] !== '0';
    else if (started && m[2] === '0') users.push(current);
  }
  const names = users
    // NonPackaged keys are exe paths with '#' for '\'; packaged keys end in a 13-char publisher id.
    .map((u) => (u.includes('#') ? path.win32.basename(u.replaceAll('#', '\\')) : u.replace(/_[a-z0-9]{13}$/, '')))
    .filter((n) => n.toLowerCase() !== ownExe.toLowerCase())
    .map(friendly);
  return [...new Set(names)];
}

// Parses `tasklist /fo csv /nh` output into known camera apps.
function parseTasklist(text) {
  const names = text.split(/\r?\n/).map((l) => l.split('","')[0].replace(/^"/, '').toLowerCase());
  return [...new Set(names.filter((n) => CAMERA_APPS[n]).map(friendly))];
}

async function cameraUsers(ownExe) {
  const [hkcu, hklm, tasks] = await Promise.all([
    run('reg', ['query', `HKCU\\${KEY}`, '/s']),
    run('reg', ['query', `HKLM\\${KEY}`, '/s']),
    run('tasklist', ['/fo', 'csv', '/nh']),
  ]);
  const inUse = parseRegistry(hkcu + '\n' + hklm, ownExe);
  // svchost = Windows camera service (shared access); it names no real app.
  return { inUse: inUse.filter((n) => n.toLowerCase() !== 'svchost.exe'), running: parseTasklist(tasks) };
}

module.exports = { cameraUsers, parseRegistry, parseTasklist };
