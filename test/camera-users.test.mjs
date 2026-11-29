import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';

const { parseRegistry, parseTasklist, cameraUsers } = createRequire(import.meta.url)('../camera-users.cjs');

const K = 'HKEY_CURRENT_USER\\Software\\Microsoft\\Windows\\CurrentVersion\\CapabilityAccessManager\\ConsentStore\\webcam';

test('registry: only apps with start set and stop = 0 count as in use', () => {
  const text = [
    `${K}\\MSTeams_8wekyb3d8bbwe`,
    '    LastUsedTimeStart    REG_QWORD    0x1dd41b2e9f16e51',
    '    LastUsedTimeStop    REG_QWORD    0x0',
    `${K}\\NonPackaged\\C:#Program Files#Zoom#bin#Zoom.exe`,
    '    LastUsedTimeStart    REG_QWORD    0x1dd41b2e9f16e51',
    '    LastUsedTimeStop    REG_QWORD    0x0',
    `${K}\\NonPackaged\\C:#Program Files#Google#Chrome#Application#chrome.exe`,
    '    LastUsedTimeStart    REG_QWORD    0x1dd41b2e9f16e51',
    '    LastUsedTimeStop    REG_QWORD    0x1dd41efe2200f85',
    `${K}\\NonPackaged\\C:#x#electron.exe`,
    '    LastUsedTimeStart    REG_QWORD    0x1dd41b2e9f16e51',
    '    LastUsedTimeStop    REG_QWORD    0x0',
    `${K}\\Unused.App_abcdefghijklm`,
    '    LastUsedTimeStop    REG_QWORD    0x0',
  ].join('\r\n');
  assert.deepEqual(parseRegistry(text, 'electron.exe'), ['Microsoft Teams', 'Zoom']);
});

test('tasklist: known camera apps mapped to friendly names', () => {
  const text = '"Discord.exe","123","Console","1","100 K"\r\n"notepad.exe","5","Console","1","1 K"\r\n"Discord.exe","124","Console","1","1 K"';
  assert.deepEqual(parseTasklist(text), ['Discord']);
});

test('real system query returns arrays', async () => {
  const r = await cameraUsers('electron.exe');
  assert.ok(Array.isArray(r.inUse) && Array.isArray(r.running));
  console.log(JSON.stringify(r));
});
