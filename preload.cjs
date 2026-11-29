const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('api', {
  setFullscreen: (on) => ipcRenderer.invoke('fullscreen', on),
  setOverlay: (on) => ipcRenderer.send('overlay', on),
  saveSession: (data) => ipcRenderer.send('save-session', data),
  cameraUsers:() => ipcRenderer.invoke('camera-users'),
  sendGaze:(pt) => ipcRenderer.send('gaze', pt),
  onGaze: (cb) => ipcRenderer.on('gaze', (_e, pt) => cb(pt)),
  onOverlayClosed: (cb) => ipcRenderer.on('overlay-closed', () => cb()),
});
