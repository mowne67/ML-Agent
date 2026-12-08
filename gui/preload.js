// The only surface the page gets. No Node, no filesystem, no shell.
const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('mlagent', {
  pickData: () => ipcRenderer.invoke('pick-data'),
  kaggleSearch: (q) => ipcRenderer.invoke('kaggle-search', q),
  kaggleTables: (ref) => ipcRenderer.invoke('kaggle-tables', ref),
  columns: (data) => ipcRenderer.invoke('columns', data),
  review: (opts) => ipcRenderer.invoke('review', opts),
  startRun: (opts) => ipcRenderer.invoke('start-run', opts),
  stopRun: () => ipcRenderer.invoke('stop-run'),
  listRuns: () => ipcRenderer.invoke('list-runs'),
  readRun: (dir) => ipcRenderer.invoke('read-run', dir),
  openReport: (dir) => ipcRenderer.invoke('open-report', dir),
  reveal: (dir) => ipcRenderer.invoke('reveal', dir),
  onRunEvent: (fn) => ipcRenderer.on('run-event', (_e, ev) => fn(ev)),
  chatLoad: (thread) => ipcRenderer.invoke('chat-load', thread),
  chatPickFolder: () => ipcRenderer.invoke('chat-pick-folder'),
  chatNew: (thread, note) => ipcRenderer.invoke('chat-new', thread, note),
  chatSend: (msg) => ipcRenderer.invoke('chat-send', msg),
  chatStop: () => ipcRenderer.invoke('chat-stop'),
  onChatEvent: (fn) => ipcRenderer.on('chat-event', (_e, ev) => fn(ev)),
});
