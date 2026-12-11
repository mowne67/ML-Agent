// The only surface the page gets. No Node, no filesystem, no shell.
const { contextBridge, ipcRenderer, webUtils } = require('electron');

contextBridge.exposeInMainWorld('mlagent', {
  setTheme: (theme) => ipcRenderer.invoke('set-theme', theme),
  pickData: () => ipcRenderer.invoke('pick-data'),
  kaggleSearch: (q) => ipcRenderer.invoke('kaggle-search', q),
  kaggleTables: (ref) => ipcRenderer.invoke('kaggle-tables', ref),
  columns: (data) => ipcRenderer.invoke('columns', data),
  review: (opts) => ipcRenderer.invoke('review', opts),
  startRun: (opts) => ipcRenderer.invoke('start-run', opts),
  resumeRun: (dir) => ipcRenderer.invoke('resume-run', dir),
  stopRun: () => ipcRenderer.invoke('stop-run'),
  schedules: () => ipcRenderer.invoke('schedules'),
  setSchedule: (dir, every) => ipcRenderer.invoke('set-schedule', dir, every),
  listRuns: () => ipcRenderer.invoke('list-runs'),
  readRun: (dir) => ipcRenderer.invoke('read-run', dir),
  openReport: (dir) => ipcRenderer.invoke('open-report', dir),
  reveal: (dir) => ipcRenderer.invoke('reveal', dir),
  onRunEvent: (fn) => ipcRenderer.on('run-event', (_e, ev) => fn(ev)),
  chatLoad: (thread) => ipcRenderer.invoke('chat-load', thread),
  chatNew: (thread) => ipcRenderer.invoke('chat-new', thread),
  chatSend: (msg) => ipcRenderer.invoke('chat-send', msg),
  chatStop: () => ipcRenderer.invoke('chat-stop'),
  chatAnswer: (id, allow) => ipcRenderer.invoke('chat-answer', id, allow),
  chatDiff: (base, head, file) => ipcRenderer.invoke('chat-diff', base, head, file),
  chatModels: (agent) => ipcRenderer.invoke('chat-models', agent),
  chatPickFiles: () => ipcRenderer.invoke('chat-pick-files'),
  chatPaste: (name, bytes) => ipcRenderer.invoke('chat-paste', name, bytes),
  pathOf: (file) => webUtils.getPathForFile(file),   // '' for a file that exists only in the clipboard
  onChatEvent: (fn) => ipcRenderer.on('chat-event', (_e, ev) => fn(ev)),
});
