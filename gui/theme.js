// Apply the saved palette before the stylesheet paints; light is the first-run default.
(() => {
  const root = document.documentElement;
  let theme = 'light';
  try { if (localStorage.getItem('mlagent.theme') === 'dark') theme = 'dark'; } catch { /* storage is optional */ }
  function apply() {
    root.dataset.theme = theme;
    const label = `Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`;
    const button = document.getElementById('theme-toggle');
    if (button) { button.setAttribute('aria-label', label); button.title = label; }
    window.mlagent?.setTheme?.(theme)?.catch(() => {});
  }
  apply();
  document.addEventListener('DOMContentLoaded', () => {
    apply();
    document.getElementById('theme-toggle').addEventListener('click', () => {
      theme = theme === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem('mlagent.theme', theme); } catch { /* storage is optional */ }
      apply();
    });
  });
})();
