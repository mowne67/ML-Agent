/* MLAgent landing interactions: the ledger, the leakage gate, terminal tabs. */

// --- Ledger: real data from runs/20261211T162244/report.md (offline demo) ---
const CANDIDATES = [
  { name: "logreg(C=1)", score: 0.994737, std: 0.004856, fit: "0.003s", ms: "1.823" },
  { name: "rf(n_estimators=200)", score: 0.993447, std: 0.006100, fit: "0.096s", ms: "60.475" },
  { name: "hist_gbdt(learning_rate=0.05, max_iter=300)", score: 0.991125, std: 0.008606, fit: "0.695s", ms: "13.66" },
  { name: "linear_svc(C=0.5)", score: 0.990609, std: 0.008820, fit: "0.003s", ms: "1.815" },
  { name: "hist_gbdt(learning_rate=0.2, max_depth=4)", score: 0.990402, std: 0.009106, fit: "0.117s", ms: "10.214" },
  { name: "hist_gbdt", score: 0.989164, std: 0.011130, fit: "1.143s", ms: "34.920" },
];
const AXIS_MIN = 0.978, AXIS_MAX = 1.0;
const pct = (v) => Math.min(100, Math.max(0, ((v - AXIS_MIN) / (AXIS_MAX - AXIS_MIN)) * 100));
const leader = CANDIDATES[0];
const bandLo = leader.score - leader.std, bandHi = leader.score + leader.std;

const ledgerRows = document.getElementById("ledgerRows");
const ledgerDetail = document.getElementById("ledgerDetail");

function detailText(c, i) {
  const running = `<b>${c.name}</b> — CV <code>${c.score.toFixed(6)}</code> (±${c.std.toFixed(6)}), fit ${c.fit}, ${c.ms}ms per 1k rows.`;
  if (i === 0) return `${running}<br>Winner. Scored <code>0.995701</code> on the 114-row holdout, then refit on all 455 rows and packaged.`;
  if (c.score >= bandLo) return `${running}<br>Within one fold-standard-deviation of the leader. The order among these reflects tie-breakers — speed and simplicity — not a measured difference.`;
  return `${running}<br>Outside the tie band.`;
}

function selectRow(btn, c, i) {
  ledgerRows.querySelectorAll(".ledger-row").forEach((r) => r.setAttribute("aria-selected", "false"));
  btn.setAttribute("aria-selected", "true");
  ledgerDetail.innerHTML = detailText(c, i);
}

CANDIDATES.forEach((c, i) => {
  const li = document.createElement("li");
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "ledger-row" + (i === 0 ? " is-lead" : "");
  btn.setAttribute("aria-selected", i === 0 ? "true" : "false");
  btn.setAttribute("aria-label", `${c.name}, cross-validated score ${c.score.toFixed(6)}${i === 0 ? ", winner" : ""}`);

  const name = document.createElement("span");
  name.className = "ledger-name";
  name.textContent = c.name;

  const track = document.createElement("span");
  track.className = "ledger-track";
  [0.985, 0.99, 0.995].forEach((g) => {
    const grid = document.createElement("i");
    grid.className = "grid";
    grid.style.left = pct(g) + "%";
    track.appendChild(grid);
  });
  const band = document.createElement("i");
  band.className = "ledger-band";
  band.style.left = pct(bandLo) + "%";
  band.style.width = (pct(bandHi) - pct(bandLo)) + "%";
  track.appendChild(band);

  const whisker = document.createElement("i");
  whisker.className = "ledger-whisker";
  whisker.style.setProperty("--i", i);
  whisker.style.left = pct(c.score - c.std) + "%";
  whisker.style.width = (pct(c.score + c.std) - pct(c.score - c.std)) + "%";
  whisker.style.setProperty("--c", "50%");
  track.appendChild(whisker);

  const score = document.createElement("span");
  score.className = "ledger-score";
  const small = document.createElement("small");
  small.textContent = "±" + c.std.toFixed(4);
  score.append(c.score.toFixed(4), small);

  btn.append(name, track, score);
  btn.addEventListener("click", () => selectRow(btn, c, i));
  btn.addEventListener("mouseenter", () => selectRow(btn, c, i));
  li.appendChild(btn);
  ledgerRows.appendChild(li);
  if (i === 0) selectRow(btn, c, i);
});

// --- Leakage gate demo ---
const gateToggle = document.getElementById("gateOutcome");
const gateStatus = document.getElementById("gateStatus");
gateToggle.addEventListener("change", () => {
  gateStatus.textContent = gateToggle.checked
    ? "outcome_note is kept — you have said it is known at prediction time, so the app takes the perfect single-column score as a real signal. That call is yours to make before training, not after."
    : "Both columns are excluded from this run. Nothing trains on them.";
});

// --- Terminal tabs + copy ---
const tabs = [...document.querySelectorAll('[role="tab"]')];
const panes = [...document.querySelectorAll(".term-pane")];
function activateTab(tab) {
  tabs.forEach((t) => t.setAttribute("aria-selected", t === tab ? "true" : "false"));
  panes.forEach((p) => { p.hidden = p.dataset.pane !== tab.dataset.tab; });
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => activateTab(tab));
  tab.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowRight" && e.key !== "ArrowLeft") return;
    const next = tabs[(i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length];
    activateTab(next);
    next.focus();
  });
});

const copyBtn = document.getElementById("copyBtn");
copyBtn.addEventListener("click", async () => {
  const pane = panes.find((p) => !p.hidden);
  const text = pane.textContent
    .split("\n")
    .filter((line) => !line.startsWith("winner:") && !line.startsWith("artifacts in"))
    .join("\n")
    .trim() + "\n";
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    document.execCommand("copy");
    ta.remove();
  }
  const original = copyBtn.textContent;
  copyBtn.textContent = "Copied";
  setTimeout(() => { copyBtn.textContent = original; }, 1800);
});
