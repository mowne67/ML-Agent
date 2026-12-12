// Values transcribed from the two saved run reports and their fold records.
const runs = {
  live4: {
    dataset: 'Classification sample',
    size: '1,200 rows · target y',
    preparation: 'Screening columns. Set aside row_id and outcome_note before fitting.',
    result: 'All three candidates scored within one fold standard deviation of the winner. This run used cross-validation only.',
    winner: 1,
    winnerName: 'Gradient boosting · depth 3',
    experiments: [
      { name: "Baseline", score: 0.967177, folds: [0.954637, 0.964253, 0.974845, 0.973127, 0.96902] },
      { name: "Depth 3", score: 0.971788, folds: [0.960665, 0.965508, 0.981081, 0.975842, 0.975842] },
      { name: "Depth 3, 200 iterations", score: 0.969447, folds: [0.956658, 0.96488, 0.978329, 0.974554, 0.972814] }
    ]
  },
  demo: {
    dataset: 'Breast cancer demo',
    size: '569 rows · target classification',
    preparation: '114 rows held out. Only the remaining 455 enter the search.',
    result: 'Final holdout ROC AUC: 0.9957. The packaged model was scored once on the 114 reserved rows before refitting.',
    winner: 3,
    winnerName: 'Logistic regression',
    experiments: [
      { name: "Gradient boosting", score: 0.989164, folds: [1.0, 0.993292, 0.971104, 0.98194, 0.999484] },
      { name: "Random forest", score: 0.993447, folds: [1.0, 0.990712, 0.98323, 0.994324, 0.998968] },
      { name: "Boosting, 300 iterations", score: 0.991125, folds: [1.0, 0.993808, 0.978328, 0.984004, 0.999484] },
      { name: "Logistic regression", score: 0.994737, folds: [0.999484, 0.998452, 0.987616, 0.990196, 0.997936] },
      { name: "Boosting, depth 4", score: 0.990402, folds: [0.998968, 0.994324, 0.977296, 0.98194, 0.999484] },
      { name: "Linear SVC", score: 0.990609, folds: [0.999484, 0.995872, 0.98452, 0.976264, 0.996904] }
    ]
  }
};

const get = id => document.getElementById(id);
const runSelect = get('run-select');
const replayButton = get('run-replay');
const finishButton = get('finish-replay');
const experimentRows = get('experiment-rows');
let run = runs[runSelect.value];
let completed = run.experiments.length;
let replaying = false;
let timer;
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)');

function selectExperiment(index) {
  const experiment = run.experiments[index];
  [...experimentRows.children].forEach((button, i) => {
    button.setAttribute('aria-pressed', Boolean(experiment && i === index));
  });
  get('fold-title').textContent = experiment ? experiment.name + ' across five folds' : 'Fold scores';
  get('fold-caption').textContent = experiment
    ? 'ROC AUC per validation fold. The scale starts at 0.94.'
    : 'Scores appear when an experiment finishes.';
  const columns = (experiment?.folds || []).map((score, i) => {
    const column = document.createElement('div');
    column.className = 'fold';
    const bar = document.createElement('i');
    bar.style.height = ((score - 0.94) / 0.06 * 82) + 'px';
    column.append(score.toFixed(4), bar, 'Fold ' + (i + 1));
    return column;
  });
  get('folds').replaceChildren(...columns);
  document.dispatchEvent(new CustomEvent('experiment-selected', {
    detail: experiment ? { index, label: experiment.name } : null
  }));
}

function renderRun() {
  const finished = !replaying;
  const measured = run.experiments.slice(0, completed);
  const best = measured.reduce((leader, entry) => !leader || entry.score > leader.score ? entry : leader, null);
  get('dataset-name').textContent = run.dataset;
  get('dataset-size').textContent = run.size;
  get('model-label').textContent = finished ? 'Packaged model' : 'Current leader';
  get('winning-model').textContent = finished ? run.winnerName : best?.name || 'Awaiting first score';
  get('best-score').textContent = best ? best.score.toFixed(4) : '—';
  get('replay-status').textContent = finished
    ? 'Completed · ' + completed + ' experiments scored on the same 5 folds.'
    : (completed ? 'Cross-validation · ' + completed + ' of ' + run.experiments.length + ' experiments scored.' : run.preparation);
  get('run-note').textContent = finished ? run.result : run === runs.demo
    ? 'The holdout score stays sealed until the search finishes.'
    : 'The baseline and both proposed pipelines use identical validation folds.';
  get('how').classList.toggle('is-replaying', replaying);
  replayButton.lastChild.textContent = replaying ? ' Next step' : ' Replay';
  finishButton.hidden = finished;
  const buttons = run.experiments.map((entry, i) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'experiment';
    button.disabled = i >= completed;
    const label = document.createElement('span');
    label.textContent = entry.name;
    if (finished && i === run.winner) {
      const badge = document.createElement('small');
      badge.textContent = 'Winner';
      label.append(' ', badge);
    }
    const score = document.createElement('strong');
    score.textContent = button.disabled ? 'Queued' : entry.score.toFixed(4);
    button.append(label, score);
    button.addEventListener('click', () => selectExperiment(i));
    return button;
  });
  experimentRows.replaceChildren(...buttons);
  selectExperiment(finished ? run.winner : completed - 1);
}

function finishReplay() {
  clearTimeout(timer);
  completed = run.experiments.length;
  replaying = false;
  renderRun();
}

function scheduleNext() {
  clearTimeout(timer);
  if (!reduceMotion.matches) timer = setTimeout(nextStep, 1500);
}

function nextStep() {
  if (completed === run.experiments.length) {
    finishReplay();
    return;
  }
  completed++;
  renderRun();
  scheduleNext();
}

function startReplay() {
  completed = 0;
  replaying = true;
  renderRun();
  scheduleNext();
}

replayButton.addEventListener('click', () => replaying ? nextStep() : startReplay());
finishButton.addEventListener('click', () => {
  finishReplay();
  replayButton.focus();
});
runSelect.addEventListener('change', () => {
  run = runs[runSelect.value];
  finishReplay();
});
reduceMotion.addEventListener('change', () => {
  if (replaying) scheduleNext();
});
renderRun();

const copyButton = document.querySelector('#copy-command');
let resetCopy;
copyButton.addEventListener('click', async () => {
  const code = document.querySelector('#commands');
  const feedback = copyButton.querySelector('span');
  try {
    await navigator.clipboard.writeText(code.textContent);
    feedback.textContent = 'Copied';
  } catch {
    const range = document.createRange();
    range.selectNodeContents(code);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    feedback.textContent = 'Selected for copying';
  }
  clearTimeout(resetCopy);
  resetCopy = setTimeout(() => feedback.textContent = 'Copy', 2200);
});
