# MLAgent

MLAgent profiles a tabular dataset, tests a small set of scikit-learn pipelines,
and packages the best cross-validated predictor. An LLM may propose experiments,
but deterministic code validates each plan, runs evaluation, and selects the winner.

## Install

Python 3.10 or newer is required.

```bash
uv sync
```

## Run

Start with the offline planner to check the full pipeline without an account:

```bash
uv run mlagent run demo:breast_cancer --target target --planner fake
```

Use a logged-in Codex, Claude Code or OpenCode CLI:

```bash
codex login
uv run mlagent run data.csv --target outcome --planner codex

claude auth login --claudeai
uv run mlagent run data.csv --target outcome --planner claude

opencode auth login
uv run mlagent run data.csv --target outcome --planner opencode --model provider/model
```

OpenCode uses its own default model unless `--model` names one (`opencode models` lists them);
`--reasoning` becomes the model variant.

Or use the OpenAI API:

```bash
export OPENAI_API_KEY="..."
uv run mlagent run data.csv --target outcome --planner llm
```

The model receives column names, summary statistics, and previous experiment results.
It does not receive dataset rows. The CLI planners run in an empty temporary
directory; Claude's tools are disabled, Codex uses its read-only sandbox, and OpenCode
runs a private server with every permission denied, so it has no tools.

Before profiling, 20% of rows are set aside (`--holdout`, `0` disables). The search
never sees them; the winner is scored on them once, and that score is the honest
estimate in the report. The packaged predictor is then refit on every row.

Each run writes a predictor, schema, leaderboard, run record, and Markdown report to
`runs/<timestamp>/` by default.

## Kaggle datasets

Create an API token at https://www.kaggle.com/settings/api and put `KAGGLE_API_TOKEN=...` in
`.env`, or run `uv run kaggle auth login`. Then search, and run on any table:

```bash
uv run mlagent kaggle search "heart disease"     # JSON: ref, title, size, licence
uv run mlagent kaggle tables owner/dataset       # the CSV and Parquet files inside
uv run mlagent run kaggle:owner/dataset/heart.csv --target target --planner fake
```

The file name can be left off when the dataset holds one table. Tables are downloaded once
into `~/.cache/mlagent/kaggle/` and never refreshed; delete that folder to fetch a newer
version. Tables over 500 MB are refused. Check each dataset's licence before you use it.
In the desktop app, **Search Kaggle** on the New run screen does the same.

## Desktop app

```bash
uv sync
cd gui && npm install && npm start
```

The app runs the same CLI. Before any training it shows which columns the gate will
drop and asks whether each one is known at prediction time. While a run is in progress,
experiments appear as they finish, and **Stop and keep best** packages what has been
measured so far. Select an experiment to compare it with the leader fold by fold.
Runs land in `runs/` as usual. Set `MLAGENT_PYTHON` if the interpreter is not `.venv`.

Use the sun/moon button in the toolbar to switch between dark and light mode; the app
remembers your choice. **Assistant** opens or closes the chat panel. In narrow windows,
the assistant starts closed so the dataset and experiment results have room.

### Agent Lab (0.12)

Open **Agent Lab** and choose a completed run with a saved recipe. Write a goal,
choose a strategy and request one to five new candidates. Offline rules use the
strategy and compatible validation history. For natural-language planning,
choose Codex, Claude Code, OpenCode or OpenAI. These providers can incur costs.
Planning sends the project brief, saved memory, recent decisions, objective,
schema and validation summaries to the selected provider. The planner payload
omits raw rows and holdout scores. Keep sensitive details out of your notes.

**Project memory** stores dataset definitions, constraints, leakage risks,
lessons and open questions locally under `runs/.workspace`. The assistant
uses this context too. Ask, Explore, Plan, Build, Experiment, Debug and Review
guide chat behavior. Permissions are controlled separately. Written constraints
guide AI suggestions. Pipeline checks enforce the model policy and required
column exclusions.

Review the hypotheses and pipeline settings, then reject the plan or select
candidates to approve. Pending proposals survive restart. The planner skips
previously scored pipelines on compatible splits and recently rejected plans
for the same reference. **Autopilot** runs the reference first, followed by
approved candidates in order. It checks elapsed time and the optional CV target
between candidates, so a fit can exceed the budget and the reference can end
the search early. Enter error targets in positive units. **Decisions** links
each approved branch to its outcome and lets you plan another round.
Branches reuse the original holdout, so reserve independent data for a final
assessment if you use holdout results to guide later decisions.

### Experiment Studio (0.11)

Open a completed run with a saved recipe and choose **Experiment Studio**.
The first slot is the baseline. Duplicate it, start a new candidate, or queue a
previous model from **Candidate history**. Edit its model, hyperparameters,
imputation, scaling, categorical encoding and dropped columns. Required exclusions
carry over from the parent. Add a hypothesis, notes and tags to explain each change.
Drafts stay in the local desktop profile. Launching saves the queue in the child
run's recipe, leaving the parent unchanged.

- **Run queue as branch** verifies the original data fingerprint and reuses the
  parent validation settings. The policy and duplicate checks apply to every slot.
  Pinning a baseline sets its position, without giving it preference in selection.
- Choose one or two candidates per batch. The time budget is checked between
  batches. **Pause queue** checkpoints the active batch without scoring the holdout.
  Resume from the saved run. **Stop and keep best** skips remaining batches and
  packages the best measured candidate. Use one worker for steadier timing.
- Optional latency and size goals use the first fold's prediction time normalized
  to 1,000 rows and uncompressed joblib size. The highest scoring eligible model wins.
  If none qualify, the run reports that and falls back to the best validation score.
  The refitted predictor can differ in size and speed. Its actual size is shown
  after packaging.
- Search history by model, tags, notes or hypothesis. Pin a comparison reference
  and compare paired folds across compatible runs in the same project. Select
  using validation evidence. Repeatedly choosing between branches by their shared
  holdout scores can bias the estimate.

### Evaluation Studio (0.10)

Open a completed run and select **Evaluation Studio**. New runs store one
`oof-<candidate>.parquet` file per successful candidate in the run directory.
Treat these files as sensitive. They contain one-based source row positions,
validation folds, actual targets, predictions and available class probabilities.
They omit feature values, holdout rows and the training-only window of time splits.

- **ML debugger** compares two candidates on the same rows within a run. Filter by
  fold, inspect a confusion-matrix cell or review the largest regression errors.
  The pooled metrics can differ from the leaderboard's mean across folds. Binary
  thresholds affect only the selected candidate's preview.
- **Break down by** shows up to 12 groups. Continuous columns use quantile bins.
  Select a row number to load its features from the original, fingerprint-checked
  source. Keep that file or Studio snapshot available for input inspection.
- **Playground** scores edited inputs with the packaged winner, which has been
  refitted on all available rows. Use **Predict file and export** to score CSV or
  Parquet inputs and save predictions in input order. Only use trusted local model
  packages. Older completed runs can use Playground but need a fresh run for diagnostics.

### Data Studio (0.9)

Open **Data Studio** in a project and try the Wine sample, import a CSV, Parquet or
XLSX file (first worksheet), or choose **Explore in Studio** during run setup.
Imports create local Parquet snapshots under `runs/.workspace/datasets/`. Allow disk
space for a full copy per version. Local files are limited to 500 MB, 1 million
rows and 512 columns. Processing runs in memory.

- **Table** supports search, sorting and paging. **Columns** shows distributions.
  **Quality** links to rows with missing values, duplicates and outliers.
  **Correlations** compares 2–40 numeric columns using Pearson correlation.
- **Transform** previews cleanup steps. **SQL** runs one read-only DuckDB query
  against the current snapshot as `data` and an optional second snapshot as `other`.
  On Wine, try `SELECT * EXCLUDE (ash) FROM data`. Filters in Table only affect
  browsing. A SQL `LIMIT` also limits the saved result.
- **Save as new version** keeps the full query result or transformation and its
  recipe. **Versions** lets you branch from an older version or snapshot a changed
  local source file again. **Train on v…** uses the selected saved version.
- Studio supplies column names and summary counts to the project assistant when
  you ask a question. Exploration covers the whole snapshot before training splits.
  Keep a final evaluation set separate and fit learned transformations in training folds.

### Project workspace (0.8)

Open **Overview** to see the project brief and recent results. Use **+** beside the project
picker to create a project. **Edit project** changes its name, goal and notes. The desktop
keeps projects and run membership in `runs/.workspace/projects.json`. Existing runs and
standalone CLI runs appear in **Local workspace** by default. Open a saved run and choose
**Move run** to organize it once you have a second project. Its files and chat stay together.
Desktop runs use the active project. CLI forks with a known `--parent-run` and newly
configured scheduled runs inherit their source project when first indexed. Schedules
still apply to a dataset and target across the checkout.

Each project restores its open tabs and active tab on this device. **Ctrl+Tab** and
**Ctrl+Shift+Tab** cycle through them. Closing a tab leaves the run on disk and training
continues. Each project has one setup draft. Unstarted form settings, unsent messages
and attachments survive tab switches during the session. **Reset setup** clears form fields.
Use **Cmd/Ctrl+K** to search commands, projects and runs across the checkout. Navigate
with the arrow keys, select with Enter or dismiss with Escape.

The sidebar groups each project's runs by data file and target column. Matching split
settings on the same file trigger a warning about possible reuse of holdout rows.
Selecting the best score on a reused holdout can make the estimate optimistic.

The assistant uses Claude Code, Codex or OpenCode. **Overview** has its own conversation
saved under `runs/.workspace/`. Assistant messages include the project brief and summaries
of up to eight recent project runs, plus the current setup or run when applicable.
Keep sensitive information out of the brief. Projects organize context within the same
checkout. They do not restrict an agent's filesystem access.

Opening a run shows its conversation, saved in `runs/<id>/chat.json`. The setup
conversation moves into the run when training starts. Agents use your own CLI login.

- **Replies stream** as they are written. Messages sent while the agent works wait in a queue.
- **Permissions:** *Auto* lets Claude Code act on what it judges safe and keeps Codex sandboxed to the
  folder without network access. *Ask first* asks before every edit and every command that does more than read. Either way, anything
  the agent wants beyond that appears as a card to allow or deny. OpenCode instead follows your own OpenCode
  permission settings, and *Ask first* switches it to its Plan agent, which cannot edit files but can still run commands.
- **Model and effort** are chosen per agent above the transcript. Codex lists its own models.
- **Changed files:** after a turn that edits the checkout, the chat lists the files; open one to see
  its diff. This needs the checkout to be a git repository; your staging area is not touched.
- **Charts:** ask for one and the agent's reply is drawn as a bar or line chart.
- **Datasets:** drop one CSV or Parquet file in the dataset box or choose a sample.
  The split preview shows planned percentages until **Check the data** returns exact row counts.
- **Run history:** use the sidebar search to filter this project by dataset, target, model or planner.
- **Attachments:** open **Assistant** and drop files in chat, paste a screenshot, or use **+**.
- **Ask Codex to check it** (or Claude Code, whichever is not selected) asks the other agent for a
  second opinion on a finished run, without changing files.
- **Re-run daily or weekly** from the page of a run that recorded its data file repeats the run with the same settings on the data
  file as it is by then. A separate worker continues after the window closes. A
  re-run whose cross-validation score moves by more than the previous winner's fold deviation raises a notification
  while the app is open and marks the project in the sidebar. The run page shows the latest scheduled result.

On macOS, `npm run app` (inside `gui/`) installs a double-clickable `/Applications/MLAgent.app`.
The app remembers this checkout; run it again after changing GUI code.
Opened from Finder, the app takes its `PATH` from your login shell so the planners are found.

## Recipes, recovery and forks

New runs save `recipe.json` with the complete settings, planner model and effort,
ordered dataset fingerprint, and library versions. Completed experiments and their
budgets are saved atomically in `run.json` before they appear in the app.

Continue an interrupted run with **Resume run** in the app, or:

```bash
uv run mlagent resume runs/<id>
```

Resume checks that the data, settings, MLAgent code and library versions match. It keeps finished
experiments, planner usage and stop counters. An experiment interrupted during fitting
runs again. If packaging was interrupted, recovery reuses any holdout score already saved.
A run that finished packaging is complete. Older runs created without recipes remain readable.

Use **Fork run** to start a linked attempt with inherited settings. Its page compares
its winner against the parent on matching cross-validation folds. A changed dataset,
metric or split disables paired comparison. Reused holdout rows are flagged.

Recipes can also be reused from the CLI. Explicit flags override inherited settings:

```bash
uv run mlagent run --recipe runs/<id>/recipe.json --parent-run <id> --budget 600
```

Daily and weekly schedules persist under `runs/.schedules/`. The desktop app starts a
separate Python worker when scheduling is enabled and reconnects to it on later launches.
The machine must be awake. After a reboot, opening the app restarts the worker and one
missed occurrence runs. Closing the app leaves scheduled training running.

To manage the same schedules from the CLI:

```bash
uv run mlagent schedule set --run-dir runs/<id> --every daily
uv run mlagent schedule list
uv run mlagent schedule worker
uv run mlagent schedule set --run-dir runs/<id> --every off
```

The CLI `set` command saves the schedule. Run `worker` to execute due jobs. Each schedule
keeps its latest outcome and log. Model packaging remains automatic and deployment remains
a human decision.

Chat requests include the original goal and recent saved messages and tool outcomes,
with provider attribution. This gives Claude, Codex and OpenCode shared context when
switching providers or starting a replacement session. Long histories are shortened to
fit a 24,000-character context allowance. Attached file paths transfer with messages.

## Predict

```bash
uv run mlagent predict runs/<timestamp> new_rows.csv --out predictions.csv
```

## Test

```bash
uv run pytest -q
node --test tests/*.test.cjs
# Native desktop smoke test after installing GUI dependencies (macOS)
env -u ELECTRON_RUN_AS_NODE gui/node_modules/.bin/electron tests/workspace-electron.cjs
```
