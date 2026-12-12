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

The sidebar groups runs by data file and target column, so every attempt at one prediction
problem sits together. When several runs of one file held out the same rows, the run page says
so: the best of their holdout scores is no longer an unbiased estimate.

The chat panel on the right talks to Claude Code, Codex or OpenCode, and every conversation belongs to a
run. Opening a run shows its conversation, saved in `runs/<id>/chat.json`; the agent is told the
run's setup and results with each message, and asking for something different starts a new run
beside the old one. On the New run screen the conversation is about the run you are setting up,
and it moves into that run when it starts. Agents work in this checkout and use your own CLI login.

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
- **Run history:** press **Cmd/Ctrl + K** to search by dataset, target, model or planner.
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
```
