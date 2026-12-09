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

Use a logged-in Codex or Claude Code subscription:

```bash
codex login
uv run mlagent run data.csv --target outcome --planner codex

claude auth login --claudeai
uv run mlagent run data.csv --target outcome --planner claude
```

Or use the OpenAI API:

```bash
export OPENAI_API_KEY="..."
uv run mlagent run data.csv --target outcome --planner llm
```

The model receives column names, summary statistics, and previous experiment results.
It does not receive dataset rows. Both CLI planners run in an empty temporary
directory; Claude's tools are disabled and Codex uses its read-only sandbox.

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

The sidebar groups runs by data file and target column, so every attempt at one prediction
problem sits together. When several runs of one file held out the same rows, the run page says
so: the best of their holdout scores is no longer an unbiased estimate.

The chat panel on the right talks to Claude Code or Codex, and every conversation belongs to a
run. Opening a run shows its conversation, saved in `runs/<id>/chat.json`; the agent is told the
run's setup and results with each message, and asking for something different starts a new run
beside the old one. On the New run screen the conversation is about the run you are setting up,
and it moves into that run when it starts. Agents work in this checkout and use your own CLI login.

- **Replies stream** as they are written. Messages sent while the agent works wait in a queue.
- **Permissions:** *Auto* lets Claude Code act on what it judges safe and keeps Codex sandboxed to the
  folder without network access. *Ask first* asks before every edit and every command that does more than read. Either way, anything
  the agent wants beyond that appears as a card to allow or deny.
- **Model and effort** are chosen per agent above the transcript. Codex lists its own models.
- **Changed files:** after a turn that edits the checkout, the chat lists the files; open one to see
  its diff. This needs the checkout to be a git repository; your staging area is not touched.
- **Charts:** ask for one and the agent's reply is drawn as a bar or line chart.
- **Attachments:** drop files on the window, paste a screenshot, or use **+**.
- **Ask Codex to check it** (or Claude Code, whichever is not selected) asks the other agent for a
  second opinion on a finished run, without changing files.
- **Re-run daily or weekly** from the page of a run that recorded its data file repeats the run with the same settings on the data
  file as it is by then. It runs while the app is open, or at the next launch if one was missed. A
  re-run whose score moves by more than the previous winner's fold deviation raises a notification
  and marks the project in the sidebar.

On macOS, `npm run app` (inside `gui/`) installs a double-clickable `/Applications/MLAgent.app`.
The app remembers this checkout; run it again after changing GUI code.
Opened from Finder, the app takes its `PATH` from your login shell so the planners are found.

## Predict

```bash
uv run mlagent predict runs/<timestamp> new_rows.csv --out predictions.csv
```

## Test

```bash
uv run pytest -q
```
