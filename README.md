# MLAgent

**Agentic AutoML for tables: an LLM plans the experiments, and deterministic code picks the winner.**

MLAgent trains classifiers and regressors on numbers, categories and free text, forecasts
time series, clusters unlabeled rows and finds topics, sentiment and names in texts. It runs on your machine from the CLI or a desktop app, and the model it packages
is the one with the best cross-validated score, not the one the LLM liked best.

[![Promo video: a customer table goes in, MLAgent runs 15 experiments, and the best model is served as an API](docs/images/promo.webp)](https://mlagent.mowne.co.in/#video)

This preview is silent. [Watch the 42-second video with sound](https://mlagent.mowne.co.in/#video).

![A completed run: holdout score, winner and every experiment with its fold spread, beside the thread that checked it](docs/images/run.png)

## How a run works

```mermaid
flowchart LR
    A[Your table] --> B[Hold out 20%<br/>never seen by the search]
    A --> C[Profile columns<br/>drop leaky + id columns]
    C --> D[Planner proposes<br/>an experiment]
    D --> E[Validate the plan<br/>policy + duplicate checks]
    E --> F[Cross-validate]
    F --> G[Leaderboard]
    G -- budget left --> D
    G -- done --> K[Average the leaders<br/>if that scores better]
    K --> H[Best CV score wins]
    B --> I[Score winner<br/>on holdout once]
    H --> I
    I --> J[Refit on all rows<br/>package predictor]
```

- **The planner only proposes.** It sees column names, summary stats and earlier scores, never your rows.
- **Earlier runs count.** A new run on the same data and target starts from the best settings found so far.
- **The leaders are averaged when it helps.** An ensemble is measured only if weights learned on the other folds beat the best single model, and it wins only on its own cross-validated score.
- **The holdout is touched once,** so the score in the report is an honest estimate.
- **Every run is reproducible.** The recipe, data fingerprint and library versions are saved with it.

## Quick start

Requires Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run mlagent run demo:breast_cancer --target target --planner fake   # offline, no account
uv run mlagent predict runs/<timestamp> new_rows.csv --out predictions.csv   # --proba or --range adds detail
```

On macOS, if loading `libomp.dylib` fails, run `brew install libomp`.

### Choose a planner

| `--planner` | Needs | Notes |
|---|---|---|
| `fake` | nothing | Fixed offline sequence of 13 candidates. No account, and a strong default. |
| `optuna` | nothing | Offline Bayesian search over five tree families. |
| `claude` | `claude auth login --claudeai` | Claude Code 2.1.169 or newer. Tools disabled. Runs in an empty temp dir. |
| `codex` | `codex login` | Read-only sandbox. |
| `opencode` | `opencode auth login` | Every permission denied. Pick a model with `--model provider/model`. |
| `llm` (default) | `OPENAI_API_KEY` | OpenAI API. |

```bash
uv run mlagent run data.csv --target outcome --planner claude
uv run mlagent kaggle search "heart disease"                          # needs KAGGLE_API_TOKEN
uv run mlagent run kaggle:owner/dataset/heart.csv --target target --planner fake
```

### What a run writes

```
runs/<timestamp>/
├── predictor.joblib    # refit on every row, ready for `mlagent predict`
├── leaderboard.csv     # every experiment: fold mean, spread, 95% interval
├── report.html         # the result on one page with charts, ready to share
├── report.md           # the same as text
├── recipe.json         # settings + data fingerprint, for resume / fork / replay
├── run.json            # experiments as they finish (crash-safe)
├── requirements.lock   # library versions
└── schema.json         # input columns and types
```

## Desktop app

```bash
cd gui && npm ci && npm start      # or `npm run app` for /Applications/MLAgent.app, or a .deb on Linux
```

You can also use the packaged app without this checkout. Its first launch offers to
fetch Python and the libraries into its own folder. On a Mac it installs new releases by
itself; on Linux it links to them.

![Home: ask a question to start a thread, or predict, forecast, cluster or read texts. The sidebar puts the threads that need you first](docs/images/overview.png)

The app drives the same CLI and adds a workspace around it:

| Tool | What it's for |
|---|---|
| **Data** | Data Studio. Import files or a database query, explore quality, transform with SQL, save and compare versions |
| **New run** | Predict, forecast, cluster or read texts: topics, near copies, sentiment, names, your own labels, summaries, translations and answers, all on your machine. Shows why a column looks leaky before any training. Queue the next run while one trains |
| **Features** | A step of New run. Build feature recipes (interactions, bins, dates, lags) that fit inside CV folds |
| **Diagnose** | Compare a run's candidates row by row, pick a cut-off from what mistakes cost, find weak groups, learning curves, calibration |
| **Try it** | Change inputs and watch the prediction, its range and what moved it. Score a file |
| **Reproduce** | Rebuild a run's winner offline and check that fold scores match. Export replay ZIPs |
| **Experiments** | Branch from a finished run. Design candidates and neural networks, fine-tune a small language model on your texts, or give a goal and edit what the planner suggests. Set latency and size goals, package custom Python as a run |
| **Code** | Open the winner as a Python pipeline, kernel-aware notebooks and console, project environments |
| **Models** | Register, gate promotion on checks, serve over local FastAPI, score on a schedule, monitor drift, export Docker or ONNX |
| **Threads** | Each piece of work with the assistant is a thread, with the runs and data it touched. Several can work at once, and the sidebar puts the ones that wait for you first. The assistant is Claude Code, Codex or OpenCode with your own login, given the app's tools over MCP. It can plan a run, more models, a query or a registration as a card, and nothing happens until you confirm it, unless you let it start training. Answers questions about the app from its guide, and can search Kaggle and Hugging Face when you switch them on |

![Text: reviews sorted into labels you name, with the confidence of each](docs/images/text.png)

Each tool is covered step by step in the **[guide](docs/guide.md)**.

## Test

```bash
uv run pytest -q
node --test tests/*.test.cjs
# Native desktop smoke tests (macOS). npm ci also builds the editor bundle.
npm --prefix gui ci
for t in replay production developer workspace; do
  env -u ELECTRON_RUN_AS_NODE gui/node_modules/.bin/electron tests/$t-electron.cjs
done
# All of the above on Ubuntu in Docker. Also builds the .deb into dist/, installs it and uses it.
sh tests/linux.sh
```
