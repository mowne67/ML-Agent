# Changelog

## 0.35.1

- On Omarchy, MLAgent wears the desktop's theme, as T3 Code does there, and changes with it while it is open, light or
  dark. Choose another theme or press the sun/moon button to stop that, and **Omarchy** in **Settings → Appearance** to
  follow the desktop again.
- Fixed: when the assistant broke validation down by a column, **Diagnose** showed an error instead of the groups.
- Fixed: a table with long headings in a reply ran past the edge of the thread. Its headings now wrap.

## 0.35.0

- Read the whole app in one typeface. **Geist** and **Geist Mono** come with the app, so Linux shows the same
  letters as macOS, and text, buttons, fields and corners each keep to one short scale of sizes.
- See more of each page. On macOS the window buttons sit in the app's own bar, so the empty strip above the tabs is gone.
  A run's name shares its line with **Register model**, **Try more models** and **More actions**, and its facts take the next.
- Work with the assistant on the same pages. The thread takes the wide middle of the window, and what the assistant looks at
  or changes opens beside it: its query and rows in **Data**, a cut-off in **Diagnose**, a model in **Models**. Use a page
  yourself and it stays where you put it until your next message.
- Change things by hand without explaining it. The assistant is told what you changed in the app since its last reply, and
  while it works. Ask it to save a dataset version or register a model and it does so at once.
- Read less to get more done. Pages say things once and in short lines, and a **?** beside them opens the longer
  explanation. The assistant leads with the answer and keeps its replies short, unless you ask for detail.
- Give either side more room. Drag the thread's right edge, hide the page with **×**, or give the page the whole window with
  the arrows beside it. Settings has the window to itself.
- Read a tab by its model. The name has a line to itself, with the data, target and date below.
- Scan tables more easily: figures line up by digit, and the lines between rows are lighter.
- Turn settings on and off with switches, and type longer messages in a box that grows with them.
- Train on number columns that have blank cells. They used to be read as text, so every amount became a word of its own.
  **Quality** in Data marks columns with other text among the numbers, and **Convert…** makes them numbers.
- See what a two-class winner catches. The results say how many rows of your outcome it finds at the usual cut-off, and
  the cut-off you choose in **Diagnose** now goes along whenever you register the run.
- Put a model to use in one step. **Register and put live** registers, approves, promotes and serves the winner, if your
  promotion checks pass. MLAgent asks before it quits while a model is being served.
- Read answers from the prediction server more easily. With two classes each has the `probability` of the outcome you
  want to catch, errors name the row and field, and the example is a typical row of your data.
- Go further from the chat. The assistant can suggest putting a model live or starting a project, try records on a
  registered model, and a plan has **Start now** beside **Review and start**.
- Follow the assistant's reply as it grows, with nested lists and a plain description of each step. A run or table is
  linked once per reply, and cards come after the text that explains them.

## 0.34.0

- Predict from free text. Reviews, tickets and notes used to be left out of a run unless you took their length and
  word count. Now models read them beside your other columns, by their words, by pieces of words or by meaning.
- See which words matter. The run page lists the words that lean towards each answer, **Try it** shows what
  each word adds to a prediction, and **Diagnose** groups rows by the length of their text.
- Read a column of texts without a target. **Text** joins Predict, Forecast and Cluster on **Home**. It finds
  topics, keywords, near copies, sentiment and names, searches, sorts into labels you name, summarizes,
  translates and answers a question about each text. **Open in Data** continues with the new columns.
- Fine-tune a small English language model on your own texts. Choose **Fine-tuned text model** in
  **Experiments**. The finished model runs without PyTorch.
- Install **Text embeddings** and **Text models** in **Settings** → **Engines**. Both are optional, and your
  texts stay on your computer.
- Cluster rows by free text too, and add the **Text similarity** of two columns as a feature.
- Find leaks inside text, such as a note that starts with "Cancelled:".

## 0.33.0

- Rebuild the window around threads. The sidebar lists the project's threads by state, **Needs you**,
  **Working** and **Recent**, above a **Library** of **Data**, **Runs**, **Experiments**, **Models** and **Code**.
- Open a project on **Home**. A message sent there starts a thread named after its first line, and
  **Start a run** has Predict, Forecast and Cluster.
- Open a thread in the centre of the window. It moves beside a run or a Library page when you open one.
- Move the run list from the sidebar to a **Runs** page, with search, each run's threads and its registry state.
- Show a reminder about a run in the threads linked to it. **Home** keeps the reminders that belong to no thread.
- Let the assistant plan a run. It leaves a **Run plan** card in the thread, and **Review and start**
  opens **New run** with the table, target, split and metric filled in. Nothing trains until you start it.
- Let the assistant propose more next steps as cards: **Try more models** on a finished run, a **Query**
  whose result you can save as a dataset version, and **Register a model**. Each opens its page filled in.
- Work in several threads at once. Each thread has an agent of its own, and **Stop** ends only that one.
- Let the assistant start training without your click, if you want: **Settings** → **Assistant** →
  **Training**. It keeps to your planner and limits, and starts up to three runs per message. Off by default.
- Type **@** in the message box to name a run or dataset version, and **/** for commands and suggested questions.
- Give the assistant the project's own code folder to work in, where it used to work in the MLAgent
  folder. What it writes appears on the **Code** page, and the thread lists the files with their diffs.
- Keep the run queue when you quit. Runs that were still waiting are there next time, and start when you
  choose **Start the queue**, or as soon as the app opens if you switch that on in **Settings** → **New runs**.
- Fold what the agent did between two replies into one **steps** row in the thread, and show a run's
  score or progress on its card.
- Show lists, tables, headings, quotes and web links in the assistant's replies and in a notebook's text cells.
- Rename a thread from **Thread options**. The agent and permission pickers are now under the message box.
- Drag the left edge of the thread beside a page to resize it. The app remembers the width.
- Press **Cmd/Ctrl+N** for a new thread, **Cmd/Ctrl+J** to show or hide the thread beside a page and
  **Cmd/Ctrl+B** to fold the sidebar away.
- Put the thread with the latest message first in each group of the sidebar.
- Say why an action was refused in a notice inside the window, where a system box used to stop the app.
- Rename **Data Studio** to **Data** and **Production** to **Models** in the sidebar.

## 0.32.0

- Design a neural network and compare it with the other models. Choose **Design a neural network** on a
  finished run, then add, drag, resize and remove its layers in a drawing. The same editor is in
  **Experiments** and in Code's **Pipeline graph**. It scales its own inputs and target, and there is
  nothing to install.
- Train networks with PyTorch, for dropout, batch normalization, more activations and a separate activation
  for each layer. Install it in **Settings** → **Engines**. The finished model runs without it.
- Merge **Agent Lab** into **Experiments**, now one page in the left rail. Choose a finished run, then
  design candidates, ask for suggestions, or mix both in one queue. Suggestions can now be edited before
  they train. Project memory, past decisions and saved queues carry over.
- Start a queue from the run's winner instead of repeating what it already trained.
- Add **Try more models** to a finished run. The new models join its leaderboard on the same rows
  and folds, and its winner is picked again. The current model stays in use until they are done.
  `mlagent extend` does the same from the command line.
- Train an experiment queue in the run it starts from, instead of a new run each time. When library
  updates make scores incomparable, it still gets a run of its own, and the app says why.
- Name runs after the contest, not only its winner: **Random forest, best of 14**.
- Count every winner scored on the same held-out rows, within a run as well as across runs.
- Allow a run to be registered again once it has a new winner.

## 0.31.0

- List a project's threads in the sidebar, above its runs, and mark the one the assistant is
  working in. You can switch threads while it works.
- Link a run to any number of threads from the run's page, and open a linked thread beside the run.
  The assistant lists the runs its thread is linked to.

## 0.30.1

- Open the assistant by default in wide windows. If you close it, it stays closed next time.

## 0.30.0

- Put the app's settings on one page. **Settings**, at the bottom of the sidebar or **Cmd/Ctrl+,**,
  holds themes, connections and the assistant's choices, which sat in separate pop-ups.
- Choose what a new run starts with: planner, rows for the final check, limits, ensemble and earlier
  runs. Save a Kaggle or OpenAI key without editing `.env`, switch notifications off, and check for
  updates.
- Make the left rail a tree. The project holds **Overview**, **Data Studio**, **Agent Lab**,
  **Code** and **Production**, and **Runs** holds each table's runs, with **+ New** beside it.
- Move **Features** into **New run**, whose steps are now **Data**, **Target**, **Features** and
  **Start**, and **Reproduce** onto each finished run, as a tab.
- Title a finished run's page with the name it has in the list, instead of its target.
- Fix **Reproduce** checking a different run from the one **Overview** shows.
- Keep the replay checks of each run while you look at another one.

## 0.29.0

- Let the assistant search Kaggle and Hugging Face, or an MCP server you add. Switch them on
  under **Connections** in **Assistant settings**. Searches run by themselves; a submission,
  an upload or any call to your own server asks you first.
- Give the assistant guides for scikit-learn and statsmodels, which it reads before it works
  with them.
- Say which tools OpenCode used, and mark a Codex tool call that failed.

## 0.28.2

- Blend the Mac title bar into the app. The strip behind the window buttons takes the colours of
  the panels below it, in dark mode, light mode and every VS Code theme.

## 0.28.1

- Fit narrow windows. In half a screen on a tiling Linux desktop, the right side of the app was
  cut off, with **Register model** and **Assistant** out of reach.
- Fix **Environment** in Code on computers without uv. The app now uses the copy it carries.
- Turn off the usage reports ONNX Runtime, a bundled library, sends to Microsoft. Set
  `ORT_DISABLE_TELEMETRY=0` to allow them.
- Stop the first setup question from keeping a processor core busy on Linux.
- Show code in a fixed-width font on Linux desktops that replace missing fonts, and hide the
  menu bar while MLAgent sets up.

## 0.28.0

- Use any VS Code colour theme. The new palette button beside the app name searches Open VSX,
  the open extension registry, or opens a `.vsix` or theme file. The theme colours the whole app,
  the code editor and the terminal. Dark and light mode each remember their own theme.

## 0.27.0

- See every project on one page. **All projects**, above the project picker, shows what
  each project holds and what it is waiting for, and edits or adds projects.
- Move many runs at once with **Sort runs** on that page. Tick runs, or a whole table,
  and choose the project they go to.
- Archive a project to take it out of the picker and the command palette. Its files
  stay, and **Restore** brings it back.

## 0.26.0

- Keep every batch check and scheduled scoring of a production model. **Monitor** charts
  the score and the largest shift over time, across versions, and says how the latest
  score compares with the same version's earlier checks.
- Keep the last 100 outcomes of each schedule, failures included.
- Fix smeared axis labels on charts, and labels that overlapped at the right edge.
- Read CSV files as spreadsheets really save them: separated by semicolons, tabs or `|`, with
  decimal commas, and in Windows or UTF-16 encoding.
- Leave out rows without a target value and say how many, instead of refusing the table.
- Train when one of several classes has a single row. The row stays in training and out of the
  holdout.
- Choose whether a target is predicted as categories or as a number, with **Predict it as** in
  New run or `--task`. Ratings and counts were always taken as categories.
- Forecast series with missing periods. They repeat an earlier value, or count as zero for
  days when nothing happened, and backtests do not score values that were filled in.
- Say what is wrong when a two-class table has too few rows of one class.
- Choose which of two classes a run is asked to catch, with **Outcome to catch** in New run
  or `--positive`. Average precision, the cut-off in Diagnose, the chance in Try it and a
  registered threshold follow it. It was always the second class in sort order, such as
  `legit` of `fraud` and `legit`, and still is when nothing is chosen.
- Delete dataset versions, feature sets, threads and whole projects. Dataset versions,
  conversations and a project's runs and files move to the system Trash. MLAgent first says
  which runs trained on the data, and stops the schedules that need it.
- Refresh a dataset from its file after its first version was deleted.

## 0.25.0

- Run the desktop app on Linux, x64 and arm64. A `.deb` for Debian and Ubuntu and a `.tar.gz`
  for the rest carry the engine like the Mac app does. The app says when a new version is
  out and links to it.
- Fix an error on Linux when a Python session is reset.

## 0.24.0

- Show new users a short tour of the app. Skip it at any step, and take it again with
  **Take the tour** in the command palette.
- Let the assistant answer questions about MLAgent itself. It reads the guide, which the
  Mac app now carries, and the guide gained a section on first steps.

## 0.23.0

- Update the Mac app by itself. It fetches a new release in the background, checks it
  and installs it when you quit, or right away with **Restart now** in the sidebar. An
  update never replaces the app while a run is training. An app that runs from a source
  checkout shows a **Download** link instead. Versions up to 0.22.1 need one last
  manual download.
- Open the app after an update without an internet connection.

## 0.22.1

- Fix the Claude Code planner for subscription logins. It ended every run after the
  baseline with "Not logged in", because MLAgent started Claude Code in a mode that
  ignores `claude auth login`. The planner now needs Claude Code 2.1.169 or newer.

## 0.22.0

- Let the planner propose new inputs, such as a ratio of two columns, with each
  experiment. They are computed inside every fold and shown in the plan.
- Give numeric predictions a range that holds about 90% of the time, in **Try it**,
  exported files, the local server and `mlagent predict --range`.
- Recognise dates and free text while checking the data, and offer to use their
  parts as inputs. Dates and text that hardly repeat are no longer used as they
  are, and columns with many categories no longer end an offline run.
- Queue runs. **Start run** adds to a queue while another run trains.
- Start a search from the best settings of earlier runs on the same data and
  target, including scheduled re-runs. Turn it off with `--no-reuse`.
- Check each candidate on a sample first when a table is large, and train only
  those that are not clearly behind on every row. Set the size with `--screen-rows`.
- Forecast up to 500 series from one table, and use outside inputs such as a price
  or a holiday flag.
- Schedule batch scoring with a production model. It writes fresh predictions daily
  or weekly and notifies you when the data has shifted.
- Write a self-contained `report.html` with charts for every run. **Open report**
  opens it, and `mlagent report` writes one for an older run.
- Install the Mac app without a source checkout. On first launch it offers to set up
  Python and the libraries in its own folder.
- Show the leader, a time estimate, what comes next and when the search has gone
  flat while a run trains.
- Explain each suspected leak with evidence, and decide on it in the same place.
- Turn **Try it** into a live what-if. It starts from a typical row and updates as you
  change inputs, with the effect of each one. This replaces **Explain prediction**.
- Move the tools to the left rail, grouped as **Data**, **Train** and **Ship**. Tabs on
  top now hold open runs and setups only, and name the data, the model and the date.
  The runs list fits more runs and keeps the open one in view. **Overview** lists what
  needs a decision.
- Fix a run that crashed while packaging an ensemble winner with a feature set.
- Fix the run page of a failed run, which did not open.

## 0.21.0

- Open a finished run on its answer: the winner, its score and the likely range,
  then every experiment ranked, with those too close to call grouped first. Sort by
  speed, size or run order. Evaluation Studio, Playground and Experiment Studio are
  now the **Diagnose**, **Try it** and **Experiments** tabs of the same page.
- Pick a two-class cut-off from what mistakes cost. Enter the cost of a missed case
  and of a false alarm in Diagnose, and register the winner with the result.
- Rename, star and delete runs from **More actions**. Deleting moves the folder to the
  system Trash. Putting it back restores its name and project.
- Read Excel files in New run, batch predictions, monitoring and the command line.
- Optimise for average precision (two classes) or log loss.
- Add class probabilities to command-line predictions with `mlagent predict --proba`.
- Show a desktop notification when a run finishes while another app is active.
- Use one score per run on every screen, round it to what its uncertainty supports
  and show plain model names. The smallest text is now 12 px.
- Fix **Next** in the row inspector, which was disabled when more rows existed.

## 0.20.0

- Try an ensemble of the leaders at the end of every search. Weights come from
  the validation predictions already saved. The ensemble is measured only when
  weights learned on the other folds beat the best single model, and it wins
  only on its own cross-validated score. The run page shows what the winner
  averages. Turn it off on the review step or with `--no-ensemble`.
- Run the offline sequence to the experiment and time limits instead of stopping
  after three experiments without improvement, as Optuna already did. The
  default limit is now 14 experiments, which covers the whole sequence.
- Fix Reproduce reporting "different" for random forest regression winners.
  Forest predictions are now summed in tree order, so they no longer change in
  the last digit between calls.
- Fix training that slowed by an order of magnitude on a busy machine. OpenMP
  threads no longer spin while idle and default to four at most. Set
  `OMP_NUM_THREADS` or `KMP_BLOCKTIME` to override.

## 0.19.0

- Give the chat assistant the app's own tools through a local MCP server: runs,
  datasets, validation diagnostics, promotion checks and reviewable experiment
  proposals. Each research thread holds its own Agent Lab proposal.
- Package a local Python experiment as a real run that can be compared,
  reproduced, registered and served.
- Set per-project promotion checks. A failing check blocks Promote.
- Find weak groups, fit learning curves, explain single predictions, preview
  probability calibration and keep a reviewed threshold in a registered version.
  Scores carry bootstrap intervals.
- Complete code from the live Python session, browse its variables and open a
  DataFrame in Data Studio.
- Compare dataset versions and import a query from PostgreSQL, MySQL, SQLite,
  DuckDB or S3.
- Start in dark mode. A saved light-mode choice is kept.
- Fix prediction time per 1,000 rows, which was divided by the size of the last
  validation fold instead of the timed sample.

## 0.18.1

- The sidebar lists runs only. Switch threads from the thread name at the top of
  the assistant.

## 0.18.0

- Keep Overview, Data Studio, Features, New run, Agent Lab and Code as fixed tabs in
  every project. Runs and studio sessions open beside them. Earlier chats moves to the
  assistant header. Forecast, cluster and feature tables share the evaluation table style.
- Continue or branch a research thread across Data Studio, Features, Code,
  Agent Lab and runs. Reopen saved work and review proposals from the conversation.
- Edit experiment plans in Python, queue structured changes as candidates
  and reopen earlier code revisions without replacing newer edits.

- Revisit setup steps, pick saved dataset versions and restore the previous
  draft after a reset or replacement. Check training limits, forecast windows
  and cluster inputs before starting.
- Resume open Evaluation and Experiment Studio tabs during a session and
  jump to background run results from the sidebar.

- Choose prediction, forecasting or clustering from Overview, New run or the
  command palette. Use More actions on a completed run for reports, forks, scheduling and replay.

- Edit generated pipeline settings in a synchronized graph and track execution.
- Use a separate Python console, IPython notebook magics, table previews,
  saved PNG plots, kernel controls and project environments.
- Open project code in VS Code or Cursor and evaluate trusted custom estimators,
  transformers and scorers on saved development splits.

## 0.17.0

- Add XGBoost, LightGBM, CatBoost, Extra Trees, KNN, voting, stacking and
  blending to supervised experiments.
- Choose classification metrics, weights or fold-local resampling. Run
  seeded Optuna TPE sweeps with median pruning and resume support.
- Forecast one regular series with expanding backtests and seasonal analysis.
- Fit K-means and Gaussian mixtures with automatic cluster counts, saved
  assignments, cluster profiles and prediction on new data.

## 0.16.0

- Build, preview, save and branch project feature sets in **Features**.
- Fit derived features and optional top-K selection inside each training fold.
  Inspect selected columns and compare raw input importance across runs.
- Carry feature recipes through training, replay and standalone Python prediction.
  Time-based features use strictly earlier fitted history.

## 0.15.0

- The project overview connects each completed run to its dataset, evaluation,
  experiments, Python editor, replay checks and production version.
- **Reproduce** rebuilds a winner offline in a separate run. Compare fold
  scores and predictions on the same rows without rescoring the holdout.
- Export and open portable replay ZIPs in the desktop app or with
  `mlagent reproduce`. Training data is optional and excluded by default.
- New runs record file checksums and row fingerprints. The registry checks the
  saved files before registration and includes replay results in the model card.

## 0.14.0

- **Production** adds a project model registry with versioned predictor
  snapshots, model cards, approval notes, promotion, archiving and rollback.
- Serve a production version through a token-protected local FastAPI endpoint
  and test requests from the desktop. Export a standalone service with a
  Dockerfile or a compatible numeric pipeline as ONNX.
- Monitor input and prediction drift, changes in missing values, rejected
  requests and latency. Compare two versions on the same batch, measure
  performance on labeled rows and save predictions to CSV.

## 0.13.0

- The project **Code** tab adds a Python editor, Jupyter v4 notebooks with
  text output, and a POSIX terminal. Project files and Python sessions stay
  separate when you switch projects.
- **Open in Python** turns a completed run's winner into an editable script.
  Compare custom estimators on the same development folds without rescoring
  the holdout or rewriting the original run.
- The editor checks for external file changes before saving or running scripts.
  Scripts, notebooks and shell commands execute with your local permissions.
- The profiling step now flags exact copies of the target even when the
  single-feature regression test misses them.

## 0.12.0

This release brings the workspace, data, evaluation, experiment and agent features
developed since 0.7.0 into one release.

- Projects organize runs, tabs, conversations and research goals. Project context
  follows the assistant between workspace views.
- Data Studio previews tables, profiles columns and saves versioned transformations
  that can become training inputs.
- Evaluation Studio inspects out-of-fold predictions, classification and regression
  errors, and performance across groups. Playground scores individual inputs or
  exports predictions for a file.
- Experiment Studio builds and branches explicit candidate queues. It supports
  editable pipelines, hypotheses, notes, tags, paired comparisons, one or two
  workers, pause and resume, and optional model size and latency limits.
- Agent Lab proposes experiments from a completed reference run. Review hypotheses
  and pipeline settings, then approve selected candidates or record a rejection.
  Proposals and decisions persist locally across restarts.
- Project memory stores dataset definitions, constraints, leakage risks, lessons
  and questions. The assistant offers Ask, Explore, Plan, Build, Experiment, Debug
  and Review modes. These modes guide the assistant, with permissions controlled
  separately.
- Autopilot executes the reference and approved candidates in order, checking the
  time budget and optional validation target between candidates. Fits can exceed
  the time budget. A qualifying reference can stop the queue immediately.
- Offline planning uses strategies and compatible experiment history. Codex, Claude
  Code, OpenCode and OpenAI can interpret goals and project memory. Provider calls
  can incur costs. Proposed pipelines pass policy and required exclusion checks.
- Website source and download links are included alongside the app source.

### Install or update

1. Update your ML-Agent checkout to `v0.12.0` and run `uv sync`.
2. Download the Apple Silicon DMG and drag MLAgent into Applications. The ZIP
   contains the same app.
3. Quit and reopen MLAgent. Select your checkout if prompted. The desktop app
   requires Python 3.10 or newer and uses the Python environment in that checkout.

The macOS app is ad-hoc signed and unnotarized. SHA-256 checksums accompany the
DMG and ZIP. No Intel macOS or Windows desktop binaries are included.

Existing completed runs remain available. Detailed error diagnostics require
out-of-fold files written by new runs. Project notes and histories are local.
Chat modes and written constraints guide AI behavior. Only the separate Agent Lab
approval workflow creates the bounded experiment queue.

Branches reuse their reference run's holdout. Using holdout results to guide
subsequent decisions can bias the estimate. Use validation evidence for planning
and independent data for a final assessment.

### Verification

- Python and Node test suites cover training, validation, project ownership,
  memory, proposal approval, rejection, branching and stopping targets.
- The Electron smoke test exercises the project workspace, Data Studio,
  Evaluation Studio, experiment queues, restart persistence and Agent Lab approval.
- Release checks verify app metadata, the code signature, archive integrity,
  the DMG contents and asset checksums.

Live AI provider calls are not part of release verification. Tests use offline
planning and provider stubs.
