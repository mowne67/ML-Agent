# MLAgent guide

The full reference. For a quick start, see the [README](../README.md).

MLAgent works on tables: CSV, Parquet and Excel files, and query results. Columns of free text,
such as reviews, tickets or notes, are inputs like any other, and you can also
[find topics, sentiment and more in them](#text). MLAgent does not open images, audio, PDF or Word files.
Put their text in a column of a table first.

- [Command line](#command-line)
- [Kaggle datasets](#kaggle-datasets)
- [Desktop app basics](#desktop-app-basics)
- [First steps in the app](#first-steps-in-the-app)
- [Projects, tabs and threads](#projects-tabs-and-threads)
- [Data Studio](#data-studio)
- [Feature Engineering Studio](#feature-engineering-studio)
- [Models, forecasting and clustering](#models-forecasting-and-clustering)
- [Text](#text)
- [The run page](#the-run-page)
- [Diagnose and Try it](#diagnose-and-try-it)
- [Experiments](#experiments)
- [Code and visual pipelines](#code-and-visual-pipelines)
- [Reproduce a model](#reproduce-a-model)
- [Production](#production)
- [Recipes, recovery, forks and schedules](#recipes-recovery-forks-and-schedules)

## Command line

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

A run is one question: this table, this target, this metric and this split. Every
model tried for it is an experiment in that run, and the best one is its winner. Change
the question and you need another run, because the scores can no longer be compared. To
try more models on the same question, [add them to the run](#try-more-models).

A run stops at 14 experiments (`--max-experiments`) or five minutes (`--budget`),
whichever comes first. Planners that react to results also stop after three
experiments without improvement (`--patience`). The offline and Optuna planners
follow a fixed list or a sampler, so they run to the limits instead.

When the search ends, the run checks whether an average of the leaders scores
better (`--no-ensemble` skips this). See
[Ensemble of the leaders](#ensemble-of-the-leaders).

A run looks at the completed runs beside it first. If one asked the same question
(the same data or file, target, metric, split column and feature set), up to three of its best
settings are tried right after the baseline. With identical data and split, settings
already scored are not repeated. If the earlier run drew a different holdout, some of
today's held-out rows helped choose those settings, and the run says so. Use
`--no-reuse` to start from nothing.

On a table of 50,000 rows or more, each candidate is scored on 10,000 rows first
(`--screen-rows`, `0` disables). A candidate that trails the leader on every fold and
by more than twice the fold spread is not trained on the full table.

Data can be a CSV, Parquet or Excel (`.xlsx`, first sheet) file. A CSV can separate its
fields with commas, semicolons, tabs or `|`. Without commas between the fields, `1.234,50` is
read as a number. Text can be UTF-8, UTF-16 or Western European Windows text (cp1252). Convert
files in other encodings to UTF-8 first, or their letters come out wrong. `--metric` takes any
sklearn scorer name, such as `average_precision` or `neg_log_loss`.

Rows without a target value are left out, and the run says how many. With three classes or
more, a class with one row stays in training and out of the holdout. With two classes, one row
of a class is too few to train on, and ROC AUC, the default metric, needs one in every fold.

A target of text, or of whole numbers with at most 20 different values, is predicted as
categories. Any other number is predicted as a number. `--task regression` or
`--task classification` overrides this, for example for a rating from 1 to 10.

With two classes, a run catches the second one in sort order: `legit` when the classes are
`fraud` and `legit`. `--positive fraud` chooses the other. `average_precision`, `f1`,
`precision`, `recall` and `jaccard` then score that class, and the cut-off in **Diagnose** and
the chance in **Try it** are about it. The other metrics treat both classes alike. Without
`--positive`, `f1`, `precision`, `recall` and `jaccard` score the class named `1`, as
scikit-learn does. A run started with `--recipe` keeps the choice of its parent, and
`--positive=` takes it back.

Each run writes a predictor, schema, leaderboard, run record and report to
`runs/<timestamp>/` by default. `report.html` is one file with charts and no outside
links, so you can send it to someone. `mlagent report runs/<id>` writes it for an older
run. Score new rows with the predictor. `--proba` adds a `P(label)` column for each
class. For numbers, `--range` adds the low and high end between which about 90% of
validation rows landed:

```bash
uv run mlagent predict runs/<timestamp> new_rows.csv --proba --out predictions.csv
```

## Kaggle datasets

Create an API token at https://www.kaggle.com/settings/api. Save it in the app under
**Settings** → **API keys**, put `KAGGLE_API_TOKEN=...` in `.env`, or run `uv run kaggle auth login`. Then search, and run on any table:

```bash
uv run mlagent kaggle search "heart disease"     # JSON: ref, title, size, licence
uv run mlagent kaggle tables owner/dataset       # the CSV and Parquet files inside
uv run mlagent run kaggle:owner/dataset/heart.csv --target target --planner fake
```

The file name can be left off when the dataset holds one table. Tables are downloaded once
into `~/.cache/mlagent/kaggle/` and never refreshed; delete that folder to fetch a newer
version. Tables over 500 MB are refused. Check each dataset's licence before you use it.
In the desktop app, **Search Kaggle** on the New run screen does the same.

## Desktop app basics

```bash
uv sync
cd gui && npm ci && npm start
```

The app runs the same CLI. Before any training it shows which columns the gate will
drop, with the evidence for each suspected leak, and asks whether you will know the
value at prediction time. Dates and free text are listed too. Models read
[free text](#text-as-an-input) as it is, and dates that hardly repeat are left out. Tick the
offer to use their parts instead, such as month and weekday or the number of words. This adds
ordinary steps to the run's feature set, so you can edit them in the **Features** step.

While a run trains, its page shows the best score so far, how long is left and what
comes next. When the search has gone flat it says so, and **Stop and keep best**
packages what has been measured. **Start run** reads **Add to queue** while another run
trains. Queued runs start in order and wait on the **Runs** page, where **×** removes one. The
queue is saved: runs still waiting when you quit are there the next time you open MLAgent. They
do not start by themselves. **Start the queue**, on the **Runs** page and on **Home**, starts them.
To have them start as soon as the app opens, switch on **Start waiting runs when MLAgent opens** in
**Settings** → **New runs**.
Select an experiment to compare it with the leader fold by fold.
Runs land in `runs/` as usual. Set `MLAGENT_PYTHON` if the interpreter is not `.venv`.

Use the sun/moon button beside the app name to switch between dark and light mode. The app
starts in dark mode and remembers your choice. The thread takes the wide middle of the
window, and a page opens to its right. Two buttons at the top right of the page belong to it: **×** hides it, so the thread
has the window to itself, and the arrows give the page the whole window. **Thread**, left of the tabs, then brings the thread back,
and **Cmd/Ctrl+J** does both. The app remembers the choice. **Settings** has no thread beside it. In a window under 1,100
pixels, the thread starts closed so the dataset and experiment results have room. Drag the
thread's right edge to make it wider or narrower, from 300 pixels up, with at least 420
left for the page. The app remembers the width. Double-click the edge to put it back. With the
edge focused, the left and right arrow keys resize it.

**Hide sidebar**, beside the sun/moon button, folds the sidebar away, and the same button at the top
left brings it back. **Cmd/Ctrl+B** does both. The app remembers the choice, and **Settings** always
shows the sidebar, because its sections are listed there.

A **?** beside a heading or a line opens the longer explanation: how a number was made and what to
watch out for. Escape or a click elsewhere closes it.

When the app refuses an action or an action fails, it says why in a notice under the title bar,
for example "Finish the current action before switching threads." The notice stays until you
dismiss it with **×**. It does not stop you from using the rest of the window. Questions that
need a yes or no, such as deleting a run, still ask in a system box.

### Settings

Choose **Settings** at the bottom of the sidebar or press **Cmd/Ctrl+,**. The sidebar then lists the
sections, and **Back** returns to the page you came from. In a narrow window the menu button shows
the list. Choices are saved as you make them.

- **General** switches notifications about scheduled work on or off, shows the version, checks for
  updates, starts the tour and lists the keyboard shortcuts.
- **Appearance** holds the [themes](#themes).
- **New runs** sets what a new setup starts with: planner, rows for the final check, time limit,
  experiment limit, ensemble, and starting from earlier runs. A setup that already has a table keeps
  its values. **Restore defaults** goes back to MLAgent's own. **Queue** says whether runs left in the
  queue start when the app opens. That is off at first.
- **Engines** installs or removes [PyTorch](#pytorch) for neural networks, and
  [Text embeddings and Text models](#text-engines) for free text.
- **Assistant** has the agent, permissions, model, reasoning and mode. They are the same choices as
  under a thread's message box and in **Thread options**, so a change in one place shows in the other.
  **Training** lets the assistant [start training without your click](#let-the-assistant-start-training).
  That is off at first.
- **Connections** switches on [outside services](#assistant-connections) for the assistant.
- **API keys** saves a Kaggle token and an OpenAI key in the `.env` file of the MLAgent folder, as plain
  text that only your account can read. The app never shows a saved key again. **Remove** deletes it.
  A key already set in your environment wins over a saved one.

### Themes

On [Omarchy](https://omarchy.org) MLAgent wears the desktop's theme, as T3 Code does there, and changes
with it while it is open. Choosing another theme or pressing the sun/moon button stops that. Select
**Omarchy** in **Settings** → **Appearance** to follow the desktop again.

MLAgent can also wear any VS Code colour theme. Open **Settings** → **Appearance**.

- Type a name such as Dracula, Catppuccin or Tokyo Night, press **Search** and choose **Add**.
  The search covers Open VSX, the open extension registry, and leaves out icon themes.
- Some themes are only on the VS Code Marketplace. Download the extension's `.vsix` there and
  choose **Open theme file…**. A theme's `.json` or `.tmTheme` file works too.
- Adding an extension adds all its themes and switches to one of them. Select another in the
  list to try it, or **Remove** the extension.

A theme colours the window, the code editor and the terminal. MLAgent adjusts a text colour that
would be hard to read, so a shade can differ from VS Code. On a Mac the title bar takes the
theme's colours too. Dark and light mode each remember their own theme, and the sun/moon button
switches between the two. Select **MLAgent Dark** or **MLAgent Light** to go back.

Added themes stay on this computer and work offline. MLAgent contacts Open VSX only when
you search or add a theme. It reads the colours and never runs an extension's code.

## First steps in the app

### The tour

The first time you open the app, a short tour points at each part of the window. **Next**
and **Back** move through it, and **Skip tour** or Escape ends it. To see it again, open
the command palette with **Cmd/Ctrl+K** and choose **Take the tour**, or find it in **Settings** → **General**.

### Your first run

1. On **Home**, choose **Predict** under **Start a run**, or choose **New run** in the sidebar. Drop a CSV, Parquet or Excel
   file, choose **Browse files**, search Kaggle, or pick a sample dataset: Breast cancer,
   Wine or Diabetes. The samples need no account or download.
2. Under **Target**, choose the **Column to predict** and where the model will be used.
   **On new rows like these** shuffles rows at random. **On new groups** keeps all rows of
   one customer, for example, together. **On future data** trains on earlier rows and tests
   on the most recent ones. **Rows for final check** is the share held out until the end,
   20% unless you change it. **Predict it as** is worth setting for ratings and counts: with
   at most 20 different whole numbers they are taken as **Categories** unless you choose
   **A number**.
3. Select **Check the data**. It says how many rows have no value to predict and are left
   out, and which classes have a single row. With two classes, **Outcome to catch** names the
   one you want to find, such as `fraud`. It starts on the second in sort order, which is
   `legit` for `fraud` and `legit`. Decide on each suspected leak, then set the metric, planner,
   time limit and experiment limit under **Search settings**. The defaults are the offline
   sequence, 300 seconds and 14 experiments. Change them in **Settings** → **New runs**.
4. Select **Start run**. The page follows the search and opens on the winner when it ends.

These planners choose what to try next:

- **Offline sequence** tries a fixed list of models. It needs no account and is the default.
- **Optuna** runs an offline Bayesian search. It needs no account either.
- **Claude Code**, **Codex** and **OpenCode** use the login of that command-line tool.
- **OpenAI API** needs a key. Save it under **Settings** → **API keys**, or set `OPENAI_API_KEY` in the environment.

### Ask about the app

The assistant keeps its replies short. Ask for more detail when you want it.

The assistant can answer questions about MLAgent itself, such as "How do I schedule a
run?" or "What does Too close to call mean?". It looks the answer up in this guide, which
comes with the app. It needs Claude Code, Codex or OpenCode installed and signed in. If it
says that one was not found, install that tool or choose another under the message box.

## Projects, tabs and threads

The sidebar has three parts. Under the project's name are **New thread**, **New run** and
**Search**. Below them are the project's [threads](#threads). Under **Library** is what the
project keeps: **Data**, **Runs**, **Experiments**, **Models** and **Code**.

The window has three layouts. **Home** and an open thread have the centre to themselves. A
Library page, a run or a setup is a page: it has the tab bar above it and the current thread
between it and the sidebar. You can open and use every page by hand, and [the assistant works the same
pages](#pages-the-assistant-works).

### Home

A project opens on **Home**, and **New thread** or **Cmd/Ctrl+N** returns to it. Type a question under **What do
you want to predict?** and choose **Start thread**. The message starts a thread named after its
first line, and the thread opens in the centre. Attach a table and say what you want to predict,
and the assistant can leave a [run plan](#run-plans) for you to review.

Under **Start a run**, choose **Predict** for classification or regression, **Forecast** for a
time series, **Cluster** to group similar rows or **Text** to
[read a column of texts](#read-texts-without-a-target). These choices also appear in **New run** and
the command palette. A project without runs lists the sample datasets there too. Once a run has
finished, select it in **Model workflow** to inspect its data, evaluate the winner, reproduce it
or open its registered model. Below are saved analyses and the project brief.

### What needs a decision

MLAgent keeps a reminder for shifted data or failed scheduled scoring, a plan waiting for review,
an interrupted run, a winner that did worse on held-out rows, a model ready to register, and a
project without a goal. A reminder about a run shows at the top of each thread the run is linked
to, and a plan in the thread that asked for it. That thread moves under **Needs you** in the
sidebar. The rest are on **Home**: shifted data, failed scoring, a missing goal and runs linked to
no thread. **Project reminders** in the sidebar says how many of those are left to do. **×**
dismisses a reminder until it changes.

### Runs

**Runs**, in the Library, lists the project's runs grouped by data and target. Each is named
after its winner and how many models it tried, such as **Random forest, best of 14**, with the
date, the threads it is linked to, the score and its metric. A tag marks a run whose model is
registered or in production. The search box filters by dataset, target, model or planner. The
sidebar shows **Training** beside **Runs** while a run trains, or how many wait in the queue.

**New run** has the steps **Data**, **Target**, **Features** (optional) and **Start**. A
finished run's page has the same name as its row in the list, and holds what you do with that
run: the tabs **Results**, **Diagnose**, **Try it** and **Reproduce**, and links that open it in **Experiments** and **Code**.

### Projects

Use **+** beside the project
picker to create a project. **Edit project** changes its name, goal and notes. The desktop
keeps projects and run membership in `runs/.workspace/projects.json`. Existing runs and
standalone CLI runs appear in **Local workspace** by default. Open a completed run and choose
**More actions** → **Move run** to organize it once you have a second project. Its files and legacy run chat move together. Research threads stay with their original project.
To move several runs at once, use **Sort runs** on the **All projects** page.
Desktop runs use the active project. CLI forks with a known `--parent-run` and newly
configured scheduled runs inherit their source project when first indexed. Schedules
still apply to a dataset and target across the checkout.

**Edit project** → **Delete project** moves the project's runs, dataset versions, registered
models, analyses, code and conversations to the system Trash and stops its schedules. The
project itself cannot be restored. A run put back in `runs/` opens in **Local workspace**, which
cannot be deleted. Stop the project's run and empty its queue first. Empty the Trash to free the disk space.
To keep a run, move it to another project first. It keeps its scores and model, but its dataset
version is deleted with the project, so it can no longer be resumed, forked or checked against its rows.

### All projects

**All projects**, above the project picker, opens a page with a card for every project.
A card shows the goal, how many datasets, runs and production models the project has,
what it is waiting for and when its latest run finished. Select a card to open the
project. The pencil on a card edits its name, goal and notes, and holds **Delete project**.
**New project** adds one.

**Sort runs** on that page lists every run by project and table. It appears once you
have a second project. Tick runs, or the box beside a table to take all of its runs.
Then pick a project under **Move to** and choose the **Move** button, which says how
many runs it will move. **Filter runs** narrows the list by table, target, model or
planner. Ticked runs stay ticked while the filter hides them, and the bar says how many
are hidden. The list leaves out a run that is training or waiting until it has finished.

**Archive**, the box on a card, takes a project out of the project picker, the command
palette and the **Move run** list. Archiving deletes nothing. The project's runs,
datasets, models and conversations stay on disk, and its schedules and model server keep
running. The page lists archived projects at the bottom, where **Restore** brings one
back. You cannot archive **Local workspace**, or a project while one of its runs is
training or waiting.

### Tabs

Tabs hold open runs and a setup that has data. Each names its model, with its data, target and
date below. When they do not all fit, **All** lists them. Each project restores its
tabs on this device. **Ctrl+Tab** and **Ctrl+Shift+Tab** cycle through them. Closing a tab leaves the run on disk and training
continues. A sidebar notice links to the result when a background run finishes.
If MLAgent is not the active app, a desktop notification says that the run finished.
Returning to an open run during the session restores your work in its **Diagnose**,
**Try it** and **Reproduce** tabs, including inputs and predictions.

### Threads

A thread is one piece of work with the assistant: its conversation, and the runs and data it
touched. A conversation belongs to a thread of the project, not to a run. The sidebar lists the
threads in three groups. **Needs you** holds a thread that waits for you: the assistant asks for
permission, a plan is ready to review, or one of its runs stopped, lost score on held-out rows or
has a model to register. **Working** holds a thread whose assistant is busy or whose run is
training or queued, with how far the run is. **Recent** holds the rest, each with the score of its
latest run. In every group the thread with the latest message comes first. The dot beside a thread is
amber when it needs you and pulses while it works. **Main** is the project's first thread.

Select a thread in the sidebar to open it in the centre of the window. Open a run or a Library
page and it takes the right of the window, beside the thread. **×** at the top right of the page hides it again.

Send a message from **Home** for a fresh thread. **New thread · Name it first** in the command
palette makes one with a name of your own. **Thread options** → **Rename this thread**
changes the name later, and **Branch this thread** copies the discussion, linked work, current
setup and reference run to a new thread, which names the one it came from in the sidebar. You can
read or start another thread while the assistant works.

Threads work side by side: each has an agent of its own, and any number can be busy at once. A second
message to a busy thread waits until its agent has finished. **Stop** ends the agent of the thread you
are in and no other. Threads of one project share its code folder, so two agents can change the same
file. When their work overlaps, the list of changed files says that some of it may be the other
thread's. Runs still train one at a time, whichever thread started them.

Each thread has its own setup draft during the session. **New run** returns to that draft.
Saved datasets, feature sets, code files, runs and project memory are shared within the project.
Each thread keeps its own queue and suggestions in **Experiments**.

Runs belong to the project, so any thread can open any run, and a run can be linked to several
threads. A run is linked to the thread that started it and to a thread whose assistant looked at
it. To link one yourself, open the run and choose **Link to a thread…** under its title. The
threads it is linked to are listed there: select one to open it beside the run, or **×** to unlink it.
Unlinking removes the run's cards from that conversation and leaves the run alone. The top of a
thread lists the runs it is linked to, and the **Runs** page names each run's threads.

**Delete this thread**, beside **Branch this thread**, moves the open thread's conversation to
the Trash and drops its open suggestions. What was saved from it stays in the project, and its branches stay in the list. **Main** cannot
be renamed or deleted. Empty it with **Clear conversation** in **Thread options**.
Unsent messages and attachments survive tab switches during the session.
After **Reset setup** or a dataset replacement, **Restore setup** brings back
the previous draft until you dismiss it, replace it again, start training or
quit the app. If a new file fails to load, the existing setup stays in place.

### Command palette

Use **Cmd/Ctrl+K**, or **Search** in the sidebar, to search commands, threads, projects and runs across the checkout. Navigate
with the arrow keys, select with Enter or dismiss with Escape. The palette leaves out
archived projects and their runs.

### Holdout reuse warning

The **Runs** page groups each project's runs by data file and target column. Matching split
settings on the same file trigger a warning about possible reuse of holdout rows.
Selecting the best score on a reused holdout can make the estimate optimistic.

### Assistant

The conversation follows you across tools. Open a linked dataset version, saved
feature set, run or code revision directly from the thread. The first time you open
a tool in a thread, it opens that thread's current dataset version, feature set or
code file. **Earlier chats**, at the top of the thread, opens read-only setup
and run conversations from previous versions. New conversations are stored under
`runs/.workspace/` and stay in their thread when training starts.

With a completed reference run, type a short objective in the assistant and choose
**Use as goal** to copy it to **Suggest candidates** in Experiments. The thread then links to the
suggestions, where **Review in Experiments** opens them and **Dismiss** drops them.

Type **@** in the message box to name a run or a dataset version of the project. Keep typing to narrow
the list, and choose with Enter, Tab or a click. The message keeps the name, and the assistant is told
exactly which run or version it stands for. Type **/** at the start of an empty message for the
suggested questions and for commands: **/run** sets up a new run, **/data**, **/runs**, **/experiments**,
**/models** and **/code** open a page, and **/new**, **/branch**, **/rename** and **/clear** act on the
thread. Escape closes the list.

The assistant works in the project's own code folder, `runs/.workspace/code/<project>/`. The scripts
and notebooks it writes land there and appear on the **Code** page. If a file you have open there
changes, the page shows the new version. If you have unsaved edits or a live notebook kernel, it tells
you instead, and **Reload** opens the assistant's version. The assistant can also read this guide and
the project's finished runs, and is told not to change them.

**Edit in Python** opens a candidate as a pipeline script. **Queue plan** copies the
structured plan into the run's queue in **Experiments** as a new candidate. Custom Python logic stays
in the script. The editor keeps saved revisions in `runs/.workspace/code/<project>/.revisions/`.
Opening an older revision creates a separate working copy if the file has changed.

Claude Code, Codex and OpenCode use your own CLI login. Assistant messages can
include the project brief, summaries of up to eight recent runs, the thread's
recent links, reference run, objective, setup and active tool context. Keep secrets
out of project notes and scripts. Each project has its own code folder, but this is no wall between
projects: an agent's commands run with your account's permissions, as far as its own settings allow.

- **Replies stream** as they are written. Messages sent while the thread's agent works wait in a queue.
- **Formatting:** a reply shows its lists, tables, headings, quotes and code as written. A web link
  opens in your browser, and hovering over it shows the address. Only web addresses become links.
- **Steps:** what the agent does between two replies folds into one row, such as **4 steps**, beside
  the latest step. Select the row to list them all. It says when a step failed.
  The last line of a busy thread names the step it is at.
- **Cards:** a run, dataset version, feature set, plan or script the thread touched shows as a card
  that opens it. A run's card adds the run's score, or how far it is while it trains.
- **Permissions:** *Auto* lets Claude Code act on what it judges safe and keeps Codex sandboxed to the
  project's code folder without network access. *Ask first* asks before every edit and every command that does more than read. Either way, anything
  the agent wants beyond that appears as a card to allow or deny. OpenCode instead follows your own OpenCode
  permission settings, and *Ask first* switches it to its Plan agent, which cannot edit files but can still run commands.
  It can ask before it reads this guide or a run, because they are outside the code folder.
- **Agent and permissions** are the two pickers under the message box. The line below them sums up the permission. Rest the pointer on it, or open **Settings** → **Assistant**, for the whole of it. **Model and effort** are chosen per agent in **Thread options**, or in **Settings** → **Assistant**. Codex lists its own models.
  **Assistant mode** and **Clear conversation** are there too.
- **Changed files:** after a turn that changes files in the project's code folder, the chat lists them;
  open one to see its diff. This needs git to be installed. If the MLAgent folder is a git checkout,
  changes to it are listed too, and your staging area is not touched.
- **Charts:** ask for one and the agent's reply is drawn as a bar or line chart.
- **Datasets:** drop one CSV, Parquet or Excel (`.xlsx`) file in the dataset box or choose a sample.
  The split preview shows planned percentages until **Check the data** returns exact row counts.
- **Run history:** use the search box on the **Runs** page to filter this project by dataset, target, model or planner.
- **Attachments:** drop files on the message box, paste a screenshot, or use **+**.
- **Ask Codex to check it** (or Claude Code, whichever is not selected) asks the other agent for a
  second opinion on a finished run, without changing files.
- **More actions** → **Schedule** on a completed run that recorded its data file repeats the run with the same settings on the data
  file as it is by then. A separate worker continues after the window closes. A
  re-run whose cross-validation score moves by more than the previous winner's fold deviation raises a notification
  while the app is open and marks the run's group on the **Runs** page. The run page shows the latest scheduled result and
  lists earlier ones under **Past outcomes**.

### Assistant tools (MCP)

The chat assistant gets the app's own tools as a local MCP
server (`python -m mlagent.mcp`), scoped to the project and thread of the
conversation. It can list runs and dataset versions, profile and query a dataset
with one read-only SELECT, compare two versions, inspect validation results, find
weak groups, explain a row, fit a learning curve and run the project's promotion
checks. A run, dataset or proposal a tool touched is linked in the thread.
It can also list the registered versions, and try up to 20 records on one to see what its server would answer.
Two tools do what you asked for at once: `save_dataset` saves the result of a SELECT as the next version of a dataset, and
`register_model` adds a run's winner to the registry as a candidate. Neither changes or removes what is there. `show` opens a page.
Seven tools propose the next step, and none of them trains, saves data, registers or serves anything by itself.
`propose_experiments` leaves up to five validated plans for you to edit and approve in
**Experiments**. Each research thread can hold one open proposal. `propose_run`,
`propose_more_models`, `propose_query`, `propose_registration`, `propose_live` and
`propose_project` each leave a card in the thread, described below. Claude Code, Codex and OpenCode each start the server themselves, next to
any servers you configured.

### Pages the assistant works

What the assistant looks at or changes opens beside the thread while it works, so you can follow it and carry on by hand:

- Profiling a dataset opens **Columns** in **Data**. A query opens **SQL** with the query and its rows. Comparing two versions
  opens **Versions**, and a version it saves opens as a table.
- Inspecting validation opens **Diagnose** on that run, at the cut-off it tries, and a search for weak groups lists them there.
  Explaining a row opens **Try it** with that row. A cut-off the assistant only tries does not become yours.
- Registering or trying a model opens **Models**. Suggested experiments open in **Experiments**. A script it writes opens in
  **Code**, if it opened no other page. A run it starts opens as it trains.
- A query or registration it suggests opens filled in, and so does a run plan while **New run** is empty.

Ask it to open any page, such as "show me the versions of this table". Once you click or type in a page, the assistant leaves
the pages where they are until your next message. It still links what it touched in the thread. The pages also stay put in a window
under 1,100 pixels, and while Settings or a dialog is open.

The assistant knows what you change by hand. Your next message tells it, without showing it in the thread: tables you add, transform or
delete, runs you start, stop, name, move or delete, models you register, approve, promote or serve, promotion checks, schedules, files you save
in **Code**, project notes, the **New run** setup, the experiment queue and the cut-off in **Diagnose**. It also hears when a run finishes. If you
change something while it works, it hears with its next step. A new thread hears about the last day. The list is kept on this computer, in
`runs/.workspace/<project>.changes.jsonl`, and is sent to the agent you chose with your message.

### Cards the assistant leaves

A card names a step and gives the assistant's reason. Nothing happens until you press its button. Most
buttons open the page for that step with everything filled in, and you confirm it there.

- **Run plan** opens **New run**. See [Run plans](#run-plans). **Start now**, here and on **Try more models**,
  trains without the page in between. It uses your defaults from **Settings** → **New runs** and leaves out
  columns suspected of leaking the target.
- **Try more models** adds experiments to a finished run. **Review and start** opens the run with the
  number of experiments and the time limit filled in.
- **Query** holds one SELECT over a dataset version, or over two joined ones. **Open in Data** puts it in
  the query box, where you preview the result and can save it as a new version.
- **Register a model** suggests a run's winner. **Review and register** opens **Models** with the name,
  notes and any cut-off filled in.
- **Put a model live** takes a finished run or a registered version. **Put live** registers it if needed, approves
  and promotes it if your promotion checks pass, and starts its server on this computer.
- **New project** creates a project with a name and goal and opens it. The conversation stays where it was.

A card can only name a run or a dataset version of the project. If it is deleted later, the button is off.

### Let the assistant start training

By default the assistant only proposes, and you start each run. To let it train by itself, switch on
**Let the assistant start training** in **Settings** → **Assistant** → **Training**, or choose **Let the
assistant start runs itself** on a card. The line under the
message box then ends with "It can start training."

- A **Run plan**, **Try more models** and candidates for **Experiments** start without your click. The
  card then reads **Open run**. Every other card still waits for you.
- The planner is yours, from **Settings** → **New runs**. So are the time limit and experiment limit: a
  proposal can ask for less, never for more.
- One message can start up to three runs. Further proposals stay as cards for you to start.
- Columns suspected of leaking the target are left out, as when you allow none of them in **Check the
  data**. The run's page lists them under **Kept out of training**.
- It works in *Auto* only. With *Ask first*, every card waits for you.
- Runs train one at a time, so one can wait in the queue. **Stop and keep best** and **×** on the
  **Runs** page work as for your own runs.

If a run cannot start, for example because library updates make new scores incomparable, the thread says why
and the card stays.

### Run plans

Ask the assistant to plan a run, for example "Predict which customers will churn" with the table
attached. It leaves a **Run plan** card in the thread with the table, the column to predict, where
the model will be used, the share of rows held out, a metric if it chose one, and its reason.

**Review and start** opens **New run** at the **Target** step with those settings filled in. From
there the run is yours: change anything, select **Check the data**, decide on each suspected leak
and select **Start run**. Nothing trains until you do, unless you
[let the assistant start training](#let-the-assistant-start-training). The planner, time limit and experiment
limit are your own defaults from **Settings** → **New runs**.

A plan can only name a sample dataset, a dataset version of the project or a table you attached
to that thread. MLAgent drops a plan that names any other file.

### Assistant connections

The assistant can also use services outside your computer. They are off until you switch them on
in **Settings** → **Connections**:

- **Kaggle** searches datasets, notebooks, competitions and forums. To train on a dataset it
  finds, search for its name under **Search Kaggle** in **New run**.
- **Hugging Face** searches models, datasets and papers.
- **Add your own** takes the name and address of any MCP server that needs no sign-in, such as an
  MLflow tracking server on this computer at `http://localhost:5000/mcp`. The address must start with
  `https://` unless the server is on this computer.

No account is used, so Kaggle and Hugging Face show what is public and may limit how often you ask.
For a server that needs a key or a sign-in, add it in Claude Code, Codex or OpenCode itself.
The assistant finds it there, and that agent's own permission settings apply to it.

Searches and reads on Kaggle and Hugging Face run by themselves. Anything else, such as a
submission or an upload, shows a card to allow or deny, in *Auto* as well as in *Ask first*. A
server you added shows a card for every call. What the assistant sends to a connection leaves this
computer. It is told never to send rows or values from your data unless you ask for that.
While a connection is on, Codex brings its other approvals to you too, even if your Codex settings
send them to an automatic reviewer. Connections need OpenCode 2 or newer.

Connections are for the assistant only. The planner that proposes experiments never gets them.

### Assistant skills

The assistant reads a guide before it works with scikit-learn or statsmodels: on pipelines,
evaluation, regression diagnostics and time series models. The guides are plain text in
`docs/skills`, adapted from Scientific Agent Skills by K-Dense Inc. (MIT license). There is
nothing to switch on. It uses the library versions that are installed and does not add packages
unless you ask.

### macOS app

On macOS, `npm run app` (inside `gui/`) installs a double-clickable `/Applications/MLAgent.app`.
The app uses this checkout; run it again after changing GUI code.

The app also carries the Python engine and uv, so it works on a Mac without a checkout.
There, the first launch offers **Set up MLAgent**. It downloads about 300 MB and
installs Python and the libraries, about 1 GB, in
`~/Library/Application Support/MLAgent/engine`. This takes a few minutes, partly because
macOS scans each new library once. A new app version updates that folder the next time
it opens. Your runs are in `engine/runs` and are left alone. **Use a source folder…**
chooses a checkout instead. The app is not notarized, so macOS may ask you to allow a
downloaded copy in **Privacy & Security**.

The app keeps itself current. When it opens, and once a day after that, it asks GitHub for
the latest release. It downloads a newer one in the background, checks it against the
checksum GitHub publishes and installs it when you quit. **Restart now** in the sidebar
installs it right away, and **Check for updates** in **Settings** → **General** asks at once. An update waits while a run is training. If the app cannot replace
itself, the sidebar links to the download. This happens when it runs from a source checkout,
or sits in a folder your account cannot change. The check sends nothing about your projects.

Opened from Finder, the app takes its `PATH` from your login shell so the planners are found.

### Linux app

On Debian or Ubuntu, `npm run app` (inside `gui/`) writes `MLAgent-<version>-linux-<arch>.deb` and a
`.tar.gz` to `dist/`, for the kind of processor it runs on. Install the package and open **MLAgent**
from the app menu:

```bash
sudo apt install ./MLAgent-<version>-linux-x64.deb
```

On another distribution, unpack the `.tar.gz` and start `MLAgent/mlagent`. It needs GTK 3, NSS and
`libgomp`, which most desktops have. The first launch works as on a Mac, with about 600 MB to
download and 1.5 GB on disk in `~/.config/MLAgent/engine`. Removing the package leaves that folder,
because your runs are in it.

The app checks for new releases too, but only links to the download, since the package manager owns
the installed files. The menu bar is hidden until you press Alt. In a narrow window, such as one tiled
beside another, the sidebar folds behind the menu button at the top left.

## Data Studio

Open **Data** in the Library. It opens Data Studio, where you can try the Wine sample, import a CSV, Parquet or
XLSX file (first worksheet), or choose **Explore in Studio** during run setup.
Imports create local Parquet snapshots under `runs/.workspace/datasets/`. Allow disk
space for a full copy per version. Local files are limited to 500 MB, 1 million
rows and 512 columns. Processing runs in memory.

- **Table** supports search, sorting and paging. **Columns** shows distributions.
  **Quality** links to rows with missing values, duplicates and outliers.
  **Correlations** compares 2–40 numeric columns using Pearson correlation.
- A column of numbers with some blank cells is read as numbers, and the blanks count as missing. If other text is mixed in,
  such as `n/a`, **Quality** marks a column that is mostly numbers with **Numbers kept as text**. **Convert…** opens
  **Convert text to numbers** in **Transform**, which turns what is not a number into a missing value.
- **Transform** previews cleanup steps. **SQL** runs one read-only DuckDB query
  against the current snapshot as `data` and an optional second snapshot as `other`.
  On Wine, try `SELECT * EXCLUDE (ash) FROM data`. Filters in Table only affect
  browsing. A SQL `LIMIT` also limits the saved result.
- **Save as new version** keeps the full query result or transformation and its
  recipe. **Versions** lets you branch from an older version or snapshot a changed
  local source file again. **Train on v…** uses the selected saved version.
- **Versions** → **Delete** moves one version to the system Trash, and **Delete all versions**
  moves the whole dataset. Do this after importing the wrong file or a sensitive one, or to
  save disk space, then empty the Trash. Other versions keep their own copy of the rows, so
  delete all of them to remove a sensitive file. Runs trained on a deleted version keep their models and scores
  but can no longer be resumed, forked or checked against its rows. Schedules that read it stop. To undo
  it, put the folder back and reopen MLAgent.
- Studio supplies column names and summary counts to the project assistant when
  you ask a question. Exploration covers the whole snapshot before training splits.
  Keep a final evaluation set separate and fit learned transformations in training folds.

### Compare versions and import from databases

In Data Studio → **Versions**, **Compare** shows rows, added, removed and
retyped columns and the columns whose distribution moved between a version and the
open one. **Connect a database or bucket** imports one SELECT from PostgreSQL,
MySQL, a SQLite or DuckDB file, or an S3 object, through DuckDB extensions that are
downloaded on first use. The connection string and keys are used once and never
saved. The query is saved with the snapshot. These imports cannot be refreshed.

## Feature Engineering Studio

1. In **New run**, choose your data and target, set the split and check the
   data. Open the **Features** step. It is optional. The target, split keys and excluded inputs cannot
   be used as ordinary feature sources. Review flagged inputs in setup first.
2. Name your set and add up to 32 transformations. Choose numeric interactions,
   quantile bins, value frequency, missing indicators, dates, text counts, the
   similarity of two text columns,
   lag or rolling mean. Each step reads original columns. To avoid encoding
   raw text or dates, tick the option to use the first input only for
   calculations. Prediction still requires that input.
3. **Preview fold 1** shows up to ten validation rows before selection.
   Optional top-K selection ranks encoded columns by univariate F scores
   inside each training fold. Leave it blank to keep all columns.
4. **Save and use in run** creates a project version. Load a saved version
   and edit it to branch. Run details show the fitted selection and let you
   compare raw input permutation importance between winners on matching
   validation partitions. Correlated inputs can mask each other's importance.
5. To see the project's saved sets without a setup, choose **Feature Engineering Studio** in
   the command palette. **×** beside a saved set deletes it for good. Runs and setups that use it keep their own copy.

Python expressions accept `x`, numeric constants, arithmetic (+, -, *, /),
`abs`, `sqrt` and `log1p`. For example, use `sqrt(x * x + 1)`. The interpreter
cannot run imports or arbitrary Python. Nonfinite results become missing.
An AI planner can add up to eight inputs of its own to an experiment, from the same
operations except lag and rolling mean. They appear in the plan, are checked like yours and
are computed inside every fold. The offline planners do not invent any.
Date parts use UTC. Lag and rolling mean use the last N observations across
the entire training table strictly before each timestamp. They require a time
split. The fitted predictor stores timestamped history and requires the clock
at prediction time. New prediction batches do not update that history.
Treat exported models containing history as sensitive.

Recipes travel with runs, forks, replay and standalone Python exports.
ONNX export is unavailable for these sets. Data Studio changes made before
training remain part of the input snapshot. For CLI runs and profiles, pass
a JSON argument such as
`--features='{"name":"Totals","steps":[{"op":"product","column":"price","other":"quantity","name":"total"}],"keep":10}'`.

## Models, forecasting and clustering

In **New run**, choose a task and load a table. To reuse a saved Data Studio
version, select it under **Project dataset** and choose **Use dataset**.
The task menu lets you switch between **Predict**, **Forecast**, **Cluster** and **Text**
without loading the data again. Select a completed step to revisit its settings.

**Classification and regression** use the original split and holdout workflow.
Select a metric after checking the data. For uneven class sizes, consider
balanced accuracy, macro F1 or, with two classes, average precision. Average precision
scores one class, so set **Outcome to catch** to the rare one first. Choose log loss
when the probabilities themselves matter. Linear SVM and ridge classifiers have none,
so a log loss run rejects them. Open **Experiments** on a completed run
to compare XGBoost, LightGBM, CatBoost, Extra Trees, nearest neighbors, a neural
network you design and three ensembles alongside the original five families.

- Voting averages class probabilities or regression predictions from a linear
  model and Extra Trees. Stacking trains a final estimator on three-fold
  predictions. Blending fits the base models on 75% of each training fold
  and the final estimator on the remaining 25%. Both use shared preprocessing
  fitted on the outer training fold and require random splits.
- Classification candidates can use inverse-frequency weights or seeded
  random over/undersampling within training folds. KNN supports resampling
  only. Stacking and blending do not offer balancing. Oversampling is capped
  at ten times the original number of training rows.
- Choose **Optuna** as planner for offline Bayesian search over five tree
  families, depth, rounds, learning rate where applicable and class weights.
  The baseline counts toward the budget. After three completed trials, a
  median pruner can stop weak candidates between folds. Only complete scores
  rank. This planner uses the time and experiment limits instead of patience.
  Replay rebuilds the winning plan without rerunning search.

### Neural networks

Open a finished run and choose **Design a neural network** under its result, or find it in the command
palette (**Cmd/Ctrl+K**). It opens **Experiments** with a network beside the baseline. You can also
choose **Neural network** as the model of any candidate there. The drawing shows your
inputs, each hidden layer and the output.

- **+** between two layers adds one. Click a layer to set its neurons with the slider or
  the number box, move it or remove it. Dragging a layer onto another moves it too. More dots
  mean more neurons, on a log scale. **Small**, **Balanced**, **Wide** and **Deep** are starting points.
- A network has 1 to 8 hidden layers of 1 to 512 neurons. With the built-in engine they share one
  activation: ReLU, Tanh or Sigmoid. [PyTorch](#pytorch) adds more settings. The weight count estimates how much it has to learn. A network with
  far more weights than rows can memorize the table.
- **Stop early** holds back a random tenth of the training rows and stops when they stop
  improving. It starts switched on in **Experiments** for tables of 300 rows or more, and off in Code.
  It is not available when rows are split by time or group. With the
  built-in engine, a class with one row in a training fold makes it fail.
- **Hyperparameters** are the learning rate, `alpha` (weight decay), `max_iter` (the most passes over
  the rows) and batch size. Blank ones use the scikit-learn defaults: 0.001, 0.0001, 200 and up to 200 rows.
- The network scales its own inputs, and a numeric target, so there is no **Scale** setting.
- Large networks are slow on many rows. The time budget is only checked between candidates, so
  start small.

The built-in engine is scikit-learn, so there is nothing to install. Networks train on the processor. They reproduce,
register, serve and export as a FastAPI bundle like other models, and can join an ensemble. ONNX export
covers built-in classification networks on numeric inputs without class balancing. Regression and PyTorch networks need the FastAPI bundle. The planners, Optuna
and the offline sequence do not propose networks. In a plan, a network is `"model": "mlp"` with
`"network": {"layers": [{"units": 64}, {"units": 32}], "activation": "relu", "early_stopping": true}`.

#### PyTorch

Choose **Engine** → **PyTorch** under **Whole network** to give each layer settings of its own:

- **Activation of this layer**, or the same as the network. Leaky ReLU, GELU and SiLU join the list.
- **Dropout** switches off a random share of the layer's neurons at each training step, from 0 to 90%.
  It helps when a network memorizes the table.
- **Batch normalization** rescales what enters the activation. It often steadies deep networks.

The drawing shows these under each layer. Going back to **Built-in** removes them.

PyTorch is optional. Install it in **Settings** → **Engines**: about 125 MB to download and 600 MB on disk on a Mac,
or up to 250 MB and 1 GB on Linux. It goes into `engines/pytorch` in the MLAgent folder, app updates keep it,
and **Remove** deletes it. It needs Python 3.11 or newer, which the downloaded app has. Without it you can still design the network, but
the queue does not start until it is installed.

MLAgent trains PyTorch networks in a separate process, on one processor core. The first network of a run
waits a second or two for PyTorch to load, and the setup and training steps differ from the built-in engine's, so the same layers
score differently. The saved model holds only the weights, so it serves, scores and exports without
PyTorch. Rebuilding it in **Reproduce** does need PyTorch, and lists a different version as a change. Graphics cards are not used.

In a plan, add `"engine": "pytorch"` to the network, and `"activation"`, `"dropout"` (0 to 0.9) or
`"batch_norm": true` to a layer. From the command line, PyTorch installed in MLAgent's own Python environment works too.

### Ensemble of the leaders

After the search, a classification or regression run tries one more candidate: a
weighted average of the best models it measured. **Try an ensemble of the
leaders** on the review step turns this off, as does `--no-ensemble`.

- Up to eight of the best candidates take part. Voting, stacking and blending
  stay out because they already average other models. For classification, so do
  models without class probabilities.
- Weights come from the validation predictions each candidate saved, so choosing
  them trains nothing. Greedy selection starts from the best candidate and adds
  whichever one raises the score most, up to ten picks.
- The ensemble is measured only if weights learned on the other folds beat the
  best single model on the folds they never saw. Otherwise the run page and the
  report record both scores and the single model stays the winner.
- A measured ensemble is cross-validated like any other candidate, refitting
  every member in every fold. It wins only if that score is the best on the
  leaderboard. Its weights were chosen on the same validation rows, so its
  cross-validated score leans optimistic. The holdout score does not.
- The step is skipped when measuring would not fit in the remaining time limit,
  and in runs queued from **Experiments**.

The run page lists the members and their weights under **What the winner
averages**. An ensemble winner reproduces, registers, serves and exports as a
FastAPI bundle like any other model. It is larger and slower to predict than one
model. **Experiments** shows it read-only: queue one of its members to change
it. ONNX export is unavailable. A component or custom experiment built on
an ensemble run starts from the heaviest member's pipeline.

**Time-series forecast** takes a numeric value and a regular time axis. For a table
that holds many series, such as one per shop, choose the column that names them. Up to
500 series are backtested and forecast one by one, each with its own best method, and a
series that cannot be forecast is listed with the reason. The series do not learn from
each other.

**Outside inputs** are columns you know ahead of time, such as a price or a holiday
flag. Add rows for the periods to forecast with those columns filled in and the value
left blank. A regression on the inputs then competes with the other methods.

**Missing periods.** Up to a quarter of the periods in a series may be missing or blank. By
default each one repeats the value one season earlier, or the last known value when there is
no season length. Backtests do not score these periods. Choose **Count as zero** when no row
means that nothing happened, such as a shop that is closed on Sundays. The result says how
many periods were filled. On the command line, add `"gaps":"zero"` to the options.

The time axis must be unique within each series. Set a horizon, 2–10
expanding-window backtests and an optional period in observations. A weekly cycle on daily data uses 7. Leave two full cycles
and at least six observations before the first backtest. Review seasonal
means from that initial window and compare last-value, damped-trend, seasonal
naive and additive Holt-Winters forecasts by mean absolute error. The best
model is refitted on the complete history. Backtests are used for selection
and do not provide an independent test score.

**Clustering** accepts numeric, categorical and free text inputs. Exclude labels
and identifiers. Numeric columns use median imputation and standardization.
Categories use mode imputation and one-hot encoding. Free text is compared by its words, or by its
meaning once Text embeddings are installed. Choose K-means or a
diagonal Gaussian mixture. Set a count of 2–30 or use 0 to search 2–8 by
silhouette on up to 3,000 fitted rows. Cluster numbers are arbitrary. Profiles
show original numeric means and categorical modes. Assignment rows start at 1.

**Home** keeps these analyses and the [text analyses](#read-texts-without-a-target) separately from supervised runs.
**Show files** opens the result folder. Forecasts include future
values, individual backtests and optional seasonal means. Clustering includes
row assignments, profiles and a fitted predictor for new inputs. Both save
settings and dataset fingerprints. Use a fresh output directory for each run.

```bash
uv run mlagent run demo:wine --target target --planner optuna --max-experiments 12
uv run mlagent analyze forecast sales.csv --options '{"time":"date","target":"sales","period":7,"horizon":7,"folds":3}' --out results/sales
uv run mlagent analyze forecast shops.csv --options '{"time":"date","target":"sales","series":"shop","inputs":["price"],"horizon":7}' --out results/shops
uv run mlagent analyze cluster demo:wine --options '{"columns":["alcohol","ash"],"algorithm":"kmeans","k":0}' --out results/groups
uv run mlagent predict results/groups demo:wine
```

## Text

MLAgent works with free text in two ways. A run can predict a target from it, and **Text** answers
questions about a column when there is nothing to predict. Everything runs on this computer. MLAgent
downloads models from Hugging Face but never sends your texts there.

A column counts as free text when most values have at least four words and at least half of the values
are different. In Chinese, Japanese and Thai, which do not put spaces between words, eight characters are enough.

### Text as an input

Choose **Predict** as usual. **Check the data** lists the text columns under **Dates and text**, and the
models read them beside your other columns. Tick **Use the length and word count instead** to give the
models only those two numbers. Each candidate reads text in one of these ways:

- **Words** weighs words and word pairs by how rare they are. It needs no installation and works in most languages.
  Logistic regression, ridge and linear SVM use up to 50,000 of them. Other models get them
  summarized in 100 columns, which loses detail.
- **Pieces of words** uses runs of letters. It copes with typos, codes and languages with many word endings.
- **Meaning** turns each text into 384 numbers that are close when two texts say the same thing in other
  words. It helps most when you have few rows. It needs [Text embeddings](#text-engines), understands English
  and reads the first 200 words or so of each text.

A run on text starts with a linear model on words. The offline sequence then tries the other ways, and
**Meaning** only if it is installed. AI planners choose between them too. They see that a column holds text,
never the text itself. Optuna reads words only. To choose yourself, open **Experiments** and set **Read text as**.

The run page lists the **Words** that lean most towards each answer. They come from a small model of their
own, so they describe your texts rather than the winner. The leak check reads text too. A note that starts with
"Cancelled:" gives a cancellation away, and the check names the word.

To compare two text columns, such as a question and an answer, add **Text similarity** in the
[Feature Engineering Studio](#feature-engineering-studio).

Models that read text register, serve, reproduce and export as a FastAPI bundle like any other, and the bundle
needs neither text engine. ONNX export is not available for them.

#### Fine-tune a language model

In **Experiments**, choose **Fine-tuned text model** as the model of a candidate. It trains a small English
language model further on your texts. Other columns are written out beside the text, so it reads them too.
It needs [Text models](#text-engines).

Expect about 25 seconds for each 1,000 short texts, multiplied by the epochs and by the folds. The defaults are
3 epochs (`max_iter`), a learning rate of 0.00005 and a batch size of 16. It trains on the processor, because a
graphics card would give a slightly different model each time. No planner proposes it, because it can take hours
on a large table. On a few hundred rows, **Meaning** with logistic regression is often as good and takes seconds.

### Read texts without a target

Choose **Text** on **Home** or in the task menu of **New run**, load a table, and pick the column and what to do:

| Job | What it adds to each row | Needs |
|---|---|---|
| **Find topics** | A topic number and the words that name it. Set 2 to 50 topics, or 0 to choose by the number of texts | Nothing |
| **Pick out keywords** | The five words that say most about the text | Nothing |
| **Find near copies** | The closest other row and how close it is, from 0 to 1. Up to 50,000 texts | Nothing |
| **Search** | How close the text is to what you look for | Nothing |
| **Sentiment** | Very negative to very positive, with a confidence. English and about 20 other languages | Text models, 520 MB |
| **Names** | People, organizations, places and other names. English | Text models, 250 MB |
| **Sort into labels** | The best of 2 to 30 labels that you name, without examples. English | Text models, 150 MB |
| **Summarize** | One or two sentences | Text models, 1.6 GB |
| **Translate** | The text in the language you name | Text models, 1.6 GB |
| **Ask a question** | A short answer to one question, or "not stated" | Text models, 1.6 GB |

The sizes are what a job downloads the first time. The last three share one model. Topics, near copies and search compare
the words that texts share, or their meaning once Text embeddings are installed.

The page shows the counts and the first 100 rows. **Open in Data** opens the whole table with the new
columns, and you can train on it from there. **Show files** opens its folder. **Stop** ends a job, and
nothing of it is kept.

These models make mistakes, so check a sample before you rely on them. **Summarize**, **Translate** and
**Ask a question** use a small language model that writes its answers and can make things up. They take up to
2,000 different texts, at a few each second. If you have a few hundred labelled rows, a **Predict** run on
your own labels is usually better than **Sort into labels**, and it tells you how often it is right.

```bash
uv run mlagent analyze text reviews.csv --options '{"column":"review","job":"topics","topics":0}' --out results/topics
uv run mlagent analyze text reviews.csv --options '{"column":"review","job":"labels","labels":["delivery","billing"]}' --out results/labels
```

The jobs are `topics`, `keywords`, `similar`, `search` (with `query`), `sentiment`, `entities`, `labels` (with
`labels`), `summary`, `translation` (with `language`) and `answer` (with `question`). In a plan, `"encode_text"` is
`"words"`, `"characters"` or `"embeddings"`, and a fine-tuned model is `"model": "transformer"`.

### Text engines

Install these in **Settings** → **Engines**. App updates keep them, and **Remove** deletes them with
the models they downloaded.

- **Text embeddings** is one 90 MB model for **Meaning**. From the command line, `uv run mlagent embeddings` installs it.
- **Text models** is PyTorch and Transformers, about 800 MB on disk on a Mac, plus the model of each job you use.
  It needs Python 3.11 or newer, which the downloaded app has.

Not supported yet: several labels for one row, training your own name finder, and fine-tuning the model that
writes summaries and answers.

## The run page

A finished run opens on **Results**: the winner, its score and the likely range. Runs
without a holdout show the cross-validated score instead. **How this was measured** has
the longer explanation. **Diagnose**, **Try it** and **Reproduce** open in the same page.
**Experiments** opens the project's Experiments page with this run as the reference.

- Experiments are ranked by score. Those within one fold deviation of the winner are
  grouped under **Too close to call**. Sort by speed, size or run order instead, and
  select a row for its reasoning and a comparison on the same folds.
- Scores are rounded to what their uncertainty supports. Select a row for more digits.
- With two classes, a line under the score says how many rows of the outcome to catch the winner finds at the usual
  0.50 cut-off, and with how many false alarms. **Choose the cut-off** opens **Diagnose**. A model can rank rows
  well and still miss most of them at 0.50. Older runs do not have this line.
- A result far below the others is marked **off the scale**, so the rest stay easy to compare.
- **More actions** renames a run, stars it or moves it to the system Trash. Names and
  stars are stored in `runs/.workspace/projects.json`, not in the run. Starred runs come
  first in their group on the **Runs** page. Put a run's folder back in `runs/` to restore it with its name and
  project. Registered models keep their own copy and are not affected.

## Diagnose and Try it

Open a completed run and select **Diagnose**. New runs store one
`oof-<candidate>.parquet` file per successful candidate in the run directory.
Treat these files as sensitive. They contain one-based source row positions,
validation folds, actual targets, predictions and available class probabilities.
They omit feature values, holdout rows and the training-only window of time splits.

- **Compare against** puts two candidates side by side on the same rows within a run. Filter by
  fold, inspect a confusion-matrix cell or review the largest regression errors.
  The pooled metrics can differ from the leaderboard's mean across folds.
- **Cut-off**, on two-class models with probabilities, sets how sure the model must be
  before it predicts the outcome to catch. That is the second class, unless the run chose
  the first. Enter what a missed case costs and what a false
  alarm costs, and the cheapest cut-off is chosen for you. The chart shows the cost at
  every other cut-off, and the slider tries one. It is chosen on validation rows, so
  expect a little less in practice. Costs are remembered for the run on this device, and so is the
  winner's cut-off. Registering the run later takes that cut-off along, wherever you register it from.
- **Break down by** shows up to 12 groups. Continuous columns use quantile bins, and free text
  is grouped by its number of words.
  Select a row number to load its features from the original, fingerprint-checked
  source. Keep that file or Studio snapshot available for input inspection.
- **Try it** starts from a typical row and updates the prediction as you change the
  inputs. Columns the model does not use are left out. With two classes it shows the
  chance of the outcome to catch, and what the winner predicts at the cut-off you chose in **Diagnose**. For numbers it gives a range that
  holds about 90% of the time, taken from validation rows with a similar prediction.
  Beside it, each input shows how far it moves the result when it alone takes the values
  of 100 other rows. For free text, **Words that move it** takes each word out in turn and shows
  what the prediction loses. Inputs are varied one at a time, so the effects do not add up and
  interactions are missed. The packaged winner has been
  refitted on all available rows. Use **Predict file and export** to score CSV, Parquet or
  Excel inputs and save predictions in input order. Only use trusted local model
  packages. Older completed runs can use **Try it** but need a fresh run for diagnostics.

### Going deeper

- **Find weak groups** searches one- and two-column groups of validation rows for
  an error rate clearly above the candidate's average, and **Show rows** opens
  them. Groups are found by looking at the errors, so confirm one on new rows.
- **Learning curve** refits a candidate on growing shares of three training folds
  and says whether more rows are likely to help. It takes fifteen fits.
- **Calibrate probabilities** previews isotonic calibration on two-class models,
  each fold mapped by a curve fitted on the other folds, and reports the Brier score.
- **Register with this cut-off** carries the cut-off and calibration of
  the winner into the registered model version. The run's own package is unchanged.
  The cut-off stays on the outcome the run was asked to catch, and the version names it.
- Leaderboard rows, the holdout score and the report carry a 95% bootstrap interval
  from resampled validation rows (`ci_low` and `ci_high` in `leaderboard.csv`). It
  leaves out the variation from refitting and is too narrow for grouped or
  time-ordered rows.

## Experiments

**Experiments**, in the left rail, is where you improve on a finished run. Design candidates
yourself, ask for suggestions, or mix both in one queue. It holds what used to be Agent Lab and a
run's Experiments tab.

**Reference run** is the run your candidates join. It starts on the run you opened last. **Experiments** on
a run's page opens this page with that run chosen, and **Design a neural network** adds a network too.
Only completed runs with a saved recipe are listed.

The queue starts with the winner as the pinned baseline. Duplicate it, start a new candidate, or queue a
previous model from **Candidate history**. Edit its model, hyperparameters,
imputation, scaling, categorical encoding, how it [reads free text](#text-as-an-input) and dropped columns. Required exclusions
carry over from the parent. Add a hypothesis, notes and tags to explain each change.
Every run and thread keeps its own draft in the local desktop profile. When a queue finishes, the next one
starts from the run's winner and keeps any candidate that did not train. Run settings, such as a size
limit, stay until you change them under **Run settings**.

- **Run queue** trains the new candidates in the same run, on its rows and folds, and
  picks the winner again from all its models. Candidates the run already has are skipped.
  The policy and duplicate checks apply to every slot. See [Try more models](#try-more-models).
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
  using validation evidence. Repeatedly choosing between runs by their shared
  holdout scores can bias the estimate.

### Suggest candidates

Open **Suggest candidates**, write an objective, choose a strategy and ask for one to five candidates.
Offline rules use the strategy, compatible validation history and the queue's CV target. For
natural-language planning, choose Codex, Claude Code, OpenCode or OpenAI. These providers can incur costs.
Planning sends the project brief, saved memory, recent decisions, objective,
schema and validation summaries to the selected provider. The planner payload
omits raw rows and holdout scores. Keep sensitive details out of your notes.

Suggestions join the queue, marked **Suggested**. Edit or remove them like any other candidate and add your
own beside them. **Add back removed** restores the ones you took out. Nothing trains until you choose **Run queue**,
which approves the suggestions still in the queue. **Dismiss suggestions** drops them all. Open suggestions
survive a restart. The planner skips
previously scored pipelines on compatible splits and recently dismissed plans
for the same reference.

The queue runs from top to bottom, and the baseline is first unless you move it. The time budget and the optional CV target
are checked between batches, so a fit can exceed the budget. If a model in the
run already meets the target, nothing trains. Enter error targets in positive units.
Each new winner is scored on the same held-out rows, so reserve independent data for a final
assessment if you use holdout results to guide later decisions.

### Project memory and decisions

**Project memory** stores dataset definitions, constraints, leakage risks,
lessons and open questions locally under `runs/.workspace`. The assistant
uses this context too. Ask, Explore, Plan, Build, Experiment, Debug and Review
guide chat behavior. Permissions are controlled separately. Written constraints
guide AI suggestions. Pipeline checks enforce the model policy and required
column exclusions.

**Decisions** links each approved set of suggestions to its run and outcome. **Plan next round** starts another one from there.
A **Decision note** you add is passed to later planning.

### Package custom Python as a run

In **Experiments**, **Package as run** on a
Local Python result trains that saved file as a branch of the reference run: the
reference pipeline with your estimator or transformer swapped in, scored on the
run's own metric. The result is an ordinary run that you can compare, reproduce
from its folder, register and serve. The file's text is saved in the run, and the
packaged predictor carries its classes, so it loads without the file. Packaging
runs that one file in MLAgent's environment, so its imports must be installed
there and it cannot import sibling files. Portable replay archives and ONNX export
refuse these runs, because archives never carry code. Add the packages your
component imports to the exported FastAPI bundle's `requirements.txt`.

### Try more models

**Try more models** on a finished run continues its search. Choose a planner, how many more
experiments and a time limit. The planner sees every score so far. The new models join the
same leaderboard, an ensemble of the leaders is looked for again, and the winner is picked
from all of them. **Run queue** in **Experiments** adds models the same way. From
the command line:

```bash
uv run mlagent extend runs/<id> --planner optuna --max-experiments 10 --budget 300
```

- The current winner and its predictor stay in use until the new models are done. If you
  stop, or it fails, what the run had is still there. An interrupted search shows **Resume**
  on the run's page.
- If the winner changes, the new one is scored once on the held-out rows. The page then says
  how many winners those rows have scored, because picking the best of them is optimistic.
  If it does not change, its held-out score stands and the rows are not used again.
- Versions you registered keep the model they were registered with. Register the run again
  to add its new winner as the next version.
- Scores must stay comparable. If the data changed, a replay made the run, or scikit-learn,
  pandas, NumPy, SciPy, XGBoost, LightGBM or CatBoost was updated since, the run takes no
  more models. **Run queue** then trains a separate run linked to this one and
  says why. **Fork run** starts one with other settings.

## Code and visual pipelines

Open **Code** in a project to try a Wine example or import a Python script or
Jupyter v4 notebook. **Run** saves the file and runs it with the interpreter shown
above Output. Use **Shift+Enter** for the script or current cell and **⌘S** or
**Ctrl+S** to save. Changing the filename saves a copy. **Reload** reads the saved
file again if you have edited it elsewhere.

- **Notebook** runs an IPython session with Markdown previews, text, tables
  and PNG plots. Try `%time`, `%whos` or `%matplotlib inline`. Cells share
  variables until you stop or restart the kernel, switch files, reload or
  quit. The next cell starts a fresh process. **Run all** stops at the first
  error. Save after execution to keep outputs. Tables show up to 101 rows
  and 50 columns. Rich output excludes executable HTML and widget scripts.
- **Python console** has a separate namespace for each project. Enter runs a
  command and Shift+Enter adds a line. Reset clears variables. Interrupting a
  busy session terminates its process.
- **Environment** lists installed packages. Create an isolated project
  environment with uv from the locked runtime dependencies. The packaged app carries uv;
  from a checkout, it uses the one you installed. Install a trusted
  package by name or exact version, remove by name, or switch back to MLAgent.
  Stop active sessions before changing packages. The interpreter choice covers
  project scripts, notebooks, console, local experiments and the terminal PATH.
  Managed training continues to use the checkout environment.
- **VS Code** and **Cursor** open the current project's code folder in the
  installed editor. Save first to share changes. Reload after external edits.
- **Terminal** starts an interactive shell in the project's code folder on macOS
  and Linux. Use it for commands that need input. **End shell** closes that
  session. Switching projects preserves each project's open editor and processes.
- **Show folder** opens `runs/.workspace/code/<project-id>/`. Importing opens a
  copy, and **Export** lets you choose a destination. The editor accepts files
  up to 8 MiB. Only run trusted files and commands. Code runs with your local
  permissions and can access files outside the project.

On a completed run, choose **Open in Python** to edit its winning pipeline.
Run it once to compare the validation score with the saved winner. Then try
uncommenting the two lines that replace the estimator with Extra Trees and run
it again. The generated script checks the dataset fingerprint, rebuilds the
development folds and leaves the holdout and saved leaderboard untouched.
Exported scripts need the MLAgent Python environment and the original data source.

**Pipeline graph** reads the generated double-quoted `plan` dictionary above
`config`. Edit numeric imputation, category encoding, scaling, model, class
balance or hyperparameters from the graph or Python. A neural network shows
its layers above the graph, with the same editor as **Experiments**. Changing family clears
its parameters. Status tracks script preparation and cross-validation. The
diagram covers the generated plan. Subsequent Python overrides can change
the executed model.

In **Experiments → Local Python experiments**, start a component in
Code or choose a saved project module. Define any combination of `estimator`,
`transformer` and `scorer`. The transformer receives the preprocessed matrix
before the estimator. Use an sklearn scorer such as `make_scorer(my_metric)`
and optionally set `metric_name`. Higher scores rank better, including negated
losses. Confirm execution only for trusted modules. They run locally with
your permissions and can read or change files. The evaluation uses the
winner's development folds and saves the component source, fold scores and
out-of-fold predictions under the project code folder's `.experiments`.
Custom scores are separate from the automated queue, replay and registry.
Choose **Files** to inspect a result.

### Kernel-aware editor

In Code, the editor completes names and attributes from
the live session: the notebook's kernel for a notebook, the Python console for a
script. The **Variables** tab lists what the session holds, and **Open in Data
Studio** saves a DataFrame as a dataset version. The session answers between cells.

## Reproduce a model

**Model workflow**, on **Home**, shows the run you opened last, or the latest completed one. Select a
different run to keep it in view as other experiments finish. The workflow links the input
version, winning pipeline, **Diagnose** tab, replay checks and registry entry.
Use the links below it to plan another experiment, edit the queue or open the
winner in Python.

1. Open a completed run and select its **Reproduce** tab. Check the input, saved files and
   environment. If the source moved, choose the exact original table. Row order,
   types and index matter. For Kaggle inputs, supply the table locally.
2. Choose **Rebuild winner**. MLAgent creates a separate run with its own
   predictor, evaluation and report. It reruns the winning plan offline, skips
   the search and holdout scoring, then refits on all rows. Registration and
   production approval remain separate decisions.
3. Compare fold scores, row partitions and out-of-fold predictions. A match
   covers validation results. The fitted predictor may differ at the byte level.
   Review any change in Python, MLAgent code or library versions separately.
   Older runs may support only score comparison.
4. Choose **Export ZIP** to share a replay. The default archive contains the
   training plan, column names, fingerprints, scores and dependency versions.
   It omits predictors, credentials, local paths, agent notes and data rows.
   Including data adds **every row and label, including the holdout**. Treat
   these archives as private. Import with **Open replay ZIP** on the **Runs** page of any project.

The same workflow is available from the CLI. Use a fresh output directory
for each rebuild.

```bash
uv run mlagent run demo:wine --target target --planner fake --folds 3 --out runs/wine
uv run mlagent reproduce runs/wine
uv run mlagent reproduce runs/wine --export replay.zip
uv run mlagent reproduce replay.zip --data demo:wine --out runs/wine-rebuilt
uv run mlagent reproduce runs/wine --export wine-with-data.zip --include-data
```

A check returns JSON with `ready`, `files`, `differences` and a recipe
`fingerprint`. Pass that fingerprint with `--expect` to require the same plan
when rebuilding. A rebuild adds `comparison.status` with `matched`, `different`
or `scores only`. Check these fields when automating verification. Checksums
detect changes against the recorded values. They cannot authenticate the author.
Open archives only from trusted sources. The app uses the installed environment
and never installs dependencies from a replay.

## Production

**Models**, in the Library, holds the registry, deployment and monitoring.

1. Choose **Register model** on a completed run. Use the same name for later
   versions with the same target and task. Each project has its own registry
   in `runs/.workspace/production/<project-id>/`. A cut-off you chose in **Diagnose** is
   filled in, and **Use the model’s own** drops it. The same run can be registered again with another cut-off.
   **Register and put live** does steps 1 to 3 at once: it registers, approves and promotes the
   version if the promotion checks pass, and starts its server. **Put live** does the same for a registered version.
2. In **Registry**, review the winning plan, validation result, schema, source
   run, environment, dataset fingerprint and artifact checksum. Add a decision
   note and **Approve version**. Promote a reviewed version to production.
   One version per model can be in production. Training and scheduled reruns
   never promote a model automatically.
3. In **Deploy**, select **Start server**. The example is a typical row of the training data. Test the example JSON, edit its
   fields and send another request. The local FastAPI endpoint listens on
   loopback. Use **Copy URL** and **Copy token** for external clients.
   `GET /health` is public. `GET /schema` and `POST /predict` require
   `Authorization: Bearer <token>`. Send a JSON object with a `rows` array
   containing 1–1,000 records, up to 2 MB. All used features are required.
   The target and split columns are ignored if you send them. Send `null` for a missing value.
   An error names the row and the fields that are wrong. The server returns predictions and input
   warnings. With two classes, `probability` is the chance of the class named in `outcome`, and it is what the
   cut-off is compared with. `confidence` is the chance of whichever class was predicted.
   The server answers programs on this computer only, while MLAgent is open. To serve anyone else,
   export the deployment files and run them on a server of yours.
4. In **Monitor**, refresh local traffic statistics or check a CSV, Parquet or Excel
   table. Choose a second version to compare both on the same rows. Include
   the target to calculate accuracy or mean absolute error on labeled rows.
   Use **Score and export CSV** to save results in input order.
5. Under **Scheduled scoring** in **Monitor**, choose a table and a CSV to write, daily
   or weekly. Each time, the version in production scores the table, replaces that CSV
   and compares the rows with the training data. You are notified when the data has
   shifted or scoring failed, and **Home** keeps the reminder. **Past outcomes**
   lists what the schedule did before, failures included.
6. To see whether a model is getting worse, read **Checks over time** in **Monitor**. Every
   batch check and every scheduled scoring of the model is kept, across its versions.
   From the second check on, one chart shows the score and another the largest shift
   from the training data, and a sentence compares the latest score with the average of
   the same version's earlier checks. The score needs tables that include the target. The shift needs
   50 rows or more. Pick one table to leave the others out. **All checks** lists each
   one with its version, score and shifted columns. The charts show the latest 60.

Switching projects keeps local servers running. Each project can serve one
version at a time. Stopping the server, replacing its production version,
retiring it or quitting the app ends the session and invalidates the token.
MLAgent asks before it quits while a model is being served.
**Roll back** restores the previous approved version. Start its server in
**Deploy**. Restoring an archived version returns it to candidate review.

The registry copies artifacts independently of the source run. Only register
trusted local runs. Loading a joblib predictor can execute Python code.
Checksums detect changes after registration. Treat exported files as private.
**Export FastAPI ZIP** includes a standalone Python service, Dockerfile,
requirements, sample request and instructions. Provide a new `MLAGENT_TOKEN`
for the exported service. Exported services do not send telemetry to MLAgent.
For compatible numeric models other than ensembles, **Export ONNX** checks sample predictions
against the original pipeline. MLAgent turns off the usage reports ONNX Runtime sends to
Microsoft; set `ORT_DISABLE_TELEMETRY=0` to allow them. Supply a float32 matrix in the order specified
in the ONNX model’s `feature_names` metadata.

Monitoring uses aggregate distributions of the original inputs and the
packaged model’s predictions on training data. It skips the baseline if the
local source is missing, changed or remote. The registry retains aggregate
traffic counts, the full summary of the most recent batch and one line per earlier
check with its filename, row count, score, largest shift and shifted columns. That
history is `history.jsonl` in the version's registry folder. Checks made before the
app kept a history are not in it. Local traffic counts stay cumulative.
Individual request rows are not persisted. Shift is total variation distance
across numeric quantile bins or the 32 most common categories, with separate
missing and overflow bins. At 50 or more rows, a shift of at least 20% or an
increase in missingness of at least 10 percentage points triggers a review
recommendation. Use fresh labeled data to assess model quality before retraining.

### Promotion checks

In **Models → Registry**, choose **Edit checks** to set
rules every model of the project must pass: a validation score limit, a score in
every group of a column (accuracy for classification, mean absolute error for
regression, groups of 20 or more validation rows), no drop against production on
the same validation folds, prediction time, model file size, and no new or retyped
input columns against production. Results appear on each version, **Preview
checks** judges a run before you register it, and **Promote to production** is
refused while a check fails. A check that cannot be judged is skipped and never
blocks, for example when production used different validation rows. Rules live in
`checks.json` beside the registry. Rollback is not gated.

## Recipes, recovery, forks and schedules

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
A run that finished packaging is complete, and [can still take more models](#try-more-models). Older runs created without recipes remain readable.

Use **More actions** → **Fork run** to start a linked attempt with inherited settings. Its page compares
its winner against the parent on matching cross-validation folds. A changed dataset,
metric or split disables paired comparison. Reused holdout rows are flagged.

Recipes can also be reused from the CLI. Explicit flags override inherited settings:

```bash
uv run mlagent run --recipe runs/<id>/recipe.json --parent-run <id> --budget 600
```

### Schedules

Daily and weekly schedules persist under `runs/.schedules/`. The desktop app starts a
separate Python worker when scheduling is enabled and reconnects to it on later launches.
The machine must be awake. After a reboot, opening the app restarts the worker and one
missed occurrence runs. Closing the app leaves scheduled training running.

To manage the same schedules from the CLI:

```bash
uv run mlagent schedule set --run-dir runs/<id> --every daily
uv run mlagent schedule list
uv run mlagent schedule cancel --keys <key>
uv run mlagent schedule worker
uv run mlagent schedule set --run-dir runs/<id> --every off
uv run mlagent schedule score --registry runs/.workspace/production/<project-id> --model churn --data new.csv --output scored.csv --every daily
```

`--every` takes `daily`, `weekly` or `off`. The CLI `set` command saves the schedule. Run `worker` to execute due jobs. `cancel` removes schedules by the keys that `list` prints, unless one is running. Each schedule
keeps its last 100 outcomes, which `schedule list` prints as `history`, and its latest log. Changing how
often it runs keeps them and turning it off deletes them. The checks of a scored model stay in its registry. Model packaging remains automatic and deployment remains
a human decision.

### Chat context across providers

Chat requests include the original goal and recent saved messages and tool outcomes,
with provider attribution. This gives Claude, Codex and OpenCode shared context when
switching providers or starting a replacement session. Long histories are shortened to
fit a 24,000-character context allowance. Attached file paths transfer with messages.
