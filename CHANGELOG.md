# Changelog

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
