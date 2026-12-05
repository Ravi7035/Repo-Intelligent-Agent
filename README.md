# Repository Intelligence Agent

A read-only LangGraph agent that answers questions about public GitHub
repositories: overviews, code, issues, pull requests, activity, and a
deterministic 0–100 health score with saved Markdown/JSON reports.

The agent runs in a terminal CLI and uses **Groq `openai/gpt-oss-120b`**
(with `openai/gpt-oss-20b` as a fallback) to reason, while all repository
facts come from the GitHub REST API through local tools.

## Architecture

```text
CLI (interfaces/cli/main.py)
  -> LangGraph ReAct agent (core/agent.py)
    -> Groq model (primary + fallback)
    -> tool approval layer (core/hitl.py)
    -> tools (core/tools.py)
      -> GitHub client (core/github_client.py)
      -> issue analysis (core/analysis.py)
      -> deterministic health metrics (core/health.py)
      -> report writer (core/reports.py)
```

Important design choices:

- **Read-only:** the agent cannot create issues, post reviews, edit code, or merge PRs.
- **Deterministic numbers:** health scores, activity metrics, categories, and duplicate detection are computed in code. The LLM summarizes and narrates them; it does not invent or re-derive the numbers.
- **Human-in-the-loop (HITL):** by default, every tool call pauses for approval before it executes.
- **Groq TPM-aware:** output-token budgets, summarized tool payloads, and stale-tool-result condensing keep requests within Groq's on-demand TPM tier.

## Features

- Repository overview, languages, structure, dependencies, and file reading.
- Issue triage: category, severity, confidence, rationale, and potential duplicate pairs.
- Pull-request review: structured summary, risk, correctness, security, performance, missing tests, and verdict.
- Activity snapshots and health reports for a configurable window (default 30 days).
- Health score with subscores:
  - Activity: 30 points
  - Issue management: 25 points
  - PR flow: 25 points
  - Community & basics: 20 points
- Trend comparison between saved health reports (score, stars, forks, open issues, commits, contributors).
- Saved reports in `reports/` as Markdown + JSON.
- Optional LangSmith Cloud tracing (opt-in) for the full agent run, model calls, tools, nested issue analysis, and HITL decisions.
- Optional GitHub response cache in `cache/` (15-minute TTL).

## Requirements

- Python 3.10 or newer (developed and tested with Python 3.12 on Windows).
- A Groq API key from <https://console.groq.com>.
- Optional: a GitHub personal access token for higher GitHub API rate limits.
- Optional: a LangSmith API key if you want cloud tracing.

## Setup

From the project root in PowerShell:

```powershell
cd C:\Users\ravim\repo-intel-agent
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file from the example:

```powershell
Copy-Item .env.example .env
notepad .env
```

Fill in:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GITHUB_TOKEN=

# Optional LangSmith Cloud tracing (opt-in)
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=repo-intel-agent
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
```

Notes:

- `GROQ_API_KEY` is required.
- `GITHUB_TOKEN` is optional. Without it, unauthenticated GitHub API access is limited to about 60 requests/hour; with a token the limit is much higher.
- `.env` is gitignored. Do not commit real keys.

Verify the Groq key and model access:

```powershell
.venv\Scripts\python.exe smoke_test.py
```

Expected output includes:

```text
PASS: model=openai/gpt-oss-120b
```

## Run the agent

Start with a repository:

```powershell
.venv\Scripts\python.exe -m interfaces.cli.main pallets/flask
```

Or start without a repository and select one inside the chat:

```powershell
.venv\Scripts\python.exe -m interfaces.cli.main
```

Then type a question, for example:

```text
Give me an overview of this repo
```

The CLI prints `[tools used: ...]` after each turn so you can see which tools the agent called.

### Commands

| Command | Description |
|---|---|
| `/repo owner/repo` | Switch the current repository; conversation history is not carried into the new repository thread. |
| `/issues [limit]` | Categorize and triage open issues (limit 1–30, default 10). |
| `/review <pr-number>` | Review one pull request using its details and per-file diffs. |
| `/activity [days]` | Show a deterministic activity/health snapshot without saving files (days 1–365, default 30). |
| `/health [days]` | Generate and save a Markdown + JSON health report (days 1–365, default 30). |
| `/download <kind> [limit]` | Save a PDF of repository data to your local `Downloads` folder (kinds: `commits`, `issues`, `pull_requests`, `contributors`, `overview`, `health`; limit 1–500, default 100). |
| `/hitl` | Show whether tool approvals are on or off. |
| `/hitl on` / `/hitl off` | Toggle human approval for tool calls while preserving conversation history. |
| `/help` | Show the command banner and examples. |
| `/exit` | Quit the CLI. |

Example session:

```text
You> Give me an overview of this repo
[Approval required] Tool: get_repo_info
Approve this tool call? [a]pprove / [r]eject / [e]dit: a
[tools used: get_repo_info]
Agent> ...

You> /issues 8
You> /review 5665
You> /health 30
You> /download commits 200
You> Download the overall commit history as PDF
You> /exit
```

## Human-in-the-loop approvals

Tool approvals are **on by default**. Before each tool executes, the CLI shows:

```text
[Approval required] Tool: get_repo_info
Arguments: {
  "repo": "pallets/flask"
}
Approve this tool call? [a]pprove / [r]eject / [e]dit:
```

- `a` — approve with the proposed arguments.
- `r` — reject. The agent is told the tool was rejected, should acknowledge it, and must not retry that tool in the same turn.
- `e` — edit arguments. Press Enter to keep the current value or type a replacement. Values are coerced to the original argument type when possible.
- EOF or Ctrl+C at the approval prompt rejects the tool call instead of hanging.

Toggle inside the CLI:

```text
/hitl off
/hitl on
```

Or start with approvals disabled:

```powershell
.venv\Scripts\python.exe -m interfaces.cli.main --no-hitl pallets/flask
```

Toggling rebuilds the agent with the same in-memory checkpointer, so conversation history is preserved. A paused approval does not survive closing the CLI because the checkpointer is in-process.

## LangSmith tracing (optional)

Tracing is **off by default**. Enable it only if you want LangSmith Cloud to receive your prompts and tool outputs.

1. Create an API key in LangSmith and set it in `.env`:
   ```dotenv
   LANGSMITH_TRACING=true
   LANGSMITH_API_KEY=your_langsmith_api_key_here
   LANGSMITH_PROJECT=repo-intel-agent
   LANGSMITH_ENDPOINT=https://api.smith.langchain.com
   ```
2. Start the CLI as usual:
   ```powershell
   .venv\Scripts\python.exe -m interfaces.cli.main pallets/flask
   ```
3. Run a turn (for example `/issues 3`), then open the `repo-intel-agent` project in LangSmith. Each turn is one parent run named `repo-intel-agent` with metadata/tags for the repository, thread, and HITL decision, and child runs for Groq model calls and GitHub tools. Issue analysis adds a nested `issue-categorization` run.

Set `LANGSMITH_TRACING=false`, remove `LANGSMITH_API_KEY`, or omit both to keep runs local. Do not enable tracing for repositories whose contents you cannot send to LangSmith Cloud.

## Tools exposed to the agent

The agent can call these read-only tools:

- `get_repo_info`
- `get_repo_languages`
- `get_repo_structure`
- `get_repo_dependencies`
- `get_file_content`
- `list_repo_issues`
- `analyze_repo_issues`
- `list_repo_pull_requests`
- `get_pull_request_changes`
- `get_pull_request_info`
- `get_repo_activity`
- `generate_health_report`
- `get_recent_commits`
- `get_repo_contributors`
- `download_repo_pdf`

Tool returns are size-bounded and JSON-safe: lists and long values are trimmed structurally with a `truncated` marker rather than cut mid-string.

## PDF downloads

Whenever you ask to download/export something as a PDF — in natural language ("download the overall commit history as PDF") or via `/download <kind> [limit]` — the agent calls `download_repo_pdf`, which fetches the data from the GitHub API and renders a deterministic PDF (no LLM-generated content) with `fpdf2` (`core/pdf.py`). The PDF is saved to your local **Downloads** folder as `<owner>-<repo>-<kind>-<timestamp>.pdf`, and the agent prints the exact `pdf_path`, row count, and whether results were truncated.

- Style: professional light theme — navy cover band, running header/footer with page numbers, KPI cards, zebra tables with repeated headers, and progress bars (health subscores, language share). Fonts are embedded Segoe UI (Calibri/Arial/Helvetica fallbacks) with a symbol fallback font, so full Unicode renders correctly; PDFs are larger than core-font ones because the font is embedded.
- Kinds: `commits` (paginated, up to 500 rows), `issues` (heuristic categories only — no LLM call), `pull_requests`, `contributors`, `overview`, `health`.
- Downloads are capped at 500 rows (default 100) to protect GitHub rate limits and PDF size; the PDF states this cap when truncated.
- Like every tool, downloads pause for HITL approval by default. This is the agent's only local file write — it stays read-only with respect to GitHub.

## Health reports

Running `/health 30` saves two files under `reports/`:

- `reports/<owner>-<repo>-health-<timestamp>.md`
- `reports/<owner>-<repo>-health-<timestamp>.json`

The Markdown report includes the score breakdown, key metrics, strengths, concerns, recent commits, stale issues, oldest open PRs, sample sizes, caveats, and—when a previous snapshot exists—a **Trend vs Previous Report** table. The JSON snapshot contains the full deterministic data used for the next trend comparison.

Generated reports and cache files are gitignored.

## Testing

Run the offline mocked test suite from the project root:

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers the GitHub client, issue analysis, health scoring, report generation, tools, agent prompt/pre-model behavior, CLI commands, HITL approval decisions, and LangSmith trace configuration without requiring network access or API keys.

For a live model check:

```powershell
.venv\Scripts\python.exe smoke_test.py
```

Live CLI verification should include at least:

1. An approval (`a`) followed by a normal answer.
2. A rejection (`r`) followed by a graceful agent response and no retry loop.
3. An edit (`e`) that changes an argument, such as `limit`, and confirms the result reflects the edit.
4. A rejected `/health` run that writes no new files, followed by an approved `/health` run that writes Markdown + JSON.

## Project layout

```text
core/
  agent.py          LangGraph agent, LangSmith trace metadata, token logging, stale-result pruning
  analysis.py       Issue categorization, severity, duplicate detection
  config.py         Central configuration and size limits
  github_client.py  GitHub REST client with cache and error handling
  health.py         Deterministic activity metrics and health scoring
  hitl.py           LangGraph interrupt-based tool approval
  pdf.py            Deterministic PDF rendering for on-demand downloads (~/Downloads)
  prompts.py        System prompt and agent behavior rules
  reports.py        Markdown/JSON health report rendering and trend comparison
  tools.py          LangChain tools exposed to the agent
interfaces/
  cli/main.py       Interactive CLI, commands, and approval prompts
tests/              Offline unit tests
cache/              Ignored GitHub API response cache
reports/            Ignored generated health reports
smoke_test.py       Groq key/model smoke test
```

## Troubleshooting

### `GROQ_API_KEY is not set`

Confirm `.env` exists in the project root and contains a real key, then rerun `smoke_test.py`.

### `ModuleNotFoundError: No module named 'core'`

Run commands from the project root (`C:\Users\ravim\repo-intel-agent`) so Python can import the local `core` package.

### GitHub rate limit errors

Add `GITHUB_TOKEN` to `.env`, avoid hammering the API in rapid succession, and reuse cached results within the 15-minute cache window. The cache is stored in `cache/`.

### Groq `rate_limit_exceeded` / TPM errors

The on-demand TPM tier is small. Wait for the minute window to reset, reduce `/issues` limits, and avoid firing several heavy commands back-to-back. The agent already uses a 1,500-token output budget, summarized tool payloads, and stale-result condensing to stay within the tier.

### A tool call was rejected

The agent should acknowledge the rejection and answer with the information it already has. If you intended to run it, ask again and approve (`a`) or edit its arguments (`e`).

### Approval prompt closed unexpectedly

EOF or Ctrl+C at the approval prompt is treated as a rejection. The conversation continues instead of hanging.

### LangSmith traces do not appear

Confirm `LANGSMITH_TRACING=true` **and** a non-empty `LANGSMITH_API_KEY` are set in `.env`, then restart the CLI so the configuration is reloaded. Check the configured `LANGSMITH_PROJECT` name in LangSmith, and review the privacy note in the LangSmith section before enabling tracing for sensitive repositories.

## Limitations

- Read-only by design: no issue creation, comments, reviews, merges, or code edits.
- Conversation history lives in the CLI process only and is not persisted across restarts.
- Issue, PR, commit, and contributor metrics use bounded samples (most recently updated items); reports list these caveats explicitly.
- Issue duplicate detection is lexical (title/body similarity), not semantic/embedding-based.
- Groq free/on-demand quotas can still throttle rapid heavy commands.
- LangSmith tracing is opt-in and sends full prompts/tool outputs to LangSmith Cloud when enabled.
