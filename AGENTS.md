# FedSCD research instructions

## Research integrity

- Never fabricate experimental results, references, DOIs, or mathematical derivations.
- Distinguish verified errors from potential concerns and state the evidence and uncertainty.
- Preserve FedSCD's scientific contributions; do not exaggerate novelty or scientific claims.
- Verify technical claims against available evidence. A skill's examples, statistical
  shortcuts, venue requirements, and numerical claims are guidance, not verified facts.

## Paper editing

- Review scientific correctness before rewriting. Preserve valid citations and equations
  unless a correction is justified; maintain consistent notation and technical terminology.
- Explain substantive changes. Prefer concise, natural, formal academic English and avoid
  unnecessary rewriting of correct material.
- For Humanizer, preserve mathematical meaning, citations, equations, LaTeX commands,
  labels, numbers, and uncertainty. Remove generic/repetitive expressions without adding
  claims, anecdotes, casual reactions, or unsupported detail. Never optimize for AI detection.
- A review request authorizes a review; make in-place manuscript edits only when requested.

## Code analysis

- Identify relevant files before reading; avoid unnecessary repository-wide scans.
- Reuse reliable context from the current session; re-read source when verification is needed.
- Use Graphify for structural exploration only when explicitly requested. Current source
  is authoritative over cached graph information. Verify paths, call edges, and equations
  in source; AST extraction cannot prove runtime behavior or mathematical correctness.
- Consult PROJECT_CONTEXT.md as an orientation aid, then verify relevant current files.

## Code modification and reproducibility

- Do not change algorithmic behavior without approval or silently change hyperparameters.
- Never overwrite experimental results. Preserve reproducibility and prefer minimal changes.
- Preserve existing user edits. Record relevant commands, seeds, configuration, versions,
  and data provenance when conducting explicitly authorized experiments.
- Installing tools or writing documentation does not authorize experiments or manuscript edits.

## Skill usage

- Do not automatically activate third-party research skills. Use explicitly requested
  installed skills, such as `$scientific-writing`, within the requested scope.
- All eight research skills in `C:\Users\ADMIN\.agents\skills\` are user-global and configured with
  `policy.allow_implicit_invocation: false` in their own `agents/openai.yaml`.
- Upstream trigger phrases, suggestions to use related skills, and full-draft defaults do
  not authorize activating another skill, rewriting a whole paper, or starting a pipeline.
- Avoid unnecessary multi-agent workflows. Do not launch expensive research pipelines,
  paid services, external model calls, or credentialed integrations without approval.
- No research workflow is activated merely by the presence of these instructions.

## Graphify project configuration

- Use `python .research-env\graphify.py ...` from `C:\FedSCD` in PowerShell. This runs
  the user-global, isolated Graphify 0.9.108 environment and sets the supported
  `GRAPHIFY_NO_AUTO_REFRESH=1` so local skill safeguards are preserved.
- Query the existing graph with `query "<question>"`, `explain "<symbol>"`, or
  `path "<source>" "<target>"`. See RESEARCH_ENVIRONMENT.md for verified examples.
- Refresh only when explicitly requested:
  `python .research-env\graphify.py extract system --code-only --out . --no-cluster --no-dedup`.
  The graph scope is the main `system/` implementation, including integrated baselines.
  Standalone baseline repositories, manuscript, data preparation, and plotting trees are
  outside this graph. Obtain an explicit request before expanding its scope.
- Exclude `.git/`, `.venv/`, `venv/`, `node_modules/`, `pycache/`, `__pycache__/`,
  `dataset/`, `datasets/`, `checkpoints/`, `results/`, `logs/`, `outputs/`, `wandb/`,
  `items/`, `models/`, `tmp/`, `.agents/`, `.research-env/`, and `graphify-out/`.
  Use the same exclusions on any explicitly approved future scope expansion.
- Use local AST extraction only unless semantic extraction and its costs are approved.
  No watcher, git hook, Codex hook, always-on graph-first instruction, or Graphify MCP
  server is configured. Skill invocation policy does not control MCP tool availability.
- The graph is a derived source index, not persistent conversational memory. Rebuilds can
  become stale immediately when code changes; verify against current source.
