# Project Skill and Model Routing Rules

This repository follows the project routing rules supplied by the project owner.

## Model ceiling and task selection

- Use only GPT-5.6 Luna and GPT-5.6 Terra when those choices are available in
  the model picker. Terra is the upper limit; do not suggest or switch to a
  higher model tier.
- Start small, read the target files and tests, and use Luna for inspection,
  focused edits, tests, formatting and handoff work.
- Use Terra for multi-module Django/PostgreSQL/NLP work, complex UI debugging,
  model evaluation design, or end-to-end failures. Use high effort only for a
  short, evidenced diagnosis, then return to the lower suitable effort.
- An agent cannot change the session model itself. When a change would help,
  state a `MODEL_SWITCH_RECOMMENDATION` with the task, evidence, files, risk
  and expected result; the owner changes it through `/model`.

## Engineering and evaluation guardrails

- One task should produce one verifiable outcome. Read callers, configuration
  and focused tests before modifying production behaviour.
- Do not delete code, models, migrations, datasets, results or documents
  without the dependency audit required by `AGENTS.md`.
- Keep train, rule-tuning, validation and holdout data separate. A held-out
  YouTube sample must never enter RAG, pseudo-label training or threshold
  tuning.
- NLP reports must name dataset version, split, sample size, configuration,
  latency/throughput and the percentage routed to each reviewer. Do not claim
  a system-wide improvement from smoke tests or a single synthetic dataset.
- Before expensive or state-changing actions (GPU training, broad crawling,
  production deployment, paid API calls), verify the target, quota, secrets,
  checkpoint and rollback path.

## Handoff contract

At an important milestone or before a quota boundary, update
`docs/SESSION_HANDOFF.md` when it exists. Record the goal, DONE/PARTIAL/BLOCKED
status, changed files, commands and real outcomes, decisions, blockers,
dataset/checkpoint/commit, risks and the next one to three steps.

## Current project priorities

Preserve and verify the YouTube API ingestion, PostgreSQL, ELT, PhoBERT,
Qwen3-4B QLoRA, Context Rules/Detector, Purchase Intent, affiliate/RAG,
dashboard, Docker, Airflow and CI/CD paths. Treat AccessTrade, Context
Detector and RAG as integrated only after the current commit and a real
end-to-end run have been verified.
