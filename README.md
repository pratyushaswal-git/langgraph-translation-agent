# LangGraph Translation Agent

**Live API (Swagger UI):** https://langgraph-translation-agent.onrender.com/docs · **Health:** https://langgraph-translation-agent.onrender.com/health · **CI:** [GitHub Actions](https://github.com/pratyushaswal-git/langgraph-translation-agent/actions)

A focused, zero-cost (`$0`) proof-of-work service that rebuilds a multi-step **localization/translation workflow** using **LangGraph**, **LangSmith**, **Cloudflare Workers AI**, **FastAPI**, and **Docker** — plus an honest eval comparison against a single-prompt baseline and plain Python loops.

> **Synthetic data notice:** Every string and glossary entry in `data/` belongs to a fictional SaaS product (*Northstar Cloud*, *TracePulse*, *FlowGrid*). It contains **zero private client copy**.

---

## Architecture

```mermaid
flowchart LR
    START([START]) --> D["draft_translate\n(glossary lookup + LLM)"]
    D -->|error| END([END])
    D --> C["check_placeholders\n(deterministic Python tool)"]
    C --> R["blind_review\n(separate prompt, no drafter notes)"]
    R -->|error| END
    R -->|"issues & rev < 2"| V["revise\n(LLM with issue list)"]
    V -->|error| END
    V --> C
    R -->|"pass or rev == 2"| H["human_approval\n(LangGraph interrupt())"]
    H -->|"resume: approve / edit / reject"| F[finalize]
    F --> END
```

Key design choices:
- **Deterministic guardrails override the LLM reviewer:** If a draft drops `{placeholders}`, misses a required glossary term, hits a forbidden brand translation, or exceeds `max_length_ratio`, `blind_review` is forced to `passed=False` even if the model returned `passed=True`.
- **Bounded retries & quota handling:** Transient 429/5xx calls retry up to 2 times with exponential backoff; daily Cloudflare neuron-limit errors short-circuit cleanly to `status="error"` (HTTP `503` in FastAPI) instead of looping.
- **Offline mock mode:** `--mock` / `USE_MOCK_LLM=true` disables outbound LLM **and** LangSmith calls so `pytest` and CI run at `$0` with zero secrets.

---

## Real Eval Results (`n = 14`, Synthetic Dataset)

Recorded verbatim from [`results/eval_live_20261231_114215.json`](results/eval_live_20261231_114215.json) on **2026-12-31** using **`@cf/meta/llama-3.3-70b-instruct-fp8-fast`** on Cloudflare Workers AI (5 German, 5 French, 4 Hindi strings in [`data/eval_set.yaml`](data/eval_set.yaml)).

| Metric | Single-prompt `baseline` *(no glossary, no review)* | Full LangGraph `graph` *(glossary + checker + blind review + revise)* |
|---|---:|---:|
| **Overall objective pass rate** | **8/14 (57.1%)** | **14/14 (100.0%)** |
| Placeholder preservation | 100.0% | 100.0% |
| Required glossary / brand terms | 57.1% | 100.0% |
| Forbidden mistranslations clean | 92.9% | 100.0% |
| Length ratio OK | 100.0% | 100.0% |
| Runtime errors | 0 | 0 |
| Latency — **median** | **839.19 ms** | **1680.68 ms** *(2.0×)* |
| Latency — p95 | 11235.84 ms | 8057.72 ms |
| Latency — mean | 1896.32 ms | 2346.66 ms |
| Total revisions (cases revised) | 0 (0) | 2 (1) |
| Avg revisions / case | 0 | 0.14 |
| Total Cloudflare `usage.neurons` | **97.909** *(6.9935/case)* | **331.7995** *(23.7/case, 3.39×)* |

Total combined neuron spend for the full 14-case comparison: **429.71 / 10,000** free daily neurons (~4.3%).

### LangSmith Dataset & Experiment Runs
- Dataset: `northstar-translation-eval-v1` (`cf382a59-22cc-4f25-aac0-e78a373d11fe`)
- Baseline experiment: `eval-baseline-20261231-114211-cfc573ec`
- Graph experiment: `eval-graph-20261231-114211-206222be`
- Host: `https://aws.api.smith.langchain.com` (AWS LangSmith region)

### What actually failed in `baseline` (6 of 14 cases)
1. **`de-03-billing`** — used `Abrechnungszyklus` instead of glossary term `Abrechnungszeitraum`.
2. **`fr-04-tracepulse`** — nominalized `déployer` into `déploiement` (note: grammatically natural French, flagged because our substring check requires the exact glossary verb form).
3. **`fr-05-flowgrid-sso`** — expanded `SSO` to `authentification unique`, dropping the required acronym `SSO`.
4. **`hi-01-welcome`** — transliterated the brand name `Northstar Cloud` into the forbidden variant `नॉर्थस्टार क्लाउड`, and wrote `कार्यक्षेत्र` instead of `वर्कस्पेस`.
5. **`hi-02-api-key`** — transliterated `API` into `एपीआई` instead of keeping `API कुंजी`.
6. **`hi-04-tracepulse`** — wrote `तैनाती` instead of `डिप्लॉय`.

### What LangSmith tracing & saved JSON revealed in `graph`
- **One picky revise loop dominated cost:** Only **1 case** (`fr-04-tracepulse`) entered the revise loop, hitting `MAX_REVISIONS=2`. It passed every deterministic check (`passed: true`), yet the blind LLM reviewer kept returning `review_passed: false` (and the revised output even dropped the trailing period). That single string consumed **86.1018 neurons** (**26.0%** of the entire 14-case `graph` run's 331.7995 neurons) and spiked latency to **8057.72 ms** (vs. ~1.3–2.5 s / ~17–22 neurons on typical cases).
- **Important attribution caveat:** Most of the `57.1% → 100.0%` jump comes from **injecting the glossary and deterministic checks**, *not* solely from using LangGraph over a plain Python loop.

---

## Plain Python Loop vs. LangGraph + LangSmith (Honest Trade-Offs)

| Dimension | Plain Python loop | This repo (LangGraph + LangSmith) |
|---|---|---|
| Code footprint | Smaller (~100–150 lines for draft/check/revise) | `src/graph.py` is 387 lines (including CLI & history), `src/llm.py` 429, `src/api.py` 351 |
| Branching & revise cap | Simple `for` loop works well for linear flows | Explicit `StateGraph` nodes & conditional edges make error short-circuits and `MAX_REVISIONS` easy to inspect |
| Human-in-the-loop pause/resume | Requires DIY state serialization + status polling | Built-in `interrupt()` + `Command(resume=...)` + checkpointer (`MemorySaver` here) |
| Observability | Manual print/JSON logging | Automatic per-node trace trees, latency breakdown, and dataset experiments in LangSmith |
| Latency / token overhead | ~1 call on easy strings (839 ms / 7 neurons here) | Draft + blind review costs ~2× median latency and ~3.4× neurons here |

**When I would choose plain Python:** Simple single-step translation or batch glossary enforcement without human-approval pauses — less dependency overhead and faster cold starts.

**When I would choose LangGraph + LangSmith:** Workflows with **human-in-the-loop checkpoints**, multiple review/tool branches, and recurring eval datasets where node-level cost/latency regressions (like `fr-04-tracepulse` burning 26% of run neurons) need to be visible immediately.

---

## Limitations & Gotchas Found Live

- **Small synthetic eval set:** 14 short SaaS strings across 3 languages is great for a proof-of-work benchmark, not representative of long-form enterprise localization traffic.
- **Substring glossary matching:** Simple case-insensitive substring checks are fast and deterministic, but can penalize valid inflections/nominalizations (e.g., French `déploiement` vs. `déployer`).
- **In-memory checkpointer:** `MemorySaver` stores paused threads in RAM — restarting the FastAPI process clears pending threads (planned upgrade: `langgraph-checkpoint-sqlite`).
- **Real 2026 provider quirks we hit & fixed:**
  - `@cf/meta/llama-3.1-8b-instruct` returned HTTP `410 Gone` on Cloudflare Workers AI; switched to active `@cf/meta/llama-3.3-70b-instruct-fp8-fast`.
  - LangSmith `0.18.4` rejects setting **both** `LANGSMITH_PROJECT` and `LANGSMITH_AGENT_ID` + `LANGSMITH_AGENT_ENVIRONMENT` at once; AWS-region accounts also require `LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`.

---

## Quick Start

### 1. Offline mode (`$0`, zero keys needed)
```bash
uv venv --python 3.11 .venv
uv pip install -r requirements.txt --python .venv/bin/python

# Run unit & API tests (31 offline tests)
.venv/bin/pytest -v

# Smoke-test graph & eval harness with mock LLM
.venv/bin/python -m src.graph --mock --lang de --approve
.venv/bin/python -m src.eval --mock --mode baseline,graph

# Start local FastAPI server in mock mode
USE_MOCK_LLM=true LANGSMITH_TRACING=false .venv/bin/uvicorn src.api:app --reload
```
Open Swagger UI at `http://127.0.0.1:8000/docs`.

### 2. Live mode (free-tier Cloudflare Workers AI + LangSmith)
```bash
cp .env.example .env
# Fill CLOUDFLARE_ACCOUNT_ID, CLOUDFLARE_API_TOKEN, LANGSMITH_API_KEY
# Set USE_MOCK_LLM=false (keep LANGSMITH_PROJECT unset if using LANGSMITH_AGENT_ID)

.venv/bin/python -m src.graph --lang de --approve
.venv/bin/python -m src.eval --mode graph --limit 3 --no-save
.venv/bin/python -m src.eval --mode baseline,graph --upload-langsmith
```

---

## API Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Returns `{status, mode, model}` |
| `POST` | `/translate` | Runs graph until `human_approval` interrupt (`400` bad lang/glossary, `503` quota/LLM error) |
| `GET` | `/translate/{thread_id}` | Returns persisted graph state, `glossary_hits`, and `revision_history` (`404` if missing) |
| `POST` | `/translate/{thread_id}/resume` | Resumes paused run with `{approved, edited_text?, reviewer_note?}` (`409` if already finished) |
| `GET` | `/docs` | Auto-generated OpenAPI / Swagger UI |

All responses include `X-Request-ID`, correlated with single-line structured JSON logs on stdout.

### Live Demo & Rate Limiting
- **Live Render API / Swagger UI:** https://langgraph-translation-agent.onrender.com/docs *(runs in `live` mode on Render's free Docker tier — spins down when idle)*.
- `POST /translate` is protected by an in-memory rate limiter (`src/api.py`) returning HTTP `429` with `Retry-After`:
  - Code defaults: `RATE_LIMIT_PER_IP_PER_MIN=5` (per client IP via `X-Forwarded-For`) and `RATE_LIMIT_DAILY_TOTAL=100` (global UTC-day cap — at ~23.7 avg neurons/graph call, that caps typical spend around ~2,400 of the 10,000 daily free neurons).
  - The live Render deployment configures both env vars explicitly to guard the shared free daily neuron quota.
- Invalid requests (`400`/`422`), `/health`, `/docs`, `GET /translate/{id}`, and `POST /translate/{id}/resume` (0 LLM calls) are exempt.
- *Honest note:* counters live in RAM on a single container, so restarts/spin-downs reset them; Cloudflare's hard 10k/day cap still guarantees `$0` billing risk. For multi-replica production, move counters to Redis/Upstash.

---

## Docker & CI

### Run locally in Docker (mock mode, `$0`)
```bash
docker compose up --build
```
- The image uses `python:3.11-slim`, runs as non-root `appuser`, excludes `.env` via `.dockerignore`, and defines a `HEALTHCHECK` against `GET /health`.
- To run live inside Docker, override the defaults from your shell:
  ```bash
  USE_MOCK_LLM=false LANGSMITH_TRACING=true docker compose up --build
  ```
- **CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs offline `pytest -v` (zero secrets) and verifies `docker build` on every push/PR to `main`.

### Container → Kubernetes Mapping *(reference only)*
This repo is **not** deployed to production Kubernetes, and [`k8s/example-deployment.yaml`](k8s/example-deployment.yaml) is included purely as a reference manifest showing how the container maps onto standard primitives:

| Concern | Local Docker Compose | Kubernetes Equivalent |
|---|---|---|
| Non-secret runtime config | `environment:` (`CF_MODEL`, `LANGSMITH_ENDPOINT`, ...) | `ConfigMap` (`translation-agent-config`) |
| API credentials | `.env` via `env_file:` *(never baked into layers)* | `Secret` (`translation-agent-secrets`, managed externally) |
| Health & restarts | `HEALTHCHECK` on `GET /health` | `readinessProbe` + `livenessProbe` on `GET /health` |
| Networking | `ports: 8000:8000` | `ClusterIP` `Service` (`80 -> 8000`) |
| Statefulness note | Single container (`MemorySaver`) | `replicas: 1` until checkpointer moves to Postgres/Redis |

### Optional Free Deploy (Render)
1. Push this repo to a **public GitHub repository** (confirm `.env` is untracked!).
2. On Render, create a new **Web Service** → connect your GitHub repo → **Environment: Docker** → **Free** plan.
3. Add env vars in the Render Dashboard (**Environment** tab): `USE_MOCK_LLM=true` *(or `false` + Cloudflare & LangSmith keys — never bake `.env` into the image)*.
4. *Honest note:* Render's free web service spins down when idle, so the first request after inactivity has a cold-start delay (and restarts clear in-memory `MemorySaver` threads).

---

## Roadmap

- **Complete:** setup, synthetic dataset/tools, LangGraph + mock + live LangSmith tracing, FastAPI service + JSON logs + rate limiting, live 14-case eval + honest comparison, Docker + GitHub Actions CI + K8s reference manifest, and live Render free-tier deploy.
- **Next optional enhancements:** persistent SQLite/Postgres checkpointer (`langgraph-checkpoint-sqlite`), Redis/Upstash distributed rate limiter, and a second Workers AI model comparison inside the same LangSmith dataset.
