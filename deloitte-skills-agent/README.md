# Deloitte Skills Intelligence Agent

An agentic web app that turns job descriptions into a normalized, demand-ranked skills
map for every business function. Built with **FastAPI + LangGraph + OpenAI**, with a
Deloitte-themed HTML/CSS/JS front end.

## What it does

You upload two files:

1. **Functions file** (`.xlsx`) — columns `Function name` and `Definition`.
2. **Job descriptions** (`.zip`) — one or more `.csv`/`.xlsx` files, each with at least
   `JobTitle` and `JobDescription` (ideally `CompanyName`, `Country`, `PostedDate`).
   If a file has no `CompanyName` column, the **filename** is used as the company.

It then runs a **3-agent** pipeline:

| Agent | Role |
|-------|------|
| **1 — Skill Extraction** | Aligns each posting to a function (skips it if none fits), then extracts the functional & technical skills. |
| **2 — Skill Normalization** | Embeds every unique skill (OpenAI embeddings), greedily clusters near-duplicates at a cosine threshold (default 0.90), and gives each cluster one canonical name. This sharply reduces the unique skill count. |
| **3 — Aggregation & Prevalence** | Replaces extracted skills with their cluster name, counts them **year-wise** per function, and computes **prevalence** as a 0–100 demand index (the most in-demand skill in a function = 100). |

## Step-by-step execution

You upload the files once, then **run each agent with its own button** (each unlocks the
next), and **download a workbook after every step**:

- **Agent 1 →** `extracted_skills.xlsx` — one row per aligned posting with the raw
  extracted skills.
- **Agent 2 →** `normalized_skills.xlsx` — Graph RAG normalization. The LLM writes a
  one-line **definition** for each unique skill; skills are embedded as *name + definition*;
  a **similarity graph** is built and **Louvain community detection** groups skills that are
  connected even indirectly; each community gets one canonical name. Sheets: **Normalized
  Records**, **Clusters**, **Definitions**.
- **Agent 3 →** `skill_prevalence.xlsx` — one sheet **per company** + a **Combined** sheet.
  For each Function × Skill it shows the **year-level prevalence** (share of that
  function-year's postings that mention the skill, %), a single combined **Prevalence**
  (recency-weighted average of the yearly shares by default), a **Score** (0–100,
  normalized within the function so the most in-demand skill = 100), and a **Category**
  (Score 0–20 Declining · 21–60 Stable · 61–100 Emerging) — plus a **Volume** sheet of
  postings per function per year. Combine method: `PREVALENCE_METHOD`
  (`recency` | `mean` | `latest` | `pooled`).

## How the agents are wired

Agent 1 runs as a small **LangGraph** per posting (`align → extract`, with a conditional
edge that skips unaligned postings; the aligned ones are extracted **in parallel**).
Agents 2 and 3 are global steps over all kept postings. Each agent is a separate
background task with its own endpoint; the UI polls `GET /api/jobs/{id}` and shows a live
status for each step.

Endpoints: `POST /api/jobs` (upload) → `POST /api/jobs/{id}/extract` →
`POST /api/jobs/{id}/normalize` → `POST /api/jobs/{id}/aggregate`, with downloads at
`/api/jobs/{id}/download/{extraction|normalization|prevalence}`.

## Project layout

```
deloitte-skills-agent/
├── backend/
│   ├── main.py                 # FastAPI app + endpoints + serves frontend
│   ├── config.py               # env-driven settings
│   ├── agents/
│   │   ├── state.py            # LangGraph state
│   │   ├── llm.py              # OpenAI chat + embeddings helpers
│   │   ├── nodes.py            # alignment + extraction
│   │   ├── graph.py            # per-posting graph
│   │   └── normalize.py        # Agent 2: embed + cluster + name
│   ├── services/
│   │   ├── file_parser.py      # Excel + zip parsing (filename->company fallback)
│   │   ├── aggregate.py        # Agent 3: year-wise counts + prevalence
│   │   ├── output_writer.py    # both workbooks
│   │   └── pipeline.py         # 3-agent orchestration (+ concurrency)
│   └── requirements.txt
├── frontend/                   # index.html · styles.css · app.js
└── .env.example
```

## Setup

```bash
cd deloitte-skills-agent
cp .env.example .env          # then edit .env and add your GEMINI_API_KEY

cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

uvicorn main:app --reload
```

Open <http://127.0.0.1:8000>.

## Tuning (.env)

- `MAX_WORKERS` — parallel extraction calls (lower if you hit rate limits).
- `EMBEDDING_MODEL` — OpenAI embedding model for normalization.
- `NORMALIZE_THRESHOLD` — cosine similarity to merge two skills (default 0.90; raise for
  stricter clusters, lower to merge more aggressively).
- `OPENAI_MODEL` — chat model for alignment, extraction, and cluster naming.

## Notes

- **Job store is in-memory** (`JOBS` in `main.py`) — fine for one dev process; use
  Redis / a database for production.
- Extraction LLM calls run **in parallel** across `MAX_WORKERS`.

### Trend categories (two independent verdicts)
Each Function × Skill gets two trend calls, shown side by side so you can see where they agree or diverge:
- **Stats Category** — purely from the year-over-year prevalence **slope** (`TREND_SLOPE_BAND` is the Stable dead-band in percentage points/year).
- **LLM Category** — the model's **market-knowledge** verdict given the **CompanyName**, Function and Skill (`TREND_LLM_ENABLED`, `TREND_LLM_SCOPE=all|combined`).

### LLM providers & automatic fallback
Chat/extraction/naming/trend can run on **Gemini, OpenAI, or Anthropic (Claude)** through the OpenAI-compatible SDK. Set the priority order with `LLM_PROVIDERS` (e.g. `gemini,openai,anthropic`) and supply a key for each provider you want. The app tries them in order and **falls back automatically** when one is unavailable (missing key, error, rate limit, or out of credits).

**Embeddings note:** Agent 2 needs embeddings, which only **OpenAI** and **Gemini** provide — Anthropic has no embeddings API, so it's skipped for that step. Keep at least one OpenAI or Gemini key configured for normalization to work.

### Cost control: minimum-demand filter for trend
`TREND_MIN_MENTIONS` (default 5) skips trend evaluation for low-demand skills. A skill is only given a trend verdict when it is mentioned **more than** this many times in a scope (default 5 → 6+ mentions). Low-volume skills still appear in the workbook with their counts, prevalence and score, but are labelled **Low volume** and **skip the LLM call** — which is where the cost is, so this can cut LLM spend substantially on long-tail skills.
