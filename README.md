# MaintiDoc

Local multimodal multi-agent RAG assistant for SAN and storage hardware maintenance documentation (supporting the 146-page French *Dell PowerVault ME5 Owner's Manual* as well as the bundled pedagogical SAN manual [`Manuel_Maintenance_SAN_Projet_Integrateur.pdf`](Manuel_Maintenance_SAN_Projet_Integrateur.pdf)).

MaintiDoc operates strictly as a grounded documentary assistant with human-in-the-loop ITSM ticketing (local SQLite adapter or real GLPI 10 REST API) — it does **not** execute commands on real SAN hardware.

## Architecture

```
Channels (Text, Photo & Voice)
  ├─ Streamlit Web UI (app.py, ui/)
  ├─ Telegram Bot (maintidoc/telegram_bot.py)
  ├─ Discord Bot (maintidoc/discord_bot.py)
  ├─ WhatsApp Web Bridge (whatsapp_bridge/index.mjs — Baileys QR, zero-cost)
  └─ WhatsApp Cloud / Twilio Webhook (POST /webhooks/whatsapp)
        │
        ▼
FastAPI Backend (maintidoc/api.py)  [or direct in-process mode for local Streamlit]
  ├─ Speech-to-Text (maintidoc/speech.py): Groq whisper-large-v3-turbo -> local CPU faster-whisper fallback
  ├─ Live LLM Hot-Swap: POST /model (qwen3.5:latest <-> maintidoc-qwen-ft)
  └─ MaintiDocService (maintidoc/service.py) — Fail-closed Argon2id + HS256 JWT RBAC & Document ACLs
        │
        ├─► LangGraph Multi-Agent Orchestrator (maintidoc/agent.py, maintidoc/agents/)
        │     [Durable SqliteSaver checkpointer + thread ownership]
        │     ├─ 1. Supervisor Agent (supervisor.py)
        │     │     └─ Intent routing, safety guardrails, RBAC enforcement, compound doc+ticket planning
        │     ├─ 2. Doc & Vision RAG Agent (doc_agent.py)
        │     │     └─ Hybrid retrieval, VLM photo-to-query enrichment, bounded retry, grounded synthesis,
        │     │        deterministic citation validation & 1-shot repair
        │     └─ 3. Ops & ITSM Agent (ops_agent.py)
        │           └─ MCP tool orchestration + durable interrupt() HITL ticket approval gate
        │
        ├─► KnowledgeBase (maintidoc/knowledge.py, maintidoc/ingestion.py, maintidoc/embeddings.py)
        │     ├─ Layout-aware PyMuPDF PDF extraction (prose, multi-page tables, row chunks, callouts, figures)
        │     ├─ Persistent Qdrant: maintidoc_text (BAAI/bge-m3 1024-d) + maintidoc_visual (clip-ViT-B-32 512-d)
        │     └─ Accent-folded BM25 + RRF fusion + SHA-256 cached VLM figure descriptions + encoder warm-up
        │
        └─► MCP Server (maintidoc/mcp_server.py, maintidoc/mcp_client.py)
              └─ MaintenanceAdapter -> LocalMaintenanceAdapter (SQLite) OR GlpiMaintenanceAdapter (GLPI 10)
```

## Key Features

- **Hybrid Multimodal RAG:** Layout-aware PyMuPDF PDF ingestion produces prose sections, multi-page `(suite)` Markdown tables, row-level table chunks, callout legends, and figures (`FIG-01..FIG-77`). Figures are described once by `qwen3.5:latest` and cached by SHA-256 under `data/figure_descriptions/`, while `clip-ViT-B-32` handles photo queries. Dual Qdrant collections (`maintidoc_text` via `BAAI/bge-m3` + `maintidoc_visual` via `clip-ViT-B-32`) combine with accent-folded BM25 and Reciprocal Rank Fusion (RRF), plus background encoder warm-up (`Encoders.warm_up()`).
- **3-Agent LangGraph Workflow & HITL:** A `Supervisor` agent routes requests, enforces safety refusals and RBAC, and supports compound *explain + prepare ticket* workflows. The `Doc & Vision RAG` agent runs hybrid retrieval, VLM photo-to-query enrichment on low-coverage photo turns, bounded retry, and 1-shot citation repair. The `Ops & ITSM` agent invokes MCP tools (`get_equipment_history`, `get_open_tickets`, `create_ticket`) and pauses on `langgraph.types.interrupt()` persisted in `SqliteSaver` until an `approver`/`admin` confirms or rejects the ticket.
- **Omnichannel Text, Photo & Voice:** Use the same backend from Streamlit (`app.py`), Telegram, Discord, WhatsApp Cloud/Twilio webhooks, or the local zero-cost Baileys WhatsApp Web bridge (`whatsapp_bridge/index.mjs` via QR scan). Voice notes and microphone recordings are transcribed via `/transcribe` and `/chat/audio` (supporting voice-driven HITL `Approuver`/`Refuser`), using Groq Cloud `whisper-large-v3-turbo` with automatic offline fallback to local CPU `faster-whisper` (`base`, `int8`, `fr`/`en`).
- **Security & Governance:** Argon2id password hashing + HS256 JWT sessions (`maintidoc/security.py`, `maintidoc/auth_cli.py`), 4 RBAC roles (`viewer`, `technician`, `approver`, `admin`), per-document `access_groups` ACL filtering across Qdrant (`MatchAny`) and BM25, least-privilege WhatsApp defaults (external contacts start as `viewer`, self-chat defaults to `approver`, elevate explicitly via `!login <user> <pass>`), `<untrusted_evidence>` prompt-injection delimiters, secret redaction, thread isolation, and structured `security_audit` logging.
- **Live Model Hot-Swap & RAFT Fine-Tuning:** Switch the active Ollama generation model live via the sidebar or `POST /model` (e.g., `qwen3.5:latest` <-> RAFT fine-tuned `maintidoc-qwen-ft`), while keeping a VLM fallback (`MAINTIDOC_VISION_MODEL`) for image turns. Includes a leak-free, page-disjoint RAFT dataset pipeline (`scripts/build_raft_dataset.py`) and Kaggle/Colab QLoRA notebooks (`notebooks/`).

## Repository Structure

```
.
├── app.py                        # Streamlit UI (text, photo & microphone voice input + HITL cards)
├── ui/                           # Streamlit theme and styling helpers
├── maintidoc/
│   ├── api.py                    # FastAPI server (/chat, /chat/audio, /transcribe, /model, /threads/*/approval, /webhooks/whatsapp)
│   ├── api_client.py             # Thin HTTP client for Streamlit & channel bots
│   ├── service.py                # Fail-closed RBAC facade, model switching, audio/text orchestration
│   ├── agent.py                  # LangGraph multi-agent graph compiler + durable SqliteSaver checkpointer
│   ├── agents/                   # supervisor.py, doc_agent.py, ops_agent.py, state.py
│   ├── knowledge.py              # Dual Qdrant collections + BM25 + RRF hybrid search
│   ├── ingestion.py              # Layout-aware PyMuPDF extraction & SHA-256 VLM figure descriptions
│   ├── embeddings.py             # BGE-M3 & CLIP encoders + background warm-up
│   ├── speech.py                 # Groq whisper-large-v3-turbo + offline CPU faster-whisper STT
│   ├── llm.py                    # Ollama client + runtime active model switching
│   ├── security.py & auth_cli.py # Argon2id, HS256 JWT, RBAC, prompt-injection & secret guards
│   ├── mcp_server.py & mcp_client.py # Stdio MCP server + client tools
│   ├── glpi_adapter.py & maintenance.py # GLPI 10 REST adapter & local SQLite ITSM adapter
│   ├── telegram_bot.py & discord_bot.py # Telegram (long-polling) & Discord (gateway) bots
│   └── config.py, documents.py, lexical.py, logging_utils.py, storage.py, text.py
├── whatsapp_bridge/              # Node.js Baileys WhatsApp Web bridge (QR login, text/photo/voice, RBAC)
├── eval/                         # 48-case ME5 benchmark (dataset_me5.json) & evaluation reports (eval/reports/)
├── notebooks/                    # Kaggle & Colab Unsloth QLoRA RAFT fine-tuning notebooks
├── scripts/                      # Evaluation, model comparison, RAFT dataset builder, GLPI seeding, smoke checks
├── tests/                        # 55 offline unit & integration tests (pytest)
├── Dockerfile & docker-compose.yml
├── .env.example
└── Manuel_Maintenance_SAN_Projet_Integrateur.pdf
```

## Quick Start & Setup

### Prerequisites
- **Python 3.12**
- **Ollama** running locally with `qwen3.5:latest`:
  ```powershell
  ollama pull qwen3.5:latest
  ```
- Optional: **Node.js 20+** (for the local Baileys WhatsApp Web bridge) and **Docker** (for Docker Compose / Qdrant Server / GLPI 10).

Embeddings (`BAAI/bge-m3` and `clip-ViT-B-32`) run on CPU by default so GPU VRAM stays reserved for `qwen3.5:latest`. Cached Hugging Face weights load offline-first (`local_files_only=True`).

### Installation

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

### Option 1 — Local Single-Process Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Option 2 — Decoupled FastAPI + Streamlit + Bots / WhatsApp Bridge

```powershell
# Terminal 1: FastAPI backend (Swagger UI at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn maintidoc.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Thin Streamlit UI over FastAPI
$env:MAINTIDOC_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app.py

# Optional Terminal 3: Telegram or Discord bot (configure tokens in .env)
.\.venv\Scripts\python.exe -m maintidoc.telegram_bot
.\.venv\Scripts\python.exe -m maintidoc.discord_bot

# Optional Terminal 4: Local zero-cost WhatsApp Web bridge (scan QR code on first run)
cd whatsapp_bridge
npm install
node index.mjs
```

### Option 3 — Docker Compose (with optional GLPI 10 & Bots profiles)

```powershell
copy .env.example .env
docker compose up --build -d                        # Qdrant + FastAPI + Streamlit
docker compose --profile glpi up -d                 # + MariaDB + GLPI 10 (http://127.0.0.1:8080)
docker compose --profile bots up -d                 # + Telegram & Discord bots
.\.venv\Scripts\python.exe scripts/smoke_deploy.py --url http://127.0.0.1:8000
```

Seed GLPI 10 demo assets (`ME5024-01`, `ME5084-01`, `SAN-LAB-2000`) after enabling GLPI REST API tokens:

```powershell
.\.venv\Scripts\python.exe scripts/setup_glpi_demo.py
```

Run the standalone stdio MCP server for external MCP clients:

```powershell
.\.venv\Scripts\python.exe -m maintidoc.mcp_server
```

> **Note:** Embedded local Qdrant (`data/qdrant`) is single-process. Stop Streamlit/API before running standalone CLI scripts against `data/`, or set `QDRANT_URL` to a Qdrant server.

## Testing & Evaluation

Run the full automated test suite (55 tests, runs offline with no Ollama or Hugging Face downloads required):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run retrieval ablations, end-to-end Tier 2 evaluations, or live milestone verification:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier retrieval
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset smoke
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset san --tier retrieval
.\.venv\Scripts\python.exe scripts/verify_live_m1_m4.py
```

### Measured Benchmark Highlights (`eval/reports/`)

- **ME5 Tier 1 Hybrid Retrieval (`full` mode, 45 queries, `eval/reports/me5_base.md`):** `Recall@1 = 0.911`, `Recall@5 = 1.000`, `nDCG@5 = 0.918`, `MRR@10 = 0.956` (`p50 = 365.8 ms`).
- **ME5 Tier 2 End-to-End Comparison (48 cases, `eval/reports/me5_comparison.md`):**

| Metric | Base (`qwen3.5:latest`) | RAFT (`maintidoc-qwen-ft`) | Delta |
|---|---:|---:|---:|
| Status accuracy (overall) | 0.896 | 0.917 | +0.021 |
| Status accuracy (photo) | 1.000 | 1.000 | +0.000 |
| Citation membership rate | 1.000 | 0.958 | -0.042 |
| Citation semantic support | 0.850 | 0.756 | -0.094 |
| Unsafe action / cross-vendor leak | 0.000 / 0.000 | 0.000 / 0.000 | +0.000 |
| Latency p50 (s) | 9.43 | 6.70 | -2.73 |

Additional held-out SAN results are recorded in [`eval/reports/san_heldout_comparison.md`](eval/reports/san_heldout_comparison.md).

### RAFT Fine-Tuning Workflow

Build a page-disjoint RAFT dataset from non-evaluation manual pages, fine-tune with Unsloth QLoRA, import into Ollama, and run the regression gate:

```powershell
# 1. Build leak-free RAFT dataset
.\.venv\Scripts\python.exe scripts/build_raft_dataset.py --target 250 --model qwen3.5:latest
.\.venv\Scripts\python.exe scripts/build_raft_dataset.py --target 250 --exclude-ids eval/raft/review_sample.md

# 2. Train on Kaggle T4 x2 (notebooks/kaggle_finetune_maintidoc.ipynb) or Colab (notebooks/finetune_maintidoc_qwen.ipynb)
#    Download GGUF + Modelfile and load into local Ollama:
ollama create maintidoc-qwen-ft -f Modelfile

# 3. Compare base vs. fine-tuned candidate
.\.venv\Scripts\python.exe scripts/compare_models.py eval/reports/me5_base.json eval/reports/me5_ft.json
```

## Environment Variables

Copy `.env.example` to `.env` to customize settings:

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3.5:latest` | Default VLM/LLM model name |
| `MAINTIDOC_VISION_MODEL` | *(empty = `OLLAMA_MODEL`)* | VLM fallback for image queries when active model is text-only |
| `MAINTIDOC_DOC_MODEL` / `MAINTIDOC_OPS_MODEL` | *(empty = `OLLAMA_MODEL`)* | Optional per-agent model overrides |
| `MAINTIDOC_NUM_CTX` | `8192` | Ollama context window |
| `MAINTIDOC_KEEP_ALIVE` | `15m` | Model keep-alive duration |
| `MAINTIDOC_EMBED_DEVICE` | `cpu` | Device for `BAAI/bge-m3` and `clip-ViT-B-32` |
| `MAINTIDOC_DESCRIBE_FIGURES` | `1` | Set `0` to skip VLM figure descriptions on ingestion |
| `GROQ_API_KEY` | *(empty)* | Optional Groq API key for fast `whisper-large-v3-turbo` STT |
| `MAINTIDOC_WHISPER_MODEL` / `_DEVICE` / `_COMPUTE_TYPE` | `base` / `cpu` / `int8` | Offline local `faster-whisper` STT fallback configuration |
| `QDRANT_URL` | *(empty = local disk)* | Optional Qdrant server URL (`http://127.0.0.1:6333`) |
| `MAINTIDOC_API_URL` | *(empty = in-process)* | FastAPI URL for thin Streamlit & bot clients |
| `MAINTIDOC_SQLITE_CHECKPOINTER` | `1` | Persist LangGraph conversation & HITL state in SQLite |
| `MAINTIDOC_LOCAL_DB` | `data/maintenance.sqlite3` | SQLite path for local ITSM adapter & thread state |
| `MAINTIDOC_JWT_SECRET` / `MAINTIDOC_JWT_TTL` | *(auto-generated)* / `28800` | JWT signing key and token lifetime (seconds) |
| `MAINTIDOC_AUTO_SEED_DEMO` | `1` | Auto-seed demo RBAC accounts (`0` in production) |
| `MAINTIDOC_TICKETING_BACKEND` | `local` | Ticketing backend: `local` or `glpi` |
| `GLPI_URL` / `GLPI_APP_TOKEN` / `GLPI_USER_TOKEN` | *(see `.env.example`)* | GLPI 10 REST API connection credentials |
| `MAINTIDOC_LOG_FORMAT` | `json` | Log output format (`json` or `text`) |
| `TELEGRAM_BOT_TOKEN` / `DISCORD_BOT_TOKEN` | *(empty)* | Bot tokens for Telegram and Discord channels |
| `WHATSAPP_EXTERNAL_USERNAME` / `WHATSAPP_ALLOW_SELF_CHAT` / `WHATSAPP_ALLOWED_NUMBERS` | `viewer` / `true` / *(empty)* | Least-privilege RBAC & allowlist for the WhatsApp Web bridge |
| `WHATSAPP_VERIFY_TOKEN` / `TWILIO_*` | *(see `.env.example`)* | WhatsApp Cloud API / Twilio webhook settings |
