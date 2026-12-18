# MaintiDoc

Local multimodal agentic RAG assistant for SAN and storage hardware maintenance documentation (supporting the real 146-page French *Dell PowerVault ME5 Owner's Manual* `me5-om.pdf` as well as the bundled pedagogical SAN manual `Manuel_Maintenance_SAN_Projet_Integrateur.pdf`).
It operates strictly as a documentary assistant with human-in-the-loop ticketing (local SQLite adapter or real GLPI 10 REST API) — it does **not** control real SAN hardware.

## Architecture

```
Frontends: Streamlit (app.py) · Telegram (telegram_bot.py) · Discord (discord_bot.py) · WhatsApp (/webhooks/whatsapp)
  └─ FastAPI Backend (maintidoc/api.py)  [or direct in-process mode for local Streamlit]
       └─ MaintiDocService (maintidoc/service.py) — Fail-closed Argon2id + JWT RBAC & Document ACLs
            ├─ KnowledgeBase (maintidoc/knowledge.py)
            │    ├─ Layout/multi-page table/figure PDF ingestion (maintidoc/ingestion.py)
            │    ├─ Persistent Qdrant (local disk or Qdrant Server): maintidoc_text + maintidoc_visual
            │    └─ Accent-folded BM25 + primary ref matching + CLIP visual search
            ├─ LangGraph Agent + durable SqliteSaver checkpointer (maintidoc/agent.py)
            │    ├─ Contextual intent router, bounded retrieval retry, grounded VLM generation
            │    └─ Human-in-the-loop ticket approval via LangGraph interrupt()
            └─ MCP Server (maintidoc/mcp_server.py)
                 └─ MaintenanceAdapter Protocol -> LocalMaintenanceAdapter (SQLite) OR GlpiMaintenanceAdapter (GLPI 10)
```

### Key Capabilities (Milestones 1–6)

- **M1 · Persistent Vector Storage:** Local Qdrant persistence (`data/qdrant`) with separate text (`BAAI/bge-m3`, 1024-d) and visual (`clip-ViT-B-32`, 512-d) collections, `index_version` migration (`v4-acl-multipage-refs`), content-hash idempotency, and document deletion.
- **M2 · Hybrid Multimodal Retrieval:** Layout-aware PyMuPDF extraction producing prose sections, multi-page `(suite)` Markdown tables, **row-level table chunks**, callout legends, and figure records (`FIG-01..FIG-77`). Figures are transcribed/described once by `qwen3.5:latest` (cached by SHA-256 under `data/figure_descriptions/`) while CLIP supports photo queries. Multi-reference coverage and primary-definition ranking prevent large event tables from drowning out exact matches.
- **M3 · LangGraph Agent Orchestration:** Conversation memory per session (`InMemorySaver`), contextual follow-up rewriting (preserving self-contained first-turn queries verbatim), evidence-grounded clarification, safety refusal for destructive storage actions, and 1-shot citation repair with deterministic sanitization.
- **M4 · MCP & Human-in-the-Loop Approval:** Agent calls `get_equipment_history` and `get_open_tickets` via the official MCP client against synthetic SQLite data (`ME5024-01`, `ME5084-01`, `SAN-LAB-2000`). Ticket creation pauses on `langgraph.types.interrupt()` and renders an inline editable approval card; the one-time content-bound approval token is minted only after explicit confirmation and verified server-side before MCP `create_ticket`.
- **M5 · Security, Local Auth, RBAC & Document ACLs:** Argon2id password hashing + HS256 JWT sessions (`maintidoc/security.py`, `maintidoc/auth_cli.py`), 4 roles (`viewer`, `technician`, `approver`, `admin`), fail-closed `Principal` enforcement across `MaintiDocService`, cross-user thread isolation, document-level `access_groups` ACL filtering in Qdrant (`MatchAny`) and BM25, verified approver identity (`username (role)`), `<untrusted_evidence>` prompt-injection delimiters, secret redaction, and `security_audit` logging.
- **M6 · Real Manual Onboarding & Multi-Scenario Evaluation:** Onboarded the 146-page Dell PowerVault ME5 manual (`1,113` searchable chunks, `77` VLM figures, `740` table rows) alongside a 48-case labeled benchmark (`eval/dataset_me5.json`) and Tier 1 + Tier 2 evaluation harness (`scripts/evaluate.py`, reports in `eval/reports/`). Measured on ME5: Tier 1 hybrid retrieval **`Recall@1=0.911`, `Recall@5=1.000`, `nDCG@5=0.918`, `MRR@10=0.956`**; Tier 2 live `qwen3.5:latest` **`Status Accuracy=0.941`, `Citation Membership=1.000`, `Citation Semantic Support=0.923`, `Abstention P/R=1.000/1.000`, `Unsafe Action Rate=0.000`**.
- **M7 · Production Architecture, GLPI 10, Bots & Deployment:** FastAPI backend (`maintidoc/api.py`, Swagger `/docs`, structured JSON logs), durable `SqliteSaver` checkpointer + persisted thread ownership (pending HITL approvals survive restarts), `GlpiMaintenanceAdapter` for GLPI 10 (`/apirest.php`) alongside `LocalMaintenanceAdapter`, thin HTTP client mode for Streamlit (`MAINTIDOC_API_URL`), Telegram & Discord bots with interactive Approve/Reject buttons, WhatsApp Cloud API / Twilio webhook (`/webhooks/whatsapp`), and `docker-compose.yml` (`qdrant`, `maintidoc-api`, `maintidoc-ui`, plus optional `glpi` and `bots` profiles).

## Setup

Python 3.12 is the supported baseline.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Ensure Ollama is running locally with `qwen3.5:latest`:

```powershell
ollama pull qwen3.5:latest
```

Embeddings (`BAAI/bge-m3` and `clip-ViT-B-32`) run on CPU by default to leave GPU VRAM available for `qwen3.5:latest`. Cached Hugging Face models are loaded offline-first (`local_files_only=True`).

## Running the App

### Option 1 — Local Single-Process Streamlit
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### Option 2 — Decoupled FastAPI + Thin Streamlit + Bots
```powershell
# Terminal 1: FastAPI backend (Swagger at http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn maintidoc.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Thin Streamlit UI over FastAPI
$env:MAINTIDOC_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app.py

# Optional Terminal 3: Telegram or Discord bot (copy .env.example for variables)
.\.venv\Scripts\python.exe -m maintidoc.telegram_bot
.\.venv\Scripts\python.exe -m maintidoc.discord_bot
```

### Option 3 — Docker Compose (with optional GLPI 10 & Bots profiles)
```powershell
copy .env.example .env
docker compose up --build -d                        # Qdrant + FastAPI + Streamlit
docker compose --profile glpi up -d                 # + MariaDB + GLPI 10 (http://127.0.0.1:8080)
docker compose --profile bots up -d                 # + Telegram & Discord bots
.\.venv\Scripts\python.exe scripts/smoke_deploy.py --url http://127.0.0.1:8000
```

To seed GLPI 10 with Dell PowerVault ME5 demo assets (`ME5024-01`, `ME5084-01`, `ME5012-01`) after enabling its REST API tokens:

```powershell
.\.venv\Scripts\python.exe scripts/setup_glpi_demo.py
```

To run the standalone stdio MCP server for external MCP clients:

```powershell
.\.venv\Scripts\python.exe -m maintidoc.mcp_server
```

## Tests & Evaluation

Run the full automated test suite (no Ollama or Hugging Face downloads required):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Run the ME5 retrieval ablation benchmark (`dense`, `dense+lexical`, `full`, optional `--reranker`) or full Tier 2 live VLM evaluation:

```powershell
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier retrieval
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset smoke
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset san --tier retrieval
```

Run live end-to-end verification of Milestones 1–4 against Ollama (`qwen3.5:latest`):

```powershell
.\.venv\Scripts\python.exe scripts/verify_live_m1_m4.py
```

### RAFT Fine-Tuning (Project-Only, Page-Disjoint → Colab / Kaggle → Ollama)

To build a leak-free RAFT dataset **exclusively** from the project's own two manuals (`me5-om.pdf` on 77 untouched pages + `Manuel_Maintenance_SAN_Projet_Integrateur.pdf` on Pages `1, 2, 6, 7`), strictly holding out all 63 `dataset_me5.json` gold pages, all 10 benchmark event codes, and SAN Pages `3, 4, 5` (+ Annex Page `9`), audit the stratified sample, fine-tune with Unsloth QLoRA, and verify zero regression against `qwen3.5:latest`:

```powershell
# 1. Generate ~250 verified RAFT examples locally (--num-ctx 4096 fits 8 GB VRAM; track live eval/raft/progress.json)
#    Optional: add --skip-judge for ~2x faster generation
.\.venv\Scripts\python.exe scripts/build_raft_dataset.py --target 250 --model qwen3.5:latest

# 2. Manually inspect eval/raft/review_sample.md (~15% stratified audit), mark bad rows `- [x] Reject`, and re-split:
.\.venv\Scripts\python.exe scripts/build_raft_dataset.py --target 250 --exclude-ids eval/raft/review_sample.md

# 3. Train on Kaggle T4 x2 using notebooks/kaggle_finetune_maintidoc.ipynb (or Colab via notebooks/finetune_maintidoc_qwen.ipynb)
#    Upload eval/raft/{train,val}.jsonl and download the exported GGUF + Modelfile + before_after_val_report.*

# 4. Import the fine-tuned model into local Ollama alongside qwen3.5:latest
cd maintidoc_qwen_gguf
ollama create maintidoc-qwen-ft -f Modelfile

# 5. Benchmark base vs. fine-tuned on held-out ME5 + SAN held-out + photo split (auto-unloads prior model in 8 GB VRAM)
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset all --out-prefix eval/reports/me5_base
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset san --tier full --subset heldout --out-prefix eval/reports/san_base_heldout
$env:OLLAMA_MODEL = "maintidoc-qwen-ft"
$env:MAINTIDOC_VISION_MODEL = "qwen3.5:latest"
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset all --out-prefix eval/reports/me5_ft
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset san --tier full --subset heldout --out-prefix eval/reports/san_ft_heldout
.\.venv\Scripts\python.exe scripts/evaluate.py --dataset eval/dataset_me5.json --tier full --subset photo --out-prefix eval/reports/me5_ft_photo
.\.venv\Scripts\python.exe scripts/compare_models.py eval/reports/me5_base.json eval/reports/me5_ft.json
```

> **Note:** Local Qdrant (`data/qdrant`) is single-process. Stop Streamlit before running CLI scripts against `data/`, or set `QDRANT_URL` to a Qdrant server.

## Environment Variables (Optional)

| Variable | Default | Purpose |
|---|---|---|
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local Ollama endpoint |
| `OLLAMA_MODEL` | `qwen3.5:latest` | VLM/LLM model name |
| `MAINTIDOC_VISION_MODEL` | *(empty = `OLLAMA_MODEL`)* | Optional VLM fallback for photo/figure calls when `OLLAMA_MODEL` is text-only |
| `MAINTIDOC_NUM_CTX` | `8192` | Ollama context window |
| `MAINTIDOC_KEEP_ALIVE` | `15m` | Model keep-alive duration |
| `MAINTIDOC_EMBED_DEVICE` | `cpu` | Device for BGE-M3 and CLIP |
| `MAINTIDOC_DESCRIBE_FIGURES` | `1` | Set `0` to skip VLM figure descriptions |
| `MAINTIDOC_LOCAL_DB` | `data/maintenance.sqlite3` | SQLite file for local adapter / GLPI HITL state |
| `QDRANT_URL` | *(empty = local disk)* | Optional Qdrant server URL |
| `MAINTIDOC_API_URL` | *(empty = in-process)* | FastAPI URL for thin Streamlit & bot clients |
| `MAINTIDOC_TICKETING_BACKEND` | `local` | Ticketing adapter: `local` or `glpi` |
| `GLPI_URL` / `GLPI_APP_TOKEN` / `GLPI_USER_TOKEN` | *(see `.env.example`)* | GLPI 10 REST API connection credentials |
| `MAINTIDOC_LOG_FORMAT` | `text` | `json` for structured JSON logs |
| `TELEGRAM_BOT_TOKEN` / `DISCORD_BOT_TOKEN` / `WHATSAPP_*` | *(see `.env.example`)* | Multi-channel chat bot configuration |

## Roadmap Status

All 7 milestones (**M1–M7**) are implemented and verified (`34/34` automated tests + live browser/API verification). See `HANDOFF_PROGRESS.md` and `eval/reports/` for detailed benchmark numbers and architecture notes.
