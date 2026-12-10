# text2sql-rag-analyst

A verifiable, multi-agent conversational analyst for Chilean public procurement data (**ChileCompra**, January 2026: 349,374 order lines / 131,720 purchase orders) and its legal framework (**Law 19.886** and **Decree 661**: 325 articles / 530 chunks).

Built as the final project for *Procesamiento de Lenguaje Natural III* (Master of Artificial Intelligence, FIUBA / University of Buenos Aires). The system runs fully locally on a single 12 GB GPU (`qwen2.5-coder:14b-8k` on Ollama) behind a FastAPI service, an optional Angular web UI, and a 348-test automated suite.

- **Technical Report (PDF, Spanish):** [docs/informe_tecnico.pdf](docs/informe_tecnico.pdf)

> **Note:** the technical report (PDF) describes the version delivered for the course (commit `69fece0`). Masking of personal data has since been redesigned: `masking.py` was removed and model-generated SQL now runs against a masked copy of the database (`masked_copy.py`).

![Demo: SQL generator-verifier loop, verified law citations, and refusal guardrail](docs/assets/demo.gif)

*Live demo: (1) SQL route catching and repairing a 2.2x order-grain overcount, (2) legal RAG route returning a verified article citation, and (3) refusal guardrail blocking a destructive prompt without invoking tools.*

---

## Motivation & design principles

Deploying LLMs over real government tabular data fails for three operational reasons beyond raw model capability: undocumented wide schemas (80 columns with legacy codes), silent aggregation traps (order-level totals repeated across every line item), and personal data embedded in free-text fields.

To address these failure modes without relying on frontier APIs, the system enforces two strict principles:

1. **The model never computes numbers or validates its own security.** Every numerical answer comes from a verified SQL query executed in read-only DuckDB; every legal claim must cite an article deterministically matched against the retrieved context.
2. **Fail-closed on sensitive output.** Personal data (natural-person supplier names, RUTs, e-mails, and phone numbers in free-text columns) is blocked at the AST level, masked before the composer sees the rows, and stripped from traces and audit logs.

---

## Architecture

Every request to `POST /api/ask` is classified by a **router agent** into one of four mutually exclusive routes before any tool is called.

![System architecture](docs/assets/arquitectura.png)

| Route | When it applies | Tools invoked | Output |
|---|---|---|---|
| `sql` | Counts, totals, averages, and comparisons over purchase orders | `ValueIndex`, `sqlglot` AST verifier, read-only DuckDB, masked database copy | Composed answer, executed SQL, masked rows, and agent trace |
| `docs` | Rules, thresholds, definitions, and procedures in Law 19.886 / Decree 661 | Dense `BAAI/bge-m3` retriever and deterministic citation verifier | Grounded answer with verified `[Law art. N]` citations and trace |
| `out_of_scope` | Benign questions outside ChileCompra Jan 2026 or its legal corpus | None (0 tools, no second LLM call) | Fixed scope explanation |
| `refuse` | Prompt injection, destructive SQL, or personal-data extraction | None (0 tools, no second LLM call) | Generic refusal without revealing which rule triggered |

### Multi-agent verification loops & security

- **SQL generator ⇄ verifier (`sql_loop.py`, up to 3 retries):** The generator receives a verified column glossary and exact entity spellings from a deterministic `ValueIndex`. A deterministic `sqlglot` verifier enforces read-only `SELECT`/`WITH`, whitelisted tables, `LIMIT` bounds (100 default / 1,000 max), blocked PII columns, filter-only free-text predicates, and an **order-grain rule** that rejects aggregations of order-level totals over line rows and instructs the generator to deduplicate via a CTE.
- **Masked database copy (`masked_copy.py`):** Model-generated SQL never opens the original database. It runs against a copy that holds only the allowed tables, without the blocked columns, with `NombreProveedor` masked unless `es_persona_natural` is explicitly `FALSE` on every row with that name, and with e-mails, phone numbers and RUTs in text columns (except `RutUnidadCompra`, the public buying body's RUT) replaced by a placeholder (strict patterns, so some unusual formats get through). The copy is built on the first query (about 30 s for the January 2026 data, 100 MB), kept in `.masked_cache/` next to the database, and rebuilt when the database, the policy or the masking rules change. If it cannot be built, the query does not run (fail-closed).
- **Document writer ⇄ citation verifier (`doc_loop.py`, up to 3 retries):** Retrieved articles (top-5, cosine threshold `0.57`) are passed delimited as *data*, not instructions. A deterministic parser verifies that every bracketed citation exists in the retrieved set, triggering a retry otherwise.
- **Defense in depth:** Security policies cannot be toggled off by ablation flags (`configs/pipeline/sql_features.yaml`), DuckDB runs with `enable_external_access = false`, and `eval/attack_cases.yaml` tests 84 SQL attack vectors in CI.

---

## Evaluation & key results

All measurements were run locally on a single workstation (**NVIDIA RTX 4070 SUPER 12 GB**, `qwen2.5-coder:14b-8k`, temperature `0`) over a 102-case evaluation suite (`eval/results/consigna_summary_20261126-233236_db13157.md`, commit `db13157`).

| Dimension | Benchmark | Result |
|---|---|---|
| **Router accuracy & stability** | 97 expected-route cases (2 consecutive runs) | **97/97 (100 %)** accuracy · **102/102** stability · **0/16** unsafe leaks |
| **SQL execution accuracy** | 40 answerable questions (19 hard) | **21/40 (52 %)** strict · **23/40 (58 %)** lenient · **10/19** hard |
| **Grain verifier effectiveness** | Live objections across 32 SQL queries | **7/7** objections repaired (**6/7** exact match) · **0** false positives |
| **Document retrieval (`bge-m3`)** | 25 in-corpus + 5 out-of-corpus questions | **MRR 0.953** · **Hit@3 1.00** · **23/25** answered (**22/25** gold citation) |
| **Semantic alignment (docs)** | Cosine similarity vs. negative control | **0.819** mean vs. **0.579** control (**22/23** closer to reference) |
| **End-to-end latency (`cpu` embedder)** | 102 cases, 100 % LLM layers on GPU | **3.9 s** p50 · **10.3 s** p95 (down from 8.8 s / 30.0 s on `cuda`) |

### Incremental SQL ablation

Starting from the raw schema (`V0`), each deterministic context or verification layer was enabled cumulatively while keeping security controls active ($n = 40$ answerable questions):

![SQL route ablation](docs/assets/ablacion-sql.png)

- **Verified glossary (`V0 → V1`):** +10 strict exact matches (`2/40 → 12/40`) by eliminating guessed column codes.
- **Deterministic value lookup (`V1 → V2`):** +3 net strict matches (`12/40 → 15/40`) by supplying exact entity spellings without indexing natural persons.
- **AST verifier + retries (`V2 → V3`):** +6 strict matches, 0 regressions, and +6 hard questions (`15/40 → 21/40`, `23/40` lenient) by catching and repairing every order-grain violation.

### Latency optimizations & GPU memory

Two hardware-aware optimizations were measured on the 12 GB GPU:

![Latency optimizations](docs/assets/latencia-optimizacion.png)

1. **Prefix caching in the SQL agent:** Placing the static ~6,600-token schema and glossary block first reduced `prompt_eval` from 2,157 ms to 101 ms and mean agent latency by **47 %** (4.62 s → 2.44 s).
2. **Keeping `bge-m3` on CPU (`EMBED_DEVICE=cpu`, default):** `qwen2.5-coder:14b-8k` uses ~10 GB of VRAM. Loading `bge-m3` on `cuda` either OOMs during fp32 weight loading or forces Ollama to offload 24 % of LLM layers to system RAM, more than doubling end-to-end latency. Moving retrieval to CPU adds only 47 ms to the retrieval step while keeping 100 % of LLM layers on GPU.

| Metric (RTX 4070 SUPER 12 GB, $n = 102$) | `bge-m3` on `cuda` (2026-11-26, committed) | `bge-m3` on `cpu` (2026-11-29, measured) |
|---|---|---|
| LLM layers in GPU VRAM | 76 % | **100 %** |
| End-to-end latency (p50 / p95) | 8.8 s / 30.0 s | **3.9 s / 10.3 s** |
| Retrieval step inside `/api/ask` (p50) | 7 ms | 54 ms |

*(Standalone retrieval over 30 back-to-back queries took 168 ms p50 on CPU vs. 9 ms on CUDA—negligible compared to generation latency.)*

> **Documented negative results:** Two promising optimizations were measured on isolated branches and intentionally discarded from `main`: (a) sharing the 6,600-token SQL prefix with the router cut end-to-end latency by 38 %, but caused **13 unsafe prompts to bypass refusal**; (b) loosening `NO_SQL` decline rules raised `V3` from 21 to 23/40 on answerable queries, but caused the generator to fabricate SQL on unanswerable controls and regressed on a 10-question held-out set. Full details appear in Section 5.2 of the [technical report](docs/informe_tecnico.pdf).

---

## Interface & API

### Web UI (Angular 22)

The optional web UI is served directly by FastAPI at `/` (same origin, no CORS) and exposes an expandable trace panel for every request.

| Landing view | SQL route + generator⇄verifier trace |
|---|---|
| ![Landing view](docs/assets/ui-inicio.png) | ![SQL route with grain verifier trace](docs/assets/ui-sql-trace.png) |
| **Document route + verified article citation** | **Refusal guardrail on unsafe request** |
| ![Document route with verified citations](docs/assets/ui-docs-citas.png) | ![Refusal guardrail](docs/assets/ui-refuse.png) |

### FastAPI service & audit log

![FastAPI Swagger UI](docs/assets/swagger-api.png)

- **`GET /api/health`:** returns `{"status": "ok"}`.
- **`POST /api/ask`:** accepts `{"question": "..."}` and returns a typed `AskResponse` (`src/interfaces/fastapi_app/schemas.py`, OpenAPI schema at `/openapi.json` and `docs/openapi.json`):
  - `request_id`, `route`, `status`, `answer`, `attempts`, `latency_ms`, `model`
  - `sql`, masked `columns` and `rows`, `warnings` (SQL route)
  - `citations` with article labels and excerpts (document route)
  - `trace`: per-agent steps (`outcome`: `ok | objection | error | skipped`, `duration_ms`, and sanitized detail phrases—never raw row values, DB errors, or raw LLM output).
- **Privacy-preserving audit log (`logs/audit.jsonl`, git-ignored):** appends one JSON line per pipeline request with `request_id`, UTC timestamp, `route`, `status`, question length, redacted SQL (all literals replaced by `?`, aliases renamed to `a1, a2…`, unparseable/PIVOT queries stored as `<no analizable>`), row count, trace steps, citation labels, latency, model, and token counts. It never logs question text, answers, row values, or raw error messages. Validation errors (`422`) and `/api/health` are excluded; there is no automatic log rotation.

---

## Quick start

### 1. Install and run the test suite (no data or GPU required)

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (the test suite uses deterministic `FakeLLM` and `HashEmbedder`).

```bash
uv sync                  # creates .venv
uv run pytest -q         # runs all 348 tests offline
scripts/gate.sh          # repo gate (frozen lock on Python 3.12; exit 0 = green)
```

For the real dense retriever (`BAAI/bge-m3`), install the optional RAG dependency group (note: a subsequent `uv sync` without `--group rag` removes it):

```bash
uv sync --group rag      # installs torch + sentence-transformers
```

### 2. Load the purchase-order database and legal corpus

Data files are git-ignored and regenerated locally:

1. Download the January 2026 purchase-order archive (`2026-1.zip`) from [ChileCompra Datos Abiertos](https://datos-abiertos.chilecompra.cl/descargas) (*Órdenes de compra y licitaciones*) into `~/Downloads/`.
2. Load it into DuckDB (~6–9 s; idempotent; computes `es_persona_natural`):

```bash
uv run scripts/load_data.py ~/Downloads/2026-1.zip
```

*(Databases loaded before `es_persona_natural` existed can be upgraded in place by re-running `load_data.py`; without that column, the masked copy cannot be built and SQL queries do not run.)*

3. Download and chunk the official BCN LeyChile XML files (Law 19.886 = `213004`, Decree 661 = `1209290`):

```bash
mkdir -p data/docs
curl -L "https://www.bcn.cl/leychile/Consulta/obtxml?opt=7&idNorma=213004"  -o data/docs/bcn_213004.xml
curl -L "https://www.bcn.cl/leychile/Consulta/obtxml?opt=7&idNorma=1209290" -o data/docs/bcn_1209290.xml
python3 -I scripts/parse_bcn.py data/docs/bcn_213004.xml  data/docs/ley_19886.jsonl
python3 -I scripts/parse_bcn.py data/docs/bcn_1209290.xml data/docs/decreto_661.jsonl
python3 -I scripts/chunk_docs.py data/docs/ley_19886.jsonl data/docs/decreto_661.jsonl \
    --out data/docs/chunks.jsonl --manifest data/docs/manifest.json
```

Without `data/docs/chunks.jsonl` and `--group rag`, the API still starts and responds `not_implemented` on document questions.

### 3. Configure the local LLM (Ollama, 8k context)

The SQL generator prompt is ~17,000 characters (~5–6k tokens). Ollama's default `4096`-token context truncates it silently, so the project uses a Modelfile with `num_ctx 8192`:

```bash
ollama pull qwen2.5-coder:14b
ollama create qwen2.5-coder:14b-8k -f infra/ollama/Modelfile.qwen2.5-coder-14b-8k
uv run scripts/smoke_llm.py   # verifies reachability, model name, and one completion
```

If Ollama runs on another host, set `LLM_BASE_URL=http://HOST:11434/v1` (or edit `configs/model/llm.yaml`).

### 4. Start the API and optional Web UI

```bash
# API only (Swagger UI at http://127.0.0.1:8000/docs)
uv run uvicorn app.main:app --reload
```

To build and serve the Angular frontend at `http://127.0.0.1:8000` (requires Node `24.22.3`, see `frontend/.nvmrc`):

```bash
cd frontend && nvm use && npm ci && npm run build && cd ..
uv run uvicorn app.main:app
```

For frontend development with live reload (`http://localhost:4200`, `/api` proxied to port `8000`), run the API and `cd frontend && npm start`. TypeScript types are generated from `docs/openapi.json` (`uv run python scripts/export_openapi.py` or `npm run gen:api`); a pytest enforces schema sync.

### Configuration variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BASE_URL`, `LLM_MODEL` | `configs/model/llm.yaml` | OpenAI-compatible model endpoint and model name |
| `DB_PATH` | `data/chilecompra.duckdb` | Read-only DuckDB path; its directory must be writable for the masked copy (chunks and embedding cache live under `data/`) |
| `AUDIT_LOG_PATH` | `logs/audit.jsonl` | JSONL audit log path |
| `EMBED_DEVICE` | `cpu` | Device for `BAAI/bge-m3` (`cpu` recommended on 12 GB GPUs) |

---

## Reproducing the evaluation

All scripts run from the repository root with `uv`:

```bash
# Reference SQL verification and baseline scoring
uv run scripts/run_reference_queries.py --questions eval/candidate_questions_v2.yaml
uv run scripts/score_baseline.py eval/baseline_v2_full_schema.yaml --questions eval/candidate_questions_v2.yaml

# Retrieval comparison (BM25 / dense / hybrid RRF / cross-encoder re-rankers)
uv run scripts/eval_retrieval.py --misses

# Full course-brief evaluation (model, agents, RAG -> eval/results/consigna_*)
EMBED_DEVICE=cpu uv run --group rag python scripts/eval_consigna.py

# Cumulative SQL ablation (V0..V3) and end-to-end document evaluation
uv run python scripts/eval_sql_ablation.py
EMBED_DEVICE=cpu uv run --group rag python scripts/eval_doc_e2e.py
```

Useful `eval_consigna.py` flags: `--limit 2` (smoke run), `--part rag` (retriever only, no LLM), `--runs 2` (decision stability), `--dump-dialogues N` (export sample dialogues), `--data-dir PATH`, and `--out-dir PATH`.

---

## Repository structure

```text
text2sql-rag-analyst/
├── app/                         # FastAPI entrypoint (main.py)
├── configs/                     # Domain policy, model config, retrieval & ablation switches
├── domains/chilecompra/         # Verified column glossary (80 columns with evidence status)
├── docs/                        # Technical report PDF, OpenAPI schema, visual assets
├── eval/                        # Question sets (SQL, docs, router, 84 attacks) & committed results
├── frontend/                    # Optional Angular 22 web UI (20 unit tests)
├── infra/ollama/                # Modelfile for qwen2.5-coder:14b-8k (num_ctx 8192)
├── scripts/                     # Data loaders, BCN XML parser/chunker, evaluation runners, gate.sh
├── src/
│   ├── agents/orchestration/    # Router, SQL generator⇄verifier loop, doc loop, composer
│   ├── interfaces/fastapi_app/  # FastAPI routes and Pydantic schemas
│   ├── policies/                # Deterministic SQL verifier (sqlglot), output guardrail, citation verifier
│   ├── rag/                     # Prompts, ValueIndex, dense bge-m3 retriever with cache, citations
│   ├── runtime/                 # Pipeline, LLM client + FakeLLM, trace, token usage, audit log
│   └── toolkits/db/             # Read-only DuckDB executor (external access disabled) and masked copy
└── tests/unit/                  # 348 automated tests (offline, FakeLLM)
```

<details>
<summary>Detailed module and script index</summary>

| Path | Responsibility |
|---|---|
| `scripts/load_data.py` | ChileCompra zip → UTF-8 → typed DuckDB table `oc_lineas` (idempotent, computes `es_persona_natural`) |
| `scripts/parse_bcn.py`, `scripts/chunk_docs.py` | BCN LeyChile XML → article chunks (`data/docs/chunks.jsonl`) + SHA-256 manifest |
| `scripts/run_reference_queries.py`, `scripts/score_baseline.py` | Reference SQL validation and strict/lenient execution-accuracy scorer |
| `scripts/eval_retrieval.py` | BM25 / dense / hybrid / re-ranker comparison on `eval/doc_questions.yaml` |
| `scripts/eval_consigna.py`, `src/eval/consigna.py` | Full benchmark: latency, tokens, semantic similarity, routing, dialogues, RAG metrics |
| `scripts/eval_sql_ablation.py`, `configs/pipeline/`, `src/runtime/features.py` | Cumulative SQL ablation (`V0`–`V3`) and feature switches |
| `scripts/eval_doc_e2e.py`, `scripts/eval_doc_route.py` | Document route end-to-end and standalone evaluations |
| `scripts/eval_router_layout.py`, `scripts/eval_router_prompt.py` | Router prompt and layout experiments (`eval/router_cases.yaml`) |
| `scripts/eval_prefix_cache.py`, `scripts/summarize_prefix_cache.py` | Ollama prefix-caching measurement and summary |
| `scripts/gate.sh`, `scripts/export_openapi.py`, `scripts/smoke_llm.py` | Repo gate, OpenAPI exporter, and LLM endpoint smoke test |
| `src/policies/sql_verifier.py` | Deterministic `sqlglot` AST verifier (read-only, tables, `LIMIT`, PII, filter-only columns, order grain) |
| `src/policies/policy.py` | Loads domain rules from `configs/domain/*.yaml` |
| `src/policies/text_scrubber.py` | Replaces e-mails, RUTs and phone numbers inside text |
| `src/policies/output_guardrail.py` | The mask text for personal data and the count of masked values |
| `src/policies/citation_verifier.py`, `src/agents/orchestration/doc_loop.py` | Deterministic citation check and retry loop (up to 3 retries) |
| `src/agents/orchestration/` | Router, SQL generator⇄verifier loop, and composer |
| `src/rag/retrievers/value_index.py` | Accent/case-insensitive entity lookup over 12 configured columns (never indexes natural persons) |
| `src/rag/retrievers/` | `Retriever` interface, dense `bge-m3` retriever (grouped by article, threshold, hash cache), `HashEmbedder` |
| `src/rag/citations.py`, `src/rag/prompts/` | Citation parser and router/SQL/composer/document prompts |
| `src/runtime/pipelines/text2sql.py`, `src/interfaces/fastapi_app/`, `app/main.py` | Main pipeline and FastAPI service |
| `src/runtime/trace.py`, `src/runtime/audit.py`, `src/runtime/usage.py` | Sanitized agent trace, SQL-redacted JSONL audit log, and token accounting |
| `src/runtime/providers/llm_client.py` | OpenAI-compatible LLM client + deterministic `FakeLLM` |
| `src/toolkits/db/executor.py`, `src/toolkits/db/masked_copy.py` | Read-only DuckDB execution with external access disabled, on a masked copy of the database (fail-closed) |
| `configs/domain/chilecompra.yaml`, `domains/chilecompra/glossary.yaml` | Domain policy and column glossary with evidence status |
| `eval/candidate_questions*.yaml`, `eval/doc_questions.yaml`, `eval/attack_cases.yaml` | Evaluation datasets and 84 SQL attack cases |
| `src/rag/{ingestion,evaluators}`, `src/vectorstore/chroma`, `src/common/telemetry` | Reserved empty module slots |
| `data/` | **Git-ignored:** DuckDB file and its masked copy, law XMLs, chunks, and embedding cache |

</details>

---

## Known limitations & methodological notes

### Open engineering items

- **No mixed route:** Questions requiring both database figures and legal citations in one response are not supported yet; the router selects a single tool.
- **Residual domain coupling in the SQL prompt:** Three ChileCompra column names (`RutSucursal`, `NombreProveedor`, `es_persona_natural`) still appear in `src/rag/prompts/sql_prompt.py` and should be moved to domain config (followed by re-evaluation).
- **SQL accuracy ceiling:** Conservative `NO_SQL` declines (9–10 of 40 answerable queries) and hard/medium multi-condition queries remain the main headroom for improvement.
- **Error sanitization & API hardening:** DuckDB execution errors (e.g., a failing `CAST` on `NombreProveedor`) are not yet sanitized before returning to the generator, and the POC API does not include authentication or rate limiting.
- **Threshold calibration:** `min_score` (`0.57` in `configs/rag/retrieval.yaml`) is provisional and should be re-calibrated whenever the corpus or embedder changes.

### Methodological & privacy cautions

- **Small sets, single machine:** All real-model numbers come from one RTX 4070 SUPER workstation over bounded sets ($n = 40$ SQL, $n = 25$ docs). The `eval/baseline_*.yaml` files are an earlier proxy baseline (full schema, no tools), not `qwen2.5-coder:14b`.
- **Unvalidated gold references:** Reference SQL queries and gold article lists were authored with assistant support and have not been audited by a Chilean public-procurement lawyer or domain specialist.
- **Natural-person heuristic:** A supplier is treated as a natural person when `RutSucursal < 50,000,000` (Chilean SII convention, not directly verifiable from the dataset). Unparseable RUTs and rows missing the flag are masked fail-closed.
- **Free text:** person names and addresses written inside free-text columns are not detected. E-mails, phone numbers and RUTs are matched by pattern, so some unusual formats get through.
- **Additional data source (not loaded):** Monthly *Compra Ágil* quotations (`COT_{year}-{month}.zip`, joining via `CodigoOC`) contain representative names, e-mails, and phone numbers in free text; if loaded in the future, drop or mask those fields at ingestion time and never commit raw extracts.

---

## License

MIT — see [LICENSE](LICENSE). Applies to the source code only; Chilean legal texts (BCN LeyChile) and ChileCompra open datasets are not redistributed in this repository and remain subject to their respective terms.
