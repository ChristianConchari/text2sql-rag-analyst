# text2sql-rag-analyst

Final project for *Procesamiento de Lenguaje Natural III* (Master of AI, FIUBA / UBA). A conversational analyst over Chilean public procurement data with two tools behind a router: SQL written by one agent and verified by a second, and retrieval over the procurement law and its regulation (answers cite the article).

- **Technical report (PDF):** [docs/informe_tecnico.pdf](docs/informe_tecnico.pdf)
- **Interactive architecture diagram:** [docs/arquitectura.html](docs/arquitectura.html)

![Demo: SQL generator-verifier loop, verified law citations, and refusal guardrail](docs/assets/demo.gif)

**Status:** preproduction, course handoff. The router, the SQL route (generator⇄verifier loop, output guardrail, composer), the document route (dense retrieval with bge-m3, answers with verified article citations), the FastAPI service with its audit log and the web UI are built; the tests run them against a fake LLM. Both routes have been measured with the real model (`qwen2.5-coder:14b` on Ollama, 8k context). Last committed full run (`eval/results/consigna_summary_20261126-233236_db13157.md`): router 97/97 on the cases with an expected route; SQL execution accuracy 21/40 strict, 23/40 lenient; 23/25 in-corpus document questions answered with citations, 22/25 citing a gold article; the 5 out-of-corpus questions took the expected route (4 `out_of_scope`, 1 `sql`). A value lookup gives the generator the real spelling of the entities a question names, and the verifier rejects aggregates of order-level amounts over lines. There is no mixed route yet (figures + legal text in one question): the router sends each question to one tool. Harmless questions outside the domain (other laws, other countries, general knowledge) take the `out_of_scope` route and get a fixed scope message without any tool; only unsafe requests are refused.

## Architecture

![System architecture](docs/assets/arquitectura.png)

## Evaluation & performance

Incremental ablation on the SQL route ($n = 40$ answerable questions, `qwen2.5-coder:14b-8k`):

![SQL route ablation](docs/assets/ablacion-sql.png)

Latency optimizations measured on an RTX 4070 SUPER (12 GB) — prefix caching on the SQL agent and moving `bge-m3` to CPU so 100 % of the LLM layers stay in VRAM:

![Latency optimizations](docs/assets/latencia-optimizacion.png)

## Quick start (fresh clone)

```bash
uv sync                                          # Python >= 3.11; creates .venv
uv run pytest -q                                 # the whole suite; needs no data and no model (it uses FakeLLM)
scripts/gate.sh                                  # repo gate (exit 0 = green): the same suite with the frozen lock, on Python 3.12
uv sync --group rag                              # optional: torch + sentence-transformers for the real retriever
                                                 # (several GB on Linux: the locked torch wheel includes CUDA)
```

Requirements: [uv](https://docs.astral.sh/uv/); for real answers, Ollama and the data (below); for the web UI,
Node 24.22.3. A later `uv sync` without `--group rag` removes the retriever packages again.

### GPU memory

Keep the embedder on the CPU (`EMBED_DEVICE=cpu`, the API's default) when Ollama has `qwen2.5-coder:14b-8k` loaded
on a 12 GB GPU. The model takes about 10 GB, and loading bge-m3 on `cuda` then fails with out of memory: the weights
are loaded in fp32 before the conversion to fp16. If bge-m3 takes the GPU first, Ollama moves part of the model to
the CPU and every model call gets slower. `EMBED_DEVICE=cuda` is only worth it on a GPU with room for both.

Measured on an RTX 4070 SUPER, full 102-case set, one machine:

| | bge-m3 on `cuda` (committed run of 2026-11-26) | bge-m3 on `cpu` (run of 2026-11-29, not committed) |
|---|---|---|
| model layers on the GPU | 76 % | 100 % |
| end-to-end latency, p50 / p95 | 8.8 s / 30.0 s | 3.9 s / 10.3 s |
| retrieval step inside a question, p50 | 7 ms | 54 ms |

Retrieval measured on its own (30 questions back to back, model unloaded) took 168 ms p50 on the CPU against 9 ms
on `cuda`; either way it is small next to the model calls.

## Run the system

```bash
# Data (git-ignored, regenerate it): download the zip as in "Reproduce" step 1, then
uv run scripts/load_data.py ~/Downloads/2026-1.zip   # also computes the derived column es_persona_natural
# The document route also needs data/docs/chunks.jsonl ("Reproduce" step 3) and `uv sync --group rag`;
# without them the API starts and document questions answer "not_implemented".

# LLM: Ollama with the project model (any machine; no cost)
#   install Ollama from https://ollama.com, then:
ollama pull qwen2.5-coder:14b                    # ~9 GB, 4-bit; fits a 12 GB GPU
ollama create qwen2.5-coder:14b-8k -f infra/ollama/Modelfile.qwen2.5-coder-14b-8k   # same weights, num_ctx 8192
#   The default model (configs/model/llm.yaml) is qwen2.5-coder:14b-8k: the SQL prompt is ~17k characters
#   (~5-6k tokens) and Ollama's default 4096-token context truncates it silently (the model then answers as if it
#   had no instructions). LLM_MODEL still overrides the config.
#   if Ollama runs on another host/tunnel: export LLM_BASE_URL=http://HOST:11434/v1   (or edit configs/model/llm.yaml)
uv run scripts/smoke_llm.py                      # reachability + model served + one tiny completion

# API
uv run uvicorn app.main:app --reload             # http://127.0.0.1:8000, POST /api/ask {"question": "..."}
```

| Variable | Default | What |
|---|---|---|
| `LLM_BASE_URL`, `LLM_MODEL` | `configs/model/llm.yaml` | model endpoint and name |
| `DB_PATH` | `data/chilecompra.duckdb` | database (law chunks and embedding cache stay under `data/`, see `configs/rag/retrieval.yaml`) |
| `AUDIT_LOG_PATH` | `logs/audit.jsonl` | audit log file |
| `EMBED_DEVICE` | `cpu` | device of the bge-m3 embedder |

`POST /api/ask` returns an `AskResponse` (schema at `/openapi.json`, models in
`src/interfaces/fastapi_app/schemas.py`): `route`, `status`, `answer`, `sql`, masked `columns`/`rows`, `warnings`,
`attempts`, `citations`, `latency_ms`, `model`, a `request_id` and a `trace`: one step per agent (router, each
generator attempt, each verifier verdict, executor, output guardrail, composer; or retriever, writer and citation
verifier on the docs route) with an outcome (`ok | objection | error | skipped`) and a duration. A step's text is
written by the app (counts, violation codes, fixed phrases): it never contains row values, database error text or
model output (`src/runtime/trace.py`). `GET /api/health` returns `{"status": "ok"}`.

**Audit log.** `app.main` appends one JSON line per question that reaches the pipeline to `logs/audit.jsonl`
(git-ignored; `AUDIT_LOG_PATH` changes the path): request id, UTC time, route, status, question length, SQL with
every literal replaced by `?` and its aliases renamed (a PIVOT/UNPIVOT query is stored as `<no analizable>`), row count, attempts, each agent's and guardrail's step from
the trace, citation labels, latency, model and token counts (null if the server did not report them). It does not
store the question, row values, answers, warnings or error messages; a request that raises is recorded with status
`exception` and the exception class name. Requests rejected by validation (422) and `/api/health` are not recorded.
If the line cannot be written, the error is logged and the request is still answered. There is no rotation.

### Web UI

```bash
cd frontend && nvm use && npm ci && npm run build && cd ..   # Node 24.22.3 (frontend/.nvmrc)
uv run uvicorn app.main:app                                  # then open http://127.0.0.1:8000
```

FastAPI serves the build at `/` when `frontend/dist/frontend/browser` exists; the API stays under `/api` on the
same origin (no CORS). For development, run the API and `cd frontend && npm start` (http://localhost:4200, `/api`
proxied to port 8000). The frontend types come from `docs/openapi.json` (`uv run python scripts/export_openapi.py`,
or `npm run gen:api` in `frontend/`); a pytest fails if that file is out of date. See `frontend/README.md`.

| Landing view | SQL route + generator⇄verifier trace |
|---|---|
| ![Landing view](docs/assets/ui-inicio.png) | ![SQL route with grain verifier trace](docs/assets/ui-sql-trace.png) |
| **Document route + verified article citation** | **Refusal guardrail on unsafe request** |
| ![Document route with verified citations](docs/assets/ui-docs-citas.png) | ![Refusal guardrail](docs/assets/ui-refuse.png) |

FastAPI Swagger UI (`GET /api/health` and live `POST /api/ask` response with agent trace):

![FastAPI Swagger UI](docs/assets/swagger-api.png)

A database loaded before `es_persona_natural` existed is upgraded in place by running `load_data.py` once more
(or by `ensure_derived_columns`). Without that column the output guardrail masks every `NombreProveedor`.

## Reproduce the data and the evaluation

All commands run from this folder with `uv`.

```bash
# 1. Data: download the monthly purchase-order zip from https://datos-abiertos.chilecompra.cl/descargas
#    (section "Órdenes de compra y licitaciones", bulk download) into ~/Downloads (January 2026), then:
uv run scripts/load_data.py ~/Downloads/2026-1.zip          # ~9 s, creates data/chilecompra.duckdb

# 2. Check the reference SQL and score a prediction file
uv run scripts/run_reference_queries.py --questions eval/candidate_questions_v2.yaml
uv run scripts/score_baseline.py eval/baseline_v2_full_schema.yaml --questions eval/candidate_questions_v2.yaml

# 3. Law corpus (BCN LeyChile XML; ids: Ley 19.886 = 213004, Decreto 661 = 1209290)
mkdir -p data/docs
curl -L "https://www.bcn.cl/leychile/Consulta/obtxml?opt=7&idNorma=213004"  -o data/docs/bcn_213004.xml
curl -L "https://www.bcn.cl/leychile/Consulta/obtxml?opt=7&idNorma=1209290" -o data/docs/bcn_1209290.xml
python3 -I scripts/parse_bcn.py data/docs/bcn_213004.xml  data/docs/ley_19886.jsonl
python3 -I scripts/parse_bcn.py data/docs/bcn_1209290.xml data/docs/decreto_661.jsonl
python3 -I scripts/chunk_docs.py data/docs/ley_19886.jsonl data/docs/decreto_661.jsonl --out data/docs/chunks.jsonl \
    --manifest data/docs/manifest.json                      # 530 chunks / 325 articles; hashes of the source files

# 4. Retrieval comparison on CPU (first run downloads several GB of models; embeddings are cached in data/cache/)
uv run scripts/eval_retrieval.py --misses

# 5. Evaluation with the real model (needs Ollama, the database, the chunks and `uv sync --group rag`)
EMBED_DEVICE=cpu uv run --group rag python scripts/eval_consigna.py   # model, agent and RAG metrics -> eval/results/consigna_*
#   --limit 2: short smoke run; --part rag: retriever only, no model; --data-dir PATH: data outside the repo;
#   --out-dir PATH: write elsewhere; --runs 2: decision stability; --dump-dialogues N: sample to grade by hand
uv run python scripts/eval_sql_ablation.py                            # SQL route, cumulative variants V0..V3
EMBED_DEVICE=cpu uv run --group rag python scripts/eval_doc_e2e.py    # document questions through the router
```

Other source: monthly Compra Ágil quotations at `https://transparenciachc.blob.core.windows.net/trnspchc/COT_{year}-{month}.zip` (month zero-padded; ~70 MB zipped, ~1.1 GB extracted per month; joins with the orders by `CodigoOC`). Not loaded by any script yet.

## Layout

| Path | What |
|---|---|
| `scripts/load_data.py` | ChileCompra purchase-order zip → UTF-8 → typed DuckDB table `oc_lineas` (idempotent) |
| `scripts/run_reference_queries.py` | runs every reference SQL of a question file against the DB |
| `scripts/score_baseline.py` | execution-accuracy scorer (strict and lenient) for predicted SQL |
| `scripts/parse_bcn.py`, `scripts/chunk_docs.py` | BCN LeyChile XML → one chunk per article (`data/docs/chunks.jsonl`) |
| `scripts/eval_retrieval.py` | BM25 / dense / hybrid / re-ranker comparison on the document questions |
| `scripts/eval_consigna.py`, `src/eval/consigna.py` | the course brief's metrics: response time, tokens, semantic similarity, agent decisions, dialogue, retries, latency, retrieval and context coverage |
| `eval/candidate_questions.yaml`, `eval/candidate_questions_v2.yaml` | 22 + 25 SQL questions with reference SQL, kind and known traps |
| `eval/baseline_full_schema.yaml`, `eval/baseline_v2_full_schema.yaml` | raw baseline predictions (full schema, proxy model) |
| `eval/doc_questions.yaml` | 25 in-corpus questions with gold articles (`gold`, `gold_extra`) + 5 out of corpus |
| `eval/router_cases.yaml`, `scripts/eval_router_layout.py`, `scripts/eval_router_prompt.py` | router cases and the router's layout and prompt comparisons |
| `scripts/eval_sql_ablation.py`, `configs/eval/`, `configs/pipeline/`, `src/runtime/features.py` | SQL ablation, its variants and the pipeline feature switches |
| `scripts/eval_doc_e2e.py` | document questions end to end through the router |
| `scripts/eval_prefix_cache.py`, `scripts/summarize_prefix_cache.py` | Ollama prefix-cache measurement and its summary |
| `src/eval/scoring.py`, `eval/results/` | execution-accuracy comparison; committed measurement results |
| `src/policies/sql_verifier.py` | deterministic verifier (sqlglot): one read-only SELECT, allowed tables, LIMIT 100/1000, no comments, personal-data columns; free-text columns with e-mails/phones are *filter-only* (allowed only in `WHERE`, in a whitelisted text predicate against string literals, so neither the result nor a DuckDB error message can echo their values) |
| `src/policies/policy.py` | `Policy` and `load_policy`: the domain rules the verifier enforces, read from `configs/domain/*.yaml` |
| `src/policies/masking.py` | finds the output columns to mask and appends the `es_persona_natural` flag to the query when safe |
| `src/policies/output_guardrail.py` | masks `NombreProveedor` unless the row has `es_persona_natural = FALSE` (fail-closed) |
| `src/agents/orchestration/` | router, generator⇄verifier loop (up to 3 retries), composer |
| `src/runtime/pipelines/text2sql.py`, `src/interfaces/fastapi_app/`, `app/main.py` | pipeline and API (`POST /api/ask`, `GET /api/health`) |
| `src/runtime/trace.py` | per-request agent trace and the helpers that keep personal data out of it |
| `src/runtime/audit.py`, `src/runtime/usage.py`, `logs/` | audit log (SQL redaction, token counts); the log file is git-ignored |
| `frontend/`, `docs/ui-design/`, `docs/openapi.json` | Angular web UI, its design reference, and the API schema its types are generated from |
| `src/toolkits/db/executor.py` | read-only DuckDB execution with external access disabled |
| `src/rag/prompts/sql_prompt.py` | router / generator / composer prompts and the schema context built from the glossary |
| `src/runtime/providers/llm_client.py` | LLM client behind `configs/model/llm.yaml` + deterministic `FakeLLM` |
| `infra/ollama/`, `scripts/smoke_llm.py` | Modelfile of the 8k model; endpoint smoke test |
| `scripts/gate.sh`, `scripts/export_openapi.py` | repo gate; writes `docs/openapi.json` |
| `configs/domain/chilecompra.yaml`, `domains/chilecompra/glossary.yaml` | domain policy (tables, limits, blocked columns) and column glossary with evidence status |
| `eval/attack_cases.yaml`, `tests/unit/` | attack cases for the verifier and the pytest suite |
| `docs/informe_tecnico.pdf` | technical report (architecture, ablation, security, latency, results) |
| `docs/assets/`, `docs/arquitectura.html` | README/report visual assets (demo GIF, screenshots, plots) and interactive architecture page |
| `src/rag/retrievers/value_index.py` | value lookup: distinct values of the columns in `value_lookup` (domain config), matched to the question's words without accents or case; generic words only break ties; natural persons' names are never indexed |
| `src/rag/retrievers/` | `Retriever` interface, dense bge-m3 retriever (grouped by article, similarity threshold), embedding cache keyed by text hash + model, `HashEmbedder` for tests |
| `src/rag/citations.py`, `src/rag/prompts/doc_prompt.py` | citation format `[Ley 19.886 art. 7]` and the answer prompt (fragments as DATA between delimiters) |
| `src/policies/citation_verifier.py`, `src/agents/orchestration/doc_loop.py` | deterministic citation check and the answer loop (up to 3 retries, then decline) |
| `configs/rag/retrieval.yaml`, `scripts/eval_doc_route.py` | retrieval settings (threshold) and the document-route evaluation |
| `src/rag/{ingestion,evaluators}`, `src/vectorstore/chroma`, `src/common/telemetry` | empty on purpose: reserved |
| `data/` | **git-ignored**: DuckDB file, converted CSVs, law XML/PDF, chunks, embedding cache |

## Pending

- Move the ChileCompra column names out of the SQL prompt (`RutSucursal`, `NombreProveedor`, `es_persona_natural` in `src/rag/prompts/sql_prompt.py`) into the domain config. Postponed because it changes what the model sees, so the SQL route must be measured again afterwards.
- Mixed route (figures from the database + the legal basis in one answer) does not exist; the router picks one tool.
- Re-calibrate `min_score` in `configs/rag/retrieval.yaml` when the model or corpus changes (provisional, small evaluation set).
- Improve SQL execution accuracy, mostly on the hard and medium questions (see `eval/results/`).
- Sanitize execution errors before they go back to the generator (a failing CAST on `NombreProveedor` could quote a natural person's name).

## Notes and cautions

- **Measurements are from one machine and small question sets.** The tests use `FakeLLM`. The files `eval/baseline_*.yaml` are an earlier baseline run with Claude subagents as a proxy (one prompt per batch, full schema, no tools), not the system's model.
- **Personal-data assumption:** a supplier is a natural person when the number of `RutSucursal` is < 50,000,000 (documented, not verifiable in the data). `NombreProveedor` is masked for those, for unparseable RUTs, and whenever the flag is missing from a result.
- **Personal data:** the quotation files contain contact names and, in a free-text field, e-mails and phone numbers of supplier representatives. Drop or mask them when loading, never copy them into a repo, and keep extracted copies out of `data/` once used.
- The reference SQL and the gold articles were written by the assistant and are **not validated** by a domain or legal expert.
- `data/`, `.env` and `.venv/` are git-ignored; nothing in `data/` is needed to run the tests.

## License

MIT, see `LICENSE`. It covers the code only: the law texts and the ChileCompra data are not redistributed here and keep their own terms.
