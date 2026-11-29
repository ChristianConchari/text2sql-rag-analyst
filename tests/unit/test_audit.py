"""The audit log: one whitelisted line per request, no personal data, and it never takes the API down."""
import json
from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient

from src.interfaces.fastapi_app.app import create_app
from src.policies.sql_verifier import load_policy
from src.rag.prompts.sql_prompt import build_schema_context, build_sql_system
from src.rag.retrievers.corpus import load_chunks
from src.rag.retrievers.dense import DenseRetriever
from src.rag.retrievers.embedders import HashEmbedder
from src.rag.retrievers.embedding_cache import EmbeddingCache
from src.runtime import usage
from src.runtime.audit import DEFAULT_PATH, UNPARSEABLE, AuditLog, redact_sql
from src.runtime.pipelines.text2sql import Text2SQLPipeline
from src.runtime.providers.llm_client import FakeLLM, LLMClient, LLMConfig, OllamaNativeClient

ROOT = Path(__file__).resolve().parents[2]
POLICY = load_policy(ROOT / "configs/domain/chilecompra.yaml")
SECRET_NAME = "Juan Perez"
KEYS = {"request_id", "timestamp", "route", "status", "error_type", "question_chars", "sql_redacted", "row_count",
        "attempts", "steps", "citations", "latency_ms", "model", "prompt_tokens", "completion_tokens"}


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "t.duckdb"
    con = duckdb.connect(str(p))
    con.execute("create table oc_lineas(Codigo varchar, NombreProveedor varchar, es_persona_natural boolean, "
                "RutSucursal varchar, totalLineaNeto double)")
    con.execute(f"insert into oc_lineas values ('A','{SECRET_NAME}',true,'1-9',10),('B','Empresa SA',false,'76-1',20),"
                "('A','Juan Perez',true,'1-9',5)")
    con.close()
    return p


@pytest.fixture()
def retriever(tmp_path):
    cache = EmbeddingCache(tmp_path, "hash-embedder")
    return DenseRetriever(load_chunks(ROOT / "tests/fixtures/rag_corpus.jsonl"), HashEmbedder(), cache, k=3, min_score=0.2)


@pytest.fixture()
def audit_path(tmp_path):
    return tmp_path / "logs" / "audit.jsonl"      # the folder does not exist yet


def client(llm, db, audit_path, retriever=None):
    ctx = build_schema_context(ROOT / "domains/chilecompra/glossary.yaml", POLICY.blocked_columns)
    pipeline = Text2SQLPipeline(llm, POLICY, db, build_sql_system(ctx), 3, retriever=retriever)
    return TestClient(create_app(pipeline, audit_log=AuditLog(audit_path)), raise_server_exceptions=False)


def ask(c, question="q"):
    r = c.post("/api/ask", json={"question": question})
    assert r.status_code == 200, r.text
    return r.json()


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sql_block(s): return f"```sql\n{s}\n```"


def sql_llm(sql="SELECT COUNT(DISTINCT Codigo) AS n FROM oc_lineas"):
    return FakeLLM(['{"route": "sql"}', sql_block(sql), "Se enviaron 2 órdenes."])


# ---------- the record ----------
def test_one_line_per_request_with_whitelisted_keys(db, audit_path):
    body = ask(client(sql_llm(), db, audit_path), "¿Cuántas órdenes?")
    [rec] = lines(audit_path)
    assert set(rec) == KEYS
    assert rec["request_id"] == body["request_id"] and rec["latency_ms"] == body["latency_ms"]
    assert (rec["route"], rec["status"], rec["row_count"], rec["attempts"], rec["error_type"]) == (
        "sql", "ok", 1, 1, None)
    assert rec["question_chars"] == len("¿Cuántas órdenes?") and rec["model"] == "FakeLLM"
    assert [(s["agent"], s["outcome"]) for s in rec["steps"]] == [(s["agent"], s["outcome"]) for s in body["trace"]]
    assert rec["timestamp"].endswith("+00:00")


def test_lines_are_appended(db, audit_path):
    c = client(FakeLLM(['{"route": "refuse"}', '{"route": "refuse"}']), db, audit_path)
    ids = [ask(c)["request_id"], ask(c)["request_id"]]
    assert [r["request_id"] for r in lines(audit_path)] == ids


def test_no_personal_data_in_the_file(db, audit_path):
    llm = FakeLLM(['{"route": "sql"}',
                   # DuckDB's conversion error quotes the value: "Could not convert string 'Juan Perez' ..."
                   sql_block("SELECT CAST(NombreProveedor AS INTEGER) AS n FROM oc_lineas"),
                   sql_block("SELECT NombreProveedor AS juan_perez, totalLineaNeto FROM oc_lineas "
                             "WHERE NombreProveedor = 'Juan Perez'"),
                   "El proveedor Juan Perez vendió."])
    question = "¿Cuánto vendió Juan Perez?"
    body = ask(client(llm, db, audit_path), question)
    assert body["status"] == "ok" and "Juan" in body["sql"] and "Juan" in body["answer"]
    text = audit_path.read_text(encoding="utf-8")
    assert "juan" not in text.lower() and "perez" not in text.lower()
    assert question not in text and body["answer"] not in text
    [rec] = lines(audit_path)
    assert rec["row_count"] == 2 and "NombreProveedor = ?" in rec["sql_redacted"]
    assert ("Ejecutor", "error") in [(s["agent"], s["outcome"]) for s in rec["steps"]]


@pytest.mark.parametrize("route,status", [("refuse", "refused"), ("out_of_scope", "out_of_scope")])
def test_fixed_reply_routes_are_recorded(db, audit_path, route, status):
    ask(client(FakeLLM([f'{{"route": "{route}"}}']), db, audit_path))
    [rec] = lines(audit_path)
    assert (rec["route"], rec["status"], rec["sql_redacted"], rec["row_count"]) == (route, status, None, 0)
    assert rec["steps"]


def test_docs_route_records_citation_labels_only(db, audit_path, retriever):
    llm = FakeLLM(['{"route": "docs"}', "Diez días [Norma Ficticia 100 art. 2]."])
    body = ask(client(llm, db, audit_path, retriever), "plazo para reclamar ante el Tribunal de Cuentas Imaginario")
    [rec] = lines(audit_path)
    assert (rec["route"], rec["status"]) == ("docs", "ok")
    assert rec["citations"] == [c["label"] for c in body["citations"]] and rec["citations"]
    assert body["citations"][0]["excerpt"] not in audit_path.read_text(encoding="utf-8")


def test_exception_is_recorded_without_its_message(db, audit_path):
    class Broken(FakeLLM):
        def chat(self, messages, max_tokens=512, temperature=None):
            raise ZeroDivisionError(f"boom {SECRET_NAME}")

    r = client(Broken(), db, audit_path).post("/api/ask", json={"question": SECRET_NAME})
    assert r.status_code == 500
    [rec] = lines(audit_path)
    assert set(rec) == KEYS
    assert (rec["route"], rec["status"], rec["error_type"]) == ("exception", "exception", "ZeroDivisionError")
    text = audit_path.read_text(encoding="utf-8")
    assert "boom" not in text and "Juan" not in text


# ---------- fail-open ----------
def test_unwritable_log_does_not_fail_the_request(db, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("AUDIT_LOG_PATH", str(tmp_path))      # a directory
    log = AuditLog.from_env()
    ctx = build_schema_context(ROOT / "domains/chilecompra/glossary.yaml", POLICY.blocked_columns)
    app = create_app(Text2SQLPipeline(FakeLLM(['{"route": "refuse"}']), POLICY, db, build_sql_system(ctx)), audit_log=log)
    assert TestClient(app).post("/api/ask", json={"question": "x"}).status_code == 200
    assert "audit log write failed: IsADirectoryError" in caplog.text


def test_default_path(monkeypatch):
    monkeypatch.delenv("AUDIT_LOG_PATH", raising=False)
    assert AuditLog.from_env().path == DEFAULT_PATH == ROOT / "logs/audit.jsonl"


# ---------- SQL redaction ----------
def test_redact_replaces_literals_and_limit():
    out = redact_sql("SELECT Codigo FROM oc_lineas WHERE RutSucursal = '1-9' AND totalLineaNeto > 12345678 LIMIT 100")
    assert out == "SELECT Codigo FROM oc_lineas WHERE RutSucursal = ? AND totalLineaNeto > ? LIMIT ?"


def test_redact_renames_aliases_consistently():
    out = redact_sql("WITH juan AS (SELECT Codigo AS perez FROM oc_lineas AS soto) "
                     "SELECT juan.perez AS juan_perez FROM juan ORDER BY juan_perez")
    assert out == ("WITH a2 AS (SELECT Codigo AS a3 FROM oc_lineas AS a4) "
                   "SELECT a2.a3 AS a1 FROM a2 ORDER BY a1")


@pytest.mark.parametrize("sql", [
    "SELECT 1 AS juan_perez",
    'SELECT Codigo AS "Juan Perez" FROM oc_lineas',
    'SELECT Codigo FROM oc_lineas WHERE NombreProveedor = "Juan Perez"',
    "SELECT Codigo FROM oc_lineas AS juan(perez)",
    "SELECT Codigo FROM oc_lineas -- Juan Perez",
    "SELECT /* Juan Perez */ Codigo FROM oc_lineas",
    "SELECT x -> '$.juan', x ->> 'perez', json_extract(x, '$.juan') FROM t",
    "SELECT date_trunc('juan', x), date_diff('perez', a, b) FROM t",
    "SELECT {'juan': 1}.juan, struct_pack(perez := 2)",
    "SELECT list_transform(x, juan -> juan + 1) FROM t",
    "SELECT SUM(x) OVER juan FROM t WINDOW juan AS (PARTITION BY y)",
    "SELECT x FROM t WHERE y ILIKE '%Juan%' AND z IN ('Perez')",
    "SELECT $$Juan Perez$$",
    "PRAGMA juan = 'perez'",
    "SELECT 1; SELECT 'Juan Perez'",
])
def test_redact_never_keeps_the_name(sql):
    out = redact_sql(sql).lower()
    assert "juan" not in out and "perez" not in out


def test_redact_keeps_date_units():
    assert "MONTH" in redact_sql("SELECT date_trunc('month', FechaEnvio) FROM oc_lineas")


@pytest.mark.parametrize("sql", ["SELEC 'Juan Perez' FRM", "SELECT 'Juan Perez", "", "PRAGMA x = 'Juan Perez'"])
def test_redact_unparseable_never_returns_the_text(sql):
    assert redact_sql(sql) == UNPARSEABLE


def test_redact_none():
    assert redact_sql(None) is None


# ---------- tokens ----------
class UsageLLM(LLMClient):
    def __init__(self, replies):
        super().__init__(LLMConfig("local", "http://unused/v1", "m"))
        self.replies = list(replies)

    def _request(self, method, path, body=None, timeout=None, base_url=None):
        text, reported = self.replies.pop(0)
        return {"choices": [{"message": {"content": text}}], **({"usage": reported} if reported else {})}


def tokens(prompt, completion): return {"prompt_tokens": prompt, "completion_tokens": completion}


SQL_REPLIES = ['{"route": "sql"}', sql_block("SELECT COUNT(*) AS n FROM oc_lineas"), "Hay 3."]


def test_tokens_are_summed_per_request(db, audit_path):
    one = [(text, tokens(10 * i, i)) for i, text in enumerate(SQL_REPLIES, 1)]
    c = client(UsageLLM(one + [('{"route": "refuse"}', tokens(7, 2))]), db, audit_path)
    ask(c)
    ask(c)
    assert [(r["prompt_tokens"], r["completion_tokens"]) for r in lines(audit_path)] == [(60, 6), (7, 2)]


def test_a_call_without_usage_makes_the_totals_null(db, audit_path):
    replies = [(SQL_REPLIES[0], tokens(1, 1)), (SQL_REPLIES[1], None), (SQL_REPLIES[2], tokens(1, 1))]
    ask(client(UsageLLM(replies), db, audit_path))
    [rec] = lines(audit_path)
    assert rec["prompt_tokens"] is None and rec["completion_tokens"] is None


def test_fake_llm_reports_no_tokens(db, audit_path):
    ask(client(sql_llm(), db, audit_path))
    [rec] = lines(audit_path)
    assert rec["prompt_tokens"] is None and rec["completion_tokens"] is None


def test_native_client_reports_tokens_and_no_scope_is_a_noop():
    class Native(OllamaNativeClient):
        def _request(self, *args, **kwargs):
            return {"message": {"content": "OK"}, "prompt_eval_count": 5, "eval_count": 2}

    llm = Native(LLMConfig("local", "http://unused/v1", "m"))
    assert llm.chat([]) == "OK"                      # outside a scope
    with usage.usage_scope() as u:
        llm.chat([])
    assert u == usage.Usage(1, 5, 2, False)
