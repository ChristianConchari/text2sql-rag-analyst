"""Audit log: one JSON line per question that reached the pipeline, to review usage and investigate abuse.

It holds no personal data: `build_record` picks an explicit list of fields, so the question text, row values,
answer text, warnings and database or model error text are never written. The SQL is stored through
`redact_sql`; the agent steps come from the trace, whose text is written by the app (see `trace.py`).
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import UUID

import sqlglot
from sqlglot import exp

from src.runtime.usage import Usage

if TYPE_CHECKING:
    from src.runtime.pipelines.text2sql import Answer

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PATH = ROOT / "logs" / "audit.jsonl"
UNPARSEABLE = "<no analizable>"
STEP_FIELDS = ("agent", "outcome", "detail", "attempt", "duration_ms")

_LITERALS = (exp.Literal, exp.National, exp.RawString, exp.HexString, exp.BitString, exp.ByteString,
             exp.UnicodeString, exp.Heredoc,
             exp.Placeholder,    # `:name` and `$name` carry an author-chosen name
             exp.JSONPath)    # not a Literal in sqlglot, but it holds the text of `x->'$.key'`
# sqlglot turns some string arguments into bare words (`date_trunc('month', x)`): only date units are kept.
_DATE_UNITS = frozenset("YEAR QUARTER MONTH WEEK DAY HOUR MINUTE SECOND MILLISECOND MICROSECOND DECADE CENTURY "
                        "MILLENNIUM DOW DOY ISODOW ISOYEAR EPOCH".split())
_PLAIN_NAME = re.compile(r"\w+")
log = logging.getLogger(__name__)


def _declared_names(tree: exp.Expression) -> list[exp.Expression]:
    """Identifiers whose text the query author chose: column and table aliases, CTE, window, lambda and list
    comprehension variable, struct and union field names, and any name that is not a plain word (a quoted string
    used as an identifier)."""
    names: list = []
    for node in tree.walk():
        if isinstance(node, exp.Alias):
            names.append(node.args.get("alias"))
        elif isinstance(node, exp.TableAlias):
            names += [node.this, *node.columns]
        elif isinstance(node, exp.Aliases):
            names += node.expressions
        elif isinstance(node, exp.Window):
            names.append(node.args.get("alias"))
            if isinstance(node.this, exp.Identifier):    # `WINDOW name AS (...)`
                names.append(node.this)
        elif isinstance(node, exp.Lambda):
            names += node.expressions
        elif isinstance(node, (exp.PropertyEQ, exp.ColumnDef)):
            names.append(node.this)
        elif isinstance(node, exp.Comprehension):
            names += [node.args.get("expression"), node.args.get("position")]
        elif isinstance(node, exp.Identifier) and not _PLAIN_NAME.fullmatch(node.name):
            names.append(node)
    return [n for n in names if isinstance(n, exp.Identifier)]


def redact_sql(sql: str | None) -> str | None:
    """The query with every literal (numbers and LIMIT included: a RUT is a number) replaced by `?`, the names
    its author chose renamed to a1, a2..., and no comments. `UNPARSEABLE` if that cannot be done on the whole
    text; the original text is never returned.
    """
    if sql is None:
        return None
    try:
        statements = sqlglot.parse(sql, read="duckdb")
        # Anything but one query is refused: sqlglot keeps the raw text of statements it does not understand.
        # So is PIVOT/UNPIVOT: it turns author text into column names that look like any other column.
        if (len(statements) != 1 or not isinstance(statements[0], exp.Query)
                or statements[0].find(exp.Command, exp.Pivot)):
            return UNPARSEABLE
        tree = statements[0].transform(lambda n: exp.Placeholder() if isinstance(n, _LITERALS) else n)
        renamed: dict[str, str] = {}
        for name in _declared_names(tree):
            renamed.setdefault(name.name.lower(), f"a{len(renamed) + 1}")
        for node in list(tree.walk()):
            if isinstance(node, exp.Identifier) and node.name.lower() in renamed:
                node.set("this", renamed[node.name.lower()])
                node.set("quoted", False)
            elif isinstance(node, exp.Var) and node.name.upper() not in _DATE_UNITS:
                node.set("this", "?")
        return tree.sql(dialect="duckdb", comments=False)
    except Exception:   # noqa: BLE001 - parser and generator failures of any kind: drop the text
        return UNPARSEABLE


def build_record(request_id: UUID, answer: Answer | None, latency_ms: float, model: str, usage: Usage,
                 question_chars: int, error_type: str | None = None) -> dict:
    """The audit line. `answer` is None when the request raised; `error_type` is then the exception class name.

    Token totals are null when no call reported them or any call did not.
    """
    known = usage.calls > 0 and not usage.unknown
    return {
        "request_id": str(request_id),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "route": answer.route if answer else "exception",
        "status": answer.status if answer else "exception",
        "error_type": error_type,
        "question_chars": question_chars,
        "sql_redacted": redact_sql(answer.sql) if answer else None,
        "row_count": len(answer.rows) if answer else None,
        "attempts": answer.attempts if answer else None,
        "steps": [{k: step.get(k) for k in STEP_FIELDS} for step in answer.trace] if answer else [],
        "citations": [c["label"] for c in answer.citations] if answer else [],
        "latency_ms": latency_ms,
        "model": model,
        "prompt_tokens": usage.prompt_tokens if known else None,
        "completion_tokens": usage.completion_tokens if known else None,
    }


class AuditLog:
    """Appends records to a JSONL file. Fail-open: a failed write is logged and the request goes on."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> AuditLog:
        """`AUDIT_LOG_PATH`, or logs/audit.jsonl in the repo."""
        return cls(os.environ.get("AUDIT_LOG_PATH") or DEFAULT_PATH)

    def write(self, record: dict) -> None:
        try:
            line = json.dumps(record, ensure_ascii=False) + "\n"
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
        except Exception as e:   # noqa: BLE001 - auditing must not take the API down
            log.error("audit log write failed: %s", type(e).__name__)
