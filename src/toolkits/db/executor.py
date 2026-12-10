"""Read-only DuckDB execution with external access disabled, on a masked copy for model-generated SQL.

Defence in depth behind the SQL verifier: even a query that slipped through cannot write, read host files or
use the network. It does not limit memory or result size; row count is bounded by the verifier's LIMIT.

Masking: with a `policy`, the connection opens the masked copy of the database (see masked_copy.py) and never
the original file.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import duckdb

from src.policies.policy import Policy
from src.toolkits.db.masked_copy import MaskedCopyError, open_masked_copy

DEFAULT_TIMEOUT_S = 30.0


class SQLExecutionError(RuntimeError):
    """The database could not be opened or masked, the query failed, or it hit the timeout."""


def _connect_read_only(path: Path) -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(path), read_only=True, config={"enable_external_access": False})


def run_query(db_path: str | Path, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S, *,
              policy: Policy | None = None) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run `sql` on a fresh read-only connection. Returns (column names, rows); raises SQLExecutionError.

    Model-generated SQL whose results anyone will see must pass `policy`; without it nothing is masked (offline
    scoring against reference queries). `timeout_s` does not cover building the masked copy.
    """
    try:
        if policy is None:
            con = _connect_read_only(Path(db_path))
        else:
            con = open_masked_copy(Path(db_path), policy, _connect_read_only)
    except MaskedCopyError as e:
        raise SQLExecutionError(str(e)) from e
    except duckdb.Error as e:
        raise SQLExecutionError(f"cannot open database: {e}") from e
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()
    except duckdb.Error as e:
        raise SQLExecutionError(str(e)) from e
    finally:
        timer.cancel()
        con.close()
