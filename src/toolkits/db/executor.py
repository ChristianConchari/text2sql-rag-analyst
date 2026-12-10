"""Read-only DuckDB execution with external access disabled, masking personal data at the source.

Defence in depth behind the SQL verifier: even a query that slipped through cannot write, read host files or
use the network. It does not limit memory or result size; row count is bounded by the verifier's LIMIT.

Masking: with a `policy`, each allowed table is shadowed by a connection-local temp view of the same name in
which `policy.mask_column` reads as `MASK` unless the row's `policy.flag_column` is FALSE (TRUE and NULL are
masked). The query only ever sees the masked values, whatever its shape. This relies on the verifier rejecting
schema-qualified names, which would reach the base table. It masks one column: personal data inside other
columns is not detected here.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import duckdb

from src.policies.output_guardrail import MASK
from src.policies.policy import Policy

DEFAULT_TIMEOUT_S = 30.0


class SQLExecutionError(RuntimeError):
    """The database could not be opened, the query failed, or it hit the timeout."""


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _create_masked_views(con: duckdb.DuckDBPyConnection, policy: Policy) -> None:
    """Shadow every allowed table with its masked temp view; raises SQLExecutionError if any cannot be created."""
    if not policy.mask_column:
        return
    if not policy.flag_column:
        raise SQLExecutionError("cannot create masked view: the policy has a mask column but no flag column")
    try:
        catalog = con.execute("select current_database()").fetchone()[0]
        for table in policy.allowed_tables:
            base = f"{_identifier(catalog)}.main.{_identifier(table)}"
            columns = [d[0] for d in con.execute(f"select * from {base} limit 0").description]
            # The view must keep the table's own spelling; the policy's names are lower-cased.
            name = next((c for c in columns if c.lower() == policy.mask_column), None)
            if name is None:
                raise SQLExecutionError(f"cannot create masked view: {table} has no column {policy.mask_column}")
            column, flag, mask = _identifier(name), _identifier(policy.flag_column), MASK.replace("'", "''")
            con.execute(f"create temp view {_identifier(table)} as select * replace "
                        f"(case when {flag} is false then {column} else '{mask}' end as {column}) from {base}")
    except duckdb.Error as e:
        raise SQLExecutionError(f"cannot create masked view: {e}") from e


def run_query(db_path: str | Path, sql: str, timeout_s: float = DEFAULT_TIMEOUT_S, *,
              policy: Policy | None = None) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run `sql` on a fresh read-only connection. Returns (column names, rows); raises SQLExecutionError.

    Model-generated SQL whose results anyone will see must pass `policy`; without it nothing is masked (offline
    scoring against reference queries).
    """
    try:
        con = duckdb.connect(str(db_path), read_only=True, config={"enable_external_access": False})
    except duckdb.Error as e:
        raise SQLExecutionError(f"cannot open database: {e}") from e
    timer = threading.Timer(timeout_s, con.interrupt)
    timer.start()
    try:
        if policy is not None:
            _create_masked_views(con, policy)
        cur = con.execute(sql)
        return [d[0] for d in cur.description], cur.fetchall()
    except duckdb.Error as e:
        raise SQLExecutionError(str(e)) from e
    finally:
        timer.cancel()
        con.close()
