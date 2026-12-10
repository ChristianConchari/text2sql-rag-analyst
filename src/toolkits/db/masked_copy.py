"""A masked copy of the database, which is what model-generated SQL runs against.

The copy holds only `policy.allowed_tables`, without `policy.blocked_columns`, and with `policy.mask_column`
stored as `MASK` unless the row's `policy.flag_column` is FALSE (TRUE and NULL are masked). Private values are
not in the file, so no query shape, statistics function or plan dump can bring them out. It masks one column:
personal data inside other columns is not detected here.

It lives in a 0700 directory next to the source. Its name encodes the source file's state and the policy, so a
change in either builds a new copy and deletes the previous ones. A build writes to a temporary directory and
renames the result into place: readers never see a partial file, also across processes.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import duckdb

from src.policies.output_guardrail import MASK
from src.policies.policy import Policy

CACHE_DIR_NAME = ".masked_cache"
KEY_LENGTH = 16

_Connection = TypeVar("_Connection")
_lock = threading.Lock()


class MaskedCopyError(RuntimeError):
    """The masked copy could not be built; nothing must run in its place."""


def open_masked_copy(source: Path, policy: Policy, connect: Callable[[Path], _Connection]) -> _Connection:
    """Build the copy of `source` if there is no current one, and return `connect(copy_path)`.

    Raises MaskedCopyError. The lock covers `connect` so another thread cannot delete the copy in between.
    """
    with _lock:
        try:
            copy = _current_copy(source.resolve(), policy)
        except (duckdb.Error, OSError) as e:
            raise MaskedCopyError(f"cannot build masked copy: {e}") from e
        return connect(copy)


def _current_copy(source: Path, policy: Policy) -> Path:
    if policy.mask_column and not policy.flag_column:
        raise MaskedCopyError("cannot build masked copy: the policy has a mask column but no flag column")
    cache = _private_directory(source.parent / CACHE_DIR_NAME)
    target = cache / f"{source.name}.{_cache_key(source, policy)}.duckdb"
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache) as build_dir:
            built = Path(build_dir) / "build.duckdb"
            _build(source, built, policy)
            built.chmod(0o600)
            os.replace(built, target)
        _delete_other_copies(source, target)
    return target


def _private_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, exist_ok=True)
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise MaskedCopyError(f"cannot build masked copy: {path} is a symlink or belongs to another user")
    path.chmod(0o700)
    return path


def _cache_key(source: Path, policy: Policy) -> str:
    files = [source, source.with_name(source.name + ".wal")]   # uncheckpointed writes only touch the .wal
    states = [(s.st_ino, s.st_size, s.st_mtime_ns) for s in (f.stat() for f in files if f == source or f.exists())]
    rules = [sorted(policy.allowed_tables), sorted(policy.blocked_columns), policy.mask_column, policy.flag_column, MASK]
    return hashlib.sha256(json.dumps([states, rules]).encode()).hexdigest()[:KEY_LENGTH]


def _build(source: Path, target: Path, policy: Policy) -> None:
    con = duckdb.connect(str(target))
    try:
        con.execute(f"attach {_literal(str(source))} as src (read_only)")
        for table in sorted(policy.allowed_tables):
            base = f"src.main.{_identifier(table)}"
            columns = [d[0] for d in con.execute(f"select * from {base} limit 0").description]
            con.execute(f"create table main.{_identifier(table)} as "
                        f"select {_projection(table, columns, policy)} from {base}")
        con.execute("detach src")
        con.execute("checkpoint")
    finally:
        con.close()


def _projection(table: str, columns: list[str], policy: Policy) -> str:
    """The copy's select list: blocked columns left out, the mask column masked. Policy names are lower-cased."""
    if policy.mask_column and policy.mask_column not in (c.lower() for c in columns):
        raise MaskedCopyError(f"cannot build masked copy: {table} has no column {policy.mask_column}")
    selected = []
    for column in columns:
        name = _identifier(column)
        if column.lower() in policy.blocked_columns:
            continue
        if column.lower() == policy.mask_column:
            name = f"case when {_identifier(policy.flag_column)} is false then {name} else {_literal(MASK)} end as {name}"
        selected.append(name)
    return ", ".join(selected)


def _delete_other_copies(source: Path, keep: Path) -> None:
    pattern = re.compile(rf"{re.escape(source.name)}\.[0-9a-f]{{{KEY_LENGTH}}}\.duckdb")
    for path in keep.parent.iterdir():
        if path != keep and pattern.fullmatch(path.name):
            path.unlink(missing_ok=True)


def _identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"
