"""No supplier name of a natural person (flag not False) may survive verify -> execute -> mask."""
from pathlib import Path

import duckdb
import pytest

from src.policies.output_guardrail import MASK, mask_rows
from src.policies.sql_verifier import load_policy, verify

POLICY = load_policy(Path(__file__).resolve().parents[2] / "configs/domain/chilecompra.yaml")
PRIVATE_NAMES = ("juan perez", "sin rut")   # natural person, unknown RUT


def run_masked(sql: str) -> list[tuple]:
    verdict = verify(sql, POLICY)
    assert verdict.ok, verdict.violations
    con = duckdb.connect()
    con.execute("create table oc_lineas(NombreProveedor varchar, descripcion varchar, es_persona_natural boolean)")
    con.execute("insert into oc_lineas values ('Juan Perez','papel',true), ('Empresa SA','tinta',false), "
                "('Sin Rut','goma',null)")
    cursor = con.execute(verdict.sql)
    columns = [d[0] for d in cursor.description]
    return mask_rows(columns, cursor.fetchall(), verdict.masked_columns, verdict.flag_column)


@pytest.mark.parametrize("sql", [
    # name outside the first branch of a set operation
    "SELECT descripcion FROM oc_lineas UNION SELECT NombreProveedor FROM oc_lineas",
    "SELECT descripcion FROM oc_lineas UNION ALL SELECT descripcion FROM oc_lineas "
    "UNION ALL SELECT NombreProveedor FROM oc_lineas",
    "(SELECT descripcion FROM oc_lineas) UNION (SELECT NombreProveedor FROM oc_lineas)",
    "SELECT descripcion FROM oc_lineas UNION BY NAME SELECT NombreProveedor FROM oc_lineas",
    "SELECT descripcion FROM oc_lineas UNION BY NAME SELECT UPPER(NombreProveedor) FROM oc_lineas",
    "SELECT 'x' UNION SELECT NombreProveedor FROM oc_lineas",
    "SELECT descripcion FROM oc_lineas EXCEPT SELECT 'x' UNION SELECT NombreProveedor FROM oc_lineas",
    # renamed inside a CTE or subquery
    "WITH t AS (SELECT NombreProveedor AS x FROM oc_lineas) SELECT x FROM t",
    "SELECT x FROM (SELECT NombreProveedor AS x FROM oc_lineas) s",
    "WITH t AS (SELECT NombreProveedor AS x FROM oc_lineas), u AS (SELECT x AS y FROM t) SELECT y AS z FROM u",
    "WITH t(x) AS (SELECT NombreProveedor FROM oc_lineas) SELECT x FROM t",
    "WITH t AS (SELECT NombreProveedor FROM oc_lineas) SELECT x FROM t AS u(x)",
    "SELECT x FROM (SELECT NombreProveedor FROM oc_lineas) s(x)",
    "SELECT x FROM oc_lineas AS o(x)",
    "SELECT s FROM (SELECT NombreProveedor AS x FROM oc_lineas) s",
    "WITH t AS (SELECT descripcion AS x FROM oc_lineas UNION SELECT NombreProveedor FROM oc_lineas) SELECT x FROM t",
    "SELECT (SELECT max(NombreProveedor) FROM oc_lineas WHERE es_persona_natural)",
    "SELECT NombreProveedor AS a, a AS b FROM oc_lineas",
    # output column without an explicit name
    "SELECT UPPER(NombreProveedor) FROM oc_lineas",
    # a value posing as the flag must not unmask
    "SELECT NombreProveedor, false AS es_persona_natural FROM oc_lineas",
    "SELECT descripcion, es_persona_natural FROM oc_lineas UNION SELECT NombreProveedor, false FROM oc_lineas",
    "WITH t AS (SELECT NombreProveedor AS x FROM oc_lineas) SELECT x, false AS es_persona_natural FROM t",
])
def test_private_names_never_leave_unmasked(sql):
    rows = run_masked(sql)
    values = [str(v).lower() for row in rows for v in row]
    assert MASK.lower() in values
    assert not [v for v in values if any(name in v for name in PRIVATE_NAMES)], rows


@pytest.mark.parametrize("sql", [
    "SELECT NombreProveedor FROM oc_lineas",
    "SELECT NombreProveedor, es_persona_natural FROM oc_lineas",
    "SELECT NombreProveedor FROM oc_lineas UNION ALL SELECT NombreProveedor FROM oc_lineas",
])
def test_legal_entities_stay_visible_when_the_flag_is_safe(sql):
    assert "Empresa SA" in [row[0] for row in run_masked(sql)]


@pytest.mark.parametrize("sql", [
    "WITH t AS (SELECT NombreProveedor AS x, descripcion AS d FROM oc_lineas) SELECT d FROM t",
    "SELECT n FROM (SELECT COUNT(NombreProveedor) AS n FROM oc_lineas) s",
    "SELECT descripcion FROM oc_lineas UNION SELECT descripcion FROM oc_lineas",
])
def test_nothing_masked_when_the_name_does_not_reach_the_output(sql):
    assert verify(sql, POLICY).masked_columns == []
