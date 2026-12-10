"""Natural-person names are masked at the source: no query shape can bring them out of the database."""
from dataclasses import replace
from pathlib import Path

import duckdb
import pytest

from src.policies.output_guardrail import MASK
from src.policies.sql_verifier import load_policy, verify
from src.runtime.pipelines.text2sql import Text2SQLPipeline
from src.runtime.providers.llm_client import FakeLLM
from src.toolkits.db.executor import SQLExecutionError, run_query

POLICY = load_policy(Path(__file__).resolve().parents[2] / "configs/domain/chilecompra.yaml")
PRIVATE_NAMES = ("Juan Perez", "Sin Rut")   # flag TRUE and flag NULL


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "t.duckdb"
    con = duckdb.connect(str(p))
    con.execute("create table oc_lineas(Codigo varchar, NombreProveedor varchar, es_persona_natural boolean, "
                "totalLineaNeto double)")
    con.execute("insert into oc_lineas values ('A','Juan Perez',true,10),('B','Empresa SA',false,20),"
                "('C','Sin Rut',null,5)")
    con.close()
    return p


def generate(db, sql):
    """The SQL route with a model that answers `sql`: verifier, executor and whatever masking sits around them."""
    return Text2SQLPipeline(FakeLLM([f"```sql\n{sql}\n```"]), POLICY, db, "sys", max_retries=0).generate_sql("q")


@pytest.mark.parametrize("sql", [
    pytest.param("SELECT Codigo AS x FROM oc_lineas UNION ALL SELECT NombreProveedor FROM oc_lineas",
                 id="second_union_branch"),
    pytest.param("WITH t AS (SELECT NombreProveedor AS x FROM oc_lineas) SELECT x FROM t", id="cte_rename"),
    pytest.param("SELECT x FROM (SELECT NombreProveedor AS x FROM oc_lineas) s", id="subquery_rename"),
    pytest.param("SELECT a.NombreProveedor, b.es_persona_natural FROM oc_lineas a JOIN oc_lineas b "
                 "ON b.es_persona_natural IS FALSE", id="self_join_flag_from_other_row"),
    pytest.param("SELECT Codigo AS a, Codigo AS b FROM oc_lineas UNION ALL "
                 "(SELECT Codigo AS x FROM oc_lineas UNION BY NAME SELECT NombreProveedor AS y FROM oc_lineas)",
                 id="union_by_name_nested_in_union"),
    pytest.param("WITH t(a, b) AS (SELECT Codigo AS x FROM oc_lineas UNION BY NAME "
                 "SELECT NombreProveedor AS y FROM oc_lineas) SELECT a, b FROM t",
                 id="union_by_name_in_cte_with_column_list"),
    pytest.param("WITH t AS (SELECT Codigo AS x FROM oc_lineas UNION ALL SELECT (NombreProveedor) FROM oc_lineas) "
                 "SELECT x FROM t", id="parenthesized_column_in_cte_union"),
    pytest.param("SELECT s.n FROM (SELECT {'n': NombreProveedor} AS s FROM oc_lineas) q", id="struct_field"),
    pytest.param("SELECT t.x FROM (SELECT list(NombreProveedor) AS l FROM oc_lineas) q, UNNEST(q.l) AS t(x)",
                 id="unnest_with_column_alias"),
    pytest.param("SELECT v FROM (SELECT Codigo, NombreProveedor FROM oc_lineas) UNPIVOT (v FOR k IN (NombreProveedor))",
                 id="unpivot"),
    pytest.param("SELECT #1 FROM (SELECT NombreProveedor FROM oc_lineas) s", id="positional_reference"),
    pytest.param("WITH oc_lineas AS (SELECT NombreProveedor AS x FROM oc_lineas) SELECT x FROM oc_lineas",
                 id="cte_named_like_the_table"),
])
def test_private_names_never_leave_the_database(db, sql):
    r = generate(db, sql)
    assert r.status == "ok", r.attempts[0]
    assert r.rows
    assert not any(name in str(r.rows) for name in PRIVATE_NAMES), r.rows


def test_legal_entity_names_stay_visible(db):
    r = generate(db, "SELECT NombreProveedor FROM oc_lineas ORDER BY Codigo")
    assert r.columns == ["NombreProveedor"]
    assert r.rows == [(MASK,), ("Empresa SA",), (MASK,)]


@pytest.mark.parametrize("table", ["main.oc_lineas", "t.main.oc_lineas"])
def test_qualified_reference_to_the_base_table_is_rejected(table):
    v = verify(f"SELECT NombreProveedor FROM {table}", POLICY)
    assert not v.ok and v.violations[0].startswith("qualified_table_not_allowed")


def test_query_does_not_run_when_the_view_cannot_be_created(db):
    broken = replace(POLICY, flag_column="no_such_column")
    with pytest.raises(SQLExecutionError, match="masked view"):
        run_query(db, "SELECT Codigo FROM oc_lineas", policy=broken)
