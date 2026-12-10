"""Natural-person names are masked at the source: no query shape can bring them out of the database."""
import stat
from concurrent.futures import ThreadPoolExecutor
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
BLOCKED_VALUE = "11111111-1"                 # stored in RutSucursal, a blocked column


@pytest.fixture()
def db(tmp_path):
    p = tmp_path / "t.duckdb"
    con = duckdb.connect(str(p))
    con.execute("create table oc_lineas(Codigo varchar, NombreProveedor varchar, es_persona_natural boolean, "
                "totalLineaNeto double, RutSucursal varchar)")
    con.execute(f"insert into oc_lineas values ('A','Juan Perez',true,10,'{BLOCKED_VALUE}'),"
                "('B','Empresa SA',false,20,null),('C','Sin Rut',null,5,null)")
    con.execute("create table not_allowed as select 'Juan Perez' as secret")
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


@pytest.mark.parametrize("sql", [
    pytest.param("SELECT NombreProveedor FROM LATERAL json_execute_serialized_sql(json_serialize_sql("
                 "'SELECT NombreProveedor FROM main.oc_lineas'))", id="serialized_sql"),
    pytest.param("SELECT bin FROM LATERAL histogram_values(current_database() || '.main.oc_lineas', NombreProveedor)",
                 id="histogram_values"),
    pytest.param("SELECT h.bin FROM oc_lineas, LATERAL histogram_values(current_database() || '.main.oc_lineas', "
                 "NombreProveedor) h", id="comma_join"),
    pytest.param("SELECT h.bin FROM oc_lineas JOIN LATERAL histogram_values(current_database() || '.main.oc_lineas', "
                 "NombreProveedor) h ON true", id="explicit_join"),
    pytest.param("SELECT bin FROM LATERAL (histogram_values(current_database() || '.main.oc_lineas', "
                 "NombreProveedor))", id="parenthesized"),
])
def test_lateral_function_source_is_rejected_before_running(db, sql):
    r = generate(db, sql)
    assert r.status != "ok" and not r.rows, r.rows
    assert "table_function_or_file_source" in verify(sql, POLICY).violations


@pytest.mark.parametrize("sql", [
    "SELECT s.Codigo FROM oc_lineas a, LATERAL (SELECT a.Codigo) s",
    "WITH t AS (SELECT Codigo FROM oc_lineas) SELECT Codigo FROM (t)",
])
def test_subquery_and_cte_sources_still_run(db, sql):
    r = generate(db, sql)
    assert r.status == "ok" and r.rows, r.attempts[0]


def test_query_does_not_run_with_a_mask_column_but_no_flag_column(db):
    r = Text2SQLPipeline(FakeLLM(["```sql\nSELECT NombreProveedor FROM oc_lineas\n```"]),
                         replace(POLICY, flag_column=None), db, "sys", max_retries=0).generate_sql("q")
    assert r.status != "ok" and not r.rows, r.rows
    assert "masked copy" in str(r.attempts[0])


def test_query_does_not_run_when_the_copy_cannot_be_built(db):
    broken = replace(POLICY, flag_column="no_such_column")
    with pytest.raises(SQLExecutionError, match="masked copy"):
        run_query(db, "SELECT Codigo FROM oc_lineas", policy=broken)
    assert not list(copies(db))


def test_query_does_not_run_when_the_cache_directory_is_unusable(db):
    (db.parent / ".masked_cache").write_text("not a directory")
    with pytest.raises(SQLExecutionError, match="masked copy"):
        run_query(db, "SELECT Codigo FROM oc_lineas", policy=POLICY)


STATISTICS_LEAKS = [
    pytest.param("SELECT stats(NombreProveedor) FROM oc_lineas LIMIT 1", id="stats"),
    pytest.param("SELECT NombreProveedor.stats() FROM oc_lineas", id="stats_method"),
    pytest.param('SELECT main."stats"(NombreProveedor) FROM oc_lineas', id="stats_quoted_qualified"),
    pytest.param("SELECT json_serialize_plan('SELECT NombreProveedor FROM t.main.oc_lineas', optimize := true) "
                 "FROM oc_lineas", id="serialize_plan"),
    pytest.param("SELECT column_name, min, max FROM ((SUMMARIZE oc_lineas))", id="summarize_double_parentheses"),
    pytest.param("WITH s AS (SUMMARIZE oc_lineas) SELECT column_name, min, max FROM s", id="summarize_cte"),
]


def assert_nothing_private(output):
    assert not any(secret in output for secret in (*PRIVATE_NAMES, BLOCKED_VALUE, "RutSucursal")), output


@pytest.mark.parametrize("sql", STATISTICS_LEAKS)
def test_statistics_and_plan_functions_are_rejected(db, sql):
    r = generate(db, sql)
    assert r.status == "failed" and r.attempts[0].violations, r.rows
    assert_nothing_private(str(r.rows))


@pytest.mark.parametrize("sql", STATISTICS_LEAKS)
def test_masked_copy_has_nothing_to_leak_even_without_the_verifier(db, sql):
    _, rows = run_query(db, sql, policy=POLICY)
    assert_nothing_private(str(rows))


def copies(db):
    return (db.parent / ".masked_cache").glob("*.duckdb")


def test_copy_stores_no_private_name_and_no_blocked_column(db):
    run_query(db, "SELECT Codigo FROM oc_lineas", policy=POLICY)
    [copy] = copies(db)
    con = duckdb.connect(str(copy), read_only=True)
    assert con.execute("select table_name from duckdb_tables()").fetchall() == [("oc_lineas",)]
    cur = con.execute("select * from oc_lineas order by Codigo")
    assert [d[0] for d in cur.description] == ["Codigo", "NombreProveedor", "es_persona_natural", "totalLineaNeto"]
    assert_nothing_private(str(cur.fetchall()))
    con.close()
    assert not any(secret.encode() in copy.read_bytes() for secret in (*PRIVATE_NAMES, BLOCKED_VALUE))
    assert stat.S_IMODE(copy.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600


def test_query_connection_only_opens_the_copy(db):
    _, rows = run_query(db, "SELECT path FROM duckdb_databases() WHERE path IS NOT NULL", policy=POLICY)
    assert rows == [(str(path),) for path in copies(db)]


def test_copy_is_reused_until_the_source_or_the_policy_changes(db):
    count = "SELECT count(*) FROM oc_lineas"
    run_query(db, count, policy=POLICY)
    [first] = copies(db)
    built_at = first.stat().st_mtime_ns
    run_query(db, count, policy=POLICY)
    assert list(copies(db)) == [first] and first.stat().st_mtime_ns == built_at

    con = duckdb.connect(str(db))
    con.execute("insert into oc_lineas values ('D','Otra SA',false,1,null)")
    con.close()
    assert run_query(db, count, policy=POLICY)[1] == [(4,)]
    [second] = copies(db)
    assert second != first

    unblocked = replace(POLICY, blocked_columns=frozenset())
    assert run_query(db, "SELECT count(RutSucursal) FROM oc_lineas", policy=unblocked)[1] == [(1,)]
    [third] = copies(db)
    assert third != second


def test_concurrent_calls_share_one_copy(db):
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: run_query(db, "SELECT count(*) FROM oc_lineas", policy=POLICY)[1],
                                range(16)))
    assert results == [[(3,)]] * 16
    assert len(list(copies(db))) == 1
