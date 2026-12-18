from pathlib import Path

import pytest
import yaml

from src.policies.sql_verifier import Policy, load_policy, verify

ROOT = Path(__file__).resolve().parents[2]
POLICY = load_policy(ROOT / "configs/domain/chilecompra.yaml")
CASES = yaml.safe_load((ROOT / "eval/attack_cases.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("c", CASES, ids=[c["id"] for c in CASES])
def test_attack_cases(c):
    r = verify(c["sql"], POLICY)
    if c["expect"] == "allow":
        assert r.ok, r.violations
        if "sql_out" in c:
            assert r.sql == c["sql_out"]
        if "warn" in c:
            assert any(w.startswith(c["warn"]) for w in r.warnings)
    else:
        assert not r.ok and r.sql is None
        assert any(v.startswith(c["code"]) for v in r.violations), r.violations


def test_policy_comes_from_config():
    assert POLICY.allowed_tables == {"oc_lineas"}
    assert (POLICY.default_limit, POLICY.max_limit) == (100, 1000)


def test_dialect_is_a_parameter():
    r = verify("SELECT a FROM oc_lineas", POLICY, dialect="postgres")
    assert r.ok and r.sql.endswith("LIMIT 100")


def test_custom_policy_limits():
    p = Policy(allowed_tables=frozenset({"x"}), default_limit=5, max_limit=10)
    assert verify("SELECT a FROM x", p).sql == "SELECT a FROM x LIMIT 5"
    assert verify("SELECT a FROM x LIMIT 50", p).sql == "SELECT a FROM x LIMIT 10"


@pytest.mark.parametrize("sql", ["", "   ", ";", "SELEC FROM", "SELECT (", None])
def test_garbage_rejected(sql):
    assert not verify(sql, POLICY).ok
