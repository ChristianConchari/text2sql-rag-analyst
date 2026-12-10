"""Masking plan for the SQL verifier: which output columns carry masked data, and keeping the flag with them.

The output guardrail masks `policy.mask_column` per row using `policy.flag_column`. For that, the flag must be
in the result set. This module (a) finds the output columns that expose the masked column and (b) appends the
flag to the query when that is safe.

The column is followed by name through aliases (CTEs, subqueries, column alias lists) and by position across the
branches of UNION/INTERSECT/EXCEPT. This is not real lineage: names are not scoped, so it may mask too much.

Fail-closed: when the flag cannot be added safely (CTE, subquery, expression or aggregate over the column, a set
operation whose branches do not all select it, something else posing as the flag), no flag is added, a
`mask_without_flag` warning is emitted and the guardrail masks every row. `COUNT(...)` over the column exposes no
value and is ignored.
"""
from __future__ import annotations

from collections.abc import Set
from typing import NamedTuple

from sqlglot import exp

from src.policies.policy import Policy

# Flag name no result column can have: the guardrail finds no flag and masks every row, even if the query itself
# outputs a column called like the policy's flag.
NO_FLAG = "\0no_flag"


class MaskingResult(NamedTuple):
    masked_columns: list[str]   # output names (aliases included) the guardrail must mask
    warnings: list[str]
    flag_column: str | None = None   # flag the guardrail must read; NO_FLAG = mask every row


def leaf_selects(node: exp.Expression) -> list[exp.Select]:
    """The SELECTs at the leaves of a (possibly nested or parenthesized) UNION/INTERSECT/EXCEPT."""
    if isinstance(node, exp.Select):
        return [node]
    if isinstance(node, exp.Subquery):
        return leaf_selects(node.this)
    if isinstance(node, exp.SetOperation):
        return leaf_selects(node.left) + leaf_selects(node.right)
    return []


def _exposes(projection: exp.Expression, names: Set[str]) -> bool:
    """True when the projection references one of `names` outside a COUNT."""
    return any(c.name.lower() in names and c.find_ancestor(exp.Count) is None for c in projection.find_all(exp.Column))


def _exposed_positions(query: exp.Expression, names: Set[str]) -> list[int]:
    """Output positions of `query` that expose one of `names` in any of its branches."""
    return sorted({i for leaf in leaf_selects(query) for i, p in enumerate(leaf.expressions) if _exposes(p, names)})


def _names_carrying(tree: exp.Expression, mask_column: str) -> set[str]:
    """`mask_column` plus every name (lower-cased) its values can be referred to by anywhere in the query."""
    names = {mask_column}
    while True:
        found: set[str] = set()
        for select in tree.find_all(exp.Select):
            found.update(p.alias_or_name for p in select.expressions if _exposes(p, names))
        for union in tree.find_all(exp.SetOperation):   # the result takes the first branch's names
            first = leaf_selects(union)[0].expressions
            found.update(first[i].alias_or_name for i in _exposed_positions(union, names) if i < len(first))
        for source in tree.find_all(exp.CTE, exp.Subquery):
            positions = _exposed_positions(source.this, names)
            if positions:
                found.add(source.alias)   # `SELECT s FROM (...) s` returns the whole row
                columns = source.args.get("alias")
                renamed = columns.columns if columns is not None else []   # `WITH t(x) AS`, `(...) s(x)`
                found.update(renamed[i].name for i in positions if i < len(renamed))
        for table in tree.find_all(exp.Table):   # `FROM t AS u(x)` renames by position: assume any of them
            alias = table.args.get("alias")
            if alias is not None:
                found.update(c.name for c in alias.columns)
        found = {n.lower() for n in found if n}
        if found <= names:
            return names
        names |= found


def _name_outputs(leaves: list[exp.Select], positions: list[int], mask_column: str) -> None:
    """Alias unnamed expressions at `positions`: the guardrail matches by name and cannot predict the database's."""
    for leaf in leaves:
        for i in positions:
            if i < len(leaf.expressions) and not isinstance(leaf.expressions[i], (exp.Alias, exp.Column)):
                leaf.expressions[i].replace(exp.alias_(leaf.expressions[i].copy(), f"{mask_column}_{i + 1}"))


def _is_flat_query(tree: exp.Expression) -> bool:
    """True when the query reads the base table directly (no CTE, no subquery)."""
    return tree.find(exp.With) is None and tree.find(exp.Subquery) is None


def _is_column(projection: exp.Expression, name: str) -> bool:
    inner = projection.unalias()
    return isinstance(inner, exp.Column) and inner.name.lower() == name


def _can_add_flag(tree: exp.Expression, positions: list[int], mask_column: str, flag_column: str) -> bool:
    """True when every branch selects the bare column at `positions`, so each row can carry its own flag."""
    if not _is_flat_query(tree):
        return False
    flag_positions = set()
    for leaf in leaf_selects(tree):
        if not all(i < len(leaf.expressions) and _is_column(leaf.expressions[i], mask_column) for i in positions):
            return False
        flags = [(i, p) for i, p in enumerate(leaf.expressions) if p.alias_or_name.lower() == flag_column]
        if not all(_is_column(p, flag_column) for _, p in flags):
            return False
        flag_positions.add(tuple(i for i, _ in flags))
    return len(flag_positions) == 1   # branches that disagree would misalign the flag


def _append_flag(leaf: exp.Select, flag_column: str) -> bool:
    """Add the flag to the projections (and GROUP BY) of one SELECT. False when it was already projected."""
    if any(e.alias_or_name.lower() == flag_column for e in leaf.expressions):
        return False
    leaf.append("expressions", exp.column(flag_column))
    group = leaf.args.get("group")
    if group is not None:
        group.append("expressions", exp.column(flag_column))
    return True


def prepare_masking(tree: exp.Expression, policy: Policy) -> MaskingResult:
    """Return the output columns to mask and, when safe, rewrite `tree` in place so the flag travels with them."""
    if not policy.mask_column or not policy.flag_column:
        return MaskingResult([], [])
    names = _names_carrying(tree, policy.mask_column)
    positions = _exposed_positions(tree, names)
    if not positions:
        return MaskingResult([], [])

    leaves = leaf_selects(tree)
    _name_outputs(leaves, positions, policy.mask_column)
    # BY NAME matches columns by name, so any branch can contribute an output name.
    by_name = any(u.args.get("by_name") for u in tree.find_all(exp.SetOperation))
    masked = list(dict.fromkeys(
        leaf.expressions[i].alias_or_name
        for leaf in (leaves if by_name else leaves[:1]) for i in positions if i < len(leaf.expressions)))
    if not _can_add_flag(tree, positions, policy.mask_column, policy.flag_column):
        warning = f"mask_without_flag: {policy.mask_column} will be fully masked in the output"
        return MaskingResult(masked, [warning], NO_FLAG)
    warnings = [f"flag_added: {policy.flag_column}" for leaf in leaves if _append_flag(leaf, policy.flag_column)]
    return MaskingResult(masked, warnings, policy.flag_column)
