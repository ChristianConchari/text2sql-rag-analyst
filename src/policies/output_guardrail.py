"""The text that stands in for personal data in query results, and how many values carry it.

The executor puts it there (see src/toolkits/db/executor.py), before anything downstream sees a result.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

MASK = "[ENMASCARADO: persona natural]"


def count_masked(rows: Sequence[Sequence[Any]]) -> int:
    """Result values that are exactly `MASK`; a mask embedded in a longer value is not counted."""
    return sum(value == MASK for row in rows for value in row)
