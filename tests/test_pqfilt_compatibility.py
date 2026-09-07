"""Check pqfilt null operands and expression objects at skyloc boundaries."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pqfilt import FilterExpr, NotExpr, filter_df, parse_expression

from skyloc.ioutils.ephemeris import (
    compact_ephem_parq_cols,
    filter_ephem,
    load_compact_parq_ephem,
)
from skyloc.query import _fetch_orb_sbdb


@pytest.mark.parametrize("op", ["==", "!=", "<", "<=", ">", ">=", "in", "not in"])
@pytest.mark.parametrize("negated", [False, True])
@pytest.mark.parametrize("filter_per_file", [False, True])
@pytest.mark.parametrize("storage_dtype", ["float32", "int16"])
def test_compact_null_operands_match_pqfilt(
    tmp_path: Path,
    op: str,
    negated: bool,
    filter_per_file: bool,
    storage_dtype: str,
) -> None:
    """Scale finite operands while preserving null and negation semantics."""
    source = pd.DataFrame(
        {"desig": ["missing", "low", "high"], "vmag": [None, 5.0, 25.0]}
    )
    path = tmp_path / "compact.parquet"
    dtypes = {"vmag": (100, storage_dtype, -32768, "float64")}
    compact_ephem_parq_cols(source, dtypes=dtypes).to_parquet(path)
    value = [None, 5.0] if op in ("in", "not in") else None
    node = FilterExpr("vmag", op, value)
    if negated:
        node = NotExpr(node)
    expected = filter_df(source, node)["desig"].tolist()

    loaded = load_compact_parq_ephem(
        path, dtypes=dtypes, filters=node, columns=["desig"]
    )
    filtered = filter_ephem(
        path,
        dtypes=dtypes,
        filters=node,
        columns=["desig"],
        filter_per_file=filter_per_file,
    )

    assert loaded["desig"].tolist() == expected
    assert filtered["desig"].tolist() == expected


@pytest.mark.parametrize("op", ["in", "not in"])
@pytest.mark.parametrize("negated", [False, True])
def test_float_storage_null_membership(tmp_path: Path, op: str, negated: bool) -> None:
    """Treat both Arrow nulls and NaNs as logical missing values."""
    path = tmp_path / "float.parquet"
    pq.write_table(
        pa.table(
            {
                "desig": ["null", "nan", "low", "high"],
                "vmag*1": pa.array([None, float("nan"), 5.0, 25.0]),
            }
        ),
        path,
    )
    node = FilterExpr("vmag", op, [None, 5.0])
    if negated:
        node = NotExpr(node)
    expected = ["null", "nan", "low"] if (op == "in") != negated else ["high"]

    loaded = load_compact_parq_ephem(
        path,
        dtypes={"vmag": (1, "float64", 0, "float64")},
        filters=node,
        columns=["desig"],
    )

    assert loaded["desig"].tolist() == expected


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("ecc < 0.5", ["low"]),
        ("ecc >= 0.1 & ecc < 0.5", ["low"]),
        ("ecc < 0.2 | ecc > 0.8", ["low", "high"]),
        ("~(ecc < 0.5)", ["high"]),
    ],
)
def test_cached_sbdb_accepts_expression_nodes(
    tmp_path: Path, expression: str, expected: list[str]
) -> None:
    """Apply each expression node type to a cached SBDB file without a query."""
    path = tmp_path / "orbits.parquet"
    pd.DataFrame({"desig": ["low", "high"], "ecc": [0.1, 0.9]}).to_parquet(path)

    actual = _fetch_orb_sbdb(output=path, filters=parse_expression(expression))
    from_string = _fetch_orb_sbdb(output=path, filters=expression)

    pd.testing.assert_frame_equal(actual, from_string)
    assert actual["desig"].tolist() == expected


@pytest.mark.parametrize(
    "filters, expected",
    [(None, ["low", "high"]), ([("ecc", "<", 0.5)], ["low"])],
)
def test_cached_sbdb_accepts_arrow_filter_lists(
    tmp_path: Path, filters: list | None, expected: list[str]
) -> None:
    """Keep unfiltered reads and legacy tuple lists on the Pandas path."""
    path = tmp_path / "orbits.parquet"
    pd.DataFrame({"desig": ["low", "high"], "ecc": [0.1, 0.9]}).to_parquet(path)

    actual = _fetch_orb_sbdb(output=path, filters=filters)

    assert actual["desig"].tolist() == expected


def test_cached_sbdb_accepts_filter_expression_subclasses(tmp_path: Path) -> None:
    """Apply a FilterExpr subclass through the same expression path."""

    class EccentricityFilter(FilterExpr):
        pass

    path = tmp_path / "orbits.parquet"
    pd.DataFrame({"desig": ["low", "high"], "ecc": [0.1, 0.9]}).to_parquet(path)

    actual = _fetch_orb_sbdb(output=path, filters=EccentricityFilter("ecc", "<", 0.5))

    assert actual["desig"].tolist() == ["low"]
