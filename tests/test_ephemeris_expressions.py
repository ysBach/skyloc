"""Regression tests for pqfilt expressions on compact ephemerides."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pqfilt import filter_df as pqfilt_filter_df
from pqfilt import parse_expression

from skyloc.ioutils.ephemeris import (
    EPH_DTYPES_BASE,
    compact_ephem_parq_cols,
    filter_ephem,
    load_compact_parq_ephem,
)

EXPRESSION_DTYPES = {
    **EPH_DTYPES_BASE,
    "rate": (1, "int16", -32768, "float64"),
}


def _expression_data(include_missing: bool = True) -> pd.DataFrame:
    data = pd.DataFrame(
        {
            "desig": ["missing", "low", "mid", "high", "drop", "special"],
            "alpha": [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0],
            "vmag": [np.nan, 5.0, 12.0, 25.0, 15.0, 5.0],
            "rate": [np.nan, 0.0, 2.0, 5.0, 1.0, 8.0],
        }
    )
    if include_missing:
        return data
    return data.iloc[1:].reset_index(drop=True)


def _write_expression_file(path: Path, include_missing: bool = True) -> None:
    compact_ephem_parq_cols(
        _expression_data(include_missing), dtypes=EXPRESSION_DTYPES
    ).to_parquet(path)


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("vmag > 10 & vmag < 20", ["mid", "drop"]),
        (
            "(vmag > 10 & vmag < 20) | desig == 'special'",
            ["mid", "drop", "special"],
        ),
        ("~(vmag < 20)", ["high"]),
        ("~(rate < 2)", ["mid", "high", "special"]),
        ("vmag is null", ["missing"]),
        ("rate is null", ["missing"]),
        ("vmag is not null", ["low", "mid", "high", "drop", "special"]),
        ("rate is not null", ["low", "mid", "high", "drop", "special"]),
        (
            "vmag < 10 | desig == 'missing'",
            ["missing", "low", "special"],
        ),
        (
            "rate < 2 | desig == 'missing'",
            ["missing", "low", "drop"],
        ),
        (
            "~(rate < 2) | desig == 'missing'",
            ["missing", "mid", "high", "special"],
        ),
        ("~(rate < 2) & desig == 'missing'", []),
    ],
)
@pytest.mark.parametrize("filter_per_file", [True, False])
def test_expression_semantics_and_projection(
    tmp_path: Path,
    expression: str,
    expected: list[str],
    filter_per_file: bool,
) -> None:
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path)

    result = filter_ephem(
        path,
        dtypes=EXPRESSION_DTYPES,
        filters=expression,
        filter_per_file=filter_per_file,
        columns=["desig"],
    )

    assert result["desig"].tolist() == expected
    assert result.columns.tolist() == ["desig"]


@pytest.mark.parametrize("filter_per_file", [True, False])
def test_public_filter_forms_match_pqfilt_for_nonmissing_rows(
    tmp_path: Path, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path, include_missing=False)
    expression = "vmag > 10 & vmag < 20"
    filter_specs = [
        expression,
        parse_expression(expression),
        [("vmag", ">", 10), ("vmag", "<", 20)],
        [[("vmag", ">", 10), ("vmag", "<", 20)]],
    ]

    for filters in filter_specs:
        expected = pqfilt_filter_df(_expression_data(False), filters)[["desig"]]
        loaded = load_compact_parq_ephem(
            path,
            dtypes=EXPRESSION_DTYPES,
            filters=filters,
            columns=["desig"],
        )
        filtered = filter_ephem(
            path,
            dtypes=EXPRESSION_DTYPES,
            filters=filters,
            filter_per_file=filter_per_file,
            columns=["desig"],
        )
        pd.testing.assert_frame_equal(loaded, expected)
        pd.testing.assert_frame_equal(filtered, expected)


@pytest.mark.parametrize(
    "expression",
    [
        "alpha >= 2 & alpha <= 4",
        "(alpha < 2 | alpha > 4) & ~(desig == 'drop')",
        "desig in ['low', 'special'] | ~(alpha == 4)",
        "(alpha in [1, 3, 5] & desig not in ['drop']) | desig == 'special'",
    ],
)
@pytest.mark.parametrize("filter_per_file", [True, False])
def test_scaled_expression_matches_pqfilt(
    tmp_path: Path, expression: str, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    source = _expression_data(include_missing=False)
    _write_expression_file(path, include_missing=False)
    expected = pqfilt_filter_df(source, expression)[["desig", "alpha"]]

    loaded = load_compact_parq_ephem(
        path,
        dtypes=EXPRESSION_DTYPES,
        filters=expression,
        columns=["desig", "alpha"],
    )
    filtered = filter_ephem(
        path,
        dtypes=EXPRESSION_DTYPES,
        filters=expression,
        filter_per_file=filter_per_file,
        columns=["desig", "alpha"],
    )

    pd.testing.assert_frame_equal(loaded, expected)
    pd.testing.assert_frame_equal(filtered, expected)


@pytest.mark.parametrize("filter_per_file", [True, False])
def test_expression_and_legacy_kwargs_are_anded(
    tmp_path: Path, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path)

    result = filter_ephem(
        path,
        dtypes=EXPRESSION_DTYPES,
        filters="vmag > 10",
        filter_per_file=filter_per_file,
        columns=["desig"],
        desig="drop",
    )

    assert result["desig"].tolist() == ["drop"]


@pytest.mark.parametrize("filters", [None, []])
@pytest.mark.parametrize("filter_per_file", [True, False])
def test_empty_filters_are_noop(
    tmp_path: Path, filters: str | list | None, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path)

    result = filter_ephem(
        path,
        dtypes=EXPRESSION_DTYPES,
        filters=filters,
        filter_per_file=filter_per_file,
        columns=["desig"],
    )

    loaded = load_compact_parq_ephem(
        path, dtypes=EXPRESSION_DTYPES, filters=filters, columns=["desig"]
    )
    expected = _expression_data()["desig"].tolist()
    assert result["desig"].tolist() == expected
    assert loaded["desig"].tolist() == expected


@pytest.mark.parametrize("filters", [0, False])
def test_invalid_scalar_filters_raise_type_error(
    tmp_path: Path, filters: int | bool
) -> None:
    """Reject scalar values that do not describe a supported filter."""
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path)

    with pytest.raises(TypeError, match="filters must be"):
        load_compact_parq_ephem(path, dtypes=EXPRESSION_DTYPES, filters=filters)
    with pytest.raises(TypeError, match="filters must be"):
        filter_ephem(path, dtypes=EXPRESSION_DTYPES, filters=filters)


@pytest.mark.parametrize(
    "filter_text, expected",
    [
        ("vmag is null", ["null", "nan"]),
        ("vmag is not null", ["valid"]),
    ],
)
@pytest.mark.parametrize("filter_per_file", [True, False])
def test_float_arrow_null_and_nan_have_logical_missingness(
    tmp_path: Path,
    filter_text: str,
    expected: list[str],
    filter_per_file: bool,
) -> None:
    path = tmp_path / "typed_nulls.parquet"
    pq.write_table(
        pa.table(
            {
                "desig": pa.array(["null", "nan", "valid"]),
                "vmag*1": pa.array([None, np.nan, 5.0], type=pa.float32()),
            }
        ),
        path,
    )
    dtypes = {"vmag": (1, "float32", 0, "float64")}

    loaded = load_compact_parq_ephem(
        path, dtypes=dtypes, filters=filter_text, columns=["desig"]
    )
    filtered = filter_ephem(
        path,
        dtypes=dtypes,
        filters=filter_text,
        filter_per_file=filter_per_file,
        columns=["desig"],
    )

    assert loaded["desig"].tolist() == expected
    assert filtered["desig"].tolist() == expected


@pytest.mark.parametrize(
    "filter_text, expected_designations, expected_values",
    [
        ("value > -1", ["zero", "two"], [0, 2]),
        ("~(value < 2)", ["two"], [2]),
        ("value is null", ["missing"], [0]),
        ("value is not null", ["zero", "two"], [0, 2]),
    ],
)
@pytest.mark.parametrize("filter_per_file", [True, False])
def test_integer_output_sentinel_filter_parity(
    tmp_path: Path,
    filter_text: str,
    expected_designations: list[str],
    expected_values: list[int],
    filter_per_file: bool,
) -> None:
    path = tmp_path / "integer_output.parquet"
    dtypes = {"value": (1, "int16", -32768, "int64")}
    compact_ephem_parq_cols(
        pd.DataFrame(
            {
                "desig": ["missing", "zero", "two"],
                "value": [np.nan, 0.0, 2.0],
            }
        ),
        dtypes=dtypes,
    ).to_parquet(path)

    projected = filter_ephem(
        path,
        dtypes=dtypes,
        filters=filter_text,
        filter_per_file=filter_per_file,
        columns=["desig"],
    )
    full = filter_ephem(
        path,
        dtypes=dtypes,
        filters=filter_text,
        filter_per_file=filter_per_file,
    )

    assert projected["desig"].tolist() == expected_designations
    assert full["desig"].tolist() == expected_designations
    assert full["value"].dtype == np.dtype("int64")
    assert full["value"].tolist() == expected_values


def test_no_per_file_coordinate_and_scalar_expression(tmp_path: Path) -> None:
    path = tmp_path / "coordinate_expression.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame(
            {
                "desig": ["north", "south", "bright", "other"],
                "ra": [10.0, 190.0, 10.0, 190.0],
                "dec": [45.0, -45.0, 45.0, -45.0],
                "alpha": [1.0, 2.0, 3.0, 4.0],
            }
        ),
        nside=2**8,
    ).to_parquet(path)

    result = filter_ephem(
        path,
        filter_per_file=False,
        filters="(dec > 0 & ra < 20) | ~(alpha == 4)",
        columns=["desig"],
    )

    assert result["desig"].tolist() == ["north", "south", "bright"]


def test_full_output_column_order_matches_across_filter_modes(tmp_path: Path) -> None:
    dtypes = {
        **EPH_DTYPES_BASE,
        "value": (1, "int16", -32768, "int64"),
    }
    frames = [
        pd.DataFrame(
            {
                "desig": ["first-low", "first-match"],
                "value": [0.0, 2.0],
                "alpha": [1.0, 2.0],
                "ra": [10.0, 190.0],
                "dec": [45.0, -45.0],
            }
        ),
        pd.DataFrame(
            {
                "desig": ["second-match", "second-high"],
                "value": [3.0, 4.0],
                "alpha": [3.0, 4.0],
                "ra": [20.0, 200.0],
                "dec": [30.0, -30.0],
            }
        ),
    ]
    paths = []
    for index, frame in enumerate(frames):
        path = tmp_path / f"ephemeris-{index}.parquet"
        compact_ephem_parq_cols(frame, dtypes=dtypes, nside=2**8).to_parquet(path)
        paths.append(path)

    filtered_per_file = filter_ephem(
        paths,
        dtypes=dtypes,
        filters="value >= 2 & alpha > 1",
        filter_per_file=True,
    )
    filtered_all = filter_ephem(
        paths,
        dtypes=dtypes,
        filters="value >= 2 & alpha > 1",
        filter_per_file=False,
    )

    pd.testing.assert_frame_equal(filtered_per_file, filtered_all)
    assert filtered_per_file["desig"].tolist() == [
        "first-match",
        "second-match",
        "second-high",
    ]


def test_no_filter_heterogeneous_schemas_preserve_full_output_parity(
    tmp_path: Path,
) -> None:
    dtypes = {
        "value": (1, "float32", 0, "float64"),
        "other": (1, "int16", -32768, "int64"),
    }
    first = tmp_path / "first.parquet"
    second = tmp_path / "second.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame({"id": ["a", "b"], "value": [1.5, np.nan]}),
        dtypes=dtypes,
    ).to_parquet(first)
    compact_ephem_parq_cols(
        pd.DataFrame({"id": ["c", "d"], "other": [np.nan, 2.0]}),
        dtypes=dtypes,
    ).to_parquet(second)

    filtered_per_file = filter_ephem(
        [first, second], dtypes=dtypes, filter_per_file=True
    )
    filtered_all = filter_ephem([first, second], dtypes=dtypes, filter_per_file=False)

    expected = pd.DataFrame(
        {
            "id": ["a", "b", "c", "d"],
            "value": [1.5, np.nan, np.nan, np.nan],
            "other": [np.nan, np.nan, 0.0, 2.0],
        }
    )
    pd.testing.assert_frame_equal(filtered_per_file, expected)
    pd.testing.assert_frame_equal(filtered_all, expected)
    pd.testing.assert_frame_equal(filtered_per_file, filtered_all)


def test_no_per_file_scaled_integer_boundary_matches_unfiltered_load(
    tmp_path: Path,
) -> None:
    dtypes = {"value": (360, "int16", -32768, "float64")}
    path = tmp_path / "scaled_boundary.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame({"id": ["edge"], "value": [-0.275]}),
        dtypes=dtypes,
    ).to_parquet(path)

    loaded = load_compact_parq_ephem(path, dtypes=dtypes)
    filtered = filter_ephem(
        path,
        dtypes=dtypes,
        filter_per_file=False,
        filters="value == -0.275",
    )

    pd.testing.assert_frame_equal(filtered, loaded)


def test_empty_dnf_group_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "ephemeris.parquet"
    _write_expression_file(path)

    with pytest.raises(ValueError):
        load_compact_parq_ephem(path, dtypes=EXPRESSION_DTYPES, filters=[[]])
    with pytest.raises(ValueError):
        filter_ephem(
            path,
            dtypes=EXPRESSION_DTYPES,
            filters=[[]],
            filter_per_file=False,
        )
