"""Storage and filtering contracts for compact ephemerides."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from skyloc.ioutils.ephemeris import (
    EPH_DTYPES_BASE,
    compact_ephem_parq_cols,
    filter_ephem,
    load_compact_parq_ephem,
    parse_compact_ephem,
)


@pytest.mark.parametrize("factor", [1, 10])
@pytest.mark.parametrize("stored_dtype", ["float32", "int16"])
def test_missing_and_zero_roundtrip(factor: int, stored_dtype: str) -> None:
    dtypes = {"value": (factor, stored_dtype, 32767, "float64")}
    original = pd.DataFrame({"value": [np.nan, 0.0, -2.0, 3.0]})
    result = parse_compact_ephem(compact_ephem_parq_cols(original, dtypes), dtypes)
    np.testing.assert_allclose(result["value"], original["value"], equal_nan=True)


def test_integer_storage_rounds_to_nearest() -> None:
    """Angles round to the nearest stored step, within the documented precision."""
    original = pd.DataFrame(
        {"alpha": [42.0 + 9.9 / 3600], "sky_motion_pa": [-30.0 - 19.9 / 3600]}
    )
    result = parse_compact_ephem(compact_ephem_parq_cols(original), EPH_DTYPES_BASE)
    np.testing.assert_allclose(
        result["alpha"], original["alpha"], rtol=0, atol=5 / 3600
    )
    np.testing.assert_allclose(
        result["sky_motion_pa"], original["sky_motion_pa"], rtol=0, atol=10 / 3600
    )


def test_float_storage_preserves_zero_even_when_legacy_sentinel_is_zero() -> None:
    dtypes = {"value": (10, "float32", 0, "float64")}
    result = parse_compact_ephem(
        compact_ephem_parq_cols(pd.DataFrame({"value": [np.nan, 0.0]}), dtypes), dtypes
    )
    np.testing.assert_allclose(result["value"], [np.nan, 0.0], equal_nan=True)


def test_unscaled_integer_decoding_preserves_precision() -> None:
    dtypes = {"value": (1, "int64", -1, "int64")}
    original = pd.DataFrame({"value": [2**53 + 1, 2**53 + 3]}, dtype="int64")
    result = parse_compact_ephem(compact_ephem_parq_cols(original, dtypes), dtypes)
    pd.testing.assert_frame_equal(result, original)


@pytest.mark.parametrize("filter_per_file", [False, True])
def test_filter_runs_before_output_projection(
    tmp_path: Path, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame({"desig": ["missing", "bright", "faint"], "vmag": [np.nan, 0, 25]})
    ).to_parquet(path)
    result = filter_ephem(
        path, filter_per_file=filter_per_file, columns=["desig"], vmag=("<", 20)
    )
    assert result.to_dict("list") == {"desig": ["bright"]}


@pytest.mark.parametrize(
    "factor, stored_dtype, sentinel", [(1, "int16", 32767), (10, "float32", 0)]
)
@pytest.mark.parametrize("filter_per_file", [False, True])
@pytest.mark.parametrize("condition", [("!=", 2), ("not in", [2])])
def test_scaled_filters_keep_zero_and_exclude_missing(
    tmp_path: Path,
    factor: int,
    stored_dtype: str,
    sentinel: int,
    filter_per_file: bool,
    condition: tuple,
) -> None:
    dtypes = {"value": (factor, stored_dtype, sentinel, "float64")}
    path = tmp_path / "ephemeris.parquet"
    compact_ephem_parq_cols(pd.DataFrame({"value": [np.nan, 0.0, 2.0]}), dtypes).to_parquet(
        path
    )
    result = filter_ephem(
        path, dtypes=dtypes, filter_per_file=filter_per_file, value=condition
    )
    assert result["value"].tolist() == [0.0]


@pytest.mark.parametrize("filter_per_file", [False, True])
def test_membership_excludes_arrow_nulls_and_nan(
    tmp_path: Path, filter_per_file: bool
) -> None:
    path = tmp_path / "ephemeris.parquet"
    # Arrow can store a valid IEEE NaN separately from a masked null.
    pq.write_table(pa.table({"value": [None, np.nan, 0.0, 2.0]}), path)
    result = filter_ephem(
        path, dtypes={}, filter_per_file=filter_per_file, value=("not in", [2])
    )
    assert result["value"].tolist() == [0.0]


def test_missing_filter_value_can_match_another_or_group(tmp_path: Path) -> None:
    path = tmp_path / "ephemeris.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame(
            {
                "desig": ["neither", "other", "zero", "excluded"],
                "vmag": [np.nan, np.nan, 0.0, 2.0],
                "alpha": [50.0, 120.0, np.nan, 50.0],
            }
        )
    ).to_parquet(path)
    result = load_compact_parq_ephem(
        path,
        filters=[[("vmag", "not in", [2])], [("alpha", ">", 100)]],
        columns=["desig"],
    )
    assert result["desig"].tolist() == ["other", "zero"]


@pytest.mark.parametrize("filter_per_file", [False, True])
def test_no_matches_preserve_output_schema(tmp_path: Path, filter_per_file: bool) -> None:
    path = tmp_path / "ephemeris.parquet"
    compact_ephem_parq_cols(pd.DataFrame({"desig": ["faint"], "vmag": [25.0]})).to_parquet(
        path
    )
    result = filter_ephem(
        path, filter_per_file=filter_per_file, columns=["desig"], vmag=("<", 20)
    )
    assert result.empty
    assert result.columns.tolist() == ["desig"]


def test_missing_filter_column_is_an_error(tmp_path: Path) -> None:
    path = tmp_path / "ephemeris.parquet"
    pd.DataFrame({"desig": ["1"]}).to_parquet(path)
    with pytest.raises(RuntimeError, match="Filter columns missing.*vmag"):
        filter_ephem(path, filter_per_file=False, columns=["desig"], vmag=("<", 20))


def test_projected_coordinate_filter_uses_decoded_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "ephemeris.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame(
            {"desig": ["south", "north"], "ra": [10.0, 10.0], "dec": [-45.0, 45.0]}
        )
    ).to_parquet(path)
    result = filter_ephem(path, filter_per_file=False, columns=["desig"], dec=(">", 0))
    assert result.to_dict("list") == {"desig": ["north"]}
