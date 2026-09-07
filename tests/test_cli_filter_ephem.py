"""Regression tests for CLI filter semantics."""

from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from skyloc.cli.filter_ephem import filter_ephem_cli
from skyloc.ioutils.ephemeris import compact_ephem_parq_cols


@pytest.mark.parametrize(
    "filters",
    [
        ["-f", "vmag > 10 & vmag < 20"],
        ["-f", "vmag > 10", "-f", "vmag < 20"],
    ],
)
def test_repeated_column_conditions_are_combined(
    tmp_path: Path, filters: list[str]
) -> None:
    source = tmp_path / "ephemeris.parquet"
    output = tmp_path / "filtered.parquet"
    compact_ephem_parq_cols(pd.DataFrame({"vmag": [5.0, 15.0, 25.0]})).to_parquet(
        source
    )

    result = CliRunner().invoke(
        filter_ephem_cli, [str(source), *filters, "-o", str(output)]
    )

    assert result.exit_code == 0, result.output
    assert pd.read_parquet(output)["vmag"].tolist() == [15.0]


def test_distinct_column_conditions_are_combined(tmp_path: Path) -> None:
    source = tmp_path / "ephemeris.parquet"
    output = tmp_path / "filtered.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame({"desig": ["1", "2", "3"], "vmag": [5.0, 15.0, 25.0]})
    ).to_parquet(source)

    result = CliRunner().invoke(
        filter_ephem_cli,
        [str(source), "-f", "vmag < 20", "-f", "desig == '2'", "-o", str(output)],
    )

    assert result.exit_code == 0, result.output
    assert pd.read_parquet(output)["desig"].tolist() == ["2"]


@pytest.mark.parametrize(
    "expression, expected",
    [
        (
            "(vmag > 10 & vmag < 20) | desig == 'special'",
            ["mid", "drop", "special"],
        ),
        ("~(desig == 'drop')", ["missing", "low", "mid", "high", "special"]),
        ("~(vmag < 20)", ["high"]),
    ],
)
@pytest.mark.parametrize("per_file", [True, False])
def test_cli_preserves_full_filter_expressions(
    tmp_path: Path,
    expression: str,
    expected: list[str],
    per_file: bool,
) -> None:
    source = tmp_path / "ephemeris.parquet"
    output = tmp_path / "filtered.parquet"
    compact_ephem_parq_cols(
        pd.DataFrame(
            {
                "desig": ["missing", "low", "mid", "high", "drop", "special"],
                "vmag": [float("nan"), 5.0, 12.0, 25.0, 15.0, 5.0],
            }
        )
    ).to_parquet(source)

    args = [str(source), "-f", expression, "-o", str(output)]
    if not per_file:
        args.append("--no-per-file")
    result = CliRunner().invoke(filter_ephem_cli, args)

    assert result.exit_code == 0, result.output
    assert pd.read_parquet(output)["desig"].tolist() == expected
