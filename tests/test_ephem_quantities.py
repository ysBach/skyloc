"""Tests for numeric ephemeris discovery and Horizons column retention."""

import numpy as np
import pandas as pd
import pytest
from astropy import units as u
from astropy.table import MaskedColumn, Table
from click.testing import CliRunner

from skyloc.cli.plot_ephem import _build_default_axis_configs, ephem2plotly_cli
from skyloc.cli.query_horizons import _astropy_column_values, _build_axis_configs
from skyloc.cli.query_horizons import (
    _default_axis_configs as _default_horizons_axis_configs,
)
from skyloc.cli.query_horizons import _preserve_horizons_columns, query_horizons_cli
from skyloc.ioutils.ephemeris import (
    EPH_DTYPES_BASE,
    compact_ephem_parq_cols,
    parse_compact_ephem,
)
from skyloc.plotutils.ephem_columns import (
    build_extra_axis_configs,
    numeric_column_values,
)


def test_numeric_column_values_handles_nullable_and_masked_data():
    frame = pd.DataFrame(
        {"nullable": pd.Series([1, None, 3], dtype="Int64"), "text": ["1", "2", "3"]}
    )
    np.testing.assert_equal(
        numeric_column_values(frame, "nullable"), [1.0, np.nan, 3.0]
    )
    assert numeric_column_values(frame, "text") is None

    table = Table()
    table["masked"] = MaskedColumn([1.0, 2.0, 3.0], mask=[False, True, False])
    np.testing.assert_equal(numeric_column_values(table, "masked"), [1.0, np.nan, 3.0])


def test_extra_axes_cover_every_finite_numeric_column_and_keep_unknowns_separate():
    frame = pd.DataFrame(
        {
            "datetime_jd": [2460000.5],
            "target_id": [7],
            "shape*factor": [10],
            "physical_factor": [12.0],
            "image_hpidx_nested_8": [23],
            "flag": [True],
            "label": ["not numeric"],
            "mystery_a": [4.0],
            "mystery_b": [5.0],
            "RA": [30.0],
            "ra": [31.0],
            "vmag": [18.0],
        }
    )
    configs = build_extra_axis_configs(frame, configured_columns=("vmag",))
    all_cols = [col for config in configs.values() for col in config["cols"]]
    assert set(all_cols) == {
        "mystery_a",
        "mystery_b",
        "physical_factor",
        "RA",
        "ra",
    }
    assert configs["extra_right_ascension"]["title"] == "Right ascension [deg]"
    assert (
        configs["extra_astrometric_ra"]["title"] == "Astrometric right ascension [deg]"
    )
    assert configs["extra_mystery_a"]["title"] == "mystery_a"
    assert configs["extra_mystery_b"]["title"] == "mystery_b"
    assert configs["extra_physical_factor"]["title"] == "physical_factor"
    assert all(config["initially_hidden"] for config in configs.values())
    assert all(config["_auto_extra"] for config in configs.values())
    assert numeric_column_values({"empty": [np.nan, np.inf]}, "empty") is not None
    assert "extra_empty" not in build_extra_axis_configs({"empty": [np.nan, np.inf]})


def test_coordinate_frames_get_distinct_descriptive_axes():
    frame = pd.DataFrame(
        {
            "ra": [1.0],
            "RA": [2.0],
            "RA_app": [3.0],
            "dec": [4.0],
            "DEC": [5.0],
            "DEC_app": [6.0],
            "EclLon": [7.0],
            "EclLat": [8.0],
            "ObsEclLon": [9.0],
            "ObsEclLat": [10.0],
            "GlxLon": [11.0],
            "GlxLat": [12.0],
        }
    )
    configs = build_extra_axis_configs(frame)
    assert configs["extra_right_ascension"]["title"] == "Right ascension [deg]"
    assert (
        configs["extra_astrometric_ra"]["title"] == "Astrometric right ascension [deg]"
    )
    assert configs["extra_apparent_ra"]["title"] == "Apparent right ascension [deg]"
    assert configs["extra_declination"]["title"] == "Declination [deg]"
    assert configs["extra_astrometric_dec"]["title"] == "Astrometric declination [deg]"
    assert configs["extra_apparent_dec"]["title"] == "Apparent declination [deg]"
    assert (
        configs["extra_hel_ecl_lon"]["title"] == "Heliocentric ecliptic longitude [deg]"
    )
    assert configs["extra_obs_ecl_lon"]["title"] == "Observer ecliptic longitude [deg]"
    assert configs["extra_gal_lon"]["title"] == "Galactic longitude [deg]"


def test_partial_curated_pairs_keep_column_specific_names_and_styles():
    configs = _build_default_axis_configs(
        pd.DataFrame({"r_obs": [1.0], "dec_rate": [0.1], "glx_lat": [2.0]})
    )
    assert configs["dist"]["names"] == ("r_obs",)
    assert configs["dist"]["color"] == ("#ff7f0e",)
    assert configs["rates"]["names"] == ("dec_rate",)
    assert configs["rates"]["color"] == ("#bcbd22",)
    assert configs["latitude"]["names"] == ("glx_lat",)


def test_angle_visibility_and_magnitude_inversion_follow_quantity_identity():
    configs = _default_horizons_axis_configs(
        pd.DataFrame({"elong": [50.0], "Tmag": [10.0], "Nmag": [11.0]})
    )
    assert configs["angle"]["initially_hidden"] == (True,)
    extra = build_extra_axis_configs(
        pd.DataFrame({"Tmag": [10.0], "Nmag": [11.0]}), configured_columns=()
    )
    assert extra["extra_total_magnitude"]["invert"] is True
    assert extra["extra_nuclear_magnitude"]["invert"] is True


def test_known_horizons_masked_quantity_conversion_keeps_gaps():
    table = Table()
    table["elong"] = MaskedColumn(
        [10.0, 20.0, 30.0], mask=[False, True, False], unit=u.deg
    )
    values = _astropy_column_values(table["elong"], u.deg)
    np.testing.assert_equal(values, [10.0, np.nan, 30.0])


def test_horizons_raw_fields_and_unit_metadata_survive_compaction_and_parquet(tmp_path):
    raw = Table()
    raw["alpha_true"] = [20.0, 21.0] * u.deg
    raw["alpha"] = [19.5, 20.5] * u.deg
    raw["RA_rate"] = [60.0, 120.0] * (u.arcsec / u.hour)
    raw["DEC_rate"] = [-30.0, -60.0] * (u.arcsec / u.hour)
    raw["elong"] = [40.0, 41.0] * u.deg
    raw["quality"] = MaskedColumn(["good", "bad"], mask=[False, True])
    raw["new_quantity"] = [2.0, 3.0] * u.km
    normalized = pd.DataFrame(
        {
            "alpha": [20.0, 21.0],
            "racosdec_rate": [1.0, 2.0],
            "dec_rate": [-0.5, -1.0],
            "elong": [40.0, 41.0],
        }
    )

    enriched = _preserve_horizons_columns(raw, normalized)
    assert enriched["alpha"].tolist() == [20.0, 21.0]
    assert enriched["horizons_alpha"].tolist() == [19.5, 20.5]
    assert enriched["horizons_RA_rate"].tolist() == [60.0, 120.0]
    assert enriched["horizons_DEC_rate"].tolist() == [-30.0, -60.0]
    assert "horizons_elong" not in enriched
    assert enriched.attrs["ephem_column_units"]["horizons_RA_rate"] == "arcsec / h"
    assert enriched.attrs["ephem_column_units"]["racosdec_rate"] == "arcsec/min"
    assert enriched.attrs["ephem_column_units"]["dec_rate"] == "arcsec/min"
    assert enriched.attrs["ephem_column_units"]["new_quantity"] == "km"
    assert "quality" in enriched

    compacted = compact_ephem_parq_cols(enriched, dtypes=EPH_DTYPES_BASE)
    compacted.attrs.update(enriched.attrs)
    decompressed = parse_compact_ephem(compacted, dtypes=EPH_DTYPES_BASE)
    assert (
        decompressed.attrs["ephem_column_units"] == enriched.attrs["ephem_column_units"]
    )
    assert (
        decompressed.attrs["ephem_column_descriptions"]
        == enriched.attrs["ephem_column_descriptions"]
    )
    output = tmp_path / "enriched.parquet"
    compacted.to_parquet(output)
    restored = pd.read_parquet(output)
    assert restored["horizons_alpha"].tolist() == [19.5, 20.5]
    assert restored["horizons_RA_rate"].tolist() == [60.0, 120.0]
    assert restored.attrs["ephem_column_units"]["horizons_RA_rate"] == "arcsec / h"
    assert restored.attrs["ephem_column_descriptions"]["horizons_alpha"].startswith(
        "Raw Horizons alpha"
    )
    assert restored["quality"].iloc[0] == "good"
    assert pd.isna(restored["quality"].iloc[1])


def test_query_cli_passes_quantities_and_saves_raw_fields_after_compaction(
    monkeypatch, tmp_path
):
    import skyloc.jplhorizons

    raw = Table()
    raw["datetime_jd"] = [2460000.5, 2460001.5] * u.day
    raw["alpha_true"] = [20.0, 21.0] * u.deg
    raw["alpha"] = [19.0, 20.0] * u.deg
    raw["RA_rate"] = [60.0, 120.0] * (u.arcsec / u.hour)
    raw["experiment"] = [4.0, 5.0] * u.km
    calls = []

    def fake_horizons_quick(**kwargs):
        calls.append(kwargs)
        return raw, pd.DataFrame(
            {
                "jd_utc": [2460000.5, 2460001.5],
                "alpha": [20.0, 21.0],
                "racosdec_rate": [1.0, 2.0],
            }
        )

    monkeypatch.setattr(skyloc.jplhorizons, "horizons_quick", fake_horizons_quick)
    output = tmp_path / "query.parquet"
    result = CliRunner().invoke(
        query_horizons_cli,
        [
            "Ceres",
            "-o",
            str(output),
            "--epochs",
            "2460000.5,2460001.5",
            "--quantities",
            "1,2,43",
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls[0]["quantities"] == "1,2,43"
    saved = pd.read_parquet(output)
    assert saved["horizons_alpha"].tolist() == [19.0, 20.0]
    assert saved["horizons_RA_rate"].tolist() == [60.0, 120.0]
    assert saved["experiment"].tolist() == [4.0, 5.0]
    assert saved.attrs["ephem_column_units"]["horizons_RA_rate"] == "arcsec / h"
    assert saved.attrs["ephem_column_units"]["experiment"] == "km"

    default_output = tmp_path / "query-default.parquet"
    default_result = CliRunner().invoke(
        query_horizons_cli,
        [
            "Ceres",
            "-o",
            str(default_output),
            "--epochs",
            "2460000.5,2460001.5",
            "--no-compact",
        ],
    )
    assert default_result.exit_code == 0, default_result.output
    assert "quantities" not in calls[1]


def test_ephem2plotly_cli_applies_html_title(tmp_path):
    pytest.importorskip("plotly")
    source = tmp_path / "input.parquet"
    output = tmp_path / "plot.html"
    pd.DataFrame(
        {
            "jd_utc": [2460000.5, 2460001.5],
            "vmag": [12.0, 12.1],
            "unlisted_quantity": [1.0, 2.0],
        }
    ).to_parquet(source)

    result = CliRunner().invoke(
        ephem2plotly_cli,
        [str(source), "--output", str(output), "--title", "Ceres ephemeris"],
    )

    assert result.exit_code == 0, result.output
    assert "<title>Ceres ephemeris</title>" in output.read_text()


def test_query_horizons_plot_shows_extra_axes_when_no_default_axis_applies():
    # Given: only rate columns, as from ``--quantities 3``
    frame = pd.DataFrame(
        {
            "jd_utc": [2460000.5, 2460001.5],
            "racosdec_rate": [1.0, 2.0],
            "dec_rate": [-0.5, -1.0],
        }
    )

    # When
    configs = _build_axis_configs(frame)

    # Then
    assert configs
    assert any(not config.get("initially_hidden") for config in configs.values())
    assert next(iter(configs.values()))["side"] == "left"


def test_query_horizons_plot_keeps_extra_axes_hidden_with_default_axes():
    # Given
    frame = pd.DataFrame(
        {
            "jd_utc": [2460000.5, 2460001.5],
            "vmag": [15.0, 15.1],
            "new_quantity": [2.0, 3.0],
        }
    )

    # When
    configs = _build_axis_configs(frame)

    # Then
    extra = [cfg for cfg in configs.values() if cfg.get("_auto_extra")]
    assert extra
    assert all(cfg["initially_hidden"] for cfg in extra)
