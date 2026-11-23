"""Tests for the ``calc-ephem`` CLI."""

import pandas as pd
import pytest
from click.testing import CliRunner

import skyloc.cli.calc_ephem as calc_ephem_mod
from skyloc.cli._ephem_common import epoch_jds_from_range
from skyloc.cli.calc_ephem import calc_ephem_cli
from skyloc.geometry import IAUSpin, Pole


def test_calc_ephem_cli_passes_spin_to_ephemeris(tmp_path, monkeypatch):
    """Pole CLI options are converted to row-aligned spin models."""
    captured = {}

    def fake_calculate_local_ephemeris(
        objids,
        epoch_jds_tdb,
        location,
        *,
        include_asteroids=True,
        non_gravs=True,
        spins=None,
    ):
        captured["objids"] = objids
        captured["spins"] = spins
        return pd.DataFrame(
            {
                "desig": ["203"],
                "jd_tdb": [epoch_jds_tdb[0]],
                "jd_utc": [epoch_jds_tdb[0]],
                "ra": [1.0],
                "dec": [2.0],
            }
        )

    monkeypatch.setattr(
        calc_ephem_mod,
        "_calculate_local_ephemeris",
        fake_calculate_local_ephemeris,
    )
    output = tmp_path / "pompeja.parq"
    result = CliRunner().invoke(
        calc_ephem_cli,
        [
            "203",
            "-o",
            str(output),
            "--epochs",
            "2460000.5",
            "--spin-lon",
            "131.8",
            "--spin-lat",
            "40.8",
            "--no-compact",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["objids"] == ["203"]
    assert len(captured["spins"]) == 1
    assert isinstance(captured["spins"][0], Pole)
    assert captured["spins"][0].lon == 131.8
    assert captured["spins"][0].lat == 40.8
    assert captured["spins"][0].frame == "ecliptic"
    assert output.exists()


def test_calc_ephem_cli_spin_frame_shortcuts(tmp_path, monkeypatch):
    """Frame option accepts short forms 'ecl' and 'eq' and normalizes them."""
    captured = {}

    def fake_calculate_local_ephemeris(
        objids,
        epoch_jds_tdb,
        location,
        *,
        include_asteroids=True,
        non_gravs=True,
        spins=None,
    ):
        captured["spins"] = spins
        return pd.DataFrame(
            {
                "desig": ["203"],
                "jd_tdb": [epoch_jds_tdb[0]],
                "jd_utc": [epoch_jds_tdb[0]],
                "ra": [1.0],
                "dec": [2.0],
            }
        )

    monkeypatch.setattr(
        calc_ephem_mod,
        "_calculate_local_ephemeris",
        fake_calculate_local_ephemeris,
    )

    # Test 'ecl' shortcut
    result = CliRunner().invoke(
        calc_ephem_cli,
        [
            "203",
            "-o",
            str(tmp_path / "1.parq"),
            "--epochs",
            "2460000.5",
            "--spin-lon",
            "10.0",
            "--spin-lat",
            "20.0",
            "--spin-frame",
            "ecl",
            "--no-compact",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["spins"][0].frame == "ecliptic"

    # Test 'eq' shortcut
    result = CliRunner().invoke(
        calc_ephem_cli,
        [
            "203",
            "-o",
            str(tmp_path / "2.parq"),
            "--epochs",
            "2460000.5",
            "--spin-lon",
            "10.0",
            "--spin-lat",
            "20.0",
            "--spin-frame",
            "eq",
            "--no-compact",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured["spins"][0].frame == "equatorial"


def test_calc_ephem_cli_passes_iau_spin_to_ephemeris(tmp_path, monkeypatch):
    """Specifying prime meridian parameters passes an IAUSpin instance."""
    captured = {}

    def fake_calculate_local_ephemeris(
        objids,
        epoch_jds_tdb,
        location,
        *,
        include_asteroids=True,
        non_gravs=True,
        spins=None,
    ):
        captured["spins"] = spins
        return pd.DataFrame(
            {
                "desig": ["203"],
                "jd_tdb": [epoch_jds_tdb[0]],
                "jd_utc": [epoch_jds_tdb[0]],
                "ra": [1.0],
                "dec": [2.0],
            }
        )

    monkeypatch.setattr(
        calc_ephem_mod,
        "_calculate_local_ephemeris",
        fake_calculate_local_ephemeris,
    )
    output = tmp_path / "pompeja.parq"
    result = CliRunner().invoke(
        calc_ephem_cli,
        [
            "203",
            "-o",
            str(output),
            "--epochs",
            "2460000.5",
            "--spin-lon",
            "131.8",
            "--spin-lat",
            "40.8",
            "--spin-w0",
            "50.0",
            "--spin-wdot",
            "200.0",
            "--spin-t0",
            "2460000.0",
            "--no-compact",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(captured["spins"]) == 1
    spin_obj = captured["spins"][0]
    assert isinstance(spin_obj, IAUSpin)
    assert spin_obj.pole.lon == 131.8
    assert spin_obj.pole.lat == 40.8
    assert spin_obj.w0 == 50.0
    assert spin_obj.wdot == 200.0
    assert spin_obj.t0 == 2460000.0


def test_calc_ephem_cli_plot_uses_local_axis_defaults(tmp_path, monkeypatch):
    """The --plot path uses local ephemeris axis defaults."""
    captured = {}

    def fake_calculate_local_ephemeris(
        objids,
        epoch_jds_tdb,
        location,
        *,
        include_asteroids=True,
        non_gravs=True,
        spins=None,
    ):
        return pd.DataFrame(
            {
                "desig": ["203"],
                "jd_tdb": [epoch_jds_tdb[0]],
                "jd_utc": [epoch_jds_tdb[0]],
                "ra": [1.0],
                "dec": [2.0],
                "hel_ecl_lon": [3.0],
                "glx_lon": [4.0],
                "subsol_lat": [5.0],
            }
        )

    def fake_plot_ephemeris_plotly(times, dataframe, axis_configs, **kwargs):
        captured["axis_configs"] = axis_configs
        captured["output_html"] = kwargs["output_html"]

    monkeypatch.setattr(
        calc_ephem_mod,
        "_calculate_local_ephemeris",
        fake_calculate_local_ephemeris,
    )
    monkeypatch.setattr(
        calc_ephem_mod,
        "plot_ephemeris_plotly",
        fake_plot_ephemeris_plotly,
    )
    output = tmp_path / "pompeja.parq"
    plot_path = tmp_path / "pompeja.html"

    result = CliRunner().invoke(
        calc_ephem_cli,
        [
            "203",
            "-o",
            str(output),
            "--epochs",
            "2460000.5",
            "--spin-lon",
            "131.8",
            "--spin-lat",
            "40.8",
            "--no-compact",
            "--plot",
            str(plot_path),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "longitude" in captured["axis_configs"]
    assert "sub_lat" in captured["axis_configs"]
    assert captured["output_html"] == str(plot_path)


@pytest.mark.parametrize(
    ("stop", "step", "n_epochs"),
    [
        ("2025-01-01T00:00:10", "1s", 11),
        ("2025-01-01T01:00:00", "1s", 3601),
        ("2025-01-01T00:00:10.5", "1s", 11),
        ("2025-01-11T00:00:00", "1d", 11),
        ("2025-01-02T00:00:00", "1h", 25),
    ],
)
def test_epoch_jds_from_range_counts_inclusive_epochs(stop, step, n_epochs):
    """Every step from start up to and including stop is an epoch."""
    count, jds = epoch_jds_from_range("2025-01-01T00:00:00", stop, step)
    assert count == n_epochs
    assert len(jds) == n_epochs
