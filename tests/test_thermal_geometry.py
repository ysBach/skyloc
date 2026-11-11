"""Observer local-hour angles and opt-in IAU asteroid spin models."""

import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

from skyloc.geometry import IAU_ASTEROID_SPINS, IAUSpin, Pole, calc_subpoints


@pytest.mark.parametrize("wdot", [90.0, -90.0])
@pytest.mark.parametrize("w0", [0.0, 47.0])
def test_hour_angle_wraps_in_the_direction_of_rotation(wdot: float, w0: float) -> None:
    """The same viewing geometry changes morning/afternoon with rotation sense."""
    spin = IAUSpin(Pole(0.0, 0.0, "equatorial"), w0, wdot, 2451545.0)
    sun_angles = np.deg2rad([350.0, 10.0, 0.0, 0.0])
    observer_angles = np.deg2rad([10.0, 350.0, 180.0, 0.0])
    sun = np.column_stack([np.zeros(4), np.cos(sun_angles), np.sin(sun_angles)])
    observer = np.column_stack(
        [np.zeros(4), np.cos(observer_angles), np.sin(observer_angles)]
    )
    subpoints = calc_subpoints(sun, observer, spin, times=2451545.0, frame="equatorial")

    expected = [20.0, -20.0, -180.0, 0.0]
    if wdot < 0.0:
        expected = [-20.0, 20.0, -180.0, 0.0]
    np.testing.assert_allclose(subpoints["dhour_obs"], expected, atol=1e-12)
    assert subpoints["dhour_obs"].dtype == np.float64


@pytest.mark.parametrize("wdot", [90.0, -90.0])
def test_fixed_surface_hour_angle_increases_with_time(wdot: float) -> None:
    """A fixed facet progresses from noon to afternoon for either spin sense."""
    spin = IAUSpin(Pole(0.0, 0.0, "equatorial"), 0.0, wdot, 2451545.0)
    times = np.array([2451545.0, 2451545.25])
    x_axis, _, _ = spin.axes_equatorial(times)
    subpoints = calc_subpoints(
        [[0.0, 1.0, 0.0]] * 2,
        x_axis,
        spin,
        times=times,
        frame="equatorial",
    )

    np.testing.assert_allclose(subpoints["dhour_obs"], [0.0, 22.5], atol=1e-12)


def test_zero_rotation_preserves_longitudes_but_has_no_rotational_hour() -> None:
    """A stationary prime meridian defines longitude without rotational time."""
    spin = IAUSpin(Pole(0.0, 0.0, "equatorial"), 0.0, 0.0, 2451545.0)
    subpoints = calc_subpoints(
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        spin,
        times=2451545.0,
        frame="equatorial",
    )

    np.testing.assert_array_equal(subpoints["subsol_lon"], [0.0])
    np.testing.assert_array_equal(subpoints["subobs_lon"], [90.0])
    assert np.isnan(subpoints["dhour_obs"]).all()


@pytest.mark.parametrize("pole_on", ["sun", "observer"])
@pytest.mark.parametrize("pole_sign", [-1.0, 1.0])
def test_exact_zero_transverse_projection_has_no_hour_angle(
    pole_on: str, pole_sign: float
) -> None:
    """An exactly polar source has no azimuth about the supplied axis."""
    spin = IAUSpin(Pole(0.0, 0.0, "equatorial"), 0.0, 90.0, 2451545.0)
    sun = [0.0, 1.0, 0.0]
    observer = [0.0, 0.0, 1.0]
    if pole_on == "sun":
        sun = [pole_sign, 0.0, 0.0]
    else:
        observer = [pole_sign, 0.0, 0.0]
    subpoints = calc_subpoints(sun, observer, spin, times=2451545.0, frame="equatorial")

    assert np.isnan(subpoints["dhour_obs"]).all()


def test_tiny_nonzero_transverse_projections_keep_their_hour_angle() -> None:
    """Finite azimuth survives even when latitude rounds to 90 degrees."""
    spin = IAUSpin(Pole(0.0, 0.0, "equatorial"), 0.0, 90.0, 2451545.0)
    subpoints = calc_subpoints(
        [1.0, 1e-300, 0.0],
        [1.0, 0.0, 1e-300],
        spin,
        times=2451545.0,
        frame="equatorial",
    )

    np.testing.assert_array_equal(subpoints["subsol_lat"], [90.0])
    np.testing.assert_array_equal(subpoints["dhour_obs"], [90.0])


def test_hour_angle_folds_rounded_positive_midnight_to_negative_midnight() -> None:
    """The midnight endpoint stays in the promised half-open interval."""
    spin = IAUSpin(Pole(0.0, 90.0, "equatorial"), 0.0, 1.0, 2451545.0)
    subpoints = calc_subpoints(
        [5e-16, -1.0, 0.0],
        [0.0, 1.0, 0.0],
        spin,
        times=2451545.0,
        frame="equatorial",
    )

    assert subpoints["subsol_lon"][0] > 180.0
    np.testing.assert_array_equal(subpoints["dhour_obs"], [-180.0])


@pytest.mark.parametrize("model_type", [Pole, IAUSpin])
def test_pole_and_incomplete_spin_return_the_latitude_only_contract(
    model_type: type,
) -> None:
    """Models without a complete meridian retain their latitude-only outputs."""
    pole = Pole(0.0, 0.0, "equatorial")
    body = pole if model_type is Pole else IAUSpin(pole)
    subpoints = calc_subpoints(
        [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], body, frame="equatorial"
    )

    assert set(subpoints) == {"subsol_lat", "subobs_lat"}
    np.testing.assert_array_equal(subpoints["subsol_lat"], [0.0])
    np.testing.assert_array_equal(subpoints["subobs_lat"], [90.0])


@pytest.mark.parametrize(
    "name, pole_ra, pole_dec, w0, wdot",
    [
        ("ceres", 291.418, 66.764, 170.650, 952.1532),
        ("vesta", 309.031, 42.235, 285.39, 1617.3329428),
    ],
)
def test_asteroid_models_follow_pck00011_at_j2000_and_one_day_later(
    name: str, pole_ra: float, pole_dec: float, w0: float, wdot: float
) -> None:
    """The opt-in models use the cited IAU pole, meridian, and TDB epoch."""
    spin = IAU_ASTEROID_SPINS[name]

    assert spin.pole == Pole(pole_ra, pole_dec, "equatorial")
    assert spin.t0 == 2451545.0
    np.testing.assert_allclose(
        spin.w([2451545.0, 2451546.0]),
        [w0, (w0 + wdot) % 360.0],
        atol=1e-12,
    )
    axes = np.stack(spin.axes_equatorial([2451545.0, 2451546.0]), axis=-1)
    np.testing.assert_allclose(
        np.swapaxes(axes, -1, -2) @ axes,
        np.broadcast_to(np.eye(3), axes.shape),
        atol=1e-14,
    )
    np.testing.assert_allclose(np.linalg.det(axes), 1.0, atol=1e-14)


def test_asteroid_models_cannot_be_mutated() -> None:
    """Spin models and their poles retain the fixed reference values."""
    spin = IAU_ASTEROID_SPINS["ceres"]
    with pytest.raises(FrozenInstanceError):
        spin.wdot = 0.0
    with pytest.raises(FrozenInstanceError):
        spin.pole.lat = 0.0


@pytest.mark.parametrize("name", ["ceres", "vesta"])
def test_asteroid_axes_match_supplied_naif_pck(name: str) -> None:
    """Compare the models with CSPICE when a reference PCK is supplied."""
    import spiceypy as sp

    pck_path = os.environ.get("SKYLOC_TEST_PCK")
    if pck_path is None:
        pytest.skip("Set SKYLOC_TEST_PCK to the reference pck00011.tpc path.")
    if not Path(pck_path).is_file():
        pytest.fail(f"SKYLOC_TEST_PCK is not a file: {pck_path}")
    times = np.array([2451545.0, 2461041.0, 2461314.0])
    axes = np.stack(IAU_ASTEROID_SPINS[name].axes_equatorial(times), axis=-1)
    sp.furnsh(pck_path)
    try:
        reference = np.stack(
            [
                sp.pxform(
                    f"IAU_{name.upper()}", "J2000", float((jd - 2451545.0) * 86400.0)
                )
                for jd in times
            ]
        )
    finally:
        sp.unload(pck_path)
    # W accumulates ~4e4 radians by 2026; allow its float64 rounding error.
    np.testing.assert_allclose(axes, reference, rtol=0, atol=3e-11)
