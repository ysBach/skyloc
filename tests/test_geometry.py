"""Tests for pure geometry helpers."""

import numpy as np
import pytest


def test_ecliptic_equatorial_round_trip_preserves_vectors():
    """Ecliptic/equatorial rotations remain inverse rotations."""
    from skyloc.geometry.frames import ecl2eq, eq2ecl

    xyz = np.array(
        [
            [1.0, 0.5, 0.3],
            [-0.2, 0.7, -0.4],
            [0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_allclose(eq2ecl(ecl2eq(xyz)), xyz, rtol=1e-14, atol=1e-14)


def test_equatorial_galactic_round_trip_preserves_vectors():
    """Equatorial/galactic rotations remain inverse rotations."""
    from skyloc.geometry.frames import eq2gal, gal2eq

    xyz = np.array(
        [
            [1.0, 0.5, 0.3],
            [-0.2, 0.7, -0.4],
            [0.0, 0.0, 1.0],
        ]
    )

    np.testing.assert_allclose(gal2eq(eq2gal(xyz)), xyz, rtol=1e-14, atol=1e-14)


def test_pole_only_subpoints_return_latitudes_without_longitudes():
    """A pole-only model defines subpoint latitudes but not longitudes."""
    from skyloc.geometry import Pole, calc_subpoints

    pole = Pole(0.0, 90.0, frame="ecliptic")
    subpoints = calc_subpoints(
        object_to_sun=[[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        object_to_observer=[[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]],
        body=pole,
    )

    np.testing.assert_allclose(subpoints["subsol_lat"], [0.0, 90.0], atol=1e-12)
    np.testing.assert_allclose(subpoints["subobs_lat"], [0.0, -90.0], atol=1e-12)
    assert "subsol_lon" not in subpoints
    assert "subobs_lon" not in subpoints


def test_iau_spin_subpoints_follow_prime_meridian_and_rotation_rate():
    """Complete IAU spin state defines subpoint longitudes."""
    from skyloc.geometry import IAUSpin, Pole, calc_subpoints

    spin = IAUSpin(
        pole=Pole(0.0, 90.0, frame="equatorial"),
        w0=0.0,
        wdot=90.0,
        t0=10.0,
    )
    subpoints = calc_subpoints(
        object_to_sun=[[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]],
        object_to_observer=[[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        body=spin,
        times=[10.0, 11.0],
        frame="equatorial",
    )

    np.testing.assert_allclose(subpoints["subsol_lat"], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(subpoints["subobs_lat"], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(subpoints["subsol_lon"], [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(subpoints["subobs_lon"], [90.0, 90.0], atol=1e-12)


def test_incomplete_iau_spin_does_not_emit_longitudes():
    """Incomplete IAU spin state still behaves like a pole for latitudes."""
    from skyloc.geometry import IAUSpin, Pole, calc_subpoints

    spin = IAUSpin(pole=Pole(0.0, 90.0, frame="ecliptic"))
    subpoints = calc_subpoints(
        object_to_sun=[1.0, 0.0, 0.0],
        object_to_observer=[0.0, 0.0, 1.0],
        body=spin,
    )

    np.testing.assert_allclose(subpoints["subsol_lat"], [0.0], atol=1e-12)
    np.testing.assert_allclose(subpoints["subobs_lat"], [90.0], atol=1e-12)
    assert "subsol_lon" not in subpoints
    assert "subobs_lon" not in subpoints


def test_complete_iau_spin_requires_times_for_longitudes():
    """Longitudes require an epoch to evaluate ``W(t)``."""
    from skyloc.geometry import IAUSpin, Pole, calc_subpoints

    spin = IAUSpin(
        pole=Pole(0.0, 90.0, frame="equatorial"),
        w0=0.0,
        wdot=90.0,
        t0=10.0,
    )

    with pytest.raises(ValueError, match="times"):
        calc_subpoints(
            object_to_sun=[0.0, 1.0, 0.0],
            object_to_observer=[-1.0, 0.0, 0.0],
            body=spin,
        )
