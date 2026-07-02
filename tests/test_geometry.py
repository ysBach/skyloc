"""Tests for pure geometry helpers."""

import numpy as np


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
