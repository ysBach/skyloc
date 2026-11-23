"""Frame rotation helpers for plain Cartesian vectors."""

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["ecl2eq", "eq2ecl", "eq2gal", "gal2eq"]

# IAU 1976 mean obliquity of the ecliptic at J2000.0, 84381.448 arcsec. SPICE
# uses this value for its ECLIPJ2000 frame (NAIF frames.req).
_ECL_OBLIQUITY_DEG = 84381.448 / 3600
_COS_EPS = np.cos(np.deg2rad(_ECL_OBLIQUITY_DEG))
_SIN_EPS = np.sin(np.deg2rad(_ECL_OBLIQUITY_DEG))

_R_ECL2EQ = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, _COS_EPS, -_SIN_EPS],
        [0.0, _SIN_EPS, _COS_EPS],
    ]
)
_R_EQ2ECL = _R_ECL2EQ.T

# Equatorial J2000 -> galactic, IAU 1958 / Hipparcos J2000 matrix.
_R_EQ2GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
    ]
)


def ecl2eq(xyz: ArrayLike) -> np.ndarray:
    """Rotate ecliptic J2000 Cartesian coordinates to equatorial J2000.

    Applies the IAU 1976 mean obliquity rotation, 84381.448 arcsec
    around the x-axis. The operation preserves input units.

    Parameters
    ----------
    xyz : array_like, shape (..., 3)
        Cartesian coordinates in the ecliptic J2000 frame.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Coordinates in the equatorial J2000 frame.
    """
    xyz = np.asarray(xyz, dtype=float)
    return xyz @ _R_ECL2EQ.T


def eq2ecl(xyz: ArrayLike) -> np.ndarray:
    """Rotate equatorial J2000 Cartesian coordinates to ecliptic J2000.

    Parameters
    ----------
    xyz : array_like, shape (..., 3)
        Cartesian coordinates in the equatorial J2000 frame.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Coordinates in the ecliptic J2000 frame.
    """
    xyz = np.asarray(xyz, dtype=float)
    return xyz @ _R_EQ2ECL.T


def eq2gal(xyz: ArrayLike) -> np.ndarray:
    """Rotate equatorial J2000 Cartesian coordinates to galactic.

    Parameters
    ----------
    xyz : array_like, shape (..., 3)
        Cartesian coordinates in the equatorial J2000 frame.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Coordinates in the galactic frame.
    """
    xyz = np.asarray(xyz, dtype=float)
    return xyz @ _R_EQ2GAL.T


def gal2eq(xyz: ArrayLike) -> np.ndarray:
    """Rotate galactic Cartesian coordinates to equatorial J2000.

    Parameters
    ----------
    xyz : array_like, shape (..., 3)
        Cartesian coordinates in the galactic frame.

    Returns
    -------
    np.ndarray, shape (..., 3)
        Coordinates in the equatorial J2000 frame.
    """
    xyz = np.asarray(xyz, dtype=float)
    return xyz @ _R_EQ2GAL
