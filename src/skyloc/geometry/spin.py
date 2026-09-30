"""Spin-axis and IAU rotation helpers.

`IAU_ASTEROID_SPINS` contains opt-in Ceres and Vesta models from NAIF's
``pck00011.tpc`` (WGCCRE 2015, Archinal et al. 2018). Keys are lowercase
body names; poles are equatorial J2000 and rotation epochs are TDB JD.
These fixed models are independent of the kernels loaded by a caller.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .frames import ecl2eq, eq2ecl, eq2gal, gal2eq

__all__ = [
    "IAU_ASTEROID_SPINS",
    "IAUSpin",
    "Pole",
    "wrap180",
    "wrap360",
]

_VALID_FRAMES = {"ecliptic", "equatorial", "galactic"}


def _maybe_scalar(values):
    """Return Python scalar when a wrapped result came from scalar input."""
    if values.ndim == 0:
        return float(values)
    return values


def wrap360(angle):
    """Wrap angle(s) in degrees to the ``[0, 360)`` interval."""
    return _maybe_scalar(np.mod(np.asarray(angle, dtype=float), 360.0))


def wrap180(angle):
    """Wrap angle(s) in degrees to the ``[-180, 180)`` interval."""
    return _maybe_scalar(np.mod(np.asarray(angle, dtype=float) + 180.0, 360.0) - 180.0)


def _lonlat_to_vector(lon: float, lat: float) -> np.ndarray:
    lon_rad = np.deg2rad(lon)
    lat_rad = np.deg2rad(lat)
    cos_lat = np.cos(lat_rad)
    return np.array(
        [cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad)],
        dtype=float,
    )


def _vector_to_lonlat(xyz: np.ndarray) -> tuple:
    xyz = np.asarray(xyz, dtype=float)
    norm = np.linalg.norm(xyz)
    if norm == 0.0:
        raise ValueError("Cannot convert zero vector to longitude/latitude.")
    unit = xyz / norm
    lon = wrap360(np.rad2deg(np.arctan2(unit[1], unit[0])))
    lat = np.rad2deg(np.arcsin(np.clip(unit[2], -1.0, 1.0)))
    return lon, float(lat)


def _convert_vector_frame(
    xyz: np.ndarray, from_frame: str, to_frame: str
) -> np.ndarray:
    if from_frame == to_frame:
        return np.asarray(xyz, dtype=float)
    if from_frame == "ecliptic" and to_frame == "equatorial":
        return ecl2eq(xyz)
    if from_frame == "equatorial" and to_frame == "ecliptic":
        return eq2ecl(xyz)
    if from_frame == "equatorial" and to_frame == "galactic":
        return eq2gal(xyz)
    if from_frame == "galactic" and to_frame == "equatorial":
        return gal2eq(xyz)
    if from_frame == "ecliptic" and to_frame == "galactic":
        return eq2gal(ecl2eq(xyz))
    if from_frame == "galactic" and to_frame == "ecliptic":
        return eq2ecl(gal2eq(xyz))
    raise ValueError(f"Unsupported frame conversion: {from_frame!r} to {to_frame!r}.")


@dataclass(frozen=True)
class Pole:
    """Spin-axis pole in an inertial spherical coordinate frame.

    Parameters
    ----------
    lon : float
        Longitude-like coordinate in degrees. For the equatorial frame, this is
        right ascension.
    lat : float
        Latitude-like coordinate in degrees. For the equatorial frame, this is
        declination.
    frame : {"ecliptic", "equatorial", "galactic"}, optional
        Frame of `lon` and `lat`. Default is ``"ecliptic"``.
    """

    lon: float
    lat: float
    frame: str = "ecliptic"

    def __post_init__(self) -> None:
        if self.frame not in _VALID_FRAMES:
            raise ValueError(f"frame must be one of {sorted(_VALID_FRAMES)}.")

    def vector(self, frame: str = "ecliptic") -> np.ndarray:
        """Return the pole as a unit Cartesian vector in `frame`."""
        if frame not in _VALID_FRAMES:
            raise ValueError(f"frame must be one of {sorted(_VALID_FRAMES)}.")
        xyz = _lonlat_to_vector(self.lon, self.lat)
        return _convert_vector_frame(xyz, self.frame, frame)

    def to_frame(self, frame: str) -> "Pole":
        """Return this pole converted to another inertial frame."""
        lon, lat = _vector_to_lonlat(self.vector(frame))
        return Pole(lon=lon, lat=lat, frame=frame)


@dataclass(frozen=True)
class IAUSpin:
    """IAU pole and prime-meridian rotation model.

    The prime meridian angle is evaluated as
    ``W(t) = W0 + wdot * (t - t0)``, with `t` and `t0` in TDB Julian days and
    `W0` and `wdot` in degrees and degrees per day.
    """

    pole: Pole
    w0: Optional[float] = None
    wdot: Optional[float] = None
    t0: Optional[float] = None

    @property
    def has_longitude(self) -> bool:
        """Whether this spin model can define surface longitudes."""
        return self.w0 is not None and self.wdot is not None and self.t0 is not None

    def w(self, times) -> np.ndarray:
        """Evaluate the IAU prime-meridian angle ``W(t)`` in degrees."""
        if not self.has_longitude:
            raise ValueError("w0, wdot, and t0 are required to evaluate W(t).")
        times = np.asarray(times, dtype=float)
        return wrap360(float(self.w0) + float(self.wdot) * (times - float(self.t0)))

    def axes_equatorial(self, times) -> tuple:
        """Return body-fixed x, y, z axes in equatorial J2000 coordinates."""
        pole = self.pole.to_frame("equatorial")
        alpha = np.deg2rad(pole.lon)
        delta = np.deg2rad(pole.lat)
        w = np.deg2rad(self.w(times))

        sin_a = np.sin(alpha)
        cos_a = np.cos(alpha)
        sin_d = np.sin(delta)
        cos_d = np.cos(delta)
        sin_w = np.sin(w)
        cos_w = np.cos(w)

        x_axis = np.column_stack(
            [
                -sin_a * cos_w - cos_a * sin_d * sin_w,
                cos_a * cos_w - sin_a * sin_d * sin_w,
                cos_d * sin_w,
            ]
        )
        y_axis = np.column_stack(
            [
                sin_a * sin_w - cos_a * sin_d * cos_w,
                -cos_a * sin_w - sin_a * sin_d * cos_w,
                cos_d * cos_w,
            ]
        )
        z_axis = np.broadcast_to(
            np.array([cos_a * cos_d, sin_a * cos_d, sin_d], dtype=float),
            x_axis.shape,
        )
        return x_axis, y_axis, z_axis


# https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc
# Archinal et al. (2018), doi:10.1007/s10569-017-9805-5.
# Pole coordinates and W0 are degrees; wdot is deg/day from J2000 TDB.
IAU_ASTEROID_SPINS = {
    "ceres": IAUSpin(
        pole=Pole(291.418, 66.764, frame="equatorial"),
        w0=170.650,
        wdot=952.1532,
        t0=2451545.0,
    ),
    "vesta": IAUSpin(
        pole=Pole(309.031, 42.235, frame="equatorial"),
        w0=285.39,
        wdot=1617.3329428,
        t0=2451545.0,
    ),
}
