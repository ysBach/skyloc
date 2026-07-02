"""Sub-solar and sub-observer point calculations."""

from typing import Union

import numpy as np
from numpy.typing import ArrayLike

from .frames import ecl2eq, gal2eq
from .spin import IAUSpin, Pole, wrap180, wrap360

__all__ = ["calc_subpoints"]


def _as_vector_rows(xyz: ArrayLike, name: str) -> np.ndarray:
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape == (3,):
        xyz = xyz.reshape(1, 3)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3).")
    return xyz


def _unit_vectors(xyz: np.ndarray, name: str) -> np.ndarray:
    norms = np.linalg.norm(xyz, axis=1)
    if np.any(norms == 0.0):
        raise ValueError(f"{name} contains a zero-length vector.")
    return xyz / norms[:, np.newaxis]


def _to_equatorial(xyz: np.ndarray, frame: str) -> np.ndarray:
    if frame == "equatorial":
        return xyz
    if frame == "ecliptic":
        return ecl2eq(xyz)
    if frame == "galactic":
        return gal2eq(xyz)
    raise ValueError("frame must be 'ecliptic', 'equatorial', or 'galactic'.")


def _coerce_body(body: Union[Pole, IAUSpin]) -> tuple:
    if isinstance(body, IAUSpin):
        return body.pole, body
    if isinstance(body, Pole):
        return body, None
    raise TypeError("body must be a Pole or IAUSpin instance.")


def calc_subpoints(
    object_to_sun: ArrayLike,
    object_to_observer: ArrayLike,
    body: Union[Pole, IAUSpin],
    times: ArrayLike = None,
    frame: str = "ecliptic",
) -> dict:
    """Calculate subpoints and the observer's rotational local hour angle.

    Parameters
    ----------
    object_to_sun, object_to_observer : array_like, shape (3,) or (n, 3)
        Cartesian vectors from the target body to the Sun and observer.
    body : Pole or IAUSpin
        Pole-only inputs produce latitudes. Complete IAU spin inputs also
        produce east-positive longitudes wrapped to ``[0, 360)``.
    times : array_like, optional
        TDB Julian days used to evaluate ``W(t)`` for complete IAU spin inputs.
        The epochs should match the input vectors. In normal skyloc/Kete
        ephemerides these are already observer-light-time corrected state
        epochs.
    frame : {"ecliptic", "equatorial", "galactic"}, optional
        Inertial frame of the input vectors. Default is ``"ecliptic"``.

    Returns
    -------
    dict
        Subpoint arrays with keys `subsol_lat`, `subobs_lat`, and, for complete
        IAU spin inputs, `subsol_lon`, `subobs_lon`, and `dhour_obs`.
        All angles are in degrees. `dhour_obs` lies in ``[-180, 180)`` and is
        ``wrap180(sign(wdot) * (subobs_lon - subsol_lon))``: zero at noon,
        positive on the afternoon side for a Sun held fixed during rotation.
        It is `NaN` for zero rotation or zero transverse Sun/observer
        projection. Near a pole, its numerical accuracy is limited by the
        small transverse projection; no angular cutoff is applied.

    Notes
    -----
    Subpoint latitudes are measured from the supplied pole. For a model with
    negative `wdot`, a thermal model using the angular-momentum axis as +z
    also needs the latitude signs reversed. `dhour_obs` is an instantaneous
    geometric angle, not a propagated solar-time or thermal-lag estimate.
    """
    object_to_sun = _unit_vectors(
        _as_vector_rows(object_to_sun, "object_to_sun"), "object_to_sun"
    )
    object_to_observer = _unit_vectors(
        _as_vector_rows(object_to_observer, "object_to_observer"),
        "object_to_observer",
    )
    if object_to_sun.shape[0] != object_to_observer.shape[0]:
        raise ValueError("object_to_sun and object_to_observer must have same length.")

    pole, spin = _coerce_body(body)
    pole_vec = pole.vector(frame=frame)

    subsol_lat = np.rad2deg(np.arcsin(np.clip(object_to_sun @ pole_vec, -1.0, 1.0)))
    subobs_lat = np.rad2deg(
        np.arcsin(np.clip(object_to_observer @ pole_vec, -1.0, 1.0))
    )
    result = {"subsol_lat": subsol_lat, "subobs_lat": subobs_lat}

    if spin is None or not spin.has_longitude:
        return result
    if times is None:
        raise ValueError("times are required to compute subpoint longitudes.")

    times = np.asarray(times, dtype=float)
    if times.ndim == 0:
        times = np.full(object_to_sun.shape[0], float(times))
    if times.shape != (object_to_sun.shape[0],):
        raise ValueError("times must be scalar or have shape (n,).")

    sun_eq = _to_equatorial(object_to_sun, frame)
    observer_eq = _to_equatorial(object_to_observer, frame)
    x_axis, y_axis, _ = spin.axes_equatorial(times)

    sun_x = np.sum(sun_eq * x_axis, axis=1)
    sun_y = np.sum(sun_eq * y_axis, axis=1)
    observer_x = np.sum(observer_eq * x_axis, axis=1)
    observer_y = np.sum(observer_eq * y_axis, axis=1)

    result["subsol_lon"] = wrap360(np.rad2deg(np.arctan2(sun_y, sun_x)))
    result["subobs_lon"] = wrap360(np.rad2deg(np.arctan2(observer_y, observer_x)))
    wdot = float(spin.wdot)
    dhour = wrap180(np.sign(wdot) * (result["subobs_lon"] - result["subsol_lon"]))
    # Floating-point remainder can round to +180 at the half-open endpoint.
    dhour[dhour >= 180.0] -= 360.0
    undefined = ((sun_x == 0.0) & (sun_y == 0.0)) | (
        (observer_x == 0.0) & (observer_y == 0.0)
    )
    if wdot == 0.0 or not np.isfinite(wdot):
        undefined[:] = True
    dhour[undefined] = np.nan
    result["dhour_obs"] = dhour
    return result
