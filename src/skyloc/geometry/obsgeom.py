"""Pure NumPy observing-geometry primitives.

No kete or SPICE knowledge. Callers convert their states into explicitly
defined vectors; epoch and aberration semantics stay with the caller:

- kete path (``calc_geometries``): ``obs2obj = sun2obj - sun2obs`` with the
  light-time corrected object state, and ``obs2sun = -sun2obs``.
- SPICE path (``spicetools.apparent``): ``obs2obj`` from ``spkcvo`` (CN),
  ``sun2obj`` geometric at ``et - lt``, ``obs2sun`` from ``spkcvo`` (CN).

All functions are frame-agnostic (rotation invariant) unless stated.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "observer_geometry",
    "radec_rates",
    "sky_motion_pa",
    "ang_radius_deg",
]


def _rows(xyz: ArrayLike) -> np.ndarray:
    return np.atleast_2d(np.asarray(xyz, dtype=np.float64))


def _angle_deg(
    a: np.ndarray, b: np.ndarray, norm_a: np.ndarray, norm_b: np.ndarray
) -> np.ndarray:
    """Angle between row vectors [deg], ``atan2(|a x b|, a . b)``.

    `norm_a`, `norm_b` are the precomputed row norms of `a`, `b`; they
    only feed the zero-length check. A zero-length vector has no direction,
    so the angle is NaN (the same result as the ``arccos(0 / 0)`` form this
    replaces).
    """
    ang = np.rad2deg(
        np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))
    )
    return np.where((norm_a == 0.0) | (norm_b == 0.0), np.nan, ang)


def observer_geometry(
    obs2obj: ArrayLike,
    sun2obj: ArrayLike,
    obs2sun: ArrayLike,
    *,
    alpha: bool = True,
    dists: bool = True,
    obs2moon: ArrayLike | None = None,
) -> dict:
    """Distances, phase angle, and solar and lunar elongation.

    Parameters
    ----------
    obs2obj, sun2obj : (n, 3) array-like
        Observer -> object and Sun -> object vectors (same frame and unit).
    obs2sun : (n, 3) or (3,) array-like
        Observer -> Sun vector (broadcast over rows).
    alpha : bool, optional
        Compute the phase angle. `False` skips its cross product and omits
        the ``"alpha"`` key. Default is `True`.
    dists : bool, optional
        Return ``"r_obs"`` and ``"r_hel"``. `False` omits both keys and,
        when `alpha` is also `False`, skips ``|sun2obj|`` (``|obs2obj|`` is
        always needed for the elongation). Default is `True`.
    obs2moon : (n, 3) or (3,) array-like, optional
        Observer -> Moon vector (broadcast over rows, same frame and unit as
        `obs2obj`). If given, ``"lunar_elong"`` is returned. Default is
        `None`.

    Returns
    -------
    dict
        ``elong`` = Object-Observer-Sun [deg] in ``[0, 180]``, always;
        ``lunar_elong`` = Object-Observer-Moon [deg] in ``[0, 180]`` if
        `obs2moon` is given;
        ``alpha`` = Sun-Object-Observer [deg] if requested;
        ``r_obs = |obs2obj|``, ``r_hel = |sun2obj|`` (input length unit)
        if requested.
    """
    o2b = _rows(obs2obj)
    s2b = _rows(sun2obj)
    o2s_in = np.asarray(obs2sun, dtype=np.float64)
    o2s = np.broadcast_to(o2s_in, o2b.shape)
    r_obs = np.linalg.norm(o2b, axis=1)
    r_o2s = np.broadcast_to(np.linalg.norm(o2s_in, axis=-1), r_obs.shape)
    out = {"elong": _angle_deg(o2b, o2s, r_obs, r_o2s)}
    if obs2moon is not None:
        o2m_in = np.asarray(obs2moon, dtype=np.float64)
        o2m = np.broadcast_to(o2m_in, o2b.shape)
        r_o2m = np.broadcast_to(np.linalg.norm(o2m_in, axis=-1), r_obs.shape)
        out["lunar_elong"] = _angle_deg(o2b, o2m, r_obs, r_o2m)
    if alpha or dists:
        r_hel = np.linalg.norm(s2b, axis=1)
    if alpha:
        # angle(object->Sun, object->observer) == angle(sun2obj, obs2obj)
        out["alpha"] = _angle_deg(s2b, o2b, r_hel, r_obs)
    if dists:
        out["r_obs"] = r_obs
        out["r_hel"] = r_hel
    return out


def radec_rates(pos: ArrayLike, vel: ArrayLike) -> dict:
    """RA/Dec and their rates from an observer -> object state (equatorial frame).

    Parameters
    ----------
    pos, vel : (n, 3) array-like
        Position and its time derivative in an equatorial frame.

    Returns
    -------
    dict
        ``ra`` in ``[0, 360)`` and ``dec`` [deg]; ``racosdec_rate``
        (dRA/dt * cos(Dec)) and ``dec_rate`` in **radians per time unit of
        ``vel``** (e.g. rad/s for km/s). Rates are NaN at the poles.
    """
    p = _rows(pos)
    v = _rows(vel)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    vx, vy, vz = v[:, 0], v[:, 1], v[:, 2]
    rho2 = x * x + y * y
    rho = np.sqrt(rho2)
    r2 = rho2 + z * z
    with np.errstate(divide="ignore", invalid="ignore"):
        racosdec_rate = (x * vy - y * vx) / (rho * np.sqrt(r2))
        dec_rate = (rho2 * vz - z * (x * vx + y * vy)) / (rho * r2)
    return {
        "ra": np.mod(np.rad2deg(np.arctan2(y, x)), 360.0),
        "dec": np.rad2deg(np.arctan2(z, rho)),
        "racosdec_rate": racosdec_rate,
        "dec_rate": dec_rate,
    }


def sky_motion_pa(
    racosdec_rate: ArrayLike, dec_rate: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """Plane-of-sky rate (same unit as inputs) and its position angle [deg].

    PA is East of North (positive when the RA rate is positive), as in JPL
    Horizons.
    """
    rate1 = np.asarray(racosdec_rate, dtype=np.float64)
    rate2 = np.asarray(dec_rate, dtype=np.float64)
    return np.hypot(rate1, rate2), np.rad2deg(np.arctan2(rate1, rate2))


def ang_radius_deg(radius: ArrayLike, dist: ArrayLike) -> np.ndarray:
    """Apparent angular radius [deg] = asin(radius / dist) (same length unit)."""
    ratio = np.asarray(radius, dtype=np.float64) / np.asarray(dist, dtype=np.float64)
    return np.rad2deg(np.arcsin(np.clip(ratio, 0.0, 1.0)))
