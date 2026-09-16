"""Apparent SPICE ephemerides of SPK bodies for arbitrary observer states.

Engine: CSPICE ``spkcvo_c`` (``spiceypy.spkcvo`` reference, or the pre-bound
:func:`skyloc.spicetools.fastfunc.spkcvo`). Geometry comes from the pure
NumPy primitives in :mod:`skyloc.geometry.obsgeom`; this module only builds
their inputs from SPICE states. No instrument, detector or pipeline logic.

Units: SPICE in/out is km, km/s, ET (TDB s past J2000), light time [s].
Distances are converted to AU with ``consts.AU_KM_IAU2012`` (never the
SPICE ``convrt`` AU, 149597870.6137 km).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import spiceypy as sp
from spiceypy.utils.exceptions import SpiceyError

from ..consts import AU_KM_IAU2012
from ..geometry.obsgeom import (
    ang_radius_deg,
    observer_geometry,
    radec_rates,
    sky_motion_pa,
)
from .bodyutil import body_name, body_radii_km, group_satellites, planet_center_spkid
from .timeutil import et2jd_tdb

__all__ = ["ABCORRS", "apparent_ephem", "sat_margins"]

#: Valid ``abcorr`` values for `apparent_ephem`.
ABCORRS = ("NONE", "LT", "CN", "LT+S", "CN+S")


def sat_margins(
    spkids: Iterable[int],
    et_min: float,
    et_max: float,
    step_s: float = 3600.0,
    pad_deg: float = 0.5,
    obsctr: int = 399,
) -> dict[int, float]:
    """Estimate per-primary satellite search margins from an observer center [deg].

    ``margin = degrees(2 * max_sat_dist / min_obs_dist) + pad_deg`` with the
    maximum planetocentric satellite distance and the minimum observer-center-primary
    distance sampled every ``step_s`` over ``[et_min, et_max]`` (both km, so
    the ratio is unit-free). The estimate omits the observer's displacement
    from `obsctr` and can miss extrema between samples.
    """

    ets = np.append(np.arange(float(et_min), float(et_max), step_s), float(et_max))
    out = {}
    for primary, sats in group_satellites(spkids).items():
        pos, _ = sp.spkpos(str(primary), ets, "J2000", "NONE", str(int(obsctr)))
        min_obs = float(np.min(np.linalg.norm(np.atleast_2d(pos), axis=1)))
        max_sat = 0.0
        for s in sats:
            spos, _ = sp.spkpos(str(s), ets, "J2000", "NONE", str(primary))
            max_sat = max(
                max_sat, float(np.max(np.linalg.norm(np.atleast_2d(spos), axis=1)))
            )
        out[primary] = math.degrees(2.0 * max_sat / min_obs) + float(pad_deg)
    return out


def _make_spkcvo(
    engine: str = "spiceypy",
    abcorr: str = "CN",
    outref: str = "J2000",
    refloc: str = "OBSERVER",
    obsctr: int | str = 399,
    obsref: str = "J2000",
):
    """Return ``f(spkid:int, et:float, obssta_km:(6,)) -> (state(6,), lt)``.

    ``obsepc = et``. ``engine="spiceypy"`` is the reference;
    ``engine="fastfunc"`` uses :func:`skyloc.spicetools.fastfunc.spkcvo`
    (identical numbers, less per-call overhead).
    """
    abcorr = str(abcorr).upper()
    if abcorr not in ABCORRS:
        raise ValueError(f"abcorr must be one of {ABCORRS}")
    obsctr = str(obsctr)
    if engine == "spiceypy":

        def _call(spkid, et, obssta):
            st, lt = sp.spkcvo(
                str(spkid), et, outref, refloc, abcorr, obssta, et, obsctr, obsref
            )
            return np.asarray(st, dtype=np.float64), float(lt)

        return _call

    if engine == "fastfunc":
        import ctypes

        from .fastfunc import spkcvo as _boost
        from .typeutil import str2char_p

        boosted = _boost(outref, refloc, abcorr, obsctr, obsref, dummy_lt=False)
        cache: dict[int, Any] = {}

        def _call(spkid, et, obssta):
            tgt = cache.get(spkid)
            if tgt is None:
                tgt = cache[spkid] = str2char_p(str(spkid))
            st, lt = boosted(
                tgt, sp.stypes.to_double_vector(obssta), ctypes.c_double(et)
            )
            return st, float(lt)

        return _call
    raise ValueError(f"Unknown engine {engine!r}; use 'spiceypy' or 'fastfunc'")


def apparent_ephem(
    spkids: Sequence[int],
    ets,
    obssta_km,
    *,
    abcorr: str = "CN",
    obsctr: int = 399,
    obsref: str = "J2000",
    outref: str = "J2000",
    prune: dict | None = None,
    names: dict[int, str | None] | None = None,
    radii_km: dict[int, float] | None = None,
    engine: str = "spiceypy",
) -> pd.DataFrame:
    """Apparent ephemerides of SPK bodies for arbitrary observer states.

    Parameters
    ----------
    spkids : sequence of int
        NAIF IDs of the targets.
    ets : (n,) array-like
        Observation epochs, TDB seconds past J2000.
    obssta_km : (n, 6) or (6,) array-like
        Observer state relative to ``obsctr`` in ``obsref`` [km, km/s], valid
        at each epoch (``obsepc = et``).
    abcorr : str
        ``spkcvo`` correction for ``ra/dec`` and rates; ``"CN"`` = astrometric.
        Physical geometry (``r_hel``, ``alpha``) uses the geometric
        Sun->target vector at the target epoch: ``et - lt``, or ``et`` with
        ``"NONE"``. With ``"+S"``, ``alpha`` uses the target direction without
        stellar aberration.
    obsctr, obsref : int, str
        NAIF center and frame of the input observer state.
    outref : str
        Output frame evaluated at the observation epoch. The ``ra`` and
        ``dec`` columns and pruning cone use longitude and latitude in this
        frame. Their equatorial interpretation requires an equatorial frame.
    prune : dict or None
        ``None`` evaluates every target at every epoch. Otherwise
        ``dict(cone_ra_deg=(n,), cone_dec_deg=(n,), cone_radius_deg=(n,) or
        scalar, margins={primary: deg})``: non-satellites are always
        evaluated; satellites only when their primary (always evaluated, even
        if not selected) is within ``cone_radius + margins[primary]`` of the
        cone center.
    names, radii_km : dict, optional
        Lookups (default: `body_name`, `body_radii_km`).
    engine : {"spiceypy", "fastfunc"}

    Returns
    -------
    pandas.DataFrame
        ``iobs`` (index into ``ets``), ``spkid`` (int32), ``name`` (nullable
        string), ``jd_tdb``, ``ra``, ``dec`` [deg], ``r_obs``, ``r_hel`` [AU],
        ``alpha``, ``elong`` [deg], ``racosdec_rate``, ``dec_rate``,
        ``sky_motion`` [arcsec/min], ``sky_motion_pa`` [deg], ``lt`` [s],
        ``ang_radius`` [deg, float32]. Rows sorted by ``(iobs, spkid)``.
        SPICE errors are re-raised with ``spkid, iobs, jd_tdb``.
    """
    spkids = sorted({int(s) for s in spkids})
    ets = np.atleast_1d(np.asarray(ets, dtype=np.float64))
    n = ets.size
    obs = np.asarray(obssta_km, dtype=np.float64)
    obs = np.array(
        np.broadcast_to(obs, (n, 6)) if obs.ndim == 1 else obs, dtype=np.float64
    )
    if obs.shape != (n, 6):
        raise ValueError(f"obssta_km must have shape (6,) or ({n}, 6); got {obs.shape}")
    if names is None:
        names = {s: body_name(s) for s in spkids}
    if radii_km is None:
        radii_km = body_radii_km(spkids)

    abcorr = str(abcorr).upper()
    call = _make_spkcvo(engine, abcorr, outref, "OBSERVER", obsctr, obsref)
    # The phase angle needs the target direction without stellar aberration.
    call_no_stelab = (
        _make_spkcvo(
            engine, abcorr.replace("+S", ""), outref, "OBSERVER", obsctr, obsref
        )
        if "+S" in abcorr
        else None
    )
    selected = set(spkids)
    sat_groups = group_satellites(selected)
    direct = sorted(s for s in selected if planet_center_spkid(s) is None)
    if prune is None:
        first_pass = sorted(selected)
    else:
        # Helper primaries (parents of selected satellites) are evaluated even
        # when not selected; their rows are discarded.
        first_pass = sorted(set(direct) | set(sat_groups))
        cone_ra = np.radians(
            np.broadcast_to(np.asarray(prune["cone_ra_deg"], dtype=float), (n,))
        )
        cone_dec = np.radians(
            np.broadcast_to(np.asarray(prune["cone_dec_deg"], dtype=float), (n,))
        )
        cone_rad = np.broadcast_to(
            np.asarray(prune["cone_radius_deg"], dtype=float), (n,)
        )
        margins = prune["margins"]
        missing = sorted(set(sat_groups) - set(margins))
        if missing:
            raise ValueError(f"prune margins missing for primaries {missing}")

    def _fail(what, i, e):
        return RuntimeError(
            f"SPICE failure for {what}, iobs={i}, jd_tdb={float(et2jd_tdb(ets[i]))!r}: {e}"
        )

    rec_i, rec_s, rec_lt, rec_state, rec_tsun, rec_osun = [], [], [], [], [], []
    rec_obj_no_stelab = []
    for i in range(n):
        obssta = np.array(obs[i], dtype=np.float64, copy=True)  # writable, contiguous
        if not np.all(np.isfinite(obssta)):
            raise ValueError(f"Non-finite observer state at iobs={i}")
        et = float(ets[i])
        try:
            osun = call(10, et, obssta)[0][:3]
            # spkcvo uses the OBSERVER locus for every target at this epoch.
            rot = None if outref == "J2000" else sp.pxform("J2000", outref, et)
        except SpiceyError as e:
            raise _fail("Sun", i, e) from e

        evaluated = {}
        for s in first_pass:
            try:
                evaluated[s] = call(s, et, obssta)
            except SpiceyError as e:
                raise _fail(f"spkid={s}", i, e) from e

        if prune is not None:
            for primary, sats in sat_groups.items():
                p = evaluated[primary][0][:3]
                pra = math.atan2(p[1], p[0])
                pdec = math.atan2(p[2], math.hypot(p[0], p[1]))
                cossep = math.sin(pdec) * math.sin(cone_dec[i]) + math.cos(
                    pdec
                ) * math.cos(cone_dec[i]) * math.cos(pra - cone_ra[i])
                sep = math.degrees(math.acos(max(-1.0, min(1.0, cossep))))
                if sep > cone_rad[i] + margins[primary]:
                    continue
                for s in sats:
                    try:
                        evaluated[s] = call(s, et, obssta)
                    except SpiceyError as e:
                        raise _fail(f"spkid={s}", i, e) from e

        for s in sorted(k for k in evaluated if k in selected):
            st, lt = evaluated[s]
            # With "NONE", the target is at et, not at et - lt.
            et_target = et if abcorr == "NONE" else et - lt
            try:
                tsun, _ = sp.spkgps(int(s), et_target, "J2000", 10)
                if call_no_stelab is not None:
                    rec_obj_no_stelab.append(call_no_stelab(s, et, obssta)[0][:3])
            except SpiceyError as e:
                raise _fail(f"spkid={s} (Sun->target)", i, e) from e
            if rot is not None:
                tsun = rot @ tsun
            rec_i.append(i)
            rec_s.append(s)
            rec_lt.append(lt)
            rec_state.append(st)
            rec_tsun.append(tsun)
            rec_osun.append(osun)

    if not rec_s:
        cols = {
            "iobs": pd.Series(dtype="int64"),
            "spkid": pd.Series(dtype="int32"),
            "name": pd.Series(dtype="string"),
        }
        for c in (
            "jd_tdb",
            "ra",
            "dec",
            "r_obs",
            "r_hel",
            "alpha",
            "elong",
            "racosdec_rate",
            "dec_rate",
            "sky_motion",
            "sky_motion_pa",
            "lt",
        ):
            cols[c] = pd.Series(dtype="float64")
        cols["ang_radius"] = pd.Series(dtype="float32")
        return pd.DataFrame(cols)

    # obs2obj and obs2sun come from spkcvo with `abcorr`, at the observer
    # epoch et. sun2obj is geometric, at the target epoch.
    state = np.asarray(rec_state)
    obs2obj_km = state[:, :3]
    geo = observer_geometry(obs2obj_km, np.asarray(rec_tsun), np.asarray(rec_osun))
    if call_no_stelab is not None:
        geo["alpha"] = observer_geometry(
            np.asarray(rec_obj_no_stelab),
            np.asarray(rec_tsun),
            np.asarray(rec_osun),
            dists=False,
        )["alpha"]
    geo["r_obs"] /= AU_KM_IAU2012
    geo["r_hel"] /= AU_KM_IAU2012
    sky = radec_rates(obs2obj_km, state[:, 3:])  # rates in rad/s (km/s input)
    racosdec_rate = np.rad2deg(sky["racosdec_rate"]) * 3600 * 60  # arcsec/min
    dec_rate = np.rad2deg(sky["dec_rate"]) * 3600 * 60
    sky_motion, sky_pa = sky_motion_pa(racosdec_rate, dec_rate)
    iobs = np.asarray(rec_i, dtype=np.int64)
    sid = np.asarray(rec_s, dtype=np.int32)
    df = pd.DataFrame(
        {
            "iobs": iobs,
            "spkid": sid,
            "name": pd.Series([names.get(int(s)) for s in sid], dtype="string"),
            "jd_tdb": et2jd_tdb(ets[iobs]),
            "ra": sky["ra"],
            "dec": sky["dec"],
            "r_obs": geo["r_obs"],
            "r_hel": geo["r_hel"],
            "alpha": geo["alpha"],
            "elong": geo["elong"],
            "racosdec_rate": racosdec_rate,
            "dec_rate": dec_rate,
            "sky_motion": sky_motion,
            "sky_motion_pa": sky_pa,
            "lt": np.asarray(rec_lt, dtype=np.float64),
        }
    )
    radii = np.array([radii_km.get(int(s), np.nan) for s in sid], dtype=np.float64)
    df["ang_radius"] = ang_radius_deg(radii, np.linalg.norm(obs2obj_km, axis=1)).astype(
        np.float32
    )
    return df
