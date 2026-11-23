"""Kete version compatibility for skyloc.

Functions that give one behavior on kete_ipac (v1.x) and kete (>=3.3).
Each function branches on `KETE_GE_3_3` from ``_kete_import``.

- `table_to_states`: converts an MPC orbit table to states. The native
  converter is ``kete.mpc.table_to_states`` on kete_ipac (v1.x) and
  ``kete.conversion.table_to_states`` on kete (>=3.3).
- `loaded_objects_with_ids`: returns ``(name, NAIF ID)`` pairs of the loaded
  SPICE objects. ``kete.spice.loaded_objects`` returns these pairs on
  kete_ipac (v1.x), but only the names on kete (>=3.3).
- `fov_state_check`: finds the states inside FOVs.

  - kete_ipac (v1.x): 2-body step for a FOV within `dt_limit` days of the
    n-body epoch, and ignores non-gravitational forces.
  - kete (>=3.3): Always use n-body and applies `non_gravs`.

- `simstates_from_columns`: builds a ``kete.SimultaneousStates`` from state
  columns. Each version reads only the Parquet layout that its own
  ``SimultaneousStates.save_parquet`` writes:

  - kete_ipac (v1.x): each state in its own frame, with a ``frame`` column
    (1 = equatorial, 2 = ecliptic).
  - kete (>=3.3): all states in the equatorial frame, with no ``frame`` column.

- `propagate_n_body`: ``kete.propagate_n_body`` for both kete versions.
  A state with an epoch outside the loaded SPICE planet kernels becomes a NaN
  state on both versions, with an ERROR log. Without this function, kete_ipac
  (v1.x) gives NaN for that state only, but kete (>=3.3) raises an error for
  all states.


Near-parabolic eccentricity fix
-------------------------------

Some Kete builds round eccentricities close to 1.0 to exactly 1.0 when
converting MPC orbit tables to states. This incorrectly turns slightly
elliptic or hyperbolic orbits into parabolic ones.

This module:

1. Checks once, at import, whether the installed Kete version has this bug.
2. Provides `table_to_states`, which Skyloc calls instead of the native
   kete converter.
3. That function corrects only rows with eccentricity near 1.0 and lets Kete
   handle all other rows normally.

Kete itself is never modified. The native converter keeps its own
behavior, so code calling Kete directly always sees plain Kete results.
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from math import cos, isfinite, nan, radians, sin, sqrt
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import spiceypy

from ..geometry import ecl2eq
from ._kete_import import KETE_AVAILABLE, KETE_GE_3_3, kete, require_kete

__all__ = [
    "table_to_states",
    "KETE_ECCPARA_FIX_NEEDED",
    "KETE_ECCPARA_FIX_REASON",
    "loaded_objects_with_ids",
    "fov_state_check",
    "simstates_from_columns",
    "propagate_n_body",
]

logger = logging.getLogger(__name__)

# Bounds of the affected IPAC conversion branches, including their endpoints.
# Equals kete_ipac PARABOLIC_ECC_LIMIT (kete_core/src/propagation/kepler.rs).
_ECCPARA_LIMIT = 1e-3


def _elements_to_state(kete_module: ModuleType, row: Any) -> Any:
    """Convert one ecliptic orbit-table row without rounding eccentricity.

    Parameters
    ----------
    kete_module : module
        Loaded Kete backend.
    row : object
        One row from ``DataFrame.itertuples()`` with Kete's orbit columns:
        `ecc`, `peri_dist`, `epoch`, `peri_time`, `incl`, `lon_node`,
        `peri_arg`, `desig`. All seven numbers must come from the same
        orbit solution; mixing values from different fits gives a wrong
        starting state.

    Returns
    -------
    kete.State
        Sun-centered ecliptic position and velocity at `row.epoch`, in AU
        and AU/day.

    Notes
    -----
    The *orbital elements* describe an osculating two-body orbit at
    `row.epoch`. Its `row.peri_time` is the perihelion time of that Keplerian
    orbit, not necessarily the actual perihelion passage time of the perturbed
    real object.

    Schematic diagram of the reconstruction process:

    .. code-block:: text

        orbital elements (defined at row.epoch)
            |
            v
        artificial Keplerian perihelion state
            |
            |  2-body propagation
            v
        state vector at row.epoch
            |
            |  N-body propagation (optionally non-grav terms)
            v
        predicted future/past trajectory under the chosen force model

    To avoid Kete's eccentricity-rounding issue, this function reconstructs the
    Cartesian state encoded by the orbital elements at `row.epoch` using two-body
    dynamics:

    1. Construct the osculating Keplerian orbit defined by the supplied elements.
    2. Initialize its state at the *fake* perihelion (the perihelion from elements).
    3. Propagate that state by `epoch - peri_time` with SPICE `prop2b`, then rotate
    it into ecliptic coordinates (the "state" required by `kete`).

    The `prop2b` step is only an element-to-state conversion. It does not model the
    object's actual motion between `peri_time` and `epoch`. The resulting position
    and velocity are the state encoded by the osculating elements at `row.epoch`;
    Kete then uses this state as the initial condition for N-body propagation.

    Using `q` and `e` also avoids the ill-conditioned expression
    `q / (1 - e)` as `e` approaches 1.

    """
    # A missing element (None) becomes NaN, so the finite-value check below
    # rejects it.
    e, q, epoch, peri_time, inc, node, arg = (
        float(value) if value is not None else nan
        for value in (
            row.ecc,
            row.peri_dist,
            row.epoch,
            row.peri_time,
            row.incl,
            row.lon_node,
            row.peri_arg,
        )
    )
    if not (
        isfinite(q)
        and isfinite(epoch)
        and isfinite(peri_time)
        and isfinite(inc)
        and isfinite(node)
        and isfinite(arg)
    ):
        raise ValueError(
            "Orbital elements with eccentricity near unity must all be finite."
        )
    if q <= 0:
        raise ValueError("Perihelion distance must be positive.")

    dt = epoch - peri_time

    # Starting point: the object sitting at perihelion of its reference
    # two-body curve, moving perpendicular to the Sun direction.
    # Using q and e avoids the ill-conditioned semi-major axis q / (1 - e).
    mu = float(kete_module.constants.SUN_GM)
    initial = np.array([q, 0.0, 0.0, 0.0, sqrt(mu * (1.0 + e) / q), 0.0])
    orbital = spiceypy.prop2b(mu, initial, dt)

    inc = radians(inc)
    node = radians(node)
    arg = radians(arg)
    si, ci = sin(inc), cos(inc)
    sn, cn = sin(node), cos(node)
    sa, ca = sin(arg), cos(arg)

    # Rotate from the orbit-plane frame into ecliptic axes: px/py/pz points
    # at perihelion, tx/ty/tz is the in-plane direction 90 deg ahead of it.
    px = ca * cn - sa * sn * ci
    py = ca * sn + sa * cn * ci
    pz = sa * si
    tx = -sa * cn - ca * sn * ci
    ty = -sa * sn + ca * cn * ci
    tz = ca * si
    x, y = orbital[0], orbital[1]
    vx, vy = orbital[3], orbital[4]
    pos = np.array([x * px + y * tx, x * py + y * ty, x * pz + y * tz])
    vel = np.array([vx * px + vy * tx, vx * py + vy * ty, vx * pz + vy * tz])
    frame = kete_module.Frames.Ecliptic
    return kete_module.State(
        str(row.desig),
        epoch,
        kete_module.Vector(pos, frame=frame),
        kete_module.Vector(vel, frame=frame),
        center_id=10,
    )


#: Warning text when a `dt_limit` value is given with kete (>=3.3).
DT_LIMIT_IGNORED = (
    "dt_limit is ignored with kete (>=3.3): its FOV check is exact n-body. "
    "Pass dt_limit=None to silence this warning."
)

#: Native kete orbit-table converter for the installed kete version.
_native_table_to_states = (
    None
    if not KETE_AVAILABLE
    else kete.conversion.table_to_states
    if KETE_GE_3_3
    else kete.mpc.table_to_states
)


def _needs_eccpara_fix(converter: Any, sun_gm: float) -> bool:
    """Check whether this Kete version has the near-parabolic rounding bug.

    The check converts test orbits with eccentricities close to 1.0 (``1.0 -
    _ECCPARA_LIMIT``, ``1.0 + _ECCPARA_LIMIT``). If Kete produces exactly the
    same state for different eccentricities, those values have been incorrectly
    rounded to a parabola.

    Parameters
    ----------
    converter : callable
        Native kete orbit-table converter, `_native_table_to_states`.
    sun_gm : float
        Solar gravitational parameter in AU^3/day^2, ``kete.constants.SUN_GM``.

    Returns
    -------
    bool
        ``True`` if the bug is detected, otherwise ``False``.

    Raises
    ------
    RuntimeError
        If the test cannot be performed reliably or if the affected
        eccentricity range is wider than this workaround supports.
    """
    try:
        mu = float(sun_gm)
        if not callable(converter) or not np.isfinite(mu) or mu <= 0:
            raise ValueError("Missing converter or invalid solar GM")
        eccentricities = [
            1.0,
            1.0 - _ECCPARA_LIMIT,
            1.0 + _ECCPARA_LIMIT,
            1.0 - _ECCPARA_LIMIT / 2,
            1.0 + _ECCPARA_LIMIT / 2,
        ]
        # These two must not collapse. If they do, the upstream bug is wider
        # than the rows we repair, and we refuse to patch (see docstring).
        eccentricities.extend(
            [
                np.nextafter(1.0 - _ECCPARA_LIMIT, -np.inf),
                np.nextafter(1.0 + _ECCPARA_LIMIT, np.inf),
            ]
        )
        # Natural time unit for q = 1 AU; used to step off perihelion.
        timescale = np.sqrt(1.0 / mu)
        collapsed = False
        for dt in (0.0, -timescale, timescale):
            table = pd.DataFrame(
                {
                    "desig": ["skyloc-compat-probe"] * len(eccentricities),
                    "ecc": eccentricities,
                    "peri_dist": 1.0,
                    "incl": 0.0,
                    "lon_node": 0.0,
                    "peri_arg": 0.0,
                    "peri_time": 2451545.0,
                    "epoch": 2451545.0 + dt,
                }
            )
            states = list(converter(table))
            if len(states) != len(table):
                raise ValueError("Unexpected number of converted states")
            vectors = np.asarray(
                [list(s.pos) + list(s.vel) for s in states], dtype=float
            )
            if vectors.shape != (len(table), 6) or not np.all(np.isfinite(vectors)):
                raise ValueError("Invalid converted states")
            components = vectors[:, 3:] if dt == 0 else vectors[:, :3]
            matches = np.all(components[1:] == components[0], axis=1)
            if np.any(matches[-2:]):
                raise ValueError(
                    "The eccpara defect extends beyond the supported interval"
                )
            collapsed |= bool(np.any(matches[:-2]))
        return collapsed
    except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError) as exc:
        raise RuntimeError(
            "Cannot determine Kete eccpara conversion compatibility; "
            "Skyloc cannot decide whether to correct the conversion."
        ) from exc


#: `True` if the installed Kete version rounds eccentricity near 1.0,
#: `False` if the check did not find the bug, `None` if Kete is unavailable.
KETE_ECCPARA_FIX_NEEDED: bool | None = (
    _needs_eccpara_fix(_native_table_to_states, kete.constants.SUN_GM)
    if KETE_AVAILABLE
    else None
)

#: Human-readable reason behind `KETE_ECCPARA_FIX_NEEDED`.
KETE_ECCPARA_FIX_REASON: str = (
    "Kete is unavailable."
    if not KETE_AVAILABLE
    else (
        "This Kete version rounds eccentricity near 1.0 to exactly 1.0; "
        "skyloc.keteutils.table_to_states corrects those rows."
        if KETE_ECCPARA_FIX_NEEDED
        else (
            "The check did not find the rounding bug in this Kete version; "
            "skyloc.keteutils.table_to_states passes every row to Kete."
        )
    )
)


@require_kete
def table_to_states(table: pd.DataFrame, *, eccpara_fix: bool = True) -> list[Any]:
    """Convert an MPC-style orbit table to Kete states.

    Use this instead of the native kete converter. It gives Kete's own
    result, except that rows with eccentricity near 1.0 are rebuilt by Skyloc
    when the installed Kete version rounds them to a parabola.

    Parameters
    ----------
    table : `~pandas.DataFrame`
        Orbit table with Kete's columns (`desig`, `ecc`, `peri_dist`,
        `epoch`, `peri_time`, `incl`, `lon_node`, `peri_arg`). It is not
        modified.
    eccpara_fix : bool, optional
        If `True` (default), correct rows with
        ``1 - 1e-3 <= ecc <= 1 + 1e-3`` when this Kete version needs it.
        If `False`, hand the whole table to Kete unchanged, bug included.

    Returns
    -------
    list of `~kete.State`
        One state per input row, in input row order.

    Notes
    -----
    Three things decide what happens:

    1. `eccpara_fix` is `False`, or `KETE_ECCPARA_FIX_NEEDED` is `False`:
       the whole table goes to the native kete converter.
    2. Otherwise the `ecc` column is scanned once. Rows outside the affected
       range still go to Kete, in one call.
    3. Rows inside the range are rebuilt by `_elements_to_state`, then merged
       back into the original row order.

    Even in case 1 this function adds one branch and one Python call per
    table compared with calling Kete directly; there is no per-row scan and
    no repeated version check. When Kete is missing, calling this raises
    `ImportError` from the `require_kete` guard.

    See function `_elements_to_state` for details of the reconstruction process.

    Examples
    --------
    >>> import skyloc as sloc
    >>> states = sloc.keteutils.table_to_states(orb)                    # corrected
    >>> native = sloc.keteutils.table_to_states(orb, eccpara_fix=False)  # plain Kete
    """
    native_converter = _native_table_to_states
    if not eccpara_fix or not KETE_ECCPARA_FIX_NEEDED or len(table) == 0:
        return native_converter(table)
    ecc = table["ecc"]
    affected = (
        ((ecc >= 1.0 - _ECCPARA_LIMIT) & (ecc <= 1.0 + _ECCPARA_LIMIT))
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    if not np.any(affected):
        return native_converter(table)
    # Positional indexing preserves order even with duplicate index labels.
    corrected = iter(
        _elements_to_state(kete, row)
        for row in table.iloc[np.flatnonzero(affected)].itertuples()
    )
    ordinary = iter(native_converter(table.iloc[np.flatnonzero(~affected)]))
    return [next(corrected) if fix else next(ordinary) for fix in affected]


@require_kete
def loaded_objects_with_ids() -> list[tuple[str, int]]:
    """Return the name and NAIF ID of every object in the loaded SPK kernels.

    Returns
    -------
    list of tuple of (str, int)
        ``(name, naif_id)`` per loaded object, in kete's order.

    Notes
    -----
    ``kete.spice.loaded_objects`` behaves differently:

      * kete_ipac (v1.x): returns these (name, id) pairs.
      * kete (>=3.3): returns names only. The names are converted with
        ``kete.spice.name_lookup``, and decimal strings are converted with `int`.
    """
    objects = kete.spice.loaded_objects()
    if not KETE_GE_3_3:
        return [(str(name), int(naif_id)) for name, naif_id in objects]
    pairs = []
    for name in objects:
        if name.lstrip("-").isdigit():
            pairs.append((name, int(name)))
        else:
            full_name, naif_id = kete.spice.name_lookup(name)
            pairs.append((str(full_name), int(naif_id)))
    return pairs


@require_kete
def fov_state_check(
    states: Any,
    fovs: list[Any],
    *,
    dt_limit: float | None = None,
    include_asteroids: bool = False,
    non_gravs: list[Any] | None = None,
) -> list[Any]:
    """Check which states are inside the fields of view.

    Parameters
    ----------
    states : `~kete.SimultaneousStates` or list of `~kete.State`
        States at one common epoch.
    fovs : list of kete FOV
        Fields of view to check.
    dt_limit : float or None, optional
        Time span in days. kete_ipac (v1.x) uses a two-body step instead of
        n-body for a FOV within this span of the n-body epoch. `None` uses the
        kete_ipac default, 3 days. kete (>=3.3) uses only n-body steps and ignores `dt_limit`. With kete
        (>=3.3), a value other than `None` gives a `UserWarning`. Default is
        `None`.
    include_asteroids : bool, optional
        If `True`, include the masses of the major asteroids in the n-body
        propagation. Default is `False`.
    non_gravs : list of `~kete.propagation.NonGravModel` or `None`, optional
        One model or `None` per state. Used by kete (>=3.3) only. The kete_ipac
        (v1.x) FOV check does not apply non-gravitational forces. Default is
        `None`.

    Returns
    -------
    list of `~kete.SimultaneousStates`
        One entry per FOV (or FOV patch) that contains at least one state.
    """
    if KETE_GE_3_3:
        if dt_limit is not None:
            warnings.warn(DT_LIMIT_IGNORED, UserWarning, stacklevel=3)
        return kete.fov.fov_state_check(
            states, fovs, include_asteroids=include_asteroids, non_gravs=non_gravs
        )
    # kete_ipac reads the object states as ecliptic, whatever their frame.
    states = [state.as_ecliptic for state in states]
    dt_limit_kwarg = {} if dt_limit is None else {"dt_limit": dt_limit}
    return kete.fov.fov_state_check(
        states, fovs, include_asteroids=include_asteroids, **dt_limit_kwarg
    )


def simstates_from_columns(
    desig: Any,
    jd: np.ndarray,
    pos: np.ndarray,
    vel: np.ndarray,
    center: np.ndarray,
    equatorial: np.ndarray,
) -> Any:
    """Return a `kete.SimultaneousStates` built from state columns.

    Parameters
    ----------
    desig : array-like of str, `pyarrow.Array`, or `pyarrow.ChunkedArray`
        Designations, one per state.
    jd : ndarray of shape (n,)
        TDB Julian dates.
    pos, vel : ndarray of shape (n, 3)
        Positions (au) and velocities (au/day).
    center : ndarray of shape (n,)
        NAIF IDs of the state centers.
    equatorial : ndarray of bool, shape (n,)
        `True` where `pos` and `vel` are equatorial, `False` where ecliptic.

    Notes
    -----
    This function writes the columns to a temporary Parquet file in the
    layout of the installed kete. Then ``SimultaneousStates.load_parquet``
    reads that file. This is faster than one `kete.State` call per row in
    Python.

    * kete_ipac (v1.x): the file keeps the frame of each row in a ``frame``
      column, so no vector is rotated.
    * kete (>=3.3): the file must be equatorial, so the ecliptic rows are
      rotated to the equatorial frame.
    """
    require_kete()
    if isinstance(desig, (pa.Array, pa.ChunkedArray)):
        desig = desig.cast(pa.string())
    else:
        desig = pa.array(desig, type=pa.string())
    pos = np.array(pos, dtype=float)
    vel = np.array(vel, dtype=float)
    equatorial = np.asarray(equatorial, dtype=bool)
    if KETE_GE_3_3:
        ecliptic = ~equatorial
        if ecliptic.any():
            pos[ecliptic] = ecl2eq(pos[ecliptic])
            vel[ecliptic] = ecl2eq(vel[ecliptic])
        frame = {}
        center = pa.array(center, type=pa.int32())
    else:
        frame = {"frame": np.where(equatorial, 1, 2).astype(np.int32)}
        center = pa.array(center, type=pa.int64())
    table = pa.table(
        {
            "desig": desig,
            "jd": np.asarray(jd, dtype=float),
            "x": pos[:, 0],
            "y": pos[:, 1],
            "z": pos[:, 2],
            "vx": vel[:, 0],
            "vy": vel[:, 1],
            "vz": vel[:, 2],
            **frame,
            "center": center,
        }
    )
    with tempfile.TemporaryDirectory(prefix="skyloc_states_") as tmpdir:
        path = f"{tmpdir}/states.parquet"
        pq.write_table(table, path, compression="none", use_dictionary=False)
        return kete.SimultaneousStates.load_parquet(path)


def propagate_n_body(
    states: Any,
    jd: Any,
    *,
    include_asteroids: bool = False,
    non_gravs: list[Any] | None = None,
    suppress_errors: bool = True,
) -> list[Any]:
    """``kete.propagate_n_body`` for both kete_ipac (v1.x) and kete (>=3.3).

    The planet kernels loaded in Kete cover a finite date range. A state
    whose epoch is outside that range cannot be propagated. kete_ipac (v1.x) returns
    NaN for that state, and kete (>=3.3) raises for the whole call. Here that
    state gets NaN position and velocity on both versions, and one ERROR log
    message gives the count, the covered range, and the designations.

    Parameters
    ----------
    states : iterable of `kete.State`
        States to propagate.
    jd : float or `kete.Time`
        Target TDB Julian date.
    include_asteroids, suppress_errors : bool, optional
        Passed to ``kete.propagate_n_body``.
    non_gravs : list of `kete.propagation.NonGravModel` or `None`, optional
        One entry per state, passed to ``kete.propagate_n_body``.

    Returns
    -------
    list of `kete.State`
        One state per input state, in input order.

    Raises
    ------
    ValueError
        If `jd` is outside the covered range, or if `suppress_errors` is
        `False` and a state epoch is outside it.

    Notes
    -----
    The covered range is the SPICE coverage of the Sun (NAIF ID 10)
    relative to the Solar System barycenter, as reported by
    ``kete.spice.loaded_object_info``. Kete needs this to move a state to
    the barycenter at its epoch.
    """
    from ._util import jd2float

    require_kete()
    states = list(states)
    jd = jd2float(jd)
    segments = np.array(
        [
            (jd2float(info.jd_start), jd2float(info.jd_end))
            for info in kete.spice.loaded_object_info(10)
            if info.center == 0
        ],
        dtype=float,
    ).reshape(-1, 2)
    span = f"JD {segments[:, 0].min():.1f} to {segments[:, 1].max():.1f}"

    def covered(epochs: np.ndarray) -> np.ndarray:
        epochs = epochs[:, None]
        return ((segments[:, 0] <= epochs) & (epochs <= segments[:, 1])).any(axis=1)

    if not covered(np.array([jd]))[0]:
        raise ValueError(
            f"Target JD {jd} is outside the loaded SPICE planet kernels ({span})."
        )
    inside = covered(np.array([jd2float(state.jd) for state in states], dtype=float))
    if inside.all():
        return list(
            kete.propagate_n_body(
                states,
                jd=jd,
                include_asteroids=include_asteroids,
                non_gravs=non_gravs,
                suppress_errors=suppress_errors,
            )
        )
    outside = [state.desig for state, ok in zip(states, inside) if not ok]
    message = (
        f"{len(outside)} of {len(states)} states have epochs outside the loaded "
        f"SPICE planet kernels ({span}), so Kete cannot propagate them"
    )
    if not suppress_errors:
        raise ValueError(f"{message}: {outside}")
    logger.error("%s. Their states are NaN: %s", message, outside)
    nan_vector = kete.Vector([nan, nan, nan], frame=kete.Frames.Ecliptic)
    result = [
        kete.State(
            desig=state.desig,
            jd=jd,
            pos=nan_vector,
            vel=nan_vector,
            center_id=state.center_id,
        )
        for state in states
    ]
    index = np.flatnonzero(inside)
    if index.size:
        propagated = kete.propagate_n_body(
            [states[i] for i in index],
            jd=jd,
            include_asteroids=include_asteroids,
            non_gravs=None if non_gravs is None else [non_gravs[i] for i in index],
            suppress_errors=suppress_errors,
        )
        for i, state in zip(index, propagated):
            result[i] = state
    return result
