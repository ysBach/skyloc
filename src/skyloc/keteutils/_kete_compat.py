"""Work around Kete's near-parabolic eccentricity conversion bug.

Some Kete builds round eccentricities close to 1.0 to exactly 1.0 when
converting MPC orbit tables to states. This incorrectly turns slightly
elliptic or hyperbolic orbits into parabolic ones.

This module:

1. Checks once, at import, whether the installed Kete version has this bug.
2. Provides `table_to_states`, which Skyloc calls instead of
   ``kete.mpc.table_to_states``.
3. That function corrects only rows with eccentricity near 1.0 and lets Kete
   handle all other rows normally.

Kete itself is never modified. ``kete.mpc.table_to_states`` keeps its own
behavior, so code calling Kete directly always sees plain Kete results.
"""

from __future__ import annotations

from math import cos, isfinite, nan, radians, sin, sqrt
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import spiceypy

from ._kete_import import KETE_AVAILABLE, kete, require_kete

__all__ = ["table_to_states", "KETE_ECCPARA_FIX_NEEDED", "KETE_ECCPARA_FIX_REASON"]

# Bounds of the affected IPAC conversion branches, including their endpoints.
# The older/narrower Kete branch uses 1e-4; detection covers both widths.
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
    # Preserve the previous float-array normalization of None to NaN, so
    # missing elements still receive the same finite-value validation error.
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
        isfinite(e)
        and isfinite(q)
        and isfinite(epoch)
        and isfinite(peri_time)
        and isfinite(inc)
        and isfinite(node)
        and isfinite(arg)
    ):
        raise ValueError(
            "Orbital elements with eccentricity near unity must all be finite."
        )
    if q <= 0 or e < 0:
        raise ValueError(
            "Perihelion distance must be positive and eccentricity nonnegative."
        )

    dt = epoch - peri_time
    if not isfinite(dt):
        raise ValueError("Epoch difference must be finite.")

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


def _needs_eccpara_fix(kete_module: ModuleType) -> bool:
    """Check whether this Kete version has the near-parabolic rounding bug.

    The check converts test orbits with eccentricities close to 1.0 (``1.0 -
    _ECCPARA_LIMIT``, ``1.0 + _ECCPARA_LIMIT``). If Kete produces exactly the
    same state for different eccentricities, those values have been incorrectly
    rounded to a parabola.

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
        converter = kete_module.mpc.table_to_states
        mu = float(kete_module.constants.SUN_GM)
        if not callable(converter) or not np.isfinite(mu) or mu <= 0:
            raise ValueError("Missing converter or invalid solar GM")
        eccentricities = [1.0, 1.0 - _ECCPARA_LIMIT, 1.0 + _ECCPARA_LIMIT]
        for width in (_ECCPARA_LIMIT, 1e-4):
            eccentricities.extend([1.0 - width / 2, 1.0 + width / 2])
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
    _needs_eccpara_fix(kete) if KETE_AVAILABLE else None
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

    Use this instead of ``kete.mpc.table_to_states``. It gives Kete's own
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
       the whole table goes to ``kete.mpc.table_to_states``.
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
    if not eccpara_fix or not KETE_ECCPARA_FIX_NEEDED or len(table) == 0:
        return kete.mpc.table_to_states(table)
    ecc = table["ecc"]
    affected = (
        ((ecc >= 1.0 - _ECCPARA_LIMIT) & (ecc <= 1.0 + _ECCPARA_LIMIT))
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    if not np.any(affected):
        return kete.mpc.table_to_states(table)
    # Positional indexing preserves order even with duplicate index labels.
    corrected = iter(
        _elements_to_state(kete, row)
        for row in table.iloc[np.flatnonzero(affected)].itertuples()
    )
    ordinary = iter(kete.mpc.table_to_states(table.iloc[np.flatnonzero(~affected)]))
    return [next(corrected) if fix else next(ordinary) for fix in affected]
