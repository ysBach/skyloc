"""Tools related to ``State`` and ``Vector`` objects from kete."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np

from ..geometry import ecl2eq, eq2ecl, eq2gal, gal2eq
from ..utils import as_iter
from ._constants import KETE_ASTEROIDS_PHYSICS
from ._kete_import import kete, require_kete
from ._util import parse_frame

logger = logging.getLogger(__name__)

__all__ = [
    "make_kete_state",
    "select_states_by_desig",
    "select_cached_states",
    "ecl2eq",
    "eq2ecl",
    "eq2gal",
    "gal2eq",
]


def select_states_by_desig(
    states: Iterable[kete.State], desigs: Iterable[str]
) -> tuple[list[kete.State], set[str], set[str]]:
    """Select states whose designation is required, and report identity gaps.

    Matching is exact: ``state.desig`` and the entries of `desigs` are compared
    as-is, with no normalization or coercion. The caller decides what to do
    about the reported gaps.

    Parameters
    ----------
    states : iterable
        Objects exposing a `desig` attribute, such as :class:`~kete.State`.

    desigs : iterable of str
        Required designations.

    Returns
    -------
    selected : list
        The matching states, by reference, in input order. Repeated
        designations are all kept, so the caller can see them.

    missing : set
        Required designations that no state supplied.

    duplicates : set
        Required designations supplied by more than one state. Duplicates
        among states that are not required are ignored.
    """
    required = set(desigs)
    selected = []
    seen = set()
    duplicates = set()
    for state in states:
        desig = state.desig
        if desig not in required:
            continue
        if desig in seen:
            duplicates.add(desig)
        else:
            seen.add(desig)
        selected.append(state)
    return selected, required - seen, duplicates


_SPICE_ASTEROID_ALIASES = {
    alias: str(desig)
    for desig, info in KETE_ASTEROIDS_PHYSICS.items()
    for alias in (str(desig), str(info["name"]).lower(), str(info["spkid"]))
}


def _check_jd_tol(
    jd_tol: float, name: str = "jd_tol", *, allow_zero: bool = False
) -> float:
    """Validate a finite positive epoch tolerance in days.

    Set `allow_zero=True` to also accept `0`; `name` labels range errors.
    """
    jd_tol = float(jd_tol)
    if not np.isfinite(jd_tol) or jd_tol < 0 or (jd_tol == 0 and not allow_zero):
        kind = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be finite and {kind}.")
    return jd_tol


def select_cached_states(
    states: Iterable[kete.State],
    desigs: Iterable[str],
    *,
    drop_spice_aliases: bool = True,
    require_complete: bool = True,
    expected_jd: float | None = None,
    jd_tol: float = 1e-5,
) -> list[kete.State]:
    """Select a validated set of cached states for the requested designations.

    State order follows the cache. When `expected_jd` is supplied, each
    selected state must be within `jd_tol` days of that TDB epoch, matching
    the propagation skip tolerance used by `SSOLocator`.

    Parameters
    ----------
    states : iterable of kete.State
        States loaded from a cache.
    desigs : iterable of str
        Required orbit designations.
    drop_spice_aliases : bool, optional
        If `True`, discard cache entries for Kete-loaded asteroids identified
        by SBDB number, SPICE name, or SPICE ID. Default is `True`.
    require_complete : bool, optional
        If `True`, raise when any requested designation is absent. Duplicate
        requested states always raise. Default is `True`.
    expected_jd : float, optional
        Required TDB epoch for selected states. If omitted, epochs are not
        checked.
    jd_tol : float, optional
        Positive epoch tolerance in days. Used only when `expected_jd` is
        supplied. Default is `1e-5`.

    Returns
    -------
    list of kete.State
        Selected states in cache order, retaining the original state objects.

    Raises
    ------
    ValueError
        If a requested state is duplicated, required coverage is incomplete,
        or a selected state's epoch is invalid or outside `jd_tol`.
    """
    candidates = (
        state
        for state in states
        if not drop_spice_aliases
        or str(state.desig).lower() not in _SPICE_ASTEROID_ALIASES
    )
    selected, missing, duplicates = select_states_by_desig(candidates, desigs)

    if duplicates:
        duplicate = sorted(duplicates)[0]
        raise ValueError(f"Cached states contain duplicate designation {duplicate!r}.")
    if require_complete and missing:
        raise ValueError(
            f"Cached states are missing required designations: {sorted(missing)!r}."
        )

    if expected_jd is not None:
        expected_jd = float(expected_jd)
        if not np.isfinite(expected_jd):
            raise ValueError("expected_jd must be finite.")
        jd_tol = _check_jd_tol(jd_tol)
        for state in selected:
            try:
                state_jd = float(state.jd)
            except (AttributeError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Cached state {state.desig!r} has no numeric JD."
                ) from exc
            if not np.isfinite(state_jd):
                raise ValueError(f"Cached state {state.desig!r} has a non-finite JD.")
            if abs(state_jd - expected_jd) >= jd_tol:
                raise ValueError(
                    f"Cached state {state.desig!r} is at JD {state_jd:.12f}; "
                    f"expected {expected_jd:.12f} within {jd_tol:g} days."
                )

    return selected


def _state2list(states):
    """Normalize a single state or an iterable of states to a list."""
    if isinstance(states, (list, tuple)):
        return list(states)
    if isinstance(states, np.ndarray):
        return list(states.tolist())
    return [states]


@require_kete
def _state_as_hel_ecl(state):
    """Return a Kete state in the Sun-centred ecliptic frame.

    It never mutates the caller's state.
    """
    if not isinstance(state, kete.State):
        raise TypeError(f"Expected kete.State, got {type(state).__name__}.")
    if state.center_id == 10 and state.frame == kete.Frames.Ecliptic:
        return state
    try:
        return state.change_center(10).as_ecliptic
    except Exception as exc:
        raise ValueError(
            "Could not convert kete.State to a Sun-centred ecliptic state. "
            "Its center must be SPICE-resolvable at the state epoch."
        ) from exc


def _require_obs_epoch(observer_state, jd_tdb_obs, observer_kind):
    """Require a state-backed observer to be at the observation epoch."""
    observer_jd = float(observer_state.jd)
    if not np.isfinite(observer_jd):
        raise ValueError(f"{observer_kind} observer JD must be finite.")
    if observer_jd != jd_tdb_obs:
        raise ValueError(
            f"{observer_kind} observer JD must exactly equal jd_tdb_obs; "
            f"got {observer_jd:.12f} and {jd_tdb_obs:.12f}."
        )


def _validated_xyz(vec: "kete.Vector", what: str) -> tuple[np.ndarray, "kete.Vector"]:
    """Return finite Cartesian components from an ecliptic Kete vector."""
    xyz = np.array([vec[0], vec[1], vec[2]], dtype=float)
    if not np.all(np.isfinite(xyz)):
        raise ValueError(f"{what} position must be finite.")
    return xyz, vec


@require_kete
def _as_kete_vector(value, frame=None):
    """Return `value` as a `kete.Vector`.

    Parameters
    ----------
    value : array_like or `kete.Vector`
        If `kete.Vector`, returned unchanged. Otherwise treated as a numeric
        array_like and wrapped in a `kete.Vector`.

    frame : `kete.Frames`, str, or None, optional
        Frame of the array-like `value`. Ignored if `value` is already a
        `kete.Vector`. If `None`, defaults to `kete.Frames.Ecliptic`. If
        a `str`, parsed via `parse_frame`.
    """
    if isinstance(value, kete.Vector):
        return value
    frame = kete.Frames.Ecliptic if frame is None else parse_frame(frame)
    return kete.Vector(value, frame=frame)


@require_kete
def _resolve_obs_pos(observer, jd_tdb_obs, *, frame=None):
    """Resolve observer into Cartesian xyz array and kete.Vector.

    Parameters
    ----------
    observer : object
        One of `~kete.State`, `~kete.Vector`, `~skyloc.FOVCollection`, `~kete.FOV`
        object, or array_like with shape (3,). States and state-backed FOV
        observers are converted to Sun-centred ecliptic coordinates. Vectors
        are converted only in frame and arrays must already represent
        heliocentric positions.
    jd_tdb_obs : float
        Observation epoch JD (TDB). State-backed observer inputs must have
        exactly this epoch. Epochless vectors and arrays are accepted.
    frame : kete.Frames, str, or None, optional
        Frame of an array-like observer. `None` assumes
        `kete.Frames.Ecliptic`. The value is ignored, with a warning, for
        State, Vector, and FOV inputs because they carry their own frame.

    Returns
    -------
    xyz : np.ndarray
        Observer position in heliocentric ecliptic J2000 coordinates (AU),
        shape (3,).
    vec : kete.Vector
        Observer position as a kete.Vector.
    """
    from .fov import FOVCollection

    if frame is not None and (
        isinstance(observer, (kete.State, kete.Vector, FOVCollection))
        or (hasattr(observer, "observer") and hasattr(observer.observer, "pos"))
    ):
        logger.warning(
            "frame is ignored because this observer input carries its own frame."
        )

    if isinstance(observer, kete.State):
        _require_obs_epoch(observer, jd_tdb_obs, "State")
        return _validated_xyz(_state_as_hel_ecl(observer).pos, "Observer state")

    if isinstance(observer, kete.Vector):
        return _validated_xyz(observer.as_ecliptic, "Observer vector")

    if isinstance(observer, FOVCollection):
        if len(observer) == 0:
            raise ValueError(
                "FOVCollection is empty; cannot resolve observer position."
            )
        if len(observer) > 1:
            logger.warning(
                "FOVCollection has %d FOVs; using observer from the first FOV.",
                len(observer),
            )
        _require_obs_epoch(observer[0].observer, jd_tdb_obs, "FOVCollection")
        return _validated_xyz(
            _state_as_hel_ecl(observer[0].observer).pos,
            "FOVCollection observer",
        )

    if hasattr(observer, "observer") and hasattr(observer.observer, "pos"):
        _require_obs_epoch(observer.observer, jd_tdb_obs, "FOV")
        return _validated_xyz(_state_as_hel_ecl(observer.observer).pos, "FOV observer")

    xyz = np.asarray(observer, dtype=float).reshape(-1)
    if xyz.shape != (3,):
        raise ValueError(
            "observer must be kete.State, kete.Vector, FOV/FOVCollection, "
            "or array_like with shape (3,)."
        )
    if not np.all(np.isfinite(xyz)):
        raise ValueError("Observer array must contain only finite values.")
    return _validated_xyz(_as_kete_vector(xyz, frame).as_ecliptic, "Observer array")


@require_kete
def make_kete_state(
    state_desig,
    jd_tdb,
    pos_au,
    vel_aupd,
    center_id=399,
    pos_frame=None,
    vel_frame=None,
):
    """Convenience function to create a `kete.State` object.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    state_desig : str
        Name of the observer `State` used in the RectanlgeFOV object.

    jd_tdb : float or `kete.Time`
        The time of the state in TDB jd time, see `kete.Time`.

    pos_au, vel_aupd : array_like or `kete.Vector`
        Position and velocity of the object in au and au/day, respectively,
        with respect to the center (`center_id`).
        Can be either numeric arrays or existing `kete.Vector` objects.
        If `kete.Vector` objects are provided, their existing frames are used
        and `pos_frame`/`vel_frame` parameters are ignored for those inputs.

    pos_frame, vel_frame : `kete.Frames`, str, or None, optional
        The frame of the position and velocity. Default is None, which uses
        `kete.Frames.Ecliptic`. Only used when `pos_au`/`vel_aupd` are numeric
        arrays (not `kete.Vector` objects).
    """
    pos = _as_kete_vector(pos_au, pos_frame)
    vel = _as_kete_vector(vel_aupd, vel_frame)

    return kete.State(
        desig=state_desig,
        jd=jd_tdb,
        pos=pos,
        vel=vel,
        center_id=center_id,
    )


def _broadcast_or_validate_length(value, nsize, name):
    """Broadcast a scalar `value` to `nsize` copies, or validate its length.

    Backs the per-epoch parameters of `make_kete_states`: a scalar (or a
    `str`/`bytes`) is repeated for every epoch, while an array-like value
    must already have length `nsize`.
    """
    if np.ndim(value) == 0 or isinstance(value, (str, bytes)):
        return as_iter(value, nsize)
    values = list(value)
    if len(values) != nsize:
        raise ValueError(
            f"`{name}` must be a scalar or have the same length as `jd_tdb`. "
            f"Got {len(values) = } and {nsize = }."
        )
    return values


# FIXME: Under Development
@require_kete
def make_kete_states(
    state_desig,
    jd_tdb,
    pos_au,
    vel_aupd,
    center_id=399,
    pos_frame=None,
    vel_frame=None,
):
    """Convenience function to create one or many `kete.State` object(s).

    **Requires kete**: This function needs kete to be installed.

    Parameters
    ----------
    state_desig : str or array_like of str
        Name of the observer `State`. If `jd_tdb` is a scalar, this must be
        a single `str`. If `jd_tdb` is array-like, this may be a single
        `str` (broadcast to every epoch) or an array-like of `str` with the
        same length as `jd_tdb`.

    jd_tdb : float or `kete.Time` or array_like
        The time of the state in TDB jd time, see `kete.Time`.
        If this is array-like, this function will create a list of `kete.State`
        objects.

    pos_au, vel_aupd : array_like or `kete.Vector`
        Position and velocity of the object in au and au/day, respectively,
        with respect to the center (`center_id`).
        Can be either numeric arrays or existing `kete.Vector` objects.
        If `kete.Vector` objects are provided, their existing frames are used
        and `pos_frame`/`vel_frame` parameters are ignored for those inputs.
        If `jd_tdb` is array-like, these should also be array-like with
        the same length as `jd_tdb` along the first axis, holding one
        numeric array or `kete.Vector` per epoch.

    center_id : int, array-like, optional
        The NAIF ID of the center of the state. Default is `399` (Earth).
        If array-like, it should have the same length as `jd_tdb`.

    pos_frame, vel_frame : `kete.Frames`, str, None, or array-like of such, optional
        The frame of the position and velocity. Default is None, which uses
        `kete.Frames.Ecliptic`. Only used when the corresponding `pos_au`/
        `vel_aupd` entry is numeric (not a `kete.Vector`).
        If array-like, it should have the same length as `jd_tdb`.

    Returns
    -------
    `kete.State` or list of `kete.State`
        A single state when `jd_tdb` is scalar; otherwise a list with one
        state per epoch, in the same order as `jd_tdb`.
    """
    if np.ndim(jd_tdb) == 0:
        return make_kete_state(
            state_desig,
            jd_tdb,
            pos_au,
            vel_aupd,
            center_id=center_id,
            pos_frame=pos_frame,
            vel_frame=vel_frame,
        )

    jd_list = list(jd_tdb)
    nsize = len(jd_list)

    pos_list = list(pos_au)
    vel_list = list(vel_aupd)
    if len(pos_list) != nsize:
        raise ValueError(
            f"`pos_au` and `jd_tdb` must have the same length along the first axis. "
            f"Got {len(pos_list) = } and {nsize = }."
        )
    if len(vel_list) != nsize:
        raise ValueError(
            f"`vel_aupd` and `jd_tdb` must have the same length along the first axis. "
            f"Got {len(vel_list) = } and {nsize = }."
        )

    desig_iter = _broadcast_or_validate_length(state_desig, nsize, "state_desig")
    center_iter = _broadcast_or_validate_length(center_id, nsize, "center_id")
    pos_frame_iter = _broadcast_or_validate_length(pos_frame, nsize, "pos_frame")
    vel_frame_iter = _broadcast_or_validate_length(vel_frame, nsize, "vel_frame")

    return [
        make_kete_state(
            _desig,
            _jd,
            _pos,
            _vel,
            center_id=_cen,
            pos_frame=_pf,
            vel_frame=_vf,
        )
        for _jd, _pos, _vel, _desig, _cen, _pf, _vf in zip(
            jd_list,
            pos_list,
            vel_list,
            desig_iter,
            center_iter,
            pos_frame_iter,
            vel_frame_iter,
        )
    ]
