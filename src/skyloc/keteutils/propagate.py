"""Orbit propagation and geometry calculation utilities using kete.

Provides functions for converting orbital-element DataFrames to kete
``State`` objects, propagating them via n-body integration, computing
observer-centric geometries (phase angle, distances, RA/Dec, ecliptic
coordinates), and constructing non-gravitational force models.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..geometry import calc_subpoints, ecl2eq, eq2gal, observer_geometry, sky_motion_pa
from ._constants import KETE_ASTEROIDS_PHYSICS
from ._kete_compat import table_to_states
from ._kete_import import kete, require_kete

logger = logging.getLogger(__name__)

__all__ = [
    "make_nongravs_models",
    "prepare_nbody_orbits",
    "CachedOrbPropagator",
    "nongrav_parameters",
    "orb2state_propagate",
    "calc_geometries",
    "replace_loaded_with_spice",
]

DEGPERDAY2ARCSECPERMIN = 3600 / (24 * 60)


def prepare_nbody_orbits(
    orb: pd.DataFrame,
    m_ng: bool | np.ndarray | pd.Series | list[bool] | None = None,
    *,
    use_nongravs: bool = True,
    drop_major_asteroids: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any] | None]:
    """Partition an orbit table into n-body rows and SPICE-asteroid rows.

    The five large asteroids kete loads as perturbers (1 Ceres, 2 Pallas,
    4 Vesta, 10 Hygiea, 704 Interamnia) can report self-impacts when they are
    themselves propagated, so they are handled through SPICE rather than
    n-body integration. This is the single place that decides which rows take
    which path.

    Parameters
    ----------
    orb : pandas.DataFrame
        Orbit table containing a `"desig"` column. Never mutated; the index and
        row order of both partitions are inherited unchanged.

    m_ng : bool, array-like of bool, optional
        Passed unchanged to :func:`~skyloc.make_nongravs_models`;
        see that function for mask semantics. Array masks must align
        positionally with the full input `orb`, before filtering.

    use_nongravs : bool, optional
        Whether to build non-gravitational models. Default is `True`.

    drop_major_asteroids : bool, optional
        If `True`, exclude the SPICE asteroids from `nbody_orb`. The
        `spice_orb` partition is returned either way. Default is `True`.

    Returns
    -------
    nbody_orb : pandas.DataFrame
        Rows to propagate by n-body integration.

    spice_orb : pandas.DataFrame
        Rows for the SPICE asteroids, independent of
        `drop_major_asteroids`.

    models_by_desig : dict or None
        A mapping covering every row of `orb`, or `None` when `use_nongravs` is
        `False` or `nbody_orb` is empty. Otherwise, an all-`False` `m_ng` mask
        produces a mapping whose values are all `None`.

    Raises
    ------
    ValueError
        If `"desig"` is absent, holds missing values, is not entirely
        `str`, or contains duplicates.

    Notes
    -----
    Numeric designations are rejected rather than coerced: silently casting
    them would change object identity, cached-state matching and spin-model
    keys. Models are built from the full `orb` so `m_ng` stays positionally
    valid; rows excluded from `nbody_orb` still reach
    :func:`~skyloc.make_nongravs_models` and their
    models are simply unused.

    Validation inspects the values themselves rather than the column dtype, so
    `object`, `string` and categorical ``"desig"`` columns behave identically.
    """
    if "desig" not in orb.columns:
        raise ValueError("orb must have a 'desig' column.")

    desigs = orb["desig"]
    if desigs.isna().any():
        raise ValueError("orb['desig'] must not contain missing values.")
    if len(orb):
        inferred = pd.api.types.infer_dtype(desigs.to_numpy(), skipna=False)
        if inferred != "string":
            raise ValueError(
                "orb['desig'] must contain only str designations; got inferred "
                f"type {inferred!r}. Numeric designations are rejected because "
                "coercing them would change object identity and spin keys."
            )
    if desigs.duplicated().any():
        dups = sorted(set(desigs[desigs.duplicated()]))
        raise ValueError(f"Duplicate orbit designation(s): {dups}")

    spice_mask = desigs.isin(set(KETE_ASTEROIDS_PHYSICS))
    spice_orb = orb.loc[spice_mask].copy()
    nbody_orb = orb.loc[~spice_mask] if drop_major_asteroids else orb

    if not use_nongravs or len(nbody_orb) == 0:
        return nbody_orb, spice_orb, None

    models = make_nongravs_models(orb, m_ng)
    if len(models) != len(orb):
        raise RuntimeError(
            f"make_nongravs_models returned {len(models)} models "
            f"for {len(orb)} orbit rows."
        )
    return nbody_orb, spice_orb, dict(zip(desigs, models))


@require_kete
def replace_loaded_with_spice(states, jd):
    """Replace states of loaded asteroids with SPICE data.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    When `include_asteroids=True` is used in `kete.propagate_n_body`, the 5 large
    asteroids (Ceres, Pallas, Vesta, Hygiea, Interamnia) are used as perturbers.
    If these objects are also being propagated, `kete` may produce NaN or inaccurate
    states due to self-collision detection. This function replaces those states
    with authoritative SPICE data.

    Parameters
    ----------
    states : list of `~kete.State`
        The propagated states from `kete.propagate_n_body`.

    jd : float
        The JD (TDB) at which to fetch SPICE states.

    Returns
    -------
    new_states : list of `~kete.State`
        States with loaded asteroids replaced by SPICE data.

    Notes
    -----
    This function checks each state's designation against the 5 loaded asteroids
    (by SBDB number or name) and replaces matching states with SPICE-fetched data.
    Non-matching states are passed through unchanged.
    """
    # Loaded asteroid designations (SBDB numbers) and names
    loaded_desigs = set(KETE_ASTEROIDS_PHYSICS.keys())  # {"1", "2", "4", "10", "704"}
    loaded_names = {v["name"]: d for d, v in KETE_ASTEROIDS_PHYSICS.items()}

    new_states = []
    for state in states:
        desig = state.desig
        matched_name = None

        # Check by designation (e.g., "2") or by name (e.g., "pallas")
        if desig in loaded_desigs:
            matched_name = KETE_ASTEROIDS_PHYSICS[desig]["name"]
        elif desig.lower() in loaded_names:
            matched_name = desig.lower()

        if matched_name is not None:
            spice_state = kete.spice.get_state(matched_name, jd)
            new_states.append(spice_state)
            logger.debug("Replaced n-body state for %s with SPICE data", desig)
        else:
            new_states.append(state)

    return new_states


# Bump only when cache interpretation changes without changing fingerprint inputs.
_NBODY_CACHE_VERSION = 1


class CachedOrbPropagator:
    """Prepare a fixed orbit catalog for repeated n-body propagation.

    Use this optionally after ``orb, m_ng = fetch_orb(...)`` when repeated
    propagation or shared state caches are needed. `fetch_orb` still supplies
    orbit data; locators still receive `orb` alongside the propagated states.

    Source states, non-gravitational models, and their fingerprint are built
    once. SPICE perturbers are excluded using `prepare_nbody_orbits`.
    Exclusion matches exact SBDB numbers. Names and SPICE IDs for those five
    bodies are rejected; use their SBDB numbers in `orb['desig']` instead.
    Construct a new catalog when the orbital elements or force settings change.

    Parameters
    ----------
    orb : pandas.DataFrame
        Orbital elements accepted by `table_to_states`, with unique string
        `desig` values. The input table is not modified.
    m_ng : bool or array-like of bool, optional
        Rows with non-gravitational acceleration, aligned with the full input
        table. If absent, inferred by `nongrav_parameters`.
    use_nongravs : bool, optional
        Use the orbit table's comet acceleration parameters. Defaults to `True`.
    include_asteroids, suppress_errors : bool, optional
        Fixed options passed to Kete propagation. Both default to `True`.
        Kete may return NaN vectors for failed objects with `suppress_errors`.
        Chained NaN states stay failed; propagation does not retry those objects
        from orbital elements.

    Notes
    -----
    Cache identity includes the actual source vectors, normalized force
    parameters, propagation settings, and Kete version. A Kete version change
    therefore rebuilds caches. Changes to kernels or a locally modified Kete
    build with an unchanged version require discarding old caches and warm
    starts.

    Each cache is one Parquet file with its fingerprint and TDB epoch stored
    in the file's metadata. Moving or renaming that file preserves the cache.
    Missing or invalid metadata causes a rebuild.
    """

    @require_kete
    def __init__(
        self,
        orb: pd.DataFrame,
        m_ng: bool | Iterable[bool] | None = None,
        *,
        use_nongravs: bool = True,
        include_asteroids: bool = True,
        suppress_errors: bool = True,
    ) -> None:
        from .statevec import _SPICE_ASTEROID_ALIASES, select_cached_states

        nbody_orb, _, _ = prepare_nbody_orbits(orb, use_nongravs=False)
        for desig in nbody_orb["desig"]:
            sbdb_desig = _SPICE_ASTEROID_ALIASES.get(desig.lower())
            if sbdb_desig is not None:
                raise ValueError(
                    f"Reserved SPICE asteroid alias {desig!r}; use SBDB "
                    f"designation {sbdb_desig!r} in orb['desig']."
                )
        parameters = (
            nongrav_parameters(orb, m_ng)
            if use_nongravs and len(nbody_orb)
            else [None] * len(orb)
        )
        parameters = dict(zip(orb["desig"], parameters))
        self._states = tuple(table_to_states(nbody_orb)) if len(nbody_orb) else ()
        self._desigs = tuple(nbody_orb["desig"])
        self._include_asteroids = include_asteroids
        self._suppress_errors = suppress_errors
        self._models = {
            desig: None
            if parameters[desig] is None
            else kete.propagation.NonGravModel.new_comet(**parameters[desig])
            for desig in self._desigs
        }
        select_cached_states(self._states, self._desigs, drop_spice_aliases=False)
        digest = hashlib.sha256()
        for state in sorted(self._states, key=lambda state: state.desig):
            record = (
                state.desig,
                float(state.jd),
                list(state.pos),
                list(state.vel),
                str(state.frame),
                int(state.center_id),
                parameters[state.desig],
            )
            digest.update(json.dumps(record, sort_keys=True).encode())
            digest.update(b"\n")
        settings = (
            _NBODY_CACHE_VERSION,
            version("kete"),
            include_asteroids,
            suppress_errors,
        )
        digest.update(json.dumps(settings).encode())
        self._fingerprint = digest.hexdigest()

    def load_cache(
        self, path: str | Path, *, jd: float | None = None, jd_tol: float = 1e-5
    ) -> kete.SimultaneousStates | None:
        """Load a compatible cache, optionally requiring a particular TDB JD.

        With `jd=None`, accept its stored epoch for use as a warm start.
        Missing files, incompatible metadata, or invalid coverage/epoch return
        `None`. Permission and other I/O errors propagate.

        Each cached epoch must differ from `jd` by less than `jd_tol` days
        (default `1e-5`). The tolerance must be finite and positive; with
        `jd=None`, the requested-epoch check is skipped. Cached states retain
        their stored epoch. The footer-vs-state check keeps `1e-5` days.
        """
        from .statevec import _check_jd_tol, select_cached_states

        if jd is not None and not np.isfinite(jd):
            raise ValueError("jd must be finite.")
        # Outside the try below, which turns ValueError into a cache miss.
        jd_tol = _check_jd_tol(jd_tol)
        path = Path(path)
        try:
            # Kete maps filesystem errors to ValueError. Check access with
            # Python first so permission failures remain visible to callers.
            with path.open("rb") as stream:
                metadata = pq.read_metadata(stream).metadata or {}
                if (
                    metadata.get(b"skyloc.nbody.fingerprint")
                    != self._fingerprint.encode()
                ):
                    return None
                epoch = float(metadata.get(b"skyloc.nbody.jd", b"nan"))
                if not np.isfinite(epoch):
                    return None
                cached = kete.SimultaneousStates.load_parquet(str(path))
                # Kete reopens the filename; reject a replacement that occurred
                # between reading provenance and loading the states.
                if not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                    return None
            # Integrity check: default tolerance, never the user's.
            states = select_cached_states(
                cached.states,
                self._desigs,
                drop_spice_aliases=False,
                expected_jd=epoch,
            )
            if jd is not None:
                select_cached_states(
                    states,
                    self._desigs,
                    drop_spice_aliases=False,
                    expected_jd=jd,
                    jd_tol=jd_tol,
                )
        except (FileNotFoundError, ValueError) as exc:
            logger.info("Ignoring cache %s: %s", path, exc)
            return None
        return kete.SimultaneousStates(states)

    def propagate(
        self,
        jd: float,
        *,
        output: str | Path,
        initial_states: Iterable[kete.State] | None = None,
        overwrite: bool = False,
        jd_tol: float = 1e-5,
    ) -> kete.SimultaneousStates | None:
        """Load or compute this catalog's states at one TDB Julian date.

        `initial_states` must cover the catalog exactly once and originate
        from this catalog's dynamics. Pass states returned by `load_cache`
        or an earlier `propagate` call. Invalid explicit seeds raise.
        With no seed, propagation starts from the orbital-element states.

        `overwrite=True` recomputes even if the output cache is compatible.
        `jd_tol` (days, finite and positive) is how far a cached epoch may
        differ from `jd` and still be reused; cached states keep their stored
        epoch. It does not affect the check on newly integrated states.
        An empty ordinary catalog returns `None`. Output validation and
        propagation errors leave an existing cache untouched. Concurrent
        writers to the same output path are not supported.

        Notes
        -----
        A private temporary directory beside `output` holds the new file until
        states and metadata have been written. Replacement preserves the old
        cache on earlier errors. The published file uses normal process-umask
        permissions. Normal exit and Python exceptions remove the staging
        directory; a forced kill can leave it behind, but readers ignore it.
        No companion file or permanent cache directory is required.

        Kete supplies the Parquet schema. PyArrow reads and rewrites that table
        to add metadata without changing its column types or values. This
        costs one additional table read/write. Atomic replacement does not
        guarantee power-loss durability.
        """
        from .statevec import _check_jd_tol, select_cached_states

        jd = float(jd)
        if not np.isfinite(jd):
            raise ValueError("jd must be finite.")
        jd_tol = _check_jd_tol(jd_tol)
        states = (
            list(self._states)
            if initial_states is None
            else select_cached_states(
                initial_states, self._desigs, drop_spice_aliases=False
            )
        )
        if not self._states:
            return None
        if not overwrite:
            cached = self.load_cache(output, jd=jd, jd_tol=jd_tol)
            if cached is not None:
                return cached
        propagated = kete.propagate_n_body(
            states,
            jd=jd,
            include_asteroids=self._include_asteroids,
            non_gravs=[self._models[state.desig] for state in states],
            suppress_errors=self._suppress_errors,
        )
        result = kete.SimultaneousStates(
            # Fresh output keeps the default tolerance, independent of jd_tol.
            select_cached_states(
                propagated, self._desigs, drop_spice_aliases=False, expected_jd=jd
            )
        )
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{path.name}.", dir=path.parent
        ) as staging:
            temporary = Path(staging) / path.name
            result.save_parquet(str(temporary))
            with pq.ParquetFile(temporary) as source:
                table = source.read()
            table = table.replace_schema_metadata(
                {
                    **(table.schema.metadata or {}),
                    b"skyloc.nbody.fingerprint": self._fingerprint.encode(),
                    b"skyloc.nbody.jd": str(jd).encode(),
                }
            )
            pq.write_table(table, temporary)
            temporary.replace(path)
        return result


def nongrav_parameters(
    orb: pd.DataFrame,
    m_ng: bool | Iterable[bool] | None = None,
    c_a1: str = "A1",
    c_a2: str = "A2",
    c_a3: str = "A3",
    c_dt: str = "DT",
    alpha: float | np.ndarray = 0.1112620426,
    r_0: float | np.ndarray = 2.808,
    m: float | np.ndarray = 2.15,
    n: float | np.ndarray = 5.093,
    k: float | np.ndarray = 4.6142,
    c_alpha: str = "alpha",
    c_r0: str = "r_0",
    c_m: str = "m",
    c_n: str = "n",
    c_k: str = "k",
) -> list[dict[str, float] | None]:
    """Normalize the comet acceleration parameters used to construct Kete models.

    Parameters
    ----------
    orb : pandas.DataFrame
        Source orbit table. Row order is preserved and the input is unchanged.
    m_ng : bool or array-like of bool, optional
        Rows that use a model. If absent, a nonzero normalized A1, A2, A3, or DT
        selects the row. Absent columns, missing values, and nonnumeric values
        count as zero.
    c_a1, c_a2, c_a3, c_dt : str, optional
        Source column names. A1/A2/A3 are in AU/day²; DT is in days.
    alpha, r_0, m, n, k : float or array-like, optional
        Radial-law defaults. `r_0` is in AU; the other values are dimensionless.
        Scalars fill missing entries; arrays replace the column and must align
        with the full input table.
    c_alpha, c_r0, c_m, c_n, c_k : str, optional
        Source column names for the radial-law parameters.

    Returns
    -------
    list of dict or None
        One constructor-argument dictionary per selected row, otherwise `None`.
        These exact values can be used for both model construction and caching.
    """
    # Broadcast parameters to match orb length if needed
    nobj = len(orb)

    if m_ng is None:
        force_columns = [c for c in (c_a1, c_a2, c_a3, c_dt) if c in orb.columns]
        m_ng = (
            orb[force_columns]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .ne(0.0)
            .any(axis=1)
        )

    if isinstance(m_ng, bool):
        m_ng = np.array([m_ng] * nobj)
    else:  # must be array-like of bool
        m_ng = np.asarray(m_ng, dtype=bool)  # avoid copy if possible
        if len(m_ng) != nobj:
            raise ValueError(f"{len(m_ng)=} does not match number of objects {nobj}")

    orb_ng = orb.loc[m_ng].copy()

    # Sanitize nongrav numeric columns. Missing/invalid values are treated as
    # "not provided" and default to zero to avoid constructing models with NaN.
    # This is especially important for DT, because dt=NaN can propagate as an
    # error and then become NaN states when suppress_errors=True.
    for col in [c_a1, c_a2, c_a3, c_dt]:
        if col in orb_ng.columns:
            orb_ng[col] = pd.to_numeric(orb_ng[col], errors="coerce").fillna(0.0)
        else:
            orb_ng[col] = 0.0

    for col, val in zip(
        [c_alpha, c_r0, c_m, c_n, c_k],
        [alpha, r_0, m, n, k],
    ):
        if np.ndim(val) == 0:
            if col in orb_ng.columns:
                orb_ng[col] = orb_ng[col].fillna(val)
            else:
                orb_ng[col] = val
            continue

        values = np.asarray(val)
        if values.ndim != 1 or values.size != nobj:
            raise ValueError(
                f"Array default for {col!r} must be one-dimensional with length {nobj}; "
                f"got shape {values.shape}."
            )
        orb_ng[col] = values[m_ng]

    names = ["a1", "a2", "a3", "dt", "alpha", "r_0", "m", "n", "k"]
    columns = [c_a1, c_a2, c_a3, c_dt, c_alpha, c_r0, c_m, c_n, c_k]
    parameters = [None] * nobj
    for index, values in zip(
        np.flatnonzero(m_ng), orb_ng[columns].itertuples(index=False, name=None)
    ):
        values = [float(value) for value in values]
        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-gravitational parameters must be finite (row {index})."
            )
        parameters[index] = dict(zip(names, values))
    return parameters


@require_kete
def make_nongravs_models(
    orb: pd.DataFrame, m_ng: bool | Iterable[bool] | None = None, **kwargs: Any
) -> np.ndarray:
    """Build Kete comet models from normalized orbit-table parameters.

    Parameters
    ----------
    orb : pandas.DataFrame
        Source orbit table, with one output entry per row.
    m_ng : bool or array-like of bool, optional
        Rows using non-gravitational acceleration.
    **kwargs
        Column names and radial-law defaults accepted by `nongrav_parameters`.

    Returns
    -------
    numpy.ndarray
        Kete models, with `None` for rows without non-gravitational forces.
    """
    parameters = nongrav_parameters(orb, m_ng, **kwargs)
    return np.array(
        [
            None if row is None else kete.propagation.NonGravModel.new_comet(**row)
            for row in parameters
        ],
        dtype=object,
    )


def orb2state_propagate(
    orb,
    jd,
    include_asteroids=False,
    non_gravs=None,
    suppress_errors=True,
    output=None,
    overwrite=False,
):
    """Convert the orbit file to state vector and propagate the orbit.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    orb : pd.DataFrame
        Orbit file with columns of orbital elements.

    jd : float
        A JD (TDB) to propagate the initial states to.

    include_asteroids : bool, optional
        If this is `True`, the computation will include the largest 5 asteroids.
        The asteroids are: Ceres, Pallas, Interamnia, Hygiea, and Vesta.
        Default is `False`.

    non_gravs : list
        A list of non-gravitational terms for each object. If provided, then
        every object must have an associated `NonGravModel` or `None`.
        Default is `None`.

    suppress_errors : bool, optional
        If `True`, errors during propagation will return NaN for the relevant
        state vectors, but propagation will continue. Default is `True`.

    output : str, optional
        If provided, save the propagated states to a parquet file.
        Default is `None`.

    overwrite : bool, optional
        If `True`, re-do the calculation and overwrite the existing output file
        if it exists. If `False`, the `output` will be loaded if it exists.

    Returns
    -------
    states : list of `~kete.State`
        The initial states of the objects in the orbit file.

    states0 : list of `~kete.State`
        The propagated states of the objects at the given JD.

    """
    require_kete()

    if output is not None and Path(output).exists() and not overwrite:
        states = None
        states0 = kete.SimultaneousStates.load_parquet(output)

    else:
        # Convert to kete State object
        try:
            states = table_to_states(orb)
        except AttributeError:
            # in case desig is index, not in column.
            orb["desig"] = orb.index
            states = table_to_states(orb)
            del orb["desig"]

        states0 = kete.propagate_n_body(
            states,
            jd=jd,
            include_asteroids=include_asteroids,
            non_gravs=non_gravs,
            suppress_errors=suppress_errors,
        )

        if output is not None:
            kete.SimultaneousStates(states0).save_parquet(str(output))

    return states, states0


def _obs2moon_light_time(jd_obs, center2obs_xyz, center, frame):
    """Observer -> Moon vector [AU] at the light-time corrected Moon epoch.

    The Moon is evaluated at ``jd_obs - tau`` with ``tau = |obs2moon| / c``,
    found by two fixed-point iterations from the geometric Moon at `jd_obs`.
    Each iteration reduces the epoch error by about ``v/c ~ 1e-4`` (``v`` is
    the Moon's speed in the `center` frame, ~30 km/s heliocentric). The
    position error after two iterations is at most about 0.4 mm.
    """
    obs2moon = None
    ltime = 0.0
    for _ in range(3):  # geometric Moon, then two light-time iterations
        moon = kete.spice.get_state("moon", jd_obs - ltime, center=center, frame=frame)
        obs2moon = np.asarray(list(moon.pos), dtype=np.float64) - center2obs_xyz
        ltime = np.linalg.norm(obs2moon) / kete.constants.SPEED_OF_LIGHT_AUDAY
    return obs2moon


def calc_geometries(
    simulstates,
    center=10,
    do_alpha=True,
    do_dists=True,
    do_radec=True,
    do_hel_ecl=True,
    do_obs_ecl=True,
    do_galactic=True,
    rates_in_arcsec_per_min=True,
    pole=None,
    spin=None,
    do_lunar_elong=True,
):
    """Calculate phase angle alpha, elongations, distances, and lon/lats.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    simulstates : `~kete.SimultaneousStates`
        The simultaneous states of the objects.

    center : int, optional
        The center of the light source. Default is 10 (Sun).

    do_alpha, do_dists, do_radec, do_hel_ecl, do_obs_ecl, do_galactic : bool, optional
        If `True`, calculate the phase angle, heliocentric/observer-centric
        distances, right ascension and declination, heliocentric ecliptic
        coordinates, observer-centric ecliptic coordinates, and galactic
        coordinates, respectively. Default is `True` for all. Note that if
        `do_alpha=True`, distances (r_hel, r_obs) are always computed and
        included in the output because they are required for the phase angle
        calculation.

    rates_in_arcsec_per_min : bool, optional
        If `True`, the rates of right ascension and declination will be
        converted to arcsec/min. Default is `True`.
        If `False`, they will be in degrees/day (kete default).
    pole : `~skyloc.geometry.Pole`, optional
        Spin-axis pole. If provided, `subsol_lat` and `subobs_lat` are added
        to output.
    spin : `~skyloc.geometry.IAUSpin`, dict, or `None`, optional
        IAU spin model, or spin/pole models keyed by state designation.
        Complete `~skyloc.geometry.IAUSpin` models add `subsol_lon`,
        `subobs_lon`, and `dhour_obs` (degrees, afternoon-positive in the
        frozen-Sun convention of `~skyloc.geometry.calc_subpoints`);
        `~skyloc.geometry.Pole` models add latitude
        columns only. Epochs follow input state epochs; normal
        skyloc/Kete ephemeris states are already observer-light-time
        corrected. Unmatched mapping entries do not add subpoint columns.
    do_lunar_elong : bool, optional
        If `True`, add `lunar_elong`. This needs three Kete SPICE Moon
        lookups per call (geometric, then two light-time iterations).
        Default is `True`.

    Returns
    -------
    geoms : dict
        The geometries of the objects, including the following:

        - alpha : np.ndarray
            The phase angles (Sun-Object-Observer) in degrees.
        - elong : np.ndarray
            The solar elongation angles (Target-Observer-Sun) in degrees, in the
            range ``[0, 180]``.
        - elong_lead : np.ndarray
            Boolean leading/trailing flag. For non-degenerate geometry,
            ``True`` means that the target is at increasing observer-centered
            ecliptic longitude from the Sun (leading), and ``False`` means
            decreasing longitude (trailing). If the Sun and target are exactly
            collinear in ecliptic longitude, the direction is undefined and
            ``False`` is returned.
        - lunar_elong : np.ndarray
            The lunar elongation angles (Target-Observer-Moon) in degrees, in
            the range ``[0, 180]``. Only if `do_lunar_elong` is `True`.
        - r_hel, r_obs : np.ndarray
            The heliocentric and observer-centric distances in AU.
        - ra, dec : np.ndarray
            The observer-centric (J2000) right ascension and declination in degrees.
        - racosdec_rate, dec_rate : np.ndarray
            The observer-centric (J2000) right ascension and declination rates
            in degrees per day (or arcsec/min if `rates_in_arcsec_per_min` is
            `True`).
        - hel_ecl_lons, hel_ecl_lats : np.ndarray
            The heliocentric ecliptic longitudes and latitudes in degrees.
        - obs_ecl_lons, obs_ecl_lats : np.ndarray
            The observer-centric ecliptic longitudes and latitudes in degrees
            (e.g., the observer is the Earth).
        - glx_lon, glx_lat : np.ndarray
            Galactic longitude (l, in [0, 360)) and latitude (b) in degrees.
        - sky_motion, sky_motion_pa : np.ndarray
            The apparent angular rate of the target in the plane-of-sky in
            degrees/day (or arcsec/min if `rates_in_arcsec_per_min` is `True`),
            and the position angle in degrees. PA is positive if RA rate is
            positive (i.e., measured counter-clockwise from the apparent
            of-date north pole direction, which is identical to JPL Horizons)
        - sun_target_pa : np.ndarray
            The position angle of the Sun-to-target direction as seen from the
            observer, projected onto the plane of sky at the object's position.
            Measured East-of-North in degrees, with the same sign convention as
            `sky_motion_pa` (i.e., positive toward East). Only computed when
            `do_radec=True`. Equivalent to the ``sunTargetPA`` column in JPL
            Horizons.

    Notes
    -----
    Takes ~1 ms for 1000 objects (MBP 14" [2024, macOS 15.2,
    M4Pro(8P+4E/G20c/N16c/48G)])

    The ecliptic-to-equatorial rotation used for `sun_target_pa` is performed by
    `ecl2eq` (from `skyloc.keteutils.statevec`), which applies the IAU 1976
    mean obliquity at J2000.0 (23.4392911 deg). This is numerically identical
    to kete's ``Vector.as_equatorial`` method.

    For `lunar_elong`, the Moon position is taken at the observer epoch minus
    the observer-Moon light time, the same light-time convention as the
    target states. Two light-time iterations leave a Moon position error of
    at most about 0.4 mm. Stellar aberration is not applied, as for the targets.
    """
    require_kete()
    if pole is not None and spin is not None:
        raise ValueError("Specify at most one of pole or spin.")

    # obs2objs = simulstates.obs_vecs

    _obs = simulstates.fov.observer
    if _obs.center_id != center:
        sun2obs_pos = _obs.change_center(center).pos
    else:
        sun2obs_pos = _obs.pos

    # Convert observer position to numpy array (3,)
    sun2obs_xyz = np.array([sun2obs_pos[0], sun2obs_pos[1], sun2obs_pos[2]])

    n_states = len(simulstates.states)
    desigs = []
    sun2obj_xyz = np.empty((n_states, 3), dtype=np.float64)
    state_jds = np.empty(n_states, dtype=np.float64)

    for i, _state in enumerate(simulstates):
        desigs.append(_state.desig)
        state_jds[i] = _state.jd
        # heliocentric position
        if _state.center_id != center:
            # Generally _state is relative to the Sun by kete, so it will be
            # rare for this `change_center` (~10us) to actually be calculated.
            _pos = _state.change_center(center).pos
        else:
            _pos = _state.pos
        sun2obj_xyz[i, 0] = _pos[0]
        sun2obj_xyz[i, 1] = _pos[1]
        sun2obj_xyz[i, 2] = _pos[2]

    # Observer-to-object vectors: obs2obj = sun2obj - sun2obs
    # Shape: (n_states, 3)
    obs2obj_xyz = sun2obj_xyz - sun2obs_xyz

    # Initialize result dictionary
    geoms = {"desig": np.array(desigs)}

    body = spin if spin is not None else pole
    if isinstance(spin, Mapping):
        if pole is not None:
            raise ValueError("Specify at most one pole or spin.")
        indices_by_desig = {}
        for idx, desig in enumerate(desigs):
            if spin.get(desig) is not None:
                indices_by_desig.setdefault(desig, []).append(idx)
        subpoint_geoms = {}
        for desig, indices in indices_by_desig.items():
            indices = np.array(indices, dtype=int)
            subpoints = calc_subpoints(
                object_to_sun=-sun2obj_xyz[indices],
                object_to_observer=-obs2obj_xyz[indices],
                body=spin[desig],
                times=state_jds[indices],
                frame="ecliptic",
            )
            for key, values in subpoints.items():
                if key not in subpoint_geoms:
                    subpoint_geoms[key] = np.full(n_states, np.nan)
                subpoint_geoms[key][indices] = values
        geoms.update(subpoint_geoms)
    elif body is not None:
        geoms.update(
            calc_subpoints(
                object_to_sun=-sun2obj_xyz,
                object_to_observer=-obs2obj_xyz,
                body=body,
                times=state_jds,
                frame="ecliptic",
            )
        )

    # Shared observing geometry (skyloc.geometry.obsgeom). Kete semantics stay
    # here: object states are light-time corrected, the observer is at the
    # FOV epoch, obs2obj is their difference and obs2sun = -sun2obs
    # (ecliptic, AU).
    obs2moon_xyz = None
    if do_lunar_elong:
        obs2moon_xyz = _obs2moon_light_time(_obs.jd, sun2obs_xyz, center, _obs.frame)
    core = observer_geometry(
        obs2obj_xyz,
        sun2obj_xyz,
        -sun2obs_xyz,
        alpha=do_alpha,
        dists=do_alpha or do_dists,
        obs2moon=obs2moon_xyz,
    )

    # Identify the leading side using the ecliptic-frame z component of
    # (observer-to-Sun) x (observer-to-target). Positive is increasing
    # observer-centered ecliptic longitude from Sun to target.
    cross_z = sun2obs_xyz[1] * obs2obj_xyz[:, 0] - sun2obs_xyz[0] * obs2obj_xyz[:, 1]
    geoms["elong"] = core["elong"]
    geoms["elong_lead"] = cross_z > 0.0
    if do_lunar_elong:
        geoms["lunar_elong"] = core["lunar_elong"]

    # Sun-Object-Observer phase angle and distances (AU). If do_alpha=True,
    # distances are always returned (required for alpha).
    if do_alpha:
        geoms["alpha"] = core["alpha"]
    if do_alpha or do_dists:
        geoms["r_hel"] = core["r_hel"]
        geoms["r_obs"] = core["r_obs"]

    # Heliocentric ecliptic coordinates of the object
    # lon = atan2(y, x), lat = atan2(z, sqrt(x^2 + y^2))
    if do_hel_ecl:
        geoms["hel_ecl_lon"] = np.rad2deg(
            np.arctan2(sun2obj_xyz[:, 1], sun2obj_xyz[:, 0])
        )
        xy_hel = np.hypot(sun2obj_xyz[:, 0], sun2obj_xyz[:, 1])
        geoms["hel_ecl_lat"] = np.rad2deg(np.arctan2(sun2obj_xyz[:, 2], xy_hel))

    # Observer-centric ecliptic coordinates of the object
    if do_obs_ecl:
        geoms["obs_ecl_lon"] = np.rad2deg(
            np.arctan2(obs2obj_xyz[:, 1], obs2obj_xyz[:, 0])
        )
        xy_obs = np.hypot(obs2obj_xyz[:, 0], obs2obj_xyz[:, 1])
        geoms["obs_ecl_lat"] = np.rad2deg(np.arctan2(obs2obj_xyz[:, 2], xy_obs))

    # Observer-centric galactic coordinates of the object
    if do_galactic:
        gal_xyz = eq2gal(ecl2eq(obs2obj_xyz))  # ecliptic -> equatorial -> galactic
        lon = np.rad2deg(np.arctan2(gal_xyz[:, 1], gal_xyz[:, 0]))
        geoms["glx_lon"] = np.mod(lon, 360.0)  # galactic l conventionally [0, 360)
        xy_gal = np.hypot(gal_xyz[:, 0], gal_xyz[:, 1])
        geoms["glx_lat"] = np.rad2deg(np.arctan2(gal_xyz[:, 2], xy_gal))

    # RA/Dec and rates from kete's built-in method (already vectorized)
    if do_radec:
        radec = np.atleast_2d(simulstates.ra_dec_with_rates)
        geoms["ra"] = radec[:, 0]
        geoms["dec"] = radec[:, 1]
        if rates_in_arcsec_per_min:
            geoms["racosdec_rate"] = radec[:, 2] * DEGPERDAY2ARCSECPERMIN
            geoms["dec_rate"] = radec[:, 3] * DEGPERDAY2ARCSECPERMIN
        else:
            geoms["racosdec_rate"] = radec[:, 2]
            geoms["dec_rate"] = radec[:, 3]
        geoms["sky_motion"], geoms["sky_motion_pa"] = sky_motion_pa(
            geoms["racosdec_rate"], geoms["dec_rate"]
        )

        # sun_target_pa: PA of the Sun-to-target direction as seen from the observer,
        # projected onto the plane of sky at the object's position
        # (East-of-North, degrees). Matches Horizons' sunTargetPA.
        #
        # The Sun-to-target direction in ecliptic J2000 is sun2obj_xyz.
        # Rotate to equatorial J2000 using the precomputed obliquity matrix.
        # Then project onto the tangent plane at (RA, Dec) of the object:
        #   e_north = (-sin(dec)*cos(ra), -sin(dec)*sin(ra), cos(dec))
        #   e_east  = (-sin(ra),           cos(ra),          0)
        #   sun_target_pa = arctan2(dot(sun2obj_eq, e_east), dot(sun2obj_eq, e_north))
        ra_rad = np.deg2rad(geoms["ra"])  # shape (n,)
        dec_rad = np.deg2rad(geoms["dec"])  # shape (n,)

        # sun2obj in ecliptic J2000, shape (n, 3) - Sun-to-target direction
        sun2obj_ecl = sun2obj_xyz  # already shape (n, 3)
        # Rotate to equatorial J2000 using vectorised ecl2eq()
        sun2obj_eq = ecl2eq(sun2obj_ecl)  # shape (n, 3)

        # Tangent-plane basis vectors at each object's (RA, Dec), shape (n, 3)
        sin_ra = np.sin(ra_rad)
        cos_ra = np.cos(ra_rad)
        sin_dec = np.sin(dec_rad)
        cos_dec = np.cos(dec_rad)

        # e_north: d(n_hat)/d(dec)  [already unit length]
        e_north = np.column_stack([-sin_dec * cos_ra, -sin_dec * sin_ra, cos_dec])
        # e_east: d(n_hat)/d(ra) / cos(dec)  [already unit length]
        e_east = np.column_stack([-sin_ra, cos_ra, np.zeros(n_states)])

        v_north = np.sum(sun2obj_eq * e_north, axis=1)
        v_east = np.sum(sun2obj_eq * e_east, axis=1)
        geoms["sun_target_pa"] = np.rad2deg(np.arctan2(v_east, v_north))

    return geoms


def horizonscov2elems(obj, n_samples=1000, seed=None):
    """Generate samples from a covariance matrix for HorizonsProperties

    Parameters
    ----------
    obj : `~kete.HorizonsProperties`
        The HorizonsProperties object to sample from.

    n_samples : int, optional
        The number of samples to generate. Default is 1000.

    seed : int, optional
        The random seed for reproducibility. Default is None.

    Notes
    -----
    kete only returns `state` while some may want just the elements.
    """
    pass


'''
Deprecated - left for reference
I didn't know there was ra_dec_with_rates in the SimultaneousStates class.

def calc_skymotion(simulstates, jd_mid, observer_pos=None, dt_sec=60):
    """Calculate apparent angular rate of the target in the plane-of-sky.

    Parameters
    ----------
    simulstates : `~kete.SimultaneousStates`
        The simultaneous states of the objects.

    jd_mid : float
        The TDB time of the mid-point of the observation in JD.

    observer_pos : `~kete.Vector`, optional
        The position of the observer in au, to be used in
        `~kete.propagate_two_body`. If this is provided then the estimated
        states will be returned as a result of light propagation delay.

    dt_sec : float, optional
        The time step in seconds. Motion will be calculated based on the
        difference between the two states at `jd_mid - dt_sec/2` and
        `jd_mid + dt_sec/2`. Default is 60 seconds.
    """
    _dt = dt_sec / 2 / 86400  # convert to days
    sta1 = kete.propagate_two_body(simulstates, jd_mid - _dt, observer_pos=observer_pos)
    sta2 = kete.propagate_two_body(simulstates, jd_mid + _dt, observer_pos=observer_pos)

    sky_motion = []
    sky_motion_pa = []

    for sta1_, sta2_ in zip(sta1, sta2):
        # apparent angular rate of the target in the plane-of-sky
        # Interestingly,
        #    erfa.pap(sta1_eq.pos, sta2_eq.pos): 3.0 us
        #    erfa.pas(np.deg2rad(sta1_eq.pos.ra), np.deg2rad(sta1_eq.pos.dec),
        #             np.deg2rad(sta2_eq.pos.ra), np.deg2rad(sta2_eq.pos.dec)): 1.9 us
        # Almost identical for sepp VS seps.
        # This is likely because pyERFA wrapper uses higher-level tricks for sepp/pap,
        # similar to astropy skycoord. Thus, better avoid them.
        sta1_eq = sta1_.as_equatorial.pos
        sta2_eq = sta2_.as_equatorial.pos


    geoms = dict(desig=[], alpha=[], r_hel=[], r_obs=[], ra=[], dec=[],
                 hel_ecl_lon=[], hel_ecl_lat=[], obs_ecl_lon=[], obs_ecl_lat=[])

    # _eq: equatorial; otherwise, ecliptic.
    sun2obj_poss = []
    # sun2obj_eq_poss = []
    sun2obj_eq_vels = []
    obs2obj_poss = []
    obs2obj_eq_poss = []
    obs2obj_eq_vels = []

    for _state in simulstates:
        geoms["desig"].append(_state.desig)

        # heliocentric position
        if _state.center_id != center:
            sun2obj_state = _state.change_center(center).as_ecliptic
        else:
            sun2obj_state = _state.as_ecliptic

        sun2obj_poss.append(sun2obj_state.pos)
        # sun2obj_eq_poss.append(sun2obj_state.pos.as_equatorial)
        sun2obj_eq_vels.append(sun2obj_state.vel.as_equatorial)

        obs2obj_pos = sun2obj_state.pos - sun2obs_state.pos
        obs2obj_vel = sun2obj_state.vel - sun2obs_state.vel

        obs2obj_poss.append(obs2obj_pos)
        obs2obj_eq_poss.append(obs2obj_pos.as_equatorial)
        obs2obj_eq_vels.append(obs2obj_vel.as_equatorial)

    # kete Vector can easily be converted to numpy arrays:
    # sun2obj_poss = np.atleast_2d(sun2obj_poss)
    # # sun2obj_eq_poss = np.atleast_2d(sun2obj_eq_poss)
    # sun2obj_eq_vels = np.atleast_2d(sun2obj_eq_vels)
    # obs2obj_poss = np.atleast_2d(obs2obj_poss)
    obs2obj_eq_poss = np.atleast_2d(obs2obj_eq_poss)
    obs2obj_eq_vels = np.atleast_2d(obs2obj_eq_vels)

    # r_hels = np.linalg.norm(sun2obj_poss, axis=1)
    r_obss = np.linalg.norm(obs2obj_poss, axis=1)
    # Phase angle alpha
    # alphas = np.rad2deg(np.arccos(
        # np.sum(sun2obj_poss*obs2obj_poss, axis=1) / (r_hels * r_obss)
    # ))
    # hel_ecl_lons = np.rad2deg(np.arctan2(sun2obj_poss[:, 1], sun2obj_poss[:, 0])) % 360
    # hel_ecl_lats = np.rad2deg(np.arcsin(sun2obj_poss[:, 2] / r_hels))
    # obs_ecl_lons = np.rad2deg(np.arctan2(obs2obj_poss[:, 1], obs2obj_poss[:, 0])) % 360
    # obs_ecl_lats = np.rad2deg(np.arcsin(obs2obj_poss[:, 2] / r_obss))
    # RA/Dec
    ra = np.rad2deg(np.arctan2(obs2obj_eq_poss[:, 1], obs2obj_eq_poss[:, 0])) % 360
    dec = np.rad2deg(np.arcsin(obs2obj_eq_poss[:, 2] / r_obss))
    # RA/Dec rates


    # print(hel_ecl_lons[0], hel_ecl_lats[0], obs_ecl_lons[0], obs_ecl_lats[0])
    # print(ra[0], dec[0])
    # print(ra)
    # print(dec)
    return

'''
