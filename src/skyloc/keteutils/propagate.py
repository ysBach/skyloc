"""Orbit propagation and geometry calculation utilities using kete.

Provides functions for converting orbital-element DataFrames to kete
``State`` objects, propagating them via n-body integration, computing
observer-centric geometries (phase angle, distances, RA/Dec, ecliptic
coordinates), and constructing non-gravitational force models.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Iterable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..configs import SBDB_DEFAULT_RADIAL_LAW
from ..geometry import (
    calc_subpoints,
    ecl2eq,
    eq2gal,
    observer_geometry,
    sky_motion_pa,
    wrap180,
)
from . import _kete_compat
from ._constants import KETE_ASTEROIDS_PHYSICS
from ._kete_compat import propagate_n_body, table_to_states
from ._kete_import import KETE_VERSION, kete, require_kete
from ._util import jd2float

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
    """Partition an orbit table into n-body rows and major-asteroid rows.

    The major asteroids, which kete uses as perturbers (1 Ceres, 2 Pallas, 4 Vesta, 10 Hygiea,
    704 Interamnia) can report self-impacts when they are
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
        If `True`, exclude the major asteroids from `nbody_orb`. The
        `spice_orb` partition is returned either way. Default is `True`.

    Returns
    -------
    nbody_orb : pandas.DataFrame
        Rows to propagate by n-body integration.

    spice_orb : pandas.DataFrame
        Rows for the major asteroids, independent of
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
    return nbody_orb, spice_orb, dict(zip(desigs, models))


@require_kete
def replace_loaded_with_spice(states, jd):
    """Replace states of the major asteroids with SPICE data.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    When `include_asteroids=True` is used in `kete.propagate_n_body`, the major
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
        States with the major asteroids replaced by SPICE data.

    Notes
    -----
    This function checks each state's designation against the major asteroids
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


@functools.cache
def _cache_code_digest() -> str:
    """Return the SHA-256 of the source files that decide the cached states.

    `propagate.py` holds the cache, force-model, and orbit-selection code, and
    `_kete_compat.py` holds the orbit-to-state conversion and the propagation
    call. Any edit to either file changes the digest. Without source files,
    the installed skyloc version is used instead.
    """
    digest = hashlib.sha256()
    try:
        for module_file in (__file__, _kete_compat.__file__):
            digest.update(Path(module_file).read_bytes())
    except (OSError, TypeError):
        return f"skyloc {_skyloc_version()}"
    return digest.hexdigest()


def _skyloc_version() -> str:
    """Return the installed skyloc version, or ``"unknown"``."""
    try:
        return version("skyloc")
    except PackageNotFoundError:
        return "unknown"


# Orbit columns that `table_to_states` reads, besides `desig`.
_STATE_COLUMNS = (
    "epoch",
    "ecc",
    "incl",
    "peri_dist",
    "peri_arg",
    "peri_time",
    "lon_node",
)


class CachedOrbPropagator:
    """Prepare a fixed orbit catalog for repeated n-body propagation.

    Use this optionally after ``orb, m_ng = fetch_orb(...)`` when repeated
    propagation or shared state caches are needed. `fetch_orb` still supplies
    orbit data; locators still receive `orb` alongside the propagated states.

    Non-gravitational models and the fingerprint are built once. The states
    from orbital elements are built on the first propagation that starts from
    them, so a cache hit does not convert any orbit. SPICE perturbers are excluded using `prepare_nbody_orbits`.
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
    Cache identity includes the designations and the orbit columns that
    `table_to_states` reads (`epoch`, `ecc`, `incl`, `peri_dist`,
    `peri_arg`, `peri_time`, `lon_node`), the normalized force parameters,
    the propagation settings, the Kete version, and the SHA-256 of the
    source files ``propagate.py`` and ``_kete_compat.py``. Row order does not
    matter. A Kete version change, or any edit to those two files (even to a
    comment), rebuilds caches once. Changes to kernels or a locally modified
    Kete build with an unchanged version require discarding old caches.

    Each cache is one Parquet file with its fingerprint and TDB epoch stored
    in the file's metadata. The skyloc and Kete versions are also stored as
    labels for people. They are not checked. Moving or renaming that file
    preserves the cache. Missing or invalid metadata causes a rebuild.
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
        from .statevec import _SPICE_ASTEROID_ALIASES

        nbody_orb, _, _ = prepare_nbody_orbits(orb, use_nongravs=False)
        missing = [c for c in ("desig", *_STATE_COLUMNS) if c not in nbody_orb.columns]
        if missing:
            raise ValueError(f"orb lacks the orbit columns {missing}.")
        desigs = nbody_orb["desig"].astype(str)
        aliases = desigs.str.lower().map(_SPICE_ASTEROID_ALIASES)
        reserved = aliases.notna().to_numpy()
        if reserved.any():
            i = int(np.argmax(reserved))
            raise ValueError(
                f"Reserved major-asteroid alias {desigs.iloc[i]!r}; use SBDB "
                f"designation {aliases.iloc[i]!r} in orb['desig']."
            )
        parameters = (
            nongrav_parameters(orb, m_ng)
            if use_nongravs and len(nbody_orb)
            else [None] * len(orb)
        )
        parameters = dict(zip(orb["desig"], parameters))
        self._orbit_rows = nbody_orb.loc[:, ["desig", *_STATE_COLUMNS]].copy()
        self._source_states_list = None
        self._desigs = tuple(desigs)
        self._desig_index = pd.Index(self._desigs)
        self._include_asteroids = include_asteroids
        self._suppress_errors = suppress_errors
        self._models = {
            desig: None
            if parameters[desig] is None
            else kete.propagation.NonGravModel.new_comet(**parameters[desig])
            for desig in self._desigs
        }
        order = np.argsort(desigs.to_numpy(dtype=str), kind="stable")
        elements = nbody_orb.loc[:, list(_STATE_COLUMNS)].to_numpy(dtype=np.float64)
        forces = sorted(
            (desig, params)
            for desig, params in zip(self._desigs, map(parameters.get, self._desigs))
            if params is not None
        )
        settings = (
            _cache_code_digest(),
            KETE_VERSION,
            include_asteroids,
            suppress_errors,
        )
        digest = hashlib.sha256()
        digest.update(json.dumps(desigs.to_numpy()[order].tolist()).encode())
        digest.update(np.ascontiguousarray(elements[order]).tobytes())
        digest.update(json.dumps(forces, sort_keys=True).encode())
        digest.update(json.dumps(settings).encode())
        self._fingerprint = digest.hexdigest()

    def _source_states(self) -> list[kete.State]:
        """Return the orbital-element states, converted on the first call."""
        if self._source_states_list is None:
            self._source_states_list = table_to_states(self._orbit_rows)
        return self._source_states_list

    def load_cache(
        self, path: str | Path, *, jd: float | None = None, jd_tol: float = 1e-5
    ) -> kete.SimultaneousStates | None:
        """Load a compatible cache, optionally requiring a particular TDB JD.

        With `jd=None`, accept the cache at its stored epoch.
        Missing files, incompatible metadata, or invalid coverage/epoch return
        `None`. Permission and other I/O errors propagate.

        Each cached epoch must differ from `jd` by less than `jd_tol` days
        (default `1e-5`). With `jd=None`, the requested-epoch check is
        skipped. Cached states retain
        their stored epoch. The footer-vs-state check keeps `1e-5` days.
        """
        path = Path(path)
        try:
            # Kete maps filesystem errors to ValueError. Check access with
            # Python first so permission failures remain visible to callers.
            with path.open("rb") as stream:
                source = pq.ParquetFile(stream)
                metadata = source.schema_arrow.metadata or {}
                if (
                    metadata.get(b"skyloc.nbody.fingerprint")
                    != self._fingerprint.encode()
                ):
                    return None
                epoch = float(metadata.get(b"skyloc.nbody.jd", b"nan"))
                if not np.isfinite(epoch):
                    return None
                rows = source.read(columns=["desig", "jd"])
                cached = kete.SimultaneousStates.load_parquet(str(path))
                # Kete reopens the filename; reject a replacement that occurred
                # between reading provenance and loading the states.
                if not os.path.samestat(os.fstat(stream.fileno()), path.stat()):
                    return None
            desigs = pd.Index(rows["desig"].cast(pa.string()).to_pylist())
            if desigs.has_duplicates:
                raise ValueError("Cached states contain duplicate designations.")
            if (
                len(desigs) != len(self._desig_index)
                or not desigs.isin(self._desig_index).all()
            ):
                raise ValueError("Cached designations differ from the catalog.")
            # Integrity check: default tolerance, never the user's.
            jds = rows["jd"].to_numpy()
            if not (np.abs(jds - epoch) < 1e-5).all():
                raise ValueError(f"Cached state epochs differ from JD {epoch}.")
            if jd is not None and not (np.abs(jds - jd) < jd_tol).all():
                raise ValueError(
                    f"Cached epoch {epoch} is not within {jd_tol} of {jd}."
                )
        except (FileNotFoundError, ValueError) as exc:
            logger.info("Ignoring cache %s: %s", path, exc)
            return None
        return cached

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
        or an earlier `propagate` call. Invalid `initial_states` raise.
        Without `initial_states`, propagation starts from the orbital-element states.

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

        Raises
        ------
        RuntimeError
            If every propagated state is NaN. Nothing is written and an
            existing cache stays unchanged.
        """
        from .statevec import select_cached_states

        jd = float(jd)
        if initial_states is not None:
            initial_states = select_cached_states(
                initial_states, self._desigs, drop_spice_aliases=False
            )
        if not self._desigs:
            return None
        if not overwrite:
            cached = self.load_cache(output, jd=jd, jd_tol=jd_tol)
            if cached is not None:
                return cached
        states = self._source_states() if initial_states is None else initial_states
        propagated = propagate_n_body(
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
            vectors = np.column_stack(
                [table[c].to_numpy() for c in ("x", "y", "z", "vx", "vy", "vz")]
            )
            finite = np.isfinite(vectors).all(axis=1)
            if not finite.any():
                raise RuntimeError(
                    f"All {table.num_rows} states are NaN after n-body propagation "
                    f"to JD {jd}, so '{path}' was not written. Known causes: a JD "
                    "outside the loaded SPICE planet kernels, or NaN input states."
                )
            if not finite.all():
                logger.info(
                    "%d of %d states are NaN after n-body propagation to JD %s.",
                    int((~finite).sum()),
                    table.num_rows,
                    jd,
                )
                if logger.isEnabledFor(logging.DEBUG):
                    failed = (
                        table["desig"].cast(pa.string()).filter(pa.array(~finite))
                    ).to_pylist()
                    logger.debug("Designations with NaN states: %s", failed)
            table = table.replace_schema_metadata(
                {
                    **(table.schema.metadata or {}),
                    b"skyloc.nbody.fingerprint": self._fingerprint.encode(),
                    b"skyloc.nbody.jd": str(jd).encode(),
                    b"skyloc.version": _skyloc_version().encode(),
                    b"kete.version": str(KETE_VERSION).encode(),
                }
            )
            pq.write_table(table, temporary)
            temporary.replace(path)
        return result


# Radial law of most JPL asteroid fits, g(r) = (1 au / r)**2, i.e.,
# alpha=1, r_0=1 au, m=2, n=0, k=0.
_ASTEROID_RADIAL_LAW = {"alpha": 1.0, "r_0": 1.0, "m": 2.0, "n": 0.0, "k": 0.0}

# MPC comet designations: prefixed ("C/2025 A6"), numbered ("1P", "73P-B"),
# or provisional with one half-month letter ("2025 A6", "1993 F2-P1").
_COMET_DESIG = (
    r"^(?:[PCDXI]/.+|\d+[PDI](?:-[A-Z]+\d*)?|-?\d{1,4} [A-Z]\d+(?:-[A-Z]+\d*)?)$"
)


def nongrav_parameters(
    orb: pd.DataFrame,
    m_ng: bool | Iterable[bool] | None = None,
    c_a1: str = "A1",
    c_a2: str = "A2",
    c_a3: str = "A3",
    c_dt: str = "DT",
    alpha: float | np.ndarray = SBDB_DEFAULT_RADIAL_LAW["alpha"],
    r_0: float | np.ndarray = SBDB_DEFAULT_RADIAL_LAW["r_0"],
    m: float | np.ndarray = SBDB_DEFAULT_RADIAL_LAW["m"],
    n: float | np.ndarray = SBDB_DEFAULT_RADIAL_LAW["n"],
    k: float | np.ndarray = SBDB_DEFAULT_RADIAL_LAW["k"],
    c_alpha: str = "alpha",
    c_r0: str = "r_0",
    c_m: str = "m",
    c_n: str = "n",
    c_k: str = "k",
    c_is_comet: str = "is_comet",
    c_kind: str = "kind",
    c_prefix: str = "prefix",
    c_desig: str = "desig",
) -> list[dict[str, float] | None]:
    """Normalize the non-gravitational parameters used to construct Kete models.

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
        Radial-law defaults for comets, by default the SBDB default law
        (`configs.SBDB_DEFAULT_RADIAL_LAW`). `r_0` is in AU; the other values
        are dimensionless. A scalar fills missing entries of comet rows. An array
        replaces the column for all rows and must align with the full input
        table.
    c_alpha, c_r0, c_m, c_n, c_k : str, optional
        Source column names for the radial-law parameters. The columns read
        from `orb` (those with a scalar default) must be all present or all
        absent.
    c_is_comet, c_kind, c_prefix, c_desig : str, optional
        Columns that tell comets from asteroids, used in this order:

        1. `c_is_comet`, boolean (written by `fetch_orb` with
           ``kind2bools=True``, the default).
        2. `c_kind`, the SBDB kind (``"a..."`` asteroid, ``"c..."`` comet).
        3. `c_prefix`, the SBDB prefix (``C``, ``P``, ``D``, ``X``, ``I``
           comet; ``A`` or missing asteroid).
        4. `c_desig`, the MPC designation format, with a warning. Without
           the prefix this is not exact: a comet with an asteroid-style
           designation (C/2001 OG108 is stored as ``"2001 OG108"``) counts as
           an asteroid, and an ``A/`` object (``"2017 U1"``) as a comet.

        Asteroid rows fill missing radial-law values from
        ``alpha=1, r_0=1, m=2, n=0, k=0`` instead of the scalar defaults, so
        ``g(r) = (1 au / r)**2``, the law of most JPL asteroid fits.

    Raises
    ------
    ValueError
        If only some of the radial-law columns read from `orb` are present,
        a selected row needs a scalar default but none of the four type
        columns exists, or a selected row has a non-finite parameter.

    Notes
    -----
    The column ``n`` of a JPL SBDB query table is the mean motion (deg/day),
    not the exponent ``n`` of the radial law. `fetch_orb` renames it to
    ``mean_motion``. A table saved by an older skyloc version still has it as
    ``n`` without the other radial-law columns, so it raises `ValueError`.

    The defaults above are only a guess. JPL fits some objects with another
    law: CO-driven comets (e.g., 22P), 2I/Borisov and 3I/ATLAS with
    ``(1 au / r)**2``, and a few asteroids with the SBDB default law. The bulk
    SBDB API does not give the law, so a table without the radial-law columns
    gets the wrong force for those objects. `fetch_orb` queries the law of
    each object with non-gravitational terms and writes the columns.

    Returns
    -------
    list of dict or None
        One constructor-argument dictionary per selected row, otherwise `None`.
        These exact values can be used for both model construction and caching.
    """
    # Broadcast parameters to match orb length if needed
    nobj = len(orb)

    law = dict(zip([c_alpha, c_r0, c_m, c_n, c_k], [alpha, r_0, m, n, k]))
    read = [col for col, val in law.items() if np.ndim(val) == 0]
    present = [col for col in read if col in orb.columns]
    if present and len(present) < len(read):
        missing = [col for col in read if col not in orb.columns]
        raise ValueError(
            f"orb has radial-law columns {present} but not {missing}: give all "
            "of them or none. In a JPL SBDB query table, 'n' is the mean motion "
            "(deg/day), not the radial-law exponent; rename or drop it."
        )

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

    law_columns = [c_alpha, c_r0, c_m, c_n, c_k]
    needs_default = np.zeros(len(orb_ng), dtype=bool)
    for col, val in zip(law_columns, [alpha, r_0, m, n, k]):
        if np.ndim(val) == 0:
            needs_default |= (
                orb_ng[col].isna().to_numpy() if col in orb_ng.columns else True
            )
    is_asteroid = np.zeros(len(orb_ng), dtype=bool)
    if needs_default.any():
        if c_is_comet in orb_ng.columns:
            comet = orb_ng[c_is_comet].astype("boolean")
            kind = comet.map({True: "c", False: "a"}).astype("string")
        elif c_kind in orb_ng.columns:
            kind = orb_ng[c_kind].astype("string").str.strip().str.lower().str[:1]
        elif c_prefix in orb_ng.columns:
            comet = orb_ng[c_prefix].astype("string").str.strip().isin(list("CPDXI"))
            kind = comet.map({True: "c", False: "a"}).astype("string")
        elif c_desig in orb_ng.columns:
            comet = orb_ng[c_desig].astype("string").str.strip().str.match(_COMET_DESIG)
            kind = comet.fillna(False).map({True: "c", False: "a"}).astype("string")
            logger.warning(
                "No %r, %r, or %r column: asteroid or comet is inferred from "
                "the designation for %d rows. This can be wrong for comets with "
                "asteroid-style designations and for A/ objects.",
                c_is_comet,
                c_kind,
                c_prefix,
                int(needs_default.sum()),
            )
        else:
            raise ValueError(
                "orb has non-gravitational terms without radial-law values, and "
                f"no {c_is_comet!r}, {c_kind!r}, {c_prefix!r}, or {c_desig!r} "
                "column to tell asteroids from comets."
            )
        unknown = needs_default & ~kind.isin(["a", "c"]).to_numpy(dtype=bool)
        if unknown.any():
            row = int(np.flatnonzero(m_ng)[np.argmax(unknown)])
            raise ValueError(
                f"Row {row} has non-gravitational terms but no radial-law "
                "values, and its type column does not mark it as an asteroid "
                "or a comet."
            )
        is_asteroid = (kind == "a").to_numpy(dtype=bool)

    for col, val, asteroid_val in zip(
        law_columns, [alpha, r_0, m, n, k], _ASTEROID_RADIAL_LAW.values()
    ):
        if np.ndim(val) == 0:
            default = pd.Series(
                np.where(is_asteroid, asteroid_val, val), index=orb_ng.index
            )
            if col in orb_ng.columns:
                orb_ng[col] = orb_ng[col].where(orb_ng[col].notna(), default)
            else:
                orb_ng[col] = default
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
        If this is `True`, the computation includes the masses of the major
        asteroids: Ceres, Pallas, Vesta, Hygiea, and Interamnia.
        Default is `False`.

    non_gravs : list
        A list of non-gravitational terms for each object. If provided, then
        every object must have an associated `NonGravModel` or `None`.
        Default is `None`.

    suppress_errors : bool, optional
        If `True`, errors during propagation will return NaN for the relevant
        state vectors, but propagation will continue. Default is `True`.

    output : str, optional
        If provided, save the propagated states to a Parquet file with
        `save_simstates`. Default is `None`.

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
    from .statevec import load_simstates, save_simstates

    if output is not None and Path(output).exists() and not overwrite:
        states = None
        states0 = load_simstates(output)

    else:
        # Convert to kete State object
        try:
            states = table_to_states(orb)
        except AttributeError:
            # in case desig is index, not in column.
            orb["desig"] = orb.index
            states = table_to_states(orb)
            del orb["desig"]

        states0 = propagate_n_body(
            states,
            jd=jd,
            include_asteroids=include_asteroids,
            non_gravs=non_gravs,
            suppress_errors=suppress_errors,
        )

        if output is not None:
            save_simstates(states0, output, overwrite=True)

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
            Boolean leading/trailing flag. ``True`` means that the target is
            west of the Sun in RA as seen from the observer,
            ``wrap180(RA_target - RA_sun) < 0`` (morning sky; the target rises
            before the Sun). This matches the Horizons "/L" flag. ``False``
            matches "/T".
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
    mean obliquity at J2000.0 (84381.448 arcsec), the value of SPICE's
    ECLIPJ2000 frame.

    For `lunar_elong`, the Moon position is taken at the observer epoch minus
    the observer-Moon light time, the same light-time convention as the
    target states. Two light-time iterations leave a Moon position error of
    at most about 0.4 mm. Stellar aberration is not applied, as for the targets.

    Kete computes the observer-to-target vector as the target's heliocentric
    position at the emission time minus the observer's heliocentric position
    at the observation time. The Sun moves around the solar-system barycenter
    during the light travel time, and this motion is not included. The
    resulting RA/Dec error is the Sun's barycentric velocity component
    perpendicular to the line of sight, divided by c. It does not depend on
    r_hel or r_obs. The Sun's barycentric speed is 8.5-16.1 m/s over 1900-2100
    (DE440s), so the error is at most 11 mas. skyloc does not correct it.
    """
    require_kete()
    if pole is not None and spin is not None:
        raise ValueError("Specify at most one of pole or spin.")

    _obs = simulstates.fov.observer
    ecliptic = kete.Frames.Ecliptic
    if _obs.center_id != center:
        sun2obs_pos = _obs.change_center(center).pos
    else:
        sun2obs_pos = _obs.pos

    # Keep the same frame for all positions before dropping the frame metadata.
    if sun2obs_pos.frame != ecliptic:
        sun2obs_pos = sun2obs_pos.as_ecliptic
    sun2obs_xyz = np.array([sun2obs_pos[0], sun2obs_pos[1], sun2obs_pos[2]])

    n_states = len(simulstates.states)
    desigs = []
    sun2obj_xyz = np.empty((n_states, 3), dtype=np.float64)
    state_jds = np.empty(n_states, dtype=np.float64)

    for i, _state in enumerate(simulstates):
        desigs.append(_state.desig)
        state_jds[i] = jd2float(_state.jd)
        # heliocentric position
        if _state.center_id != center:
            # Generally _state is relative to the Sun by kete, so it will be
            # rare for this `change_center` (~10us) to actually be calculated.
            _pos = _state.change_center(center).pos
        else:
            _pos = _state.pos
        if _pos.frame != ecliptic:
            _pos = _pos.as_ecliptic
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
        obs2moon_xyz = _obs2moon_light_time(_obs.jd, sun2obs_xyz, center, ecliptic)
    core = observer_geometry(
        obs2obj_xyz,
        sun2obj_xyz,
        -sun2obs_xyz,
        alpha=do_alpha,
        dists=do_alpha or do_dists,
        obs2moon=obs2moon_xyz,
    )

    # Leading means west of the Sun in RA, as Horizons "/L" (measured: Horizons
    # follows RA, not ecliptic longitude, for a target at high latitude).
    obs2obj_eq = ecl2eq(obs2obj_xyz)
    obs2sun_eq = ecl2eq(-sun2obs_xyz)
    ra_obj = np.rad2deg(np.arctan2(obs2obj_eq[:, 1], obs2obj_eq[:, 0]))
    ra_sun = np.rad2deg(np.arctan2(obs2sun_eq[1], obs2sun_eq[0]))
    geoms["elong"] = core["elong"]
    geoms["elong_lead"] = wrap180(ra_obj - ra_sun) < 0.0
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
