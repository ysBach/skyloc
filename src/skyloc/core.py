import logging
from collections.abc import Mapping
from functools import cached_property
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .configs import MINIMUM_ORB_COLS
from .ioutils.ephemeris import EPH_DTYPES_BASE, compact_ephem_parq_cols
from .keteutils import (
    KETE_ASTEROIDS_PHYSICS,
    get_default_spice_targets,
    map_spice_name_to_desig,
    table_to_states,
)
from .keteutils._kete_import import kete
from .keteutils.fov import FOVCollection
from .keteutils.propagate import (
    calc_geometries,
    make_nongravs_models,
    prepare_nbody_orbits,
    replace_loaded_with_spice,
)
from .keteutils.statevec import _check_jd_tol, select_cached_states
from .ssoflux import comet_mag, iau_hg_mag
from .utils import listmask, tdb2utc

logger = logging.getLogger(__name__)

__all__ = ["locator_twice", "SSOLocator", "SpiceLocator", "StarLocator", "calc_ephems"]

_EPHEM_ORB_COLS = ["H", "G", "M1", "M2", "K1", "K2", "PC"]


def _normalize_spin_models(
    spins, orb: pd.DataFrame, *, valid_desigs=None
) -> Optional[dict]:
    """Normalize spin/pole models to a designation-keyed mapping."""
    if spins is None:
        return None

    if isinstance(spins, Mapping):
        spin_map = {desig: body for desig, body in spins.items() if body is not None}
    else:
        spin_seq = list(spins)
        if len(spin_seq) != len(orb):
            raise ValueError("spins sequence length must match orb length.")
        spin_map = {
            desig: body
            for desig, body in zip(orb["desig"].to_numpy(), spin_seq)
            if body is not None
        }

    if valid_desigs is not None:
        unknown = sorted(set(spin_map) - set(valid_desigs))
        if unknown:
            raise KeyError(f"Unknown spin designation(s): {unknown}")

    return spin_map


def locator_twice(
    fovs,
    orb,
    simstates=None,
    drop_major_asteroids=True,
    jd0=(np.mean, np.mean),
    include_asteroids=(False, True),
    dt_limit=(5.0, 0.5),
    suppress_errors=True,
    add_obsid=True,
    drop_obsindex=True,
    add_jds=True,
    non_gravs=[True, True],
    calc_ephems_crude=False,
    use_spice_for_loaded=(True, True),
    *,
    jd0_tol: float = 1e-5,
    lunar_elong: bool = True,
):
    """Simple utility function to run SSOLocator twice

    Parameters
    ----------
    fovs : FOVCollection, iterable of `kete.fov.FOV`, or `kete.fov.FOVList`
        Field of View(s) to check the propagated states against.

    orb : `pandas.DataFrame`
        Orbit file with columns of orbital elements. See
        `query.fetch_orb()`.

    simstates : `~kete.SimultaneousStates`, path-like, optional
        Reuse supplied states in either pass when their epoch matches that
        pass's target within `jd0_tol` days. At a different epoch, propagate
        from `orb`, not from these states. A path loads a Parquet file
        without validating its catalog fingerprint. Default is `None`.

    drop_major_asteroids : bool, optional
        If `True`, drop major asteroids (those loaded in kete) from the
        `orb`. Default is `True`.

    jd0 : tuple of callable or float, optional
        A 2-tuple of JDs (or callables) for the first and second propagation.
        Default is ``(np.mean, np.mean)``.

    include_asteroids : tuple of bool, optional
        A 2-tuple indicating whether to include asteroids in the first and
        second propagation. Default is ``(False, True)``.

    dt_limit : tuple of float, optional
        A 2-tuple of time limits (days) for 2-body approximation in the first
        and second check. Default is ``(5.0, 0.5)``.

    suppress_errors : bool, optional
        If `True`, suppress errors during propagation. Default is `True`.

    add_obsid : bool, optional
        If `True`, add "obsid" column to the result. Default is `True`.

    drop_obsindex : bool, optional
        If `True`, drop "obsindex" column from the result. Default is `True`.

    add_jds : bool, optional
        If `True`, add "jd_tdb" and "jd_utc" columns to the result.
        Default is `True`.

    non_gravs : list of bool, optional
        A 2-element list indicating whether to use non-gravitational terms
        for the first and second propagation. Default is ``[True, True]``.

    calc_ephems_crude : bool, optional
        If `True`, calculate ephemerides after the first crude step.
        Default is `False`.

    use_spice_for_loaded : tuple of bool, optional
        A 2-tuple indicating whether to use SPICE kernels to re-insert
        large asteroids loaded in kete after the n-body FOV state check.
        Default is ``(True, True)``.

    jd0_tol : float, optional
        Finite, non-negative epoch tolerance in days for both passes.
        Reuse requires an epoch difference strictly less than this value;
        `0` disables reuse. Default is `1e-5` days (0.864 seconds).
        Reused states retain their epoch. This is not a positional accuracy
        guarantee.

    lunar_elong : bool, optional
        If `True`, add the ``"lunar_elong"`` column (Target-Observer-Moon
        angle in degrees) to the ephemerides. Default is `True`.

    Notes
    -----
    For repeated full-catalog caches, optionally prepare states with
    `CachedOrbPropagator` and pass its result here alongside the same `orb`.
    Matching-epoch states bypass propagation, so their force settings must
    be suitable for either pass that reuses them. Missing cached objects
    are omitted; this function does not validate full-catalog provenance.

    Arguments `jd0`, `include_asteroids`, and `dt_limit` must be 2-tuple, such
    that 0-th is used for the first crude calculation and 1-th is used for the
    second refined calculation.

    First crude calculation is meant to be used with `include_asteroids=False`
    and large `dt_limit`, to check which objects will be in the FoVs.

    In contrast, the second refined calculation is meant to be used with
    `include_asteroids=True` and a smaller `dt_limit`, to get more accurate
    results for the objects that are actually in the FoVs.

    """
    jd0_tol = _check_jd_tol(jd0_tol, "jd0_tol", allow_zero=True)
    if simstates is not None:
        if not isinstance(simstates, kete.SimultaneousStates):
            simstates = kete.SimultaneousStates.load_parquet(simstates)

    sl1 = SSOLocator(
        fovs=fovs,
        orb=orb,
        simstates=simstates,
        non_gravs=non_gravs[0],
        drop_major_asteroids=drop_major_asteroids,
    )
    sl1.propagate_n_body(
        jd0=jd0[0],
        jd0_tol=jd0_tol,
        suppress_errors=suppress_errors,
        include_asteroids=include_asteroids[0],
    )
    sl1.fov_state_check(
        dt_limit=dt_limit[0],
        include_asteroids=include_asteroids[0],
        use_spice_for_loaded=use_spice_for_loaded[0],
    )

    if calc_ephems_crude:
        sl1.calc_ephems(
            add_obsid=add_obsid,
            drop_obsindex=drop_obsindex,
            add_jds=add_jds,
            lunar_elong=lunar_elong,
        )

    sl2_orb = sl1.orb.loc[sl1.orb_infov_mask].copy()
    sl2_spice_orb = sl1._spice_asteroid_orb.loc[sl1.spice_asteroid_infov_mask].copy()

    sl2 = SSOLocator(
        fovs=sl1.fovc_hasobj,
        orb=sl2_orb,
        simstates=simstates,
        non_gravs=non_gravs[1],
        drop_major_asteroids=drop_major_asteroids,
        spice_asteroid_orb=sl2_spice_orb if len(sl2_spice_orb) > 0 else None,
    )
    sl2.propagate_n_body(
        jd0=jd0[1],
        jd0_tol=jd0_tol,
        suppress_errors=suppress_errors,
        include_asteroids=include_asteroids[1],
    )
    sl2.fov_state_check(
        dt_limit=dt_limit[1],
        include_asteroids=include_asteroids[1],
        use_spice_for_loaded=use_spice_for_loaded[1],
    )
    sl2.calc_ephems(
        add_obsid=add_obsid,
        drop_obsindex=drop_obsindex,
        add_jds=add_jds,
        lunar_elong=lunar_elong,
    )

    return sl1, sl2


class Locator:
    """A base class for locators."""

    def __init__(self, fovs):
        self.fovc = fovs

    @property
    def fovc(self):
        """Get the FOVCollection."""
        return self._fovc

    @fovc.setter
    def fovc(self, fovs):
        """Set the FOVCollection."""
        if fovs is None:
            self._fovc = None
        elif isinstance(fovs, FOVCollection):
            self._fovc = fovs
        else:
            self._fovc = FOVCollection(fovs)

    @fovc.deleter
    def fovc(self):
        """Delete the FOVCollection."""
        self._fovc = None

    def fov_static_check(self):
        """Check which objects are in the FOVs."""

        pass

    # for planet in ["mars", "jupiter", "saturn", "uranus", "neptune", "pluto"]:
    #     # do for planets
    #     simstas.extend(kete.fov.fov_spice_check(planet, self.fovc.fovlist))


class SpiceLocator(Locator):
    """A class to locate objects in a given Field of View (FOV) using SPICE.

    This locator uses SPICE kernels to compute ephemerides for planets,
    satellites, and large asteroids. It bypasses n-body propagation which
    can produce NaN for objects that are treated as perturbers (like the
    5 large asteroids in kete).

    Parameters
    ----------
    fovs : FOVCollection, iterable of `kete.FOV`, or `kete.FOVList`
        Field of View(s) to check against.

    targets : list of str, optional
        List of target names to locate. These must be SPICE-resolvable names
        (planets, satellites, or large asteroids loaded in kete).
        If `None`, uses default targets from `get_default_spice_targets()`.
        Default is `None`.

    include_planets : bool, optional
        If `True` and targets is `None`, include default planets.
        Default is `True`.

    include_asteroids : bool, optional
        If `True` and targets is `None`, include kete's 5 large asteroids.
        Default is `True`.

    Attributes
    ----------
    targets : list of str
        The target names being located.

    fov_check_simstates : list of `kete.SimultaneousStates`
        Results from fov_spice_check after calling `fov_spice_check()`.

    fov_check_fov2objs : dict
        Mapping of FOV designations to lists of visible object names.

    fov_check_objids : list of str
        Unique object names visible in at least one FOV.
    """

    def __init__(
        self,
        fovs,
        targets=None,
        include_planets=True,
        include_asteroids=True,
    ):
        super().__init__(fovs)

        if targets is None:
            self.targets = get_default_spice_targets(
                include_planets=include_planets,
                include_asteroids=include_asteroids,
            )
        else:
            self.targets = list(targets)

        self.loaded = kete.spice.loaded_objects()

        # Results storage (populated by fov_spice_check)
        self.fov_check_simstates = None
        self.fov_check_fov2objs = None
        self.fov_check_objids = None

    def load_spice(self, fpaths):
        """Load additional SPICE kernels.

        Parameters
        ----------
        fpaths : str or list of str
            Path(s) to SPICE kernel files to load.
        """
        kete.spice.load_spice(fpaths)
        self.loaded = kete.spice.loaded_objects()

    def fov_spice_check(self):
        """Check which SPICE targets are visible in the FOVs.

        Uses `kete.fov.fov_spice_check()` to determine visibility of
        planets, satellites, and large asteroids.

        Results are stored in:
        - `self.fov_check_simstates`: List of SimultaneousStates
        - `self.fov_check_fov2objs`: Dict mapping FOV desig -> list of visible objects
        - `self.fov_check_objids`: List of unique visible object names
        """
        simstas = []
        for target in self.targets:
            try:
                # make target a list if not iterable
                if not isinstance(target, (list, tuple)):
                    target = [target]
                result = kete.fov.fov_spice_check(target, self.fovc.fovlist)
                simstas.extend(result)
            except Exception as e:
                logger.warning("fov_spice_check failed for %s: %s", target, e)
                continue

        # Collect designations of FOVs and objects
        fov2objs = {}
        for _ss in simstas:
            _objids = [_s.desig for _s in _ss.states]
            fov2objs.setdefault(_ss.fov.observer.desig, []).extend(_objids)

        # Get unique object IDs
        uniq_objids = set()
        for objids in fov2objs.values():
            uniq_objids.update(objids)
        uniq_objids = list(uniq_objids)

        self.fov_check_simstates = simstas
        self.fov_check_fov2objs = fov2objs
        self.fov_check_objids = uniq_objids

        # FOVs with objects
        self.fov_mask_hasobj = self.fovc.mask_by_desig(fov2objs.keys())
        self.fovc_hasobj = FOVCollection(self.fovc[self.fov_mask_hasobj])

        logger.info(
            "SPICE FOV check: %d objects in %d FOVs", len(uniq_objids), len(fov2objs)
        )

    def calc_ephems(
        self,
        sort_by=["vmag"],
        compact=True,
        add_obsid=True,
        drop_obsindex=True,
        add_jds=True,
        output=None,
        overwrite=False,
        spins: Optional[Mapping] = None,
        lunar_elong: bool = True,
    ) -> None:
        """Calculate ephemerides for SPICE objects in the FOVs.

        Parameters
        ----------
        sort_by : list, optional
            Columns to sort by. Default is ``["vmag"]``.

        compact : bool, optional
            If `True`, apply advanced compression using
            `~skyloc.ioutils.ephemeris.compact_ephem_parq_cols` before saving.
            The saved file can be loaded with
            `~skyloc.ioutils.ephemeris.load_compact_parq_ephem`.
            Default is `True`.

        add_obsid : bool, optional
            If `True`, add "obsid" column. Default is `True`.

        drop_obsindex : bool, optional
            If `True`, drop "obsindex" column. Default is `True`.

        add_jds : bool, optional
            If `True`, add "jd_tdb" and "jd_utc" columns. Default is `True`.

        output : str or Path, optional
            Output parquet file path. Default is `None`.

        overwrite : bool, optional
            If `True`, overwrite existing output file. Default is `False`.

        spins : Mapping or None, optional
            Opt-in spin/pole models keyed by target designation as emitted in
            the SPICE states (for example lowercase ``"ceres"`` or
            ``"vesta"`` for default SPICE asteroids, or ``"mars barycenter"``).
            Keys must match the emitted state designations exactly; unmatched
            mapping keys are ignored, consistent with `calc_geometries`.
            Complete `~skyloc.geometry.IAUSpin` instances populate sub-solar
            and sub-observer coordinates (``subsol_lat``, ``subobs_lat``,
            ``subsol_lon``, ``subobs_lon``, ``dhour_obs``). `~skyloc.geometry.Pole`
            instances populate subpoint latitudes only. Target-state epochs
            retarded by light-time are preserved during spin orientation
            evaluation. Sequences or non-mapping inputs raise `TypeError`.
            Default is `None`.

        lunar_elong : bool, optional
            If `True`, add the ``"lunar_elong"`` column (Target-Observer-Moon
            angle in degrees). Default is `True`.
        """
        if spins is not None and not isinstance(spins, Mapping):
            raise TypeError(
                f"spins must be a Mapping or None, got {type(spins).__name__}"
            )

        if not self.fov_check_simstates:
            logger.warning("No valid SPICE FOV states for ephemeris calculation.")
            self.eph = None
            self.eph_obsindex = None
            return

        # Build ephemerides from SimultaneousStates
        dfs = []
        obsids = []

        for idx, _simulstates in enumerate(self.fov_check_simstates):
            geoms = calc_geometries(
                _simulstates,
                rates_in_arcsec_per_min=True,
                spin=spins,
                do_lunar_elong=lunar_elong,
            )

            # For SPICE objects, we don't have H/G magnitudes, use placeholder
            geoms["vmag"] = np.full(len(geoms["desig"]), 99.0, dtype=np.float32)

            # Add magnitude estimates for large asteroids if available
            for i, desig in enumerate(geoms["desig"]):
                for num, info in KETE_ASTEROIDS_PHYSICS.items():
                    if desig.lower() == info["name"]:
                        h_mag = info["H"]
                        g_par = info["G"]
                        vmag = iau_hg_mag(
                            h_mag,
                            geoms["alpha"][i],
                            gpar=g_par,
                            robs=geoms["r_obs"][i],
                            rhel=geoms["r_hel"][i],
                        )
                        geoms["vmag"][i] = vmag
                        break

            eph = pd.DataFrame.from_dict(geoms)
            eph["obsindex"] = idx
            if add_jds:
                eph["jd_tdb"] = _simulstates.jd
            obsids.append(_simulstates.fov.observer.desig)
            dfs.append(eph)

        if not dfs:
            self.eph = None
            self.eph_obsindex = None
            return

        dfs = pd.concat(dfs, ignore_index=True)

        if add_jds:
            dfs["jd_utc"] = tdb2utc(dfs["jd_tdb"].values, format="jd").jd

        if sort_by is not None:
            dfs = dfs.sort_values(["obsindex"] + sort_by).reset_index(drop=True)

        if add_obsid:
            obsindex_arr = np.array(obsids)
            dfs["obsid"] = obsindex_arr[dfs["obsindex"].values]

        if drop_obsindex:
            dfs.drop(columns=["obsindex"], inplace=True)

        if output is not None:
            output = Path(output)
            if overwrite or not output.exists():
                if compact:
                    dfs_to_save = compact_ephem_parq_cols(dfs, dtypes=EPH_DTYPES_BASE)
                else:
                    dfs_to_save = dfs
                dfs_to_save.to_parquet(output)
                logger.debug("Saved SPICE ephemeris to %s", output)

        self.eph = dfs
        self.eph_obsindex = obsids


class StarLocator(Locator):
    """A class to locate sidereal objects (fixed RA/Dec) in a given Field of View.

    This class uses kete's fov_static_check to determine visibility of objects
    with fixed celestial coordinates (stars, galaxies, QSOs, etc.).

    Parameters
    ----------
    fovs : FOVCollection, iterable of `kete.FOV`, or `kete.FOVList`
        Field of View(s) to check against.

    sources : pandas.DataFrame, optional
        DataFrame with columns "ra", "dec" (in degrees, J2000) and optionally
        "desig" for source designations. Other columns (e.g., "vmag") are preserved.
        If `None`, sources must be set later via `set_sources()`.
        Default is `None`.

    Attributes
    ----------
    sources : pandas.DataFrame
        The source catalog being checked.

    fov_check_fov2objs : dict
        Results from fov_static_check after calling `fov_static_check()`.
        Mapping of FOV designations to lists of visible source indices.

    Notes
    -----
    Future enhancement: Add proper motion support for epoch propagation.
    """

    def __init__(self, fovs, sources=None):
        super().__init__(fovs)
        self._sources = None
        if sources is not None:
            self.set_sources(sources)

        # Results storage
        self.fov_check_fov2objs = None
        self.sources_infov_mask = None

    def set_sources(self, sources):
        """Set the source catalog.

        Parameters
        ----------
        sources : pandas.DataFrame
            DataFrame with columns "ra", "dec" (degrees, J2000).
            Optional: "desig" for source designations.

        Raises
        ------
        ValueError
            If required columns are missing.
        """
        if not isinstance(sources, pd.DataFrame):
            raise TypeError("sources must be a pandas DataFrame")

        required = ["ra", "dec"]
        missing = [c for c in required if c not in sources.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")

        if "desig" not in sources.columns:
            # Generate default designations
            sources = sources.copy()
            sources["desig"] = [f"star_{i}" for i in range(len(sources))]

        self._sources = sources

    @property
    def sources(self):
        """Get the source catalog."""
        return self._sources

    def fov_static_check(self):
        """Check which static sources are visible in the FOVs.

        Uses `kete.fov.fov_static_check()` to determine visibility of
        fixed RA/Dec sources. Sources are converted to kete Vector objects
        and checked against each FOV.

        Results are stored in:
        - `self.fov_check_fov2objs`: Dict mapping FOV desig -> list of source desigs
        - `self.sources_infov_mask`: Boolean mask of sources visible in any FOV
        """
        if self._sources is None:
            raise ValueError("No sources set. Use set_sources() first.")

        # Convert RA/Dec to kete Vectors
        ra_arr = self._sources["ra"].values
        dec_arr = self._sources["dec"].values
        desigs = self._sources["desig"].values

        source_vectors = [
            kete.Vector.from_ra_dec(ra=ra, dec=dec) for ra, dec in zip(ra_arr, dec_arr)
        ]

        results = kete.fov.fov_static_check(source_vectors, self.fovc.fovlist)
        # [(indices, fov), ...] for FOVs with hits

        fov2objs = {}
        all_visible_indices = set()
        for indices, fov in results:
            if len(indices) > 0:
                all_visible_indices.update(indices)
                visible_desigs = [desigs[i] for i in indices]
                fov2objs.setdefault(fov.observer.desig, []).extend(visible_desigs)

        # Create mask for sources in any FOV
        self.sources_infov_mask = np.zeros(len(self._sources), dtype=bool)
        self.sources_infov_mask[list(all_visible_indices)] = True

        self.fov_check_fov2objs = fov2objs

        # FOVs with objects
        self.fov_mask_hasobj = self.fovc.mask_by_desig(fov2objs.keys())
        if np.any(self.fov_mask_hasobj):
            self.fovc_hasobj = FOVCollection(self.fovc[self.fov_mask_hasobj])
        else:
            self.fovc_hasobj = None

        logger.info(
            "Static FOV check: %d sources in %d FOVs",
            len(all_visible_indices),
            len(fov2objs),
        )

    def get_visible_sources(self, reset_index=True):
        """Get DataFrame of sources visible in at least one FOV.

        Returns
        -------
        pandas.DataFrame
            Subset of sources that are visible in any FOV.
        """
        if self.sources_infov_mask is None:
            raise ValueError("Run fov_static_check() first.")
        visible_sources = self._sources[self.sources_infov_mask].copy()
        if reset_index:
            return visible_sources.reset_index(drop=True)
        return visible_sources


class SSOLocator(Locator):
    """A class to locate Solar System Objects (SSOs) in a given Field of View (FOV).

    This class provides methods to propagate orbits, check if objects are in the
    FOV, and calculate ephemerides for the objects.

    Attributes
    ----------
    fovs : FOVCollection
        A collection of FOVs to check against.
    """

    def __init__(
        self,
        fovs,
        orb,
        simstates=None,
        non_gravs=True,
        copy_orb=False,
        drop_major_asteroids=True,
        spice_asteroid_orb=None,
        spins=None,
    ):
        """
        Parameters
        ----------
        fovs : FOVCollection, iterable of `kete.fov.FOV`, or `kete.fov.FOVList`
            Field of View(s) to check the propagated states against.

        orb : `pandas.DataFrame`
            Orbit file with columns of orbital elements. See
            `query.fetch_orb()`.

        simstates : `~kete.SimultaneousStates`, path-like, or `None`, optional
            Pre-propagated states at a common epoch, or a Parquet path.
            `propagate_n_body` reuses them only when their epoch matches its
            target within `jd0_tol`; otherwise it starts from `orb`.
            File paths load without catalog-fingerprint validation. If `None`,
            call `propagate_n_body` before `fov_state_check`. Default is `None`.

        non_gravs : list, bool, optional
            A list of non-gravitational terms for each object. If provided, then
            every object must have an associated `kete.NonGravModel` or `None`.
            If `True`, `keteutils.make_nongravs_models` will be used, i.e.,
            objects with non-gravitational terms will have non-gravitational
            models by `kete.NonGravModel.new_comet()`.
            If `False`, no non-gravitational terms will be used for any object.
            Default is `True`.

        copy_orb : bool, optional
            If `True`, copy the `orb` DataFrame. Default is `False`.

        drop_major_asteroids : bool, optional
            If `True`, the kete-loaded asteroids (1 Ceres, 2 Pallas,
            4 Vesta, 10 Hygiea, 704 Interamnia, as of kete v.1.1) are dropped
            from `orb` before n-body propagation. Their orbits are stored in
            `self._spice_asteroid_orb` and checked via SPICE in
            `fov_state_check` (when `use_spice_for_loaded=True`).
            Default is `True`.

        spice_asteroid_orb : `pandas.DataFrame` or `None`, optional
            Orbit rows for the SPICE-loadable asteroids, used instead of
            extracting them automatically from `orb`. Useful in the second
            pass of `locator_twice` to pass an already-filtered subset.
            If `None`, rows are extracted from `orb` by designation.
            Default is `None`.

        spins : dict or sequence or `None`, optional
            Spin/pole models for sub-observer/sub-solar point
            calculation. Mapping keys are `"desig"` values in `orb`.
            Sequences are row-aligned to `orb` and normalized at
            construction time; `None` entries are ignored. Spin/pole
            models do not affect propagation.
        """
        super().__init__(fovs)
        if copy_orb:
            orb = orb.copy()
        self._validate_orb(orb)
        self._drop_major_asteroids = drop_major_asteroids
        self._spin_orb_desigs = orb["desig"]
        spin_map = _normalize_spin_models(spins, orb)

        nbody_orb, spice_orb, _ = prepare_nbody_orbits(
            orb,
            use_nongravs=False,
            drop_major_asteroids=drop_major_asteroids,
        )
        if spice_asteroid_orb is not None:
            self._spice_asteroid_orb = spice_asteroid_orb
        else:
            self._spice_asteroid_orb = spice_orb
        if spin_map is not None:
            valid_spin_desigs = set(orb["desig"]).union(
                self._spice_asteroid_orb["desig"]
            )
            unknown_spins = sorted(set(spin_map) - valid_spin_desigs)
            if unknown_spins:
                raise KeyError(f"Unknown spin designation(s): {unknown_spins}")
        self.spins = spin_map
        self._spice_asteroid_sbdbdesigs = self._spice_asteroid_orb["desig"].tolist()
        self._spice_asteroid_spkids = [
            str(KETE_ASTEROIDS_PHYSICS[desig]["spkid"])
            for desig in self._spice_asteroid_sbdbdesigs
        ]

        orb = nbody_orb
        self._orb = orb

        if isinstance(non_gravs, bool):
            if non_gravs:
                self.non_gravs = make_nongravs_models(orb)
            else:
                self.non_gravs = [None] * len(orb)
        else:
            self.non_gravs = list(non_gravs)

        if simstates is None:
            self.jd0 = None
            self.states_propagated_jd0 = None
        else:
            try:
                self.jd0 = simstates.jd
                self.states_propagated_jd0 = simstates.states
            except AttributeError:
                # simstates is path-like
                simstates = kete.SimultaneousStates.load_parquet(simstates)
                self.jd0 = simstates.jd
                self.states_propagated_jd0 = simstates.states

            self.states_propagated_jd0 = self._select_orb_states(
                self.states_propagated_jd0
            )

    def _select_orb_states(self, states: list) -> list:
        """Select cached states whose designations are present in ``self.orb``.

        Missing states are ignored because output caches may contain only a
        subset of the orbit table. Duplicate matches raise `ValueError`.
        """
        return select_cached_states(
            states,
            self.orb["desig"],
            drop_spice_aliases=self._drop_major_asteroids,
            require_complete=False,
        )

    def _validate_orb(self, orb):
        """Validate the orbit DataFrame."""
        if not isinstance(orb, pd.DataFrame):
            raise TypeError("orb must be a pandas DataFrame.")

        missing = [col for col in MINIMUM_ORB_COLS if col not in orb.columns]
        if missing:
            raise ValueError(
                "The orbit DataFrame is missing required columns: " + ", ".join(missing)
            )

    @property
    def orb(self):
        return self._orb

    @orb.setter
    def orb(self, orb):
        self._validate_orb(orb)
        self._orb = orb

    @orb.deleter
    def orb(self):
        """Delete the orbit DataFrame."""
        self._orb = None

    @cached_property
    def states_from_orb(self):
        """Get the initial states of the objects in the orbit file.
        ~1s per 1M objects in orb at first call
        on MBP 14" [2024, macOS 15.2, M4Pro(8P+4E/G20c/N16c/48G)]
        """
        return table_to_states(self.orb) if len(self.orb) else []

    def propagate_n_body(
        self,
        jd0=np.mean,
        jd0_tol: float = 1e-5,
        suppress_errors=True,
        include_asteroids=False,
        objmask=None,
        output=None,
        overwrite=False,
    ):
        """Propagate the orbits to the mean JD of the FOVs.

        Parameters
        ----------
        jd0 : float, callable, optional
            A JD (TDB) to propagate the initial states to. If callable (e.g.,
            `np.mean`), it will be applied to the `.observer.jd` of the FOVs
            (e.g., `np.mean([fov.observer.jd for fov in self.fovc.fovlist])`).
            Default is `np.mean`, which uses the mean JD of the FOVs.

        jd0_tol : float, optional
            Finite, non-negative epoch tolerance in days. Reuse existing
            states when their epoch differs from `jd0` by strictly less than
            this value and `objmask` is `None`. `0` disables this reuse.
            Default is `1e-5` days (0.864 seconds). Reused states retain their
            epoch; this is not a positional accuracy guarantee.
            Existing `output` files still load when `overwrite=False`.

        suppress_errors : bool, optional
            If `True`, errors during propagation will return NaN for the relevant
            state vectors, but propagation will continue. Default is `True`.

        include_asteroids : bool, optional
            If `True`, include asteroids in the propagation. Default is `False`.

        objmask : array-like, optional
            A boolean mask to select which objects to propagate. It will select
            such as `self.states_from_orb[objmask]` to run the propagation on subset of
            the objects. Thus, it must have the length same as `self.states_from_orb`,
            i.e., same as `self.orb`. Default is `None`.

        output : str or `~pathlib.Path`, optional
            If provided, save the propagated states to a parquet file.
            Default is `None`.

        overwrite : bool, optional
            If `True`, re-do the calculation and overwrite the existing output file
            if it exists. If `False`, the `output` will be loaded if it exists.
            Default is `False`.

        Notes
        -----
        If `output` is provided and the file already exists, and `overwrite` is
        `False`, the function will load the existing file instead of redoing
        the calculation. This means a completely meaningless results can be
        returned if the file is not up to date.
        """
        jd0_tol = _check_jd_tol(jd0_tol, "jd0_tol", allow_zero=True)
        output_exists = False
        if output is not None:
            output = str(output)
            output_exists = Path(output).exists()

        if self.fovc is not None and len(self.fovc) == 0:
            self.jd0 = None
            self.states_propagated_jd0 = []
            return

        if not isinstance(jd0, (float, int)):
            # Use the mean JD of the FOVs
            jd0 = jd0(self.fovc.fov_jds)

        # Skip propagation if simstates already at target epoch
        if (
            self.states_propagated_jd0 is not None
            and self.jd0 is not None
            and abs(self.jd0 - jd0) < jd0_tol
            and objmask is None
        ):
            logger.info(
                "Skipping propagation: simstates already at JD %.2f (%d states)",
                jd0,
                len(self.states_propagated_jd0),
            )
            return

        # Determine whether to compute fresh or load from cache
        load_from_cache = output_exists and not overwrite

        if load_from_cache:
            states0 = self._select_orb_states(
                kete.SimultaneousStates.load_parquet(output).states
            )
            logger.debug("Loaded cached states from %s", output)
        else:
            n_states = len(self.states_from_orb)
            if objmask is None:
                selected_mask = np.ones(n_states, dtype=bool)
            else:
                selected_mask = np.asarray(objmask, dtype=bool)
                if len(selected_mask) != n_states:
                    raise ValueError(
                        f"{len(selected_mask)=} does not match number of objects {n_states}"
                    )

            states0 = (
                list(
                    kete.propagate_n_body(
                        listmask(self.states_from_orb, selected_mask),
                        jd=jd0,
                        include_asteroids=include_asteroids,
                        non_gravs=listmask(self.non_gravs, selected_mask),
                        suppress_errors=suppress_errors,
                    )
                )
                if selected_mask.any()
                else []
            )
            logger.info("Propagated %d states to JD %.2f", len(states0), jd0)

        # When drop_major_asteroids=False, the user wants to see raw n-body NaN.
        # When drop_major_asteroids=True, the 5 loaded asteroids are not in orb,
        # so this is a no-op safety net in case any slip through from cache.
        if include_asteroids and self._drop_major_asteroids:
            states0 = replace_loaded_with_spice(states0, jd0)

        # Save to output file if requested (and not loaded from cache)
        if output is not None and not load_from_cache and states0:
            kete.SimultaneousStates(states0).save_parquet(output)
            # Reload to ensure consistency
            states0 = kete.SimultaneousStates.load_parquet(output).states
            logger.debug("Saved propagated states to %s", output)

        self.jd0 = jd0
        self.states_propagated_jd0 = states0

    def fov_state_check(
        self,
        dt_limit=3.0,
        include_asteroids=False,
        use_spice_for_loaded=True,
        include_planets=False,
        spice_targets=None,
    ):
        """Check which objects are in the FOVs after propagation.

        Parameters
        ----------
        dt_limit : float, optional
            Length of time in days where 2-body mechanics is a good approximation.
            Default is ``3.0`` days.

        include_asteroids : bool, optional
            If `True`, pass `include_asteroids=True` to
            `kete.fov.fov_state_check`, enabling perturbation by the 5 large
            kete-loaded asteroids during the 2-body refinement step.
            Default is `False`.

        use_spice_for_loaded : bool, optional
            If `True` and `drop_major_asteroids=True`, use SPICE kernels to
            locate the kete-loaded asteroids (Ceres, Pallas, Vesta, Hygiea,
            Interamnia) in the FOVs. Has no effect when
            `drop_major_asteroids=False` because those asteroids were already
            propagated n-body and will be found (or not) via the n-body FOV
            check. Default is `True`.

        include_planets : bool, optional
            If `True`, also check planets via SPICE using
            `get_default_spice_targets(include_planets=True)`.
            Default is `False`.

        spice_targets : list of str, optional
            Additional SPICE-resolvable target names or IDs to check via
            `kete.fov.fov_spice_check`. Deduplicated against other targets.
            Default is `None`.

        Notes
        -----
        Sets the following attributes after the check:

        self.fov_check_simstates : list of `kete.SimultaneousStates`
            Combined n-body and SPICE results (all FOVs with any object).

        self.fov_check_spice_simstates : list of `kete.SimultaneousStates`
            SPICE-only results; empty list if no SPICE targets were checked.

        self.fov_check_fov2objs : dict
            Maps each FOV designation (str) to a list of object designations
            visible in that FOV.

        self.fov_check_objids : list of str
            Unique object designations visible in at least one FOV.

        self.fov_mask_hasobj : np.ndarray of bool
            Boolean mask over `self.fovc` selecting FOVs that contain objects.

        self.fovc_hasobj : FOVCollection
            Sub-collection of FOVs that contain at least one object.

        self.orb_infov_mask : np.ndarray of bool
            Boolean mask over `self.orb` for objects found in any FOV.

        self.spice_asteroid_infov_mask : np.ndarray of bool
            Boolean mask over `self._spice_asteroid_orb` for SPICE asteroids
            found in any FOV.
        """
        if (
            self.states_propagated_jd0 is not None
            and len(self.states_propagated_jd0) > 0
        ):
            simstas = kete.fov.fov_state_check(
                self.states_propagated_jd0,
                self.fovc.fovlist,
                dt_limit=dt_limit,
                include_asteroids=include_asteroids,
            )
        else:
            simstas = []

        # Handle loaded asteroids that were intentionally dropped before n-body
        # propagation. Use asteroid SPK IDs to avoid name/number ambiguity where
        # "1" resolves to Mercury barycenter instead of Ceres.
        spice_simstas = []
        if use_spice_for_loaded or include_planets or spice_targets is not None:
            spice2check = []

            if use_spice_for_loaded:
                if self._drop_major_asteroids:
                    spice2check.extend(self._spice_asteroid_spkids)

            if include_planets:
                spice2check.extend(
                    get_default_spice_targets(
                        include_planets=True, include_asteroids=False
                    )
                )

            # Add any additional user-specified targets
            if spice_targets is not None:
                spice2check.extend(spice_targets)

            spice2check = list(dict.fromkeys(spice2check))
            if spice2check and len(self.fovc):
                try:
                    result = kete.fov.fov_spice_check(spice2check, self.fovc.fovlist)
                    spice_simstas.extend(result)
                except Exception as e:
                    raise RuntimeError(
                        f"SPICE FOV check failed for targets {spice2check}"
                    ) from e

            if spice_simstas:
                logger.info(
                    "SPICE check found %d SimultaneousStates for loaded targets",
                    len(spice_simstas),
                )

        # Merge n-body and SPICE results
        all_simstas = list(simstas) + spice_simstas

        # Convenience: Collect the designations of the FOVs and objects
        fov2objs = {}
        # key = FOV's designations (str)
        # value = list of object designations in that FOV (list[str])
        for _ss in all_simstas:
            # Use list comprehension instead of inner loop with append
            _objids = [map_spice_name_to_desig(_s.desig) for _s in _ss.states]
            fov2objs.setdefault(_ss.fov.observer.desig, []).extend(_objids)

        # For ~1000 elements, below is ~ 10x faster than
        #    np.unique(np.concatenate(list(fov2objs.values())))
        uniq_objids = set()
        for objids in fov2objs.values():
            uniq_objids.update(objids)
        uniq_objids = list(uniq_objids)

        self.fov_check_simstates = all_simstas
        self.fov_check_spice_simstates = spice_simstas  # Store separately for reference
        self.fov_check_fov2objs = fov2objs
        self.fov_check_objids = uniq_objids

        # FOVs with objects
        self.fov_mask_hasobj = self.fovc.mask_by_desig(fov2objs.keys())
        self.fovc_hasobj = FOVCollection(self.fovc[self.fov_mask_hasobj])

        # objects in at least one of FOV
        self.orb_infov_mask = self.orb["desig"].isin(uniq_objids)
        self.spice_asteroid_infov_mask = self._spice_asteroid_orb["desig"].isin(
            uniq_objids
        )

        logger.info("FOV check: %d objects in %d FOVs", len(uniq_objids), len(fov2objs))

    def calc_ephems(
        self,
        gpar_default=0.15,
        sort_by=["vmag"],
        compact=True,
        add_obsid=True,
        drop_obsindex=True,
        add_jds=True,
        output=None,
        overwrite=False,
        spins=None,
        lunar_elong=True,
    ):
        """Calculate ephemerides for the objects in the FOVs.

        add_obsid : bool, optional
            If `True`, the ephemerides will have a column "obsid" with the
            observer designations. This may increase memory usage
            significantly, especially if there are many `str` obsids for
            millions of rows. Default is `True`.

        drop_obsindex : bool, optional
            If `True`, the "obsindex" column will be dropped from the
            ephemerides. This is useful especially if `add_obsid` is `True`.
            Default is `True`.

        spins : dict or sequence or `None`, optional
            Per-call spin/pole model override. If `None`, constructor
            `spins` are used. Mapping keys are `"desig"` values; sequences
            are row-aligned to the original constructor `orb`.

        lunar_elong : bool, optional
            If `True`, add the ``"lunar_elong"`` column (Target-Observer-Moon
            angle in degrees). Default is `True`.
        """
        if self.fov_check_simstates:
            spice_desigs = set(self._spice_asteroid_orb["desig"])
            ephem_orb = pd.concat(
                [
                    self.orb.loc[~self.orb["desig"].isin(spice_desigs)],
                    self._spice_asteroid_orb,
                ],
                ignore_index=True,
            )
            spin_models = self.spins
            if spins is not None:
                spin_models = _normalize_spin_models(
                    spins,
                    pd.DataFrame({"desig": self._spin_orb_desigs}),
                    valid_desigs=set(ephem_orb["desig"]),
                )
            eph, obsindex = calc_ephems(
                ephem_orb,
                self.fov_check_simstates,
                gpar_default=gpar_default,
                sort_by=sort_by,
                add_jds=add_jds,
                compact=compact,
                output=output,
                overwrite=overwrite,
                spins=spin_models,
                lunar_elong=lunar_elong,
            )
            if add_obsid:
                # Add the observer designations to the ephemerides
                # Use NumPy array indexing instead of slow .apply()
                obsindex_arr = np.array(obsindex)
                eph["obsid"] = obsindex_arr[eph["obsindex"].values]
            if drop_obsindex:
                eph.drop(columns=["obsindex"], inplace=True)

            self.eph = eph
            self.eph_obsindex = obsindex

        else:
            Warning("No valid FOV states for ephemeris calculation.")
            self.eph = None
            self.eph_obsindex = None

    @cached_property
    def eph_obsids(self):
        """Get the observer designations for the ephemerides.

        Useful as `self.eph["obsid"] = self.eph_obsids`
        """
        try:
            # Use NumPy array indexing instead of slow .apply()
            obsindex_arr = np.array(self.eph_obsindex)
            return obsindex_arr[self.eph["obsindex"].values]
        except KeyError:
            # if obsindex is dropped in calc_ephems()
            return np.array(self.eph["obsid"])

    def world2pix():
        pass


def _calc_ephem(
    orb,
    simulstates,
    gpar_default=0.15,
    rates_in_arcsec_per_min=True,
    sort_by=None,
    spins=None,
    lunar_elong=True,
):
    """Calculate the ephemerides for the objects in the FOVs.

    Parameters
    ----------
    orb : `~pandas.DataFrame`
        Orbit data with columns of orbital elements.

    simulstates : `~kete.SimultaneousStates`
        Simultaneous states of the objects in the FOV.

    gpar_default : float, optional
        Default slope parameter (G in the IAU H, G model) for the objects.
        Default is ``0.15``.

    rates_in_arcsec_per_min : bool, optional
        If `True`, the rates will be in arcsec/min instead of degrees/day.
        Default is `True`.

    sort_by : list, optional
        List of columns to sort the output DataFrame by. Default is ``["vmag"]``.

    spins : dict or `None`, optional
        Spin/pole models keyed by object designation. If provided,
        matching objects receive sub-observer/sub-solar point columns.

    lunar_elong : bool, optional
        If `True`, add the ``"lunar_elong"`` column. Default is `True`.

    """
    # NOTE: This is generally a very fast function compared to other SSO
    #   related calculations. I did not put much effort into optimizing it.
    geometry_spins = None
    if spins:
        geometry_spins = {}
        for state in simulstates.states:
            raw_desig = state.desig
            mapped_desig = map_spice_name_to_desig(raw_desig)
            if mapped_desig in spins:
                geometry_spins[raw_desig] = spins[mapped_desig]
            elif raw_desig in spins:
                geometry_spins[raw_desig] = spins[raw_desig]
    geoms = calc_geometries(
        simulstates,
        rates_in_arcsec_per_min=rates_in_arcsec_per_min,
        spin=geometry_spins,
        do_lunar_elong=lunar_elong,
    )
    # Ensure designations match orb (e.g., "vesta" -> "4")
    geoms["desig"] = [map_spice_name_to_desig(d) for d in geoms["desig"]]

    orb_indexed = _ephem_orb_indexed(orb)
    geoms_desig = np.asarray(geoms["desig"])

    # Check for matches. get_indexer() does one vectorized lookup against the
    # prebuilt designation index instead of rebuilding a set per FOV.
    orb_locs = orb_indexed.index.get_indexer(geoms_desig)
    has_orb_mask = orb_locs >= 0

    unmatched = geoms_desig[~has_orb_mask].tolist()
    if unmatched:
        logger.debug(
            "Objects without orbit data (SPICE-only, will have NaN vmag): %s...",
            unmatched[:5],
        )

    # Initialize vmag array with NaN for all objects
    n_objects = len(geoms["desig"])
    vmag = np.full(n_objects, np.nan)

    # Only calculate magnitudes for objects with orbit data
    if has_orb_mask.any():
        # Get indices and designations of objects with orbit data
        orb_indices = np.where(has_orb_mask)[0]
        orb_aligned = orb_indexed.iloc[orb_locs[has_orb_mask]]

        # Extract parameters for magnitude calculation
        if "G" in orb_aligned.columns:
            g_vals = orb_aligned["G"].fillna(gpar_default).to_numpy()
        else:
            g_vals = np.full(len(orb_aligned), gpar_default)

        h_vals = _ephem_orb_values(orb_aligned, "H")
        m1 = _ephem_orb_values(orb_aligned, "M1")
        m2 = _ephem_orb_values(orb_aligned, "M2")
        k1 = _ephem_orb_values(orb_aligned, "K1")
        k2 = _ephem_orb_values(orb_aligned, "K2")
        pc = _ephem_orb_values(orb_aligned, "PC")

        # Extract geometry for these objects
        alpha_sub = np.array(geoms["alpha"])[orb_indices]
        r_obs_sub = np.array(geoms["r_obs"])[orb_indices]
        r_hel_sub = np.array(geoms["r_hel"])[orb_indices]

        vmags = iau_hg_mag(
            h_vals, alpha_sub, gpar=g_vals, robs=r_obs_sub, rhel=r_hel_sub
        )
        tmags, nmags = comet_mag(
            m1=m1,
            m2=m2,
            k1=k1,
            k2=k2,
            pc=pc,
            alpha__deg=alpha_sub,
            robs=r_obs_sub,
            rhel=r_hel_sub,
        )
        # Either vmag or tmag/nmag, whichever is the brightest
        mag_sub = np.nanmin([vmags, tmags, nmags], axis=0)

        # Place calculated magnitudes into the full array
        vmag[orb_indices] = mag_sub

    # Fill remaining NaN vmag with a large value (99.0 = invisible)
    vmag[np.isnan(vmag)] = 99.0
    geoms["vmag"] = vmag

    geoms = pd.DataFrame.from_dict(geoms)

    if sort_by is not None:
        geoms = geoms.sort_values(sort_by).reset_index(drop=True)

    return geoms, orb


def _ephem_orb_indexed(orb):
    """Return the minimal orbit table used by ephemeris magnitude calculations."""
    if "desig" not in orb.columns:
        if orb.index.has_duplicates:
            logger.warning(
                "Duplicate designations found in orbit file. "
                "Magnitude calculation may be incorrect."
            )
            return orb.loc[~orb.index.duplicated(keep="first")]
        return orb

    data = {}
    for col in _EPHEM_ORB_COLS:
        if col in orb.columns:
            data[col] = orb[col].to_numpy(copy=False)

    orb_indexed = pd.DataFrame(
        data,
        index=pd.Index(orb["desig"].to_numpy(copy=False), name="desig"),
        copy=False,
    )

    if orb_indexed.index.has_duplicates:
        logger.warning(
            "Duplicate designations found in orbit file. "
            "Magnitude calculation may be incorrect."
        )
        orb_indexed = orb_indexed.loc[~orb_indexed.index.duplicated(keep="first")]

    return orb_indexed


def _ephem_orb_values(orb, col, fill_value=np.nan):
    """Return an orbit column, defaulting only over the aligned subset."""
    if col in orb.columns:
        return orb[col].to_numpy()
    return np.full(len(orb), fill_value)


def calc_ephems(
    orb,
    simulstates,
    gpar_default=0.15,
    rates_in_arcsec_per_min=True,
    add_jds=False,
    sort_by=["vmag"],
    compact=True,
    output="eph.parq",
    overwrite=False,
    spins=None,
    lunar_elong=True,
    **kwargs,
):
    """Calculate ephemerides for the objects in the FOV.
    Run _calc_ephem for multiple SimultaneousStates

    Parameters
    ----------
    orb : `~pandas.DataFrame`
        Orbit data with columns of orbital elements.

    simulstates : iterable of `~kete.SimultaneousStates`
        Simultaneous states of the objects in the FOV. It is recommended
        each element has `.fov.observer.desig`.

    gpar_default : float, optional
        Default slope parameter (G in the IAU H, G model) for the objects.
        Default is ``0.15``.

    rates_in_arcsec_per_min : bool, optional
        If `True`, the rates will be in arcsec/min instead of degrees/day.
        Default is `True`.

    add_jds : bool, optional
        If `True`, add two columns ``"jd_tdb"``, ``"jd_utc"`` for the Julian date (TDB) and (UTC) to the output DataFrame. Default is `False`.
        Many times it is redundant to calculate both, but because general
        users prefer UTC while all N-body calculations are done in TDB,
        generating both at the same time makes code easier. Depending on
        the disk/ram usage, the user can drop the unnecessary column.

    sort_by : list, optional
        List of columns to sort the output DataFrame by. Default is ``["vmag"]``.

    compact : bool, optional
        If `True`, apply advanced compression to the output DataFrame using
        `~skyloc.ioutils.ephemeris.compact_ephem_parq_cols` (integer scaling +
        HEALPix coordinate encoding) before saving. This significantly reduces
        file size at the cost of precision (typically sub-arcsecond for
        coordinates, <1 mmag for vmag). The saved file can be loaded with
        `~skyloc.ioutils.ephemeris.load_compact_parq_ephem`.
        Default is `True`.

    output : str or `~pathlib.Path`, optional
        Path to the output file where the ephemerides will be saved in
        Parquet format. Default is ``"eph.parq"``. If `None`, no output file is
        saved.

    overwrite : bool, optional
        If `True`, overwrite the output file if it already exists.
        Default is `False`.

    spins : dict or `None`, optional
        Spin/pole models keyed by object designation. If provided,
        matching objects receive sub-observer/sub-solar point columns.

    lunar_elong : bool, optional
        If `True`, add the ``"lunar_elong"`` column (Target-Observer-Moon
        angle in degrees). Default is `True`.

    **kwargs : dict, optional
        Additional keyword arguments to pass to `pandas.DataFrame.to_parquet()`.

    Returns
    -------
    dfs : `~pandas.DataFrame`
        DataFrame containing the ephemerides of the objects in the FOV.

    obsids : list of str
        List of observer designations for "obsindex" column in `dfs`.
        The true designation can be found as `dfs["obsindex"].apply(lambda x:
        obsids[x])`. But doing this *might* increase the memory usage **a lot**
        because of long strings in the `obsids` list.

    Notes
    -----
    Included columns are::
        - alpha :
            The phase angles (Sun-Object-Observer) in degrees.
        - elong :
            The solar elongation angles (Target-Observer-Sun) in degrees, in the
            range ``[0, 180]``.
        - elong_lead :
            Boolean leading/trailing flag. For non-degenerate geometry,
            ``True`` means that the target is at increasing observer-centered
            ecliptic longitude from the Sun (leading), and ``False`` means
            decreasing longitude (trailing). If the Sun and target are exactly
            collinear in ecliptic longitude, the direction is undefined and
            ``False`` is returned.
        - lunar_elong :
            The lunar elongation angles (Target-Observer-Moon) in degrees, in
            the range ``[0, 180]``. Only if `lunar_elong` is `True`.
        - r_hel, r_obs :
            The heliocentric and observer-centric distances in AU.
        - ra, dec :
            The observer-centric (J2000) right ascension and declination in degrees.
        - racosdec_rate, dec_rate :
            The observer-centric (J2000) right ascension and declination rates
            in degrees per day (or arcsec/min if `rates_in_arcsec_per_min` is
            `True`).
        - hel_ecl_lons, hel_ecl_lats :
            The heliocentric ecliptic longitudes and latitudes in degrees.
        - obs_ecl_lons, obs_ecl_lats :
            The observer-centric ecliptic longitudes and latitudes in degrees
            (e.g., the observer is the Earth).
        - sky_motion, sky_motion_pa :
            The apparent angular rate of the target in the plane-of-sky in
            degrees/day (or arcsec/min if `rates_in_arcsec_per_min` is `True`),
            and the position angle in degrees. PA is positive if RA rate is
            positive (i.e., measured counter-clockwise from the apparent
            of-date north pole direction, which is identical to JPL Horizons)
        - sun_target_pa :
            The position angle of the Sun-to-target direction as seen from the
            observer, projected onto the plane of sky at the object's position.
            Measured East-of-North in degrees, with the same sign convention as
            `sky_motion_pa`. Equivalent to JPL Horizons' ``sunTargetPA`` column.
        - vmag :
            The apparent magnitude of the object in V-band based on IAU H, G
            magnitude system *or* comet N-/T-mag system from Horizons. `nanmin`
            of those values will be used (i.e., T-mag for comets whenever
            possible).
        - obsindex :
            The index of the observer of `simulstates`, starting from 0.
        - jd_tdb, jd_utc :
            The Julian date (TDB) and (UTC) in days. (only if `add_jds` is `True`)
    """
    dfs = []
    orb_indexed = _ephem_orb_indexed(orb)
    obsids = []

    if isinstance(simulstates, kete.SimultaneousStates):
        # If a single SimultaneousStates is provided, convert it to a list
        simulstates = [simulstates]

    for idx, _simulstates in enumerate(list(simulstates)):
        eph, _ = _calc_ephem(
            orb_indexed,
            _simulstates,
            gpar_default=gpar_default,
            rates_in_arcsec_per_min=rates_in_arcsec_per_min,
            sort_by=None,
            spins=spins,
            lunar_elong=lunar_elong,
        )
        eph["obsindex"] = idx
        if add_jds:
            eph["jd_tdb"] = _simulstates.jd
        obsids.append(_simulstates.fov.observer.desig)
        dfs.append(eph)

    dfs = pd.concat(dfs, ignore_index=True)

    if add_jds:
        # Vectorized TDB to UTC conversion (astropy.time.Time handles arrays)
        dfs["jd_utc"] = tdb2utc(dfs["jd_tdb"].values, format="jd").jd

    if sort_by is not None:
        dfs = dfs.sort_values(["obsindex"] + sort_by).reset_index(drop=True)

    if output is not None:
        output = Path(output)
        if overwrite or not output.exists():
            if compact:
                dfs_to_save = compact_ephem_parq_cols(dfs, dtypes=EPH_DTYPES_BASE)
            else:
                dfs_to_save = dfs
            dfs_to_save.to_parquet(output, **kwargs)
            logger.debug("Saved ephemeris to %s", output)

    return dfs, obsids
