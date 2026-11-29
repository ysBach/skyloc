import logging
import warnings
from collections.abc import Mapping
from functools import cached_property
from numbers import Real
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
from .keteutils import _util as keteutils_util
from .keteutils._kete_compat import (
    fov_state_check,
    loaded_objects_with_ids,
    propagate_n_body,
)
from .keteutils._kete_import import KETE_GE_3_3, kete
from .keteutils._util import jd2float
from .keteutils.fov import FOVCollection
from .keteutils.propagate import (
    calc_geometries,
    make_nongravs_models,
    prepare_nbody_orbits,
    replace_loaded_with_spice,
)
from .keteutils.statevec import (
    load_simstates,
    save_simstates,
    select_cached_states,
)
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


def _non_gravs_by_desig(non_gravs, orb, *, name="non_gravs"):
    """Match an explicit model sequence to the given orbit rows."""
    non_grav_models = list(non_gravs)
    if len(non_grav_models) != len(orb):
        raise ValueError(f"{name} sequence length must match the input orb length.")
    desigs = orb["desig"]
    model_map = dict(zip(desigs, non_grav_models))
    if len(model_map) != len(non_grav_models):
        duplicates = sorted(set(desigs[desigs.duplicated()]))
        raise ValueError(f"Duplicate orbit designation(s) for {name}: {duplicates}")
    return model_map


def locator_twice(
    fovs,
    orb,
    simstates=None,
    drop_major_asteroids=True,
    jd0=None,
    include_asteroids=(False, True),
    dt_limit=None,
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
    vmag_max: float | None = None,
    keep_comets: bool = True,
):
    """Find the objects in FOVs in 2 stages, and compute their ephemerides.

    Each stage has its own settings: `jd0`, `include_asteroids`, `dt_limit`,
    `non_gravs`, and `use_spice_for_loaded`. See Notes for details.

    Parameters
    ----------
    fovs : FOVCollection, or iterable of `kete.fov.FOV`
        Field of View(s) to check the propagated states against.

    orb : `pandas.DataFrame`
        Orbit file with columns of orbital elements. See
        `query.fetch_orb()`.

    simstates : `~kete.SimultaneousStates`, path-like, optional
        States to reuse for faster computation by bypassing recomputation if
        `jd0` is `None` or within `jd0_tol` days. Then the locator will use
        `simstates` without new propagation. Otherwise, `orb` is used (propagated
        to proper`jd0`), and `simstates` are ignored. A path is read with
        `~skyloc.keteutils.load_simstates` (not the default loader in `kete`).
        Default is `None`.

    drop_major_asteroids : bool, optional
        If `True`, drop the major asteroids from the `orb`. The major
        asteroids are the 5 asteroids whose masses kete uses with
        `include_asteroids`: 1 Ceres, 2 Pallas, 4 Vesta, 10 Hygiea, and 704
        Interamnia. Default is `True`.

    jd0 : 2-tuple of {float, callable, `None`}, or `None`, optional
        The epochs (TDB JD) to which the stages to use (i.e., propagate the
        objects to). A callable (e.g., `np.mean`) takes 1 argument as the list
        of all FOV epochs of the stage and returns the output. `None` (default)
        lets skyloc pick it:

        * If the stage already has states (`simstates`, or in the 2nd stage,
          the reused 1st-stage states), we use them at their own epoch.
        * Otherwise, `np.min(FOV epochs)` for kete (>=3.3), and
          the (min + max) / 2 for kete_ipac (v1.x). See Notes.

        ``jd0=None`` is the same as ``(None, None)``.

    include_asteroids : 2-tuple of bool, optional
        If `True`, the N-body motion of that stage includes the masses of the 5
        major asteroids. Default is ``(False, True)``.

    dt_limit : float, 2-tuple of float, or None, optional
        Longest time span in days of 2-body motion, one value per stage. A
        float sets `dt_limit[0]` only. `None`, for the whole value or one
        item, means ``(5.0a, 0.5)``. See Notes.
        Default is `None`.

    suppress_errors : bool, optional
        If `True`, suppress errors during propagation. Default is `True`.

    add_obsid : bool, optional
        If `True`, add "obsid" column to the result. Default is `True`.

    drop_obsindex : bool, optional
        If `True`, drop "obsindex" column from the result. Default is `True`.

    add_jds : bool, optional
        If `True`, add "jd_tdb" and "jd_utc" columns to the result.
        Default is `True`.

    non_gravs : 2-tuple of 2 settings, optional
        Non-gravitational models of each stage. `True` builds the models from
        `orb`, and `False` disables them. A sequence for the 2nd stage must
        contain one model or `None` per row of the **original** `orb`,
        including rows that the 1st stage excludes. Default is ``[True,
        True]``.

    calc_ephems_crude : bool, optional
        If `True`, calculate ephemerides after the 1st stage.
        Default is `False`.

    use_spice_for_loaded : tuple of bool, optional
        If `True`, that stage also finds the major asteroids in the FOVs, with
        their SPICE states. Default is ``(True, True)``.

    jd0_tol : float, optional
        Finite, non-negative epoch tolerance in days for both stages.
        Reuse requires an epoch difference strictly less than this value;
        `0` disables reuse. Default is `1e-5` days (0.864 sec).
        Reused states retain their epoch. This is not a positional accuracy
        guarantee.

    lunar_elong : bool, optional
        If `True`, add the ``"lunar_elong"`` column (Target-Observer-Moon
        angle in degrees) to the ephemerides. Default is `True`.

    vmag_max : float or `None`, optional
        If given, the 1st stage drops the objects whose V is larger than this
        in every FOV where it found them (`SSOLocator.drop_faint`). V is from
        the 1st-stage states, at the epoch and from the observer of each FOV.
        Objects without any magnitude parameter are kept. `None` (default)
        keeps all objects.

    keep_comets : bool, optional
        If `True`, `vmag_max` does not drop comets. Default is `True`.

    Returns
    -------
    sl1, sl2 : `SSOLocator`
        The locators of the 1st and 2nd stages. `sl2` is identical to `sl1` if
        the 2nd stage is skipped.

    Notes
    -----
    .. note::
       TL;DR: the 1st stage quickly drops the objects that have no hope of
       being in any FOV (For any reasonably large FoVs, >90% of them). Then the
       2nd stage computes the ephemerides of the remaining candidates
       precisely (<< 1 arcsec offset).

    **1st stage (quick approximation)** finds the **candidates**. All
    objects are propagated with N-body **to `jd0[0]`** (not to each FOV
    epoch), and then checked against the FOVs with
    ``kete.fov.fov_state_check``:

    * `kete_ipac` (v1.x): FOVs are grouped so that each group spans ``< 2 *
      dt_limit[0]`` days by kete. The states are propagated with N-body to the
      middle epoch of a group only if it is ``>= dt_limit[0]`` days away from
      the current state epoch. Then each FOV ``<= dt_limit[0]`` days from the
      state epoch uses the quick 2-body approximation, and the other FOVs use
      N-body. So I recommend chunks of FOVs that span ``< 2 * dt_limit[0]``
      days. The default `jd0[0]` is the middle of the FOV epochs, because it
      makes the longest 2-body step as short as possible.
    * `kete` (>=3.3): the FOV check is always N-body to each FOV epoch, and it
      has no `dt_limit`. It is exact, but it can be much slower than 2-body
      when we have > 1M of objects and the FOV epochs are close to `jd0[0]`.
      kete first propagates every object to the earliest FOV epoch, so the
      default `jd0[0]` is that epoch, and this first N-body run is not
      repeated. A `dt_limit` value other than `None` is not used, and gives a
      `UserWarning`.

    **2nd stage (precise)** checks only the **candidates**, with
    ``kete.fov.fov_state_check``, and computes their precise ephemerides. They
    are propagated with N-body to `jd0[1]`, again from the orbital elements.
    Two shortcuts avoid repeating the same work:

    * If both stages have the same `include_asteroids` and `non_gravs`, and
      `jd0[1]` is `None` or within `jd0_tol` days of the 1st-stage epoch,
      the 2nd stage reuses the states of the 1st stage.
    * With kete (>=3.3), if both stages have the same `jd0`,
      `include_asteroids`, `non_gravs`, and `use_spice_for_loaded`, the 2nd
      stage would only repeat the 1st stage. So it is skipped: the
      ephemerides are computed from the 1st stage, and `sl2` is `sl1`. With
      the same callable `jd0` (e.g., `np.mean`), the two start epochs can
      differ because the 2nd stage has fewer FOVs, but this changes only the
      integration path, not the forces.

    The 2nd stage looks only at the FOVs that contain candidates. If only the
    2nd stage uses SPICE (`use_spice_for_loaded`), it checks the major
    asteroids in all FOVs.

    **Forces.** Each stage can include the masses of the major asteroids
    (`include_asteroids`) and non-gravitational forces (`non_gravs`).
    Non-gravitational forces are on in both stages by default, because they
    barely add computation time: only 977 of 1,573,014 orbits (0.06%) in the
    SBDB table of 2026-09-29 have A1, A2, A3, or DT. Of course, both are
    tunable. kete_ipac (v1.x) applies non-gravitational forces only when it
    propagates to `jd0`, and its FOV check ignores them.

    **Cached states.** For repeated full-catalog runs, prepare the states with
    `CachedOrbPropagator` and pass them as `simstates`, together with the
    same `orb`. A stage that uses them (see `jd0`) does not propagate them
    again, so they must have been made with force settings that suit that
    stage. Missing objects are simply omitted, and this function does not
    check where the states came from.
    """
    if jd0 is None:
        jd0 = (None, None)
    if dt_limit is None:
        dt_limit = (None, None)
    elif isinstance(dt_limit, Real):
        dt_limit = (dt_limit, None)
    else:
        dt_limit = tuple(dt_limit)
    if KETE_GE_3_3:
        ignored = [f"dt_limit[{i}]" for i in range(2) if dt_limit[i] is not None]
        if ignored:
            warnings.warn(
                f"{' and '.join(ignored)} ignored with kete (>=3.3): its FOV check is "
                "exact N-body. Use None for an ignored value to silence this warning.",
                UserWarning,
                stacklevel=2,
            )
    dt_limit = tuple(
        default if value is None else value
        for value, default in zip(dt_limit, (5.0, 0.5))
    )
    # The kete (>=3.3) FOV check does not take dt_limit.
    pass_dt_limit = (None, None) if KETE_GE_3_3 else tuple(dt_limit)
    non_gravs1, non_gravs2 = non_gravs
    models2 = (
        None
        if isinstance(non_gravs2, bool)
        else _non_gravs_by_desig(non_gravs2, orb, name="non_gravs[1]")
    )
    if simstates is not None:
        if not isinstance(simstates, kete.SimultaneousStates):
            simstates = load_simstates(simstates)

    sl1 = SSOLocator(
        fovs=fovs,
        orb=orb,
        simstates=simstates,
        non_gravs=non_gravs1,
        drop_major_asteroids=drop_major_asteroids,
    )
    sl1.propagate_n_body(
        jd0=jd0[0],
        jd0_tol=jd0_tol,
        suppress_errors=suppress_errors,
        include_asteroids=include_asteroids[0],
    )
    sl1.fov_state_check(
        dt_limit=pass_dt_limit[0],
        include_asteroids=include_asteroids[0],
        use_spice_for_loaded=use_spice_for_loaded[0],
    )
    if vmag_max is not None:
        sl1.drop_faint(vmag_max, keep_comets=keep_comets)

    skip_second = (
        KETE_GE_3_3
        and jd0[0] == jd0[1]
        and include_asteroids[0] == include_asteroids[1]
        and non_gravs1 is non_gravs2
        and use_spice_for_loaded[0] == use_spice_for_loaded[1]
    )
    if calc_ephems_crude or skip_second:
        sl1.calc_ephems(
            add_obsid=add_obsid,
            drop_obsindex=drop_obsindex,
            add_jds=add_jds,
            lunar_elong=lunar_elong,
        )
    if skip_second:
        logger.info(
            "2nd stage skipped: kete (>=3.3) and both stages have the same "
            "settings, so it would repeat the 1st-stage N-body check."
        )
        return sl1, sl1

    sl2_fovs = sl1.fovc_hasobj
    sl2_orb = sl1.orb.loc[sl1.orb_infov_mask].copy()
    if (
        drop_major_asteroids
        and not use_spice_for_loaded[0]
        and use_spice_for_loaded[1]
        and len(sl1._spice_asteroid_orb)
    ):
        # There were no SPICE checks to narrow the SPICE objects or their fields.
        sl2_fovs = sl1.fovc
        sl2_spice_orb = sl1._spice_asteroid_orb
    else:
        sl2_spice_orb = sl1._spice_asteroid_orb.loc[
            sl1.spice_asteroid_infov_mask
        ].copy()

    # Stage 2 reuses the stage-1 states if its start epoch and forces match.
    # jd0[1]=None takes the stage-1 epoch.
    sl2_simstates = simstates
    if (
        include_asteroids[0] == include_asteroids[1]
        and non_gravs1 is non_gravs2
        and sl1.jd0 is not None
        and sl2_fovs is not None
        and len(sl2_fovs) > 0
        and len(sl2_orb) > 0
    ):
        jd0_2 = jd0[1]
        if jd0_2 is None:
            jd0_2 = sl1.jd0
        elif not isinstance(jd0_2, (float, int)):
            jd0_2 = jd0_2(sl2_fovs.fov_jds)
        if abs(jd0_2 - sl1.jd0) < jd0_tol:
            candidates = set(sl2_orb["desig"])
            reused = [st for st in sl1.states_propagated_jd0 if st.desig in candidates]
            if reused:
                sl2_simstates = kete.SimultaneousStates(reused)

    sl2 = SSOLocator(
        fovs=sl2_fovs,
        orb=sl2_orb,
        simstates=sl2_simstates,
        non_gravs=(
            non_gravs2 if models2 is None else [models2[d] for d in sl2_orb["desig"]]
        ),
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
        dt_limit=pass_dt_limit[1],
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


class SpiceLocator(Locator):
    """A class to locate objects in a given Field of View (FOV) using SPICE.

    This locator uses SPICE kernels to compute ephemerides for planets,
    satellites, and the major asteroids. It bypasses N-body propagation, which
    can produce NaN for objects that are also perturbers, such as the major
    asteroids.

    Parameters
    ----------
    fovs : FOVCollection, or iterable of `kete.FOV`
        Field of View(s) to check against.

    targets : list of str, optional
        List of target names to locate. These must be SPICE-resolvable names
        (planets, satellites, or the major asteroids).
        If `None`, uses default targets from `get_default_spice_targets()`.
        Default is `None`.

    include_planets : bool, optional
        If `True` and targets is `None`, include default planets.
        Default is `True`.

    include_asteroids : bool, optional
        If `True` and targets is `None`, include the major asteroids.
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

        self.loaded = loaded_objects_with_ids()

        # Results storage (populated by fov_spice_check)
        self.fov_check_simstates = None
        self.fov_check_fov2objs = None
        self.fov_check_objids = None

    def load_spice(self, fpaths):
        """Load additional SPK kernels on top of the loaded kernels.

        Parameters
        ----------
        fpaths : str, Path, or list of str or Path
            Path(s) to SPK (``.bsp``) files, e.g., planetary satellite kernels.

        Notes
        -----
        Kete has no public function that adds SPK files without first
        clearing all kernels (``kete.spice.kernel_reload`` clears them), so
        this calls ``kete._core.spk_load``, which exists in kete_ipac (v1.x)
        and kete (>=3.3). Where an added file and a loaded kernel cover the same
        object and time, kete (>=3.3) uses the file loaded last and kete_ipac
        (v1.x) uses the file loaded first.
        """
        if isinstance(fpaths, (str, Path)):
            fpaths = [fpaths]
        kete._core.spk_load([str(f) for f in fpaths])
        keteutils_util._KETE_CACHE = None
        self.loaded = loaded_objects_with_ids()

    def fov_spice_check(self):
        """Check which SPICE targets are visible in the FOVs.

        Uses `kete.fov.fov_spice_check()` to determine visibility of
        planets, satellites, and the major asteroids.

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
            ``"vesta"`` for the major asteroids, or ``"mars barycenter"``).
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

            # Add magnitude estimates for the major asteroids if available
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
                eph["jd_tdb"] = jd2float(_simulstates.jd)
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
    fovs : FOVCollection, or iterable of `kete.FOV`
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
        # [(indices, fov), ...] for FOVs that contain objects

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
        fovs : FOVCollection, or iterable of `kete.fov.FOV`
            Field of View(s) to check the propagated states against.

        orb : `pandas.DataFrame`
            Orbit file with columns of orbital elements. See
            `query.fetch_orb()`.

        simstates : `~kete.SimultaneousStates`, path-like, or `None`, optional
            Pre-propagated states at a common epoch, or a Parquet path
            read by `~skyloc.keteutils.load_simstates`.
            `propagate_n_body` reuses them when its `jd0` is `None` or within
            `jd0_tol` of their epoch; otherwise it starts from `orb`.
            File paths load without catalog-fingerprint validation. If `None`,
            call `propagate_n_body` before `fov_state_check`. Default is `None`.

        non_gravs : sequence or bool, optional
            An explicit sequence contains one `kete.NonGravModel` or
            `None` per row of either the input `orb` or the N-body orbit
            table after dropping the major asteroids. Use the row order of the
            corresponding table. Models for dropped rows are unused.
            If `True`, `keteutils.make_nongravs_models` will be used, i.e.,
            objects with non-gravitational terms will have non-gravitational
            models by `kete.NonGravModel.new_comet()`.
            If `False`, no non-gravitational terms will be used for any object.
            Default is `True`.

        copy_orb : bool, optional
            If `True`, copy the `orb` DataFrame. Default is `False`.

        drop_major_asteroids : bool, optional
            If `True`, the major asteroids (1 Ceres, 2 Pallas, 4 Vesta, 10 Hygiea, and 704 Interamnia)
            are dropped from `orb` before N-body propagation. Their orbits are stored in
            `self._spice_asteroid_orb` and checked via SPICE in
            `fov_state_check` (when `use_spice_for_loaded=True`).
            Default is `True`.

        spice_asteroid_orb : `pandas.DataFrame` or `None`, optional
            Orbit rows for the SPICE-loadable asteroids, used instead of
            extracting them automatically from `orb`. Useful in the 2nd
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

        nbody_orb, spice_orb, _ = prepare_nbody_orbits(
            orb,
            use_nongravs=False,
            drop_major_asteroids=drop_major_asteroids,
        )
        if spice_asteroid_orb is not None:
            self._spice_asteroid_orb = spice_asteroid_orb
        else:
            self._spice_asteroid_orb = spice_orb
        self.spins = _normalize_spin_models(
            spins,
            orb,
            valid_desigs=set(orb["desig"]).union(self._spice_asteroid_orb["desig"]),
        )
        self._spice_asteroid_sbdbdesigs = self._spice_asteroid_orb["desig"].tolist()
        self._spice_asteroid_spkids = [
            str(KETE_ASTEROIDS_PHYSICS[desig]["spkid"])
            for desig in self._spice_asteroid_sbdbdesigs
        ]

        self._orb = nbody_orb

        if isinstance(non_gravs, bool):
            if non_gravs:
                self.non_gravs = make_nongravs_models(nbody_orb)
            else:
                self.non_gravs = [None] * len(nbody_orb)
        else:
            models = list(non_gravs)
            if len(models) == len(orb):
                model_map = _non_gravs_by_desig(models, orb)
                self.non_gravs = [model_map[d] for d in nbody_orb["desig"]]
            elif len(models) == len(nbody_orb):
                self.non_gravs = models.copy()
            else:
                raise ValueError(
                    "non_gravs sequence length must match the input orb "
                    f"({len(orb)} rows) or the N-body orbit table "
                    f"({len(nbody_orb)} rows); got {len(models)}."
                )

        if simstates is None:
            self.jd0 = None
            self.states_propagated_jd0 = None
        else:
            try:
                self.jd0 = jd2float(simstates.jd)
                self.states_propagated_jd0 = simstates.states
            except AttributeError:
                # simstates is path-like
                simstates = load_simstates(simstates)
                self.jd0 = jd2float(simstates.jd)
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
        jd0=None,
        jd0_tol: float = 1e-5,
        suppress_errors=True,
        include_asteroids=False,
        objmask=None,
        output=None,
        overwrite=False,
    ):
        """Propagate the orbits to the start epoch `jd0`.

        Parameters
        ----------
        jd0 : float, callable, or None, optional
            Start epoch (TDB JD). A float is the epoch itself, and a callable
            (e.g., `np.mean`) computes it from the FOV epochs,
            ``self.fovc.fov_jds``. `None` uses the states that already exist,
            at their own epoch: first the states of this locator (from
            `simstates` or an earlier call, unless `jd0_tol` is `0`), then an
            existing `output` file (unless `overwrite`). If there are none, the
            epoch is the earliest FOV epoch with kete (>=3.3), and the middle
            of the FOV epochs, ``(min + max) / 2``, with kete_ipac (v1.x). See
            Notes for why. Default is `None`.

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
            If provided, save the propagated states to a Parquet file with
            `~skyloc.keteutils.save_simstates`. Default is `None`.

        overwrite : bool, optional
            If `True`, re-do the calculation and overwrite the existing output file
            if it exists. If `False`, the `output` will be loaded if it exists.
            Default is `False`.

        Notes
        -----
        **Default epoch.** The FOV check of kete (>=3.3) first propagates every
        object to the earliest FOV epoch, so starting there saves one N-body
        run. The FOV check of kete_ipac (v1.x) uses a 2-body step for each FOV
        within `dt_limit` days of the state epoch, and the middle of the FOV
        epochs makes the longest such step as short as possible.

        **Output file.** If `output` is provided and the file already exists,
        and `overwrite` is `False`, the function will load the existing file
        instead of redoing the calculation. The loaded states keep the epoch of
        the file. A float or callable `jd0` that differs from it by `jd0_tol`
        days or more raises `ValueError`. Nothing else is checked, so a
        completely meaningless result can be returned if the file is not up to
        date.
        """
        output_exists = False
        if output is not None:
            output = str(output)
            output_exists = Path(output).exists()

        if self.fovc is not None and len(self.fovc) == 0:
            self.jd0 = None
            self.states_propagated_jd0 = []
            return

        has_states = self.states_propagated_jd0 is not None and self.jd0 is not None
        load_from_cache = output_exists and not overwrite
        explicit_jd0 = jd0 is not None
        cached = None
        if jd0 is None:
            if has_states and len(self.states_propagated_jd0) > 0 and jd0_tol > 0:
                jd0 = self.jd0
            elif load_from_cache:
                cached = load_simstates(output)
                jd0 = jd2float(cached.jd)
            elif self.fovc is not None:
                fov_jds = self.fovc.fov_jds
                jd0 = (
                    float(fov_jds.min())
                    if KETE_GE_3_3
                    else 0.5 * float(fov_jds.min() + fov_jds.max())
                )
            else:
                raise ValueError(
                    "jd0=None needs FOVs, existing states, or an existing output "
                    "file to choose the start epoch."
                )
        elif not isinstance(jd0, (float, int)):
            jd0 = jd0(self.fovc.fov_jds)

        # Skip propagation if simstates already at target epoch
        if has_states and abs(self.jd0 - jd0) < jd0_tol and objmask is None:
            logger.info(
                "Skipping propagation: simstates already at JD %.2f (%d states)",
                jd0,
                len(self.states_propagated_jd0),
            )
            return

        if load_from_cache:
            if cached is None:
                cached = load_simstates(output)
            cached_jd = jd2float(cached.jd)
            if explicit_jd0 and cached_jd != jd0 and not abs(cached_jd - jd0) < jd0_tol:
                raise ValueError(
                    f"The output file {output} has states at JD {cached_jd} (TDB), "
                    f"but jd0 is JD {jd0}: they differ by jd0_tol={jd0_tol} days or "
                    "more. Use overwrite=True to propagate again, or use jd0=None or "
                    "a jd0 that matches the file epoch."
                )
            jd0 = cached_jd
            states0 = self._select_orb_states(cached.states)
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
                propagate_n_body(
                    listmask(self.states_from_orb, selected_mask),
                    jd=jd0,
                    include_asteroids=include_asteroids,
                    non_gravs=listmask(self.non_gravs, selected_mask),
                    suppress_errors=suppress_errors,
                )
                if selected_mask.any()
                else []
            )
            logger.info("Propagated %d states to JD %.2f", len(states0), jd0)

        # When drop_major_asteroids=False, the user wants to see raw N-body NaN.
        # When drop_major_asteroids=True, the major asteroids are not in orb,
        # so this is a no-op safety net in case any slip through from cache.
        if include_asteroids and self._drop_major_asteroids:
            states0 = replace_loaded_with_spice(states0, jd0)

        # Save to output file if requested (and not loaded from cache)
        if output is not None and not load_from_cache and states0:
            save_simstates(states0, output, overwrite=True)
            # Reload to ensure consistency
            states0 = load_simstates(output).states
            logger.debug("Saved propagated states to %s", output)

        self.jd0 = jd0
        self.states_propagated_jd0 = states0

    def fov_state_check(
        self,
        dt_limit=None,
        include_asteroids=False,
        use_spice_for_loaded=True,
        include_planets=False,
        spice_targets=None,
    ):
        """Check which objects are in the FOVs after propagation.

        Parameters
        ----------
        dt_limit : float or None, optional
            Time span in days within which kete_ipac (v1.x) replaces N-body with a
            2-body step. `None` means ``3.0`` days with kete_ipac (v1.x). kete (>=3.3)
            is exact N-body and ignores it, with a `UserWarning` if a value
            is given. Default is `None`.

        include_asteroids : bool, optional
            If `True`, pass `include_asteroids=True` to
            `kete.fov.fov_state_check`, enabling perturbation by the major
            asteroids during N-body propagation.
            Default is `False`.

        use_spice_for_loaded : bool, optional
            If `True` and `drop_major_asteroids=True`, use SPICE kernels to
            locate the major asteroids in the FOVs. Has no effect when
            `drop_major_asteroids=False` because those asteroids were already
            propagated N-body and will be found (or not) via the N-body FOV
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
            Combined N-body and SPICE results (all FOVs with any object).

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
            Boolean mask over `self._spice_asteroid_orb` for the major
            asteroids found in any FOV.
        """
        if (
            self.states_propagated_jd0 is not None
            and len(self.states_propagated_jd0) > 0
        ):
            non_gravs = None
            if KETE_GE_3_3:
                # Only the kete (>=3.3) FOV check applies non-gravitational forces.
                if any(model is not None for model in self.non_gravs):
                    model_map = _non_gravs_by_desig(self.non_gravs, self.orb)
                    non_gravs = [
                        model_map[state.desig] for state in self.states_propagated_jd0
                    ]
            simstas = fov_state_check(
                self.states_propagated_jd0,
                self.fovc.fovlist,
                dt_limit=dt_limit,
                include_asteroids=include_asteroids,
                non_gravs=non_gravs,
            )
        else:
            simstas = []

        # Handle the major asteroids that were intentionally dropped before N-body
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

        # Merge N-body and SPICE results
        self._set_fov_check_results(list(simstas) + spice_simstas, spice_simstas)
        logger.info(
            "FOV check: %d objects in %d FOVs",
            len(self.fov_check_objids),
            len(self.fov_check_fov2objs),
        )

    def _set_fov_check_results(self, all_simstas, spice_simstas):
        """Set the ``fov_check_*`` attributes and the masks from FOV results."""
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

    def drop_faint(self, vmag_max, keep_comets=True, gpar_default=0.15):
        """Drop the objects that are fainter than `vmag_max` in every FOV.

        Use this after `fov_state_check`. V of each object in each FOV is
        computed at the epoch and from the observer of that FOV, with the same
        rule as `calc_ephems`: the brightest of the IAU H, G magnitude and the
        comet total and nucleus magnitudes. An object is kept if V <=
        `vmag_max` in at least one FOV, and then it is kept in all its FOVs.
        The ``fov_check_*`` attributes and the masks are updated.

        Parameters
        ----------
        vmag_max : float
            The faintest V magnitude to keep.

        keep_comets : bool, optional
            If `True`, keep all comets, because comet magnitudes can be wrong
            by many magnitudes (e.g., outbursts). A comet is a row with
            ``is_comet`` `True`, or with any of ``M1``, ``M2``, ``K1``, and
            ``K2``. Default is `True`.

        gpar_default : float, optional
            G (the slope parameter in the IAU H, G model) of the objects
            without G. Default is ``0.15``.

        Notes
        -----
        An object without any magnitude parameter (no H and no comet terms) is
        kept, because it is not known to be faint. `calc_ephems` gives it
        ``vmag = 99``.
        """
        if not self.fov_check_simstates:
            return
        ephem_orb = self._ephem_orb()
        orb_indexed = _ephem_orb_indexed(ephem_orb)

        bright = set()
        if keep_comets:
            comet_cols = [c for c in ("M1", "M2", "K1", "K2") if c in ephem_orb]
            is_comet = ephem_orb[comet_cols].notna().any(axis=1)
            if "is_comet" in ephem_orb:
                is_comet |= ephem_orb["is_comet"].eq(True)
            bright.update(ephem_orb.loc[is_comet, "desig"])

        for simsta in self.fov_check_simstates:
            geoms = calc_geometries(
                simsta,
                do_radec=False,
                do_hel_ecl=False,
                do_obs_ecl=False,
                do_galactic=False,
                do_lunar_elong=False,
            )
            desigs = np.array([map_spice_name_to_desig(d) for d in geoms["desig"]])
            vmag = _ephem_vmag(
                orb_indexed,
                desigs,
                geoms["alpha"],
                geoms["r_obs"],
                geoms["r_hel"],
                gpar_default,
            )
            bright.update(desigs[(vmag <= vmag_max) | np.isnan(vmag)])

        spice_ids = {id(simsta) for simsta in self.fov_check_spice_simstates}
        kept, kept_spice = [], []
        for simsta in self.fov_check_simstates:
            states = [
                s for s in simsta.states if map_spice_name_to_desig(s.desig) in bright
            ]
            if not states:
                continue
            new = kete.SimultaneousStates(states, fov=simsta.fov)
            kept.append(new)
            if id(simsta) in spice_ids:
                kept_spice.append(new)

        n_before = len(self.fov_check_objids)
        self._set_fov_check_results(kept, kept_spice)
        logger.info(
            "V <= %g: kept %d of %d objects in the FOVs",
            vmag_max,
            len(self.fov_check_objids),
            n_before,
        )

    def _ephem_orb(self):
        """Orbit table of the N-body objects and the SPICE major asteroids."""
        spice_desigs = set(self._spice_asteroid_orb["desig"])
        return pd.concat(
            [
                self.orb.loc[~self.orb["desig"].isin(spice_desigs)],
                self._spice_asteroid_orb,
            ],
            ignore_index=True,
        )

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
            ephem_orb = self._ephem_orb()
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
                add_obsid=add_obsid,
                drop_obsindex=drop_obsindex,
            )

            self.eph = eph
            self.eph_obsindex = obsindex

        else:
            logger.warning("No valid FOV states for ephemeris calculation.")
            self.eph = None
            self.eph_obsindex = None

    @property
    def eph_obsids(self):
        """Get the observer designations for the ephemerides.

        Useful as `self.eph["obsid"] = self.eph_obsids`
        """
        if "obsid" in self.eph:
            return self.eph["obsid"].to_numpy(copy=True)
        return np.asarray(self.eph_obsindex)[self.eph["obsindex"].to_numpy()]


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

    vmag = _ephem_vmag(
        _ephem_orb_indexed(orb),
        np.asarray(geoms["desig"]),
        geoms["alpha"],
        geoms["r_obs"],
        geoms["r_hel"],
        gpar_default,
    )
    # Fill remaining NaN vmag with a large value (99.0 = invisible)
    vmag[np.isnan(vmag)] = 99.0
    geoms["vmag"] = vmag

    geoms = pd.DataFrame.from_dict(geoms)

    if sort_by is not None:
        geoms = geoms.sort_values(sort_by).reset_index(drop=True)

    return geoms, orb


def _ephem_vmag(orb_indexed, desigs, alpha, r_obs, r_hel, gpar_default):
    """V of each object: the brightest of the IAU H, G and comet magnitudes.

    `orb_indexed` is from `_ephem_orb_indexed`. `alpha` (deg), `r_obs` and
    `r_hel` (au) are aligned with `desigs`. V is NaN if no magnitude can be
    computed.
    """
    # Check for matches. get_indexer() does one vectorized lookup against the
    # prebuilt designation index instead of rebuilding a set per FOV.
    orb_locs = orb_indexed.index.get_indexer(desigs)
    has_orb_mask = orb_locs >= 0

    unmatched = desigs[~has_orb_mask].tolist()
    if unmatched:
        logger.debug(
            "Objects without orbit data (SPICE-only, will have NaN vmag): %s...",
            unmatched[:5],
        )

    # Initialize vmag array with NaN for all objects
    vmag = np.full(len(desigs), np.nan)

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
        alpha_sub = np.asarray(alpha)[orb_indices]
        r_obs_sub = np.asarray(r_obs)[orb_indices]
        r_hel_sub = np.asarray(r_hel)[orb_indices]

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

    return vmag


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
    *,
    add_obsid=False,
    drop_obsindex=False,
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

    add_obsid, drop_obsindex : bool, optional
        Include observer designations and omit the integer observer index,
        respectively, in both the returned and saved ephemerides.
        Both default to `False`.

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
            Boolean leading/trailing flag. ``True`` means that the target is
            west of the Sun in RA as seen from the observer,
            ``wrap180(RA_target - RA_sun) < 0`` (morning sky; the target rises
            before the Sun). This matches the Horizons "/L" flag. ``False``
            matches "/T".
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
            eph["jd_tdb"] = jd2float(_simulstates.jd)
        obsids.append(_simulstates.fov.observer.desig)
        dfs.append(eph)

    dfs = pd.concat(dfs, ignore_index=True)

    if add_jds:
        # Vectorized TDB to UTC conversion (astropy.time.Time handles arrays)
        dfs["jd_utc"] = tdb2utc(dfs["jd_tdb"].values, format="jd").jd

    if sort_by is not None:
        dfs = dfs.sort_values(["obsindex"] + sort_by).reset_index(drop=True)

    if add_obsid:
        dfs["obsid"] = np.asarray(obsids)[dfs["obsindex"].to_numpy()]
    if drop_obsindex:
        dfs.drop(columns=["obsindex"], inplace=True)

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
