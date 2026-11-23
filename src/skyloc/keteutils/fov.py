"""Field-of-view construction and management utilities for kete.

Provides :class:`FOVCollection` for convenient indexing, masking, and
persistence of ``kete.FOV`` objects, plus factory functions for creating
rectangular, conical, and omnidirectional fields of view.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pqfilt
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import ArrayLike

from ._kete_import import KETE_GE_3_3, kete, require_kete
from ._util import jd2float, parse_frame
from .statevec import make_kete_state

__all__ = [
    "FOVCollection",
    "make_fovlist",
    "make_rect_fov",
    "make_cone_fov",
    "make_omni_fov",
]


_VEC_COLS = {
    "obs_pos": ("obs_x", "obs_y", "obs_z"),
    "obs_vel": ("obs_vx", "obs_vy", "obs_vz"),
    "pointing": ("pointing_x", "pointing_y", "pointing_z"),
    **{f"corner{i}": tuple(f"corner{i}_{c}" for c in "xyz") for i in range(4)},
}
_FOV_SCHEMA = pa.schema(
    [
        ("fov_type", pa.string()),
        ("obs_desig", pa.string()),
        ("obs_jd", pa.float64()),
        ("obs_center", pa.int64()),
        *((col, pa.float64()) for col in _VEC_COLS["obs_pos"] + _VEC_COLS["obs_vel"]),
        *((col, pa.float64()) for col in _VEC_COLS["pointing"]),
        ("angle", pa.float64()),
        *((col, pa.float64()) for i in range(4) for col in _VEC_COLS[f"corner{i}"]),
    ]
)


def _fov_to_row(fov) -> dict:
    """Convert one supported kete FOV to a row of `_FOV_SCHEMA`."""
    if isinstance(fov, kete.ConeFOV):
        fov_type = "cone"
    elif isinstance(fov, kete.RectangleFOV):
        fov_type = "rectangle"
    elif isinstance(fov, kete.OmniDirectionalFOV):
        fov_type = "omni"
    else:
        raise TypeError(
            "FOVCollection.save supports ConeFOV, RectangleFOV, and "
            f"OmniDirectionalFOV only, got {type(fov).__name__}."
        )
    obs = fov.observer
    row = dict.fromkeys(_FOV_SCHEMA.names, np.nan)
    row.update(
        fov_type=fov_type,
        obs_desig=str(obs.desig),
        obs_jd=jd2float(obs.jd),
        obs_center=int(obs.center_id),
    )
    vectors = {"obs_pos": obs.pos, "obs_vel": obs.vel}
    if fov_type != "omni":
        vectors["pointing"] = fov.pointing
    if fov_type == "cone":
        row["angle"] = float(fov.angle)
    elif fov_type == "rectangle":
        vectors.update({f"corner{i}": c for i, c in enumerate(fov.corners)})
    for key, vec in vectors.items():
        row.update(zip(_VEC_COLS[key], (float(v) for v in vec.as_ecliptic)))
    return row


def _row_to_fov(row):
    """Build a kete FOV from one row written by `FOVCollection.save`."""

    def vec(key):
        return kete.Vector(
            [getattr(row, col) for col in _VEC_COLS[key]], kete.Frames.Ecliptic
        )

    observer = kete.State(
        row.obs_desig,
        row.obs_jd,
        vec("obs_pos"),
        vec("obs_vel"),
        center_id=int(row.obs_center),
    )
    if row.fov_type == "cone":
        return kete.ConeFOV(vec("pointing"), row.angle, observer)
    if row.fov_type == "rectangle":
        return kete.RectangleFOV.from_corners(
            [vec(f"corner{i}") for i in range(4)], observer
        )
    if row.fov_type == "omni":
        return kete.OmniDirectionalFOV(observer)
    raise ValueError(f"Unknown fov_type {row.fov_type!r}.")


class FOVCollection:
    """A convenience tool for FOVList

    It allows (`fovc = FOVCollection(fovs)`):
        1. Easy indexing like numpy (e.g., `fovc[0]` or `fovc[1:10]`),
        2. Easy masking (e.g., `fovc[mask_arr]`),
        3. Easy access to FOV designations (e.g., `fovc["fov001"]`)
        4. Easy access by multiple designations (e.g., `fovc[["fov001", "fov002"]]`).

    Has useful methods/attributes:
      - `.fov_jds`: An array of JDs for the FOVs (must be in TDB).
      - `.mask_by_desig(desigs)`: Returns a mask for the FOVs based on the
        designations. Very fast because it uses `set` behind the curtains.

          - Use the resulting mask as `fovc[mask]` to get the subset of FOVs in
            ndarray.
          - Use `fovc.fov_desigs[mask]` to get the corresponding designations
            in ndarray.
          - Make a new collection object by `FOVCollection(fovc[mask])`.
    """

    def __init__(self, fovs, fov_desigs=None, sort_fovlist=False):
        """
        Parameters
        ----------
        fovs : `kete.FOV` or iterable of `kete.FOV`
            An iterable of FOV objects, or a `kete.FOVList` object.

        fov_desigs : array-like of str, optional
            A list of designations for the FOVs. If not provided, the
            designations will be taken from the `observer.desig` of each FOV.
            Note that kete never allows non-str `desig` for observer `State`,
            so it is expected the given `fov_desigs` are strings.

        sort_fovlist : bool, optional
            If `True`, the FOVs will be sorted by JD (`kete.fov.FOVList.sort()`).
        """
        require_kete()
        self.fovlist, self.fovarr = make_fovlist(fovs, sort=sort_fovlist)

        if fov_desigs is None:
            self.fov_desigs = []
            self.fov_jds = []
            self._desig_index = {}
            for i, fov in enumerate(self.fovlist):
                desig = fov.observer.desig
                self.fov_desigs.append(desig)
                self._desig_index[desig] = i
                self.fov_jds.append(jd2float(fov.observer.jd))
            self.fov_desigs = np.asarray(self.fov_desigs)
            self.fov_jds = np.asarray(self.fov_jds, dtype=float)
        else:
            try:
                fov_desigs = list(fov_desigs)
            except Exception as e:
                raise ValueError(
                    "fov_desigs must be an iterable of strings, "
                    f"got {type(fov_desigs)}. \n{e}"
                )

            if len(fov_desigs) != len(self.fovlist):
                raise ValueError("Length of fov_desigs must match the length of fovs.")

            self.fov_desigs = np.asarray(fov_desigs)
            self.fov_jds = np.asarray(
                [jd2float(fov.observer.jd) for fov in self.fovarr], dtype=float
            )
            self._desig_index = {str(desig): i for i, desig in enumerate(fov_desigs)}

    def __getitem__(self, item):
        """Get FOV by index, slice, mask, or designation."""
        if isinstance(item, str):
            return self.fovarr[self._desig_index[item]]
        if isinstance(item, list) and item and isinstance(item[0], str):
            mask = self.mask_by_desig(item)
            return self.fovarr[mask]
        # int, slice, or array-like mask — let numpy raise IndexError naturally
        return self.fovarr[item]

    def __getattr__(self, name):
        # e.g., size
        try:
            return getattr(self.fovarr, name)
        except AttributeError:
            raise AttributeError(f"FOVCollection has no attribute {name}")

    def __repr__(self):
        return f"FOVCollection with {len(self.fovlist)} FOVs"

    def __len__(self):
        """Return the number of FOVs in the collection."""
        return len(self.fovlist)

    def fov_jds_by_desig(self, desigs=None):
        """Return an array of JDs for the FOVs (must be in TDB).

        Parameters
        ----------
        desigs : str or iterable of str, optional
            A single designation or an iterable of designations to filter the
            JDs. If provided, it overrides `mask`. If `desigs` is None, return
            all JDs (identical to `self.fov_jds`).
        """
        if desigs is None:
            return self.fov_jds

        return self.fov_jds[self.mask_by_desig(desigs)]

    def mask_by_desig(self, desigs):
        """Return a mask for the FOVs based on the designations.

        Parameters
        ----------
        desigs : str or iterable of str
            A single designation or an iterable of designations to mask the FOVs.

        Returns
        -------
        fovmask : np.ndarray of bool
            A boolean mask indicating which FOVs have the given designations.

        Notes
        -----
        It will be faster than simple `FOVCollection.fov_desigs.isin(desigs)`
        or `[FOVCollection[desig] for desig in desigs]` because it uses
        `set` behind the curtains. For example, this method is about 10x faster
        than these alternatives for ~1000 FOV elements.
        """
        if isinstance(desigs, str):
            desigs = [desigs]

        # Below uses set behind the curtains: ~10x faster than np.isin for
        # ~1000 elements
        _set = set(desigs)
        fovmask = np.fromiter(
            (k in _set for k in self.fov_desigs), dtype=bool, count=len(self.fov_desigs)
        )

        return fovmask

    def save(self, filename, overwrite=False, compression="zstd"):
        """Save the FOVCollection to a Parquet file.

        Parameters
        ----------
        filename : str or Path
            Path of the Parquet file.

        overwrite : bool, optional
            If True, overwrite the existing file. If False (default),
            raises FileExistsError if the file already exists.

        compression : str, optional
            The compression to use for saving the parquet file (see
            `pyarrow.parquet.write_table` for details). Default is ``"zstd"``.

        Raises
        ------
        TypeError
            If a FOV is not a `kete.ConeFOV`, `kete.RectangleFOV`, or
            `kete.OmniDirectionalFOV`.

        Notes
        -----
        The file has one row per FOV and does not depend on the kete version.
        All vectors are in the ecliptic frame, one float64 column per
        component:

        - ``desig`` (str): `fov_desigs`.
        - ``fov_type`` (str): ``"cone"``, ``"rectangle"``, or ``"omni"``.
        - ``obs_desig`` (str), ``obs_jd`` (TDB JD), ``obs_center`` (int64,
          NAIF ID of the observer state center).
        - ``obs_x``, ``obs_y``, ``obs_z`` (au) and ``obs_vx``, ``obs_vy``,
          ``obs_vz`` (au/day): observer state.
        - ``pointing_x``, ``pointing_y``, ``pointing_z``: FOV center
          direction. NaN for ``"omni"``.
        - ``angle`` (deg): cone radius. NaN unless ``"cone"``.
        - ``corner{0-3}_{x,y,z}``: rectangle corner directions. NaN unless
          ``"rectangle"``.

        The file metadata ``skyloc.fov.frame`` is ``ecliptic``.
        """
        filepath = Path(filename)
        if filepath.exists() and not overwrite:
            raise FileExistsError(
                f"File '{filename}' already exists. Use overwrite=True to replace."
            )
        rows = [_fov_to_row(fov) for fov in self.fovarr]
        table = pa.Table.from_pylist(rows, schema=_FOV_SCHEMA).append_column(
            "desig", pa.array([str(d) for d in self.fov_desigs], type=pa.string())
        )
        table = table.select(["desig", *_FOV_SCHEMA.names]).replace_schema_metadata(
            {b"skyloc.fov.frame": b"ecliptic"}
        )
        pq.write_table(
            table,
            filepath,
            use_dictionary=["desig", "fov_type", "obs_desig"],
            compression=compression,
        )

    @classmethod
    def load(cls, filename, filters=None):
        """Load a FOVCollection saved by `FOVCollection.save`.

        Parameters
        ----------
        filename : str or Path
            Path of the Parquet file.

        filters : str, list, or None, optional
            Row filter passed to ``pqfilt.read``, e.g.,
            ``"obs_jd > 2461200.5"`` or ``"desig in fov001,fov002"``.
            Default is `None` (all rows).

        Returns
        -------
        FOVCollection
            A new FOVCollection with the saved FOVs and `fov_desigs`.

        Raises
        ------
        ValueError
            If a Parquet file does not have the columns and the frame metadata
            that `FOVCollection.save` writes.

        Notes
        -----
        With kete_ipac (v1.x), a file written by ``kete.fov.FOVList.save`` (not
        Parquet) is also read, and `filters` must be `None` for it.
        """
        require_kete()
        with open(filename, "rb") as stream:
            is_parquet = stream.read(4) == b"PAR1"
        if not is_parquet:
            if KETE_GE_3_3 or filters is not None:
                raise ValueError(
                    f"'{filename}' is not a Parquet file written by FOVCollection.save."
                )
            return cls(kete.fov.FOVList.load(str(filename)))
        schema = pq.read_schema(filename)
        missing = {"desig", *_FOV_SCHEMA.names} - set(schema.names)
        if missing:
            raise ValueError(
                f"'{filename}' is not a file written by FOVCollection.save: "
                f"missing columns {sorted(missing)}."
            )
        if (schema.metadata or {}).get(b"skyloc.fov.frame") != b"ecliptic":
            raise ValueError(
                f"'{filename}' has no 'skyloc.fov.frame' = 'ecliptic' metadata, "
                "so the frame of its vectors is unknown."
            )
        df = pqfilt.read(filename, filters=filters)
        fovs = [_row_to_fov(row) for row in df.itertuples(index=False)]
        return cls(fovs, fov_desigs=df["desig"].to_numpy())


def make_fovlist(fovs, sort=False):
    """Convenience function to create a `kete.FOVList` object from an iterable of
    `kete.FOV` objects.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    fovs : iterable of `kete.FOV`
        An iterable of FOV objects.

    sort : bool, optional
        If `True`, the FOVList will be sorted by JD (`kete.fov.FOVList.sort()`).
        Default is `False`.

    Returns
    -------
    FOVList : `kete.FOVList`
        A FOVList object containing the FOVs.

    fovs : np.ndarray of `kete.FOV`
        A list of FOV objects, `np.asarray(FOVList)` for convenience (e.g.,
        indexing, masking and slicing)

    Notes
    -----
    Preferred way: use `FOVCollection`.
    """
    require_kete()
    single_fov = isinstance(
        fovs, (kete.RectangleFOV, kete.ConeFOV, kete.OmniDirectionalFOV)
    ) or (
        hasattr(fovs, "observer")
        and not isinstance(fovs, (list, tuple, np.ndarray, set))
    )
    if KETE_GE_3_3:
        fovlist = [fovs] if single_fov else list(fovs)
        if sort:
            fovlist.sort(key=lambda f: jd2float(f.observer.jd))
        return fovlist, np.asarray(fovlist)

    if isinstance(fovs, kete.fov.FOVList):
        fovlist = fovs
    elif single_fov:
        fovlist = kete.fov.FOVList((fovs,))
    else:
        fovlist = kete.fov.FOVList(tuple(fovs))
    if sort:
        fovlist.sort()
    return fovlist, np.asarray(fovlist)


def _fov_observer(
    state_desig: str,
    jd_tdb: float | kete.Time,
    pos_au: ArrayLike | kete.Vector | None,
    vel_aupd: ArrayLike | kete.Vector | None,
    pos_frame: str | kete.Frames | None,
    vel_frame: str | kete.Frames | None,
    center_id: int,
    fov_to_sun: bool,
) -> kete.State:
    """Create an observer with shared frame defaults and optional Sun centering."""
    if pos_au is None:
        pos_au = (0.0, 0.0, 0.0)
    if vel_aupd is None:
        vel_aupd = (0.0, 0.0, 0.0)
    obssta = make_kete_state(
        state_desig=state_desig,
        jd_tdb=jd_tdb,
        pos_au=pos_au,
        vel_aupd=vel_aupd,
        pos_frame=parse_frame(pos_frame),
        vel_frame=parse_frame(vel_frame),
        center_id=center_id,
    )
    if fov_to_sun:
        obssta = obssta.change_center(10)
    return obssta


def make_rect_fov(
    state_desig,
    jd_tdb,
    center_ra_deg,
    center_dec_deg,
    rotation_deg,
    *,
    lon_width_deg=0.1,
    lat_width_deg=0.1,
    pos_au=None,
    vel_aupd=None,
    pos_frame=None,
    vel_frame=None,
    center_id=399,
    fov_to_sun=True,
):
    """Create a rectangular field of view and its observer state.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    state_desig : str
        Name of the observer state.

    jd_tdb : float or `kete.Time`
        The time of the state in TDB jd time, see `kete.Time`.

    center_ra_deg, center_dec_deg : float
        Required field center in equatorial J2000 RA/Dec, in degrees.

    rotation_deg : float
        Required rotation of the field of view in degrees.

    lon_width_deg, lat_width_deg : float, optional
        The width of the FOV in degrees, by default 0.1 degrees in both
        longitude and latitude.

    pos_au, vel_aupd : array_like, `kete.Vector`, or None, optional
        Observer position in au and velocity in au/day, relative to `center_id`.
        Each omitted or `None` vector defaults to ``(0, 0, 0)`` before any
        Sun-centered conversion. With `center_id=399`, this places the observer
        at Earth's center. Supplied `kete.Vector` inputs keep their own frames.

    pos_frame, vel_frame : `kete.Frames`, str, optional
        The frame of the position and velocity, by default
        `kete.Frames.Ecliptic`.

    center_id : int, optional
        Origin of the observer position and velocity. Default `399` is Earth's
        center; the Earth-Moon barycenter is `3`.

    fov_to_sun : bool, optional
        Convert the observer state to Sun-centered coordinates. Default `True`;
        changing the center requires suitable SPICE coverage.

    Returns
    -------
    obssta : `kete.State`
        The state of the observer.

    fov : `kete.RectangleFOV`
        The field of view.
    """
    require_kete()
    obssta = _fov_observer(
        state_desig=state_desig,
        jd_tdb=jd_tdb,
        pos_au=pos_au,
        vel_aupd=vel_aupd,
        pos_frame=pos_frame,
        vel_frame=vel_frame,
        center_id=center_id,
        fov_to_sun=fov_to_sun,
    )

    fov = kete.RectangleFOV(
        pointing=kete.Vector.from_ra_dec(ra=center_ra_deg, dec=center_dec_deg),
        rotation=rotation_deg,
        observer=obssta,
        lon_width=lon_width_deg,
        lat_width=lat_width_deg,
    )
    return obssta, fov


def make_cone_fov(
    state_desig,
    jd_tdb,
    center_ra_deg,
    center_dec_deg,
    *,
    radius_deg=0.1,
    pos_au=None,
    vel_aupd=None,
    pos_frame=None,
    vel_frame=None,
    center_id=399,
    fov_to_sun=True,
):
    """Create a conical field of view and its observer state.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    state_desig : str
        Name of the observer state.

    jd_tdb : float or `kete.Time`
        The time of the state in TDB jd time, see `kete.Time`.

    center_ra_deg, center_dec_deg : float
        Required field center in equatorial J2000 RA/Dec, in degrees.

    radius_deg : float, optional
        The radius of the FOV in degrees, by default 0.1 degrees.

    pos_au, vel_aupd : array_like, `kete.Vector`, or None, optional
        Observer position in au and velocity in au/day, relative to `center_id`.
        Each omitted or `None` vector defaults to ``(0, 0, 0)`` before any
        Sun-centered conversion. With `center_id=399`, this places the observer
        at Earth's center. Supplied `kete.Vector` inputs keep their own frames.

    pos_frame, vel_frame : `kete.Frames`, str, optional
        The frame of the position and velocity, by default
        `kete.Frames.Ecliptic`.

    center_id : int, optional
        Origin of the observer position and velocity. Default `399` is Earth's
        center; the Earth-Moon barycenter is `3`.

    fov_to_sun : bool, optional
        Convert the observer state to Sun-centered coordinates. Default `True`;
        changing the center requires suitable SPICE coverage.

    Returns
    -------
    obssta : `kete.State`
        The state of the observer.

    fov : `kete.ConeFOV`
        The field of view.
    """
    require_kete()
    obssta = _fov_observer(
        state_desig=state_desig,
        jd_tdb=jd_tdb,
        pos_au=pos_au,
        vel_aupd=vel_aupd,
        pos_frame=pos_frame,
        vel_frame=vel_frame,
        center_id=center_id,
        fov_to_sun=fov_to_sun,
    )

    fov = kete.ConeFOV(
        pointing=kete.Vector.from_ra_dec(ra=center_ra_deg, dec=center_dec_deg),
        angle=radius_deg,
        observer=obssta,
    )

    return obssta, fov


def make_omni_fov(
    state_desig,
    jd_tdb,
    pos_au=None,
    vel_aupd=None,
    pos_frame=None,
    vel_frame=None,
    center_id=399,
    fov_to_sun=True,
):
    """Create an all-sky field of view and its observer state.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    state_desig : str
        Name of the observer state.

    jd_tdb : float or `kete.Time`
        The time of the state in TDB jd time, see `kete.Time`.

    pos_au, vel_aupd : array_like, `kete.Vector`, or None, optional
        Observer position in au and velocity in au/day, relative to `center_id`.
        Each omitted or `None` vector defaults to ``(0, 0, 0)`` before any
        Sun-centered conversion. With `center_id=399`, this places the observer
        at Earth's center. Supplied `kete.Vector` inputs keep their own frames.

    pos_frame, vel_frame : `kete.Frames`, str, optional
        The frame of the position and velocity, by default
        `kete.Frames.Ecliptic`.

    center_id : int, optional
        Origin of the observer position and velocity. Default `399` is Earth's
        center; the Earth-Moon barycenter is `3`.

    fov_to_sun : bool, optional
        Convert the observer state to Sun-centered coordinates. Default `True`;
        changing the center requires suitable SPICE coverage.

    Returns
    -------
    obssta : `kete.State`
        The state of the observer.

    fov : `kete.OmniDirectionalFOV`
        The field of view.
    """
    require_kete()
    obssta = _fov_observer(
        state_desig=state_desig,
        jd_tdb=jd_tdb,
        pos_au=pos_au,
        vel_aupd=vel_aupd,
        pos_frame=pos_frame,
        vel_frame=vel_frame,
        center_id=center_id,
        fov_to_sun=fov_to_sun,
    )

    fov = kete.OmniDirectionalFOV(observer=obssta)

    return obssta, fov
