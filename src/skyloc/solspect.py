"""Load and interpolate solar spectra, or refresh their derived flux columns."""

from __future__ import annotations

import logging
from copy import deepcopy
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np
import pyarrow.parquet as pq
from astropy import units as u
from astropy.table import QTable
from numpy.typing import ArrayLike

logger = logging.getLogger(__name__)

__all__ = [
    "get_solspect",
    "solspect_addcols",
]

_FLAM_UNIT = u.W / u.m**2 / u.um
_COLUMN_UNITS = {"wl": u.um, "flam": _FLAM_UNIT, "dflam": _FLAM_UNIT, "bandwidth": u.um}
_SOURCE_NAMES = {"uncertainty": "dflam"}
_SOURCES = {
    "astm": "astm_e490.parquet",
    "tsis": "tsis1_hsrs_p1nm.parquet",
    "tsis_full": "tsis1_hsrs_binned_fs.parquet",
}


def _physical_values(value: ArrayLike, unit: u.UnitBase, name: str) -> np.ndarray:
    """Convert real, unmasked physical values without discarding information."""
    if np.any(getattr(value, "mask", False)):
        raise ValueError(f"{name} must not contain masked values.")
    quantity = u.Quantity(value, unit)
    if np.iscomplexobj(quantity):
        raise ValueError(f"{name} must contain real values.")
    return np.asarray(quantity.to_value(unit), dtype=np.float64)


def _spectrum_values(
    table: QTable, columns: Sequence[str] = ("wl", "flam")
) -> tuple[np.ndarray, ...]:
    """Read physical columns in canonical units and reject invalid samples."""
    values = []
    for name in columns:
        if name not in table.colnames:
            raise ValueError(f"Spectrum requires a {name!r} column.")
        column = table[name]
        if getattr(column, "unit", None) is None:
            raise ValueError(f"Spectrum column {name!r} requires physical units.")
        array = _physical_values(
            column, _COLUMN_UNITS[name], f"Spectrum column {name!r}"
        )
        if array.ndim != 1 or not np.all(np.isfinite(array)):
            raise ValueError(
                f"Spectrum column {name!r} must be finite and one-dimensional."
            )
        if name in ("dflam", "bandwidth") and np.any(array < 0):
            raise ValueError(f"Spectrum column {name!r} must be nonnegative.")
        elif name == "bandwidth" and np.any(array == 0):
            raise ValueError("Spectrum bandwidth must be positive.")
        values.append(array)

    wl, flam = values[:2]
    if np.any(wl <= 0):
        raise ValueError("Spectrum wavelengths must be positive.")
    if np.any(flam < 0):
        raise ValueError("Spectrum flux must be nonnegative.")
    return tuple(values)


def solspect_addcols(
    table: QTable, *, add_fnu: bool = True, add_abmag: bool = True
) -> None:
    """Add or refresh selected derived columns in place from `wl` and `flam`.

    Parameters
    ----------
    table : `~astropy.table.QTable`
        Table with `wl` in length units and `flam` in spectral irradiance
        per unit wavelength. Existing physical columns and metadata are kept.
        Call this after editing `wl` or `flam` to refresh derived columns.
    add_fnu : bool, optional
        If `True`, add or replace ``"fnu"`` column in MJy. If `False`, leave
        any existing ``"fnu"`` column unchanged.
    add_abmag : bool, optional
        If `True`, add or replace ``"ABmag"`` column in magnitudes,
        independently of `add_fnu`. If `False`, leave any existing ``"ABmag"``
        column unchanged.

    Raises
    ------
    ValueError
        Physical columns are missing, masked, nonfinite, or have invalid
        units or values. Wavelength must be positive; flux may be zero.

    Notes
    -----
    Both flags default to `True`. Setting both to `False` does nothing.
    Requested columns are computed from the physical columns before the
    table changes; existing ``"fnu"`` is never used to compute ``"ABmag"``.
    ``"ABmag"`` uses the existing 3631 Jy zero point and is infinite at zero
    flux.
    """
    if not (add_fnu or add_abmag):
        return
    wl, flam = _spectrum_values(table)
    fnu = (flam * _FLAM_UNIT).to(u.MJy, equivalencies=u.spectral_density(wl * u.um))
    if add_fnu:
        table["fnu"] = fnu
    if add_abmag:
        with np.errstate(divide="ignore"):
            abmag = -2.5 * np.log10(fnu.to_value(u.Jy) / 3631.0) * u.mag
        table["ABmag"] = abmag


def _propagate_dflam(
    wl: np.ndarray,
    dflam: np.ndarray,
    wl_knots: np.ndarray,
    correlation: np.ndarray,
) -> np.ndarray:
    """Propagate marginal errors through linear interpolation with neighbor covariance."""
    if correlation.ndim != 0 and correlation.shape != (wl.size - 1,):
        raise ValueError(
            "dflam_rho must be a scalar or have one value per source interval."
        )
    if wl.size == 1:
        return np.full(wl_knots.shape, dflam[0])

    left = np.clip(np.searchsorted(wl, wl_knots, side="right") - 1, 0, wl.size - 2)
    right = left + 1
    weight = (wl_knots - wl[left]) / (wl[right] - wl[left])
    lower = (1 - weight) * dflam[left]
    upper = weight * dflam[right]
    if correlation.ndim != 0:
        correlation = correlation[left]
    # Equivalent to a² + b² + 2ρab, without squaring large/small uncertainties
    # or subtracting nearly equal variances at strong anticorrelation.
    propagated = np.hypot(
        lower + correlation * upper,
        np.sqrt((1 - correlation) * (1 + correlation)) * upper,
    )
    np.copyto(propagated, dflam[left], where=wl_knots == wl[left])
    np.copyto(propagated, dflam[right], where=wl_knots == wl[right])
    return propagated


def get_solspect(
    wl_knots: Optional[ArrayLike] = None,
    *,
    source: Optional[str] = None,
    table: Optional[QTable] = None,
    cols2drop: Union[str, Sequence[str]] = (),
    dflam_rho: ArrayLike = 1.0,
    add_fnu: bool = True,
    add_abmag: bool = True,
) -> QTable:
    """Load all source columns, optionally interpolate, and add derived flux columns.

    Parameters
    ----------
    wl_knots : array-like or `~astropy.units.Quantity`, optional
        Output wavelengths; plain values are in µm. `None` retains native
        rows. Otherwise, linearly interpolate `flam`, propagate `dflam`, and
        drop `bandwidth` with an INFO log. Order and duplicates are kept;
        an empty sequence returns an empty table. Extrapolation is rejected.
    source : {"tsis_full", "tsis", "astm"}, optional
        Bundled reference. Defaults to ``"tsis_full"`` when `table` is
        omitted. Supply either `source` or `table`, not both.
    table : `~astropy.table.QTable`, optional
        Custom source. Requires finite, unmasked `wl` and `flam` with
        physical units, positive wavelengths, and nonnegative flux.
        Interpolation requires a nonempty, strictly increasing grid.
        Retained `dflam` must be nonnegative and `bandwidth` positive,
        both finite, unmasked, and in compatible units. Other columns are
        copied on native grids; drop them before interpolation.
    cols2drop : str or sequence of str, optional
        Column names to omit; defaults to none. Use
        ``cols2drop=("dflam", "bandwidth")`` to omit source uncertainties
        and widths. Known columns absent from a source are ignored;
        unknown names raise `ValueError`. Required `wl` and `flam` cannot
        be dropped. Dropping `fnu` or `ABmag` overrides its add flag.
    dflam_rho : float or array-like, optional
        Neighboring error correlation in [-1, 1], finite and dimensionless.
        Defaults to 1.0 (fully correlated, giving an upper bound). A scalar
        applies everywhere; an array needs one value per source interval.
        Nondefault values require interpolation with a retained `dflam`.
    add_fnu : bool, optional
        Add or recompute `fnu` [MJy] from output `wl` and `flam`.
        Defaults to `True`; `False` omits the column.
    add_abmag : bool, optional
        Add or recompute `ABmag` [mag] independently of `add_fnu`.
        Defaults to `True`; `False` omits the column.

    Returns
    -------
    result : `~astropy.table.QTable`
        Owned columns with deep-copied table metadata. `wl` and `bandwidth`
        use µm; `flam` and `dflam` use W m^-2 um^-1. Other native columns
        keep their units. Source tables remain unchanged. With `wl_knots`,
        the metadata ``bin_width_nm``, ``sampling_interval_nm``, and
        ``spectral_resolution_nm`` get the prefix ``source_``.

    Raises
    ------
    ValueError
        Inputs, column selection, units, or correlations are invalid;
        extrapolation or interpolation of unsupported columns is requested.

    Notes
    -----
    Interpolation samples flux density; it does not conserve integrated
    flux when rebinning. Output covariance, wavelength errors, and
    interpolation model error are not included. `dflam_propagation` metadata
    identifies the correlation mode. Derived columns use the output flux;
    zero flux gives infinite `ABmag`.

    See the [bundled solar spectra README](https://github.com/ysBach/skyloc/blob/main/src/skyloc/data/README.md)
    for dataset selection, coverage, uncertainty definitions, and provenance.
    """
    if table is not None and source is not None:
        raise ValueError("Supply either source or table, not both.")
    if isinstance(cols2drop, str):
        cols2drop = (cols2drop,)
    else:
        cols2drop = tuple(cols2drop)
    if any(not isinstance(name, str) for name in cols2drop):
        raise ValueError("cols2drop must contain column names.")
    if "wl" in cols2drop or "flam" in cols2drop:
        raise ValueError("cols2drop cannot omit required wl or flam columns.")

    if table is None:
        source = "tsis_full" if source is None else source
        try:
            filename = _SOURCES[source]
        except KeyError:
            raise ValueError(f"source must be one of {tuple(_SOURCES)}.") from None
        path = Path(__file__).parent / "data" / filename
        available = {
            _SOURCE_NAMES.get(name, name): name for name in pq.read_schema(path).names
        }
    else:
        available = {name: name for name in table.colnames}

    unknown = set(cols2drop) - (set(available) | set(_COLUMN_UNITS) | {"fnu", "ABmag"})
    if unknown:
        raise ValueError(f"Unknown cols2drop: {sorted(unknown)}.")
    retained = [
        name
        for name in available
        if name not in cols2drop and name not in ("fnu", "ABmag")
    ]
    drop_bandwidth = wl_knots is not None and "bandwidth" in retained
    if drop_bandwidth:
        retained.remove("bandwidth")
    physical_columns = ["wl", "flam"] + [
        name
        for name in retained
        if name in _COLUMN_UNITS and name not in ("wl", "flam")
    ]
    other_columns = [name for name in retained if name not in _COLUMN_UNITS]
    if wl_knots is not None and other_columns:
        raise ValueError(
            f"Cannot interpolate columns {other_columns}; omit them with cols2drop."
        )
    correlation = _physical_values(dflam_rho, u.dimensionless_unscaled, "dflam_rho")
    if not np.all(np.isfinite(correlation)) or np.any(np.abs(correlation) > 1):
        raise ValueError("dflam_rho must contain finite correlations between -1 and 1.")
    if (wl_knots is None or "dflam" not in retained) and (
        correlation.ndim != 0 or correlation != 1
    ):
        raise ValueError("Nondefault dflam_rho requires interpolating a dflam column.")

    if table is None:
        table = QTable.read(
            path,
            format="parquet",
            include_names=[available[name] for name in retained],
        )
        for name in retained:
            if available[name] != name:
                table.rename_column(available[name], name)

    wl, *source_values = _spectrum_values(table, physical_columns)
    if wl_knots is None:
        output_wl, output_values = wl, source_values
    else:
        if wl.size == 0 or np.any(np.diff(wl) <= 0):
            raise ValueError(
                "Source wavelengths must be nonempty and strictly increasing."
            )
        output_wl = _physical_values(wl_knots, u.um, "wl_knots")
        if output_wl.ndim != 1 or not np.all(np.isfinite(output_wl)):
            raise ValueError("wl_knots must be a finite one-dimensional array.")
        if np.any(output_wl < wl[0]) or np.any(output_wl > wl[-1]):
            raise ValueError("wl_knots must lie within source coverage.")
        output_values = [
            _propagate_dflam(wl, values, output_wl, correlation)
            if name == "dflam"
            else np.interp(output_wl, wl, values)
            for name, values in zip(physical_columns[1:], source_values)
        ]

    result = QTable(
        [output_wl, *output_values],
        names=physical_columns,
        units=[_COLUMN_UNITS[name] for name in physical_columns],
        meta=deepcopy(table.meta),
        copy=True,
    )
    for name in other_columns:
        result[name] = table[name].copy()
    if wl_knots is not None and "dflam" in retained:
        result.meta["dflam_propagation"] = (
            "upper_bound" if np.all(correlation == 1) else "neighbor_correlation"
        )
    if wl_knots is not None:
        # These describe the source grid, not the interpolated output.
        for key in ("bin_width_nm", "sampling_interval_nm", "spectral_resolution_nm"):
            if key in result.meta:
                result.meta[f"source_{key}"] = result.meta.pop(key)
    solspect_addcols(
        result,
        add_fnu=add_fnu and "fnu" not in cols2drop,
        add_abmag=add_abmag and "ABmag" not in cols2drop,
    )
    if drop_bandwidth:
        logger.info(
            "Dropped bandwidth from the interpolated solar spectrum; source "
            "Gaussian FWHM does not describe the interpolated spectral response."
        )
    return result
