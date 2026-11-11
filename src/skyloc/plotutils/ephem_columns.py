"""Discover numeric ephemeris columns and build extra plot axes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

_EXCLUDED = {"datetime_jd", "jd_utc", "jd_tdb", "targetname", "target_id", "id"}
_KNOWN_UNITS = {
    "ra": "deg",
    "RA": "deg",
    "dec": "deg",
    "DEC": "deg",
    "alpha": "deg",
    "alpha_true": "deg",
    "horizons_alpha": "deg",
    "elong": "deg",
    "lunar_elong": "deg",
    "hel_ecl_lon": "deg",
    "hel_ecl_lat": "deg",
    "obs_ecl_lon": "deg",
    "obs_ecl_lat": "deg",
    "glx_lon": "deg",
    "glx_lat": "deg",
    "subsol_lat": "deg",
    "subobs_lat": "deg",
    "subsol_lon": "deg",
    "subobs_lon": "deg",
    "r_hel": "au",
    "r_obs": "au",
    "vmag": "mag",
    "Tmag": "mag",
    "Nmag": "mag",
    "racosdec_rate": "arcsec/min",
    "dec_rate": "arcsec/min",
    "sky_motion": "arcsec/min",
    "RA_rate": "arcsec/h",
    "DEC_rate": "arcsec/h",
    "sky_motion_pa": "deg",
    "sun_target_pa": "deg",
    "Sky_mot_PA": "deg",
    "RA_app": "deg",
    "DEC_app": "deg",
    "EclLon": "deg",
    "EclLat": "deg",
    "ObsEclLon": "deg",
    "ObsEclLat": "deg",
    "GlxLon": "deg",
    "GlxLat": "deg",
    "horizons_RA_rate": "arcsec/h",
    "horizons_DEC_rate": "arcsec/h",
    "V": "mag",
}
_KNOWN_TITLES = {
    "ra": "Right ascension",
    "RA": "Astrometric right ascension",
    "RA_app": "Apparent right ascension",
    "dec": "Declination",
    "DEC": "Astrometric declination",
    "DEC_app": "Apparent declination",
    "hel_ecl_lon": "Heliocentric ecliptic longitude",
    "EclLon": "Heliocentric ecliptic longitude",
    "hel_ecl_lat": "Heliocentric ecliptic latitude",
    "EclLat": "Heliocentric ecliptic latitude",
    "obs_ecl_lon": "Observer ecliptic longitude",
    "ObsEclLon": "Observer ecliptic longitude",
    "obs_ecl_lat": "Observer ecliptic latitude",
    "ObsEclLat": "Observer ecliptic latitude",
    "glx_lon": "Galactic longitude",
    "GlxLon": "Galactic longitude",
    "glx_lat": "Galactic latitude",
    "GlxLat": "Galactic latitude",
    "gal_lat": "Galactic latitude",
    "vmag": "Visual magnitude",
    "V": "Visual magnitude",
    "Tmag": "Total magnitude",
    "Nmag": "Nuclear magnitude",
    "r_hel": "Heliocentric distance",
    "r_obs": "Observer distance",
    "r": "Heliocentric distance",
    "delta": "Observer distance",
    "racosdec_rate": "RA cos(dec) rate",
    "dec_rate": "Declination rate",
    "RA_rate": "Raw Horizons RA rate",
    "DEC_rate": "Raw Horizons declination rate",
    "horizons_RA_rate": "Raw Horizons RA rate",
    "horizons_DEC_rate": "Raw Horizons declination rate",
    "sky_motion": "Sky motion rate",
    "alpha": "Phase angle",
    "horizons_alpha": "Raw Horizons alpha",
    "elong": "Solar elongation",
    "lunar_elong": "Lunar elongation",
    "sun_target_pa": "Sun target position angle",
    "sky_motion_pa": "Sky motion position angle",
}
_GROUPS = (
    (
        "right_ascension",
        "Right ascension",
        ("ra",),
        False,
    ),
    (
        "astrometric_ra",
        "Astrometric right ascension",
        ("RA",),
        False,
    ),
    (
        "apparent_ra",
        "Apparent right ascension",
        ("RA_app",),
        False,
    ),
    (
        "declination",
        "Declination",
        ("dec",),
        False,
    ),
    (
        "astrometric_dec",
        "Astrometric declination",
        ("DEC",),
        False,
    ),
    (
        "apparent_dec",
        "Apparent declination",
        ("DEC_app",),
        False,
    ),
    (
        "hel_ecl_lon",
        "Heliocentric ecliptic longitude",
        ("hel_ecl_lon", "EclLon"),
        False,
    ),
    (
        "hel_ecl_lat",
        "Heliocentric ecliptic latitude",
        ("hel_ecl_lat", "EclLat"),
        False,
    ),
    (
        "obs_ecl_lon",
        "Observer ecliptic longitude",
        ("obs_ecl_lon", "ObsEclLon"),
        False,
    ),
    (
        "obs_ecl_lat",
        "Observer ecliptic latitude",
        ("obs_ecl_lat", "ObsEclLat"),
        False,
    ),
    ("gal_lon", "Galactic longitude", ("glx_lon", "GlxLon"), False),
    ("gal_lat", "Galactic latitude", ("glx_lat", "GlxLat", "gal_lat"), False),
    ("visual_magnitude", "Visual magnitude", ("vmag", "V"), True),
    ("total_magnitude", "Total magnitude", ("Tmag",), True),
    ("nuclear_magnitude", "Nuclear magnitude", ("Nmag",), True),
)


def numeric_column_values(dataframe: Any, column: Any) -> np.ndarray | None:
    """Return a real numeric column as floats, preserving missing values as NaN."""
    try:
        values = dataframe[column]
    except (KeyError, IndexError, TypeError):
        return None

    dtype = getattr(values, "dtype", None)
    if dtype is None:
        try:
            source_kind = np.asarray(values).dtype.kind
        except (TypeError, ValueError):
            return None
        if source_kind not in "iuIf":
            return None
    if dtype is not None:
        kind = getattr(dtype, "kind", None)
        if kind in "bcOSUVc":
            return None
        if kind not in "iuIf":
            # Pandas nullable numeric extension dtypes expose a numeric dtype
            # through pandas.api.types even though their kind may be 'i'/'u'.
            try:
                import pandas as pd

                if not pd.api.types.is_numeric_dtype(
                    dtype
                ) or pd.api.types.is_bool_dtype(dtype):
                    return None
            except ImportError:
                return None

    try:
        if np.ma.isMaskedArray(values):
            arr = np.asarray(
                np.ma.asarray(values, dtype=float).filled(np.nan), dtype=float
            )
        elif hasattr(values, "to_numpy"):
            arr = values.to_numpy(dtype=float, na_value=np.nan)
        elif hasattr(values, "filled"):
            arr = np.asarray(values.filled(np.nan), dtype=float)
        else:
            arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        return None
    if np.iscomplexobj(arr):
        return None
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 1:
        return None
    return arr


def _columns(dataframe: Any) -> list:
    """Return names from supported table-like column containers."""
    if hasattr(dataframe, "columns"):
        return list(dataframe.columns)
    if hasattr(dataframe, "colnames"):
        return list(dataframe.colnames)
    if isinstance(dataframe, Mapping):
        return list(dataframe)
    return []


def _unit_for(dataframe: Any, column: Any) -> str | None:
    """Return an explicit or registered unit for a known column."""
    if hasattr(dataframe, "colnames"):
        unit = getattr(dataframe[column], "unit", None)
        if unit is not None:
            value = str(unit)
            return None if value.strip() in {"", "---", "--"} else value
    attrs = getattr(dataframe, "attrs", {})
    units = attrs.get("ephem_column_units", {}) if isinstance(attrs, Mapping) else {}
    if column in units and units[column] is not None:
        value = str(units[column])
        return None if value.strip() in {"", "---", "--"} else value
    return _KNOWN_UNITS.get(column)


def _is_storage_or_metadata(column: Any) -> bool:
    """Identify excluded time, identifier, and encoded storage columns."""
    name = str(column)
    return name in _EXCLUDED or "_hpidx_" in name or "*" in name


def build_extra_axis_configs(
    dataframe: Any, configured_columns: Sequence[Any] = ()
) -> dict:
    """Build hidden axes for numeric columns not already covered by a plot."""
    configured = set(configured_columns)
    available = {
        col: values
        for col in _columns(dataframe)
        if not _is_storage_or_metadata(col)
        and col not in configured
        and (values := numeric_column_values(dataframe, col)) is not None
        and np.isfinite(values).any()
    }
    configs = {}
    grouped = set()
    for key, label, names, invert in _GROUPS:
        cols = tuple(
            name
            for name in names
            if name in available and _compatible(dataframe, names, name)
        )
        if not cols:
            continue
        units = {_unit_for(dataframe, col) for col in cols}
        if len(units) > 1:
            continue
        unit = next(iter(units))
        title = f"{label} [{unit}]" if unit else label
        config = dict(
            cols=cols,
            side="right",
            title=title,
            names=cols,
            initially_hidden=True,
            _auto_extra=True,
        )
        if unit:
            config["unit"] = unit
        if invert:
            config["invert"] = True
        configs[f"extra_{key}"] = config
        grouped.update(cols)

    for col in available:
        if col in grouped:
            continue
        unit = _unit_for(dataframe, col)
        label = _KNOWN_TITLES.get(col, str(col))
        title = f"{label} [{unit}]" if unit else label
        config = dict(
            cols=(col,),
            side="right",
            title=title,
            names=(col,),
            initially_hidden=True,
            _auto_extra=True,
        )
        if unit:
            config["unit"] = unit
        key = f"extra_{col}"
        if key in configs:
            key = f"extra_{len(configs)}_{col}"
        configs[key] = config
    return configs


def _compatible(dataframe: Any, group_names: Sequence, column: Any) -> bool:
    """Check that a known alias group uses compatible registered units."""
    units = {
        _unit_for(dataframe, name)
        for name in group_names
        if name in _columns(dataframe)
    }
    units.discard(None)
    own = _unit_for(dataframe, column)
    return not units or own is None or units == {own}
