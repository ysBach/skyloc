"""General ephemeris parquet compression/decompression utilities.

This module provides functions for compacting ephemeris DataFrames with
scaled integer storage and HEALPix coordinate encoding, and for loading
such compacted files with automatic decompression.

Attributes
----------
EPH_DTYPES_BASE : dict
    Base ephemeris column compression specifications. Each entry maps a column
    name to a 4-tuple ``(factor, stored_dtype, navalue, desired_dtype)``:

    - **factor** (int): Multiplication factor applied before integer conversion.
    - **stored_dtype** (str): NumPy dtype for storage (e.g., ``'uint16'``).
    - **navalue** (int): Sentinel value for NaN or out-of-bounds entries.
    - **desired_dtype** (str): Output dtype when loading (e.g., ``'float64'``).

    **Precision notes:**

    - ``alpha``: ±5" precision, covers 0-180 deg phase angle
    - ``elong``: ±5" precision, covers 0-180 deg solar elongation
    - ``elong_lead``: boolean leading/trailing flag, stored unchanged
    - ``r_hel``, ``r_obs``: ±0.02 LD precision, covers 0-65.535 AU
    - ``racosdec_rate``, ``dec_rate``: ±0.5 mas/min precision, covers ±32.7675 "/min
    - ``sky_motion``: ±0.5 mas/min precision, 0-65.535 "/min
    - ``sky_motion_pa``: ±10" precision, covers -180 to +180 deg
    - ``sun_target_pa``: ±10" precision, covers -180 to +180 deg
    - ``vmag``: ±0.25 mmag precision, covers 0-32.76 mag

DEFAULT_COORD_MAP : dict
    Default coordinate column mapping for HEALPix encoding. Maps coordinate
    system names to ``(lon_col, lat_col)`` tuples:
    ``{"eqj2000": ("ra", "dec"), "helecl": ("hel_ecl_lon", "hel_ecl_lat"), ...}``.
"""

from __future__ import annotations

import re
from glob import glob
from pathlib import Path
from typing import Iterator, Union

import healpy as hp
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
from pqfilt import (
    AndExpr,
    FilterExpr,
    NotExpr,
    OrExpr,
    parse_expression,
    to_pyarrow_expr,
)

_FilterNode = Union[FilterExpr, AndExpr, OrExpr, NotExpr]

_SUPPORTED_FILTER_OPERATORS = frozenset(
    {">", ">=", "<", "<=", "==", "!=", "in", "not in", "is null", "is not null"}
)

__all__ = [
    "EPH_DTYPES_BASE",
    "parse_hpcolname",
    "coo2hpcol",
    "hpcol2coo",
    "compact_ephem_parq_cols",
    "parse_compact_ephem",
    "load_compact_parq_ephem",
    "filter_ephem",
]

# EPH_DTYPES_BASE: Base ephemeris column compression specifications.
#
# This dictionary defines how floating-point ephemeris columns are compressed
# to integer types for efficient Parquet storage. Each entry maps a column
# name to a 4-tuple: (factor, stored_dtype, navalue, desired_dtype).
#
# Parameters:
#   factor : int
#       Multiplication factor applied before integer conversion.
#       Example: factor=1000 means 0.001 precision for float values.
#   stored_dtype : str
#       NumPy dtype string for storage (e.g., 'uint16', 'int16').
#   navalue : int
#       Sentinel value used for NaN or out-of-bounds entries.
#   desired_dtype : str
#       Output dtype when loading/decompressing (typically 'float64').
#
# Precision notes:
#   - alpha: ±5" precision, covers 0-180 deg phase angle
#   - elong: ±5" precision, covers 0-180 deg solar elongation
#   - elong_lead: boolean leading/trailing flag, stored unchanged
#   - r_hel, r_obs: 1.e-3au=±0.2 LD precision (~±75_000 km), covers 0-65.535 AU
#   - racosdec_rate, dec_rate: ±0.5 mas/min precision, covers ±32.7675 "/min
#   - sky_motion: ±0.5 mas/min precision, covers 0-65.535 "/min
#   - sky_motion_pa, sun_target_pa: ±10" precision, covers -180 to +180 deg
#   - vmag: ±0.25 mmag precision, covers 0-32.76 mag
# EPH_DTYPES_BASE = {
#     "alpha": (360, "uint16", 65535, "float64"),
#     "r_hel": (1000, "uint16", 0, "float64"),
#     "r_obs": (1000, "uint16", 0, "float64"),
#     "racosdec_rate": (1000, "int16", 0, "float64"),
#     "dec_rate": (1000, "int16", 0, "float64"),
#     "sky_motion": (1000, "uint16", 0, "float64"),
#     "sky_motion_pa": (180, "int16", 32767, "float64"),
#     "sun_target_pa": (180, "int16", 32767, "float64"),
#     "vmag": (2000, "uint16", 0, "float64"),
# }
EPH_DTYPES_BASE = {
    "alpha": (360, "uint16", 65535, "float64"),
    "elong": (360, "uint16", 65535, "float64"),
    "lunar_elong": (360, "uint16", 65535, "float64"),
    "r_hel": (1, "float32", 0, "float64"),
    "r_obs": (1, "float32", 0, "float64"),
    "racosdec_rate": (1, "float32", 0, "float64"),
    "dec_rate": (1, "float32", 0, "float64"),
    "sky_motion": (1, "float32", 0, "float64"),
    "sky_motion_pa": (180, "int16", 32767, "float64"),
    "sun_target_pa": (180, "int16", 32767, "float64"),
    "vmag": (1, "float32", 0, "float64"),
}

# Default coordinate column mapping: coord_name -> (lon_col, lat_col)
DEFAULT_COORD_MAP = {
    "eqj2000": ("ra", "dec"),
    "helecl": ("hel_ecl_lon", "hel_ecl_lat"),
    "obsecl": ("obs_ecl_lon", "obs_ecl_lat"),
    "galactic": ("glx_lon", "glx_lat"),
}


def parse_hpcolname(colname: str) -> tuple[str, str, int] | None:
    """Parse a HEALPix column name into its components.

    Expected format: ``{coord_name}_hpidx_{ring|nested}_{nside_expr}``
    where *nside_expr* is either a plain integer or ``base^exp``.

    Parameters
    ----------
    colname : str
        Column name to parse.

    Returns
    -------
    tuple[str, str, int] or None
        ``(coord_name, scheme, nside)`` if *colname* matches, else ``None``.
    """
    match = re.match(r"^(\w+)_hpidx_(ring|nested)_(.+)$", colname)
    if not match:
        return None
    coord_name, scheme, nside_expr = match.groups()
    if "^" in nside_expr:
        base, exp = nside_expr.split("^")
        nside = int(base) ** int(exp)
    else:
        nside = int(nside_expr)
    return coord_name, scheme, nside


def coo2hpcol(
    df: pd.DataFrame,
    coord_name: str,
    lon_col: str,
    lat_col: str,
    nside: int,
    scheme: str = "ring",
) -> pd.DataFrame:
    """Convert a lon/lat coordinate pair to a HEALPix index column.

    Adds a column ``{coord_name}_hpidx_{scheme}_{nside_str}`` (uint64) and
    drops the original *lon_col* and *lat_col*.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (modified in-place).
    coord_name : str
        Label for the coordinate system (e.g., ``'eqj2000'``).
    lon_col, lat_col : str
        Column names for longitude and latitude **in degrees**.
    nside : int
        HEALPix *nside* parameter.
    scheme : str, optional
        ``'ring'`` (default) or ``'nested'``.

    Returns
    -------
    pd.DataFrame
        DataFrame with the HEALPix index column added and lon/lat dropped.
    """
    if lon_col not in df.columns or lat_col not in df.columns:
        return df

    lon_rad = np.deg2rad(df[lon_col].to_numpy())
    lat_rad = np.deg2rad(df[lat_col].to_numpy())
    theta = np.pi / 2 - lat_rad  # colatitude
    hpidx = hp.ang2pix(nside, theta, lon_rad, nest=(scheme == "nested"))

    # Build nside string (use exponent notation if power of 2)
    log2_nside = np.log2(nside)
    nside_str = f"2^{int(log2_nside)}" if log2_nside == int(log2_nside) else str(nside)

    df[f"{coord_name}_hpidx_{scheme}_{nside_str}"] = hpidx.astype("uint64")
    df.drop(columns=[lon_col, lat_col], inplace=True)
    return df


def hpcol2coo(
    df: pd.DataFrame,
    hp_col: str,
    coord_name: str,
    lon_col: str,
    lat_col: str,
    update_df: bool = True,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Convert a HEALPix index column back to lon/lat coordinates.

    The scheme and nside are parsed from the column name via
    `parse_hpcolname`.

    Parameters
    ----------
    df : pd.DataFrame
        Input DataFrame (modified in-place if ``update_df=True``).
    hp_col : str
        Name of the HEALPix index column.
    coord_name : str
        Label for the coordinate system (must match *hp_col*).
    lon_col, lat_col : str
        Output column names for longitude and latitude **in degrees**.
    update_df : bool, optional
        If ``True`` (default), also return *df* with
        *lon_col*/*lat_col* added and *hp_col* dropped.

    Returns
    -------
    lon_deg, lat_deg : np.ndarray
        Longitude and latitude arrays in degrees.
    df_out : pd.DataFrame
        Returned **only** when ``update_df=True``.  Same as *df* with
        coordinate columns added and HEALPix column dropped.

    Raises
    ------
    ValueError
        If *hp_col* cannot be parsed by `parse_hpcolname`.
    """
    parsed = parse_hpcolname(hp_col)
    if parsed is None:
        raise ValueError(f"Cannot parse HEALPix column name: '{hp_col}'")
    _, scheme, nside = parsed

    theta, phi = hp.pix2ang(
        nside, df[hp_col].to_numpy().astype("int64"), nest=(scheme == "nested")
    )
    lon_deg = np.rad2deg(phi)
    lat_deg = 90.0 - np.rad2deg(theta)

    if not update_df:
        return lon_deg, lat_deg

    df[lon_col] = lon_deg
    df[lat_col] = lat_deg
    df.drop(columns=[hp_col], inplace=True)
    return lon_deg, lat_deg, df


def compact_ephem_parq_cols(
    eph,
    dtypes=None,
    nside=2**29,
    coord_cols=None,
    scheme="ring",
    drop_cols=None,
):
    """Compacts ephemeris DataFrame columns for efficient parquet storage.

    This function applies two types of compression:
    1. Scales floating-point columns by a factor and stores as integer types.
    2. Converts coordinate pairs (lon/lat) to HEALPix indices.

    Parameters
    ----------
    eph : pd.DataFrame
        Ephemeris DataFrame with columns to compact.

    dtypes : dict, optional
        Dictionary mapping column names to (factor, storing_dtype, navalue, original_dtype).

          - factor: multiplication factor before storing
          - storing_dtype: numpy dtype string for storage (e.g., 'uint16', 'int16')
          - navalue: value to use for NaN and out-of-bounds entries
          - original_dtype: output dtype when loading (not used during compaction)

        If None, uses `EPH_DTYPES_BASE`.

    nside : int, optional
        HEALPix nside parameter. Default is 2**29 (~0.04 arcsec resolution).

    coord_cols : list of tuples, optional
        List of (coord_name, lon_col, lat_col) for coordinate columns to convert
        to HEALPix indices. If None, uses DEFAULT_COORD_MAP entries that exist
        in the DataFrame.

    scheme : str, optional
        HEALPix indexing scheme, 'ring' or 'nested'. Default is 'ring'.

    drop_cols : list of str, optional
        Columns to drop before compaction. Default is None.

    Returns
    -------
    pd.DataFrame
        Compacted DataFrame with scaled columns named '{col}*{factor}' and
        HEALPix columns named '{coord}_hpidx_{scheme}_{nside_str}'.
    """
    _eph = eph.copy()

    # Drop specified columns
    if drop_cols:
        for col in drop_cols:
            if col in _eph.columns:
                _eph = _eph.drop(columns=[col])

    # Compact factored columns
    if dtypes is None:
        dtypes = EPH_DTYPES_BASE
    elif not isinstance(dtypes, dict):
        raise TypeError(
            "dtypes must be a dict mapping column names to "
            "(factor<numeric>, storing_dtype, navalue<numeric>, original_dtype)"
        )

    for col, (factor, storing_dtype, navalue, _) in dtypes.items():
        if col not in _eph.columns:
            continue

        # Get dtype bounds
        dtype = np.dtype(storing_dtype)
        if np.issubdtype(dtype, np.integer):
            dtype_info = np.iinfo(dtype)
        elif np.issubdtype(dtype, np.floating):
            dtype_info = np.finfo(dtype)
        else:
            raise TypeError(f"Unsupported storing_dtype: {storing_dtype}")

        min_val, max_val = dtype_info.min, dtype_info.max
        col_data = _eph[col]

        # Calculate bounds in original units
        val_min_orig = min_val / factor
        val_max_orig = max_val / factor
        out_of_bounds = (col_data < val_min_orig) | (col_data > val_max_orig)

        scaled = col_data * factor
        invalid = out_of_bounds | pd.isna(col_data)
        if np.issubdtype(dtype, np.floating):
            # Floating storage has a native missing-value representation.  A
            # numeric sentinel would collide with valid values such as zero.
            scaled[invalid] = np.nan
        else:
            scaled[invalid] = navalue

        # Drop original column and create new compacted column
        _eph = _eph.drop(columns=[col])
        _eph[f"{col}*{factor}"] = scaled.astype(storing_dtype)

    # Determine coordinate columns to convert
    if coord_cols is None:
        coord_cols = []
        for coord_name, (lon_col, lat_col) in DEFAULT_COORD_MAP.items():
            if lon_col in _eph.columns and lat_col in _eph.columns:
                coord_cols.append((coord_name, lon_col, lat_col))

    # Convert coordinates to HEALPix indices
    for coord_name, lon_col, lat_col in coord_cols:
        _eph = coo2hpcol(_eph, coord_name, lon_col, lat_col, nside, scheme)

    return _eph


def parse_compact_ephem(
    df: pd.DataFrame,
    dtypes: dict | None = None,
    coord_map: dict | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Decompress a compacted ephemeris DataFrame.

    This reverses the transformation applied by `compact_ephem_parq_cols`
    on an already-loaded DataFrame:

    - Divides factored columns by their factors to recover original values.
    - Converts HEALPix index columns back to lon/lat coordinates.

    Floating-point compact columns use native NaN values for missing data.

    Use this when you already have a compacted DataFrame in memory (e.g.,
    read via ``pd.read_parquet`` or obtained from another source). For
    loading directly from a Parquet *file*, use `load_compact_parq_ephem`.

    Parameters
    ----------
    df : pd.DataFrame
        Compacted ephemeris DataFrame with factored columns (named
        ``'{col}*{factor}'``) and/or HEALPix index columns (named
        ``'{coord}_hpidx_{scheme}_{nside_expr}'``).

    dtypes : dict, optional
        Dictionary mapping original column names to
        ``(factor, stored_dtype, navalue, original_dtype)``.
        Must match the dtypes used during compaction.
        If None, uses `EPH_DTYPES_BASE`.

    coord_map : dict, optional
        Mapping from ``coord_name`` to ``(lon_col, lat_col)``.
        If None, uses `DEFAULT_COORD_MAP`.

    columns : list of str, optional
        Columns to keep in output. Use original names (e.g., ``'alpha'``,
        ``'ra'``). If None, all decompressed columns are returned.

    Returns
    -------
    pd.DataFrame
        Decompressed ephemeris DataFrame with original column names.

    Notes
    -----
    HEALPix parameters (scheme and nside) are automatically parsed from
    column names. Expected format:
    ``{coord_name}_hpidx_{ring|nested}_{nside_expr}``
    """
    if coord_map is None:
        coord_map = DEFAULT_COORD_MAP

    if dtypes is None:
        dtypes = EPH_DTYPES_BASE
    elif not isinstance(dtypes, dict):
        raise TypeError(
            "dtypes must be a dict mapping column names to "
            "(factor<numeric>, stored_dtype, navalue<numeric>, original_dtype)"
        )

    # Build mapping from original col -> (stored_col, factor, navalue, original_dtype)
    factor_map = {
        col: (f"{col}*{factor}", factor, navalue, original_dtype, stored_dtype)
        for col, (factor, stored_dtype, navalue, original_dtype) in dtypes.items()
    }

    df = df.copy()

    # Auto-detect HEALPix columns
    hp_col_info = {}
    for col in df.columns:
        if parsed := parse_hpcolname(col):
            hp_col_info[col] = parsed

    # Decompress factored columns
    cols2drop = []
    for orig_col, (
        stored_col,
        factor,
        navalue,
        original_dtype,
        stored_dtype,
    ) in factor_map.items():
        if stored_col in df.columns:
            storage_dtype = np.dtype(stored_dtype)
            if np.issubdtype(storage_dtype, np.floating):
                namask = pd.isna(df[stored_col])
            else:
                namask = df[stored_col] == navalue

            # Unscaled integer columns must not pass through float64.
            vals = df[stored_col] if factor == 1 else df[stored_col] / factor
            if np.issubdtype(np.dtype(original_dtype), np.floating):
                vals = vals.astype(original_dtype)
                vals[namask] = np.nan
            else:
                vals = vals.mask(namask, 0).astype(original_dtype)
            df[orig_col] = vals
            cols2drop.append(stored_col)

    df = df.drop(columns=cols2drop)

    # Decompress HEALPix coordinate columns
    for hp_col, (coord_name, _scheme, _nside) in hp_col_info.items():
        if hp_col in df.columns and coord_name in coord_map:
            lon_col, lat_col = coord_map[coord_name]
            _, _, df = hpcol2coo(df, hp_col, coord_name, lon_col, lat_col)

    # Reorder columns if user requested specific ones
    if columns is not None:
        available = [c for c in columns if c in df.columns]
        df = df[available]

    return df.reset_index(drop=True)


def _normalize_filters(filters: str | list | _FilterNode | None) -> _FilterNode | None:
    """Normalize legacy tuple filters while retaining pqfilt expression trees."""
    if filters is None:
        return None
    if isinstance(filters, str):
        return parse_expression(filters)
    if isinstance(filters, (FilterExpr, AndExpr, OrExpr, NotExpr)):
        return filters
    if not isinstance(filters, list):
        raise TypeError(
            "filters must be a pqfilt string, expression tree, list, or None"
        )
    if not filters:
        return None

    groups = filters if isinstance(filters[0], list) else [filters]
    branches = []
    for group in groups:
        if not isinstance(group, list) or not group:
            raise ValueError("Each filter group must be a non-empty list of 3-tuples")
        children = []
        for item in group:
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError(
                    f"Each filter must be a 3-tuple (col, op, val), got {item!r}"
                )
            children.append(FilterExpr(*item))
        branches.append(children[0] if len(children) == 1 else AndExpr(tuple(children)))
    return branches[0] if len(branches) == 1 else OrExpr(tuple(branches))


def _filter_leaves(node: _FilterNode) -> Iterator[FilterExpr]:
    """Collect filter columns without flattening or accepting malformed trees."""
    if isinstance(node, FilterExpr):
        yield node
    elif isinstance(node, NotExpr):
        yield from _filter_leaves(node.child)
    elif isinstance(node, (AndExpr, OrExpr)):
        if not node.children:
            raise ValueError("AND/OR expressions must contain at least one condition")
        for child in node.children:
            yield from _filter_leaves(child)
    else:
        raise TypeError(f"Unsupported pqfilt expression node: {type(node).__name__}")


def _ephem_filter_to_arrow(
    node: _FilterNode,
    dtypes: dict,
    *,
    negated: bool = False,
) -> ds.Expression:
    """Adapt pqfilt predicates to storage units and logical missing values.

    Push negation down using De Morgan's laws before excluding missing values
    at each comparison. This retains SQL-style null behavior under NOT and
    leaves comparisons visible to Arrow's predicate pushdown.
    """
    if isinstance(node, NotExpr):
        return _ephem_filter_to_arrow(node.child, dtypes, negated=not negated)
    if isinstance(node, (AndExpr, OrExpr)):
        if not node.children:
            raise ValueError("AND/OR expressions must contain at least one condition")
        use_and = isinstance(node, AndExpr) != negated
        result = _ephem_filter_to_arrow(node.children[0], dtypes, negated=negated)
        for child in node.children[1:]:
            expr = _ephem_filter_to_arrow(child, dtypes, negated=negated)
            result = result & expr if use_and else result | expr
        return result
    if not isinstance(node, FilterExpr):
        raise TypeError(f"Unsupported pqfilt expression node: {type(node).__name__}")

    col, op, val = node.col, node.op, node.val
    spec = dtypes.get(col)
    if spec is not None:
        factor, stored_dtype, navalue, _ = spec
        col = f"{col}*{factor}"
        if op not in ("is null", "is not null"):
            if op in ("in", "not in"):
                val = [
                    member * factor if member is not None else None for member in val
                ]
            elif val is not None:
                val = val * factor

    missing = ds.field(col).is_null(nan_is_null=True)
    if spec is not None and np.issubdtype(np.dtype(stored_dtype), np.integer):
        missing = missing | (ds.field(col) == navalue)

    if op in ("is null", "is not null"):
        return missing if (op == "is null") != negated else ~missing

    predicate = to_pyarrow_expr(FilterExpr(col, op, val))
    if negated:
        predicate = ~predicate
    if (
        op in ("in", "not in")
        and val is not None
        and any(member is None for member in val)
    ):
        matches_missing = (op == "in") != negated
        return predicate | missing if matches_missing else predicate & ~missing
    return predicate & ~missing


def load_compact_parq_ephem(
    fpath,
    dtypes=None,
    filters: str | list | _FilterNode | None = None,
    columns=None,
    coord_map=None,
):
    """Loads a compacted ephemeris parquet file and decompresses it.

    This reverses the transformation applied by `compact_ephem_parq_cols`:
    - Divides factored columns by their factors to recover original values.
    - Converts HEALPix indices back to lon/lat coordinates.

    Parameters
    ----------
    fpath : str or Path
        Path to the compacted ephemeris Parquet file.

    dtypes : dict, optional
        Dictionary mapping original column names to (factor, stored_dtype, navalue, original_dtype).

          - factor: factor multiplied to the stored value for compaction
          - stored_dtype: distinguishes floating NaN from integer sentinel storage
          - navalue: value used instead of NaN for integer storage
          - original_dtype: The final desired dtype after decompression

        Must match the dtypes used during compaction.
        If None, uses `EPH_DTYPES_BASE`.

        .. warning::
            A non-floating output dtype cannot represent NaN. Missing values
            decode to 0 for such output dtypes. Floating output dtypes
            (including `float32` and `float64`) preserve NaN.

    filters : str, list, or pqfilt expression, optional
        PQfilt filters using original column names. Strings and parsed expression
        trees support repeated columns, ``&``, ``|``, ``~``, and parentheses::

            filters="(vmag > 10 & vmag < 20) | alpha > 100"

        Legacy tuple lists remain supported:

        **AND format** (list of tuples)::

            filters=[('alpha', '>', 10), ('vmag', '<', 20)]

        **DNF format** (list of lists): OR between groups, AND within::

            filters=[[('alpha', '>', 10)], [('vmag', '>', 20)]]

        For factored columns, values are automatically scaled. Missing values
        (nulls, NaNs, and integer sentinels) do not satisfy comparisons, including
        negated comparisons. Use ``is null`` or ``is not null`` to test missingness.
        A row may still match another OR branch. Coordinate columns (stored as
        HEALPix) are **not supported** for filtering.

        Supported operators: '>', '>=', '<', '<=', '==', '!=', 'in', 'not in',
        'is null', 'is not null'. `None` or an empty list applies no filter.

    columns : list of str, optional
        Columns to load and return. Use original names (e.g., 'alpha', 'ra').

    coord_map : dict, optional
        Mapping from coord_name to (lon_col, lat_col). If None, uses DEFAULT_COORD_MAP.

    Returns
    -------
    pd.DataFrame
        Decompressed ephemeris DataFrame with original column names and values.

    Raises
    ------
    ValueError
        If a filter is specified for a coordinate column.

    Notes
    -----
    HEALPix parameters (scheme and nside) are automatically parsed from column
    names. Expected format: ``{coord_name}_hpidx_{ring|nested}_{nside_expr}``
    """
    if coord_map is None:
        coord_map = DEFAULT_COORD_MAP

    if dtypes is None:
        dtypes = EPH_DTYPES_BASE

    df = _read_compact_ephem(
        fpath, dtypes, _normalize_filters(filters), columns, coord_map
    )
    return parse_compact_ephem(df, dtypes=dtypes, coord_map=coord_map, columns=columns)


def _read_compact_ephem(
    fpath: str | Path,
    dtypes: dict,
    filter_ast: _FilterNode | None,
    columns: list[str] | None,
    coord_map: dict,
) -> pd.DataFrame:
    """Read projected compact columns, applying storage-aware predicates."""
    if not isinstance(dtypes, dict):
        raise TypeError(
            "dtypes must be a dict mapping column names to "
            "(factor<numeric>, stored_dtype, navalue<numeric>, original_dtype)"
        )

    factor_map = {col: f"{col}*{spec[0]}" for col, spec in dtypes.items()}
    coord_cols = {col for pair in coord_map.values() for col in pair}

    pa_filter = None
    if filter_ast is not None:
        for condition in _filter_leaves(filter_ast):
            if condition.col in coord_cols:
                raise ValueError(
                    f"Filtering on coordinate column '{condition.col}' is not supported "
                    "during compact-file reads. Coordinate columns are stored as "
                    "HEALPix indices. Use filter_ephem(..., filter_per_file=False) "
                    "or filter manually after loading."
                )
        pa_filter = _ephem_filter_to_arrow(filter_ast, dtypes)

    # Determine which stored columns to load
    dataset = ds.dataset(fpath, format="parquet")
    all_stored_cols = set(dataset.schema.names)

    # Auto-detect HEALPix columns
    hp_col_info = {}
    for col in all_stored_cols:
        if parsed := parse_hpcolname(col):
            hp_col_info[col] = parsed

    # Build reverse map: original_col -> hp_col
    orig_to_hp = {}
    for hp_col, (coord_name, _, _) in hp_col_info.items():
        if coord_name in coord_map:
            lon_col, lat_col = coord_map[coord_name]
            orig_to_hp[lon_col] = hp_col
            orig_to_hp[lat_col] = hp_col

    if columns is not None:
        load_stored_cols = set()
        for col in columns:
            if col in factor_map:
                stored_col = factor_map[col]
                if stored_col in all_stored_cols:
                    load_stored_cols.add(stored_col)
            elif col in orig_to_hp:
                load_stored_cols.add(orig_to_hp[col])
            elif col in all_stored_cols:
                load_stored_cols.add(col)
        load_stored_cols = list(load_stored_cols)
    else:
        load_stored_cols = None

    # Load data
    return dataset.to_table(columns=load_stored_cols, filter=pa_filter).to_pandas()


def filter_ephem(
    filelist,
    dtypes=None,
    filter_per_file=True,
    output=None,
    overwrite=False,
    columns=None,
    coord_map=None,
    *,
    filters: str | list | _FilterNode | None = None,
    **filter_kwargs,
):
    """Filter ephemeris parquet files and optionally save the result.

    This function loads compacted ephemeris Parquet files, applies filters
    based on column values, and returns the filtered DataFrame. It can process
    files individually or concatenate first, and optionally save the result.

    Parameters
    ----------
    filelist : str, Path, or list-like
        Files to filter. Can be:
        - Glob pattern string (e.g., 'data/*.parquet')
        - Single file path
        - List of file paths

    dtypes : dict, optional
        Dictionary mapping column names to (factor, stored_dtype, navalue, desired_dtype).
        If None, uses EPH_DTYPES_BASE.

    filter_per_file : bool, optional
        If True (default), apply filters to each file separately then concatenate.
        If False, load all files first, decode, concatenate, then filter once.
        Compact integer missing masks are preserved during filtering even if
        the requested output dtype represents missing values as zero.
        Use True for better memory efficiency with large datasets.

    output : str or Path, optional
        Path to save the filtered result as Parquet. If None, result is not saved.

    overwrite : bool, optional
        If True, overwrite existing output file. Default is False.

    columns : list of str, optional
        Columns to load and return. Use original column names.

    coord_map : dict, optional
        Mapping from coord_name to (lon_col, lat_col). If None, uses DEFAULT_COORD_MAP.

    filters : str, list, or pqfilt expression, optional
        Filter using original column names, in any format accepted by
        `load_compact_parq_ephem`: PQfilt strings or expression trees, flat
        tuple lists (AND), or lists of tuple lists (OR of AND groups).
        Repeated columns, parentheses, AND (``&``), OR (``|``), and NOT (``~``)
        are supported. Combined with keyword filters using AND.

    **filter_kwargs
        Filter conditions as keyword arguments. Each kwarg becomes a filter:
        - Column name as key
        - Filter value as value (see formats below)

        **Supported filter formats:**

        **Comparison operators** (as tuples)::

            filter_ephem(files, vmag=('<', 20))
            filter_ephem(files, filter_per_file=False, dec=('>', 30), ra=('<=', 180))

        **Equality/inequality**::

            filter_ephem(files, desig=123)  # Equal to
            filter_ephem(files, desig=('!=', 123))  # Not equal

        **Membership** (lists or tuples without operator)::

            filter_ephem(files, desig=[1, 2, 3])  # desig in [1, 2, 3]
            filter_ephem(files, desig=(1, 2, 3))  # desig in (1, 2, 3)
            filter_ephem(files, desig=('not in', [1, 2, 3]))

        A two-item tuple is interpreted as ``(operator, value)`` only when
        its first item is a supported operator; otherwise it is membership.

        Supported operators: '>', '>=', '<', '<=', '==', '!=', 'in', 'not in',
        'is null', 'is not null'.

    Returns
    -------
    pd.DataFrame
        Filtered ephemeris DataFrame with original column names and values.

    Raises
    ------
    FileNotFoundError
        If no files match the glob pattern or file list is empty.
    FileExistsError
        If output file exists and overwrite=False.
    ValueError
        If filter syntax is invalid or filters on coordinate columns.

    Examples
    --------
    Filter by magnitude and designation::

        df = filter_ephem('data/*.parquet', vmag=('<', 20), desig=[1, 2, 3])

    Filter and save to file::

        df = filter_ephem(
            'data/*.parquet',
            filters='vmag > 10 & vmag < 20',
            output='filtered.parquet'
        )

    Load all files first, then filter::

        df = filter_ephem(
            ['file1.parquet', 'file2.parquet'],
            filter_per_file=False,
            alpha=('>', 10)
        )

    Notes
    -----
    - Coordinate columns (ra, dec, etc.) cannot be pre-filtered during file loading
      due to HEALPix encoding. To filter on coordinates, use filter_per_file=False
      or filter the returned DataFrame manually.
    - When filter_per_file=True, filters are applied during Parquet read for
      better memory efficiency.
    - Missing values (nulls, NaNs, and compact integer sentinels) do not
      satisfy comparisons, including negated comparisons. Use ``is null``
      or ``is not null`` to test missingness. Another OR branch can still match.
      Both modes use PQfilt predicates with these ephemeris missing-value rules.
    - Scaled pushdown thresholds can round differently from decoded values at
      quantization boundaries. For exact comparisons against loaded values,
      use ``filter_per_file=False`` (e.g., a stored -99 with factor 360 decodes
      to -0.275, whose floating-point product with 360 is not exactly -99).
    """
    if dtypes is None:
        dtypes = EPH_DTYPES_BASE

    if coord_map is None:
        coord_map = DEFAULT_COORD_MAP

    # Resolve file list
    if isinstance(filelist, (str, Path)):
        filelist_str = str(filelist)
        if any(c in filelist_str for c in ["*", "?", "[", "]"]):
            files = sorted(glob(filelist_str))
        else:
            files = [filelist_str]
    else:
        files = [str(f) for f in filelist]

    if not files:
        raise FileNotFoundError(f"No files found matching pattern: {filelist}")

    filter_ast = _normalize_filters(filters)
    conditions = [] if filter_ast is None else [filter_ast]
    for col, val in filter_kwargs.items():
        if (
            isinstance(val, tuple)
            and len(val) == 2
            and isinstance(val[0], str)
            and val[0] in _SUPPORTED_FILTER_OPERATORS
        ):
            op, filter_val = val
            conditions.append(FilterExpr(col, op, filter_val))
        elif isinstance(val, (list, tuple)):
            conditions.append(FilterExpr(col, "in", val))
        else:
            conditions.append(FilterExpr(col, "==", val))

    if conditions:
        filter_ast = (
            conditions[0] if len(conditions) == 1 else AndExpr(tuple(conditions))
        )
    filter_columns = (
        []
        if filter_ast is None
        else list(dict.fromkeys(c.col for c in _filter_leaves(filter_ast)))
    )

    # Load and filter data
    if filter_per_file:
        dfs = []
        for fpath in files:
            try:
                df = load_compact_parq_ephem(
                    fpath,
                    dtypes=dtypes,
                    filters=filter_ast,
                    columns=columns,
                    coord_map=coord_map,
                )
                dfs.append(df)
            except Exception as e:
                raise RuntimeError(f"Error loading {fpath}: {e}") from e

        if not dfs:
            result = pd.DataFrame()
        else:
            result = pd.concat(dfs, ignore_index=True)
    else:
        load_columns = (
            None
            if columns is None
            else list(dict.fromkeys([*columns, *filter_columns]))
        )
        dfs = []
        missing_masks = []
        for fpath in files:
            try:
                df = _read_compact_ephem(fpath, dtypes, None, load_columns, coord_map)
                # Integer output turns sentinels into zero. Keep their masks
                # for predicate evaluation without changing the returned data.
                masks = {}
                for col in filter_columns:
                    if col in dtypes:
                        factor, stored_dtype, navalue, _ = dtypes[col]
                        stored_col = f"{col}*{factor}"
                        if stored_col in df and np.issubdtype(
                            np.dtype(stored_dtype), np.integer
                        ):
                            masks[col] = df[stored_col].isna() | (
                                df[stored_col] == navalue
                            )
                df = parse_compact_ephem(
                    df, dtypes=dtypes, coord_map=coord_map, columns=load_columns
                )
                missing = [col for col in filter_columns if col not in df.columns]
                if missing:
                    raise ValueError(f"Filter columns missing from input: {missing}")
                dfs.append(df)
                missing_masks.append(pd.DataFrame(masks, index=df.index))
            except Exception as e:
                raise RuntimeError(f"Error loading {fpath}: {e}") from e

        if not dfs:
            result = pd.DataFrame()
        else:
            result = pd.concat(dfs, ignore_index=True)

            # Apply filters to concatenated DataFrame
            if filter_ast is not None:
                expression = _ephem_filter_to_arrow(filter_ast, {})
                table = pa.Table.from_pandas(
                    result[filter_columns], preserve_index=False
                )
                masks = pd.concat(missing_masks, ignore_index=True)
                for col in masks:
                    index = table.schema.get_field_index(col)
                    values = pc.if_else(pa.array(masks[col].eq(True)), None, table[col])
                    table = table.set_column(index, col, values)
                # Project the boolean expression, then select the original
                # pandas rows to preserve dtypes, column order, and sentinels.
                matches = ds.dataset(table).to_table(columns={"matches": expression})[
                    "matches"
                ]
                result = result.loc[
                    pc.fill_null(matches, False).to_numpy()
                ].reset_index(drop=True)
            if columns is not None:
                result = result[[col for col in columns if col in result.columns]]

    # Save output if requested
    if output is not None:
        output_path = Path(output)
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output file '{output}' already exists. Use overwrite=True to replace."
            )
        if output_path.suffix.lower() == ".csv":
            result.to_csv(output, index=False)
        else:
            result.to_parquet(output, index=False)

    return result
