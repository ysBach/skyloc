import logging
import os
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pqfilt

from .configs import (
    KETE_SBDB2KETECOLS,
    KETE_SBDB_MINIMUM_FIELDS,
    SBDB_DEFAULT_RADIAL_LAW,
)
from .consts import S_PER_DAY
from .jplsbdb import SBDBQuery, cols2bools_sbdb, sanitize_sbdb

logger = logging.getLogger(__name__)

__all__ = [
    "fetch_orb",
    "query_orb_by_desig",
]


def _normalize_desigs(desigs):
    """Normalize designation input into a flat, unique list of strings."""
    flat = []

    def _walk(value):
        if value is None:
            return

        if isinstance(value, (str, bytes, np.str_)):
            s = str(value).strip()
            if s:
                flat.append(s)
            return

        if isinstance(value, np.ndarray):
            for v in value.tolist():
                _walk(v)
            return

        if isinstance(value, Iterable):
            for v in value:
                _walk(v)
            return

        s = str(value).strip()
        if s:
            flat.append(s)

    _walk(desigs)

    if not flat:
        return []

    # Preserve order while removing duplicates.
    return list(dict.fromkeys(flat))


def fetch_orb(
    output="orb.parq",
    update_output=False,
    server="jplsbdb",
    fields="simple",
    drop_impacted=True,
    drop_unreliable=True,
    kind2bools=True,
    neo2bool=True,
    pha2bool=True,
    twobody2bool=True,
    engine="auto",
    compression="snappy",
    filters=None,
    strict_column_match=False,
):
    """Fetch the orbit data from API and save it to a parquet file.

    **Note**: kete is only required when `output=None`. In that case, install with:
    ``pip install skyloc[kete]``

    Parameters
    ----------
    output : path-like, optional
        The path to the output file. If `None`, it will be saved to the
        default cache path (see `kete.cache.cache_path()`) with filename
        ``"horizons_orbits.parq"``.
        Default is ``"orb.parq"``.

    update_output : bool, float, optional
        If `True`, update the entries with newer "soln_date" and remove
        entries that are not in the latest "pdes" list (deleted objects).
        The `fields` must contain **both** ``"pdes"`` and ``"soln_date"``
        fields. To completely update the output file, remove the existing file.
        If `float`, it will check last-modified time of the file and update the
        entries if the file is older than the given number of days. Ironically,
        setting `update_output` to `False` will be equivalent to setting it to
        ``0``.
        Default is `False`.

    server : str, optional
        The server to query. Currently, only "jplsbdb" is supported. Hopefully,
        in the future, it will be possible to query other servers like
        "iaumpc".
        Default is ``"jplsbdb"``.

    kind2bools, neo2bool, pha2bool, twobody2bool : bool, optional
        Whether to convert certain string columns to boolean columns. See
        `jplsbdb.cols2bools_sbdb` for details.
        Default is `True` for all.

    fields : list, optional
        List of fields to download from API. If `None`, it will
        download the minimum fields (see `configs.KETE_SBDB_MINIMUM_FIELDS`).
        If `fields` is superset of already downloaded file, it will likely
        raise an error. Recommended to delete the existing file.
        With any of ``"A1"``, ``"A2"``, ``"A3"``, ``"DT"``, it must also
        contain ``"soln_date"`` (see Notes).
        Default is ``"simple"`` (see `~configs.SBDB_FIELDS`).

    drop_impacted, drop_unreliable : bool, optional
        Whether to drop objects that are marked as impacted or unreliable
        in the SBDB data. See `jplsbdb.sanitize_sbdb` for details.
        Defaults are `True` for both.

    engine, compression : str, optional
        The engine and compression to use for saving the parquet file
        (see `pandas.DataFrame.to_parquet` for details).

    filters : str, list-like, or ExprNode, optional
        A list of filters to apply when reading the parquet file. This is
        passed either to `pqfilt.read` (if a string or ExprNode) or natively
        to `pandas.read_parquet` (if a list).

        If string: Uses the `pqfilt` expression syntax.
        Example: ``filters="kind in 'an','cn' & condition_code == 0"``

        If list: Uses PyArrow/Pandas native filter syntax.
        Example: ``filters=[("kind", "in", ("an", "cn")), ("condition_code",
        "==", "0")]``

        If `None` (default), no filters are applied to read all data.

    strict_column_match : bool, optional
        (not matured yet) If `True`, when updating the existing parquet file,
        check if the fields in the new query match the columns in the existing
        DataFrame, except for the columns that are mapped by
        `KETE_SBDB2KETECOLS`. This may be erroneous if the user changes the
        `fields` parameter using `kind2bools`, because it removes `"kind"` and
        adds `"is_comet"` and `"has_number"`...
        Default is `False`.

    Returns
    -------
    orb : `~pandas.DataFrame`
        The orbit data with columns of orbital elements.

    m_ng : `~pandas.Series`
        A boolean mask indicating which objects have non-gravitational
        parameters (i.e., `A1`, `A2`, `A3`, `DT` are not all zero).
        This is useful to filter out objects that do not have non-gravitational
        parameters, which are typically comets or asteroids with non-gravitational
        perturbations.

    Notes
    -----
    This returns orbit data, not propagated states. Use `orb` with
    `SSOLocator` or `locator_twice`. For repeated full-catalog propagation,
    optionally pass both outputs to ``CachedOrbPropagator(orb, m_ng)`` once.

    The bulk SBDB API gives `A1`, `A2`, `A3`, and `DT`, but not the radial law
    ``g(r)`` that scales them. So, for each object with nonzero `A1`, `A2`,
    `A3`, or `DT`, this also queries the single-object SBDB API and writes the
    law as `alpha`, `r_0`, `m`, `n`, and `k` (see `nongrav_parameters`). JPL
    allows one request at a time, so a full download takes several minutes
    longer (about 1000 such objects as of 2026 November). An update queries
    only rows with an empty law.

    If, for some reasons, the user wants to save without dropping impacted or
    unreliable objects, they can just run `fetch_orb` with
    `drop_impacted=False`, etc, and then afterwards, load them by
    `fetch_orb(update_output=False)`.
    """
    if output is None:
        from .keteutils._kete_import import require_kete

        require_kete()
        from kete.cache import cache_path

        output = Path(cache_path()) / "horizons_orbits.parq"
    else:
        output = Path(output)

    existed = output.exists()
    if existed:
        if not isinstance(update_output, bool):
            import time

            # delta-time in days
            dt = (time.time() - output.stat().st_mtime) / S_PER_DAY
            update_output = dt > update_output

    else:
        output.parent.mkdir(parents=True, exist_ok=True)

    if server == "jplsbdb":
        try:
            orb = _fetch_orb_sbdb(
                output=output,
                update_output=update_output,
                fields=fields,
                drop_impacted=drop_impacted,
                drop_unreliable=drop_unreliable,
                kind2bools=kind2bools,
                neo2bool=neo2bool,
                pha2bool=pha2bool,
                twobody2bool=twobody2bool,
                engine=engine,
                compression=compression,
                filters=filters,
                strict_column_match=strict_column_match,
            )
        except Exception:
            if existed:
                logger.warning(
                    "Loading %s failed. It may be from an older skyloc or broken. "
                    "Consider downloading it again: delete the file and run "
                    "`fetch_orb(output=%r)`.",
                    output,
                    str(output),
                )
            raise
        # Absent non-gravitational columns count as zero.
        ng_cols = [col for col in ("A1", "A2", "A3", "DT") if col in orb.columns]
        m_ng = orb[ng_cols].fillna(0.0).ne(0.0).any(axis=1)
        law = orb.reindex(columns=list(SBDB_DEFAULT_RADIAL_LAW))
        no_law = m_ng & law.isna().any(axis=1)
        if no_law.any():
            logger.warning(
                "%s: %d objects with non-gravitational terms have no SBDB radial "
                "law (a file from an older skyloc, or failed queries), so "
                "`nongrav_parameters` guesses their law. Consider updating it: "
                "`fetch_orb(output=%r, update_output=True)`. If the file is "
                "broken, delete it and run `fetch_orb(output=%r)`.",
                output,
                no_law.sum(),
                str(output),
                str(output),
            )
    else:
        raise ValueError(
            f"Server {server} is not supported. Only 'jplsbdb' is available."
        )

    logger.info("Loaded %d objects (%d columns)", orb.shape[0], orb.shape[1])

    # Expensive stats only at DEBUG level
    if logger.isEnabledFor(logging.DEBUG):
        n_ng = np.sum(m_ng)
        logger.debug("Latest soln_date [US/Pacific]: %s", orb["soln_date"].max())
        logger.debug("Grav: %d | Non-grav: %d", orb.shape[0] - n_ng, n_ng)
        try:
            n_com = np.sum(orb["is_comet"])
        except KeyError:
            n_com = np.sum(orb["kind"].str.startswith("c"))
        logger.debug("Comets: %d | Non-comet: %d", n_com, orb.shape[0] - n_com)

    return orb, m_ng


def query_orb_by_desig(
    desigs,
    drop_impacted=True,
    drop_unreliable=True,
    kind2bools=True,
    neo2bool=True,
    pha2bool=True,
    twobody2bool=True,
    strict=False,
    max_retries=2,
    retry_delay=0.25,
    id_type="search",
):
    """Query SBDB for one/few designation strings.

    This uses the single-object SBDB API for each requested designation, one
    request at a time as JPL asks, and concatenates the results.

    Parameters
    ----------
    desigs : str or iterable
        One or a few designations/search strings to query. Nested iterables
        (including NumPy arrays) are flattened.

    strict : bool, optional
        If `True`, raise `ValueError` when any requested designation is not
        found. If `False` (default), missing designations are skipped.

    max_retries : int, optional
        Number of retries for transient query failures (not for true not-found
        responses). Default is 2.

    retry_delay : float, optional
        Initial delay in seconds between retries. Exponential backoff is used.

    id_type : {"search", "desig", "spk"}, optional
        How SBDB reads each entry of `desigs`: a search string, an exact
        primary designation, or an SPK-ID.
        Default is ``"search"``.

    Returns
    -------
    orb : `~pandas.DataFrame`
        Orbit table in a kete/skyloc-compatible schema.  When SBDB supplies
        fitted comet non-gravitational parameters, the table preserves `A1`,
        `A2`, `A3`, `DT`, and the supported ``g(r)`` law fields `alpha`,
        `r_0`, `m`, `n`, and `k` for `make_nongravs_models`.
    """
    desigs = _normalize_desigs(desigs)
    if not desigs:
        raise ValueError("`desigs` must contain at least one non-empty designation.")

    rows = []
    missing = []
    failed = []

    def _query_one(d):
        last_err = None
        for i_try in range(max_retries + 1):
            status, row, err = _query_single_orb_by_search(d, id_type=id_type)
            if status != "error":
                return status, row, err
            last_err = err
            if i_try < max_retries:
                time.sleep(retry_delay * (2**i_try))
        return "error", None, last_err

    for d in desigs:
        status, row, err = _query_one(d)
        if status == "ok":
            rows.append(row)
        elif status == "not_found":
            missing.append(d)
        else:
            failed.append((d, err))

    if missing:
        msg = f"Could not find {len(missing)} designation(s): {missing}"
        logger.warning(msg)

    if failed:
        failed_desigs = [d for d, _ in failed]
        logger.warning(
            "Query failed for %d designation(s): %s",
            len(failed_desigs),
            failed_desigs,
        )
        logger.debug("Failure details: %s", failed)

    if strict and (missing or failed):
        parts = []
        if missing:
            parts.append(f"not found={missing}")
        if failed:
            parts.append(f"failed={[d for d, _ in failed]}")
        raise ValueError(
            "Failed to query all requested designations: " + "; ".join(parts)
        )

    if not rows:
        return pd.DataFrame(columns=["desig"])

    orb = pd.DataFrame(rows)
    orb = cols2bools_sbdb(
        orb,
        kind2bools=kind2bools,
        neo2bool=neo2bool,
        pha2bool=pha2bool,
        twobody2bool=twobody2bool,
    )
    orb = sanitize_sbdb(
        orb,
        drop_impacted=drop_impacted,
        drop_unreliable=drop_unreliable,
    )
    orb = orb.drop_duplicates(subset="desig", keep="last")
    return orb.reset_index(drop=True)


def _query_single_orb_by_search(
    desig,
    id_type="search",
):
    """Single-object query via astroquery (`id_type` as in `query_orb_by_desig`).

    Returns
    -------
    status : {"ok", "not_found", "ambiguous", "error"}
    row : dict or None
    err : str or None
    """

    from astroquery.jplsbdb import SBDB

    try:
        # cache=False: astroquery would otherwise return a saved reply (up to
        # 7 days old by default) instead of the current SBDB orbit.
        obj = SBDB.query(
            desig,
            id_type=id_type,
            full_precision=True,
            phys=True,
            covariance="mat",
            cache=False,
        )
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if (
            "not found" in low
            or "no match" in low
            or "no matches" in low
            or "does not match" in low
            or "matched 0 objects" in low
        ):
            return "not_found", None, msg
        return "error", None, msg

    def _to_float(value, unit=None):
        if value is None:
            return np.nan
        try:
            if hasattr(value, "to_value"):
                if unit is None:
                    return float(value.to_value())
                try:
                    return float(value.to_value(unit))
                except Exception:
                    # Some fields are already plain floats even when a unit is requested.
                    pass
            return float(value)
        except Exception:
            try:
                return float(value.value)
            except Exception:
                return np.nan

    objinfo = obj.get("object", {})
    if not objinfo.get("des"):
        message = obj.get("message") or "SBDB returned no resolved object."
        if str(obj.get("code")) == "300":
            return "ambiguous", None, message
        if str(obj.get("code")) == "200":
            return "not_found", None, message
        return "error", None, message
    phys = obj.get("phys_par", {})
    orbit = obj.get("orbit", {})
    elems = orbit.get("elements", {})
    mpars = orbit.get("model_pars") or {}

    row = {
        "desig": objinfo["des"],
        "kind": objinfo.get("kind"),
        "prefix": objinfo.get("prefix"),
        "neo": objinfo.get("neo"),
        "pha": objinfo.get("pha"),
        "H": _to_float(phys.get("H")),
        "G": _to_float(phys.get("G")),
        "M1": _to_float(phys.get("M1")),
        "M2": _to_float(phys.get("M2")),
        "K1": _to_float(phys.get("K1")),
        "K2": _to_float(phys.get("K2")),
        "PC": _to_float(phys.get("PC")),
        "diameter": _to_float(phys.get("diameter")),
        "albedo": _to_float(phys.get("albedo")),
        "spec_B": phys.get("spec_B"),
        "spec_T": phys.get("spec_T"),
        "orbit_id": orbit.get("orbit_id"),
        "epoch": _to_float(orbit.get("epoch"), unit="d"),
        "ecc": _to_float(elems.get("e")),
        "peri_dist": _to_float(elems.get("q"), unit="au"),
        "incl": _to_float(elems.get("i"), unit="deg"),
        "lon_node": _to_float(elems.get("om"), unit="deg"),
        "peri_arg": _to_float(elems.get("w"), unit="deg"),
        "peri_time": _to_float(elems.get("tp"), unit="d"),
        "class": (objinfo.get("orbit_class") or {}).get("code"),
        "soln_date": orbit.get("soln_date"),
        "condition_code": orbit.get("condition_code"),
        "rms": _to_float(orbit.get("rms")),
        "two_body": orbit.get("two_body"),
        "A1": _to_float(mpars.get("A1"), unit="au / d2"),
        "A2": _to_float(mpars.get("A2"), unit="au / d2"),
        "A3": _to_float(mpars.get("A3"), unit="au / d2"),
        "DT": _to_float(mpars.get("DT"), unit="d"),
        "alpha": _to_float(mpars.get("ALN")),
        "r_0": _to_float(mpars.get("R0"), unit="au"),
        "m": _to_float(mpars.get("NM")),
        "n": _to_float(mpars.get("NN")),
        "k": _to_float(mpars.get("NK")),
    }
    return "ok", row, None


def _add_radial_law(orb):
    """Write the SBDB radial law of rows with non-gravitational terms.

    The bulk SBDB API gives `A1`, `A2`, `A3`, and `DT`, but not the radial law
    ``g(r)`` that scales them (SBDB fields ``ALN``, ``R0``, ``NM``, ``NN``,
    ``NK``). For each row with nonzero `A1`, `A2`, `A3`, or `DT` and an empty
    law, this queries the single-object SBDB API by designation, one request
    at a time as JPL asks, and writes `alpha`, `r_0`, `m`, `n`, and `k`. A
    field that SBDB does not list gets its SBDB default
    (`configs.SBDB_DEFAULT_RADIAL_LAW`).

    A row keeps an empty law when its query fails, or when the single-object
    ``soln_date`` differs from the bulk one (SBDB changed the orbit between
    the two queries). `nongrav_parameters` then guesses its law, and the next
    ``fetch_orb(update_output=True)`` queries it again.
    """
    law = list(SBDB_DEFAULT_RADIAL_LAW)
    orb = orb.reindex(columns=[*orb.columns, *(c for c in law if c not in orb)])
    force = [c for c in ("A1", "A2", "A3", "DT") if c in orb.columns]
    todo = orb[force].fillna(0.0).ne(0.0).any(axis=1) & orb[law].isna().any(axis=1)
    if not todo.any():
        return orb
    if "soln_date" not in orb.columns:
        raise ValueError(
            "`fields` must include 'soln_date' to match the bulk orbits with the "
            "single-object SBDB query of their radial law."
        )

    logger.warning(
        "Querying the SBDB radial law of %d objects, one request at a time.",
        todo.sum(),
    )
    single = query_orb_by_desig(
        orb.loc[todo, "desig"],
        id_type="desig",
        drop_impacted=False,
        drop_unreliable=False,
        kind2bools=False,
        neo2bool=False,
        pha2bool=False,
        twobody2bool=False,
    ).reindex(columns=["desig", "soln_date", *law])
    found = orb.loc[todo, ["desig", "soln_date"]].join(
        single.set_index("desig"), on="desig", how="inner", rsuffix="_single"
    )
    same = found["soln_date"] == found["soln_date_single"]
    if not same.all():
        logger.warning(
            "SBDB has a different solution than the bulk table for %s, so their "
            "radial law is left empty.",
            list(found.loc[~same, "desig"]),
        )
    found = found[same]
    orb.loc[found.index, law] = (
        found[law].fillna(SBDB_DEFAULT_RADIAL_LAW).to_numpy(dtype=float)
    )
    return orb


def _fetch_orb_sbdb(
    output=None,
    update_output=False,
    fields=None,
    drop_impacted=True,
    drop_unreliable=True,
    kind2bools=True,
    neo2bool=True,
    pha2bool=True,
    twobody2bool=True,
    cols2kete=True,
    engine="auto",
    compression="snappy",
    strict_column_match=False,
    filters=None,
):
    """Fetch the orbit data from JPL SBDB and save it to a parquet file.

    Parameters
    ----------
    """
    float_cols = list(KETE_SBDB2KETECOLS.values())[:-1] + [
        "epoch",
        "H",
        "G",
        "M1",
        "M2",
        "K1",
        "K2",
        "PC",
        "A1",
        "A2",
        "A3",
        "DT",
    ]

    if fields is None:
        fields = KETE_SBDB_MINIMUM_FIELDS
    elif isinstance(fields, list):
        fields = tuple(fields)  # Ensure fields is a tuple for consistency
    # else: (str), leave as is

    if not output.exists():
        # Default setting similar to kete.horizons.fetch_known_orbit_data:
        q = SBDBQuery(fields=fields, full_prec=True, sb_xfrag=True)
        orb = q.query(
            kind2bools=kind2bools,
            neo2bool=neo2bool,
            pha2bool=pha2bool,
            twobody2bool=twobody2bool,
            drop_impacted=drop_impacted,
            drop_unreliable=drop_unreliable,
            cols2kete=cols2kete,
        )

        # Convert the columns to the appropriate dtypes
        for col in float_cols:
            if col in orb.columns:
                orb[col] = orb[col].astype(float)

        orb = _add_radial_law(orb)
        orb.to_parquet(str(output), engine=engine, compression=compression)
        # TODO: Do we need full freedom for all the args for `to_parquet`?

    # File exists, but the user wants to update it
    elif update_output:
        orb = pd.read_parquet(str(output), engine=engine)
        # Read the original parquet file
        latest_date = orb["soln_date"].max()[:10]  # YYYY-MM-DD in PST
        # === Query 1: pdes - to check any deleted entries
        _pdes = SBDBQuery(fields=["pdes"], full_prec=False, sb_xfrag=True).query()
        # Drop entries in orb that are not in the latest pdes list (deleted objects)
        orb = orb[orb["desig"].isin(_pdes["pdes"])]

        # === Query 2: all fields - use "soln_date" to check any new entries
        q_new = SBDBQuery(
            fields=fields,
            full_prec=True,
            sb_xfrag=True,
            sb_cdata='{"AND":["soln_date|GE|' + latest_date + '"]}',
        )

        # Just in case, apply post-processing to original orb:
        orb = cols2bools_sbdb(
            orb,
            kind2bools=kind2bools,
            neo2bool=neo2bool,
            pha2bool=pha2bool,
            twobody2bool=twobody2bool,
        )
        orb = sanitize_sbdb(
            orb, drop_impacted=drop_impacted, drop_unreliable=drop_unreliable
        )
        # A table saved with the radial-law columns already has kete names, and
        # its "n" is the radial-law exponent, not the SBDB mean motion.
        if cols2kete and "alpha" not in orb.columns:
            orb = orb.rename(columns=KETE_SBDB2KETECOLS)

        if strict_column_match:
            # If q_new.fields is not equal to orb.columns (DataFrame), except for
            # kete-mapping and radial-law columns, raise an error:
            cols_new = set(q_new.fields) - set(KETE_SBDB2KETECOLS.keys())
            cols_old = (
                set(orb.columns)
                - set(KETE_SBDB2KETECOLS.values())
                - set(SBDB_DEFAULT_RADIAL_LAW)
            )
            if cols_new != cols_old:
                raise ValueError(
                    "The fields in the new query do not match the existing DataFrame "
                    + f"columns.\n Former: {cols_old}\n Latter: {cols_new}\n"
                    + "Please ensure the fields are consistent."
                )

        new_orb = q_new.query(
            kind2bools=kind2bools,
            neo2bool=neo2bool,
            pha2bool=pha2bool,
            twobody2bool=twobody2bool,
            drop_impacted=False,
            drop_unreliable=False,
            cols2kete=True,
        )
        # The query returns again the rows of the latest stored day. A row with
        # the same soln_date keeps its stored radial law.
        law = list(SBDB_DEFAULT_RADIAL_LAW)
        new_orb = new_orb.merge(
            orb.reindex(columns=["desig", "soln_date", *law]),
            on=["desig", "soln_date"],
            how="left",
        )
        # Drop every changed designation from the old catalog before the new
        # rows are filtered, so a rejected new row also removes its old row.
        orb = orb[~orb["desig"].isin(new_orb["desig"])]
        new_orb = sanitize_sbdb(
            new_orb, drop_impacted=drop_impacted, drop_unreliable=drop_unreliable
        )

        # === Append new entries to the existing DataFrame
        orb = pd.concat([orb, new_orb], ignore_index=True).drop_duplicates(
            subset="desig", keep="last"
        )

        # After concat, object-dtype boolean columns may contain mixed
        # bool (True/False) and str ("True"/"False"/"T"/"Y") values.
        # pd.Series.astype(bool) is WRONG here because bool("False") == True.
        # Instead, map known truthy string representations explicitly.
        _truthy = {True, "True", "T", "Y", "true", "t", "y", 1}
        for col in ["two_body", "neo", "pha", "is_comet", "has_number"]:
            if col in orb.columns and orb[col].dtype == object:
                orb[col] = orb[col].isin(_truthy)

        orb = _add_radial_law(orb)

        # Save the updated DataFrame to the parquet file (overwriting the old one).
        # Write a temporary file first, so a failed write keeps the old file.
        fd, tmp_path = tempfile.mkstemp(
            dir=output.parent, prefix=f".{output.name}.", suffix=".tmp"
        )
        os.close(fd)
        try:
            orb.to_parquet(tmp_path, engine=engine, compression=compression)
            os.replace(tmp_path, output)
        except BaseException:
            Path(tmp_path).unlink(missing_ok=True)
            raise

    # Finally, read and return the DataFrame for consistency
    if isinstance(
        filters,
        (str, pqfilt.FilterExpr, pqfilt.AndExpr, pqfilt.OrExpr, pqfilt.NotExpr),
    ):
        orb = pqfilt.read(str(output), filters=filters)
    else:
        # Backward compatible pyarrow filter list
        orb = pd.read_parquet(str(output), engine=engine, filters=filters)

    # Convert the columns to the appropriate dtypes
    for col in float_cols:
        if col in orb.columns:
            orb[col] = orb[col].astype(float)

    return orb
