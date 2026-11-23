import base64
import logging
from pathlib import Path
from urllib import request

import numpy as np
import requests
from astropy import constants as c
from astropy import units as u
from astropy.table import Table, vstack

from .configs import HORIZONS_DEPOCHS, PKG_PATH
from .geometry import wrap180
from .keteutils import is_spk_loaded, parse_frame
from .keteutils._kete_import import kete, require_kete
from .utils import tdb2utc

logger = logging.getLogger(__name__)


# Raw Horizons ephemeris column -> skyloc normalized column name.
HORIZONS_RAW_TO_NORMALIZED = {
    "datetime_jd": "jd_utc",
    "RA": "ra",
    "DEC": "dec",
    "alpha_true": "alpha",
    "RA_rate": "racosdec_rate",
    "DEC_rate": "dec_rate",
    "r": "r_hel",
    "delta": "r_obs",
    "EclLon": "hel_ecl_lon",
    "EclLat": "hel_ecl_lat",
    "ObsEclLon": "obs_ecl_lon",
    "ObsEclLat": "obs_ecl_lat",
    "GlxLon": "glx_lon",
    "GlxLat": "glx_lat",
    "V": "vmag",
    "Tmag": "Tmag",
    "Nmag": "Nmag",
    "Sky_motion": "sky_motion",
    "Sky_mot_PA": "sky_motion_pa",
    "sunTargetPA": "sun_target_pa",
}


def _horizons_ephemerides_to_compare(eph):
    """Convert a Horizons ephemerides table to skyloc's comparison schema."""
    colmaps = HORIZONS_RAW_TO_NORMALIZED
    eph2compare = eph.to_pandas()
    eph2compare = eph2compare.loc[
        :, eph2compare.columns.isin(["datetime_jd"] + list(colmaps.keys()))
    ]
    eph2compare = eph2compare.rename(columns=colmaps)
    for rate_column in ("racosdec_rate", "dec_rate"):
        if rate_column in eph2compare.columns:
            eph2compare[rate_column] /= 60  # arcsec/h to arcsec/min

    if "sun_target_pa" in eph2compare.columns:
        # Horizons delivers sunTargetPA in [0, 360). Wrap to [-180, 180) to
        # match skyloc's signed East-of-North convention.
        eph2compare["sun_target_pa"] = wrap180(eph2compare["sun_target_pa"])

    return eph2compare


__all__ = [
    "download_jpl_de",
    "HorizonsSPKQuery",
    "horizons_vector",
    "horizonsvec2ketestate",
    "horizons_quick",
]


def download_jpl_de(dename="de440s", output=None, overwrite=False):
    """Download JPL development ephemeris file (intended to be used one time).

    Parameters
    ----------
    dename : str, optional
        Name of the ephemeris file to download. Default is ``"de440s"``.
        See https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/ for available files.

    output : str, pathlib.Path, optional
        Name of the output file path. If not provided, it will be saved into
        this package's `kernels/` directory. Default is `None`.

    overwrite : bool, optional
        If `True`, overwrite the existing file if it exists. Default is
        `False`, i.e., not download any file but returns the path to the
        existing one.

    Returns
    -------
    output : pathlib.Path
        Path to the downloaded or existing ephemeris file.

    existed : bool
        `True` if the file already existed, `False` if it was downloaded.
    """
    if not dename.endswith(".bsp"):
        dename += ".bsp"

    if output is None:
        # output = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", dename)
        output = PKG_PATH / "kernels" / dename
    else:
        output = Path(output)

    if output.exists() and not overwrite:
        return output, True

    # Ensure the output directory exists
    output.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading %s...", dename)

    # Download the file
    url = f"https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/{dename}"
    response = request.urlopen(url)

    with open(output, "wb") as f:
        f.write(response.read())

    logger.info("Saved to %s", output)
    return output, False


class HorizonsSPKQuery:
    """Class to handle JPL Horizons SPK queries."""

    def __init__(self, command, start=None, stop=None, obj_data=False, output=None):
        """Get SPK query parameters for JPL Horizons.

        Parameters
        ----------
        command : str
            The ``COMMAND`` parameter in Horizons Query API. See the
            ``COMMAND`` Parameter section in this link for the details
            https://ssd-api.jpl.nasa.gov/doc/horizons.html#ephem_type
            For small bodies, it should generally be ending with a semicolon
            (``";"``), and in the format of one of these::
            - ``"<astnum>;"``, e.g., ``"99942;"``
            - ``"<name>;"`` (e.g., ``"Apophis;"``),
            - ``"DES=<des>;"`` (e.g., ``"DES=1999 AN10;"``).
            - ``"DES=<spkid>;"`` (e.g., ``"DES=20099942;"``).

        start, stop : str, optional
            Start and stop times of the query in ISO format. If not provided, the
            current time and one day later will be used (the default setting of
            Horizons API).

        obj_data : bool, optional
            If `True`, include object data in the SPK file.

        """
        self.base_url = (
            "https://ssd.jpl.nasa.gov/api/horizons.api?format=json&EPHEM_TYPE=SPK"
        )
        if not isinstance(command, str):
            raise TypeError("`command` must be str")

        self._params = {
            "COMMAND": f"'{command}'",
            "START_TIME": start,
            "STOP_TIME": stop,
            "OBJ_DATA": "YES" if obj_data else "NO",
        }

        self.output = output

    def query(self, decode=True):
        response = requests.get(self.base_url, params=self._params)
        self.url = response.url
        if not response.ok:
            raise ValueError(f"Query failed: {response.text}")

        data = response.json()
        if data["signature"]["version"] != "1.2":
            raise ValueError(
                f"Only ver 1.2 is supported but got {data['signature']['version']=}"
            )

        # If the request was valid...
        try:
            self.spk = data["spk"]
            if not self.spk.startswith("REFGL1NQ"):
                raise ValueError(
                    "Invalid SPK data: It does not start with REFGL1NQ (DAF/SPK)."
                )
            if decode:
                self.spk = base64.b64decode(self.spk)
        except KeyError:
            raise ValueError(f"The key 'spk' is not found in the response: {data}")

        if self.output is not None:
            with open(self.output, "wb" if decode else "w") as f:
                f.write(self.spk)
            logger.info("SPK written to %s", self.output)


def horizons_vector(
    epochs,
    obsid,
    location=None,
    id_type=None,
    depochs=HORIZONS_DEPOCHS,
    aberrations="geometric",
    refplane="ecliptic",
    spice_units=False,
    invert=False,
    return_arr=False,
    try_spice=False,
    spin=None,
    **kwargs,
):
    """Get the state vector from JPL Horizons ("vector query").

    Parameters
    ----------
    epochs : scalar, list-like, or dictionary
        A numeric TDB Julian date, a sequence of TDB Julian dates in the
        desired output order, or a dictionary defining a
        range of times and dates; the range dictionary has to be of the form
        {``'start'``: 'YYYY-MM-DD [HH:MM:SS]', ``'stop'``: 'YYYY-MM-DD
        [HH:MM:SS]', ``'step'``: 'n[y|d|m|s]'}. Epoch timescales should be TDB
        for vector queries. If `None`, Horizons uses the current time.
        If `obsid` and `location` are available as loaded SPK **and**
        `try_spice` is `True`, `epochs` must be in JD (units of days).

    obsid : str or dict
        Name, number, or designation of target object. Uses the same codes as
        JPL Horizons. Arbitrary topocentric coordinates can be added in a dict.
        The dict has to be of the form {``'lon'``: longitude in deg (East
        positive, West negative), ``'lat'``: latitude in deg (North positive,
        South negative), ``'elevation'``: elevation in km above the reference
        ellipsoid, [``'body'``: Horizons body ID of the central body; optional;
        if this value is not provided it is assumed that this location is on
        Earth]}.  Float values are assumed to have units of degrees and
        kilometers.

    location : str or dict, optional
        Center body name (for vector queries). Uses the same codes as JPL Horizons.
        If `None` (default), the Sun's center is used. Arbitrary topocentric
        coordinates for ephemerides queries can be provided in the format of a
        dictionary. The dictionary has to be of the form {``'lon'``: longitude
        (East positive, West negative), ``'lat'``: latitude (North positive,
        South negative), ``'elevation'``: elevation above the reference
        ellipsoid, [``'body'``: Horizons body ID of the central body; optional;
        if this value is not provided it is assumed that this location is on
        Earth]}. Float values are assumed to have units of degrees and
        kilometers.
        Some tips: Sun center is ``"@10"``.

    id_type : str, optional
        Controls Horizons's object selection for ``id``
        [HORIZONSDOC_SELECTION]_ . Options: ``'designation'`` (small body
        designation), ``'name'`` (asteroid or comet name), ``'asteroid_name'``,
        ``'comet_name'``, ``'smallbody'`` (asteroid and comet search), or
        `None``(first search search planets, natural satellites, spacecraft,
        and special cases, and if no matches, then search small bodies).

    depochs : int, optional
        Number of epochs in a chunk to use for the vector query. This is
        necessary to avoid "too long URI" errors when `epochs` is a large list.
        Default is `HORIZONS_DEPOCHS`.

    aberrations : {'geometric', 'astrometric', 'apparent'}, optional
        Aberrations to be accounted for.
        The local Kete shortcut always returns a geometric state.
        Use ``"astrometric"`` to include light-time correction and thus to compare
        kete results against Horizons.
        Default is ``'geometric'``.

    refplane : {'ecliptic', 'earth', 'body'}, optional
        Reference plane for all output quantities: ``'ecliptic'`` (ecliptic and
        mean equinox of reference epoch), ``'earth'`` (Earth mean equator and
        equinox of reference epoch), or ``'body'`` (body mean equator and node
        of date).
        Will be converted as {'ecliptic': 'Ecliptic', 'earth': 'Equatorial'}
        when `obsid` and `location` are available as loaded SPK **and**
        `try_spice` is `True`.

        Default is ``'ecliptic'``.

        See "Horizons Reference Frames" in the astroquery documentation for
        details.

    spice_units : bool, optional
        If `True`, the output table will be in SPICE units (km for distance and
        km/s for velocity.). Otherwise, use default JPL Horizons units (au for
        distance and au/day for velocity, as of writing).
        Default is `False`.

    invert : bool, optional
        If `True`, the position and velocity vectors will be inverted.
        Useful in this case: The user only has the TDB time at the observatory
        in space far from the NAIF object (e.g., Earth). Then the easiest way
        to query the state vector of the observatory is to query the vector
        **to** the geocenter and invert it. Default is `False`.

    return_arr : bool, optional
        If `True`, return the state vector components as two numpy arrays
        (position and velocity), on top of the full table. Default is `False`.

    try_spice : bool, optional
        If `True`, try local Kete kernels for named or numbered bodies at
        explicit Julian dates in the ecliptic or equatorial frame. An
        explicit `id_type`, a `location` other than `None`, ``"@..."`` or
        ``"500@..."``, or extra Horizons options select the remote service.
        Default is `False`.

    spin : `~skyloc.geometry.Pole` or `~skyloc.geometry.IAUSpin`, optional
        If provided, append sub-solar and sub-observer latitude columns. A
        complete `~skyloc.geometry.IAUSpin` also appends longitude columns
        and `dhour_obs` in degrees, using the frozen-Sun rotational convention
        of `~skyloc.geometry.calc_subpoints`.
        ``refplane="body"`` is not supported with spin geometry.

    **kwargs : dict, optional
        Additional keyword arguments to pass to
        `~astroquery.jplhorizons.Horizons.vectors`. See
        https://astroquery.readthedocs.io/en/latest/api/astroquery.jplhorizons.HorizonsClass.html#astroquery.jplhorizons.HorizonsClass.vectors

    Returns
    -------
    astropy.Table
        The JPL Horizons vector query result.

    pos : numpy.ndarray, optional
        The position vector in au or km, if `return_arr` is `True`.

    vel : numpy.ndarray, optional
        The velocity vector in au/day or km/s, if `return_arr` is `True`.
    """

    if spin is not None:
        if refplane == "body":
            raise ValueError('refplane="body" is not supported with spin geometry.')
        try:
            geometry_frame = {"ecliptic": "ecliptic", "earth": "equatorial"}[refplane]
        except KeyError as exc:
            raise ValueError(
                'spin geometry requires refplane="ecliptic" or "earth".'
            ) from exc

        from .geometry import IAUSpin, Pole

        if not isinstance(spin, (Pole, IAUSpin)):
            raise TypeError("spin must be a Pole or IAUSpin instance.")

    from astroquery.jplhorizons import Horizons

    explicit_jds = epochs is not None and not isinstance(epochs, (str, dict))
    if explicit_jds:
        epochs = np.atleast_1d(epochs)
    use_spice = False
    if (
        try_spice
        and kete is not None
        and explicit_jds
        and id_type is None
        and isinstance(obsid, str)
        # Horizons reads a bare "399" as an observatory site, not a body center.
        and (
            location is None
            or (isinstance(location, str) and location.startswith(("@", "500@")))
        )
        and refplane in ("earth", "ecliptic")
        and not kwargs
    ):
        is_loaded_obs, _obsid = is_spk_loaded(obsid)
        is_loaded_loc, _locid = is_spk_loaded("@10" if location is None else location)
        use_spice = is_loaded_obs and is_loaded_loc

    if use_spice:
        logger.debug("Using SPICE kernels for %s @ %s", obsid, location)
        # Do not query at all
        _frame = parse_frame({"ecliptic": "Ecliptic", "earth": "Equatorial"}[refplane])
        pos = []
        vel = []
        for _jd in epochs:
            _sta = kete.spice.get_state(_obsid, _jd, _locid, _frame)
            pos.append(_sta.pos)
            vel.append(_sta.vel)

        pos = np.array(pos) << u.au
        vel = np.array(vel) << u.au / u.day

        # Mimic Horizons query results (NOTE: Do we really have to....?)
        vecs = Table()
        vecs["datetime_jd"] = epochs << u.d
        vecs["targetname"] = obsid
        vecs["x"] = pos[:, 0]
        vecs["y"] = pos[:, 1]
        vecs["z"] = pos[:, 2]
        vecs["range"] = np.linalg.norm(pos, axis=1)
        vecs["vx"] = vel[:, 0]
        vecs["vy"] = vel[:, 1]
        vecs["vz"] = vel[:, 2]
        _dot_r_v = np.einsum("ij,ij->i", pos, vel)
        vecs["range_rate"] = _dot_r_v / vecs["range"]
        vecs["lighttime"] = (vecs["range"] / (c.c)).to(u.day)  # sec

        vecs["tdb_in"] = epochs  # input times

    else:
        horkw = dict(id=obsid, location=location, id_type=id_type)
        # if epochs is iterable, split it into chunks of size `depochs`.
        if not explicit_jds:
            obj = Horizons(epochs=epochs, **horkw)
            vecs = obj.vectors(aberrations=aberrations, refplane=refplane, **kwargs)
        else:
            vecs = []
            for i in range(0, len(epochs), depochs):
                _epochs = epochs[i : i + depochs]
                # Horizons returns each epoch list sorted, so restore the
                # input order.
                order = np.argsort(_epochs, kind="stable")
                obj = Horizons(epochs=_epochs[order], **horkw)
                vec = obj.vectors(aberrations=aberrations, refplane=refplane, **kwargs)
                vec = vec[np.argsort(order)]
                vec["tdb_in"] = _epochs
                # ^^^^^^^^^^^ add exact input values ("datetime_jd" may slightly differ)
                vecs.append(vec)
            vecs = vstack(vecs)

    if spice_units:
        # Convert to SPICE units (km and km/s)
        try:
            vecs["lighttime"] = vecs["lighttime"].to(u.s)
            for col in ("x", "y", "z", "range"):
                vecs[col] = vecs[col].to(u.km)
            for col in ("vx", "vy", "vz", "range_rate"):
                vecs[col] = vecs[col].to(u.km / u.s)
        except (ValueError, u.UnitConversionError) as e:
            raise ValueError(
                "Failed to convert units to SPICE (km and km/s). "
                "Check with `spice_units=False` to ensure the input is "
                "in the correct format, or if JPL output is correct."
            ) from e

    if spin is not None:
        from .geometry import calc_subpoints

        if "tdb_in" in vecs.colnames:
            subpoint_times = np.asarray(vecs["tdb_in"], dtype=float)
        else:
            datetime_jd = vecs["datetime_jd"]
            if getattr(datetime_jd, "unit", None) is None:
                subpoint_times = np.asarray(datetime_jd, dtype=float)
            else:
                subpoint_times = np.asarray(datetime_jd.to_value(u.day), dtype=float)
        sun_epochs = epochs
        sun_aberrations = aberrations
        if aberrations != "geometric" and not use_spice:
            # The vectors show the target at the reception epoch minus the
            # light time, so the spin and the Sun vector use that epoch.
            subpoint_times = subpoint_times - vecs["lighttime"].to(u.day).value
            sun_epochs = subpoint_times
            sun_aberrations = "geometric"
        sun_vecs = horizons_vector(
            epochs=sun_epochs,
            obsid=obsid,
            location="@10",
            id_type=id_type,
            depochs=depochs,
            aberrations=sun_aberrations,
            refplane=refplane,
            spice_units=spice_units,
            invert=False,
            return_arr=False,
            try_spice=try_spice,
            **kwargs,
        )

        def _position_array(table):
            return np.column_stack(
                [table[column].to(u.au).value for column in ("x", "y", "z")]
            )

        subpoints = calc_subpoints(
            object_to_sun=-_position_array(sun_vecs),
            object_to_observer=-_position_array(vecs),
            body=spin,
            times=subpoint_times,
            frame=geometry_frame,
        )
        for column, values in subpoints.items():
            vecs[column] = values

    if invert:
        # Invert position and velocity vectors
        for xyz in ("x", "y", "z"):
            vecs[xyz] = -vecs[xyz]
            vecs[f"v{xyz}"] = -vecs[f"v{xyz}"]

    if return_arr:
        pos = np.array([vecs["x"].value, vecs["y"].value, vecs["z"].value]).T
        vel = np.array([vecs["vx"].value, vecs["vy"].value, vecs["vz"].value]).T
        return vecs, pos, vel

    return vecs


@require_kete
def horizonsvec2ketestate(vec, desigs=None, frame=None, center_id=10, invert=False):
    """Convert JPL Horizons vector query result to `kete` state vector.

    **Requires kete**: This function needs kete to be installed.
    Install with: ``pip install skyloc[kete]``

    Parameters
    ----------
    vec : astropy.Table
        The JPL Horizons vector query result.

    desigs : list, optional
        A list of designations for the objects. If not provided, the
        ``targetname`` column in the vector query result will be used.
        Default is `None`.

    frame : `~kete.Frames`, str, optional
        The coordinate frame to use for the state vector. Default is
        `kete.Frames.Ecliptic`.

    center_id : int, optional
        The SPICE kernel ID which defines the central reference point, defaults
        to the Sun (``10``).

    invert : bool, optional
        If `True`, the position and velocity vectors will be inverted.
        Useful in this case: The user only has the TDB time at the observatory
        in space far from the NAIF object (e.g., Earth). Then the easiest way
        to query the state vector of the observatory is to query the vector
        **to** the geocenter and invert it. Default is `False`.

    Returns
    -------
    states : list of `~kete.State`
        One state per vector row.
    """
    frame = kete.Frames.Ecliptic if frame is None else parse_frame(frame)
    if desigs is None:
        desigs = vec["targetname"]
    # Convert to Kete State objects
    pos = np.stack([vec[c].to("au").value for c in ("x", "y", "z")], axis=-1)
    vel = np.stack([vec[c].to("au/day").value for c in ("vx", "vy", "vz")], axis=-1)

    if invert:
        pos = -pos
        vel = -vel

    epochs = vec["tdb_in"] if "tdb_in" in vec.colnames else vec["datetime_jd"]
    return [
        kete.State(
            desig=d,
            jd=t,
            pos=kete.Vector(p, frame=frame),
            vel=kete.Vector(v, frame=frame),
            center_id=center_id,
        )
        for d, p, v, t in zip(desigs, pos, vel, epochs)
    ]


def horizons_quick(
    objid,
    epochs,
    depochs=HORIZONS_DEPOCHS,
    location="500",
    in_tdb=False,
    auto_choose_recordnum=False,
    **kwargs,
):
    """Quick query for the object ID from JPL Horizons to compare with kete.

    Parameters
    ----------
    objid : str
        The object ID to be queried.

    epochs : list-like or dict
        The epochs to be queried. Can be:

        - **list-like**: A sequence of JD values.
        - **dict**: A range specification with keys ``'start'``, ``'stop'``,
          and ``'step'``, e.g.,
          ``{'start': '2025-01-01', 'stop': '2026-01-01', 'step': '1d'}``.
          When a dict is provided, chunking (``depochs``) is bypassed and
          the dict is passed directly to
          `~astroquery.jplhorizons.Horizons`.

    depochs : int, optional
        Number of epochs in a chunk to use for the query. This is necessary
        to avoid "too long URI" errors when `epochs` is a large list.
        Ignored when `epochs` is a dict.
        Default is `HORIZONS_DEPOCHS`.

    location : str, optional
        The location of the observer. Default is ``"500"``.

    in_tdb : bool, optional
        If `True`, the input epochs are in TDB.
        If `False`` (default), the input epochs are in **UTC**.

        .. note::
           The default is ``False`` (UTC). If your epochs are
           in TDB (e.g., JD values from kete), set ``in_tdb=True``
           explicitly.

        For dict epochs with ``in_tdb=True``, the ``'start'`` and ``'stop'``
        values are parsed as TDB and converted to UTC ISO strings before
        querying.

    auto_choose_recordnum : bool, optional
        If `True` and the query returns ambiguous results (e.g., for comets with
        multiple apparitions), automatically interpret the error message to
        select the record with the most recent epoch year (or largest Record #
        if years are identical). Default is `False`.

    **kwargs : dict, optional
        Additional keyword arguments to pass to
        `~astroquery.jplhorizons.Horizons.ephemerides`. See
        https://astroquery.readthedocs.io/en/latest/api/astroquery.jplhorizons.HorizonsClass.html#astroquery.jplhorizons.HorizonsClass.ephemerides
    """
    from astroquery.jplhorizons import Horizons

    def _query_ephemerides(obj):
        """Run ephemerides query with optional ambiguity resolution."""
        try:
            return obj.ephemerides(
                extra_precision=True,
                **kwargs,
            )
        except ValueError as e:
            if not auto_choose_recordnum:
                raise

            msg = str(e)
            if "Ambiguous target name" not in msg:
                raise

            logger.warning(
                f"Ambiguous target name for '{objid}'. "
                "Attempting to resolve by choosing the most recent record..."
            )

            lines = msg.splitlines()
            records = []
            for line in lines:
                parts = line.split()
                if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
                    rec_num = int(parts[0])
                    epoch_yr = int(parts[1])
                    records.append((epoch_yr, rec_num, parts[0]))

            if not records:
                logger.error(
                    "Could not parse ambiguous record list from error message."
                )
                raise

            records.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best_rec = records[0]
            new_id = best_rec[2]

            logger.info(
                f"Resolved ambiguity for '{objid}': "
                f"Selected Record #{new_id} (Epoch-yr {best_rec[0]})"
            )

            new_obj = Horizons(id=new_id, location=location, epochs=obj.epochs)
            return new_obj.ephemerides(
                extra_precision=True,
                **kwargs,
            )

    if isinstance(epochs, dict):
        # Range-based query: {'start': ..., 'stop': ..., 'step': ...}
        if in_tdb:
            epochs = dict(epochs)  # copy to avoid mutating caller's dict
            epochs["start"] = tdb2utc(epochs["start"]).iso
            epochs["stop"] = tdb2utc(epochs["stop"]).iso

        obj = Horizons(id=objid, location=location, epochs=epochs)
        eph = _query_ephemerides(obj)
    else:
        # List-based JDs
        if in_tdb:
            epochs = tdb2utc(epochs).jd

        eph = []
        for i in range(0, len(epochs), depochs):
            _epochs = epochs[i : i + depochs]
            obj = Horizons(id=objid, location=location, epochs=_epochs)
            eph.append(_query_ephemerides(obj))
        eph = vstack(eph)

    return eph, _horizons_ephemerides_to_compare(eph)
