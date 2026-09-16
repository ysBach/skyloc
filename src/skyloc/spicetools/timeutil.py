"""Time conversion utilities bridging Astropy and SPICE.

Converts time values through Astropy's ``Time`` to SPICE ephemeris time
(ET, equivalent to TDB), optionally returning ctypes-wrapped values for
direct use with the ctypes-based SPICE wrappers in :mod:`.fastfunc`.
"""

import ctypes

import numpy as np
from astropy.time import Time

from ..consts import S_PER_DAY

#: JD(TDB) of the J2000 epoch.
JD_J2000_TDB = 2451545.0
J2000_TDB = Time(JD_J2000_TDB, format="jd", scale="tdb")


def times2et(times, return_c: bool = False, **kwargs):
    """Convert time to ET (seconds past J2000 TDB).

    Parameters
    ----------
    times : str, list
        Time values that will be passed to ``~astropy.time.Time`` function.

    return_c : bool, optional
        If `True`, return an additional ET values as a list of ctypes.c_double.

    **kwargs : dict
        Additional arguments for ``~astropy.time.Time`` function.

    Returns
    -------
    times : astropy.time.Time
        Time object.

    ets : list
        List of ET values (seconds past J2000 TDB, as used by SPICE).

    ets_c : list
        List of ET values as ``ctypes.c_double``.
        Returned only if `return_c` is `True`.

    Notes
    -----
    Time-scale conversion uses Astropy/ERFA and does not require a loaded
    SPICE leap-seconds kernel. Its UTC-to-TDB model can differ from SPICE's
    model by tens of microseconds. TDB inputs retain their time scale and
    sub-millisecond precision.
    """
    times = Time(np.atleast_1d(times), **kwargs)

    # Two-part time subtraction preserves precision without formatting or
    # subtracting large Julian dates as ordinary floats.
    ets = np.asarray((times.tdb - J2000_TDB).to_value("sec"), dtype=float).tolist()
    if return_c:
        ets_c = [ctypes.c_double(_et) for _et in ets]
        return times, ets, ets_c
    return times, ets


def jd_tdb2et(jd_tdb):
    """JD(TDB) -> ET (TDB seconds past J2000), cheap and vectorized.

    Use for values already known to be JD(TDB) in inner loops; for arbitrary
    time inputs or scales use `times2et`. Float64 JD limits precision to
    ~40 us.
    """
    return (np.asarray(jd_tdb, dtype=np.float64) - JD_J2000_TDB) * S_PER_DAY


def et2jd_tdb(et):
    """ET (TDB seconds past J2000) -> JD(TDB), cheap and vectorized."""
    return np.asarray(et, dtype=np.float64) / S_PER_DAY + JD_J2000_TDB
