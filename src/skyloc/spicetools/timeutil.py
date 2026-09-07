"""Time conversion utilities bridging Astropy and SPICE.

Converts time values through Astropy's ``Time`` to SPICE ephemeris time
(ET, equivalent to TDB), optionally returning ctypes-wrapped values for
direct use with the ctypes-based SPICE wrappers in :mod:`.fastfunc`.
"""

import ctypes

import numpy as np
from astropy.time import Time

J2000_TDB = Time(2451545.0, format="jd", scale="tdb")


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
