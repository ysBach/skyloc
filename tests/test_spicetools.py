"""Time precision and SPICE error handling contracts."""

import ctypes

import numpy as np
import pytest
import spiceypy as sp
from astropy.time import Time

from skyloc.spicetools.fastfunc import spkcvo, spkgps
from skyloc.spicetools.timeutil import times2et
from skyloc.spicetools.typeutil import str2char_p


def test_tdb_epoch_and_submillisecond_precision() -> None:
    times, ets, c_ets = times2et(
        ["2000-01-01T12:00:00", "2000-01-01T12:00:00.000123"],
        scale="tdb",
        return_c=True,
    )
    assert times.scale == "tdb"
    np.testing.assert_allclose(ets, [0.0, 0.000123], rtol=0, atol=1e-11)
    assert all(isinstance(et, ctypes.c_double) for et in c_ets)
    assert [et.value for et in c_ets] == ets


@pytest.mark.parametrize("scale", ["utc", "tai", "tt", "tdb", "tcg", "tcb"])
def test_equivalent_time_scales_give_same_et(scale: str) -> None:
    instant = Time("2024-01-01T00:00:00", scale="utc")
    np.testing.assert_array_equal(
        times2et(getattr(instant, scale))[1], times2et(instant)[1]
    )


def test_leap_second_preserves_elapsed_seconds() -> None:
    _, ets = times2et(
        ["2016-12-31T23:59:59", "2016-12-31T23:59:60", "2017-01-01T00:00:00"],
        scale="utc",
    )
    np.testing.assert_allclose(np.diff(ets), [1.0, 1.0], rtol=0, atol=1e-7)


@pytest.mark.parametrize("dummy_lt", [False, True])
def test_spkgps_raises_and_recovers(dummy_lt: bool) -> None:
    with sp.KernelPool([]):
        query = spkgps("J2000", 0, dummy_lt=dummy_lt)
        with pytest.raises(sp.utils.exceptions.SpiceyError):
            query(ctypes.c_int(-999999), ctypes.c_double(0))
        assert not sp.failed()
        result = query(ctypes.c_int(0), ctypes.c_double(0))
        if dummy_lt:
            np.testing.assert_array_equal(result, np.zeros(3))
        else:
            np.testing.assert_array_equal(result[0], np.zeros(3))
            assert result[1] == 0


@pytest.mark.parametrize("dummy_lt", [False, True])
def test_spkcvo_raises_and_recovers(dummy_lt: bool) -> None:
    with sp.KernelPool([]):
        query = spkcvo("J2000", "OBSERVER", "NONE", "0", "J2000", dummy_lt=dummy_lt)
        state = sp.stypes.to_double_vector([0.0] * 6)
        with pytest.raises(sp.utils.exceptions.SpiceyError):
            query(str2char_p("-999999"), state, ctypes.c_double(0))
        assert not sp.failed()
        result = query(str2char_p("0"), state, ctypes.c_double(0))
        if dummy_lt:
            np.testing.assert_array_equal(result, np.zeros(6))
        else:
            np.testing.assert_array_equal(result[0], np.zeros(6))
            assert result[1] == 0
