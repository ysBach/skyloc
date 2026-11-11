"""Check comparison conversion for user-selected Horizons quantities."""

import numpy as np
import pytest
from astropy import units as u
from astropy.table import MaskedColumn, Table

from skyloc.jplhorizons import _horizons_ephemerides_to_compare


@pytest.mark.parametrize(
    "rate_columns", [(), ("RA_rate",), ("DEC_rate",), ("RA_rate", "DEC_rate")]
)
def test_selected_quantities_convert_only_available_rates(rate_columns: tuple) -> None:
    """Convert available angular rates without requiring unrequested fields."""
    raw = Table()
    raw["datetime_jd"] = [2461333.5, 2461334.5] * u.day
    raw["RA"] = [359.8, 0.2] * u.deg
    raw["DEC"] = [-10.0, -9.0] * u.deg
    raw["alpha_true"] = [15.0, 16.0] * u.deg
    raw["sunTargetPA"] = [350.0, 10.0] * u.deg
    for name in rate_columns:
        raw[name] = MaskedColumn(
            [60.0, 120.0], mask=[False, True], unit=u.arcsec / u.hour
        )

    converted = _horizons_ephemerides_to_compare(raw)

    np.testing.assert_array_equal(converted["ra"], [359.8, 0.2])
    np.testing.assert_array_equal(converted["dec"], [-10.0, -9.0])
    np.testing.assert_array_equal(converted["alpha"], [15.0, 16.0])
    np.testing.assert_array_equal(converted["sun_target_pa"], [-10.0, 10.0])
    for name in rate_columns:
        normalized_name = {"RA_rate": "racosdec_rate", "DEC_rate": "dec_rate"}[name]
        np.testing.assert_array_equal(converted[normalized_name], [1.0, np.nan])
