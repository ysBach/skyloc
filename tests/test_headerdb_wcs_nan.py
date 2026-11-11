"""Tests for missing values in header database WCS columns."""

import numpy as np
import pandas as pd

from skyloc.ioutils.headerdb import HeaderDBBase


def test_wcs_omits_nan_from_partially_populated_header() -> None:
    """WCS headers omit a NaN card while retaining other values in that row."""
    received_headers: list[dict[str, object]] = []

    class CapturingWCS:
        def __init__(self, header: dict[str, object]) -> None:
            received_headers.append(header)

    headers = pd.DataFrame({"obs_id": [1], "CRVAL1": [12.5], "CRVAL2": [np.nan]})
    header_db = HeaderDBBase(headers, wcs_keys=["CRVAL1", "CRVAL2"])

    result = header_db.wcs(wcs_class=CapturingWCS, id_col="obs_id")

    assert result[1] is not None
    assert received_headers == [{"CRVAL1": 12.5}]


def test_wcs_skips_failed_headers_and_missing_group_identifiers() -> None:
    """One invalid row does not remove WCS objects for valid observations."""

    class RejectingWCS:
        def __init__(self, header: dict[str, object]) -> None:
            if header["CRVAL1"] < 0:
                raise ValueError("invalid test header")

    headers = pd.DataFrame(
        {
            "obs_id": [1, 2, 3, np.nan],
            "detector": [1, 1, np.nan, 1],
            "CRVAL1": [12.5, -1.0, 20.0, 30.0],
        }
    )
    db = HeaderDBBase(headers, wcs_keys=["CRVAL1"])
    result = db.wcs(wcs_class=RejectingWCS, id_col="obs_id", group_col="detector")
    assert list(result) == [1]
    assert isinstance(result[1][1], RejectingWCS)
