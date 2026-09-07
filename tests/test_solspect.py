"""Verify solar-spectrum interpolation, units, and independent results."""

from __future__ import annotations

import hashlib
import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
from astropy import units as u
from astropy.table import QTable

from skyloc import get_solspect, solspect, solspect_addcols


@pytest.fixture
def linear_spectrum() -> QTable:
    """Return a spectrum with flux equal to twice wavelength plus one."""
    return QTable(
        [[1.0, 2.0, 3.0, 4.0], [3.0, 5.0, 7.0, 9.0]],
        names=["wl", "flam"],
        units=[u.um, u.W / u.m**2 / u.um],
        meta={"provenance": {"source": "synthetic"}},
    )


@pytest.fixture(scope="module")
def tsis_samples() -> np.ndarray:
    """Read all stored TSIS columns independently of the spectrum loader."""
    return np.column_stack(
        pq.read_table(
            Path(solspect.__file__).parent / "data" / "tsis1_hsrs_p1nm.parquet"
        ).columns
    )


@pytest.fixture(
    scope="module",
    params=[
        ("astm", "astm_e490"),
        ("tsis", "tsis1_hsrs_p1nm"),
        ("tsis_full", "tsis1_hsrs_binned_fs"),
    ],
)
def bundled_samples(request: pytest.FixtureRequest) -> tuple[str, np.ndarray, dict]:
    """Read each reference and its provenance without using the public getter."""
    source, product = request.param
    data_dir = Path(solspect.__file__).parent / "data"
    metadata = json.loads((data_dir / f"{product}.json").read_text())
    return (
        source,
        np.column_stack(pq.read_table(data_dir / metadata["packaged_file"]).columns),
        metadata,
    )


def test_bundled_snapshot_matches_provenance(
    bundled_samples: tuple[str, np.ndarray, dict],
) -> None:
    """Stored bytes, float64 values, units, and metadata match the snapshot record."""
    _, samples, metadata = bundled_samples
    path = Path(solspect.__file__).parent / "data" / metadata["packaged_file"]
    stored = QTable.read(path, format="parquet")

    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata["packaged_sha256"]
    assert path.stat().st_size == metadata["packaged_bytes"]
    assert samples.dtype == np.dtype("float64")
    assert (
        hashlib.sha256(np.asarray(samples, dtype="<f8").tobytes(order="C")).hexdigest()
        == metadata["numeric_sha256"]
    )
    assert samples.shape == (metadata["rows"], len(metadata["columns"]))
    assert np.all(np.isfinite(samples))
    assert np.all(samples >= 0)
    assert np.all(np.diff(samples[:, 0]) > 0)
    assert stored.colnames == metadata["parquet_columns"]
    assert stored.meta == metadata["table_metadata"]
    for name, unit in zip(stored.colnames, metadata["parquet_units"]):
        assert stored[name].unit == u.Unit(unit)
    np.testing.assert_allclose(
        stored["wl"][[0, -1]].to_value(u.nm), metadata["wavelength_range_nm"]
    )
    if "sampling_interval_nm" in metadata:
        np.testing.assert_allclose(
            np.diff(stored["wl"].to_value(u.nm)), metadata["sampling_interval_nm"]
        )
    if "bandwidth" in stored.colnames:
        np.testing.assert_allclose(
            stored["bandwidth"].to_value(u.nm), metadata["spectral_resolution_nm"]
        )


@pytest.mark.parametrize("add_fnu", [False, True])
@pytest.mark.parametrize("add_abmag", [False, True])
def test_bundled_native_values_and_units(
    bundled_samples: tuple[str, np.ndarray, dict], add_fnu: bool, add_abmag: bool
) -> None:
    """Native samples keep their precision and add only selected derived columns."""
    source, samples, metadata = bundled_samples
    wl = samples[:, 0] * u.Unit(metadata["parquet_units"][0])
    flam = samples[:, 1] * u.Unit(metadata["parquet_units"][1])
    result = get_solspect(source=source, add_fnu=add_fnu, add_abmag=add_abmag)

    extras = {"astm": [], "tsis": ["dflam", "bandwidth"], "tsis_full": ["dflam"]}[
        source
    ]
    assert result.colnames == (
        ["wl", "flam", *extras]
        + (["fnu"] if add_fnu else [])
        + (["ABmag"] if add_abmag else [])
    )
    assert result["wl"].unit == u.um
    assert result["flam"].unit == u.W / u.m**2 / u.um
    np.testing.assert_array_equal(result["wl"].value, wl.to_value(u.um))
    np.testing.assert_array_equal(
        result["flam"].value, flam.to_value(result["flam"].unit)
    )
    assert result.meta == metadata["table_metadata"]
    assert result.meta["reference_distance_au"] == 1.0
    if add_fnu or add_abmag:
        expected_fnu = flam.to_value(u.Jy, equivalencies=u.spectral_density(wl))
        if add_fnu:
            np.testing.assert_allclose(result["fnu"].to_value(u.Jy), expected_fnu)
        if add_abmag:
            np.testing.assert_allclose(
                result["ABmag"].to_value(u.mag), -2.5 * np.log10(expected_fnu / 3631)
            )


def test_tsis_interpolation_uses_original_brackets(tsis_samples: np.ndarray) -> None:
    """TSIS interpolation preserves endpoints, query order, and spectral details."""
    knots = [0.6000125, 2.729975, 0.202, 0.6000125]
    raw_pair = tsis_samples[np.isin(tsis_samples[:, 0], [600, 600.025]), 1]
    assert raw_pair.size == 2
    result = get_solspect(knots, source="tsis")

    np.testing.assert_array_equal(result["wl"].value, knots)
    np.testing.assert_allclose(
        result["flam"].value,
        1000
        * np.array(
            [raw_pair.mean(), tsis_samples[-1, 1], tsis_samples[0, 1], raw_pair.mean()]
        ),
    )
    assert result.meta["source_spectral_resolution_nm"] == 0.1
    assert "spectral_resolution_nm" not in result.meta
    native = get_solspect(source="tsis")
    reused = get_solspect(knots, table=native)
    assert result.meta == reused.meta
    for name in result.colnames:
        np.testing.assert_array_equal(result[name], reused[name])


@pytest.mark.parametrize("add_fnu, add_abmag", [(False, False), (True, True)])
@pytest.mark.parametrize("cols2drop", [(), "bandwidth", ("dflam", "bandwidth")])
def test_bundled_extra_columns_match_stored_values(
    bundled_samples: tuple[str, np.ndarray, dict],
    add_fnu: bool,
    add_abmag: bool,
    cols2drop: str | tuple[str, ...],
) -> None:
    """Selected extras preserve native values and normalize their physical units."""
    source, samples, metadata = bundled_samples
    extras = {"astm": (), "tsis": ("dflam", "bandwidth"), "tsis_full": ("dflam",)}[
        source
    ]
    extras = tuple(name for name in extras if name not in cols2drop)
    result = get_solspect(
        source=source,
        cols2drop=cols2drop,
        add_fnu=add_fnu,
        add_abmag=add_abmag,
    )

    assert result.colnames == (
        ["wl", "flam", *extras]
        + (["fnu"] if add_fnu else [])
        + (["ABmag"] if add_abmag else [])
    )
    for name in extras:
        stored_name = "uncertainty" if name == "dflam" else name
        index = metadata["parquet_columns"].index(stored_name)
        unit = u.W / u.m**2 / u.um if name == "dflam" else u.um
        expected = (samples[:, index] * u.Unit(metadata["parquet_units"][index])).to(
            unit
        )
        assert result[name].unit == unit
        np.testing.assert_array_equal(result[name].value, expected.value)
    assert result.meta == metadata["table_metadata"]


@pytest.mark.parametrize("source", ["tsis", "tsis_full"])
def test_bundled_uncertainty_interpolation_can_reuse_table(source: str) -> None:
    """The conservative bound agrees for bundled and reused native uncertainty."""
    native = get_solspect(source=source, cols2drop="bandwidth")
    knots = [0.6000125, 1.0, 0.6000125]
    result = get_solspect(knots, source=source, cols2drop="bandwidth")
    reused = get_solspect(knots, table=native, cols2drop="bandwidth")

    np.testing.assert_allclose(
        result["dflam"].value,
        np.interp(knots, native["wl"].value, native["dflam"].value),
    )
    for name in result.colnames:
        np.testing.assert_array_equal(result[name], reused[name])
    assert result.meta["dflam_propagation"] == "upper_bound"


def test_uncertainty_upper_bound_and_bandwidth_log(
    linear_spectrum: QTable, caplog: pytest.LogCaptureFixture
) -> None:
    """The default fully correlated errors retain the upper bound; bandwidth is logged."""
    linear_spectrum["dflam"] = [0.002] * 4 * u.W / u.m**2 / u.nm
    linear_spectrum["bandwidth"] = [100, 200, 300, 400] * u.nm
    with caplog.at_level(logging.INFO, logger="skyloc.solspect"):
        result = get_solspect([1, 1.5, 4, 1.5], table=linear_spectrum)

    np.testing.assert_allclose(result["dflam"].value, [2, 2, 2, 2], rtol=1e-15)
    assert result.colnames == ["wl", "flam", "dflam", "fnu", "ABmag"]
    assert result.meta["dflam_propagation"] == "upper_bound"
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.INFO
    assert "Dropped bandwidth" in caplog.records[0].message
    np.testing.assert_array_equal(
        linear_spectrum["bandwidth"].value, [100, 200, 300, 400]
    )


@pytest.mark.parametrize("rho", [-1.0, -0.5, 0.0, 0.5, 1.0])
def test_uncertainty_propagates_neighbor_covariance(
    linear_spectrum: QTable, rho: float
) -> None:
    """Midpoint uncertainty includes covariance, including perfect anticorrelation."""
    linear_spectrum["dflam"] = [2, 4, 6, 8] * linear_spectrum["flam"].unit
    result = get_solspect([1, 1.5, 4, 1.5], table=linear_spectrum, dflam_rho=rho)

    expected = np.sqrt(5 + 4 * rho)
    np.testing.assert_allclose(result["dflam"].value, [2, expected, 8, expected])
    assert result.meta["dflam_propagation"] == (
        "upper_bound" if rho == 1 else "neighbor_correlation"
    )


@pytest.mark.parametrize("rho", [1.0, [1.0, 1.0, 1.0]])
def test_default_uncertainty_matches_full_correlation(
    linear_spectrum: QTable, rho: float | list[float]
) -> None:
    """Default, scalar, and interval-wise full correlation give the same bound."""
    linear_spectrum["dflam"] = [2, 4, 6, 8] * linear_spectrum["flam"].unit
    default = get_solspect([1.5, 2.75], table=linear_spectrum)
    explicit = get_solspect([1.5, 2.75], table=linear_spectrum, dflam_rho=rho)

    np.testing.assert_array_equal(default["dflam"], explicit["dflam"])
    assert default.meta == explicit.meta
    assert default.meta["dflam_propagation"] == "upper_bound"


def test_uncertainty_uses_interval_correlations_on_nonuniform_grid(
    linear_spectrum: QTable,
) -> None:
    """Each query uses its physical interpolation weights and interval correlation."""
    linear_spectrum["wl"] = [1000, 3000, 4000, 10000] * u.nm
    linear_spectrum["dflam"] = [0.002, 0.004, 0.006, 0.008] * u.W / u.m**2 / u.nm
    result = get_solspect(
        [7, 1, 3.5, 1.5, 10, 7] * u.um,
        table=linear_spectrum,
        dflam_rho=[0, -0.5, 0.5],
    )

    np.testing.assert_allclose(
        result["dflam"].value,
        [np.sqrt(37), 2, np.sqrt(7), np.sqrt(3.25), 8, np.sqrt(37)],
    )


def test_uncertainty_at_exact_nodes_is_copied(linear_spectrum: QTable) -> None:
    """All original uncertainty samples are exact, even at the final source node."""
    linear_spectrum["dflam"] = [0, 0.123, 1e200, 0.345] * linear_spectrum["flam"].unit
    result = get_solspect(
        [4, 2, 1, 3, 4], table=linear_spectrum, dflam_rho=[0.3, -0.6, 0.7]
    )
    np.testing.assert_array_equal(
        result["dflam"].value, linear_spectrum["dflam"][[3, 1, 0, 2, 3]].value
    )


@pytest.mark.parametrize("rho", [-1.0, 0.0, 1.0])
@pytest.mark.parametrize("scale", [0.0, 1e-200, 1e200])
def test_uncertainty_propagation_avoids_squaring_overflow_and_underflow(
    linear_spectrum: QTable, rho: float, scale: float
) -> None:
    """Finite uncertainties retain their scale even when their variance cannot."""
    linear_spectrum["dflam"] = np.full(4, scale) * linear_spectrum["flam"].unit
    with np.errstate(over="raise", invalid="raise"):
        result = get_solspect([1.5], table=linear_spectrum, dflam_rho=rho)

    np.testing.assert_allclose(
        result["dflam"].value, [scale * np.sqrt((1 + rho) / 2)], atol=0, rtol=1e-15
    )


@pytest.mark.parametrize("knots", [[1, 1], []])
def test_single_source_node_preserves_uncertainty(
    linear_spectrum: QTable, knots: list[float]
) -> None:
    """An exact query at the only source node needs no neighboring covariance."""
    linear_spectrum["dflam"] = [2, 4, 6, 8] * linear_spectrum["flam"].unit
    result = get_solspect(knots, table=linear_spectrum[:1], dflam_rho=[])

    np.testing.assert_array_equal(result["dflam"].value, np.full(len(knots), 2.0))


@pytest.mark.parametrize(
    "rho",
    [
        -1.01,
        1.01,
        np.nan,
        np.inf,
        1j,
        [0],
        [0, 0],
        [0, 0, 0, 0],
        [[0, 0, 0]],
        np.ma.array([0, 0, 0], mask=[False, True, False]),
        0.5 * u.s,
    ],
)
def test_invalid_neighbor_correlations_raise(
    linear_spectrum: QTable, rho: object
) -> None:
    """Correlations must be real, finite, unmasked, dimensionless, and match the grid."""
    linear_spectrum["dflam"] = [2, 4, 6, 8] * linear_spectrum["flam"].unit
    with pytest.raises(ValueError):
        get_solspect([1.5], table=linear_spectrum, dflam_rho=rho)


def test_inapplicable_neighbor_correlation_raises(linear_spectrum: QTable) -> None:
    """A supplied correlation is never silently ignored when no propagation occurs."""
    with pytest.raises(ValueError, match="requires interpolating a dflam column"):
        get_solspect([1.5], table=linear_spectrum, dflam_rho=0)
    linear_spectrum["dflam"] = [2, 4, 6, 8] * linear_spectrum["flam"].unit
    with pytest.raises(ValueError, match="requires interpolating a dflam column"):
        get_solspect(table=linear_spectrum, dflam_rho=0)


@pytest.mark.parametrize("knots", [None, [0.6], []])
def test_extra_columns_can_be_omitted(knots: list[float] | None) -> None:
    """An empty selection produces only the base and selected derived columns."""
    result = get_solspect(knots, source="tsis", cols2drop=("dflam", "bandwidth"))
    assert result.colnames == ["wl", "flam", "fnu", "ABmag"]


def test_native_bandwidth_is_retained_without_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Native loading retains source resolution without logging a dropped column."""
    with caplog.at_level(logging.INFO, logger="skyloc.solspect"):
        result = get_solspect(source="tsis")
    assert result.colnames == ["wl", "flam", "dflam", "bandwidth", "fnu", "ABmag"]
    np.testing.assert_allclose(result["bandwidth"].value, 0.0001)
    assert caplog.records == []


@pytest.mark.parametrize("knots", [None, [2.5, 1.5], []])
def test_extra_columns_are_owned_and_preserve_empty_schema(
    linear_spectrum: QTable, knots: list[float] | None
) -> None:
    """Extras survive empty results and editing them never changes the source."""
    linear_spectrum["dflam"] = [0, 0.2, 0.3, 0.4] * linear_spectrum["flam"].unit
    result = get_solspect(knots, table=linear_spectrum)

    assert result["dflam"].unit == linear_spectrum["flam"].unit
    if len(result):
        result["dflam"][0] = 99 * result["dflam"].unit
    np.testing.assert_array_equal(linear_spectrum["dflam"].value, [0, 0.2, 0.3, 0.4])


@pytest.mark.parametrize("cols2drop", [("wl",), ("flam",), ("unknown",), (123,)])
def test_invalid_drop_columns_raise(cols2drop: tuple) -> None:
    """Dropping required columns or using unknown names fails explicitly."""
    with pytest.raises(ValueError, match="cols2drop"):
        get_solspect(cols2drop=cols2drop)


@pytest.mark.parametrize("knots", [None, [0.6]])
def test_drop_columns_override_derived_flags(knots: list[float] | None) -> None:
    """Dropped derived columns remain omitted even with default add flags."""
    result = get_solspect(knots, cols2drop=("fnu", "ABmag", "fnu"))
    assert result.colnames == ["wl", "flam", "dflam"]


def test_native_custom_columns_are_preserved(linear_spectrum: QTable) -> None:
    """Native custom data retain values and units in independent columns."""
    linear_spectrum["label"] = ["a", "b", "c", "d"]
    linear_spectrum["exposure"] = [1, 2, 3, 4] * u.s
    result = get_solspect(table=linear_spectrum)
    np.testing.assert_array_equal(result["label"], linear_spectrum["label"])
    np.testing.assert_array_equal(result["exposure"], linear_spectrum["exposure"])
    result["label"][0] = "z"
    result["exposure"][0] = 9 * u.s
    assert linear_spectrum["label"][0] == "a"
    assert linear_spectrum["exposure"][0] == 1 * u.s


def test_interpolation_requires_dropping_unsupported_columns(
    linear_spectrum: QTable,
) -> None:
    """Custom metadata columns cannot silently acquire invented interpolation rules."""
    linear_spectrum["label"] = ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="omit them with cols2drop"):
        get_solspect([1.5], table=linear_spectrum)
    result = get_solspect([1.5], table=linear_spectrum, cols2drop="label")
    np.testing.assert_array_equal(result["flam"].value, [4])


@pytest.mark.parametrize("name", ["dflam", "bandwidth"])
@pytest.mark.parametrize(
    "invalid",
    ["negative", "nonfinite", "complex", "masked", "unitless", "units", "ndim"],
)
def test_invalid_extra_samples_raise_only_when_requested(
    linear_spectrum: QTable, name: str, invalid: str
) -> None:
    """Requested extras follow the same physical-value rules as irradiance."""
    unit = linear_spectrum["flam"].unit if name == "dflam" else u.um
    column = QTable([[1.0, 2.0, 3.0, 4.0]], names=[name], units=[unit], masked=True)[
        name
    ]
    if invalid == "negative":
        column[0] = -1 * unit
    elif invalid == "nonfinite":
        column[0] = np.nan * unit
    elif invalid == "complex":
        column = column + 1j * unit
    elif invalid == "masked":
        column.mask[0] = True
    elif invalid == "unitless":
        column = column.value
    elif invalid == "units":
        column = column.value * u.s
    elif invalid == "ndim":
        column = column.reshape(4, 1)
    linear_spectrum[name] = column

    get_solspect(table=linear_spectrum, cols2drop=name)
    with pytest.raises(ValueError):
        get_solspect(table=linear_spectrum)


def test_zero_bandwidth_is_rejected(linear_spectrum: QTable) -> None:
    """A source spectral width must be strictly positive."""
    linear_spectrum["bandwidth"] = [0, 0.1, 0.1, 0.1] * u.um
    with pytest.raises(ValueError, match="bandwidth must be positive"):
        get_solspect(table=linear_spectrum)


@pytest.mark.parametrize("knots", [[0.2019], [2.73], [5.2]])
def test_tsis_rejects_queries_outside_actual_coverage(knots: list[float]) -> None:
    """The shorter TSIS coverage cannot silently fall back to ASTM or extrapolate."""
    with pytest.raises(ValueError, match="within source coverage"):
        get_solspect(knots, source="tsis")


def test_reference_tables_are_independent() -> None:
    """All references coexist, and editing one result does not affect fresh loads."""
    astm = get_solspect(source="astm")
    tsis = get_solspect(source="tsis")
    full = get_solspect(source="tsis_full")
    original_tsis = tsis.copy(copy_data=True)
    tsis["flam"][0] = 0 * tsis["flam"].unit
    tsis.meta["source"] = "edited"

    fresh_tsis = get_solspect(source="tsis")
    assert fresh_tsis.meta == original_tsis.meta
    for name in fresh_tsis.colnames:
        np.testing.assert_array_equal(fresh_tsis[name], original_tsis[name])
    assert astm.meta["source"] == "astm_e490"
    np.testing.assert_allclose(astm["flam"][0].value, 0.0619)
    assert full.meta["source"] == "tsis1_hsrs_binned_fs"
    np.testing.assert_allclose(full["wl"][0].value, 0.1155)


def test_full_extension_bins_and_infrared_interpolation() -> None:
    """The full reference preserves bin averages and supports infrared queries."""
    path = Path(solspect.__file__).parent / "data" / "tsis1_hsrs_binned_fs.parquet"
    raw = np.column_stack(pq.read_table(path).columns)
    assert len(raw) == 199885
    np.testing.assert_array_equal(raw[[0, -1], 0], [115.5, 199999.5])
    np.testing.assert_array_equal(np.diff(raw[:, 0]), 1.0)

    knots = [5.2, 0.1155, 199.9995, 3.0, 4.0, 5.2]
    result = get_solspect(knots)
    midpoints = [
        raw[np.isin(raw[:, 0], [wl - 0.5, wl + 0.5]), 1].mean()
        for wl in (5200, 3000, 4000)
    ]
    np.testing.assert_array_equal(result["wl"].value, knots)
    np.testing.assert_allclose(
        result["flam"].value,
        1000
        * np.array(
            [
                midpoints[0],
                raw[0, 1],
                raw[-1, 1],
                midpoints[1],
                midpoints[2],
                midpoints[0],
            ]
        ),
    )
    assert result.meta["source_bin_width_nm"] == 1.0
    assert result.meta["source_sampling_interval_nm"] == 1.0
    assert "bin_width_nm" not in result.meta
    assert result.meta["spectral_representation"] == "bin-averaged spectral irradiance"
    # Bin averages integrate by summing density times bin width, not trapezoids.
    native = get_solspect(add_fnu=False, add_abmag=False)
    integrated = (native["flam"].sum() * (1 * u.nm)).to_value(u.W / u.m**2)
    np.testing.assert_allclose(integrated, 1361.4891697731834, rtol=1e-12)


@pytest.mark.parametrize("knots", [[0.115], [200], [300]])
def test_full_extension_rejects_queries_outside_bin_centers(knots: list[float]) -> None:
    """The nominal outer bin edges do not extend point interpolation support."""
    with pytest.raises(ValueError, match="within source coverage"):
        get_solspect(knots)


@pytest.mark.parametrize("knots", [[1.25, 2.5, 3.75], [1.25, 1.5, 1.75]])
def test_interpolation_uses_bracketing_source_samples(
    linear_spectrum: QTable, knots: list[float]
) -> None:
    """Queries between native samples retain both interpolation brackets."""
    result = get_solspect(knots, table=linear_spectrum)

    np.testing.assert_array_equal(result["wl"].value, knots)
    np.testing.assert_allclose(result["flam"].value, 2 * np.asarray(knots) + 1)


def test_interpolation_preserves_nodes_query_order_and_duplicates(
    linear_spectrum: QTable,
) -> None:
    """Query wavelengths keep their order, including repeated source nodes."""
    result = get_solspect([4, 1, 3, 1], table=linear_spectrum)

    np.testing.assert_array_equal(result["wl"].value, [4, 1, 3, 1])
    np.testing.assert_array_equal(result["flam"].value, [9, 3, 7, 3])


def test_interpolation_normalizes_source_and_query_units(
    linear_spectrum: QTable,
) -> None:
    """Equivalent source and query units produce identical physical results."""
    expected = get_solspect([1.5, 2.5, 3.5], table=linear_spectrum)
    source = linear_spectrum.copy(copy_data=True)
    source["wl"] = source["wl"].to(u.nm)
    source["flam"] = source["flam"].to(u.W / u.m**2 / u.nm)

    result = get_solspect([1500, 2500, 3500] * u.nm, table=source)

    for name in expected.colnames:
        np.testing.assert_allclose(result[name].value, expected[name].value)
        assert result[name].unit == expected[name].unit


@pytest.mark.parametrize("knots", [None, [1.5, 2.5]])
@pytest.mark.parametrize("add_fnu", [False, True])
@pytest.mark.parametrize("add_abmag", [False, True])
def test_getter_recomputes_derived_columns_from_flam(
    linear_spectrum: QTable,
    knots: list[float] | None,
    add_fnu: bool,
    add_abmag: bool,
) -> None:
    """Only requested columns are returned, computed from current physical flux."""
    linear_spectrum["fnu"] = np.zeros(4) * u.MJy
    linear_spectrum["ABmag"] = np.zeros(4) * u.mag
    linear_spectrum["extra"] = [1, 2, 3, 4]

    result = get_solspect(
        knots,
        table=linear_spectrum,
        cols2drop="extra",
        add_fnu=add_fnu,
        add_abmag=add_abmag,
    )

    expected_fnu = result["flam"].to_value(
        u.MJy, equivalencies=u.spectral_density(result["wl"])
    )
    assert result.colnames == (
        ["wl", "flam"] + (["fnu"] if add_fnu else []) + (["ABmag"] if add_abmag else [])
    )
    if add_fnu:
        np.testing.assert_allclose(result["fnu"].value, expected_fnu)
    if add_abmag:
        np.testing.assert_allclose(
            result["ABmag"].value, -2.5 * np.log10(expected_fnu / 0.003631)
        )
    np.testing.assert_array_equal(linear_spectrum["fnu"].value, np.zeros(4))
    np.testing.assert_array_equal(linear_spectrum["ABmag"].value, np.zeros(4))


@pytest.mark.parametrize("interpolate", [False, True])
def test_returned_data_and_metadata_are_independent(
    linear_spectrum: QTable, interpolate: bool
) -> None:
    """Editing returned arrays or metadata leaves their sources intact."""
    knots = np.array([1.5, 2.5])
    result = get_solspect(knots if interpolate else None, table=linear_spectrum)
    result["wl"][0] = 10 * u.um
    result["flam"][0] = 99 * result["flam"].unit
    result.meta["provenance"]["source"] = "edited"

    np.testing.assert_array_equal(knots, [1.5, 2.5])
    np.testing.assert_array_equal(linear_spectrum["wl"].value, [1, 2, 3, 4])
    np.testing.assert_array_equal(linear_spectrum["flam"].value, [3, 5, 7, 9])
    assert linear_spectrum.meta["provenance"]["source"] == "synthetic"


def test_native_custom_samples_keep_order_and_normalize_units() -> None:
    """A native result needs no sorting and preserves nonlinear flux samples."""
    source = QTable(
        [[3000, 1000, 2000], [0.009, 0.001, 0.004]],
        names=["wl", "flam"],
        units=[u.nm, u.W / u.m**2 / u.nm],
    )

    result = get_solspect(table=source)

    np.testing.assert_allclose(result["wl"].to_value(u.um), [3, 1, 2])
    np.testing.assert_allclose(result["flam"].to_value(u.W / u.m**2 / u.um), [9, 1, 4])
    assert result["wl"].unit == u.um
    assert result["flam"].unit == u.W / u.m**2 / u.um


def test_loading_returns_independent_full_astm_tables() -> None:
    """Fresh loads preserve the reference regardless of prior table edits."""
    baseline = get_solspect(source="astm")
    edited = get_solspect(source="astm")
    edited["flam"][0] *= 2
    edited.meta["local_edit"] = True
    fresh = get_solspect(source="astm")

    for name in baseline.colnames:
        np.testing.assert_array_equal(fresh[name], baseline[name])
    assert fresh.meta == baseline.meta
    assert fresh.meta["source"] == "astm_e490"
    assert fresh.meta["reference_distance_au"] == 1.0
    np.testing.assert_allclose(fresh["wl"][[0, -1]].to_value(u.um), [0.1195, 1000])
    np.testing.assert_allclose(fresh["flam"][0].value, 0.0619)


def test_default_selects_full_extension() -> None:
    """No-argument calls select the full extension with uncertainty and derived columns."""
    default = get_solspect()
    selected = get_solspect(source="tsis_full")

    assert default.meta["source"] == "tsis1_hsrs_binned_fs"
    assert default.colnames == ["wl", "flam", "dflam", "fnu", "ABmag"]
    assert selected.meta == default.meta
    for name in default.colnames:
        np.testing.assert_array_equal(selected[name], default[name])


@pytest.mark.parametrize("source", ["", "unknown", "ASTM"])
def test_unknown_source_raises(source: str) -> None:
    """Unsupported names cannot silently select a different physical reference."""
    with pytest.raises(ValueError, match="source must be"):
        get_solspect(source=source)


@pytest.mark.parametrize("source", ["astm", "tsis", "tsis_full"])
def test_source_and_custom_table_are_mutually_exclusive(
    linear_spectrum: QTable, source: str
) -> None:
    """Conflicting inputs cannot silently override the user's chosen source."""
    with pytest.raises(ValueError, match="either source or table"):
        get_solspect(source=source, table=linear_spectrum)


def test_astm_interpolation_between_boundary_samples() -> None:
    """The requested lower wavelength retains both ASTM reference brackets."""
    result = get_solspect([0.6], source="astm")

    np.testing.assert_allclose(result["flam"].value, [1760.0])


@pytest.mark.parametrize("native", [False, True])
def test_empty_result_preserves_schema(linear_spectrum: QTable, native: bool) -> None:
    """Empty native samples and queries retain the output schema and units."""
    result = (
        get_solspect(table=linear_spectrum[:0])
        if native
        else get_solspect([], table=linear_spectrum)
    )

    assert len(result) == 0
    assert result.colnames == ["wl", "flam", "fnu", "ABmag"]
    assert result["wl"].unit == u.um
    assert result["flam"].unit == u.W / u.m**2 / u.um
    assert result["fnu"].unit == u.MJy
    assert result["ABmag"].unit == u.mag


@pytest.mark.parametrize("add_fnu", [False, True])
@pytest.mark.parametrize("add_abmag", [False, True])
def test_addcols_adds_only_requested_columns(
    linear_spectrum: QTable, add_fnu: bool, add_abmag: bool
) -> None:
    """Magnitude calculation does not require storing a frequency flux column."""
    assert (
        solspect_addcols(linear_spectrum, add_fnu=add_fnu, add_abmag=add_abmag) is None
    )

    assert linear_spectrum.colnames == (
        ["wl", "flam"] + (["fnu"] if add_fnu else []) + (["ABmag"] if add_abmag else [])
    )
    expected_fnu = linear_spectrum["flam"].to_value(
        u.MJy, equivalencies=u.spectral_density(linear_spectrum["wl"])
    )
    if add_fnu:
        np.testing.assert_allclose(linear_spectrum["fnu"].to_value(u.MJy), expected_fnu)
    if add_abmag:
        np.testing.assert_allclose(
            linear_spectrum["ABmag"].to_value(u.mag),
            -2.5 * np.log10(expected_fnu / 0.003631),
        )


@pytest.mark.parametrize("add_fnu", [False, True])
@pytest.mark.parametrize("add_abmag", [False, True])
def test_solspect_addcols_refreshes_modified_flux_in_place(
    linear_spectrum: QTable, add_fnu: bool, add_abmag: bool
) -> None:
    """Selected columns refresh while unselected columns retain their old values."""
    solspect_addcols(linear_spectrum)
    expected_fnu = linear_spectrum["fnu"].copy() * (2 if add_fnu else 1)
    expected_abmag = linear_spectrum["ABmag"].copy()
    if add_abmag:
        expected_abmag -= 2.5 * np.log10(2) * u.mag
    linear_spectrum["flam"] *= 2
    linear_spectrum["wl"] = linear_spectrum["wl"].to(u.nm)
    linear_spectrum["flam"] = linear_spectrum["flam"].to(u.W / u.m**2 / u.nm)
    linear_spectrum["extra"] = [1, 2, 3, 4]

    assert (
        solspect_addcols(linear_spectrum, add_fnu=add_fnu, add_abmag=add_abmag) is None
    )

    np.testing.assert_allclose(linear_spectrum["fnu"].value, expected_fnu.value)
    np.testing.assert_allclose(linear_spectrum["ABmag"].value, expected_abmag.value)
    assert linear_spectrum["wl"].unit == u.nm
    assert linear_spectrum["flam"].unit == u.W / u.m**2 / u.nm
    np.testing.assert_array_equal(linear_spectrum["extra"], [1, 2, 3, 4])
    assert linear_spectrum.meta["provenance"]["source"] == "synthetic"


@pytest.mark.parametrize("add_fnu", [False, True])
def test_zero_flux_has_infinite_ab_magnitude_without_warning(
    linear_spectrum: QTable, add_fnu: bool
) -> None:
    """Zero irradiance gives zero frequency flux and infinite magnitude."""
    linear_spectrum["flam"][0] = 0 * linear_spectrum["flam"].unit
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = get_solspect([1], table=linear_spectrum, add_fnu=add_fnu)

    if add_fnu:
        assert result["fnu"][0].value == 0
    assert np.isposinf(result["ABmag"][0].value)


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("wl", [1, 1, 3, 4]),
        ("wl", [2, 1, 3, 4]),
        ("wl", [0, 2, 3, 4]),
        ("wl", [1, np.nan, 3, 4]),
        ("flam", [-1, 5, 7, 9]),
        ("flam", [3, np.inf, 7, 9]),
        ("flam", [3, np.nan, 7, 9]),
        ("flam", [[3], [5], [7], [9]]),
    ],
)
def test_invalid_source_values_raise(
    linear_spectrum: QTable, column: str, values: list
) -> None:
    """Source samples satisfy physical, dimensional, and ordering constraints."""
    linear_spectrum[column] = values * linear_spectrum[column].unit

    with pytest.raises(ValueError):
        get_solspect([2], table=linear_spectrum)


@pytest.mark.parametrize("column", ["wl", "flam"])
def test_missing_source_column_raises(linear_spectrum: QTable, column: str) -> None:
    """Both physical source columns are required."""
    linear_spectrum.remove_column(column)

    with pytest.raises(ValueError):
        get_solspect([2], table=linear_spectrum)


@pytest.mark.parametrize("column", ["wl", "flam"])
@pytest.mark.parametrize("unit", [None, u.s])
def test_missing_or_incompatible_units_raise(
    linear_spectrum: QTable, column: str, unit: u.UnitBase | None
) -> None:
    """Source columns must carry compatible physical units."""
    values = linear_spectrum[column].value.copy()
    linear_spectrum[column] = values if unit is None else values * unit

    with pytest.raises(ValueError):
        get_solspect([2], table=linear_spectrum)


def test_empty_source_raises(linear_spectrum: QTable) -> None:
    """An empty source cannot define interpolation support."""
    with pytest.raises(ValueError):
        get_solspect([], table=linear_spectrum[:0])


@pytest.mark.parametrize(
    "knots", [[0.9], [4.1], [np.nan], [np.inf], [[1.5]], 1.5, [2] * u.s]
)
def test_invalid_or_unsupported_knots_raise(
    linear_spectrum: QTable, knots: object
) -> None:
    """Queries must be finite one-dimensional wavelengths within source support."""
    with pytest.raises(ValueError):
        get_solspect(knots, table=linear_spectrum)


@pytest.mark.parametrize("column", ["wl", "flam"])
def test_masked_source_values_raise(linear_spectrum: QTable, column: str) -> None:
    """Masked source samples are rejected before conversion discards masks."""
    source = QTable(
        [linear_spectrum[name].value for name in ("wl", "flam")],
        names=["wl", "flam"],
        units=[u.um, u.W / u.m**2 / u.um],
        masked=True,
    )
    source[column].mask[1] = True

    with pytest.raises(ValueError):
        get_solspect([2], table=source)


def test_masked_knots_raise(linear_spectrum: QTable) -> None:
    """Masked NumPy arrays and Astropy quantities retain their invalid status."""
    queries = QTable([[1500.0, 2500.0]], names=["wl"], units=[u.nm], masked=True)
    queries["wl"].mask[0] = True
    for knots in (np.ma.array([1.5, 2.5], mask=[False, True]), queries["wl"]):
        with pytest.raises(ValueError):
            get_solspect(knots, table=linear_spectrum)


@pytest.mark.parametrize("column", ["wl", "flam"])
def test_complex_source_values_raise(linear_spectrum: QTable, column: str) -> None:
    """Complex source samples cannot lose their imaginary component silently."""
    linear_spectrum[column] = (linear_spectrum[column].value + 0.1j) * linear_spectrum[
        column
    ].unit

    with pytest.raises(ValueError):
        get_solspect([2], table=linear_spectrum)


def test_complex_knots_raise(linear_spectrum: QTable) -> None:
    """Complex queries are rejected before conversion to real values."""
    with pytest.raises(ValueError):
        get_solspect([1.5 + 0.1j, 2.5], table=linear_spectrum)


@pytest.mark.parametrize(
    "add_fnu, add_abmag", [(True, True), (True, False), (False, True)]
)
def test_failed_addcols_preserves_existing_derived_columns(
    linear_spectrum: QTable, add_fnu: bool, add_abmag: bool
) -> None:
    """Invalid physical input leaves both existing derived columns unchanged."""
    solspect_addcols(linear_spectrum)
    original_fnu = linear_spectrum["fnu"].copy()
    original_abmag = linear_spectrum["ABmag"].copy()
    linear_spectrum["flam"][0] = -1 * linear_spectrum["flam"].unit

    with pytest.raises(ValueError):
        solspect_addcols(linear_spectrum, add_fnu=add_fnu, add_abmag=add_abmag)

    np.testing.assert_array_equal(linear_spectrum["fnu"], original_fnu)
    np.testing.assert_array_equal(linear_spectrum["ABmag"], original_abmag)


def test_addcols_with_both_flags_disabled_does_nothing() -> None:
    """Requesting no derived columns needs no physical input columns."""
    table = QTable()

    assert solspect_addcols(table, add_fnu=False, add_abmag=False) is None
    assert table.colnames == []
