"""Tests for skyloc.query convenience helpers."""

import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import astroquery
import kete
import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import requests
from astropy import units as u
from astropy.table import Table
from astropy.time import Time

import skyloc.query as query
from skyloc.configs import SBDB_DEFAULT_RADIAL_LAW
from skyloc.core import SSOLocator
from skyloc.jplhorizons import horizons_quick
from skyloc.keteutils.propagate import nongrav_parameters
from tests.ephemeris_reference import (
    ANGLE_ATOL_DEG,
    DIST_ATOL_AU,
    HORIZONS_REFERENCES,
    QUERY_VEL_ATOL_AU_PER_DAY,
    REFERENCE_TIMES_UTC,
    SKYMOT_ATOL_DEG,
    TARGET_KEYS,
    _angle_delta_deg,
    _sun_observer,
    _to_tdb_jd,
    _wide_fov,
)

HORIZONS_EPHEM_CONTEXT = {
    target_key: {
        "command": target_ref["horizons_command"],
        "location": "@10" if target_key == "earth" else "500",
        "description": target_ref["horizons_target"],
    }
    for target_key, target_ref in HORIZONS_REFERENCES["targets"].items()
}


def _parse_soln_date(s):
    if not s:
        return None
    s = str(s).strip()
    for fmt in (
        "%Y-%m-%d %H:%M:%S",
        "%Y-%b-%d_%H:%M:%S",
        "%Y-%m-%d_%H:%M:%S",
        "%Y-%b-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    return s


@pytest.fixture(scope="module")
def live_sbdb_orbits():
    """Fetch live SBDB orbital elements and warn once per updated solution/model."""
    targets = ("4", "15", "433", "C/2025 A6")
    try:
        with astroquery.cache_conf.set_temp("cache_timeout", 0):
            norm_orb = query.query_orb_by_desig(
                list(targets), drop_impacted=False, drop_unreliable=False
            )
    except requests.exceptions.RequestException as exc:
        pytest.skip(f"SBDB network query unavailable: {exc}")

    norm_orb["desig"] = norm_orb["desig"].replace({"2025 A6": "C/2025 A6"})
    assert sorted(norm_orb["desig"]) == sorted(targets)
    for idx, row in norm_orb.iterrows():
        desig = row["desig"]
        frozen = HORIZONS_REFERENCES["targets"][desig]
        stored_orb = frozen["orbit"]
        stored_model = nongrav_parameters(pd.DataFrame([stored_orb]))[0] or {}
        live_model = nongrav_parameters(norm_orb.loc[[idx]])[0] or {}
        changes = [
            f"{key}: {stored_model.get(key)} -> {live_model.get(key)}"
            for key in sorted(stored_model.keys() | live_model.keys())
            if stored_model.get(key) != live_model.get(key)
        ]
        same_epoch = stored_orb["epoch"] == row["epoch"]
        if same_epoch:
            changes.extend(
                f"{key}: {stored_orb[key]} -> {row[key]}"
                for key in (
                    "ecc",
                    "peri_dist",
                    "incl",
                    "lon_node",
                    "peri_arg",
                    "peri_time",
                )
                if stored_orb[key] != row[key]
            )
        for key in ("H", "G", "M1", "M2", "K1", "K2", "PC"):
            v_stored = stored_orb.get(key, np.nan)
            v_live = row[key] if key in row.index else np.nan
            s_nan = pd.isna(v_stored)
            l_nan = pd.isna(v_live)
            if s_nan and l_nan:
                continue
            if s_nan != l_nan or not np.isclose(float(v_stored), float(v_live)):
                changes.append(f"{key}: {v_stored} -> {v_live}")
        source = f"JPL#{row['orbit_id']}"
        if (
            source != frozen["source"]
            or _parse_soln_date(row["soln_date"])
            != _parse_soln_date(frozen["solution_date"])
            or changes
        ):
            detail = "; ".join(changes)
            if not same_epoch:
                detail += (
                    f"; different osculation epochs: {stored_orb['epoch']} -> "
                    f"{row['epoch']} JD TDB"
                )
            warnings.warn(
                f"Updated orbit inputs for {desig}: {frozen['source']} -> {source}. "
                f"{detail.strip('; ')}",
                stacklevel=2,
            )

    return norm_orb


def test_query_orb_by_desig_queries_only_requested_designations(monkeypatch):
    """query_orb_by_desig should query each requested desig and preserve order."""
    captured_desigs = []

    def fake_query_one(desig, id_type):
        captured_desigs.append(desig)
        return "ok", {"desig": desig, "ecc": 0.1}, None

    monkeypatch.setattr(query, "_query_single_orb_by_search", fake_query_one)

    got = query.query_orb_by_desig(
        ["1 Ceres", "4 Vesta"],
        drop_impacted=False,
        drop_unreliable=False,
    )
    assert captured_desigs == ["1 Ceres", "4 Vesta"]
    assert got["desig"].tolist() == ["1 Ceres", "4 Vesta"]
    assert got.index.tolist() == [0, 1]


def test_query_orb_by_desig_normalizes_nested_duplicate_inputs(monkeypatch):
    """Designation input is flattened, stripped, deduplicated, and ordered."""
    captured_desigs = []

    def fake_query_one(desig, id_type):
        captured_desigs.append(desig)
        return "ok", {"desig": desig, "ecc": 0.1}, None

    monkeypatch.setattr(query, "_query_single_orb_by_search", fake_query_one)

    got = query.query_orb_by_desig(
        [" 1 Ceres ", ["4 Vesta", "1 Ceres"], None],
        drop_impacted=False,
        drop_unreliable=False,
    )

    assert captured_desigs == ["1 Ceres", "4 Vesta"]
    assert got["desig"].tolist() == ["1 Ceres", "4 Vesta"]


def test_query_orb_by_desig_rejects_empty():
    """Empty designation inputs should fail fast."""
    with pytest.raises(ValueError, match="desigs"):
        query.query_orb_by_desig([])


def test_query_orb_by_desig_strict_raises_on_missing(monkeypatch):
    """strict=True should raise if any requested desig is not found."""

    def fake_query_one(desig, id_type):
        if desig == "missing":
            return "not_found", None, "not found"
        return "ok", {"desig": desig, "ecc": 0.1}, None

    monkeypatch.setattr(query, "_query_single_orb_by_search", fake_query_one)

    with pytest.raises(ValueError, match="Failed to query"):
        query.query_orb_by_desig(
            ["1 Ceres", "missing"],
            strict=True,
            drop_impacted=False,
            drop_unreliable=False,
        )


@pytest.mark.parametrize("code", ["200", "300"])
def test_single_object_search_requires_a_resolved_object(monkeypatch, code):
    from astroquery.jplsbdb import SBDB

    response = {"code": code, "message": "No unique match"}
    calls = []

    def search(*args, **kwargs):
        calls.append(args)
        return response

    monkeypatch.setattr(SBDB, "query", search)
    with pytest.raises(ValueError, match="requested"):
        query.query_orb_by_desig("candidate", strict=True, drop_unreliable=False)
    assert len(calls) == 1
    assert query.query_orb_by_desig("candidate", drop_unreliable=False).empty


def test_query_orb_by_desig_maps_fitted_jpl_comet_law(monkeypatch):
    """One-object SBDB queries preserve fitted JPL comet-law parameters."""
    from astroquery.jplsbdb import SBDB

    def fake_query(*args, **kwargs):
        return {
            "object": {"des": "C/CO2 law", "kind": "c", "orbit_class": {"code": "HYP"}},
            "orbit": {
                "elements": {},
                "model_pars": {
                    "A1": 1.1e-8 * u.au / u.day**2,
                    "A2": -2.2e-8 * u.au / u.day**2,
                    "A3": 3.3e-8 * u.au / u.day**2,
                    "DT": 4.5 * u.day,
                    "ALN": 1.0 * u.one,
                    "R0": 1.0 * u.au,
                    "NM": 2.0 * u.one,
                    "NN": 0.0 * u.one,
                    "NK": 0.0 * u.one,
                },
            },
        }

    monkeypatch.setattr(SBDB, "query", fake_query)

    orb = query.query_orb_by_desig(
        "C/CO2 law",
        drop_impacted=False,
        drop_unreliable=False,
        kind2bools=False,
        neo2bool=False,
        pha2bool=False,
        twobody2bool=False,
    )

    assert orb.loc[0, "class"] == "HYP"
    np.testing.assert_array_equal(
        orb.loc[0, ["alpha", "r_0", "m", "n", "k"]],
        [1.0, 1.0, 2.0, 0.0, 0.0],
    )
    np.testing.assert_array_equal(
        orb.loc[0, ["A1", "A2", "A3", "DT"]],
        [1.1e-8, -2.2e-8, 3.3e-8, 4.5],
    )


def test_query_orb_by_desig_forwards_fitted_jpl_comet_law_to_kete(monkeypatch):
    """The public SBDB adapter preserves a fitted law through Kete construction."""
    from astroquery.jplsbdb import SBDB

    from skyloc.keteutils.propagate import make_nongravs_models

    captured = {}

    def fake_query(*args, **kwargs):
        return {
            "object": {"des": "C/CO2 law", "kind": "c"},
            "orbit": {
                "elements": {},
                "model_pars": {
                    "A1": 1.1e-8 * u.au / u.day**2,
                    "A2": -2.2e-8 * u.au / u.day**2,
                    "A3": 3.3e-8 * u.au / u.day**2,
                    "DT": 4.5 * u.day,
                    "ALN": 1.0 * u.one,
                    "R0": 1.0 * u.au,
                    "NM": 2.0 * u.one,
                    "NN": 0.0 * u.one,
                    "NK": 0.0 * u.one,
                },
            },
        }

    def fake_new_comet(**kwargs):
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(SBDB, "query", fake_query)
    import kete

    monkeypatch.setattr(kete.propagation.NonGravModel, "new_comet", fake_new_comet)

    orb = query.query_orb_by_desig(
        "C/CO2 law",
        drop_impacted=False,
        drop_unreliable=False,
        kind2bools=False,
        neo2bool=False,
        pha2bool=False,
        twobody2bool=False,
    )
    models = make_nongravs_models(orb)

    assert models[0] is not None
    assert captured == {
        "a1": 1.1e-8,
        "a2": -2.2e-8,
        "a3": 3.3e-8,
        "dt": 4.5,
        "alpha": 1.0,
        "r_0": 1.0,
        "m": 2.0,
        "n": 0.0,
        "k": 0.0,
    }


_SBDB_TEST_FIELDS = [
    "pdes",
    "prefix",
    "soln_date",
    "two_body",
    "H",
    "G",
    "M1",
    "M2",
    "K1",
    "K2",
    "PC",
    "e",
]


def _sbdb_payload(rows, fields=_SBDB_TEST_FIELDS):
    return {"signature": {"version": "1.0"}, "fields": fields, "data": rows}


class _SBDBResponse:
    """Stand-in for `requests.Response` that returns a fixed JSON payload."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_fetch_orb_refresh_drops_rejected_and_adds_admitted_rows(tmp_path, monkeypatch):
    """A changed row that the filter rejects removes its old row; a new row is added."""
    from skyloc import jplsbdb

    def row(desig, soln_date, two_body):
        mags = ["15.0", "0.15", None, None, None, None, None]
        return [desig, "A", soln_date, two_body, *mags, "0.1"]

    old = _sbdb_payload([row("A", "2020-01-01", "F"), row("C", "2020-01-01", "F")])
    # "A" changed and is now a two-body orbit (rejected); "B" is new.
    new = _sbdb_payload([row("A", "2026-01-01", "T"), row("B", "2026-01-01", "F")])
    pdes = _sbdb_payload([["A"], ["B"], ["C"]], fields=["pdes"])

    def fake_get(url, params, timeout):
        if params.get("fields") == "pdes":
            return _SBDBResponse(pdes)
        return _SBDBResponse(new if "sb-cdata" in params else old)

    monkeypatch.setattr(jplsbdb.requests, "get", fake_get)
    path = tmp_path / "orb.parq"
    query._fetch_orb_sbdb(output=path, fields=_SBDB_TEST_FIELDS)
    refreshed = query._fetch_orb_sbdb(
        output=path, update_output=True, fields=_SBDB_TEST_FIELDS
    )

    assert sorted(refreshed["desig"]) == ["B", "C"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["orb.parq"]


def test_fetch_orb_without_nongrav_columns(tmp_path, monkeypatch):
    """Absent non-gravitational columns count as zero in `m_ng`."""
    from skyloc import jplsbdb

    payload = _sbdb_payload([["1", "0.1"], ["2", "0.2"]], fields=["pdes", "e"])
    monkeypatch.setattr(
        jplsbdb.requests, "get", lambda *args, **kwargs: _SBDBResponse(payload)
    )

    orb, m_ng = query.fetch_orb(
        output=tmp_path / "orb.parq",
        fields=["pdes", "e"],
        drop_unreliable=False,
        drop_impacted=False,
    )

    assert list(orb["desig"]) == ["1", "2"]
    assert not m_ng.any()


# The frozen SBDB response of 3I/ATLAS solution 54, fitted with
# g(r) = (1 au / r)**2. It is offline, so new 3I solutions do not change it.
_FROZEN_3I = Path(__file__).parent / "data" / "3i_atlas_sbdb_orbit_54.json"
_3I_SOLN_DATE = "2026-02-19 09:10:47"
_3I_LAW = [1.0, 1.0, 2.0, 0.0, 0.0]
_LAW = list(SBDB_DEFAULT_RADIAL_LAW)
_LAW_TEST_FIELDS = ["pdes", "prefix", "soln_date", "A1", "A2", "A3", "DT", "e"]
_GRAVITY_ROW = ["1", "A", "2025-01-01 00:00:00", None, None, None, None, "0.0785"]


def _3i_row(soln_date):
    """Bulk SBDB row of 3I/ATLAS with the A1, A2, A3, DT of solution 54."""
    return [
        "2025 N1",
        "C",
        soln_date,
        "5.320206310958365E-8",
        "1.148166024648843E-8",
        "-6.854491622221589E-9",
        "9.478815477761261",
        "6.141351449317625",
    ]


def _frozen_3i_response(drop_law=False):
    """The frozen 3I response, optionally without its radial-law fields."""
    response = json.loads(_FROZEN_3I.read_text())["sbdb_response"]
    if drop_law:
        response["orbit"]["model_pars"] = [
            par
            for par in response["orbit"]["model_pars"]
            if par["name"] not in ("ALN", "R0", "NM", "NN", "NK")
        ]
    return response


def _fake_sbdb_apis(monkeypatch, bulk_rows, update_rows, response):
    """Fake the bulk and single-object SBDB APIs.

    The bulk API returns `bulk_rows`, or `update_rows` for an update query.
    The single-object API returns `response` through the astroquery parser.
    Returns the list of single-object request parameters.
    """
    from astroquery.jplsbdb import SBDB

    from skyloc import jplsbdb

    pdes = [[row[0]] for row in bulk_rows + update_rows]

    def fake_get(url, params, timeout):
        if params.get("fields") == "pdes":
            return _SBDBResponse(_sbdb_payload(pdes, fields=["pdes"]))
        rows = update_rows if "sb-cdata" in params else bulk_rows
        return _SBDBResponse(_sbdb_payload(rows, fields=_LAW_TEST_FIELDS))

    single_requests = []

    def fake_request(**kwargs):
        single_requests.append(kwargs["params"])
        return SimpleNamespace(text=json.dumps(response), url="frozen")

    monkeypatch.setattr(jplsbdb.requests, "get", fake_get)
    monkeypatch.setattr(SBDB, "_request", fake_request)
    return single_requests


def _fetch_law_test_orb(path, update_output=False):
    return query.fetch_orb(
        output=path,
        update_output=update_output,
        fields=_LAW_TEST_FIELDS,
        drop_unreliable=False,
        drop_impacted=False,
    )


def test_fetch_orb_writes_sbdb_radial_law(tmp_path, monkeypatch):
    """A new download writes the fitted law, queried only for non-grav rows."""
    rows = [_3i_row(_3I_SOLN_DATE), _GRAVITY_ROW]
    single_requests = _fake_sbdb_apis(monkeypatch, rows, rows, _frozen_3i_response())

    orb, m_ng = _fetch_law_test_orb(tmp_path / "orb.parq")

    assert [params["des"] for params in single_requests] == ["2025 N1"]
    i_3i = orb.index[orb["desig"] == "2025 N1"][0]
    np.testing.assert_array_equal(orb.loc[i_3i, _LAW], _3I_LAW)
    assert orb.loc[orb["desig"] == "1", _LAW].isna().all(axis=None)
    params = nongrav_parameters(orb, m_ng)[i_3i]
    assert [params[col] for col in _LAW] == _3I_LAW


def test_fetch_orb_update_keeps_stored_radial_law(tmp_path, monkeypatch):
    """An update keeps the stored law, and its `n` stays the radial-law exponent."""
    rows = [_3i_row(_3I_SOLN_DATE), _GRAVITY_ROW]
    single_requests = _fake_sbdb_apis(monkeypatch, rows, rows, _frozen_3i_response())
    path = tmp_path / "orb.parq"
    _fetch_law_test_orb(path)

    refreshed, _ = _fetch_law_test_orb(path, update_output=True)

    assert len(single_requests) == 1
    assert "mean_motion" not in refreshed.columns
    i_3i = refreshed.index[refreshed["desig"] == "2025 N1"][0]
    np.testing.assert_array_equal(refreshed.loc[i_3i, _LAW], _3I_LAW)


def test_fetch_orb_fills_unlisted_radial_law_with_sbdb_default(tmp_path, monkeypatch):
    """A law field that SBDB does not list gets the SBDB default value."""
    rows = [_3i_row(_3I_SOLN_DATE)]
    _fake_sbdb_apis(monkeypatch, rows, rows, _frozen_3i_response(drop_law=True))

    orb, _ = _fetch_law_test_orb(tmp_path / "orb.parq")

    assert orb.loc[0, _LAW].to_dict() == SBDB_DEFAULT_RADIAL_LAW


def test_fetch_orb_queries_radial_law_again_after_mismatch(
    tmp_path, monkeypatch, caplog
):
    """A soln_date mismatch leaves the law empty; the next update fills it."""
    old = [_3i_row("2026-01-01 00:00:00")]
    new = [_3i_row(_3I_SOLN_DATE)]
    single_requests = _fake_sbdb_apis(monkeypatch, old, new, _frozen_3i_response())
    path = tmp_path / "orb.parq"

    with caplog.at_level(logging.WARNING, logger="skyloc.query"):
        orb, _ = _fetch_law_test_orb(path)
    assert "different solution" in caplog.text
    assert orb.loc[0, _LAW].isna().all()

    refreshed, _ = _fetch_law_test_orb(path, update_output=True)
    assert len(single_requests) == 2
    np.testing.assert_array_equal(refreshed.loc[0, _LAW], _3I_LAW)


def test_fetch_orb_warns_for_file_without_radial_law(tmp_path, monkeypatch, caplog):
    """Reading a file saved without the radial law prints the update command."""
    rows = [_3i_row(_3I_SOLN_DATE)]
    _fake_sbdb_apis(monkeypatch, rows, rows, _frozen_3i_response())
    path = tmp_path / "orb.parq"
    _fetch_law_test_orb(path)
    pd.read_parquet(path).drop(columns=_LAW).to_parquet(path)

    with caplog.at_level(logging.WARNING, logger="skyloc.query"):
        _fetch_law_test_orb(path)
    assert f"fetch_orb(output={str(path)!r}, update_output=True)" in caplog.text


def test_fetch_orb_warns_when_file_fails_to_load(tmp_path, caplog):
    """A file that fails to load prints the download command and still raises."""
    path = tmp_path / "orb.parq"
    path.write_bytes(b"not a parquet file")

    with caplog.at_level(logging.WARNING, logger="skyloc.query"):
        with pytest.raises(pa.ArrowInvalid):
            query.fetch_orb(output=path)
    assert f"fetch_orb(output={str(path)!r})" in caplog.text


class TestHorizonsVectorQuery:
    """Test horizons_vector query functionality."""

    @pytest.mark.network
    @pytest.mark.slow
    def test_basic_query(self):
        """Basic vector query returns astropy Table."""
        from skyloc.jplhorizons import horizons_vector

        vec = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
        )
        assert isinstance(vec, Table)
        assert len(vec) == 1

    @pytest.mark.network
    @pytest.mark.slow
    def test_query_columns(self):
        """Query result has expected columns."""
        from skyloc.jplhorizons import horizons_vector

        vec = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
        )
        expected_cols = ["x", "y", "z", "vx", "vy", "vz", "range", "datetime_jd"]
        for col in expected_cols:
            assert col in vec.colnames, f"Missing column: {col}"

    @pytest.mark.network
    @pytest.mark.slow
    def test_multiple_epochs(self):
        """Query with multiple epochs returns correct number of rows."""
        from skyloc.jplhorizons import horizons_vector

        epochs = [2460600.5, 2460601.5, 2460602.5]
        vec = horizons_vector(
            epochs=epochs,
            obsid="399",
            location="@10",
        )
        assert len(vec) == 3

    @pytest.mark.network
    @pytest.mark.slow
    def test_return_arr(self):
        """return_arr=True returns position and velocity arrays."""
        from skyloc.jplhorizons import horizons_vector

        _, pos, vel = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
            return_arr=True,
        )
        assert isinstance(pos, np.ndarray)
        assert isinstance(vel, np.ndarray)
        assert pos.shape == (1, 3)
        assert vel.shape == (1, 3)

    @pytest.mark.network
    @pytest.mark.slow
    def test_spice_units(self):
        """spice_units=True returns km and km/s."""
        from skyloc.jplhorizons import horizons_vector

        vec = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
            spice_units=True,
        )
        assert vec["x"].unit.is_equivalent("km")
        x_val = float(vec["x"][0])
        assert abs(x_val) > 1e7

    @pytest.mark.network
    @pytest.mark.slow
    def test_invert(self):
        """invert=True negates position/velocity vectors."""
        from skyloc.jplhorizons import horizons_vector

        vec_normal = horizons_vector(epochs=[2460600.5], obsid="399", location="@10")
        vec_invert = horizons_vector(
            epochs=[2460600.5], obsid="399", location="@10", invert=True
        )

        np.testing.assert_allclose(
            np.array(vec_normal["x"]), -np.array(vec_invert["x"]), rtol=1e-10
        )

    @pytest.mark.network
    @pytest.mark.slow
    def test_earth_distance_from_sun(self):
        """Earth should be ~1 AU from Sun."""
        from skyloc.jplhorizons import horizons_vector

        vec = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
        )
        r = float(vec["range"][0])
        assert 0.98 < r < 1.02, f"Earth-Sun distance {r:.4f} AU unexpected"


def test_horizons_vector_pairs_epochs_with_states(monkeypatch):
    from astroquery import jplhorizons

    from skyloc import jplhorizons as adapter

    def unexpected_lookup(*args):
        pytest.fail("Remote vector requests should not inspect Kete kernels.")

    class Horizons:
        def __init__(self, *, epochs, id, location, id_type):
            self.epochs = [2461041.5, 2461042.5] if isinstance(epochs, dict) else epochs

        def vectors(self, **kwargs):
            jd = np.sort(self.epochs)
            t = Table({"datetime_jd": jd, "targetname": ["199 Byblis"] * len(jd)})
            for col in ("x", "y", "z"):
                t[col] = (jd - 2461040) * u.au
                t["v" + col] = np.zeros(len(jd)) * u.au / u.day
            return t

    monkeypatch.setattr(adapter, "is_spk_loaded", unexpected_lookup)
    monkeypatch.setattr(jplhorizons, "Horizons", Horizons)
    jds = [2461042.5, 2461041.5, 2461041.5, 2461043.5]
    t = adapter.horizons_vector(
        jds, "199", id_type="smallbody", try_spice=True, depochs=3
    )
    np.testing.assert_array_equal(t["datetime_jd"], jds)
    np.testing.assert_array_equal(t["tdb_in"], jds)
    np.testing.assert_array_equal(t["x"], np.asarray(jds) - 2461040)
    assert len(adapter.horizons_vector(jds[0], "199")) == 1
    t = adapter.horizons_vector(
        {"start": "2026-01-01", "stop": "2026-01-02", "step": "1d"}, "199"
    )
    states = adapter.horizonsvec2ketestate(t)
    np.testing.assert_array_equal([s.jd for s in states], t["datetime_jd"])


def test_horizons_vector_spice_shortcut_only_for_body_centers(monkeypatch):
    """try_spice uses Kete for "@399", and Horizons for the bare site code "399"."""
    from astroquery import jplhorizons

    from skyloc import jplhorizons as adapter

    locations = []

    class Horizons:
        def __init__(self, *, epochs, id, location, id_type):
            self.epochs = epochs
            locations.append(location)

        def vectors(self, **kwargs):
            t = Table({"datetime_jd": self.epochs})
            for col in ("x", "y", "z"):
                t[col] = np.ones(len(self.epochs)) * u.au
                t["v" + col] = np.zeros(len(self.epochs)) * u.au / u.day
            return t

    monkeypatch.setattr(jplhorizons, "Horizons", Horizons)
    jd = 2461000.5
    local = adapter.horizons_vector(jd, "301", location="@399", try_spice=True)
    assert locations == []
    moon = kete.spice.get_state("moon", jd, "earth", kete.Frames.Ecliptic)
    np.testing.assert_allclose(local["x"].value[0], moon.pos[0])

    adapter.horizons_vector(jd, "301", location="399", try_spice=True)
    assert locations == ["399"]


class TestHorizonsVectorSubpoints:
    """Offline tests for opt-in Horizons spin geometry."""

    @staticmethod
    def _install_fake_horizons(monkeypatch):
        import astroquery.jplhorizons as horizons_module

        epochs_seen = []

        class FakeHorizons:
            def __init__(self, *, epochs, id, location, id_type=None):
                self.epochs_input = epochs
                if isinstance(epochs, dict):
                    self.epochs = np.array([2460000.5, 2460001.5])
                else:
                    self.epochs = np.asarray(epochs, dtype=float)
                self.id = id
                self.location = location
                self.id_type = id_type

            def vectors(self, *, aberrations, refplane, **kwargs):
                epochs_seen.append(
                    {
                        "epochs": self.epochs.copy(),
                        "id": self.id,
                        "location": self.location,
                        "aberrations": aberrations,
                        "refplane": refplane,
                        "kwargs": kwargs,
                    }
                )
                # The target's heliocentric position is (2, 0, 0) then
                # (0, 2, 0); the observer is at (1, 0, 0) then (0, 1, 0).
                if self.location == "@10":
                    positions = np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
                else:
                    positions = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
                table = Table()
                if isinstance(self.epochs_input, dict):
                    table["datetime_jd"] = self.epochs
                else:
                    table["datetime_jd"] = self.epochs * u.day
                table["x"] = positions[:, 0] * u.au
                table["y"] = positions[:, 1] * u.au
                table["z"] = positions[:, 2] * u.au
                table["vx"] = np.zeros(2) * u.au / u.day
                table["vy"] = np.zeros(2) * u.au / u.day
                table["vz"] = np.zeros(2) * u.au / u.day
                table["range"] = np.linalg.norm(positions, axis=1) * u.au
                table["lighttime"] = np.array([0.01, 0.02]) * u.day
                return table

        monkeypatch.setattr(horizons_module, "Horizons", FakeHorizons)
        return epochs_seen

    @pytest.mark.parametrize(
        ("refplane", "pole_frame"),
        [("ecliptic", "ecliptic"), ("earth", "equatorial")],
    )
    def test_pole_adds_latitudes_and_preserves_query_settings(
        self, monkeypatch, refplane, pole_frame
    ):
        from skyloc.geometry import Pole, calc_subpoints
        from skyloc.jplhorizons import horizons_vector

        epochs_seen = self._install_fake_horizons(monkeypatch)
        epochs = [2460000.5, 2460001.5]
        pole = Pole(lon=0.0, lat=90.0, frame=pole_frame)

        result = horizons_vector(
            epochs=epochs,
            obsid="target",
            location="@500",
            aberrations="astrometric",
            refplane=refplane,
            spin=pole,
        )

        assert "subsol_lat" in result.colnames
        assert "subobs_lat" in result.colnames
        assert "subsol_lon" not in result.colnames
        assert "subobs_lon" not in result.colnames
        np.testing.assert_allclose(result["subsol_lat"], [0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(result["subobs_lat"], [0.0, 0.0], atol=1e-12)

        assert [call["location"] for call in epochs_seen] == ["@500", "@10"]
        target_call, sun_call = epochs_seen
        np.testing.assert_array_equal(target_call["epochs"], epochs)
        assert target_call["aberrations"] == "astrometric"
        # The Sun vector is geometric, at the target epoch.
        np.testing.assert_allclose(
            sun_call["epochs"], np.subtract(epochs, [0.01, 0.02])
        )
        assert sun_call["aberrations"] == "geometric"
        for call in epochs_seen:
            assert call["refplane"] == refplane

        expected = calc_subpoints(
            object_to_sun=np.array([[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]),
            object_to_observer=np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            body=pole,
            frame=pole_frame,
        )
        np.testing.assert_allclose(result["subsol_lat"], expected["subsol_lat"])
        np.testing.assert_allclose(result["subobs_lat"], expected["subobs_lat"])

    def test_iau_spin_adds_longitudes(self, monkeypatch):
        from skyloc.geometry import IAUSpin, Pole, calc_subpoints
        from skyloc.jplhorizons import horizons_vector

        self._install_fake_horizons(monkeypatch)
        epochs = np.array([2460000.5, 2460001.5])
        spin = IAUSpin(
            pole=Pole(lon=0.0, lat=90.0),
            w0=0.0,
            wdot=90.0,
            t0=2460000.5,
        )

        result = horizons_vector(
            epochs=epochs,
            obsid="target",
            location="@500",
            refplane="ecliptic",
            spin=spin,
        )

        expected = calc_subpoints(
            object_to_sun=np.array([[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]),
            object_to_observer=np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            body=spin,
            times=epochs,
            frame="ecliptic",
        )
        for column in ("subsol_lon", "subobs_lon", "subsol_lat", "subobs_lat"):
            np.testing.assert_allclose(result[column], expected[column])

    def test_iau_spin_uses_target_epoch_with_light_time(self, monkeypatch):
        from skyloc.geometry import IAUSpin, Pole, calc_subpoints
        from skyloc.jplhorizons import horizons_vector

        self._install_fake_horizons(monkeypatch)
        epochs = np.array([2460000.5, 2460001.5])
        spin = IAUSpin(pole=Pole(lon=0.0, lat=90.0), w0=0.0, wdot=90.0, t0=2460000.5)

        result = horizons_vector(
            epochs=epochs,
            obsid="target",
            location="@500",
            aberrations="astrometric",
            refplane="ecliptic",
            spin=spin,
        )

        expected = calc_subpoints(
            object_to_sun=np.array([[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]),
            object_to_observer=np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            body=spin,
            times=epochs - [0.01, 0.02],
            frame="ecliptic",
        )
        for column in ("subsol_lon", "subobs_lon", "subsol_lat", "subobs_lat"):
            np.testing.assert_allclose(result[column], expected[column])

    def test_dict_epochs_accept_unitless_datetime_jd(self, monkeypatch):
        from skyloc.geometry import Pole
        from skyloc.jplhorizons import horizons_vector

        self._install_fake_horizons(monkeypatch)
        result = horizons_vector(
            epochs={
                "start": "2023-02-25",
                "stop": "2023-02-26",
                "step": "1d",
            },
            obsid="target",
            location="@500",
            spin=Pole(lon=0.0, lat=90.0),
        )

        assert len(result) == 2
        np.testing.assert_allclose(result["subsol_lat"], [0.0, 0.0], atol=1e-12)

    def test_invert_changes_vectors_but_not_subpoints(self, monkeypatch):
        from skyloc.geometry import Pole, calc_subpoints
        from skyloc.jplhorizons import horizons_vector

        self._install_fake_horizons(monkeypatch)
        pole = Pole(lon=0.0, lat=90.0)
        normal = horizons_vector(
            epochs=[2460000.5, 2460001.5],
            obsid="target",
            location="@500",
            spin=pole,
        )
        inverted = horizons_vector(
            epochs=[2460000.5, 2460001.5],
            obsid="target",
            location="@500",
            spin=pole,
            invert=True,
        )

        np.testing.assert_allclose(inverted["x"], -normal["x"])
        np.testing.assert_allclose(inverted["y"], -normal["y"])
        for column in ("subsol_lat", "subobs_lat"):
            np.testing.assert_allclose(inverted[column], normal[column])

        expected = calc_subpoints(
            object_to_sun=np.array([[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0]]),
            object_to_observer=np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
            body=pole,
        )
        np.testing.assert_allclose(inverted["subsol_lat"], expected["subsol_lat"])

    def test_body_reference_plane_rejected_before_query(self, monkeypatch):
        from skyloc.geometry import Pole
        from skyloc.jplhorizons import horizons_vector

        class ShouldNotConstruct:
            def __init__(self, **kwargs):
                raise AssertionError("Horizons must not be constructed")

        import astroquery.jplhorizons as horizons_module

        monkeypatch.setattr(horizons_module, "Horizons", ShouldNotConstruct)

        with pytest.raises(ValueError, match='refplane="body"'):
            horizons_vector(
                epochs=[2460000.5],
                obsid="target",
                location="@500",
                refplane="body",
                spin=Pole(lon=0.0, lat=90.0),
            )


@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize("target_key", TARGET_KEYS)
def test_live_horizons_vectors_match_skyloc(target_key, live_sbdb_orbits):
    """Live Horizons geometric vectors match live-propagated Skyloc / SPICE states."""
    from skyloc.jplhorizons import horizons_vector

    context = HORIZONS_EPHEM_CONTEXT[target_key]
    tdb_jds = [_to_tdb_jd(utc_iso) for utc_iso in REFERENCE_TIMES_UTC]
    try:
        with astroquery.cache_conf.set_temp("cache_timeout", 0):
            vec, pos, vel = horizons_vector(
                epochs=tdb_jds,
                obsid=context["command"],
                location="@10",
                aberrations="geometric",
                refplane="ecliptic",
                return_arr=True,
            )
    except requests.exceptions.RequestException as exc:
        pytest.skip(f"Horizons network query unavailable: {exc}")

    assert len(vec) == len(REFERENCE_TIMES_UTC)

    is_planet = target_key in ("earth", "saturn_barycenter")
    is_vesta = target_key == "4"

    for idx, (utc_iso, jd_tdb) in enumerate(zip(REFERENCE_TIMES_UTC, tdb_jds)):
        if is_planet:
            target_name = "earth" if target_key == "earth" else "saturn barycenter"
            state = kete.spice.get_state(
                target_name, jd_tdb, center=10, frame=kete.Frames.Ecliptic
            )
            calc_pos = np.array(state.pos, dtype=float)
            calc_vel = np.array(state.vel, dtype=float)
        elif is_vesta:
            state = kete.spice.get_state(
                "vesta", jd_tdb, center=10, frame=kete.Frames.Ecliptic
            )
            calc_pos = np.array(state.pos, dtype=float)
            calc_vel = np.array(state.vel, dtype=float)
        else:
            target_orb = live_sbdb_orbits.loc[
                live_sbdb_orbits["desig"] == target_key
            ].copy()
            obs = _sun_observer(jd_tdb)
            fov = _wide_fov(obs)
            loc = SSOLocator([fov], target_orb, non_gravs=True)
            loc.propagate_n_body(jd0=jd_tdb, include_asteroids=True)
            state = loc.states_propagated_jd0[0]
            calc_pos = np.array(state.pos, dtype=float)
            calc_vel = np.array(state.vel, dtype=float)

        np.testing.assert_allclose(
            pos[idx],
            calc_pos,
            atol=DIST_ATOL_AU,
            rtol=1e-10,
            err_msg=f"{utc_iso} {target_key} position",
        )
        np.testing.assert_allclose(
            vel[idx],
            calc_vel,
            atol=QUERY_VEL_ATOL_AU_PER_DAY,
            rtol=1e-10,
            err_msg=f"{utc_iso} {target_key} velocity",
        )


class TestHorizonsVec2KeteState:
    """Test conversion of Horizons results to kete states."""

    @pytest.mark.network
    @pytest.mark.slow
    def test_basic_conversion(self):
        """Can convert Horizons result to kete states."""
        import kete

        from skyloc.jplhorizons import horizons_vector, horizonsvec2ketestate

        vec = horizons_vector(
            epochs=[2460600.5],
            obsid="399",
            location="@10",
        )
        states = horizonsvec2ketestate(vec)
        assert len(states) == 1
        assert isinstance(states[0], kete.State)

    @pytest.mark.network
    @pytest.mark.slow
    def test_state_properties(self):
        """Converted state has correct JD."""
        from skyloc.jplhorizons import horizons_vector, horizonsvec2ketestate

        jd = 2460600.5
        vec = horizons_vector(epochs=[jd], obsid="399", location="@10")
        states = horizonsvec2ketestate(vec)
        assert np.isclose(states[0].jd, jd, atol=1e-6)

    @pytest.mark.network
    @pytest.mark.slow
    def test_custom_desig(self):
        """Can set custom designations."""
        from skyloc.jplhorizons import horizons_vector, horizonsvec2ketestate

        vec = horizons_vector(epochs=[2460600.5], obsid="399", location="@10")
        states = horizonsvec2ketestate(vec, desigs=["Earth"])
        assert states[0].desig == "Earth"


class TestHorizonsQuick:
    """Test horizons_quick utility function."""

    def test_uses_astroquery_default_quantities(self, monkeypatch):
        """Initial and ambiguity-retry queries should use backend defaults."""
        import astroquery.jplhorizons as horizons_module

        class FakeHorizons:
            def __init__(self, *, id, location, epochs):
                self.id = id
                self.epochs = epochs

            def ephemerides(self, *, extra_precision, **kwargs):
                if "quantities" in kwargs:
                    raise ValueError("unsupported Horizons quantity")
                if self.id == "3I":
                    raise ValueError(
                        "Ambiguous target name; provide unique id:\n"
                        "90000001 2025 first\n"
                        "90000002 2026 second"
                    )
                if self.id != "90000002":
                    raise AssertionError(f"unexpected resolved ID: {self.id}")
                return Table(
                    {
                        "datetime_jd": self.epochs,
                        "RA": [1.0],
                        "DEC": [2.0],
                        "alpha_true": [3.0],
                        "RA_rate": [60.0],
                        "DEC_rate": [-60.0],
                        "r": [1.5],
                        "delta": [2.5],
                    }
                )

        monkeypatch.setattr(horizons_module, "Horizons", FakeHorizons)

        _, eph = horizons_quick(
            "3I",
            [2461290.5],
            location="500@10",
            auto_choose_recordnum=True,
        )

        assert eph.loc[0, "ra"] == 1.0
        assert eph.loc[0, "racosdec_rate"] == 1.0

    def test_horizons_sun_target_pa_maps_to_sun_target_pa(self):
        """Horizons sunTargetPA maps directly to skyloc's sun_target_pa column."""
        from skyloc.jplhorizons import _horizons_ephemerides_to_compare

        eph = Table(
            {
                "datetime_jd": [2460600.5, 2460601.5, 2460602.5],
                "RA": [1.0, 2.0, 3.0],
                "DEC": [4.0, 5.0, 6.0],
                "alpha_true": [7.0, 8.0, 9.0],
                "RA_rate": [60.0, 120.0, 180.0],
                "DEC_rate": [-60.0, -120.0, -180.0],
                "r": [1.0, 1.1, 1.2],
                "delta": [2.0, 2.1, 2.2],
                "EclLon": [10.0, 20.0, 30.0],
                "EclLat": [0.1, 0.2, 0.3],
                "ObsEclLon": [40.0, 50.0, 60.0],
                "ObsEclLat": [0.4, 0.5, 0.6],
                "V": [15.0, 16.0, 17.0],
                "Tmag": [14.0, 15.0, 16.0],
                "Nmag": [17.0, 18.0, 19.0],
                "Sky_motion": [0.5, 0.6, 0.7],
                "Sky_mot_PA": [70.0, 80.0, 90.0],
                "sunTargetPA": [10.0, 190.0, 350.0],
            }
        )

        eph2compare = _horizons_ephemerides_to_compare(eph)

        assert "sun_target_pa" in eph2compare.columns
        np.testing.assert_allclose(eph2compare["ra"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(eph2compare["dec"], [4.0, 5.0, 6.0])
        np.testing.assert_allclose(eph2compare["alpha"], [7.0, 8.0, 9.0])
        np.testing.assert_allclose(eph2compare["racosdec_rate"], [1.0, 2.0, 3.0])
        np.testing.assert_allclose(eph2compare["dec_rate"], [-1.0, -2.0, -3.0])
        np.testing.assert_allclose(eph2compare["r_hel"], [1.0, 1.1, 1.2])
        np.testing.assert_allclose(eph2compare["r_obs"], [2.0, 2.1, 2.2])
        np.testing.assert_allclose(eph2compare["hel_ecl_lon"], [10.0, 20.0, 30.0])
        np.testing.assert_allclose(eph2compare["hel_ecl_lat"], [0.1, 0.2, 0.3])
        np.testing.assert_allclose(eph2compare["obs_ecl_lon"], [40.0, 50.0, 60.0])
        np.testing.assert_allclose(eph2compare["obs_ecl_lat"], [0.4, 0.5, 0.6])
        np.testing.assert_allclose(eph2compare["vmag"], [15.0, 16.0, 17.0])
        np.testing.assert_allclose(eph2compare["Tmag"], [14.0, 15.0, 16.0])
        np.testing.assert_allclose(eph2compare["Nmag"], [17.0, 18.0, 19.0])
        np.testing.assert_allclose(eph2compare["sky_motion"], [0.5, 0.6, 0.7])
        np.testing.assert_allclose(eph2compare["sky_motion_pa"], [70.0, 80.0, 90.0])
        np.testing.assert_allclose(eph2compare["sun_target_pa"], [10.0, -170.0, -10.0])

    @pytest.mark.network
    @pytest.mark.slow
    def test_basic_query(self):
        """horizons_quick returns ephemeris and comparison table."""
        eph, eph2compare = horizons_quick(
            objid="Ceres",
            epochs=[2460600.5],
            location="500",
        )
        assert isinstance(eph, Table)
        assert "ra" in eph2compare.columns
        assert "dec" in eph2compare.columns

    @pytest.mark.network
    @pytest.mark.slow
    def test_columns_renamed(self):
        """eph2compare has renamed columns for skyloc compatibility."""
        _, eph2compare = horizons_quick(
            objid="Ceres",
            epochs=[2460600.5],
            location="500",
        )
        expected_cols = ["ra", "dec", "r_hel", "r_obs", "alpha"]
        for col in expected_cols:
            assert col in eph2compare.columns, f"Missing column: {col}"

    @pytest.mark.network
    @pytest.mark.slow
    def test_rate_conversion(self):
        """Rates should be converted to arcsec/min."""
        _, eph2compare = horizons_quick(
            objid="Ceres",
            epochs=[2460600.5],
            location="500",
        )
        assert "racosdec_rate" in eph2compare.columns
        assert "dec_rate" in eph2compare.columns


def _query_horizons_ephem_or_skip(target_key):
    context = HORIZONS_EPHEM_CONTEXT[target_key]
    utc_jds = Time(REFERENCE_TIMES_UTC, scale="utc", format="isot").jd
    # Differentiate astrometric coordinates. Horizons' reported rates use
    # apparent coordinates in a different frame.
    rate_offsets = np.array([-1.0, 0.0, 1.0]) / 1440.0
    query_epochs = (utc_jds[:, None] + rate_offsets).ravel()
    try:
        with astroquery.cache_conf.set_temp("cache_timeout", 0):
            _, eph = horizons_quick(
                context["command"],
                query_epochs,
                location=context["location"],
                quantities="1,19,20",
                auto_choose_recordnum=True,
            )
    except requests.exceptions.RequestException as exc:
        pytest.skip(f"Horizons network query unavailable: {exc}")
    return eph


@pytest.mark.network
@pytest.mark.slow
@pytest.mark.parametrize("target_key", TARGET_KEYS)
def test_live_horizons_ephemeris_matches_skyloc(target_key, live_sbdb_orbits):
    """Live Horizons ephemerides match live-propagated Skyloc / SPICE ephemerides."""
    eph = _query_horizons_ephem_or_skip(target_key)
    assert len(eph) == 3 * len(REFERENCE_TIMES_UTC)
    context = HORIZONS_EPHEM_CONTEXT[target_key]
    cmd = context["command"]
    is_planet = target_key in ("earth", "saturn_barycenter")

    if is_planet:
        target_orb = live_sbdb_orbits.iloc[:0].copy()
    else:
        target_orb = live_sbdb_orbits.loc[
            live_sbdb_orbits["desig"] == target_key
        ].copy()

    tdb_jds = [_to_tdb_jd(t) for t in REFERENCE_TIMES_UTC]

    for idx, (utc_iso, jd_tdb) in enumerate(zip(REFERENCE_TIMES_UTC, tdb_jds)):
        obs = (
            _sun_observer(jd_tdb)
            if target_key == "earth"
            else kete.spice.get_state("Earth", jd_tdb)
        )
        fov = _wide_fov(obs)

        loc = SSOLocator([fov], target_orb, non_gravs=True)
        loc.propagate_n_body(jd0=jd_tdb, include_asteroids=True)

        spice_targets = [cmd] if is_planet else None
        loc.fov_state_check(
            include_asteroids=True,
            spice_targets=spice_targets,
        )
        loc.calc_ephems(compact=False, lunar_elong=False)
        assert loc.eph is not None and len(loc.eph) == 1
        calc_row = loc.eph.iloc[0]
        before, h_row, after = (eph.iloc[3 * idx + offset] for offset in range(3))
        minutes = (after["jd_utc"] - before["jd_utc"]) * 1440.0
        delta_ra = (after["ra"] - before["ra"] + 180.0) % 360.0 - 180.0
        east_rate = delta_ra * 3600.0 / minutes * np.cos(np.deg2rad(h_row["dec"]))
        north_rate = (after["dec"] - before["dec"]) * 3600.0 / minutes

        msg_prefix = f"{utc_iso} {target_key}"
        assert _angle_delta_deg(calc_row["ra"], h_row["ra"]) <= ANGLE_ATOL_DEG, (
            f"{msg_prefix} ra delta exceeds tolerance"
        )
        assert abs(calc_row["dec"] - h_row["dec"]) <= ANGLE_ATOL_DEG, (
            f"{msg_prefix} dec delta exceeds tolerance"
        )

        assert abs(calc_row["r_hel"] - h_row["r_hel"]) <= DIST_ATOL_AU, (
            f"{msg_prefix} r_hel delta exceeds tolerance"
        )
        assert abs(calc_row["r_obs"] - h_row["r_obs"]) <= DIST_ATOL_AU, (
            f"{msg_prefix} r_obs delta exceeds tolerance"
        )

        for col, expected in (
            ("racosdec_rate", east_rate),
            ("dec_rate", north_rate),
            ("sky_motion", np.hypot(east_rate, north_rate)),
        ):
            assert abs(calc_row[col] - expected) <= SKYMOT_ATOL_DEG, (
                f"{msg_prefix} {col}: got {calc_row[col]}, expected {expected}"
            )
