"""Tests for Kete eccentricity near unity (eccpara) compatibility.

Validates defect detection, skyloc.keteutils.table_to_states row handling,
preservation of untouched native rows, the eccpara_fix opt-out, error
handling on invalid inputs, and comparison against an independent SciPy
DOP853 numerical orbit integration.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import kete
import numpy as np
import pandas as pd
import pytest

from skyloc import keteutils
from skyloc.keteutils._kete_compat import (
    _ECCPARA_LIMIT,
    _elements_to_state,
    _native_table_to_states,
    _needs_eccpara_fix,
    loaded_objects_with_ids,
    table_to_states,
)
from skyloc.keteutils._kete_import import KETE_GE_3_3


def test_public_status_export() -> None:
    """Verify compatibility status and converter are exposed."""
    assert isinstance(keteutils.KETE_ECCPARA_FIX_NEEDED, bool)
    assert isinstance(keteutils.KETE_ECCPARA_FIX_REASON, str)
    assert keteutils.KETE_ECCPARA_FIX_REASON
    assert keteutils.table_to_states is table_to_states


def test_detection_runs_once_not_per_call() -> None:
    """Conversion must never re-probe the backend."""
    df = pd.DataFrame(
        [
            {
                "desig": "near_ellip",
                "epoch": 2455562.5,
                "ecc": 0.9995,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455500.0,
                "lon_node": 30.0,
            }
        ]
    )
    with patch("skyloc.keteutils._kete_compat._needs_eccpara_fix") as probe:
        table_to_states(df)
        table_to_states(df, eccpara_fix=False)
    probe.assert_not_called()


@pytest.mark.parametrize("width", [1e-3])
@pytest.mark.parametrize("velocity_only_fixed", [False, True])
def test_detection_of_known_branch_widths(
    width: float, velocity_only_fixed: bool
) -> None:
    """Detect known branch widths and partial repairs without assuming a Kete version."""

    def affected_converter(table: pd.DataFrame) -> list:
        snapped = table.copy()
        selected = snapped.ecc.between(1.0 - width, 1.0 + width)
        snapped.loc[selected, "ecc"] = 1.0
        states = [_elements_to_state(kete, row) for row in snapped.itertuples()]
        if velocity_only_fixed:
            correct = [_elements_to_state(kete, row) for row in table.itertuples()]
            states = [
                kete.State(s.desig, s.jd, s.pos, c.vel, center_id=10)
                for s, c in zip(states, correct)
            ]
        return states

    assert _needs_eccpara_fix(affected_converter, kete.constants.SUN_GM) is True


def test_malformed_kete_detection_raises_runtime_error() -> None:
    """Verify malformed or unsupported backends raise RuntimeError."""
    with pytest.raises(RuntimeError, match="Cannot determine Kete eccpara"):
        _needs_eccpara_fix(None, kete.constants.SUN_GM)

    def nan_converter(df: pd.DataFrame) -> list:
        return [
            SimpleNamespace(pos=[float("nan")] * 3, vel=[0.0] * 3)
            for _ in range(len(df))
        ]

    with pytest.raises(RuntimeError, match="Cannot determine Kete eccpara"):
        _needs_eccpara_fix(nan_converter, kete.constants.SUN_GM)


def test_fixed_fake_module_untouched() -> None:
    """Verify a corrected backend is detected as not needing the fix."""

    def fixed_table_to_states(df: pd.DataFrame) -> list:
        return [_elements_to_state(kete, row) for row in df.itertuples()]

    assert _needs_eccpara_fix(fixed_table_to_states, kete.constants.SUN_GM) is False


def test_wider_collapse_is_rejected() -> None:
    """Do not claim a complete repair when upstream widens the affected band."""

    def wider_converter(table: pd.DataFrame) -> list:
        snapped = table.copy()
        snapped["ecc"] = 1.0
        return [_elements_to_state(kete, row) for row in snapped.itertuples()]

    with pytest.raises(RuntimeError, match="Cannot determine Kete") as caught:
        _needs_eccpara_fix(wider_converter, kete.constants.SUN_GM)
    assert "beyond the supported interval" in str(caught.value.__cause__)


def test_table_to_states_mixed_rows_order_and_duplicates() -> None:
    """Mixed eccentricities and duplicate index labels keep input row order."""
    df = pd.DataFrame(
        [
            {
                "desig": "ellip_native",
                "epoch": 2455562.5,
                "ecc": 0.5,
                "incl": 12.0,
                "peri_dist": 1.5,
                "peri_arg": 15.0,
                "peri_time": 2455500.0,
                "lon_node": 25.0,
            },
            {
                "desig": "near_ellip",
                "epoch": 2455562.5,
                "ecc": 0.9995,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455562.5,
                "lon_node": 30.0,
            },
            {
                "desig": "para_native",
                "epoch": 2455562.5,
                "ecc": 1.0,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455562.5,
                "lon_node": 30.0,
            },
            {
                "desig": "near_hyper",
                "epoch": 2455562.5,
                "ecc": 1.0005,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455562.5,
                "lon_node": 30.0,
            },
            {
                "desig": "hyper_native",
                "epoch": 2455562.5,
                "ecc": 1.4,
                "incl": 8.0,
                "peri_dist": 2.0,
                "peri_arg": 35.0,
                "peri_time": 2455550.0,
                "lon_node": 45.0,
            },
        ],
        index=[10, 20, 10, 30, 20],
    )

    before = df.copy(deep=True)
    states = table_to_states(df)
    pd.testing.assert_frame_equal(df, before)
    assert table_to_states(df.iloc[:0]) == []
    assert len(states) == len(df)
    assert [s.desig for s in states] == list(df["desig"])

    # Untouched native rows match original conversion bitwise
    orig_native_states = _native_table_to_states(df.iloc[[0, 4]])
    assert np.array_equal(states[0].pos, orig_native_states[0].pos)
    assert np.array_equal(states[0].vel, orig_native_states[0].vel)
    assert np.array_equal(states[4].pos, orig_native_states[1].pos)
    assert np.array_equal(states[4].vel, orig_native_states[1].vel)

    # Non-unit eccentricities must give speeds distinct from the e=1 speed.
    assert not np.array_equal(states[1].vel, states[2].vel)
    assert not np.array_equal(states[3].vel, states[2].vel)

    mu = float(kete.constants.SUN_GM)
    v_near_expected = np.sqrt(mu * (1.0 + 0.9995) / 1.0)
    v_hyper_expected = np.sqrt(mu * (1.0 + 1.0005) / 1.0)
    assert np.isclose(np.linalg.norm(states[1].vel), v_near_expected, rtol=1e-12)
    assert np.isclose(np.linalg.norm(states[3].vel), v_hyper_expected, rtol=1e-12)


def test_eccpara_fix_false_matches_native_kete() -> None:
    """``eccpara_fix=False`` must reproduce plain Kete, bug included."""
    df = pd.DataFrame(
        [
            {
                "desig": "near_ellip",
                "epoch": 2455562.5,
                "ecc": 0.9995,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455500.0,
                "lon_node": 30.0,
            }
        ]
    )
    native = _native_table_to_states(df)[0]
    opted_out = table_to_states(df, eccpara_fix=False)[0]
    np.testing.assert_array_equal(opted_out.pos, native.pos)
    np.testing.assert_array_equal(opted_out.vel, native.vel)

    if keteutils.KETE_ECCPARA_FIX_NEEDED:
        fixed = table_to_states(df)[0]
        assert not np.array_equal(fixed.vel, native.vel)


def test_eccpara_sweep_and_boundaries() -> None:
    """Verify eccentricity sweep and nextafter boundaries across branch limit."""
    e_values = [
        np.nextafter(1.0 - _ECCPARA_LIMIT, 0.0),
        1.0 - _ECCPARA_LIMIT,
        np.nextafter(1.0 - _ECCPARA_LIMIT, 1.0),
        0.9995,
        1.0,
        1.0005,
        np.nextafter(1.0 + _ECCPARA_LIMIT, 1.0),
        1.0 + _ECCPARA_LIMIT,
        np.nextafter(1.0 + _ECCPARA_LIMIT, 2.0),
    ]

    rows = [
        {
            "desig": f"e_{i}",
            "epoch": 2455562.5,
            "ecc": e,
            "incl": 15.0,
            "peri_dist": 1.0,
            "peri_arg": 25.0,
            "peri_time": 2455562.5,
            "lon_node": 35.0,
        }
        for i, e in enumerate(e_values)
    ]
    df = pd.DataFrame(rows)
    states = table_to_states(df)
    assert len(states) == len(e_values)

    mu = float(kete.constants.SUN_GM)
    speeds = [np.linalg.norm(s.vel) for s in states]

    for i in (0, 8):
        expected = _native_table_to_states(df.iloc[[i]])[0]
        np.testing.assert_array_equal(states[i].pos, expected.pos)
        np.testing.assert_array_equal(states[i].vel, expected.vel)

    for i in range(1, 8):
        expected_v = np.sqrt(mu * (1.0 + e_values[i]) / 1.0)
        assert np.isclose(speeds[i], expected_v, rtol=1e-12, atol=0)


def test_invalid_orbital_elements_raise_value_error() -> None:
    """Verify invalid perihelion distance, negative eccentricity, or NaN raise ValueError."""
    bad_rows = [
        {"ecc": 0.9995, "peri_dist": 0.0, "epoch": 2455562.5, "peri_time": 2455562.5},
        {"ecc": 0.9995, "peri_dist": -1.0, "epoch": 2455562.5, "peri_time": 2455562.5},
        {"ecc": -0.1, "peri_dist": 1.0, "epoch": 2455562.5, "peri_time": 2455562.5},
        {
            "ecc": 0.9995,
            "peri_dist": np.nan,
            "epoch": 2455562.5,
            "peri_time": 2455562.5,
        },
        {"ecc": np.nan, "peri_dist": 1.0, "epoch": 2455562.5, "peri_time": 2455562.5},
        {"ecc": 0.9995, "peri_dist": 1.0, "epoch": np.nan, "peri_time": 2455562.5},
    ]
    for bad in bad_rows:
        row_dict = {
            "desig": "bad",
            "incl": 10.0,
            "peri_arg": 20.0,
            "lon_node": 30.0,
            **bad,
        }
        df = pd.DataFrame([row_dict])
        with pytest.raises(ValueError):
            table_to_states(df)


@pytest.mark.parametrize(
    "field", ["peri_dist", "epoch", "peri_time", "incl", "lon_node", "peri_arg"]
)
def test_missing_scalar_element_raises_value_error(field: str) -> None:
    """Missing scalar elements retain the finite-value validation error."""
    row = SimpleNamespace(
        desig="missing",
        ecc=0.9995,
        peri_dist=1.0,
        epoch=2451645.0,
        peri_time=2451545.0,
        incl=23.5,
        lon_node=120.0,
        peri_arg=45.0,
    )
    setattr(row, field, None)
    with pytest.raises(ValueError, match="must all be finite"):
        _elements_to_state(kete, row)


@pytest.mark.parametrize("e", [0.999, 0.9995, 1.0, 1.0005, 1.001])
@pytest.mark.parametrize("dt", [-100.0, 100.0])
def test_independent_numerical_reference_dop853(e: float, dt: float) -> None:
    """Verify patched converter against independent SciPy DOP853 numerical integration."""
    scipy_integrate = pytest.importorskip("scipy.integrate")

    mu = float(kete.constants.SUN_GM)
    q = 1.2
    inc_deg = 23.5
    node_deg = 120.0
    arg_deg = 45.0

    t_peri = 2455562.5
    epoch = t_peri + dt

    rotation = pytest.importorskip("scipy.spatial.transform").Rotation
    orientation = rotation.from_euler("ZXZ", [node_deg, inc_deg, arg_deg], degrees=True)
    normal = orientation.apply([0.0, 0.0, 1.0])
    r0 = orientation.apply([q, 0.0, 0.0])
    v0 = orientation.apply([0.0, np.sqrt(mu * (1.0 + e) / q), 0.0])

    e0 = 0.5 * np.dot(v0, v0) - mu / np.linalg.norm(r0)
    e_expected = -mu * (1.0 - e) / (2.0 * q)
    # Near e=1 the energy is a cancellation of O(mu/q) terms. Allow rounding
    # in the rotation, norms and dot product on that scale, not on net energy.
    np.testing.assert_allclose(
        e0, e_expected, rtol=0, atol=32 * np.finfo(float).eps * mu / q
    )

    h0 = np.cross(r0, v0)
    h_expected = np.sqrt(mu * q * (1.0 + e)) * normal
    np.testing.assert_allclose(h0, h_expected, rtol=1e-12, atol=0)

    def two_body(t: float, y: np.ndarray) -> np.ndarray:
        r = y[:3]
        v = y[3:]
        return np.concatenate([v, -mu * r / (np.linalg.norm(r) ** 3)])

    sol = scipy_integrate.solve_ivp(
        two_body,
        [0.0, dt],
        np.concatenate([r0, v0]),
        method="DOP853",
        rtol=1e-13,
        atol=1e-15,
    )
    assert sol.success

    r_num = sol.y[:3, -1]
    v_num = sol.y[3:, -1]

    e_final = 0.5 * np.dot(v_num, v_num) - mu / np.linalg.norm(r_num)
    assert abs(e_final - e0) < 1e-16
    h_final = np.cross(r_num, v_num)
    assert np.linalg.norm(h_final - h0) / np.linalg.norm(h0) < 1e-12

    df = pd.DataFrame(
        [
            {
                "desig": "c/2026_test",
                "ecc": e,
                "peri_dist": q,
                "epoch": epoch,
                "peri_time": t_peri,
                "incl": inc_deg,
                "lon_node": node_deg,
                "peri_arg": arg_deg,
            }
        ]
    )

    fixed_state = table_to_states(df)[0]
    r_patched = np.array(fixed_state.pos)
    v_patched = np.array(fixed_state.vel)

    assert np.linalg.norm(r_patched - r_num) < 2e-12
    assert np.linalg.norm(v_patched - v_num) < 5e-14

    recovered_e = np.linalg.norm(
        np.cross(v_patched, np.cross(r_patched, v_patched)) / mu
        - r_patched / np.linalg.norm(r_patched)
    )
    np.testing.assert_allclose(recovered_e, e, rtol=0, atol=2e-12)
    assert fixed_state.frame == kete.Frames.Ecliptic
    assert fixed_state.center_id == 10
    assert fixed_state.jd == epoch


def test_orb2state_propagate_passes_corrected_states() -> None:
    """Verify orb2state_propagate passes corrected states to mocked N-body propagator."""
    df = pd.DataFrame(
        [
            {
                "desig": "eccpara",
                "epoch": 2455562.5,
                "ecc": 0.9995,
                "incl": 10.0,
                "peri_dist": 1.0,
                "peri_arg": 20.0,
                "peri_time": 2455562.5,
                "lon_node": 30.0,
            }
        ]
    )

    with patch("kete.propagate_n_body", return_value=[MagicMock()]) as mock_nbody:
        states, _ = keteutils.orb2state_propagate(df, jd=2455600.0)
        assert mock_nbody.called
        passed_states = mock_nbody.call_args[0][0]
        assert len(passed_states) == 1

        mu = float(kete.constants.SUN_GM)
        v_passed = np.linalg.norm(passed_states[0].vel)
        v_expected = np.sqrt(mu * (1.0 + 0.9995) / 1.0)
        v_parabolic = np.sqrt(2.0 * mu / 1.0)

        assert np.isclose(v_passed, v_expected, rtol=1e-12, atol=0)
        assert not np.isclose(v_passed, v_parabolic, rtol=1e-6)


def test_loaded_objects_with_ids_returns_name_id_pairs() -> None:
    """Every loaded SPK object comes back as a (name, NAIF id) pair."""
    pairs = loaded_objects_with_ids()
    assert all(isinstance(n, str) and isinstance(i, int) for n, i in pairs)
    names = dict((i, n) for n, i in pairs)
    assert {10, 399}.issubset(names)
    assert names[399].lower() == "earth"


@pytest.mark.skipif(
    not KETE_GE_3_3, reason="kete (>=3.3) lists an unnamed ID as a string"
)
def test_loaded_objects_with_ids_reads_decimal_names_as_ids(monkeypatch) -> None:
    """kete (>=3.3) lists an ID without a known name as a decimal string."""
    monkeypatch.setattr(kete.spice, "loaded_objects", lambda: ["earth", "-123456"])
    assert loaded_objects_with_ids() == [("earth", 399), ("-123456", -123456)]
