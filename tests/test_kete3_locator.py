"""Regression tests for the kete locator and non-grav models."""

from __future__ import annotations

import warnings
from pathlib import Path

import kete
import numpy as np
import pandas as pd
import pytest

from skyloc.core import locator_twice
from skyloc.keteutils._kete_import import KETE_GE_3_3
from skyloc.keteutils.fov import make_cone_fov, make_omni_fov
from skyloc.keteutils.propagate import make_nongravs_models, table_to_states


def test_locator_twice_second_stage_checks_only_fields_with_candidates() -> None:
    """The second stage checks only the fields with first-stage detections."""
    start_jd = 2460000.0
    obs_jd = start_jd + 1.0

    orb = pd.DataFrame(
        {
            "desig": ["comet_1", "comet_2"],
            "ecc": [0.1, 0.2],
            "incl": [1.0, 2.0],
            "peri_dist": [2.0, 2.3],
            "peri_arg": [0.0, 5.0],
            "lon_node": [0.0, 5.0],
            "peri_time": [start_jd, start_jd],
            "epoch": [start_jd, start_jd],
            "H": [10.0, 11.0],
            "G": [0.15, 0.15],
        }
    )

    _, fov1 = make_cone_fov("obs_field1", obs_jd, 0.0, 0.0, radius_deg=60.0)
    _, fov2 = make_cone_fov("obs_field2", obs_jd, 180.0, 0.0, radius_deg=10.0)
    fovs = [fov1, fov2]

    sl1, sl2 = locator_twice(
        fovs=fovs,
        orb=orb,
        non_gravs=(False, False),
        jd0=(start_jd, start_jd),
        dt_limit=None,
        include_asteroids=(False, True),
    )
    assert len(sl1.fov_check_simstates) == 1
    assert len(sl2.fov_check_simstates) == 1
    assert set(sl2.fovc.fov_desigs) == {"obs_field1"}


@pytest.mark.skipif(
    not KETE_GE_3_3,
    reason="Requires kete (>=3.3) fov_state_check with non_gravs support",
)
@pytest.mark.parametrize("cache_as_path", [False, True])
def test_locator_twice_kete3_reordered_start_states_and_nongravs(
    cache_as_path: bool, tmp_path: Path
) -> None:
    """Verify locator_twice with reordered/partial cached start states and two distinct nongrav models."""
    start_jd = 2460000.0
    obs_jd = start_jd + 2.0

    orb = pd.DataFrame(
        {
            "desig": ["comet_1", "comet_2", "comet_3"],
            "ecc": [0.2, 0.3, 0.4],
            "incl": [8.0, 12.0, 15.0],
            "peri_dist": [2.2, 2.5, 3.0],
            "peri_arg": [30.0, 45.0, 60.0],
            "lon_node": [50.0, 70.0, 90.0],
            "peri_time": [start_jd, start_jd, start_jd],
            "epoch": [start_jd, start_jd, start_jd],
            "H": [10.0, 11.0, 12.0],
            "G": [0.15, 0.15, 0.15],
            "M1": [np.nan, np.nan, np.nan],
            "M2": [np.nan, np.nan, np.nan],
            "K1": [np.nan, np.nan, np.nan],
            "K2": [np.nan, np.nan, np.nan],
            "PC": [np.nan, np.nan, np.nan],
            "A1": [0.0, 0.0, 0.0],
            "A2": [1.2e-6, -2.4e-6, 3.0e-6],
            "is_comet": [True, True, True],
            "A3": [0.0, 0.0, 0.0],
            "DT": [0.0, 0.0, 0.0],
        }
    )

    # Observer placed ~2 days after the start epoch, using non-degenerate OmniDirectionalFOV
    _, fov = make_omni_fov("geocenter", obs_jd, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    all_states = table_to_states(orb)
    # Partial and reordered cache supplying only comet_2 and comet_1 (comet_3 omitted)
    cached_states = [all_states[1], all_states[0]]
    reordered_simstates = kete.SimultaneousStates(cached_states)
    if cache_as_path:
        cache_input: kete.SimultaneousStates | Path = tmp_path / "cache.parquet"
        reordered_simstates.save_parquet(str(cache_input))
    else:
        cache_input = reordered_simstates

    sl1, sl2 = locator_twice(
        fovs=[fov],
        orb=orb,
        simstates=cache_input,
        non_gravs=(False, True),
        jd0=(start_jd, start_jd),
        dt_limit=None,
        include_asteroids=(False, True),
    )

    # Expected start states must be the supplied reordered cache, not sl2.states_propagated_jd0
    expected_states = cached_states

    # Derive native expected model list in expected start-state order by designation
    models_by_desig = dict(zip(orb["desig"], make_nongravs_models(orb, m_ng=True)))
    expected_models = [models_by_desig[s.desig] for s in expected_states]

    native_simstas = kete.fov.fov_state_check(
        expected_states,
        [fov],
        include_asteroids=True,
        non_gravs=expected_models,
    )

    # Check that a deliberate model swap measurably changes the native trajectory
    swapped_models = [expected_models[1], expected_models[0]]
    swapped_simstas = kete.fov.fov_state_check(
        expected_states,
        [fov],
        include_asteroids=True,
        non_gravs=swapped_models,
    )
    pos_diff = np.linalg.norm(
        np.array(swapped_simstas[0].states[0].pos)
        - np.array(native_simstas[0].states[0].pos)
    )
    assert pos_diff > 1e-10

    # Compare returned states with exact zero absolute tolerance
    assert len(sl2.fov_check_simstates) == len(native_simstas)
    for sl2_sim, nat_sim in zip(sl2.fov_check_simstates, native_simstas):
        assert len(sl2_sim.states) == len(nat_sim.states)
        for s_actual, s_expected in zip(sl2_sim.states, nat_sim.states):
            assert s_actual.desig == s_expected.desig
            np.testing.assert_array_equal(s_actual.pos, s_expected.pos)
            np.testing.assert_array_equal(s_actual.vel, s_expected.vel)


@pytest.mark.skipif(not KETE_GE_3_3, reason="kete_ipac (v1.x) uses dt_limit")
def test_kete3_warns_when_dt_limit_is_ignored(monkeypatch) -> None:
    """kete (>=3.3) warns for a dt_limit value it does not use, and not for None."""
    import skyloc.core as core_mod
    from skyloc.keteutils._kete_compat import fov_state_check

    monkeypatch.setattr(kete.fov, "fov_state_check", lambda *a, **kw: [])
    with pytest.warns(UserWarning, match=r"dt_limit is ignored with kete \(>=3\.3\)"):
        fov_state_check([], [], dt_limit=3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fov_state_check([], [], dt_limit=None)

    def stop(*args, **kwargs):
        raise RuntimeError("stop after the dt_limit check")

    monkeypatch.setattr(core_mod, "SSOLocator", stop)
    with pytest.warns(UserWarning, match=r"dt_limit\[0\] and dt_limit\[1\] ignored"):
        with pytest.raises(RuntimeError, match="stop after"):
            locator_twice([], pd.DataFrame(), dt_limit=(5.0, 0.5))
    with pytest.warns(UserWarning, match=r"^dt_limit\[0\] ignored"):
        with pytest.raises(RuntimeError, match="stop after"):
            locator_twice([], pd.DataFrame(), dt_limit=5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="stop after"):
            locator_twice([], pd.DataFrame(), dt_limit=None)


@pytest.mark.skipif(not KETE_GE_3_3, reason="kete_ipac (v1.x) needs both stages")
@pytest.mark.parametrize("jd0_kind", ["float", "none"])
def test_locator_twice_skips_second_stage_with_same_settings(jd0_kind: str) -> None:
    """kete (>=3.3) skips the second stage only if both stages are the same."""
    start_jd = 2460000.0
    jd0 = (start_jd, start_jd) if jd0_kind == "float" else None
    orb = pd.DataFrame(
        {
            "desig": ["obj_1", "obj_2"],
            "ecc": [0.1, 0.2],
            "incl": [1.0, 2.0],
            "peri_dist": [2.0, 2.3],
            "peri_arg": [0.0, 5.0],
            "lon_node": [0.0, 5.0],
            "peri_time": [start_jd, start_jd],
            "epoch": [start_jd, start_jd],
            "H": [10.0, 11.0],
            "G": [0.15, 0.15],
            "is_comet": [False, False],
        }
    )
    _, fov = make_cone_fov("obs_field", start_jd + 1.0, 0.0, 0.0, radius_deg=60.0)
    kwargs = dict(fovs=[fov], orb=orb, jd0=jd0)

    sl1, sl2 = locator_twice(include_asteroids=(True, True), **kwargs)
    assert sl2 is sl1
    assert sl1.eph is not None and len(sl1.eph) > 0

    sl1, sl2 = locator_twice(include_asteroids=(False, True), **kwargs)
    assert sl2 is not sl1
    assert sorted(sl2.eph["desig"]) == sorted(sl1.orb["desig"][sl1.orb_infov_mask])


@pytest.mark.parametrize("jd0_kind", ["float", "none"])
def test_locator_twice_second_stage_reuses_first_stage_states(
    jd0_kind: str, monkeypatch
) -> None:
    """The second stage reuses the first-stage states only with equal forces."""
    import skyloc.core as core_mod

    start_jd = 2460000.0
    jd0 = (start_jd, start_jd) if jd0_kind == "float" else None
    orb = pd.DataFrame(
        {
            "desig": ["obj_1", "obj_2"],
            "ecc": [0.1, 0.2],
            "incl": [1.0, 2.0],
            "peri_dist": [2.0, 2.3],
            "peri_arg": [0.0, 5.0],
            "lon_node": [0.0, 5.0],
            "peri_time": [start_jd, start_jd],
            "epoch": [start_jd, start_jd],
            "H": [10.0, 11.0],
            "G": [0.15, 0.15],
            "is_comet": [False, False],
        }
    )
    _, fov = make_cone_fov("obs_field", start_jd + 1.0, 0.0, 0.0, radius_deg=60.0)
    calls = []

    def counting_propagate(states, *args, **kwargs):
        calls.append(len(states))
        return propagate_n_body(states, *args, **kwargs)

    propagate_n_body = core_mod.propagate_n_body
    monkeypatch.setattr(core_mod, "propagate_n_body", counting_propagate)
    kwargs = dict(
        fovs=[fov],
        orb=orb,
        jd0=jd0,
        non_gravs=(False, False),
        dt_limit=(0.5, None) if not KETE_GE_3_3 else None,
        use_spice_for_loaded=(True, False),
    )

    sl1, sl2 = locator_twice(include_asteroids=(False, False), **kwargs)
    assert sl2 is not sl1
    assert calls == [2]
    first = {st.desig: list(st.pos) for st in sl1.states_propagated_jd0}
    for st in sl2.states_propagated_jd0:
        assert list(st.pos) == first[st.desig]

    calls.clear()
    locator_twice(include_asteroids=(False, True), **kwargs)
    assert len(calls) == 2


@pytest.mark.parametrize("keep_comets", [True, False])
def test_locator_twice_vmag_max_keeps_objects_bright_in_any_fov(
    keep_comets: bool,
) -> None:
    """`vmag_max` keeps an object if it is bright enough in at least one FOV."""
    start_jd = 2460000.0
    nan = np.nan
    orb = pd.DataFrame(
        {
            "desig": ["bright", "edge", "faint", "no_mag", "comet"],
            "ecc": [0.1, 0.1, 0.1, 0.1, 0.1],
            "incl": [1.0, 2.0, 3.0, 4.0, 5.0],
            "peri_dist": [2.0, 1.2, 2.3, 2.5, 2.1],
            "peri_arg": [0.0, 30.0, 60.0, 90.0, 120.0],
            "lon_node": [0.0, 40.0, 80.0, 120.0, 160.0],
            "peri_time": [start_jd] * 5,
            "epoch": [start_jd] * 5,
            "H": [5.0, 18.0, 30.0, nan, nan],
            "G": [0.15, 0.15, 0.15, nan, nan],
            "M1": [nan, nan, nan, nan, 30.0],
            "K1": [nan, nan, nan, nan, 10.0],
        }
    )
    fovs = [
        make_omni_fov("obs_a", start_jd + 1.0)[1],
        make_omni_fov("obs_b", start_jd + 150.0)[1],
    ]
    kwargs = {
        "fovs": fovs,
        "orb": orb,
        "jd0": (start_jd, start_jd),
        "non_gravs": (False, False),
        "include_asteroids": (False, False),
        "use_spice_for_loaded": (False, False),
    }
    _, sl_all = locator_twice(**kwargs)
    vmag = sl_all.eph.pivot(index="desig", columns="obsid", values="vmag")
    edge = vmag.loc["edge"].astype(float)
    assert abs(edge["obs_a"] - edge["obs_b"]) > 0.1
    vmag_max = float(edge.mean())  # "edge" is brighter than this in one FOV only
    assert vmag.loc["bright"].max() < vmag_max < vmag.loc["faint"].min()
    assert vmag.loc["comet"].min() > vmag_max

    sl1, sl2 = locator_twice(vmag_max=vmag_max, keep_comets=keep_comets, **kwargs)
    expected = {"bright", "edge", "no_mag"} | ({"comet"} if keep_comets else set())
    assert set(sl1.fov_check_objids) == expected
    assert set(sl1.orb["desig"][sl1.orb_infov_mask]) == expected
    assert set(sl2.eph["desig"]) == expected
    assert (sl2.eph["desig"] == "edge").sum() == 2
