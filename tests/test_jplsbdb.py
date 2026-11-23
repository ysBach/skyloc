"""SBDB query contracts without live network requests."""

import pandas as pd
import pytest

from skyloc import jplsbdb


class _Response:
    """Stand-in for `requests.Response` that returns a fixed JSON payload."""

    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


@pytest.mark.parametrize("option", ["sb_sat", "sb_xfrag"])
@pytest.mark.parametrize("value", [False, True])
def test_boolean_filters_are_encoded(option: str, value: bool) -> None:
    query = jplsbdb.SBDBQuery(**{option: value})
    assert query._params[option.replace("_", "-")] == int(value)


def test_first_page_can_start_at_zero() -> None:
    query = jplsbdb.SBDBQuery(limit=10, limit_from=0)
    assert query._params["limit"] == 10
    assert query._params["limit-from"] == 0


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 1.5},
        {"limit": "10"},
        {"limit": True},
        {"limit": 10, "limit_from": 0.5},
        {"sort": 1},
        {"sb_sat": "false"},
        {"sb_xfrag": 1},
        {"sb_cdata": {"AND": []}},
    ],
)
def test_invalid_parameter_types_raise(params: dict) -> None:
    with pytest.raises(TypeError):
        jplsbdb.SBDBQuery(**params)


@pytest.mark.parametrize(
    "params",
    [
        {"limit": 0},
        {"limit": -1},
        {"limit": 10, "limit_from": -1},
        {"limit_from": 0},
        {"info": "unknown"},
        {"sb_defs": "unknown"},
        {"sb_kind": "unknown"},
    ],
)
def test_invalid_parameter_values_raise(params: dict) -> None:
    with pytest.raises(ValueError):
        jplsbdb.SBDBQuery(**params)


@pytest.mark.parametrize(
    "params, expected",
    [
        ({"info": "count"}, {"info": "count"}),
        ({"sb_defs": "class"}, {"sb-defs": "class"}),
        (
            {"info": "field", "sb_defs": "all"},
            {"info": "field", "sb-defs": "all"},
        ),
    ],
)
def test_information_queries_return_independent_metadata(
    monkeypatch: pytest.MonkeyPatch, params: dict, expected: dict
) -> None:
    payload = {
        "signature": {"version": "1.0"},
        "info": {"count": {"an": "2"}},
    }
    monkeypatch.setattr(
        jplsbdb.requests, "get", lambda *args, **kwargs: _Response(payload)
    )
    query = jplsbdb.SBDBQuery(**params, limit="ignored in information mode")
    assert query._params == expected

    result = query.query()
    assert result == payload
    result["info"]["count"]["an"] = "changed by caller"
    assert query.query()["info"]["count"]["an"] == "2"


@pytest.mark.parametrize("convert_flags", [False, True])
def test_query_preserves_requested_boolean_representation(
    monkeypatch: pytest.MonkeyPatch, convert_flags: bool
) -> None:
    fields = ["pdes", "neo", "pha", "two_body", "e"]
    payload = {
        "signature": {"version": "1.0"},
        "fields": fields,
        "data": [["1", "N", "N", "F", "0.1"], ["2", "Y", "Y", "T", "0.2"]],
    }
    monkeypatch.setattr(
        jplsbdb.requests, "get", lambda *args, **kwargs: _Response(payload)
    )

    result = jplsbdb.SBDBQuery(fields=fields).query(
        neo2bool=convert_flags,
        pha2bool=convert_flags,
        twobody2bool=convert_flags,
    )

    for col, raw_values in [
        ("neo", ["N", "Y"]),
        ("pha", ["N", "Y"]),
        ("two_body", ["F", "T"]),
    ]:
        if convert_flags:
            assert pd.api.types.is_bool_dtype(result[col])
            assert result.loc[result[col], "pdes"].tolist() == ["2"]
        else:
            assert result[col].tolist() == raw_values
    assert result["e"].tolist() == [0.1, 0.2]
