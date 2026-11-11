"""Tests for quantity discovery and the ephemeris HTML controls."""

import json
import re
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from skyloc.plotutils.plot_ephem import plot_ephemeris_plotly, save_plotly_html


def test_auto_axes_show_overview_fields_and_hide_other_fields():
    """Automatic plots show overview quantities and hide discovered fields."""
    pytest.importorskip("plotly")
    frame = pd.DataFrame(
        {
            "H": [15.0, 15.1],
            "vmag": [12.0, 12.1],
            "r_hel": [2.0, 2.1],
            "ra": [120.0, 121.0],
        }
    )

    fig = plot_ephemeris_plotly(np.arange(2), frame)

    traces = {trace.meta["column"]: trace for trace in fig.data}
    assert traces["vmag"].visible is True
    assert traces["r_hel"].visible is True
    assert traces["H"].visible == "legendonly"
    assert traces["ra"].visible == "legendonly"
    assert traces["H"].showlegend is False
    assert traces["vmag"].showlegend is True
    assert traces["H"].meta["auto_extra"] is True
    assert "magnitude" in fig.layout.yaxis.title.text.lower()
    layout = fig.to_plotly_json()["layout"]
    extra_layout = [
        axis
        for key, axis in layout.items()
        if key.startswith("yaxis") and key != "yaxis"
    ]
    assert extra_layout
    assert all(
        axis["autoshift"] is True and axis["automargin"] is True
        for axis in extra_layout
    )


def test_extra_axes_preserve_config_and_can_be_disabled():
    """Extras append without changing supplied styles and can be opted out."""
    pytest.importorskip("plotly")
    frame = pd.DataFrame({"custom": [1.0, 2.0], "vmag": [12.0, 12.1]})
    config = {
        "brightness": {
            "cols": ("vmag",),
            "title": "Visual magnitude",
            "color": "#123456",
            "lw": 3,
            "range": (10.0, 14.0),
        }
    }
    original = {key: dict(value) for key, value in config.items()}

    fig = plot_ephemeris_plotly(np.arange(2), frame, config)
    assert config == original
    traces = {trace.meta["column"]: trace for trace in fig.data}
    assert traces["vmag"].name == "vmag"
    assert traces["vmag"].line.color == "#123456"
    assert traces["vmag"].line.width == 3
    assert list(fig.layout.yaxis.range) == [10.0, 14.0]
    assert traces["custom"].visible == "legendonly"
    assert traces["custom"].showlegend is False

    selected = plot_ephemeris_plotly(
        np.arange(2), frame, config, include_extra_columns=False
    )
    assert [trace.meta["column"] for trace in selected.data] == ["vmag"]


def test_invalid_supplied_axes_fall_back_to_an_extra():
    """A finite extra remains plottable when supplied axes are invalid."""
    pytest.importorskip("plotly")
    frame = pd.DataFrame({"H": [15.0, 15.1]})

    fig = plot_ephemeris_plotly(
        np.arange(2), frame, {"missing": {"cols": ("not_present",)}}
    )

    assert len(fig.data) == 1
    assert fig.data[0].meta["column"] == "H"
    assert fig.data[0].visible is True


def test_all_hidden_explicit_traces_stay_hidden():
    """Automatic fallback does not override curated hidden visibility."""
    pytest.importorskip("plotly")
    frame = pd.DataFrame({"value": [1.0, 2.0]})

    fig = plot_ephemeris_plotly(
        np.arange(2),
        frame,
        {"value": {"cols": ("value",), "initially_hidden": True}},
    )

    assert fig.data[0].visible == "legendonly"
    assert fig.layout.yaxis.visible is False


def test_invalid_axis_sequence_entry_raises_type_error():
    """Axis sequences reject nonmapping entries with the documented error."""
    pytest.importorskip("plotly")

    with pytest.raises(TypeError, match="sequence entries must be mappings"):
        plot_ephemeris_plotly(np.arange(1), pd.DataFrame({"value": [1.0]}), [None])


@pytest.mark.parametrize(
    "values",
    [
        np.ma.array([1.0, 999.0, 3.0], mask=[False, True, False]),
        pd.Series([1.0, pd.NA, 3.0], dtype="Float64"),
    ],
)
def test_masked_and_nullable_values_remain_gaps(values):
    """Masked and nullable values become gaps in traces and shade metadata."""
    pytest.importorskip("plotly")
    frame = {"value": values}
    fig = plot_ephemeris_plotly(
        np.arange(3), frame, {"value": {"cols": ("value",)}}, shade_configs={}
    )

    y = np.asarray(fig.data[0].y, dtype=float)
    assert np.isnan(y[1])
    assert y[1] != 999.0
    assert fig.layout.meta["ephem_shade_data"]["columns"]["value"] == [1.0, None, 3.0]


def test_quantity_panel_metadata_and_script_safe_labels(tmp_path):
    """Quantity controls retain source names and safely embed hostile labels."""
    pytest.importorskip("plotly")
    source_column = "</script><img src=x onerror=alert(1)>"
    frame = pd.DataFrame({source_column: [1.0, 2.0]})
    fig = plot_ephemeris_plotly(
        np.arange(2),
        frame,
        {"custom_axis": {"cols": (source_column,), "names": ("friendly",)}},
    )
    path = tmp_path / "quantity-controls.html"
    save_plotly_html(fig, path, title="<script>title</script>")
    html = path.read_text(encoding="utf-8")

    assert fig.data[0].meta == {
        "column": source_column,
        "unit": None,
        "quantity_group": "custom_axis",
        "auto_extra": False,
    }
    assert "<details open><summary>Quantities</summary>" in html
    assert "quantity-search" in html
    assert "quantity-count" in html
    assert "Restore defaults" in html
    assert "t.column, t.name, label" in html
    assert "&lt;script&gt;title&lt;/script&gt;" in html
    assert "</script><img" not in html
    assert re.search(r"\\u003c/script\\u003e", html, re.IGNORECASE)
    assert "function buildQuantityControls()" in html
    assert "function syncAxisVisibilityFromTraces()" in html
    assert ".plot-wrapper .plotly-graph-div { width: 100% !important; }" in html
    assert '"autosize":true' in html
    assert '"width":1200' not in html


def test_configured_numeric_text_and_boolean_shading_keep_their_values():
    """Explicit numeric text and boolean flags remain valid plot inputs."""
    pytest.importorskip("plotly")
    frame = pd.DataFrame(
        {
            "value": [1.0, 2.0, 3.0],
            "numeric_text": ["4", "5", "6"],
            "quality": [False, True, True],
        }
    )
    times = np.array(["2026-10-20", "2026-10-21", "2026-10-22"], dtype="datetime64[D]")
    fig = plot_ephemeris_plotly(
        times,
        frame,
        {"configured": {"cols": ("numeric_text",)}},
        shade_configs={"quality": {"col": "quality", "range": (1, 1)}},
    )

    traces = {trace.meta["column"]: trace for trace in fig.data}
    np.testing.assert_array_equal(traces["numeric_text"].y, [4.0, 5.0, 6.0])
    assert set(traces) == {"numeric_text", "value"}
    assert len(fig.layout.shapes) == 1
    assert fig.layout.meta["ephem_shade_data"]["columns"]["quality"] == [0.0, 1.0, 1.0]


def test_quantity_controls_can_be_disabled(tmp_path):
    """The no-controls writer path honors the quantity-control option."""
    pytest.importorskip("plotly")
    fig = plot_ephemeris_plotly(
        np.arange(2),
        pd.DataFrame({"value": [1.0, 2.0]}),
        {"value": {"cols": ("value",)}},
    )
    path = tmp_path / "plain.html"
    save_plotly_html(
        fig,
        path,
        add_trace_controls=False,
        add_axis_controls=False,
        add_layout_controls=False,
        add_shade_controls=False,
        add_quantity_controls=False,
    )

    html = path.read_text(encoding="utf-8")
    assert "quantity-controls" not in html


def test_restore_and_axis_visibility_batch_plotly_updates(tmp_path):
    """Restore and axis toggles update many traces with one Plotly redraw."""
    pytest.importorskip("plotly")
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the generated JavaScript behavior check")
    fig = plot_ephemeris_plotly(
        np.arange(2),
        pd.DataFrame({"value": [1.0, 2.0]}),
        {"value": {"cols": ("value",)}},
    )
    fig.update_traces(showlegend=False)
    path = tmp_path / "batch-controls.html"
    save_plotly_html(fig, path)
    assert '"showlegend": false' in path.read_text(encoding="utf-8")
    harness = r"""
const fs = require("fs");
const vm = require("vm");
const html = fs.readFileSync(process.argv[1], "utf8");
const scripts = [...html.matchAll(/<script(?:\s[^>]*)?>([\s\S]*?)<\/script>/gi)].map(m => m[1]);
const app = scripts.find(script => script.includes("const TRACE ="));
function extract(name) {
  const start = app.indexOf("function " + name + "(");
  if (start < 0) throw new Error("Missing function " + name);
  const open = app.indexOf("{", start);
  let depth = 0, quote = null, escaped = false;
  for (let i = open; i < app.length; i++) {
    const c = app[i];
    if (quote) {
      if (escaped) escaped = false;
      else if (c === "\\") escaped = true;
      else if (c === quote) quote = null;
    } else if (c === '"' || c === "'") quote = c;
    else if (c === "{") depth++;
    else if (c === "}" && --depth === 0) return app.slice(start, i + 1);
  }
  throw new Error("Unclosed function " + name);
}
const TRACE = Array.from({length: 53}, (_, i) => ({
  index: i, axis: i === 0 ? "y" : "y" + (i + 1),
  autoExtra: i !== 0, defaultVisible: i === 0,
  visible: i === 7, showlegend: false, _visibleInput: {checked: i === 7},
  _quantityInput: {checked: i === 7}
}));
const AXES = Array.from({length: 53}, (_, i) => ({
  axis_id: i === 0 ? "y" : "y" + (i + 1),
  layout_key: i === 0 ? "yaxis" : "yaxis" + (i + 1),
  visible: false, _axisInput: {checked: false}
}));
let restyles = [], relayouts = [];
const count = {textContent: ""};
const context = vm.createContext({
  TRACE, AXES, restyles, relayouts, count, PLOT_ID: "plot", ADD_QUANTITY_CONTROLS: true,
  document: {getElementById: id => id === "quantity-count" ? count : {}},
  Plotly: {
    restyle: (plot, update, indices) => restyles.push({update, indices}),
    relayout: (plot, update) => relayouts.push(update)
  },
  setTraceControlBlockAxisState: () => {}
});
const names = ["traceVisible", "setTraceVisibleState", "setAxisLayoutVisible",
  "updateQuantityCount", "relayout", "syncAxisVisibilityFromTraces",
  "restyleTraceVisibility", "restoreQuantityDefaults", "toggleAxis"];
const operations = names.map(extract).join("\n") +
  "\nrestoreQuantityDefaults();" +
  "toggleAxis('y17', true);" +
  "globalThis.result = JSON.stringify({restyles: restyles.length, relayouts: relayouts.length, traceVisible: TRACE.map(t => t.visible), count: count.textContent, first: restyles[0].update, second: restyles[1].update, secondIndices: restyles[1].indices});";
vm.runInContext(operations, context);
console.log(context.result);
"""
    result = subprocess.run(
        [node, "-e", harness, str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    state = json.loads(result.stdout)
    assert len(state["traceVisible"]) == 53
    assert state["traceVisible"][0] is True
    assert state["traceVisible"][16] is True
    assert state["restyles"] == 2
    assert state["relayouts"] == 2
    assert len(state["first"]["visible"]) == 53
    assert len(state["first"]["showlegend"]) == 53
    assert state["first"]["showlegend"][0] is False
    assert state["first"]["showlegend"][1] is False
    assert state["secondIndices"] == [16]
    assert state["second"]["showlegend"] == [True]
