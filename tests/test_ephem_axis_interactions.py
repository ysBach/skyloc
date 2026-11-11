"""Regression tests for ephemeris axis editing and unit metadata."""

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from astropy import units as u
from astropy.table import QTable

from skyloc.plotutils.ephem_columns import build_extra_axis_configs
from skyloc.plotutils.plot_ephem import plot_ephemeris_plotly, save_plotly_html

ROOT = Path(__file__).resolve().parents[1]
EDITOR_ASSET = ROOT / "src/skyloc/plotutils/ephem_axis_controls.js"
NODE_HARNESS = Path(__file__).with_name("ephem_axis_harness.cjs")
POINTER_HARNESS = Path(__file__).with_name("ephem_axis_pointer_harness.cjs")


def test_extra_axes_normalize_equivalent_au_units_and_keep_unknown_units_empty():
    """Equivalent AU spellings share canonical metadata; unknown units stay empty."""
    table = QTable(
        {
            "r_hel": [1.0, 2.0] * u.au,
            "r": [3.0, 4.0] * u.Unit("AU"),
            "unregistered_distance": [5.0, 6.0],
        }
    )

    configs = build_extra_axis_configs(table)

    assert configs["extra_r_hel"]["unit"] == str(u.au)
    assert configs["extra_r"]["unit"] == str(u.au)
    assert "unit" not in configs["extra_unregistered_distance"]


def test_manual_axis_unit_is_preserved_in_trace_metadata():
    """A manually declared unit reaches the plotted trace metadata unchanged."""
    pytest.importorskip("plotly")
    table = QTable({"range_rate": [1.0, 2.0] * (u.km / u.s)})

    fig = plot_ephemeris_plotly(
        np.arange(2),
        table,
        {"range_rate_axis": {"cols": ("range_rate",), "unit": "km/s"}},
        include_extra_columns=False,
    )

    assert fig.data[0].meta["unit"] == "km/s"


def test_axis_editor_asset_is_embedded_in_standalone_html(tmp_path):
    """Standalone HTML embeds the editor and has no remote script dependency."""
    pytest.importorskip("plotly")
    fig = plot_ephemeris_plotly(
        np.arange(2),
        QTable({"range_rate": [1.0, 2.0] * (u.km / u.s)}),
        {"range_rate_axis": {"cols": ("range_rate",), "unit": "km/s"}},
        include_extra_columns=False,
    )
    destination = tmp_path / "ephemeris.html"

    save_plotly_html(fig, destination, standalone=True)

    html = destination.read_text(encoding="utf-8")
    assert "function createEphemAxisEditor" in html
    assert not re.search(r"<script\b[^>]*\bsrc\s*=", html, re.IGNORECASE)


def test_axis_editor_interactions_headlessly():
    """Axis merge, movement, split, undo, and reset preserve plot state."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the headless axis editor check")

    subprocess.run(
        [node, str(NODE_HARNESS), str(EDITOR_ASSET)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_axis_editor_pointer_interactions_headlessly():
    """Pointer previews, drops, cancellation, and rendered axis positions work."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the headless pointer check")

    subprocess.run(
        [node, str(POINTER_HARNESS), str(EDITOR_ASSET)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_shade_refresh_rebuilds_axis_references(tmp_path: Path) -> None:
    """Shade replacement finishes before Plotly rebuilds axis references."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required for the shade redraw check")
    pytest.importorskip("plotly")
    fig = plot_ephemeris_plotly(
        np.arange(2),
        QTable({"range_rate": [1.0, 2.0] * (u.km / u.s)}),
        {"range": {"cols": ("range_rate",), "unit": "km/s"}},
        include_extra_columns=False,
    )
    output = save_plotly_html(fig, tmp_path / "shades.html")
    source = output.read_text(encoding="utf-8")
    start = source.index("function refreshShades() {")
    end = source.index("function renderDateShadeControls()", start)
    function_path = tmp_path / "refresh-shades.js"
    function_path.write_text(source[start:end], encoding="utf-8")
    runner = r"""
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const events = [];
const plot = {};
const refresh = vm.runInNewContext('(' + fs.readFileSync(process.argv[1], 'utf8') + ')', {
  PLOT_ID: 'plot', DATE_SHADES: [], computeShadeShapes: () => [],
  document: {getElementById: () => plot},
  relayout(update) {
    assert.equal(JSON.stringify(update), '{"shapes":[]}');
    events.push('replace shapes');
    return Promise.resolve().then(() => events.push('replacement complete'));
  },
  Plotly: {redraw(target) {
    assert.equal(target, plot);
    events.push('rebuild axis references');
    return Promise.resolve();
  }}
});
refresh().then(() => assert.deepEqual(events, [
  'replace shapes', 'replacement complete', 'rebuild axis references'
])).catch(error => {console.error(error); process.exitCode = 1;});
"""
    subprocess.run(
        [node, "-e", runner, str(function_path)],
        check=True,
        capture_output=True,
        text=True,
    )
