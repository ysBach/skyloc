"""Tests for ephemeris plotting CLI defaults."""

import numpy as np
import pandas as pd
import pytest

from skyloc.cli.plot_ephem import _build_default_axis_configs
from skyloc.plotutils import plot_ephem
from skyloc.plotutils.plot_ephem import plot_ephemeris_plotly, save_plotly_html


def test_default_axis_configs_add_subpoint_lat_lon_pairs():
    """Subpoint latitude and longitude pairs get hidden default y axes."""
    df = pd.DataFrame(
        {
            "subsol_lat": [10.0],
            "subobs_lat": [20.0],
            "subsol_lon": [30.0],
            "subobs_lon": [40.0],
        }
    )

    configs = _build_default_axis_configs(df)

    assert configs["sub_lat"]["cols"] == ("subsol_lat", "subobs_lat")
    assert configs["sub_lat"]["names"] == ("subsol_lat", "subobs_lat")
    assert configs["sub_lat"]["dash"] == ("solid", "dot")
    assert configs["sub_lat"]["unit"] == "deg"
    assert configs["sub_lat"]["initially_hidden"] is True
    assert configs["sub_lon"]["cols"] == ("subsol_lon", "subobs_lon")
    assert configs["sub_lon"]["names"] == ("subsol_lon", "subobs_lon")
    assert configs["sub_lon"]["dash"] == ("solid", "dot")
    assert configs["sub_lon"]["unit"] == "deg"
    assert configs["sub_lon"]["initially_hidden"] is True


def test_default_axis_configs_group_hidden_coordinate_axes():
    """RA/Dec, ecliptic, and galactic columns share hidden coordinate axes."""
    df = pd.DataFrame(
        {
            "ra": [1.0],
            "dec": [2.0],
            "hel_ecl_lon": [10.0],
            "obs_ecl_lon": [20.0],
            "hel_ecl_lat": [30.0],
            "obs_ecl_lat": [40.0],
            "glx_lon": [50.0],
            "glx_lat": [60.0],
        }
    )

    configs = _build_default_axis_configs(df)

    assert "ra" not in configs
    assert "dec" not in configs
    assert "ecl_lon" not in configs
    assert "ecl_lat" not in configs
    assert "gal_lon" not in configs
    assert "gal_lat" not in configs
    assert configs["longitude"]["cols"] == (
        "ra",
        "hel_ecl_lon",
        "obs_ecl_lon",
        "glx_lon",
    )
    assert configs["longitude"]["title"] == "Longitude [deg]"
    assert configs["longitude"]["unit"] == "deg"
    assert configs["longitude"]["initially_hidden"] is True
    assert configs["latitude"]["cols"] == (
        "dec",
        "hel_ecl_lat",
        "obs_ecl_lat",
        "glx_lat",
    )
    assert configs["latitude"]["title"] == "Latitude [deg]"
    assert configs["latitude"]["unit"] == "deg"
    assert configs["latitude"]["initially_hidden"] is True


def test_default_axis_configs_add_single_subpoint_latitude():
    """Single available subpoint column gets tuple lengths of one."""
    df = pd.DataFrame({"subsol_lat": [10.0]})

    configs = _build_default_axis_configs(df)

    assert configs["sub_lat"]["cols"] == ("subsol_lat",)
    assert configs["sub_lat"]["names"] == ("subsol_lat",)
    assert configs["sub_lat"]["dash"] == ("solid",)
    assert len(configs["sub_lat"]["color"]) == 1
    assert configs["sub_lat"]["initially_hidden"] is True
    assert "sub_lon" not in configs


def test_default_axis_configs_omit_missing_subpoint_axes():
    """Missing subpoint columns do not add subpoint axes."""
    configs = _build_default_axis_configs(pd.DataFrame({"ra": [1.0], "dec": [2.0]}))

    assert "sub_lat" not in configs
    assert "sub_lon" not in configs


def test_hidden_coordinate_axes_render_legendonly():
    """Coordinate axes are available but hidden in the initial figure."""
    pytest.importorskip("plotly")
    df = pd.DataFrame(
        {
            "jd_utc": [2460000.5, 2460001.5],
            "vmag": [12.0, 12.1],
            "ra": [1.0, 2.0],
            "dec": [3.0, 4.0],
            "subsol_lat": [5.0, 6.0],
        }
    )

    fig = plot_ephemeris_plotly(
        np.arange(len(df)),
        df,
        axis_configs=_build_default_axis_configs(df),
    )

    visible_by_name = {trace.name: trace.visible for trace in fig.data}
    assert visible_by_name["vmag"] is True
    assert visible_by_name["ra"] == "legendonly"
    assert visible_by_name["dec"] == "legendonly"
    assert visible_by_name["subsol_lat"] == "legendonly"


def test_rate_axes_render_legendonly_by_default():
    """Rate axes are available but hidden in the figure by default."""
    pytest.importorskip("plotly")
    df = pd.DataFrame(
        {
            "jd_utc": [2460000.5, 2460001.5],
            "vmag": [12.0, 12.1],
            "racosdec_rate": [0.1, 0.2],
            "dec_rate": [0.3, 0.4],
        }
    )

    fig = plot_ephemeris_plotly(
        np.arange(len(df)),
        df,
        axis_configs=_build_default_axis_configs(df),
    )

    visible_by_name = {trace.name: trace.visible for trace in fig.data}
    assert visible_by_name["vmag"] is True
    assert visible_by_name["racosdec_rate"] == "legendonly"
    assert visible_by_name["dec_rate"] == "legendonly"


def test_saved_html_uses_style_panel_and_axis_style_coupling(tmp_path):
    """Generated HTML labels trace controls as Style and syncs with Axes."""
    pytest.importorskip("plotly")
    df = pd.DataFrame(
        {
            "vmag": [12.0, 12.1],
            "ra": [1.0, 2.0],
            "dec": [3.0, 4.0],
        }
    )
    output = tmp_path / "plot.html"

    plot_ephemeris_plotly(
        np.arange(len(df)),
        df,
        axis_configs=_build_default_axis_configs(df),
        output_html=output,
    )
    html = output.read_text()

    assert "<summary>Style</summary>" in html
    assert "<summary>Traces</summary>" not in html
    assert 't._styleBlock.style.display = axisVisible ? "" : "none"' in html
    assert "t._visibleInput.checked = !!axisVisible" not in html
    assert "axis._axisInput = chk" in html
    assert "plotly_restyle" in html
    assert "syncAxisVisibilityFromTraces()" in html


def test_generated_ephemeris_y_axes_use_automatic_ticks():
    """Generated y axes request automatic ticks from the active Plotly engine."""
    pytest.importorskip("plotly")
    df = pd.DataFrame({"vmag": [12.0, 12.1], "ra": [1.0, 2.0]})

    fig = plot_ephemeris_plotly(np.arange(len(df)), df)

    for axis_key, axis in fig.to_plotly_json()["layout"].items():
        if axis_key.startswith("yaxis"):
            assert axis["tickmode"] == "auto"


@pytest.mark.parametrize("template_tickmode", ["array", "sync"])
def test_save_plotly_html_preserves_y_tick_intent(
    monkeypatch, tmp_path, template_tickmode
):
    """HTML export keeps explicit and inherited y-axis tick choices."""
    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    fig = go.Figure()
    fig.update_layout(
        yaxis={"tickmode": "sync"},
        yaxis2={"overlaying": "y", "tickmode": "linear", "dtick": 2},
        yaxis3={"overlaying": "y", "tickvals": [1, 3]},
        yaxis4={"overlaying": "y"},
        yaxis5={"overlaying": "y", "dtick": 5},
        yaxis6={"overlaying": "y", "tickvals": [0, 2]},
        yaxis7={"overlaying": "y", "tick0": 1},
        template={
            "layout": {
                "yaxis": {"tickmode": template_tickmode},
            }
        },
    )
    fig.add_trace(go.Scatter(y=[1, 2], yaxis="y8"))
    captured = {}

    def capture_html(export_fig, **kwargs):
        captured["figure"] = export_fig
        return "<div></div>"

    monkeypatch.setattr(plot_ephem.pio, "to_html", capture_html)
    output = tmp_path / "ticks.html"
    save_plotly_html(fig, output)
    saved_layout = captured["figure"].to_plotly_json()["layout"]

    assert "xaxis" not in saved_layout
    assert saved_layout["yaxis"]["tickmode"] == "sync"
    assert saved_layout["yaxis2"]["tickmode"] == "linear"
    assert "tickmode" not in saved_layout["yaxis3"]
    assert "tickmode" not in saved_layout["yaxis4"]
    assert "tickmode" not in saved_layout["yaxis5"]
    assert "tickmode" not in saved_layout["yaxis6"]
    assert "tickmode" not in saved_layout["yaxis7"]
    assert "yaxis8" not in saved_layout
    assert "yaxis8" not in fig.to_plotly_json()["layout"]


def test_save_plotly_html_sets_auto_on_implicit_y_axis(monkeypatch, tmp_path):
    """Export adds an automatic mode to trace-referenced implicit y axes."""
    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    fig = go.Figure(go.Scatter(y=[1, 2], yaxis="y2"))
    fig.update_layout(yaxis3={"tick0": 0}, yaxis4={"showgrid": False})
    source_layout = fig.to_plotly_json()["layout"]
    captured = {}

    def capture_html(export_fig, **kwargs):
        captured["figure"] = export_fig
        return "<div></div>"

    monkeypatch.setattr(plot_ephem.pio, "to_html", capture_html)
    save_plotly_html(fig, tmp_path / "implicit-y.html")

    assert captured["figure"].layout.yaxis2.tickmode == "auto"
    saved_layout = captured["figure"].to_plotly_json()["layout"]
    assert "tickmode" not in saved_layout["yaxis3"]
    assert saved_layout["yaxis4"]["tickmode"] == "auto"
    assert fig.to_plotly_json()["layout"] == source_layout


def test_save_plotly_html_no_controls_exports_normalized_copy(monkeypatch, tmp_path):
    """The plain HTML path also exports a normalized copy without mutation."""
    pytest.importorskip("plotly")
    import plotly.graph_objects as go

    fig = go.Figure(go.Scatter(y=[1, 2]))
    fig.update_layout(title="Original", yaxis={"range": [-1, 3]})
    source_layout = fig.to_plotly_json()["layout"]
    captured = {}

    def capture_write_html(export_fig, *args, **kwargs):
        captured["figure"] = export_fig
        return None

    monkeypatch.setattr(go.Figure, "write_html", capture_write_html)
    save_plotly_html(
        fig,
        tmp_path / "plain.html",
        add_trace_controls=False,
        add_axis_controls=False,
        add_layout_controls=False,
        add_shade_controls=False,
        add_quantity_controls=False,
    )

    assert captured["figure"].layout.yaxis.tickmode == "auto"
    assert fig.to_plotly_json()["layout"] == source_layout
