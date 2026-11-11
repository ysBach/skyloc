"""Query JPL Horizons ephemeris CLI tool.

Queries JPL Horizons via :func:`~skyloc.jplhorizons.horizons_quick`,
saves the result as a Parquet file (optionally compacted), and
optionally plots an interactive HTML.
"""

import sys
from typing import Any

import click

from ._ephem_common import DEFAULT_DEPOCH as _DEFAULT_DEPOCH
from ._ephem_common import epochs_from_range


@click.command(name="query-horizons")
@click.argument("objid")
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(),
    help="Output Parquet file path.",
)
@click.option(
    "--start",
    default=None,
    help=(
        "Start time (ISO format, e.g. '2025-01-01'). If omitted, uses the current time."
    ),
)
@click.option(
    "--stop",
    default=None,
    help=(
        "Stop time (ISO format, e.g. '2026-01-01'). If omitted, uses the current time."
    ),
)
@click.option(
    "--step",
    default="1d",
    help="Step size in Horizons syntax, e.g. '1d', '6h', '30m'. Default: '1d'.",
)
@click.option(
    "--epochs",
    "epoch_list",
    default=None,
    help=(
        "Comma-separated JD values to query at specific epochs instead of "
        "start/stop/step. Example: '2460600.5,2460601.5'."
    ),
)
@click.option(
    "--location",
    default="500@399",
    help="Observer location code. Default: '500@399' (geocenter, Earth).",
)
@click.option(
    "--quantities",
    default=None,
    help=(
        "Horizons ephemeris quantity codes, passed through unchanged. Set this "
        "to request fields outside the astroquery default set; omit to retain "
        "the current default."
    ),
)
@click.option(
    "--in-tdb",
    is_flag=True,
    default=False,
    help=(
        "Interpret epoch times as TDB (Barycentric Dynamical Time). "
        "Default is False, i.e., epochs are in UTC."
    ),
)
@click.option(
    "--compact/--no-compact",
    default=True,
    help=("Compact the output Parquet (scaled int + HEALPix). Default: --compact."),
)
@click.option(
    "--plot",
    "plot_path",
    default=None,
    type=click.Path(),
    help="If given, also save an interactive HTML plot to this path.",
)
@click.option(
    "--depoch",
    default=_DEFAULT_DEPOCH,
    type=click.IntRange(min=1),
    show_default=True,
    help=(
        "Maximum number of epochs per Horizons request. Ranges with more "
        "epochs are converted to a full epoch list and queried in chunks of "
        "this size."
    ),
)
def query_horizons_cli(
    objid,
    output,
    start,
    stop,
    step,
    epoch_list,
    location,
    quantities,
    in_tdb,
    compact,
    plot_path,
    depoch=_DEFAULT_DEPOCH,
):
    """Query JPL Horizons ephemeris and save to Parquet.

    OBJID: Target object identifier (name, number, or designation).

    Examples::

        query-horizons "Ceres" -o ceres.parq --start 2025-01-01 --stop 2026-01-01

        query-horizons "3200" -o eph.parq --start 2025-01-01 --stop 2026-01-01 --step 1d --location "500@399"

        query-horizons "3200" -o eph.parq --start 2025-01-01 --stop 2026-01-01 --plot 3200.html

        query-horizons "Ceres" -o ceres.parq --epochs "2460600.5,2460601.5" --in-tdb
    """
    from skyloc.jplhorizons import horizons_quick

    # ---- build epochs argument ----
    if epoch_list is not None:
        # Discrete JD list mode
        try:
            epochs = [float(x.strip()) for x in epoch_list.split(",")]
        except ValueError as exc:
            click.echo(f"Error: cannot parse --epochs: {exc}", err=True)
            sys.exit(1)
    else:
        # Range mode: build dict for astroquery
        if start is None or stop is None:
            from datetime import datetime, timezone

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
            start = now_iso if start is None else start
            stop = now_iso if stop is None else stop
        try:
            epochs = epochs_from_range(
                start,
                stop,
                step,
                in_tdb=in_tdb,
                depoch=depoch,
            )
        except ValueError as exc:
            click.echo(f"Error: cannot build epochs: {exc}", err=True)
            sys.exit(1)

        if isinstance(epochs, list):
            click.echo(
                f"Range contains {len(epochs)} epochs, which exceeds "
                f"--depoch={depoch}; generated the full "
                "epoch list for chunked Horizons queries.",
                err=True,
            )

    # ---- query ----
    try:
        query_kwargs = {}
        if quantities is not None:
            query_kwargs["quantities"] = quantities
        eph_raw, eph_df = horizons_quick(
            objid=objid,
            epochs=epochs,  # epochs can be a dict (range) or list (discrete)
            depochs=depoch,
            location=location,
            in_tdb=in_tdb,
            auto_choose_recordnum=True,
            **query_kwargs,
        )
    except Exception as exc:
        click.echo(f"Error querying Horizons: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Queried {len(eph_df)} epochs for '{objid}' @ {location}", err=True)

    # ---- extract extra columns from raw Horizons output ----
    from astropy import units as u

    _extra_cols = {
        "elong": ("elong", u.deg),
        "lunar_elong": ("lunar_elong", u.deg),
        "gal_lat": ("GlxLat", u.deg),
    }
    for dest, (src, unit) in _extra_cols.items():
        if src in eph_raw.colnames:
            try:
                eph_df[dest] = _astropy_column_values(eph_raw[src], unit)
            except (TypeError, ValueError):
                # Some quantity sets omit units or return non-convertible fields.
                continue

    # ---- preserve all raw Horizons columns and their source units ----
    eph_df = _preserve_horizons_columns(eph_raw, eph_df)

    # ---- optionally compact ----
    if compact:
        from skyloc.ioutils.ephemeris import EPH_DTYPES_BASE, compact_ephem_parq_cols

        dtypes = EPH_DTYPES_BASE | {
            "elong": (360, "uint16", 65535, "float64"),
            "lunar_elong": (360, "uint16", 65535, "float64"),
            "gal_lat": (180, "int16", 32767, "float64"),
        }
        column_units = dict(eph_df.attrs.get("ephem_column_units", {}))
        column_descriptions = dict(eph_df.attrs.get("ephem_column_descriptions", {}))
        eph_df = compact_ephem_parq_cols(eph_df, dtypes=dtypes)
        eph_df.attrs["ephem_column_units"] = column_units
        eph_df.attrs["ephem_column_descriptions"] = column_descriptions
        click.echo("Compacted columns for storage.", err=True)

    # ---- save parquet ----
    eph_df.to_parquet(output, engine="auto", compression="snappy")
    click.echo(f"Saved {output}  ({len(eph_df)} rows)", err=True)

    # ---- optionally plot ----
    if plot_path is not None:
        try:
            _plot_from_df(eph_raw, eph_df, plot_path, compact=compact)
            click.echo(f"Saved interactive HTML -> {plot_path}", err=True)
        except ImportError:
            click.echo(
                "Error: plotly is required for --plot. "
                "Install with: pip install plotly",
                err=True,
            )
            sys.exit(1)


# ---- Default plot configuration ----
# Matches the typical ephemeris workflow (initial_plot_kwargs pattern).


def _default_axis_configs(df):
    """Build default axis_configs from available columns in *df*.

    Returns a dict suitable for ``plot_ephemeris_plotly(axis_configs=...)``.
    Only includes axes whose columns exist in *df*.
    """
    configs = {}

    # Magnitude (left axis)
    # Prefer Tmag for comets (if vmag is absent), otherwise vmag
    if "Tmag" in df.columns and "vmag" not in df.columns:
        mag_col, mag_name = "Tmag", "Tmag"
    elif "vmag" in df.columns:
        mag_col, mag_name = "vmag", "Vmag"
    else:
        mag_col = None
    if mag_col is not None:
        configs["mag"] = dict(
            cols=(mag_col,),
            side="left",
            title="mag",
            color="red",
            lw=2,
            dash="solid",
            names=(mag_name,),
            required=True,
            invert=True,
            showgrid=True,
        )

    # Sky motion (left axis)
    if "sky_motion" in df.columns:
        configs["sky"] = dict(
            cols=("sky_motion",),
            side="left",
            title="Sky motion [arcsec/min]",
            color="#00CC96",
            lw=2,
            dash="solid",
            names=("sky_motion",),
            required=False,
            showgrid=False,
            unit="arcsec/min",
            initially_hidden=False,
        )

    # Angles (right axis)
    angle_cols = tuple(c for c in ("alpha", "elong", "lunar_elong") if c in df.columns)
    if angle_cols:
        configs["angle"] = dict(
            cols=angle_cols,
            side="right",
            title="Angle [deg]",
            range=(0, 150),
            color="#AB63FA",
            lw=tuple({"alpha": 2, "elong": 1, "lunar_elong": 2}[c] for c in angle_cols),
            dash=tuple(
                {"alpha": "solid", "elong": "solid", "lunar_elong": "dot"}[c]
                for c in angle_cols
            ),
            names=angle_cols,
            unit="deg",
            initially_hidden=tuple(
                {"alpha": False, "elong": True, "lunar_elong": True}[col]
                for col in angle_cols
            ),
        )

    # Distances (right axis)
    dist_cols = tuple(c for c in ("r_hel", "r_obs") if c in df.columns)
    if dist_cols:
        configs["dist"] = dict(
            cols=dist_cols,
            side="right",
            title="Distance [au]",
            color="blue",
            lw=2,
            dash=tuple({"r_hel": "solid", "r_obs": "dot"}[c] for c in dist_cols),
            names=dist_cols,
            unit="au",
        )

    # Latitudes (right axis)
    lat_cols = tuple(c for c in ("dec", "gal_lat") if c in df.columns)
    if lat_cols:
        configs["lat"] = dict(
            cols=lat_cols,
            side="right",
            title="Latitude [deg]",
            range=(-90, 90),
            color="#FFA15A",
            lw=tuple({"dec": 1, "gal_lat": 1}[c] for c in lat_cols),
            dash=tuple({"dec": "dot", "gal_lat": "solid"}[c] for c in lat_cols),
            names=tuple({"dec": "Dec", "gal_lat": "Gal.Lat."}[c] for c in lat_cols),
            unit="deg",
        )

    return configs


def _default_shade_configs(df):
    """Build default shade_configs from available columns in *df*."""
    configs = {}
    if "elong" in df.columns:
        configs["elong_window"] = dict(
            col="elong",
            range=(80, 120),
            fillcolor="rgba(128,128,128,0.18)",
            line_width=0,
            layer="below",
            xref="x",
            yref="paper",
            y0=0.0,
            y1=1.0,
            initially_hidden=True,
        )
    return configs


_DEFAULT_LAYOUT_KWARGS = dict(
    use_webgl=True,
    show_xgrid=False,
    xgrid_month_step=6,
    domain_right=0.8,
    domain_left=0.08,
    left_positions=(0, 0.07),
    left_margin=20,
    right_positions=(0.83, 0.91, 0.99),
    right_margin=40,
    legend_fontsize=16,
    tickfont_size=18,
    title_standoff=8,
    fig_width=1200,
    fig_height=800,
)


def _plot_from_df(eph_raw, eph_df, plot_path, *, compact):
    """Generate default interactive HTML plot from ephemeris DataFrame."""
    from skyloc.ioutils.ephemeris import EPH_DTYPES_BASE
    from skyloc.plotutils.plot_ephem import plot_ephemeris_plotly

    # Decompress if compact
    if compact:
        from skyloc.ioutils.ephemeris import parse_compact_ephem

        dtypes = EPH_DTYPES_BASE | {
            "elong": (360, "uint16", 65535, "float64"),
            "lunar_elong": (360, "uint16", 65535, "float64"),
            "gal_lat": (180, "int16", 32767, "float64"),
        }
        df = parse_compact_ephem(eph_df, dtypes=dtypes)
    else:
        df = eph_df

    # Build times
    from astropy.time import Time

    if "jd_utc" in df.columns:
        times = Time(df["jd_utc"].to_numpy(), format="jd", scale="utc")
    elif "datetime_jd" in df.columns:
        times = Time(df["datetime_jd"].to_numpy(), format="jd", scale="utc")
    else:
        import numpy as np

        times = np.arange(len(df))

    axis_configs = _build_axis_configs(df)
    shade_configs = _default_shade_configs(df)

    fig = plot_ephemeris_plotly(
        times=times,
        dataframe=df,
        axis_configs=axis_configs,
        shade_configs=shade_configs if shade_configs else None,
        **_DEFAULT_LAYOUT_KWARGS,
    )
    from skyloc.plotutils.plot_ephem import save_plotly_html

    save_plotly_html(fig, plot_path)


# Visible axes when no default axis applies; same count as the old fallback.
_N_FALLBACK_VISIBLE_AXES = 5


def _build_axis_configs(df: Any) -> dict:
    """Default axes plus hidden axes for every other numeric column.

    If no default axis applies (e.g. ``--quantities 3`` gives only rates), the
    first few extra axes are shown so the saved plot is not empty.
    """
    from skyloc.plotutils.ephem_columns import build_extra_axis_configs

    axis_configs = _default_axis_configs(df)
    configured = tuple(
        col for config in axis_configs.values() for col in config["cols"]
    )
    extra = build_extra_axis_configs(df, configured_columns=configured)
    if not axis_configs:
        for i, config in enumerate(list(extra.values())[:_N_FALLBACK_VISIBLE_AXES]):
            config["initially_hidden"] = False
            if i == 0:
                config["side"] = "left"
    axis_configs.update(extra)
    return axis_configs


def _preserve_horizons_columns(eph_raw: Any, eph_df: Any) -> Any:
    """Copy raw Horizons fields into the normalized frame without overwriting it."""
    from skyloc.jplhorizons import HORIZONS_RAW_TO_NORMALIZED

    raw_frame = eph_raw.to_pandas()
    result = eph_df.copy()
    units = dict(result.attrs.get("ephem_column_units", {}))
    descriptions = dict(result.attrs.get("ephem_column_descriptions", {}))
    for column in ("racosdec_rate", "dec_rate"):
        if column in result.columns:
            units.setdefault(column, "arcsec/min")
    raw_to_normalized = {
        **HORIZONS_RAW_TO_NORMALIZED,
        "elong": "elong",
        "lunar_elong": "lunar_elong",
    }
    preserve_raw = {"RA_rate", "DEC_rate", "sunTargetPA", "alpha"}
    for column in raw_frame.columns:
        normalized_column = raw_to_normalized.get(column)
        if normalized_column in result.columns and column not in preserve_raw:
            continue
        destination = column
        if column in preserve_raw or destination in result.columns:
            destination = f"horizons_{column}"
        base_destination = destination
        suffix = 2
        while destination in result.columns:
            destination = f"{base_destination}_{suffix}"
            suffix += 1
        result[destination] = raw_frame[column].array
        raw_unit = getattr(eph_raw[column], "unit", None)
        if raw_unit is not None:
            units[destination] = str(raw_unit)
        if column == "alpha" and destination == "horizons_alpha":
            descriptions[destination] = (
                "Raw Horizons alpha field; normalized alpha is derived from alpha_true."
            )
        elif destination != column:
            descriptions[destination] = (
                f"Raw Horizons field {column}; retained separately from normalized columns."
            )
    result.attrs.update(eph_df.attrs)
    result.attrs["ephem_column_units"] = units
    result.attrs["ephem_column_descriptions"] = descriptions
    return result


def _astropy_column_values(column: Any, unit: Any) -> Any:
    """Convert an Astropy column to float values with masked rows as NaN."""
    import numpy as np

    mask = getattr(column, "mask", False)
    converted = column.to(unit).value
    values = np.ma.asarray(converted, dtype=float)
    if np.ndim(mask):
        values = np.ma.array(values, mask=mask)
    return np.asarray(values.filled(np.nan), dtype=float)


if __name__ == "__main__":
    query_horizons_cli()
