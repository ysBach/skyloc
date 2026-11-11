"""Plot ephemeris parquet file as interactive HTML via Plotly.

Loads a (possibly compacted) ephemeris Parquet file, auto-detects columns,
and produces an interactive HTML using
:func:`~skyloc.plotutils.plot_ephem.plot_ephemeris_plotly`.
"""

import sys

import click


@click.command(name="ephem2plotly")
@click.argument("input_file", type=click.Path(exists=True))
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(),
    help="Output HTML file path.",
)
@click.option("--width", default=1200, type=int, help="Figure width in pixels.")
@click.option("--height", default=800, type=int, help="Figure height in pixels.")
@click.option("--title", default="Interactive ephemeris", help="HTML document title.")
@click.option(
    "--no-webgl",
    is_flag=True,
    default=False,
    help="Disable WebGL (use standard SVG traces instead).",
)
def ephem2plotly_cli(input_file, output, width, height, title, no_webgl):
    """Plot an ephemeris Parquet file as interactive HTML.

    INPUT_FILE: Path to the ephemeris Parquet file (plain or compacted).

    Auto-detects available columns and creates a sensible default multi-axis
    plot. Compacted files (with ``*factor`` or ``_hpidx_`` columns) are
    automatically decompressed.

    Examples::

        ephem2plotly eph_3200.parq -o 3200.html
        ephem2plotly eph_3200.parq -o 3200.html --width 1600 --height 900
        ephem2plotly eph_3200.parq -o 3200.html --title "3200 Phaethon"
    """
    try:
        import numpy as np
        import pandas as pd
        from astropy.time import Time

        from skyloc.ioutils.ephemeris import parse_compact_ephem
        from skyloc.plotutils.plot_ephem import plot_ephemeris_plotly, save_plotly_html
    except ImportError as exc:
        click.echo(f"Error: missing dependency: {exc}", err=True)
        sys.exit(1)

    # ---- load parquet ----
    df = pd.read_parquet(input_file)

    # ---- detect and decompress compacted columns ----
    has_compacted = any("*" in col or "_hpidx_" in col for col in df.columns)
    if has_compacted:
        from skyloc.ioutils.ephemeris import EPH_DTYPES_BASE

        dtypes = EPH_DTYPES_BASE | {
            "elong": (360, "uint16", 65535, "float64"),
            "lunar_elong": (360, "uint16", 65535, "float64"),
            "gal_lat": (180, "int16", 32767, "float64"),
        }
        df = parse_compact_ephem(df, dtypes=dtypes)
        click.echo("Detected compacted format; decompressed.", err=True)

    # ---- build times ----
    if "jd_utc" in df.columns:
        times = Time(df["jd_utc"].to_numpy(), format="jd", scale="utc")
    elif "datetime_jd" in df.columns:
        times = Time(df["datetime_jd"].to_numpy(), format="jd", scale="utc")
    else:
        click.echo(
            "Warning: no 'jd_utc' or 'datetime_jd' column found; "
            "using integer index as x-axis.",
            err=True,
        )
        times = np.arange(len(df))

    # ---- build default axis_configs from available columns ----
    axis_configs = _build_default_axis_configs(df)

    if not axis_configs:
        click.echo("Error: no plottable numeric columns found.", err=True)
        sys.exit(1)

    # ---- plot ----
    try:
        fig = plot_ephemeris_plotly(
            times=times,
            dataframe=df,
            axis_configs=axis_configs,
            use_webgl=not no_webgl,
            fig_width=width,
            fig_height=height,
        )
        save_plotly_html(fig, output, title=title)
    except Exception as exc:
        click.echo(f"Error generating plot: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Saved interactive HTML ({len(df)} points) -> {output}", err=True)


def _build_default_axis_configs(df):
    """Build default axis_configs dict from available DataFrame columns.

    Returns a dict suitable for ``plot_ephemeris_plotly(axis_configs=...)``.
    Only includes axes whose columns exist in *df*.
    """
    from skyloc.plotutils.ephem_columns import build_extra_axis_configs

    configs = {}

    if "vmag" in df.columns:
        configs["vmag"] = dict(
            cols=("vmag",),
            side="right",
            title="V mag",
            color="#d62728",
            invert=True,
        )

    r_cols = tuple(c for c in ("r_hel", "r_obs") if c in df.columns)
    if r_cols:
        configs["dist"] = dict(
            cols=r_cols,
            side="right",
            title="Distance [AU]",
            color=tuple({"r_hel": "#2ca02c", "r_obs": "#ff7f0e"}[c] for c in r_cols),
            dash=tuple({"r_hel": "solid", "r_obs": "dot"}[c] for c in r_cols),
            names=r_cols,
        )

    if "alpha" in df.columns:
        configs["alpha"] = dict(
            cols=("alpha",),
            side="right",
            title="Phase angle [deg]",
            color="#9467bd",
        )

    rate_cols = tuple(c for c in ("racosdec_rate", "dec_rate") if c in df.columns)
    if rate_cols:
        configs["rates"] = dict(
            cols=rate_cols,
            side="right",
            title='Rate ["/min]',
            color=tuple(
                {"racosdec_rate": "#e377c2", "dec_rate": "#bcbd22"}[c]
                for c in rate_cols
            ),
            dash=tuple(
                {"racosdec_rate": "solid", "dec_rate": "dot"}[c] for c in rate_cols
            ),
            names=rate_cols,
            initially_hidden=True,
        )

    if "sky_motion" in df.columns:
        configs["sky_motion"] = dict(
            cols=("sky_motion",),
            side="right",
            title='Sky motion ["/min]',
            color="#17becf",
        )

    longitude_cols = tuple(
        c for c in ("ra", "hel_ecl_lon", "obs_ecl_lon", "glx_lon") if c in df.columns
    )
    if longitude_cols:
        configs["longitude"] = dict(
            cols=longitude_cols,
            side="right",
            title="Longitude [deg]",
            color=tuple(
                dict(
                    zip(
                        ("ra", "hel_ecl_lon", "obs_ecl_lon", "glx_lon"),
                        ("#8c564b", "#393b79", "#637939", "#5254a3"),
                    )
                )[c]
                for c in longitude_cols
            ),
            dash=tuple(
                dict(
                    zip(
                        ("ra", "hel_ecl_lon", "obs_ecl_lon", "glx_lon"),
                        ("solid", "dot", "dash", "dashdot"),
                    )
                )[c]
                for c in longitude_cols
            ),
            names=longitude_cols,
            unit="deg",
            initially_hidden=True,
        )

    latitude_cols = tuple(
        c for c in ("dec", "hel_ecl_lat", "obs_ecl_lat", "glx_lat") if c in df.columns
    )
    if latitude_cols:
        configs["latitude"] = dict(
            cols=latitude_cols,
            side="right",
            title="Latitude [deg]",
            color=tuple(
                dict(
                    zip(
                        ("dec", "hel_ecl_lat", "obs_ecl_lat", "glx_lat"),
                        ("#1f77b4", "#393b79", "#637939", "#8ca252"),
                    )
                )[c]
                for c in latitude_cols
            ),
            dash=tuple(
                dict(
                    zip(
                        ("dec", "hel_ecl_lat", "obs_ecl_lat", "glx_lat"),
                        ("solid", "dot", "dash", "dashdot"),
                    )
                )[c]
                for c in latitude_cols
            ),
            names=latitude_cols,
            unit="deg",
            range=(-90, 90),
            initially_hidden=True,
        )

    sublat_cols = tuple(c for c in ("subsol_lat", "subobs_lat") if c in df.columns)
    if sublat_cols:
        configs["sub_lat"] = dict(
            cols=sublat_cols,
            side="right",
            title="Sub-point lat [deg]",
            color=tuple(
                {"subsol_lat": "#e6ab02", "subobs_lat": "#7570b3"}[c]
                for c in sublat_cols
            ),
            dash=tuple(
                {"subsol_lat": "solid", "subobs_lat": "dot"}[c] for c in sublat_cols
            ),
            names=sublat_cols,
            unit="deg",
            initially_hidden=True,
        )

    sublon_cols = tuple(c for c in ("subsol_lon", "subobs_lon") if c in df.columns)
    if sublon_cols:
        configs["sub_lon"] = dict(
            cols=sublon_cols,
            side="right",
            title="Sub-point lon [deg]",
            color=tuple(
                {"subsol_lon": "#e6ab02", "subobs_lon": "#7570b3"}[c]
                for c in sublon_cols
            ),
            dash=tuple(
                {"subsol_lon": "solid", "subobs_lon": "dot"}[c] for c in sublon_cols
            ),
            names=sublon_cols,
            unit="deg",
            initially_hidden=True,
        )

    configured = tuple(col for config in configs.values() for col in config["cols"])
    configs.update(build_extra_axis_configs(df, configured_columns=configured))
    return configs


if __name__ == "__main__":
    ephem2plotly_cli()
