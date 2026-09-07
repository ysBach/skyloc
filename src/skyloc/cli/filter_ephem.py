"""Filter ephemeris CLI tool.

Uses ``pqfilt`` expression syntax for generic filter parsing,
then delegates to :func:`~skyloc.ioutils.ephemeris.filter_ephem`
for domain-specific decompression and filtering.
"""

import sys

import click
from pqfilt import parse_expression

from ..ioutils.ephemeris import filter_ephem


@click.command(name="filter-ephem")
@click.argument("files", nargs=-1, required=True, type=click.Path(exists=False))
@click.option(
    "-f",
    "--filter",
    "filter_exprs",
    multiple=True,
    help=(
        'Filter expression, e.g. "vmag < 20", "desig in 1,2,3". '
        "Supports &, |, ~, and parentheses. Multiple -f flags are AND-ed together."
    ),
)
@click.option(
    "-o",
    "--output",
    required=True,
    type=click.Path(),
    help="Output file path (.parquet or .csv)",
)
@click.option("--overwrite", is_flag=True, help="Overwrite output file if it exists")
@click.option("--columns", help="Comma-separated list of columns to include in output")
@click.option(
    "--per-file/--no-per-file",
    default=True,
    help="Filter each file separately (default) vs load all first",
)
def filter_ephem_cli(files, filter_exprs, output, overwrite, columns, per_file):
    """Filter ephemeris parquet files (output to .parq or .csv).

    FILES: Parquet files or glob patterns to filter.

    Uses pqfilt expression syntax for filters.

    Examples::

        filter-ephem data/*.parquet -f "vmag < 20" -o filtered.parquet
        filter-ephem data/*.parquet -f "vmag > 10" -f "vmag < 20" -o out.parquet
        filter-ephem data/*.parquet -f "vmag < 10 | alpha > 100" -o out.parquet
        filter-ephem data/*.parquet -f "desig in 1,2,3" -o filtered.parquet
        filter-ephem data/*.parquet -f "vmag < 20" --columns desig,ra,dec,vmag -o out.parquet
    """
    columns_list = None
    if columns:
        columns_list = [c.strip() for c in columns.split(",")]

    filelist = files[0] if len(files) == 1 else list(files)

    # Parse and combine filter expressions (AND)
    filters = None
    if filter_exprs:
        if len(filter_exprs) == 1:
            combined = filter_exprs[0]
        else:
            combined = " & ".join(f"({expr})" for expr in filter_exprs)

        try:
            filters = parse_expression(combined)
        except ValueError as e:
            click.echo(f"Filter error: {e}", err=True)
            sys.exit(1)

    try:
        result = filter_ephem(
            filelist=filelist,
            filter_per_file=per_file,
            output=output,
            overwrite=overwrite,
            columns=columns_list,
            filters=filters,
        )

        click.echo(f"Filtered {len(result)} rows -> {output}", err=True)

    except FileNotFoundError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except FileExistsError as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)
    except Exception as e:
        click.echo(f"Error filtering ephemeris: {e}", err=True)
        sys.exit(1)


if __name__ == "__main__":
    filter_ephem_cli()
