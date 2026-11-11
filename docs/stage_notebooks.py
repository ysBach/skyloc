"""Stage the tracked notebooks for static Quarto rendering."""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

LOGGER = logging.getLogger(__name__)

TRACKED_NOTEBOOKS: tuple[str, ...] = (
    "00-Quickstart.ipynb",
    "01-SNU-SOLO_SRO.ipynb",
    "01-SNU-SQUIDPOL-planning.ipynb",
    "A1-SBDB_Query.ipynb",
    "A2-Satellites_SPICE.ipynb",
    "BM-WCSload.ipynb",
    "BM-iau_hg.ipynb",
)


def stage_notebooks(source_dir: Path, destination: Path) -> None:
    """Copy tracked notebooks without changing their source bytes.

    Parameters
    ----------
    source_dir : pathlib.Path
        Directory containing the repository's tracked notebook files.
    destination : pathlib.Path
        Generated directory consumed by the Quarto project.

    Raises
    ------
    FileNotFoundError
        A notebook listed in ``TRACKED_NOTEBOOKS`` is missing.
    ValueError
        A copied file does not match its source byte-for-byte.
    """
    destination.mkdir(parents=True, exist_ok=True)
    for name in TRACKED_NOTEBOOKS:
        source = source_dir / name
        target = destination / name
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copy2(source, target)
        if source.read_bytes() != target.read_bytes():
            raise ValueError(f"Staged notebook differs from source: {source}")
    LOGGER.info(
        "Staged %d tracked notebooks in %s", len(TRACKED_NOTEBOOKS), destination
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("docs"),
        help="Directory containing the tracked notebooks.",
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("docs/quarto/notebooks"),
        help="Generated directory consumed by Quarto.",
    )
    return parser.parse_args()


def main() -> None:
    """Stage notebook sources for the documentation build."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = _parse_args()
    stage_notebooks(args.source_dir, args.destination)


if __name__ == "__main__":
    main()
