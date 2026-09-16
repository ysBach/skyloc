"""NAIF body-ID utilities: names, parent planets, radii, target parsing."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import spiceypy as sp
from spiceypy.utils.exceptions import SpiceyError

__all__ = [
    "NEVER_TARGETS",
    "body_name",
    "planet_center_spkid",
    "group_satellites",
    "resolve_body_ids",
    "body_radii_km",
]

#: SSB, planetary barycenters 1-9 and the Sun: never valid apparent targets.
NEVER_TARGETS = frozenset(range(0, 11))


def body_name(spkid: int) -> str | None:
    """``bodc2n`` name, or `None` when SPICE has no name (never invented)."""
    with sp.no_found_check():
        name, found = sp.bodc2n(int(spkid))
    return str(name) if found else None


def planet_center_spkid(spkid: int) -> int | None:
    """Return the planet-center NAIF ID of a natural satellite, else `None`.

    Classical satellite IDs ``PNN`` (P = 4..9, NN != 99) map to ``P99``.
    Extended provisional IDs ``PxNNN`` (e.g. 55501, 75051, 85051) map to
    ``(spkid // 10000) * 100 + 99``. The Moon (301) returns `None`: it is
    always evaluated directly and never pruned.
    """
    spkid = int(spkid)
    if 400 <= spkid < 1000 and spkid % 100 != 99:
        return (spkid // 100) * 100 + 99
    if 40000 <= spkid < 100000:
        return (spkid // 10000) * 100 + 99
    return None


def group_satellites(spkids: Iterable[int]) -> dict[int, list[int]]:
    """``{primary_center: sorted satellite IDs}`` for the satellites in ``spkids``."""
    groups: dict[int, list[int]] = {}
    for s in spkids:
        p = planet_center_spkid(s)
        if p is not None:
            groups.setdefault(p, []).append(int(s))
    return {p: sorted(v) for p, v in sorted(groups.items())}


def resolve_body_ids(items: Iterable[int | str]) -> list[int]:
    """Ints, integer strings or SPICE names -> sorted unique NAIF IDs.

    Names are resolved with ``bodn2c`` (built-in table plus loaded kernels).
    Raises `ValueError` for unknown names and for `NEVER_TARGETS`.
    """
    ids = set()
    for v in items:
        if isinstance(v, (int, np.integer)):
            ids.add(int(v))
            continue
        s = str(v).strip()
        try:
            ids.add(int(s))
        except ValueError:
            with sp.no_found_check():
                code, found = sp.bodn2c(s)
            if not found:
                raise ValueError(f"Unknown SPICE body name: {s!r}") from None
            ids.add(int(code))
    bad = sorted(ids & NEVER_TARGETS)
    if bad:
        raise ValueError(f"SSB/barycenters/Sun are not valid targets: {bad}")
    return sorted(ids)


def body_radii_km(spkids: Iterable[int]) -> dict[int, float]:
    """Body radius [km]: max of the PCK ``RADII`` triaxial values, NaN if absent."""
    out = {}
    for s in spkids:
        s = int(s)
        try:
            _, radii = sp.bodvcd(s, "RADII", 3)
            out[s] = float(np.max(radii))
        except SpiceyError:
            out[s] = float("nan")
    return out
