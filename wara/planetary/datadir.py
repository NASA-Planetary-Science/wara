"""Where heavy planetary datasets live: the drive with the most room.

Small products (abundance tables, a 4 ppd DEM, a few days of spectra) sit in
the package's own ``planetary/data`` folder, as they always have. The heavy
ones -- the whole Lunar Prospector mission of spectra, Diviner's cumulative
temperatures, LOLA above 16 ppd, Moon Mineralogy Mapper strips -- run from
gigabytes to terabytes. They go to a **data root** on a big drive instead,
chosen at run time so the same code works on every computer:

1. ``$WARA_LUNAR_DATA``, if set, is used as is -- the explicit override.
2. Otherwise every candidate root is considered: the directories listed in
   wara's ``data-path.txt`` (the file the API tools already read, one path per
   line, gitignored and per machine) and the defaults :data:`DEFAULT_ROOTS`.
   A candidate counts if its **drive** exists, whether or not the directory
   does yet. The one whose drive has the most free space wins, and
   ``lunar/`` under it is the data root.

So a machine with D: and F: puts the data on whichever has more room, and a
machine with neither falls back to the package folder (with a warning, since
the package folder is usually on the system drive).

Datasets ask for a sub-folder: ``data_root("lp_grs_rdr")``.
"""
from __future__ import annotations

import os
import shutil
import warnings
from importlib.resources import files
from pathlib import Path

#: Environment variable that overrides the choice of root.
ENV_VAR = "WARA_LUNAR_DATA"

#: Roots considered even when ``data-path.txt`` does not list them.
DEFAULT_ROOTS = ("D:/Data-LBL", "F:/Data-LBL")

#: Sub-folder of the chosen root that holds the lunar datasets.
SUBDIR = "lunar"

#: Last resort: the package's own (gitignored) data folder.
PACKAGE_DATA = Path(__file__).resolve().parent / "data"


def data_path_file():
    """wara's ``data-path.txt``: beside the package in an editable install."""
    return Path(str(files("wara"))).parent / "data-path.txt"


def _listed_roots(path=None):
    path = Path(path) if path is not None else data_path_file()
    if not path.is_file():
        return []
    roots = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            roots.append(line)
    return roots


def candidate_roots(path=None):
    """Every root considered, listed ones first, without duplicates."""
    seen, out = set(), []
    for root in [*_listed_roots(path), *DEFAULT_ROOTS]:
        key = os.path.normcase(os.path.normpath(root))
        if key not in seen:
            seen.add(key)
            out.append(Path(root))
    return out


def _anchor(path):
    """The drive (or mount) a path is on, or ``None`` if it does not exist."""
    anchor = Path(path).anchor or "/"
    return anchor if os.path.exists(anchor) else None


def free_space(path):
    """Free bytes on the drive holding *path* (0 if the drive is absent)."""
    anchor = _anchor(path)
    if anchor is None:
        return 0
    try:
        return shutil.disk_usage(anchor).free
    except OSError:
        return 0


def choose_root(candidates=None, path=None):
    """The candidate whose drive has the most free space, or ``None``.

    Only roots on a different drive from the package folder can win when
    there is a tie of zero; a root on an absent drive never wins.
    """
    candidates = candidate_roots(path) if candidates is None else candidates
    best, best_free = None, 0
    for root in candidates:
        room = free_space(root)
        if room > best_free:
            best, best_free = Path(root), room
    return best


def data_root(subdir=None, create=True, path=None):
    """The folder for a heavy dataset, e.g. ``data_root("lp_grs_rdr")``.

    See the module docstring for how the root is chosen. ``create`` makes the
    folder; ``path`` points at a different ``data-path.txt`` (tests).
    """
    override = os.environ.get(ENV_VAR)
    if override:
        base = Path(override)
    else:
        root = choose_root(path=path)
        if root is None:
            warnings.warn(
                "no data drive found (D:, F: or data-path.txt); heavy "
                f"datasets go to {PACKAGE_DATA}. Set {ENV_VAR} to choose.",
                stacklevel=2)
            base = PACKAGE_DATA / SUBDIR
        else:
            base = root / SUBDIR
    folder = base / subdir if subdir else base
    if create:
        folder.mkdir(parents=True, exist_ok=True)
    return folder
