"""Write SHA-256 manifests of the downloaded lunar datasets.

    python analysis/lunar/provenance.py [name ...]

One file per dataset in docs/lunar-maps/provenance/<name>.sha256 (the
sha256sum format, paths relative to the dataset folder), plus a summary of
file counts and sizes on stdout. Partial downloads (*.part) are skipped.
"""
import hashlib
import sys
from pathlib import Path

import wara
from wara.planetary.datadir import data_root

PKG = Path(wara.__file__).parent / "planetary" / "data"
OUT = Path(__file__).resolve().parents[2] / "docs" / "lunar-maps" / "provenance"
SETS = {
    "lp_special": PKG / "lp_special",
    "lp_level1": PKG / "lp_level1",
    "kaguya": PKG / "kaguya",
    "package_top": PKG,          # LOLA 4/16 ppd, Level-5 tables, NS, first RDR days
    "lp_mag": data_root("lp_mag", create=False),
    "lola_heavy": data_root("lola", create=False),
    "m3": data_root("m3", create=False),
    "diviner": data_root("diviner_gcp", create=False),
    "lp_grs_rdr": data_root("lp_grs_rdr", create=False),
}
SKIP = (".part", ".npz")          # partial downloads, our own caches


def sha256(path, block=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(block):
            h.update(chunk)
    return h.hexdigest()


def manifest(name, root):
    walk = root.glob("*") if name == "package_top" else root.rglob("*")
    files = sorted(p for p in walk if p.is_file()
                   and not p.name.endswith(SKIP))
    lines = [f"{sha256(p)}  {p.relative_to(root).as_posix()}" for p in files]
    (OUT / f"{name}.sha256").write_text("\n".join(lines) + "\n")
    size = sum(p.stat().st_size for p in files)
    print(f"{name:12s} {len(files):5d} files {size / 1e6:9.1f} MB  {root}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for key in sys.argv[1:] or SETS:
        if SETS[key].exists():
            manifest(key, SETS[key])
