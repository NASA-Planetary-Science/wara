"""Download every LP-GRS Level-3 RDR day (1998-016 .. 1999-212) to the data drive.

Phase 0 of docs/lunar-maps-plan.md. Safe to re-run: files already there are kept.
Prints one line per file so the background log shows progress.
"""
import shutil
import sys
import time

from wara.planetary.datadir import data_root
from wara.planetary.lp import LP_DATA_DIR, download_products, list_grs_products

dest = data_root("lp_grs_rdr")
for f in LP_DATA_DIR.glob("*_grs.*"):          # days already on the system drive
    if not (dest / f.name).exists():
        shutil.copy2(f, dest / f.name)

products = list_grs_products()
print(f"{len(products)} products, {products[0].day} .. {products[-1].day} -> {dest}",
      flush=True)
t0 = time.time()
for attempt in range(5):
    try:
        download_products(products, dest, timeout=120,
                          progress=lambda n, i, k: print(f"{i}/{k} {n}", flush=True))
        break
    except OSError as exc:                      # network hiccup: resume
        print("retry after", exc, flush=True, file=sys.stderr)
        time.sleep(30)
print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)
