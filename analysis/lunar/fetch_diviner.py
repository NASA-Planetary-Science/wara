"""Download Diviner's 18 global cumulative tables (2.8 GB) and build the tbol cube.

Phase 0 of docs/lunar-maps-plan.md; data go to the data drive (wara data_root).
"""
import time

from wara.planetary.diviner import download_gcp, tbol_cube

t0 = time.time()
for attempt in range(5):
    try:
        download_gcp(progress=lambda n, i, k: print(f"{i}/{k} {n}", flush=True))
        break
    except OSError as exc:                      # network hiccup: retry
        print("retry after", exc, flush=True)
        time.sleep(30)
print(f"downloaded in {(time.time() - t0) / 60:.1f} min", flush=True)
cube = tbol_cube()
print("cube", cube.shape, f"in {(time.time() - t0) / 60:.1f} min", flush=True)
