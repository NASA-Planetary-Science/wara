"""Download one M3 global-mode strip across Reiner Gamma (reflectance + location).

M3G20090113T183344: optical period OP1B (100 km orbit, ~140 m pixels), crossing
the swirl's core at 7.5 N, 301 E. Phase 0 demonstration; to the data drive.
"""
from wara.planetary.m3 import download_strip, search_m3

strips = search_m3((5, 10), (-61, -57), limit=50)
strip = next(s for s in strips if s.stem == "M3G20090113T183344")
paths = download_strip(strip, parts=("RFL", "SUP", "LOC", "OBS"),
                       progress=lambda n: print("fetching", n, flush=True))
print(paths)
