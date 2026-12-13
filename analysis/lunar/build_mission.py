"""Build the LP-GRS mission cache (wara.planetary.lp_mission) from the RDR days.

    python analysis/lunar/build_mission.py          # only if missing
    python analysis/lunar/build_mission.py --force  # rebuild

Reads the 512 days under <data_root>/lp_grs_rdr/ once (~3 min) into
<data_root>/lp_grs_rdr/mission/: accepted.f32 (2.6 GB memmap) + records.npz.
Phase A of docs/lunar-maps-plan.md.
"""
import sys
import time

from wara.planetary.lp_mission import LPGrsMission, build_mission_cache, mission_dir

if (mission_dir(create=False) / "records.npz").exists() and "--force" not in sys.argv:
    print("mission cache present:", mission_dir(create=False))
    sys.exit(0)
t0 = time.time()
out = build_mission_cache(
    progress=lambda i, k, n: i % 64 == 0 and print(f"{i}/{k} {n}", flush=True))
m = LPGrsMission.open(out)
print(f"{m.n_records} records -> {out} in {(time.time() - t0) / 60:.1f} min")
