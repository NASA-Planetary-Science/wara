"""Below the lunar surface: Diviner's temperature at depth, ice, and the emulator.

Part 1 needs Diviner GCP on the data drive (analysis/lunar/fetch_diviner.py);
part 3 needs the MCNP emulator library (analysis/lunar/phaseD_emulator_runs.py,
which needs mcstudio and MCNP). Part 2 needs nothing but wara.
"""
import matplotlib.pyplot as plt
import numpy as np

from wara.planetary import lp_emulator as E
from wara.planetary.datadir import data_root

# 1. The temperature thermal neutrons see, and where ice survives.
try:
    from wara.planetary import subsurface_maps
    from wara.planetary.mapplot import plot_map
    m = subsurface_maps(download=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_map(m["depth"], ax=axes[0], cmap="inferno", title="T below the diurnal skin (K)")
    plot_map(m["pumping"], ax=axes[1], cmap="viridis", title="Thermal pumping (K)")
    print("median T at depth", np.nanmedian(m["depth"].values), "K")
except FileNotFoundError:
    print("Diviner GCP not on the data drive; skipping part 1")

# 2. The library, and what sets a soil's thermal absorption: 1 ppm Gd absorbs
#    as much as 0.7 wt% Fe.
library = E.design()
for entry in library[-6:]:
    p = E.transport_parameters(E.element_weights(entry), entry["temperature"])
    print(f"{entry['name']:36s} sigma_a {1e3 * p['sigma_a']:.2f}e-3 cm2/g, "
          f"<A> {p['mean_mass']:.1f}, H {p['hydrogen']:.0f} ppm, T {p['temperature']:.0f} K")

# 3. The emulator fitted on the MCNP library, and how well it predicts a soil
#    it was not fitted on.
root = data_root("mcnp/phaseD/emulator")
if any(root.glob("emu-*.npz")):
    entries, params, outputs = E.load_library(root)
    rates = {k: outputs[k] for k in ("thermal", "epithermal", "fast")}
    em = E.Emulator.fit(params, rates)
    loo = E.Emulator.leave_one_out(params, rates)
    for k in rates:
        print(f"{k:10s} leave-one-out rms {100 * np.sqrt(np.mean(loo[k] ** 2)):.2f} %")
plt.show()
