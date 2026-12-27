"""Table 1 (inputs varied between inversion scenarios) and a base map (Fig. 1b analogue)."""
import numpy as np
from _setup import setup, done
from swbench.config import path
from swbench.io import load
from swbench.report import plt, save_fig, save_table
from swbench.scenarios import table1_rows

cfg, t0 = setup(__doc__)
save_table(cfg, "table1_scenarios", ["Input", "Range"], table1_rows(cfg),
           "Table 1. Inputs varied between inversion scenarios (from config).")
ds = load(path(cfg, "data_dir"))
fig, ax = plt.subplots(figsize=(4, 4))
well_lines = {w.line for w in ds.wells}
for i, n in enumerate(ds.line_names):
    ax.plot(ds.x[i] / 1000, ds.y[i] / 1000, "k-", lw=1.6 if i in well_lines else 0.7)
    ax.text(ds.x[i, -1] / 1000, ds.y[i, -1] / 1000, n, fontsize=6)
for w in ds.wells:
    ax.plot(w.x / 1000, w.y / 1000, "o", mfc="w", mec="r")
    ax.text(w.x / 1000 + 0.2, w.y / 1000 + 0.2, w.name, color="r")
ax.set_aspect("equal"); ax.set_xlabel("x (km)"); ax.set_ylabel("y (km)")
ax.set_title("Synthetic base map: bold lines pass through a well")
save_fig(cfg, fig, "fig1_basemap")
done(t0)
