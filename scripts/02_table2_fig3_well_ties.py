"""Table 2 and Fig. 3: well ties with a common phase rotation and surrogate chance levels."""
import json
import os
import numpy as np
from _setup import setup, done
from swbench.benchmark import compute_ties
from swbench.config import path
from swbench.io import load
from swbench.report import outdir, plt, save_fig, save_table

cfg, t0 = setup(__doc__)
ds = load(path(cfg, "data_dir"))
ties, det = compute_ties(ds, cfg)
cache = outdir(cfg, "cache")
with open(os.path.join(cache, "ties.json"), "w") as f:
    json.dump(ties, f, indent=2)
ph = ties["phase"]
rows = []
for w in ds.wells:
    r = ties["wells"][w.name]
    for k, lab in enumerate(["shallow", "target"]):
        a, b = r["windows"][k]
        rows.append([w.name, ds.line_names[w.line], f"{a:.0f}–{b:.0f}", f"{r['shift']:.0f}",
                     r["corr"][k], r["chance"][k], r["status"][k]])
save_table(cfg, "table2_well_ties", ["Well", "Line", "Window (ms)", "Shift (ms)", "Correlation", "Chance level", "Status"],
           rows, f"Table 2. Well ties with a common phase rotation of {ph:.0f}°.",
           f"Chance level: {cfg['well_tie']['chance_percentile']}th percentile of {cfg['well_tie']['n_surrogates']} "
           "phase-randomised reflectivity surrogates with the same search over time shifts.")
fig, axs = plt.subplots(1, len(ds.wells), figsize=(1.6 * len(ds.wells), 6), sharey=True)
for ax, w in zip(axs, ds.wells):
    r = det[w.name]
    tr = ds.data[w.line, w.trace]
    syn = r["synthetic"] / np.nanstd(r["synthetic"]) * np.nanstd(tr)
    ax.plot(tr / np.nanstd(tr), ds.t, "k", lw=0.7)
    ax.plot(syn / np.nanstd(tr) + 4, ds.t, "b", lw=0.7)
    for k, (a, b) in enumerate(r["windows"]):
        st = r["status"][k]
        ax.plot([-3.2, -3.2], [a, b], color={"Tied": "g", "Provisional": "0.5"}.get(st, "k"),
                ls=":" if st == "Not tied" else "-", lw=3)
    ax.set_title(f"{w.name}\n{r['corr'][0]:.2f} / {r['corr'][1]:.2f}")
    ax.set_xticks([])
axs[0].invert_yaxis(); axs[0].set_ylabel("Two-way time (ms)")
fig.suptitle(f"Well ties, phase {ph:.0f}° (black: seismic, blue: synthetic)", y=1.0)
save_fig(cfg, fig, "fig3_well_ties")
print(f"  common phase {ph:.0f} deg;", {k: (v['shift'], v['status']) for k, v in ties['wells'].items()})
done(t0)
