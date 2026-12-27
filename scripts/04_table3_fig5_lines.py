"""Table 3 and Fig. 5: impedance along the lines, total and between-scenario
standard deviation (Sections 4.4 and 5.4)."""
import os
import numpy as np
from _setup import setup, done
from swbench import HORIZONS_TEN
from swbench.benchmark import Context, invert_lines, rng_for
from swbench.report import outdir, plt, save_fig, save_table

cfg, t0 = setup(__doc__)
ctx = Context(cfg)
res = invert_lines(ctx, cfg["inversion"]["n_scenarios_lines"], rng_for(cfg, 20))
np.savez_compressed(os.path.join(outdir(cfg, "cache"), "lines.npz"),
                    **{f"{k}_{i}": v[k] for i, v in res.items() for k in v})
rows = []
t = ctx.t
for name, top, base, extra in cfg["lines"]["intervals"]:
    tot, bet = [], []
    for i, r in res.items():
        Ht = ctx.ds.horizons[i][HORIZONS_TEN.index(top)]
        Hb = ctx.ds.horizons[i][HORIZONS_TEN.index(base)] + extra
        m = (t[None, :] >= Ht[:, None]) & (t[None, :] < Hb[:, None])
        tot.append(r["total_sd"][m]); bet.append(r["between_sd"][m])
    rows.append([name, np.mean(np.concatenate(tot)) * 100, np.mean(np.concatenate(bet)) * 100])
save_table(cfg, "table3_impedance_sd", ["Interval", "Total", "Between scenarios"], rows,
           f"Table 3. Average standard deviation of impedance over {len(res)} lines, in percent "
           f"({cfg['inversion']['n_scenarios_lines']} scenarios).", nd=1)
wl = sorted({w.line for w in ctx.wells})
fig, axs = plt.subplots(len(wl), 2, figsize=(8, 2.0 * len(wl)), sharey=True)
for a, i in zip(np.atleast_2d(axs), wl):
    ext = [0, ctx.ds.x.shape[1], t[-1], t[0]]
    im = a[0].imshow(np.exp(res[i]["mean"]).T, aspect="auto", extent=ext, cmap="viridis")
    for w in [w for w in ctx.wells if w.line == i]:
        l4 = np.exp(ctx.log4(w))
        a[0].imshow(l4[:, None], aspect="auto", extent=[w.trace - 1, w.trace + 1, t[-1], t[0]], cmap="viridis",
                    vmin=im.get_clim()[0], vmax=im.get_clim()[1])
        a[0].axvline(w.trace - 1, color="w", lw=0.5); a[0].axvline(w.trace + 1, color="w", lw=0.5)
        a[0].text(w.trace, t[0] + 40, w.name, color="w", ha="center")
    a[0].set_xlim(0, ctx.ds.x.shape[1])
    plt.colorbar(im, ax=a[0], label="Impedance")
    im2 = a[1].imshow(res[i]["between_sd"].T * 100, aspect="auto", extent=ext, cmap="magma")
    plt.colorbar(im2, ax=a[1], label="SD between scenarios (%)")
    a[0].set_ylabel(f"{ctx.ds.line_names[i]}\nTWT (ms)")
a[0].set_xlabel("Trace"); a[1].set_xlabel("Trace")
fig.tight_layout()
save_fig(cfg, fig, "fig5_lines_impedance")
done(t0)
