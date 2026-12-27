"""Table 5, Fig. 7 (Alam El Bueib shale) and Fig. 8 (Paleozoic reservoir sand)
at withheld wells (Sections 5.6 and 5.7)."""
import numpy as np
from _setup import setup, done
from _loo import load_loo
from swbench.report import plt, save_fig, save_table

cfg, t0 = setup(__doc__)
L = load_loo(cfg)["results"]
ek = cfg["loo"]["facies_error"].upper(); ck = cfg["loo"]["facies_corr"].capitalize()
rows = []
for key, lab in [("aeb_shale", "Alam El Bueib shale"), ("paleo_res_sand", "Paleozoic reservoir sand")]:
    vals = []
    for i, (w, r) in enumerate(L.items()):
        x = r[key]
        rows.append([lab if i == 0 else "", w, x["err_model"], x["err_other"], x["err_pos"],
                     x["r_model"], x["r_other"], x["coverage"]])
        vals.append([x["err_model"], x["err_other"], x["err_pos"], x["r_model"], x["r_other"], x["coverage"]])
    rows.append(["", "Mean", *np.nanmean(np.array(vals, float), 0)])
save_table(cfg, "table5_facies_loo", ["Target", "Well", "Error, model", "Error, other wells",
                                      "Error, model without seismic", "r, model", "r, other wells",
                                      "Samples in 80% range (%)"], rows,
           "Table 5. Facies fractions at withheld wells. Errors are in percentage points.",
           f"Error: {ek} of the fraction (x100); r: {ck} correlation. Model: k-nearest-neighbour regression "
           f"(k = {cfg['knn']['k']}) on inverted impedance and relative position, trained on "
           f"{cfg['pseudowells']['n']} pseudo-wells. Other wells: average of the remaining wells stretched to "
           "the unit. Model without seismic: the same nearest-neighbour model on position only.", nd=2)
for key, lab, fname in [("aeb_shale", "Shale and siltstone, Alam El Bueib", "fig7_aeb_shale_loo"),
                        ("paleo_res_sand", "Reservoir sand, Paleozoic", "fig8_paleozoic_sand_loo")]:
    fig, axs = plt.subplots(1, len(L), figsize=(1.7 * len(L), 5), sharey=key == "aeb_shale")
    for ax, (w, r) in zip(axs, L.items()):
        x = r[key]
        tt = x["t"] - (x["t"][0] if key == "paleo_res_sand" else 0)
        ax.fill_betweenx(tt, x["lo"], x["hi"], color="r", alpha=0.12, lw=0, label="80% range")
        ax.fill_betweenx(tt, 0, x["truth"], color="gold", alpha=0.6, ec="k", lw=0.6, label="log")
        ax.plot(x["pred"], tt, "r", lw=1, label="model")
        ax.plot(x["avg"], tt, "b--", lw=1, label="other wells")
        if key == "paleo_res_sand":
            ax.plot(x["pos"], tt, "g:", lw=1, label="without seismic")
        ax.set_xlim(0, 1); ax.invert_yaxis() if ax is axs[0] or key == "paleo_res_sand" else None
        ax.set_title(f"{w}\n{x['err_model']:.0f} ({x['err_other']:.0f})")
    axs[0].set_ylabel("TWT (ms)" if key == "aeb_shale" else "Time below top of Paleozoic (ms)")
    axs[0].legend(loc="lower right", fontsize=6)
    fig.suptitle(lab, y=1.0)
    save_fig(cfg, fig, fname)
done(t0)
