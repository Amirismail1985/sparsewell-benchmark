"""Fig. 4 and a log-statistics table (Section 5.2): impedance by facies, AUC,
and rank correlation of facies fraction with impedance in two bands."""
import numpy as np
from _setup import setup, done
from swbench.benchmark import Context
from swbench.loganalysis import facies_samples, interval_mask, well_stats
from swbench.benchmark import finite_filter
from swbench.report import plt, save_fig, save_table

cfg, t0 = setup(__doc__)
ctx = Context(cfg)
fc = cfg["facies"]
stats = [well_stats(ctx, w) for w in ctx.wells]
b1, b2 = fc["band_full_hz"], fc["band_seismic_hz"]
hdr = ["Well", "AEB AUC res. sand vs shale", "AEB AUC res. vs tight sand",
       f"AEB shale rho {b1[0]}-{b1[1]} Hz", "p", f"AEB shale rho {b2[0]}-{b2[1]} Hz", "p",
       "Pz AUC res. sand vs shale", f"Pz res. sand rho {b1[0]}-{b1[1]} Hz", "p", "Pz res. sand fraction",
       "Pz res. bed median (ms)"]
rows = [[s["well"], s["AEB_auc_res_vs_shale"], s["AEB_auc_res_vs_tight"], s["AEB_shale_rho_full"], s["AEB_shale_p_full"],
         s["AEB_shale_rho_seismic"], s["AEB_shale_p_seismic"], s["Paleozoic_auc_res_vs_shale"],
         s["Paleozoic_res_sand_rho_full"], s["Paleozoic_res_sand_p_full"], s["Paleozoic_res_sand_fraction"],
         s["Paleozoic_res_bed_median_ms"]] for s in stats]
save_table(cfg, "tableS_log_statistics", hdr, rows, "Facies and impedance in the logs (Section 5.2 analogue).",
           "AUC = P(impedance of reservoir sand < impedance of the other facies); 0.5 = no separation. "
           "rho: Spearman rank correlation of facies fraction with ln impedance at 4 ms after filtering; "
           "p from a t-test on the effective sample size (Bretherton et al., 1999). n/a: fewer than "
           f"{fc['min_samples']} samples of a facies.")
fig, axs = plt.subplots(2, 2, figsize=(7, 6))
mk = "osd^v"
for j, (reg, top, base) in enumerate([("Alam El Bueib", "AEB-1", "Masajid"), ("Paleozoic", "Paleozoic", None)]):
    ax = axs[0, j]
    names = ["shale/siltstone", "reservoir sand", "tight sand", "carbonate"]
    for i, w in enumerate(ctx.wells):
        fs = facies_samples(ctx, w, top, base)
        for k, nme in enumerate(names):
            v = fs[nme]
            if len(v) >= fc["min_samples"]:
                ax.plot(k + (i - 2) * 0.12, np.median(v), mk[i], color=f"C{k}", ms=4)
                ax.plot([k + (i - 2) * 0.12] * 2, np.percentile(v, [10, 90]), color=f"C{k}", lw=0.8)
    ax.set_xticks(range(4)); ax.set_xticklabels(names, rotation=15)
    ax.set_ylabel("Impedance (g/cc·m/s)"); ax.set_title(f"({'ab'[j]}) Impedance by facies, {reg}")
    ax = axs[1, j]
    key = "shale" if j == 0 else "res_sand"
    for i, w in enumerate(ctx.wells):
        a = finite_filter(np.where(w.cover, w.ln_ai, np.nan), 1.0, b1)[::ctx.step]
        v = finite_filter(w.ind[key], 1.0, b1)[::ctx.step]
        s = interval_mask(w, ctx.tf, top, base)[::ctx.step]
        ax.plot(np.exp(a[s]), v[s], mk[i], ms=2.5, alpha=0.6, label=f"{w.name} ρ={stats[i][('AEB_shale' if j == 0 else 'Paleozoic_res_sand') + '_rho_full']:.2f}")
    ax.set_xlabel("Impedance, 0–30 Hz"); ax.set_ylabel("shale fraction" if j == 0 else "reservoir sand fraction")
    ax.set_title(f"({'cd'[j]}) {reg}, {b1[0]}–{b1[1]} Hz"); ax.legend(fontsize=6)
fig.tight_layout()
save_fig(cfg, fig, "fig4_logs_facies_impedance")
done(t0)
