"""Table 4 and Fig. 6: inversion at withheld wells, four-horizon and ten-horizon
(member layers) low-frequency models (Sections 5.5 and 5.9.1)."""
import numpy as np
from _setup import setup, done
from _loo import load_loo
from swbench.report import plt, save_fig, save_table

cfg, t0 = setup(__doc__)
L = load_loo(cfg)["results"]
b = cfg["loo"]["band_hz"]
for key, title, fname in [("impedance_four", "four horizons", "table4_impedance_loo"),
                          ("impedance_ten", "ten horizons (members as layers)", "table4b_impedance_loo_members")]:
    rows = [[w, r[key]["r_inv"], r[key]["chance"], r[key]["r_lfm"], r[key]["err_inv"], r[key]["err_lfm"],
             r[key]["coverage"]] for w, r in L.items()]
    m = np.array([x[1:] for x in rows], float).mean(0)
    rows.append(["Mean", *m])
    save_table(cfg, fname, ["Well", f"r, inversion ({b[0]}–{b[1]} Hz)", "Chance level", "r, LFM",
                            "Error, inversion", "Error, LFM", "Samples in 90% range (%)"], rows,
               f"Table 4. Inversion at withheld wells, {title}.",
               "LFM: low-frequency model alone. Error: RMS difference of ln impedance from the log (0–30 Hz). "
               "Chance level: 95th percentile of correlations with phase-randomised surrogates of the inverted trace.",
               nd=3)
rows = [[w, r["members_layers"]["member_err"], r["members_layers"]["member_err_other"]] for w, r in L.items()]
rows.append(["Mean", *np.array([x[1:] for x in rows], float).mean(0)])
save_table(cfg, "table4c_member_impedance", ["Well", "Member mean impedance error, inversion (%)",
                                             "Same, average of other wells (%)"], rows,
           "Mean impedance of a member at a withheld well (Section 5.9.1 analogue).", nd=1)
wells = list(L)
fig, axs = plt.subplots(1, len(wells), figsize=(1.7 * len(wells), 6), sharey=True)
for ax, w in zip(axs, wells):
    r = L[w]["impedance_four"]
    t, m = r["t"], r["mask"]
    ax.plot(r["band_log"][m], t[m], "k", lw=0.9, label="log")
    ax.plot(r["band_inv"][m], t[m], "r", lw=0.9, label="inversion")
    ax.set_title(f"{w}\n{r['r_inv']:.2f} ({r['r_lfm']:.2f})")
    ax.set_xlabel(f"ln AI, {b[0]}–{b[1]} Hz")
axs[0].invert_yaxis(); axs[0].set_ylabel("TWT (ms)"); axs[0].legend(loc="lower left")
save_fig(cfg, fig, "fig6_impedance_loo")
done(t0)
