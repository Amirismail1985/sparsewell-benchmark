"""Fig. 9 and member tables: tops placed with seismic data, by position alone
and with noise; member classification (Sections 4.7 and 5.9.1)."""
import numpy as np
from _setup import setup, done
from _loo import load_loo
from swbench import MEMBERS
from swbench.report import plt, save_fig, save_table

cfg, t0 = setup(__doc__)
L = load_loo(cfg)["results"]
tops = cfg["members"]["tops_eval"]
rows = []
for m in tops:
    e = np.array([[r["member_tops"][m]["err_seismic"], r["member_tops"][m]["err_position"],
                   r["member_tops"][m]["err_noise"]] for r in L.values()], float)
    rows.append([m, *e.mean(0), *e[:, 0]])
save_table(cfg, "table6_member_tops", ["Top", "Error, seismic (ms)", "Error, position (ms)", "Error, noise (ms)",
                                       *[f"Seismic, {w}" for w in L]], rows,
           "Mean error in placing member tops at withheld wells.", nd=1)
rows = []
for w, r in L.items():
    c = r["member_class"]
    rows.append([w, c["acc5_model"], c["acc5_other"], c["acc5_shift"], c["acc7_model"], c["acc7_other"], c["acc7_shift"]])
rows.append(["Mean", *np.array([x[1:] for x in rows], float).mean(0)])
save_table(cfg, "table7_member_classification", ["Well", "5 groups, ML", "5 groups, other wells", "5 groups, shifted trace",
                                                 "7 members, ML", "7 members, other wells", "7 members, shifted trace"],
           rows, "Share of the Alam El Bueib classified correctly (%).", nd=1)
pm = {m: np.nanmean([r["member_class"]["per_member"].get(m, np.nan) for r in L.values()]) for m in MEMBERS}
save_table(cfg, "table7b_member_correct_by_member", ["Member", "Correct (% of thickness)"], list(pm.items()), nd=1)

cols = plt.get_cmap("tab10")
fig = plt.figure(figsize=(9, 6))
n = len(L)
for i, (w, r) in enumerate(L.items()):
    ax = fig.add_subplot(2, n, i + 1)
    c = r["member_class"]
    for j, (lab, v) in enumerate([("well", c["truth"]), ("other", c["pred_avg"]), ("ML", c["pred"])]):
        ax.scatter(np.full(len(v), j), c["t"], c=[cols(k) for k in v], marker="s", s=12)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["well", "other", "ML"]); ax.invert_yaxis()
    ax.set_title(f"({'abcde'[i] if i < 5 else ''}) {w}\n{c['acc5_model']:.0f}% ({c['acc5_other']:.0f}%)")
    if i == 0:
        from matplotlib.patches import Patch
        fig.legend([Patch(color=cols(k)) for k in range(len(MEMBERS))], MEMBERS, loc="upper center", ncol=7,
                   bbox_to_anchor=(0.5, 1.02), fontsize=7)
ax = fig.add_subplot(2, 2, 3)
x = np.arange(len(tops))
for j, (k, lab) in enumerate([("err_seismic", "seismic"), ("err_position", "position"), ("err_noise", "noise")]):
    v = np.array([[r["member_tops"][m][k] for m in tops] for r in L.values()])
    ax.plot(np.repeat(x[None] + (j - 1) * 0.25, len(v), 0).ravel(), v.ravel(), ".", color=f"C{j}", ms=4)
    ax.bar(x + (j - 1) * 0.25, v.mean(0), 0.22, color=f"C{j}", alpha=0.5, label=lab)
ax.set_xticks(x); ax.set_xticklabels(tops); ax.set_ylabel("Error (ms)"); ax.legend(); ax.set_title("(f) Member tops")
ax = fig.add_subplot(2, 2, 4)
for j, (k, lab) in enumerate([("acc5_model", "ML"), ("acc5_other", "other wells"), ("acc5_shift", "shifted trace")]):
    v = [r["member_class"][k] for r in L.values()]
    ax.plot([j] * len(v), v, ".", color=f"C{j}"); ax.bar(j, np.mean(v), 0.5, color=f"C{j}", alpha=0.5)
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["ML", "other wells", "shifted trace"]); ax.set_ylabel("Correct, five groups (%)")
ax.set_title("(g) Classification")
fig.subplots_adjust(hspace=0.45, wspace=0.45)
save_fig(cfg, fig, "fig9_members_loo")
done(t0)
