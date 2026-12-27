"""Writing tables (CSV and Markdown) and figures."""
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from .config import path

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight"})


def outdir(cfg, sub):
    d = os.path.join(path(cfg, "results_dir"), sub)
    os.makedirs(d, exist_ok=True)
    return d


def fmt(v, nd=2):
    if isinstance(v, float):
        if v != v:
            return "n/a"
        return f"{v:.{nd}f}"
    return str(v)


def save_table(cfg, name, header, rows, title="", notes="", nd=2):
    d = outdir(cfg, "tables")
    with open(os.path.join(d, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header)
        for r in rows:
            w.writerow([v if not isinstance(v, float) else round(v, 6) for v in r])
    with open(os.path.join(d, name + ".md"), "w") as f:
        if title:
            f.write(f"**{title}**\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(v, nd) for v in r) + " |\n")
        if notes:
            f.write("\n" + notes + "\n")
    return os.path.join(d, name + ".md")


def save_fig(cfg, fig, name):
    d = outdir(cfg, "figures")
    p = os.path.join(d, name + ".png")
    fig.savefig(p)
    plt.close(fig)
    return p
