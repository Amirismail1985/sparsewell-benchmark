import os
import pickle
from swbench.config import path


def load_loo(cfg):
    p = os.path.join(path(cfg, "results_dir"), "cache", "loo.pkl")
    if not os.path.exists(p):
        raise SystemExit("Run scripts/05_run_loo.py first (results/cache/loo.pkl missing).")
    with open(p, "rb") as f:
        return pickle.load(f)
