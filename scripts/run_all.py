"""Run the whole benchmark: data, Tables 1-5 (+ extras), Figs. 1, 3-9.
Writes results/run_log.json with the time of every step.

    python scripts/run_all.py                       # full settings (config/default.json)
    python scripts/run_all.py --config config/quick.json   # fast check
    python scripts/run_all.py --skip-data           # keep the existing synthetic data
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEPS = ["00_make_synthetic_data.py", "01_table1_fig1_scenarios_basemap.py", "02_table2_fig3_well_ties.py",
         "03_fig4_logs.py", "04_table3_fig5_lines.py", "05_run_loo.py", "06_table4_fig6_impedance_loo.py",
         "07_table5_fig7_fig8_facies_loo.py", "08_fig9_members.py", "09_stats_sign_tests.py"]

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=os.path.join(ROOT, "config", "default.json"))
ap.add_argument("--skip-data", action="store_true")
a = ap.parse_args()
sys.path.insert(0, os.path.join(ROOT, "src"))
from swbench.config import load_config, path  # noqa: E402
cfg = load_config(a.config, ROOT)
log = {"config": os.path.relpath(os.path.abspath(a.config), ROOT), "python": platform.python_version(),
       "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
       "cpu_count": os.cpu_count(), "steps": []}
try:
    import numpy, scipy, sklearn, matplotlib, pandas  # noqa: E401
    log["versions"] = {m.__name__: m.__version__ for m in (numpy, scipy, sklearn, matplotlib, pandas)}
except ImportError:
    pass
T = time.time()
for s in STEPS:
    if a.skip_data and s.startswith("00_"):
        continue
    t = time.time()
    subprocess.run([sys.executable, os.path.join(ROOT, "scripts", s), "--config", a.config], check=True)
    log["steps"].append({"script": s, "seconds": round(time.time() - t, 1)})
log["total_seconds"] = round(time.time() - T, 1)
os.makedirs(path(cfg, "results_dir"), exist_ok=True)
with open(os.path.join(path(cfg, "results_dir"), "run_log.json"), "w") as f:
    json.dump(log, f, indent=2)
print(f"All steps finished in {log['total_seconds']:.0f} s. Log: {os.path.join(cfg['results_dir'], 'run_log.json')}")
