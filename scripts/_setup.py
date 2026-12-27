"""Shared start-up for the scripts: import path and command-line config."""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from swbench.config import load_config  # noqa: E402


def setup(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--config", default=os.path.join(ROOT, "config", "default.json"),
                    help="JSON file overriding config/default.json (e.g. config/quick.json)")
    a = ap.parse_args()
    cfg = load_config(a.config, ROOT)
    print(f"[{os.path.basename(sys.argv[0])}] config: {os.path.relpath(a.config, ROOT)}")
    return cfg, time.time()


def done(t0):
    print(f"  finished in {time.time() - t0:.1f} s")
