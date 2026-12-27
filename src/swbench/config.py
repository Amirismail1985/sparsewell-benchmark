import copy
import json
import os


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None, root=None):
    """Load config/default.json, optionally overridden by another JSON file."""
    root = root or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    with open(os.path.join(root, "config", "default.json")) as f:
        cfg = json.load(f)
    if path and os.path.basename(path) != "default.json":
        with open(path) as f:
            cfg = _merge(cfg, json.load(f))
    cfg["_root"] = root
    return cfg


def path(cfg, key):
    p = cfg[key]
    return p if os.path.isabs(p) else os.path.join(cfg["_root"], p)
