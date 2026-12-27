import os
import sys
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    """Quick settings on a small synthetic dataset written to a temporary folder."""
    from swbench.config import load_config
    from swbench.synthetic import generate
    d = tmp_path_factory.mktemp("swbench")
    cfg = load_config(os.path.join(ROOT, "config", "quick.json"), ROOT)
    cfg["data_dir"] = str(d / "data")
    cfg["results_dir"] = str(d / "results")
    generate(cfg["data_dir"], seed=cfg["seed"], n_lines=5, n_traces=40)
    return cfg
