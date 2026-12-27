"""Generate the synthetic benchmark dataset (data/synthetic)."""
from _setup import setup, done
from swbench.config import path
from swbench.synthetic import generate

cfg, t0 = setup(__doc__)
s = cfg["synthetic"]
meta = generate(path(cfg, "data_dir"), seed=cfg["seed"], n_lines=s["n_lines"], n_traces=s["n_traces"],
                trace_spacing=s["trace_spacing_m"], wavelet_phase=s["wavelet_phase_deg"],
                signal_rms=s["signal_rms"], noise_std=s["noise_std"])
print("  wrote", path(cfg, "data_dir"), meta["n_lines"], "lines,", len(meta["wells"]), "wells")
done(t0)
