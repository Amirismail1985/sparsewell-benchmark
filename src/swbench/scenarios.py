"""Scenario sampling for the uncertain inputs of Table 1."""
import numpy as np


def draw(cfg, rng, n, n_lines, well_names, n_horizons, horizon_sd):
    """Draw n scenarios. horizon_sd: scalar or (n_horizons,) in ms."""
    c = cfg["scenarios"]
    out = []
    hsd = np.broadcast_to(np.asarray(horizon_sd, float), (n_horizons,))
    for _ in range(n):
        drop = None
        if len(well_names) > 2 and rng.random() < c["drop_one_well_prob"]:
            drop = well_names[int(rng.integers(len(well_names)))]
        out.append(dict(
            line=int(rng.integers(n_lines)),
            phase=float(rng.normal(c["phase_mean_deg"], c["phase_sd_deg"])),
            amp=float(np.exp(rng.normal(0, c["amp_lognormal_sd"]))),
            noise_sd=float(rng.uniform(*c["noise_frac"]) * c["noise_ref_amp"]),
            prior_sd=float(rng.uniform(*c["prior_sd"])),
            prior_corr=float(rng.uniform(*c["prior_corr_ms"])),
            drop=drop,
            power=float(rng.choice(c["idw_power"])),
            cutoff=float(rng.uniform(*c["lf_cutoff_hz"])),
            hcorr=bool(rng.random() < c["horizon_correction_prob"]),
            hshift=rng.normal(0, 1, n_horizons) * hsd,
        ))
    return out


def table1_rows(cfg):
    c = cfg["scenarios"]
    return [
        ("Line used for the wavelet spectrum", "Any of the lines"),
        ("Wavelet phase", f"Normal, mean {c['phase_mean_deg']}°, standard deviation {c['phase_sd_deg']}°"),
        ("Wavelet amplitude", f"Log-normal, standard deviation {c['amp_lognormal_sd'] * 100:.0f}%"),
        ("Noise", f"{c['noise_frac'][0] * 100:.0f}–{c['noise_frac'][1] * 100:.0f}% of a reference amplitude of "
                  f"{c['noise_ref_amp']:,}; {c['noise_white_frac'] * 100:.0f}% of the variance white, the rest "
                  f"correlated over {c['noise_corr_ms']} ms"),
        ("Prior standard deviation of log impedance", f"{c['prior_sd'][0]}–{c['prior_sd'][1]}"),
        ("Prior correlation time", f"{c['prior_corr_ms'][0]}–{c['prior_corr_ms'][1]} ms (exponential)"),
        ("Wells in the low-frequency model", f"All available, or one fewer (probability {c['drop_one_well_prob']})"),
        ("Inverse-distance power", ", ".join(str(p) for p in c["idw_power"])),
        ("Low-frequency cut-off", f"{c['lf_cutoff_hz'][0]}–{c['lf_cutoff_hz'][1]} Hz"),
        ("Correction of horizons to the wells", f"On or off (probability on {c['horizon_correction_prob']})"),
        ("Horizon time", f"Normal, standard deviation {c['horizon_sd_ms']['four']} ms (four horizons) or the "
                         f"withheld-well error of each horizon (ten horizons)"),
    ]
