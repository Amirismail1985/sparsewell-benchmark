# Parameters

All settings live in `config/default.json`. `config/quick.json` overrides a few of them for a fast check.
The **Source** column says whether a value is stated in the manuscript (section given) or is a default
chosen for this implementation because the manuscript does not state it. Values marked **check** must be
confirmed against what was actually run on the field data before publication.

## Well ties (Section 4.3, Algorithm 1 step 1)

| Key | Default | Source |
|---|---|---|
| `well_tie.n_surrogates` | 400 | manuscript, 4.3 |
| `well_tie.chance_percentile` | 95 | manuscript, 4.3 |
| wavelet | zero-phase, from the amplitude spectrum of the 11 traces nearest the well | manuscript, 4.3 (11 traces: implementation) |
| one phase for all wells, one shift per well | grid search | manuscript, 4.3 |
| `well_tie.phase_step_deg` | 10° | implementation |
| `well_tie.max_shift_ms`, `shift_step_ms` | ±24 ms, 2 ms | implementation |
| `well_tie.shallow_window_ms`, `target_window_ms` | 1120–1560, 1600–TD | implementation (field: 650–1550 and 1600–2450 ms) |
| shift chosen on the union of both windows; correlation then reported per window, same rule for surrogates | | implementation, **check** |
| status rule: target tie above chance but shallow below chance = Provisional | | implementation of the SHU-2X case in 5.1, **check** |

## Facies from logs (Section 4.1)

| Key | Default | Source |
|---|---|---|
| Larionov (older rocks), IGR from P5/P95 of GR per well | | manuscript, 4.1 |
| `facies.vsh_cut` | 0.35 | manuscript |
| `facies.phi_cut` | 0.10 | manuscript |
| carbonate: PEF ≥ 3.5 b/e, or density–neutron separation < −0.06 with PEF > 3 | | implementation, **check** (manuscript names the logs, not the thresholds) |
| `facies.washout_cali_in` | caliper > 10 in excluded | implementation, **check** |
| `facies.band_full_hz`, `band_seismic_hz` | 0–30, 5–29 Hz | manuscript, 4.1 |
| significance of Spearman ρ | t-test on effective sample size from lag-1 autocorrelation (Bretherton et al., 1999) | implementation; placeholder in 4.6, **check** |
| `facies.min_samples` | 10 (1 ms synthetic logs) | implementation (field figure used 30 samples) |

## Inversion and scenarios (Section 4.4, Table 1)

| Key | Default | Source |
|---|---|---|
| closed-form Gaussian posterior, Eq. (4) | | manuscript, 4.4 |
| `scenarios.phase_mean_deg`, `phase_sd_deg` | 140°, 20° | Table 1 (see the Word comment on 140° vs 130°) |
| `scenarios.amp_lognormal_sd` | 0.15 | Table 1 |
| `scenarios.noise_frac`, `noise_ref_amp` | 0.4–0.8 × 15,000 | Table 1 |
| `scenarios.noise_white_frac`, `noise_corr_ms` | 0.5 of the variance white; Gaussian correlation, 12 ms | Table 1 says "part white, part correlated over 12 ms"; the split and the kernel are implementation, **check** |
| `scenarios.prior_sd` | 0.08–0.14 | Table 1 |
| `scenarios.prior_corr_ms` | 5–10 ms, exponential kernel | Table 1 (kernel: implementation, **check**) |
| `scenarios.drop_one_well_prob` | 0.5 | Table 1 "all, or one fewer" (probability: implementation) |
| `scenarios.idw_power` | 1, 2, 3 | Table 1 |
| `scenarios.lf_cutoff_hz` | 4–8 Hz, Butterworth order 4, zero phase | Table 1 (filter: implementation) |
| `scenarios.horizon_correction_prob` | 0.5 | Table 1 "on or off" (probability: implementation) |
| `scenarios.horizon_sd_ms` | 5 ms (four horizons); RMS misfit of each interpreted horizon at the training wells (ten horizons) | Table 1, footnote a (the misfit is computed at training wells, **check**) |
| `inversion.n_scenarios_lines`, `n_scenarios_loo` | 100, 200 | manuscript, 4.4 and 4.6 |
| `inversion.log_smooth_hz` | 30 Hz before interpolation into the low-frequency model | implementation |
| wavelet amplitude | median least-squares scale of the wells whose target tie passes | implementation, **check** |
| uniform distributions for the ranges in Table 1 | | implementation |

## Pseudo-wells and nearest-neighbour model (Section 4.5)

| Key | Default | Source |
|---|---|---|
| `pseudowells.n` | 1500 | manuscript, 4.5 |
| `pseudowells.seg_len_ms` | 20–70 ms | manuscript, 4.5 |
| `pseudowells.aeb_position_jitter` | 0.05 × formation thickness | implementation of "remain close to their original relative positions", **check** |
| `pseudowells.keep_position_paleozoic` | false: Paleozoic segments drawn anywhere below the unconformity | implementation, **check** |
| framework of the pseudo-wells | interpreted horizons at the withheld well's trace, corrected to the training wells | implementation, **check** |
| `pseudowells.scenario_pool` | 40: pseudo-wells are modelled with scenario A and inverted with scenario B drawn from the first 40 of the 200 | implementation (memory) |
| prior mean of a pseudo-well inversion | low-frequency model of scenario B at the withheld well | implementation, **check** |
| `knn.k` | 150 | manuscript, 4.5 |
| features | standardised inverted ln AI and relative position (0–1 in the AEB between AEB-1 and Masajid; time below the top of the Paleozoic / 150 ms) | manuscript names the features; scaling is implementation, **check** (Word comment on the distance) |
| `knn.position_weight` | 1.0 | implementation; a smaller value gives the "model that relies less on stratigraphic position" of 5.6, **check** |
| `knn.n_versions` | 50 posterior means drawn from the 200 scenarios | manuscript (50), implementation (what a version is), **check** |
| `knn.range_pct` | 10th–90th percentile of the pooled neighbours (80% range) | manuscript, 4.5 |
| `knn.smooth_sigma_ms` | 8 ms Gaussian | manuscript, 4.5 |

## Tests at withheld wells (Section 4.6)

| Key | Default | Source |
|---|---|---|
| impedance error | RMS of ln AI difference from the log filtered to 0–30 Hz | manuscript, 4.6 |
| `loo.band_hz` | 6–30 Hz for correlations | manuscript, 5.5 (see the Word comment on 5–29 vs 6–30 Hz) |
| `loo.coverage_z` | 1.645: mean ± 1.645 total SD (Gaussian approximation of the 90% range) | implementation, **check** |
| `loo.facies_error` | `mae` (alternative `rmse`) | placeholder in 4.6, **check** |
| `loo.facies_corr` | `pearson` (alternative `spearman`) | placeholder in 4.6, **check** |
| chance level for withheld-well correlations | 95th percentile over 400 phase-randomised surrogates of the band-passed inversion | placeholder in 4.6, **check** |
| `loo.eval_paleozoic_ms` | 150 ms below the top, limited to the depth reached by another well | manuscript, 5.7 / Table 5 note b |
| reference "other wells" | average of the training wells stretched to the unit with the same interpreted framework as the model | manuscript, 4.6 (framework: implementation) |
| reference "model without seismic" | the same nearest-neighbour model on position only | manuscript, 5.7 |
| tie shifts and phase | taken from ties that used all wells (not fully blind) | manuscript, 4.6 |

## Members (Section 4.7)

| Key | Default | Source |
|---|---|---|
| tops of AEB-1 and Masajid known at the withheld well | | manuscript, 4.7 |
| `members.search_ms`, `window_ms` | ±30 ms search, ±24 ms correlation window, each top matched separately | implementation, **check** |
| `members.n_noise` | 50 band-passed noise traces | implementation |
| `members.shift_ms` | 40 ms shift of the trace for the shifted-trace reference | implementation, **check** |
| `pseudowells.member_top_jitter_ms` | 5 ms on member tops taken from a random training well | implementation |
| five groups | AEB-1; AEB-2; AEB-3A + AEB-3C; AEB-3D to AEB-5; AEB-6 | manuscript, 5.9.1 |

## Seeds

`seed` (default 20261227) seeds every step through `numpy.random.default_rng([seed, step, well])`, so
results are identical between runs on the same platform and library versions.
