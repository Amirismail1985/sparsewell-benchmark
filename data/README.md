# Data

`data/synthetic/` is produced by `scripts/00_make_synthetic_data.py` (seed in `config/default.json`) and is
included so that the results can be checked without running the generator. The field data of the paper
(30 post-stack 2D lines and five wells, Shushan Basin) belong to the operator and are not distributed.

## Synthetic model

A layered rift-basin model with ten horizons (Bahariya, AEB-1, AEB-2, AEB-3A, AEB-3C, AEB-3D, AEB-3E,
AEB-6, Masajid, Paleozoic), lateral thickness changes, one normal fault and laterally continuous beds
(Gaussian random fields). Facies are shale/siltstone, reservoir sand (porosity ≥ 10%), tight sand and
carbonate. Impedance follows a Raymer-type sand model and a compaction trend for shale. Paleozoic sand is
porous around well W3 and tight elsewhere, so one well is much richer in reservoir sand than the others.
Seismic: reflectivity from ln impedance at 1 ms, an Ormsby 4–8–25–32 Hz wavelet rotated by 130°, sampled
at 4 ms, white plus correlated noise. Interpreted horizons are the true horizons plus smooth picking errors.
Each well log carries a bulk time shift (0, 8, 4, 12, −8 ms); W3 also carries a 2.5% time drift below
1600 ms, which mimics a velocity survey that stops above the target, so its target tie fails.

The model is made to exercise each step of the benchmark. Its values are not meant to match the field
results, and the synthetic seismic data carry more facies information than the field data did.

## Format (use the same layout for your own data)

| File | Content |
|---|---|
| `wells/well_header.csv` | well, x, y (m), line, trace (nearest trace), offset_m, td_twt_ms |
| `wells/tops.csv` | well, horizon, TWT_ms (well time), MD_m |
| `wells/<well>.csv` | TWT_ms (well time, 1 ms), MD_m, GR (API), RHOB (g/cc), NPHI (v/v), PEF (b/e), DT (µs/ft), CALI (in), PHIE (v/v) |
| `seismic/lines.npz` | `names`, `x`, `y` (n_lines × n_traces), `t_ms` (n_t), `data` (n_lines × n_traces × n_t) |
| `seismic/horizons_interpreted.npz` | `names` (horizons), `lines`, `times_ms` (n_lines × n_horizons × n_traces) |
| `truth/truth.npz` | synthetic only: true wavelet, phase, shifts, drift, horizons and ln impedance |
| `metadata.json` | generator settings |

Well time + tie shift = seismic time. SEG-Y and LAS readers (for example segyio and lasio) can be used to
write field data into this layout.
