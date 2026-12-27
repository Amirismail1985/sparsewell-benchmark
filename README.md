# sparsewell-benchmark (`swbench`)

Leave-one-well-out benchmark that measures what sparse post-stack seismic data add to well control
when facies are predicted from seismic impedance.

It implements Algorithm 1 of the article:

1. **Well ties with a chance level.** One phase rotation for all wells and one time shift per well; a tie
   is accepted only above the 95th percentile of 400 ties made with phase-randomised reflectivity and the
   same search over time shifts.
2. **Scenario-based Bayesian impedance inversion.** Closed-form linearised post-stack inversion
   (Buland and Omre, 2003) repeated over scenarios that vary the wavelet, its phase and amplitude, the
   noise, the prior and the low-frequency model (Table 1).
3. **Pseudo-wells through the same inversion.** About 1500 pseudo-wells assembled from 20–70 ms log
   segments, modelled with the wavelet of one scenario and inverted with that of another.
4. **Facies prediction** by k-nearest-neighbour regression (k = 150) on inverted impedance and
   relative position, on 50 inverted versions of the trace.
5. **References without seismic information** at each withheld well: the low-frequency model alone, the
   stretched average of the other wells, and the same model on position only. The gain from seismic data
   is the error of the reference minus the error of the prediction.

The field data (30 lines, five wells) are proprietary, so the repository includes a **synthetic dataset**
and a generator. Every table and figure of the article is produced from it. The values differ from the
article, because the synthetic model is not the field.

## Installation

Python 3.10 or later.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# or: conda env create -f environment.yml && conda activate swbench
# optional, to import swbench from anywhere: pip install -e .
```

## Running

```bash
python scripts/run_all.py                            # everything, full settings (about 5 min)
python scripts/run_all.py --config config/quick.json # fast check with small settings (about 1.5 min)
python scripts/run_all.py --skip-data                # reuse data/synthetic instead of regenerating it
pytest                                               # unit and end-to-end tests (about 25 s)
```

Each script can also be run alone (`python scripts/04_table3_fig5_lines.py`); scripts 06–09 read the
cache written by script 05. Outputs go to `results/` (`results_quick/` with the quick settings):
`tables/*.csv` and `tables/*.md`, `figures/*.png`, `cache/` and `run_log.json` with the time of each step.

| Script | Reproduces |
|---|---|
| `00_make_synthetic_data.py` | `data/synthetic/` |
| `01_table1_fig1_scenarios_basemap.py` | Table 1, base map (Fig. 1b analogue) |
| `02_table2_fig3_well_ties.py` | Table 2, Fig. 3 |
| `03_fig4_logs.py` | Fig. 4 and the log statistics of Section 5.2 |
| `04_table3_fig5_lines.py` | Table 3, Fig. 5 |
| `05_run_loo.py` | leave-one-well-out runs (Algorithm 1, step 2) |
| `06_table4_fig6_impedance_loo.py` | Table 4, Fig. 6, member layers in the low-frequency model (5.9.1) |
| `07_table5_fig7_fig8_facies_loo.py` | Table 5, Figs. 7 and 8 |
| `08_fig9_members.py` | Fig. 9, member tops and classification (5.9.1) |
| `09_stats_sign_tests.py` | paired differences and sign tests (Section 6.6) |

Fig. 2 (workflow diagram) is a drawing, not a computation. The fluid analysis, core check and
along-line facies sections of the Supplementary Material are not part of this repository.

## Runtime

Measured with `config/default.json` on a 4-core x86-64 Linux computer, Python 3.13.18
(numpy 2.5.3, scipy 1.18.1, sklearn 1.10.0, matplotlib 3.11.2, pandas 3.0.5). Peak memory was about 0.9 GB.

| Step | Time |
|---|---|
| `00_make_synthetic_data.py` | 56 s |
| `01_table1_fig1_scenarios_basemap.py` | 1 s |
| `02_table2_fig3_well_ties.py` | 5 s |
| `03_fig4_logs.py` | 2 s |
| `04_table3_fig5_lines.py` | 26 s |
| `05_run_loo.py` | 192 s |
| `06_table4_fig6_impedance_loo.py` | 1 s |
| `07_table5_fig7_fig8_facies_loo.py` | 1 s |
| `08_fig9_members.py` | 1 s |
| `09_stats_sign_tests.py` | 1 s |
| **Total** | **5 min** |

One leave-one-well-out run (200 inversion scenarios, 1500 pseudo-wells for each of three tests) takes about
40 s per withheld well. Traces have 400 samples (1100–2700 ms at 4 ms), close to the 1103–2695 ms window of
the article, so run times on field data of the same size are similar.

## Repository layout

```
config/            default.json (all parameters), quick.json (small settings)
data/synthetic/    synthetic wells, lines, horizons and the true model
docs/PARAMETERS.md every parameter, its source in the article or its default here
scripts/           one script per table or figure, run_all.py
src/swbench/       the package
  synthetic.py     synthetic basin model and data generator
  io.py            data loading (format in data/README.md)
  facies.py        Larionov shale volume, facies classes, AUC          (Section 4.1)
  loganalysis.py   facies and impedance in the logs                    (Section 5.2)
  welltie.py       ties, common phase, surrogate chance level          (Section 4.3)
  lfm.py           low-frequency model in stratigraphic time           (Section 4.4)
  scenarios.py     scenario sampling                                   (Table 1)
  inversion.py     closed-form Bayesian inversion, Eqs. (3)-(4)        (Section 4.4)
  pseudowells.py   pseudo-wells from log segments                      (Section 4.5)
  knn.py           k-nearest-neighbour regression and classification   (Section 4.5)
  benchmark.py     leave-one-well-out runs and references              (Sections 4.6-4.8)
  sig.py           filters, surrogates, correlation tests
tests/             pytest suite
```

## Using your own data

Write the wells, lines and interpreted horizons in the layout of `data/README.md`, set `data_dir` in a
copy of `config/default.json`, and run `python scripts/run_all.py --config your.json --skip-data`.
Horizon names are fixed in `src/swbench/__init__.py`.

## Reproducibility

All random draws come from `numpy.random.default_rng([seed, step, well])` with `seed` in the config, so
repeated runs give identical tables on the same platform and library versions. `results/run_log.json`
records the Python and library versions and the processor used.

## Licence and citation

MIT licence (see `LICENSE`). Please cite the article (see `CITATION.cff`).
