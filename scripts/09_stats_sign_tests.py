"""Statistical power with five wells (Section 6.6): paired differences and sign tests."""
import numpy as np
from scipy.stats import binomtest
from _setup import setup, done
from _loo import load_loo
from swbench.report import save_table

cfg, t0 = setup(__doc__)
L = load_loo(cfg)["results"]
rows = []
for key, lab in [("aeb_shale", "Alam El Bueib shale"), ("paleo_res_sand", "Paleozoic reservoir sand")]:
    d = np.array([r[key]["err_model"] - r[key]["err_other"] for r in L.values()])
    k = int((d < 0).sum())
    rows.append([lab, f"{d.min():+.1f} to {d.max():+.1f}", d.mean(), k, len(d),
                 binomtest(k, len(d), 0.5, "two-sided").pvalue])
d = np.array([r["member_class"]["acc5_model"] - r["member_class"]["acc5_other"] for r in L.values()])
k = int((d > 0).sum())
rows.append(["Members, five groups (accuracy gain)", f"{d.min():+.1f} to {d.max():+.1f}", d.mean(), k, len(d),
             binomtest(k, len(d), 0.5, "greater").pvalue])
n = len(L)
rows.append(["Best case: model better at every well", "", np.nan, n, n, binomtest(n, n, 0.5, "two-sided").pvalue])
save_table(cfg, "table8_sign_tests", ["Comparison", "Paired difference range", "Mean difference",
                                      "Wells where model is better", "Wells", "Sign test p"], rows,
           "Paired differences (model minus other wells; error in percentage points, accuracy in %) and sign tests.",
           "Two-sided sign test for errors, one-sided for the member classification gain.", nd=3)
done(t0)
