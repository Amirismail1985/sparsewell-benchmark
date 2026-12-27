"""Algorithm 1, step 2: leave-one-well-out runs for every well (impedance,
Alam El Bueib shale, Paleozoic reservoir sand and members). Results are
cached in results/cache/loo.pkl for scripts 06-09."""
import os
import pickle
import time
from _setup import setup, done
from swbench.benchmark import Context, run_loo
from swbench.report import outdir

cfg, t0 = setup(__doc__)
ctx = Context(cfg)
t1 = time.time()
res = run_loo(ctx)
per_well = (time.time() - t1) / len(res)
for r in res.values():  # drop large arrays not needed downstream
    for k in ("impedance_four", "impedance_ten"):
        r[k].pop("band_lfm", None)
with open(os.path.join(outdir(cfg, "cache"), "loo.pkl"), "wb") as f:
    pickle.dump(dict(results=res, seconds_per_well=per_well, ties=ctx.ties), f)
print(f"  {per_well:.1f} s per withheld well")
done(t0)
