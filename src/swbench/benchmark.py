"""Leave-one-well-out benchmark (Sections 4.4-4.8, Algorithm 1)."""
import json
import os
import numpy as np

from . import HORIZONS_FOUR, HORIZONS_TEN, MEMBERS, MEMBER_GROUPS5
from .config import path
from .io import load
from .inversion import Accumulator, make_operator
from .knn import KNN
from .lfm import WellLFMData, horizon_correction, lfm, monotone, strat_map
from .pseudowells import build, fill_edges
from .scenarios import draw
from .sig import bandpass, butter_filter, gauss_smooth, pearson, surrogate_chance_level
from .welltie import tie_all, wavelet_from_traces
from .wells import WellData

HSETS = {"four": HORIZONS_FOUR, "ten": HORIZONS_TEN}


def rng_for(cfg, *keys):
    return np.random.default_rng([cfg["seed"], *keys])


def nan_gauss(x, sigma_ms, dt):
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    num = gauss_smooth(np.where(ok, x, 0.0), sigma_ms, dt, axis=-1)
    den = gauss_smooth(ok.astype(float), sigma_ms, dt, axis=-1)
    out = num / np.where(den > 1e-6, den, np.nan)
    return np.where(ok, out, np.nan)


def finite_filter(x, dt, band):
    """Band/low-pass a series over its finite part only (NaN elsewhere)."""
    x = np.asarray(x, float)
    ok = np.flatnonzero(np.isfinite(x))
    out = np.full_like(x, np.nan)
    if len(ok) < 20:
        return out
    a, b = ok[0], ok[-1] + 1
    seg = x[a:b]
    if np.isnan(seg).any():
        i = np.arange(len(seg)); g = np.isfinite(seg)
        seg = np.interp(i, i[g], seg[g])
    lo, hi = band
    out[a:b] = butter_filter(seg, dt, low=lo if lo and lo > 0 else None, high=hi)
    return out


# ---------------------------------------------------------------------------
def compute_ties(ds, cfg):
    """Algorithm 1, step 1. Returns (JSON-ready summary, full detail)."""
    phase, score, res = tie_all(ds, cfg, rng_for(cfg, 1))
    out = {"phase": phase, "phase_scores": list(map(float, score)), "wells": {}}
    for k, r in res.items():
        out["wells"][k] = dict(shift=float(r["shift"]), corr=list(map(float, r["corr"])), chance=r["chance"],
                               status=list(r["status"]), scale=float(r["scale"]),
                               windows=[list(map(float, w)) for w in r["windows"]])
    return out, res


class Context:
    """Data, ties and shared inputs of one benchmark run."""

    def __init__(self, cfg, ties=None):
        self.cfg = cfg
        self.ds = load(path(cfg, "data_dir"))
        self.t = self.ds.t
        self.dt = self.ds.dt
        self.n = len(self.t)
        self.step = int(round(self.dt))
        self.tf = np.arange(self.t[0], self.t[-1] + self.dt - 1e-9, 1.0)
        cache = os.path.join(path(cfg, "results_dir"), "cache", "ties.json")
        if ties is None and os.path.exists(cache):
            with open(cache) as f:
                ties = json.load(f)
        if ties is None:
            ties = self.compute_ties()
        self.ties = ties
        for w in self.ds.wells:
            w.shift_ms = float(ties["wells"][w.name]["shift"])
        tied = [v["scale"] for v in ties["wells"].values() if v["status"][1] == "Tied"]
        self.amp_scale = float(np.median(tied if tied else [v["scale"] for v in ties["wells"].values()]))
        c = cfg["well_tie"]
        win = (c["shallow_window_ms"][0], c["target_window_ms"][1])
        self.spectra = [wavelet_from_traces(self.ds.data[i], self.t, win)[1] for i in range(len(self.ds.line_names))]
        self.wells = [WellData(w, self.tf, cfg, HORIZONS_TEN) for w in self.ds.wells]
        self.lfm_wells = {k: {w.name: WellLFMData(w, v, cfg["inversion"]["log_smooth_hz"]) for w in self.ds.wells}
                          for k, v in HSETS.items()}

    def compute_ties(self):
        ties, self._tie_detail = compute_ties(self.ds, self.cfg)
        return ties

    def well(self, name):
        return next(w for w in self.wells if w.name == name)

    def log4(self, wd, smooth_hz=None):
        """Well ln AI at seismic sampling (0-smooth_hz Hz)."""
        hz = smooth_hz or self.cfg["inversion"]["log_smooth_hz"]
        return finite_filter(wd.ln_ai, 1.0, (0, hz))[::self.step]


# ---------------------------------------------------------------------------
def horizon_sd(ctx, hset, train):
    sc = ctx.cfg["scenarios"]["horizon_sd_ms"][hset]
    names = HSETS[hset]
    if sc != "withheld":
        return float(sc)
    idx = ctx.ds.horizon_index(names)
    mis = np.array([ctx.ds.horizons[w.line][idx, w.trace] - w.H(names) for w in train])
    return np.sqrt((mis ** 2).mean(0)).clip(1.0, None)


def frame(ctx, test, train, hset, correct=True):
    """Interpreted horizons at the test trace, corrected to the training wells."""
    names = HSETS[hset]
    idx = ctx.ds.horizon_index(names)
    H = ctx.ds.horizons[test.line][idx, test.trace].copy()
    if correct:
        Hw = np.array([ctx.ds.horizons[w.line][idx, w.trace] for w in train])
        lw = [ctx.lfm_wells[hset][w.name] for w in train]
        H += horizon_correction(Hw, lw, np.array([test.x]), np.array([test.y]))[0]
    return monotone(H)


def invert_well(ctx, test, hset, n_sc, rng, pool):
    """Invert the trace nearest to a withheld well in n_sc scenarios."""
    cfg = ctx.cfg
    names = HSETS[hset]
    idx = ctx.ds.horizon_index(names)
    train = [w for w in ctx.wells if w.name != test.name]
    tnames = [w.name for w in train]
    scen = draw(cfg, rng, n_sc, len(ctx.ds.line_names), tnames, len(names), horizon_sd(ctx, hset, train))
    d = ctx.ds.data[test.line, test.trace]
    H0 = ctx.ds.horizons[test.line][idx, test.trace]
    acc = Accumulator(); means = []; lfms = []; ops = []
    for s, sc in enumerate(scen):
        used = [w for w in train if w.name != sc["drop"]]
        lw = [ctx.lfm_wells[hset][w.name] for w in used]
        H = H0.copy()
        if sc["hcorr"]:
            Hw = np.array([ctx.ds.horizons[w.line][idx, w.trace] for w in used])
            H += horizon_correction(Hw, lw, np.array([test.x]), np.array([test.y]))[0]
        H = monotone(H + sc["hshift"])
        m0 = lfm(ctx.t, H, test.x, test.y, lw, sc["power"], sc["cutoff"])[0]
        op = make_operator(sc, ctx.spectra, ctx.n, ctx.dt, ctx.amp_scale, cfg)
        mu = op.mean(d[None], m0[None])[0]
        acc.add(mu, op.post_var)
        means.append(mu); lfms.append(m0)
        if s < pool:
            ops.append((op, m0))
    return dict(hset=hset, names=names, mean=acc.mean, between_var=acc.between_var, within_var=acc.within,
                total_var=acc.total_var, means=np.array(means), lfm=np.mean(lfms, 0), pool=ops,
                frame=frame(ctx, test, train, hset), train=train, scenarios=scen)


def impedance_metrics(ctx, test, inv, rng):
    cfg = ctx.cfg["loo"]
    t = ctx.t
    log4 = ctx.log4(test)
    lo = test.tops["Bahariya"]
    hi = min(test.tops["Paleozoic"] + cfg["eval_paleozoic_ms"], test.t1)
    w = (t >= lo) & (t <= hi) & np.isfinite(log4)
    band_log = finite_filter(test.ln_ai, 1.0, cfg["band_hz"])[::ctx.step]
    band_inv = bandpass(inv["mean"], ctx.dt, cfg["band_hz"])
    band_lfm = bandpass(inv["lfm"], ctx.dt, cfg["band_hz"])
    w &= np.isfinite(band_log)
    sd = np.sqrt(inv["total_var"])
    return dict(
        r_inv=pearson(band_inv[w], band_log[w]),
        chance=surrogate_chance_level(band_inv[w], band_log[w], rng, cfg["n_surrogates"]),
        r_lfm=pearson(band_lfm[w], band_log[w]),
        err_inv=float(np.sqrt(np.mean((inv["mean"][w] - log4[w]) ** 2))),
        err_lfm=float(np.sqrt(np.mean((inv["lfm"][w] - log4[w]) ** 2))),
        coverage=float(np.mean(np.abs(log4[w] - inv["mean"][w]) <= cfg["coverage_z"] * sd[w]) * 100),
        t=t, mask=w, log4=log4, band_log=band_log, band_inv=band_inv, band_lfm=band_lfm, sd=sd,
        mean=inv["mean"], lfm=inv["lfm"])


def invert_pseudo(ctx, m4, pool, rng):
    """Model each pseudo-well with the wavelet of one scenario and invert it with another."""
    P = len(pool)
    A = rng.integers(P, size=len(m4)); B = rng.integers(P, size=len(m4))
    d = np.empty_like(m4); mu = np.empty_like(m4)
    for a in np.unique(A):
        i = A == a
        op = pool[a][0]
        d[i] = op.forward(m4[i]) + op.noise(rng, int(i.sum()))
    for b in np.unique(B):
        i = B == b
        op, m0 = pool[b]
        mu[i] = op.mean(d[i], m0[None])
    return mu


def _pseudo_m4(ctx, fine):
    m = fill_edges(fine)
    return butter_filter(m, 1.0, high=60.0, axis=-1)[:, ::ctx.step]


def _err(a, b, kind):
    a, b = np.asarray(a), np.asarray(b)
    if kind == "rmse":
        return float(np.sqrt(np.mean((a - b) ** 2)) * 100)
    return float(np.mean(np.abs(a - b)) * 100)


def _corr(a, b, kind):
    if kind == "spearman":
        from scipy.stats import spearmanr
        return float(spearmanr(a, b).statistic)
    return pearson(a, b)


def facies_test(ctx, test, inv, target, region, rng):
    """Predict a facies fraction at a withheld well and compare with references.

    target : 'shale', 'res_sand' or 'sand'; region : 'aeb' or 'paleozoic'
    """
    cfg = ctx.cfg
    kc, lc = cfg["knn"], cfg["loo"]
    names = inv["names"]
    train = inv["train"]
    H = inv["frame"]
    t, tf = ctx.t, ctx.tf
    iA, iM, iP = names.index("AEB-1"), names.index("Masajid"), names.index("Paleozoic")
    aeb_units = list(range(iA, iM))
    pw = build(rng, cfg["pseudowells"]["n"], tf, H, names, train, cfg,
               arrays=("ln_ai", "ind:" + target), aeb_units=aeb_units, paleo_unit=iP)
    m4 = _pseudo_m4(ctx, pw["ln_ai"])
    y4 = nan_gauss(pw["ind:" + target], kc["smooth_sigma_ms"], 1.0)[:, ::ctx.step]
    mi = invert_pseudo(ctx, m4, inv["pool"], rng)
    L = lc["eval_paleozoic_ms"]
    if region == "aeb":
        u = (t - H[iA]) / (H[iM] - H[iA])
    else:
        u = (t - H[iP]) / L
    U = np.broadcast_to(u, mi.shape)
    tm = (U >= 0) & (U < 1) & np.isfinite(y4)
    X = np.c_[mi[tm], U[tm]]
    knn = KNN(X, y4[tm], kc["k"], kc["position_weight"])
    knn_pos = KNN(X, y4[tm], kc["k"], kc["position_weight"], use_impedance=False)
    truth = nan_gauss(test.ind[target], kc["smooth_sigma_ms"], 1.0)[::ctx.step]
    if region == "aeb":
        ev = (t >= test.tops["AEB-1"]) & (t < test.tops["Masajid"])
    else:
        reach = max(w.t1 - w.tops["Paleozoic"] for w in train)
        ev = (t >= test.tops["Paleozoic"]) & (t < test.tops["Paleozoic"] + min(L, reach))
    ev &= np.isfinite(truth)
    nv = min(kc["n_versions"], len(inv["means"]))
    sel = rng.choice(len(inv["means"]), nv, replace=False)
    V = inv["means"][sel][:, ev]
    Xv = np.c_[V.ravel(), np.tile(u[ev], nv)]
    pv, neigh = knn.regress(Xv)
    pred = pv.reshape(nv, -1).mean(0)
    pooled = neigh.reshape(nv, ev.sum(), -1).transpose(1, 0, 2).reshape(ev.sum(), -1)
    lo, hi = np.percentile(pooled, kc["range_pct"], axis=1)
    p_pos, _ = knn_pos.regress(np.c_[np.zeros(ev.sum()), u[ev]])
    curves = []
    for w in train:
        cw = nan_gauss(w.ind[target], kc["smooth_sigma_ms"], 1.0)
        Hw = w.H(names)
        if region == "aeb":
            Tw = Hw[iA] + u[ev] * (Hw[iM] - Hw[iA])
        else:
            Tw = Hw[iP] + (t[ev] - H[iP])
        curves.append(np.interp(Tw, tf, cw, left=np.nan, right=np.nan))
    avg = np.nanmean(np.array(curves), 0)
    avg = np.where(np.isfinite(avg), avg, np.nanmean(avg))
    y = truth[ev]
    ek, ck = lc["facies_error"], lc["facies_corr"]
    return dict(err_model=_err(pred, y, ek), err_other=_err(avg, y, ek), err_pos=_err(p_pos, y, ek),
                r_model=_corr(pred, y, ck), r_other=_corr(avg, y, ck), r_pos=_corr(p_pos, y, ck),
                coverage=float(np.mean((y >= lo) & (y <= hi)) * 100),
                frac_log=float(np.mean(y)),
                t=t[ev], truth=y, pred=pred, lo=lo, hi=hi, avg=avg, pos=p_pos, n_eval=int(ev.sum()),
                n_train=int(tm.sum()))


# ---------------------------------------------------------------------------
def members_layers(ctx, test, inv_ten):
    """Members as layers in the low-frequency model: member mean impedance error."""
    t = ctx.t
    log4 = ctx.log4(test)
    err, err_avg = [], []
    for i, m in enumerate(MEMBERS):
        top = test.tops[m]; bot = test.tops[MEMBERS[i + 1]] if i + 1 < len(MEMBERS) else test.tops["Masajid"]
        s = (t >= top) & (t < bot) & np.isfinite(log4)
        if s.sum() < 2:
            continue
        lm = log4[s].mean()
        err.append(abs(inv_ten["mean"][s].mean() - lm) * 100)
        others = []
        for w in inv_ten["train"]:
            l4 = ctx.log4(w)
            tb = w.tops[MEMBERS[i + 1]] if i + 1 < len(MEMBERS) else w.tops["Masajid"]
            sw = (t >= w.tops[m]) & (t < tb) & np.isfinite(l4)
            if sw.sum():
                others.append(l4[sw].mean())
        err_avg.append(abs(np.mean(others) - lm) * 100)
    return dict(member_err=float(np.mean(err)), member_err_other=float(np.mean(err_avg)))


def pick_tops(ctx, test, inv_four, rng):
    """Match 6-30 Hz impedance at the withheld well to the stretched average of
    the other wells (Section 4.7, second test)."""
    cfg = ctx.cfg
    mc, band = cfg["members"], cfg["loo"]["band_hz"]
    tf = ctx.tf
    train = inv_four["train"]
    A1, Ma = test.tops["AEB-1"], test.tops["Masajid"]
    rel = {m: np.mean([(w.tops[m] - w.tops["AEB-1"]) / (w.tops["Masajid"] - w.tops["AEB-1"]) for w in train])
           for m in mc["tops_eval"]}
    est = {m: A1 + rel[m] * (Ma - A1) for m in rel}
    seg = (tf >= A1 - 60) & (tf <= Ma + 60)
    tseg = tf[seg]
    temps = []
    for w in train:
        bl = finite_filter(w.ln_ai, 1.0, band)
        Tw = strat_map(tseg, np.array([A1, Ma]), np.array([w.tops["AEB-1"], w.tops["Masajid"]]))
        temps.append(np.interp(Tw, tf, bl, left=np.nan, right=np.nan))
    temp = np.nanmean(temps, 0)
    trace = np.interp(tseg, ctx.t, bandpass(inv_four["mean"], ctx.dt, band))

    def pick(tr):
        out = {}
        for m, e in est.items():
            best = (-np.inf, 0)
            for dlt in np.arange(-mc["search_ms"], mc["search_ms"] + 1, 1.0):
                a = np.abs(tseg - e) <= mc["window_ms"]
                b = np.abs(tseg - (e + dlt)) <= mc["window_ms"]
                if a.sum() != b.sum():
                    continue
                c = pearson(temp[a], tr[b])
                if np.isfinite(c) and c > best[0]:
                    best = (c, dlt)
            out[m] = e + best[1]
        return out

    true = {m: test.tops[m] for m in est}
    pk = pick(trace)
    noise_err = {m: [] for m in est}
    for _ in range(mc["n_noise"]):
        nz = bandpass(rng.normal(size=ctx.n), ctx.dt, band)
        p = pick(np.interp(tseg, ctx.t, nz))
        for m in est:
            noise_err[m].append(abs(p[m] - true[m]))
    return {m: dict(err_seismic=abs(pk[m] - true[m]), err_position=abs(est[m] - true[m]),
                    err_noise=float(np.mean(noise_err[m]))) for m in est}


def classify_members(ctx, test, inv_four, rng):
    """Member classification with member-by-member pseudo-wells (Section 4.7, third test)."""
    cfg = ctx.cfg
    kc, pc = cfg["knn"], cfg["pseudowells"]
    t, tf = ctx.t, ctx.tf
    train = inv_four["train"]
    names = HORIZONS_TEN
    iA, iM = names.index("AEB-1"), names.index("Masajid")
    F4 = inv_four["frame"]
    A1, Ma = test.tops["AEB-1"], test.tops["Masajid"]
    n = pc["n"]
    base = np.empty(len(names))
    base[names.index("Bahariya")] = F4[HORIZONS_FOUR.index("Bahariya")]
    base[names.index("Paleozoic")] = F4[HORIZONS_FOUR.index("Paleozoic")]
    base[iA], base[iM] = A1, Ma
    Hp = np.repeat(base[None], n, 0)
    th = Ma - A1
    for p in range(n):
        w = train[rng.integers(len(train))]
        r = np.array([(w.tops[m] - w.tops["AEB-1"]) / (w.tops["Masajid"] - w.tops["AEB-1"]) for m in MEMBERS[1:]])
        r = np.sort(np.clip(r + rng.normal(0, pc["member_top_jitter_ms"] / th, len(r)), 0.01, 0.99))
        Hp[p, iA + 1:iM] = A1 + r * th
    pw = build(rng, n, tf, Hp, names, train, cfg, arrays=("ln_ai",),
               aeb_units=list(range(iA, iM)), paleo_unit=names.index("Paleozoic"), truncate_units=True)
    m4 = _pseudo_m4(ctx, pw["ln_ai"])
    mi = invert_pseudo(ctx, m4, inv_four["pool"], rng)
    lab = np.full((n, ctx.n), -1)
    for p in range(n):
        k = np.searchsorted(Hp[p], t, side="right") - 1
        lab[p] = np.where((k >= iA) & (k < iM), k - iA, -1)
    u = (t - A1) / th
    U = np.broadcast_to(u, mi.shape)
    tm = (lab >= 0) & (U >= 0) & (U < 1)
    knn = KNN(np.c_[mi[tm], U[tm]], lab[tm], kc["k"], kc["position_weight"])
    truth = test.member_index(tf, MEMBERS)[::ctx.step]
    ev = truth >= 0
    nv = min(kc["n_versions"], len(inv_four["means"]))
    sel = rng.choice(len(inv_four["means"]), nv, replace=False)

    def vote(V):
        _, prob = knn.classify(np.c_[V.ravel(), np.tile(u[ev], len(V))], len(MEMBERS))
        return prob.reshape(len(V), ev.sum(), -1).sum(0).argmax(1)

    V = inv_four["means"][sel][:, ev]
    pred = vote(V)
    sh = int(round(cfg["members"]["shift_ms"] / ctx.dt))
    Vs = np.array([np.r_[np.full(sh, v[0]), v[:-sh]] for v in inv_four["means"][sel]])[:, ev]
    pred_shift = vote(Vs)
    rel = np.array([np.mean([(w.tops[m] - w.tops["AEB-1"]) / (w.tops["Masajid"] - w.tops["AEB-1"]) for w in train])
                    for m in MEMBERS])
    pred_avg = np.clip(np.searchsorted(rel, u[ev], side="right") - 1, 0, len(MEMBERS) - 1)
    g = np.vectorize(lambda i: MEMBER_GROUPS5[MEMBERS[i]])
    y = truth[ev]
    acc = lambda p: float(np.mean(p == y) * 100)
    acc5 = lambda p: float(np.mean(g(p) == g(y)) * 100)
    per_member = {MEMBERS[i]: float(np.mean(pred[y == i] == i) * 100) for i in range(len(MEMBERS)) if (y == i).any()}
    return dict(acc7_model=acc(pred), acc7_other=acc(pred_avg), acc7_shift=acc(pred_shift),
                acc5_model=acc5(pred), acc5_other=acc5(pred_avg), acc5_shift=acc5(pred_shift),
                per_member=per_member, t=t[ev], truth=y, pred=pred, pred_avg=pred_avg)


# ---------------------------------------------------------------------------
def run_loo(ctx, wells=None, log=print):
    """Algorithm 1, step 2-3 for every well. Returns per-well results."""
    cfg = ctx.cfg
    out = {}
    pool = cfg["pseudowells"]["scenario_pool"]
    nsc = cfg["inversion"]["n_scenarios_loo"]
    for wi, test in enumerate(ctx.wells):
        if wells and test.name not in wells:
            continue
        r = {}
        inv4 = invert_well(ctx, test, "four", nsc, rng_for(cfg, 10, wi), pool)
        inv10 = invert_well(ctx, test, "ten", nsc, rng_for(cfg, 11, wi), pool)
        r["impedance_four"] = impedance_metrics(ctx, test, inv4, rng_for(cfg, 12, wi))
        r["impedance_ten"] = impedance_metrics(ctx, test, inv10, rng_for(cfg, 13, wi))
        r["aeb_shale"] = facies_test(ctx, test, inv4, "shale", "aeb", rng_for(cfg, 14, wi))
        r["paleo_res_sand"] = facies_test(ctx, test, inv10, "res_sand", "paleozoic", rng_for(cfg, 15, wi))
        r["members_layers"] = members_layers(ctx, test, inv10)
        r["member_tops"] = pick_tops(ctx, test, inv4, rng_for(cfg, 16, wi))
        r["member_class"] = classify_members(ctx, test, inv4, rng_for(cfg, 17, wi))
        out[test.name] = r
        log(f"  {test.name}: done")
    return out


# ---------------------------------------------------------------------------
def invert_lines(ctx, n_sc, rng, lines=None):
    """Invert every line in n_sc scenarios with the ten-horizon low-frequency model."""
    cfg = ctx.cfg
    names = HORIZONS_TEN
    idx = ctx.ds.horizon_index(names)
    wells = ctx.wells
    scen = draw(cfg, rng, n_sc, len(ctx.ds.line_names), [w.name for w in wells], len(names),
                horizon_sd(ctx, "ten", wells))
    lines = range(len(ctx.ds.line_names)) if lines is None else lines
    acc = {i: Accumulator() for i in lines}
    for sc in scen:
        used = [w for w in wells if w.name != sc["drop"]]
        lw = [ctx.lfm_wells["ten"][w.name] for w in used]
        op = make_operator(sc, ctx.spectra, ctx.n, ctx.dt, ctx.amp_scale, cfg)
        Hw = np.array([ctx.ds.horizons[w.line][idx, w.trace] for w in used])
        for i in lines:
            x, y = ctx.ds.x[i], ctx.ds.y[i]
            H = ctx.ds.horizons[i][idx].T.copy()
            if sc["hcorr"]:
                H += horizon_correction(Hw, lw, x, y)
            H = np.array([monotone(h) for h in H + sc["hshift"]])
            m0 = lfm(ctx.t, H, x, y, lw, sc["power"], sc["cutoff"])
            acc[i].add(op.mean(ctx.ds.data[i], m0), op.post_var[None])
    return {i: dict(mean=a.mean, total_sd=np.sqrt(a.total_var), between_sd=np.sqrt(a.between_var)) for i, a in acc.items()}
