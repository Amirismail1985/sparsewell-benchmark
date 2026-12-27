"""End-to-end checks on a small synthetic dataset with the quick settings."""
import numpy as np
from swbench.benchmark import Context, run_loo, invert_lines, rng_for


def test_ties_recover_phase_and_shifts(small_cfg):
    cfg = dict(small_cfg); cfg["well_tie"] = dict(cfg["well_tie"], phase_step_deg=10)
    ctx = Context(cfg)
    ph = ctx.ties["phase"]
    assert min(abs(ph - 130), 360 - abs(ph - 130)) <= 30
    truth = np.load(cfg["data_dir"] + "/truth/truth.npz")["tie_shifts_ms"]
    for w, s in zip(ctx.ds.wells, truth):
        if w.name != "W3":  # W3 carries a time-depth drift on purpose
            assert abs(ctx.ties["wells"][w.name]["shift"] - s) <= 4
    assert ctx.ties["wells"]["W3"]["status"][1] == "Not tied"


def test_loo_one_well_is_deterministic(small_cfg):
    a = run_loo(Context(small_cfg), wells=["W1"], log=lambda *_: None)["W1"]
    b = run_loo(Context(small_cfg), wells=["W1"], log=lambda *_: None)["W1"]
    for key in ("err_model", "err_other", "r_model"):
        assert a["aeb_shale"][key] == b["aeb_shale"][key]
    imp = a["impedance_four"]
    assert np.isfinite(imp["r_inv"]) and imp["r_inv"] > imp["chance"]
    assert 0 <= a["member_class"]["acc5_model"] <= 100
    assert set(a["member_tops"]) == set(small_cfg["members"]["tops_eval"])


def test_line_inversion_uncertainty(small_cfg):
    ctx = Context(small_cfg)
    res = invert_lines(ctx, 4, rng_for(small_cfg, 99), lines=[0])
    r = res[0]
    assert r["mean"].shape == ctx.ds.data[0].shape
    assert np.all(r["total_sd"] >= r["between_sd"] - 1e-12)
