"""Smoke & reproducibility tests for experiments/run_all.py (EV-1..EV-7, C1–C5, GR-5, GR-6)."""
from __future__ import annotations

import json
import py_compile

import pandas as pd
import pytest

from experiments.run_all import _wilcoxon_summary, run_all_experiments
from src.utils import config as C

STEEL = C.SAMPLES_DIR / "steel_plant_2018.csv"


def test_wilcoxon_summary_direction_and_edge_cases():
    """EV-6: Paired Wilcoxon summary detects clear improvement, degradation, and identical inputs cleanly."""
    imp = _wilcoxon_summary([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], [5.0, 6.0, 7.0, 8.0, 9.0, 10.0], higher_is_better=True)
    assert imp["p_value"] < 0.05
    assert imp["verdict"] == "improved (p<0.05)"
    assert imp["rank_biserial_r"] == 1.0

    deg = _wilcoxon_summary([10.0, 11.0, 12.0, 13.0, 14.0, 15.0], [5.0, 6.0, 7.0, 8.0, 9.0, 10.0], higher_is_better=False)
    assert deg["verdict"] == "worse (p<0.05)"

    same = _wilcoxon_summary([5.0, 5.0, 5.0], [5.0, 5.0, 5.0], higher_is_better=True)
    assert same["p_value"] == 1.0 and same["verdict"] == "neutral (ns)"


def test_run_all_experiments_quick_reproducible(tmp_path):
    """EV-7 & GR-5: Quick run produces all expected CSVs, JSON manifest, and 6 PNG figures reproducibly."""
    if not STEEL.exists():
        pytest.skip("steel_plant_2018.csv missing")

    out1 = tmp_path / "exp1"
    s1 = run_all_experiments(plants=["steel", "paper"], seeds=[1, 2], days=12, warmup_days=30, out_dir=out1)

    expected_files = [
        "experiment_summary.json",
        "ev3_baselines.csv",
        "ev5_ablations.csv",
        "ev6_wilcoxon_stats.csv",
        "c1_realised_vs_promised.csv",
        "c2_negotiation.csv",
        "c3_uncertainty_risk.csv",
        "c3_price_of_robustness.csv",
        "c4_promise_calibration.csv",
        "c4_shift_decomposition.csv",
        "c5_preference_learning.csv",
        "c5_noisy_feedback.csv",
        "c5_learning_curves.csv",
        "fig_c1_realised_vs_promised.png",
        "fig_c2_negotiation_tradeoff.png",
        "fig_c3_price_of_robustness.png",
        "fig_c4_promise_calibration.png",
        "fig_c5_preference_and_noise.png",
        "fig_ev5_ablations.png",
    ]
    for fname in expected_files:
        assert (out1 / fname).exists(), f"Missing experiment output {fname}"

    loaded = json.loads((out1 / "experiment_summary.json").read_text(encoding="utf-8"))
    assert loaded["config"]["plants"] == ["steel", "paper"]
    assert len(loaded["ev3_baselines"]) == 5
    assert len(loaded["ev5_ablations"]) == 7
    assert len(loaded["c2_negotiation"]) == 4
    assert len(loaded["c3_price_of_robustness"]) == 6
    assert len(loaded["c5_noisy_feedback"]) == 4

    # Verify UI-6 compiles cleanly
    py_compile.compile("dashboard/product/p15_contributions.py", doraise=True)
    py_compile.compile("dashboard/app.py", doraise=True)

    # Confirm deterministic numbers on second run with same seed
    out2 = tmp_path / "exp2"
    s2 = run_all_experiments(plants=["steel", "paper"], seeds=[1, 2], days=12, warmup_days=30, out_dir=out2)
    df1 = pd.read_csv(out1 / "c1_realised_vs_promised.csv")
    df2 = pd.read_csv(out2 / "c1_realised_vs_promised.csv")
    pd.testing.assert_frame_equal(df1, df2)
    assert s1["c4_promise_calibration"] == s2["c4_promise_calibration"]
