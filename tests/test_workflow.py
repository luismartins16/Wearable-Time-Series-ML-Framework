import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wearable_ml.benchmark import benchmark
from wearable_ml.config import load
from wearable_ml.explain import explain
from wearable_ml.pipeline import ablate, load_run, predict, run
from wearable_ml.synthetic import generate


@pytest.mark.parametrize("holdout", [True, False])
def test_fit_reload_and_explain(tmp_path, holdout):
    cfg = load(Path(__file__).resolve().parents[1] / "configs/demo.yaml")
    cfg.data.path = tmp_path / "synthetic.csv"
    generate(cfg.data.path)
    cfg.epochs = 1
    cfg.grid.architecture = ["custom_cnn"]
    cfg.grid.balance = ["weighted"]
    cfg.ablations = {"acc": ["acceleration"]}
    if not holdout:
        cfg.validation.holdout_sites = []
    root = tmp_path / "experiment"
    assert run(cfg, root) == "custom_cnn"
    _, _, parts, selection = load_run(root)
    assert bool(parts["test"]) == holdout
    folder = root / "models" / selection["winner"]
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics["scope"] == ("holdout" if holdout else "selection CV")
    explain(root, tmp_path / "xai", steps=4, limit=2)
    with np.load(tmp_path / "xai/attribution.npz") as values:
        assert values["gradcam"].shape == (2, 48)
        assert np.isfinite(values["ig"]).all()
    if holdout:
        benchmark(root, tmp_path / "cost", repeats=3)
        assert len(pd.read_csv(tmp_path / "cost/latency.csv")) == 2
        explain(root, tmp_path / "contrast", steps=4, limit=1, target="contrast")
        ablate(root, tmp_path / "ablation")
        assert (tmp_path / "ablation/models/acc/metrics.json").exists()
        with pytest.raises(ValueError, match="unseen"):
            predict(root, cfg.data.path, tmp_path / "external")
        df = pd.read_csv(cfg.data.path)
        df["subject"] = "new_" + df.subject
        df.to_csv(cfg.data.path, index=False)
        predict(root, cfg.data.path, tmp_path / "external")
        assert (tmp_path / "external/metrics.json").exists()
        with pytest.raises(ValueError, match="changed"):
            load_run(root)
