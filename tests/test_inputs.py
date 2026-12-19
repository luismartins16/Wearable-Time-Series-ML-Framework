from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from wearable_ml.analysis import analyze
from wearable_ml.config import Grid, load
from wearable_ml.data import export_npz, fit_scale, read, windows
from wearable_ml.models import create_default_model_factory
from wearable_ml.reports import signed_rank_p
from wearable_ml.splits import partition
from wearable_ml.synthetic import generate
from wearable_ml.training import specification

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def cfg(tmp_path):
    recipe = load(ROOT / "configs/demo.yaml")
    recipe.data.path = tmp_path / "raw.csv"
    generate(recipe.data.path)
    return recipe


def test_csv_alias_archive_and_digest(cfg, tmp_path):
    frame = read(cfg.data)
    cfg.data.columns = {"subject": "person", "label": "action"}
    frame.rename(columns=cfg.data.columns).to_csv(cfg.data.path, index=False)
    canonical = read(cfg.data)
    path = tmp_path / "flat.npz"
    export_npz(canonical, cfg.data, path)
    cfg.data.format = "npz"
    cfg.data.path = path
    pd.testing.assert_frame_equal(canonical, read(cfg.data))
    cfg.data.hz += 1
    with pytest.raises(ValueError, match="sample rate"):
        read(cfg.data)


def test_invalid_samples_leave_gaps(cfg):
    raw = read(cfg.data).iloc[:109].copy()
    raw.loc[52, "label"] = "-1"
    raw.loc[52, "ax"] = np.nan
    raw.to_csv(cfg.data.path, index=False)
    batch = windows(read(cfg.data), cfg, next(cfg.grid.candidates()))
    assert batch.rows.start.tolist() == [0, 53]
    assert batch.x.shape == (2, 48, 8)
    assert np.isfinite(batch.x).all()


@pytest.mark.parametrize("method,expected", [("grouped", 2), ("loso", 6), ("loio", 3)])
def test_subject_isolation(cfg, method, expected):
    frame = read(cfg.data)
    cfg.validation.method = method
    s = partition(frame, cfg)
    assert len(s["folds"]) == expected
    seen = []
    for f in s["folds"]:
        assert not set(f["train"]) & set(f["validation"])
        assert set(f["train"] + f["validation"]) == set(s["development"])
        assert not set(s["development"]) & set(s["test"])
        seen.extend(f["validation"])
        if method == "loio":

            def sites(ids):
                return set(frame.loc[frame.subject.isin(ids), "site"])

            assert not sites(f["train"]) & sites(f["validation"])
    assert sorted(seen) == s["development"]


def test_scaling_uses_train_only(cfg, tmp_path):
    source = read(cfg.data)
    source.loc[source.site == "lab_d", "ax"] = 1e6
    source.to_csv(cfg.data.path, index=False)
    batch = windows(source, cfg, next(cfg.grid.candidates()))
    shift, scale = fit_scale(batch.select(partition(source, cfg)["development"]).x, "standard")
    assert shift[0] < 10 and scale[0] < 10
    table, features = analyze(cfg, tmp_path / "analysis")
    assert "lab_d" not in set(table.site)
    assert np.isfinite(features.to_numpy()).all()


@pytest.mark.parametrize("fault", ["duplicate", "missing", "unknown", "split"])
def test_quality_controls(cfg, fault):
    raw = read(cfg.data)
    if fault == "duplicate":
        raw.loc[1, "sample"] = 0
    if fault == "missing":
        raw.loc[0, "ax"] = np.inf
    if fault == "unknown":
        raw.loc[0, "label"] = "unmapped"
    if fault == "split":
        raw["split"] = "train"
        raw.loc[1, "split"] = "test"
    raw.to_csv(cfg.data.path, index=False)
    with pytest.raises(ValueError):
        read(cfg.data)


def test_uci_official_split(tmp_path):
    cfg = load(ROOT / "configs/uci_har.yaml")
    cfg.data.path = tmp_path
    for part, ids in [("train", [1, 2, 3]), ("test", [4, 4, 5])]:
        path = tmp_path / part
        signals = path / "Inertial Signals"
        signals.mkdir(parents=True)
        for channel in cfg.data.axes:
            np.savetxt(signals / f"{channel}_{part}.txt", np.ones((3, 128)))
        np.savetxt(path / f"subject_{part}.txt", ids, fmt="%d")
        np.savetxt(path / f"y_{part}.txt", [1, 3, 6], fmt="%d")
    frame = read(cfg.data)
    assert partition(frame, cfg)["test"] == ["4", "5"]
    items = windows(frame, cfg, next(cfg.grid.candidates()))
    assert items.x.shape == (6, 128, 6)
    assert items.y.tolist() == [0, 2, 5] * 2
    cfg.validation.holdout_fraction = 0.2
    with pytest.raises(ValueError, match="overridden"):
        partition(frame, cfg)


def test_label_purity_and_isolation(cfg):
    frame = read(cfg.data).iloc[:96].copy()
    frame["label"] = (["rest"] * 24 + ["periodic"] * 24) * 2
    frame.loc[48:, "trial"] = "second"
    params = next(cfg.grid.candidates())
    assert windows(frame, cfg, params).y.tolist() == [0, 0]
    cfg.label_policy = "center"
    assert windows(frame, cfg, params).y.tolist() == [1, 1]
    cfg.label_policy = "strict_pure"
    with pytest.raises(ValueError, match="No eligible"):
        windows(frame, cfg, params)


def test_grid_and_ties():
    assert len(list(load(ROOT / "configs/search.yaml").grid.candidates())) == 80
    with pytest.raises(ValueError):
        list(Grid(window=[16], overlap=[0.49, 0.50]).candidates())
    assert signed_rank_p(np.array([1.0, 1.0, 0.0])) == 0.5
    assert signed_rank_p(np.zeros(4)) == 1.0


@pytest.mark.parametrize(
    "arch,file",
    zip(
        ["custom_cnn", "custom_bilstm", "custom_bigru", "cnn_bilstm", "transformer_encoder"],
        ["cnn", "bilstm", "bigru", "cnn_bilstm", "transformer"],
    ),
)
def test_variant_dynamic_schema(cfg, arch, file):
    torch.set_num_threads(1)
    cfg.variants = {arch: ROOT / f"configs/models/variants/{file}_baseline.yaml"}
    p = dict(next(cfg.grid.candidates()), architecture=arch)
    model = create_default_model_factory().create(specification(cfg, p, 3))
    assert model(torch.randn(2, 48, 3)).shape == (2, 3)
