"""Freeze the validation ranking before evaluating any test participant."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .config import Recipe
from .data import read, windows
from .models import ModelSpecification
from .reports import comparison, evaluate, save, summary
from .splits import partition
from .training import fit, infer, specification


def digest(frame):
    values = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def subset(frame, ids):
    return frame.loc[frame.subject.isin(ids)].reset_index(drop=True)


def snapshot(out, cfg, frame, parts):
    out.mkdir(exist_ok=False, parents=True)
    save(out / "recipe.json", cfg.model_dump(mode="json"))
    save(out / "partition.json", parts)
    save(
        out / "environment.json",
        dict(
            python=platform.python_version(),
            data_hash=digest(frame),
            packages={
                name: version(name)
                for name in (
                    "numpy",
                    "torch",
                    "pandas",
                    "scipy",
                    "captum",
                    "matplotlib",
                    "pydantic",
                    "pyyaml",
                )
            },
        ),
    )


def load_run(root):
    root = Path(root)

    def get(file):
        return json.loads((root / (file + ".json")).read_text(encoding="utf-8"))

    cfg = Recipe.model_validate(get("recipe"))
    torch.set_num_threads(cfg.threads)
    frame = read(cfg.data)
    if get("environment")["data_hash"] != digest(frame):
        raise ValueError("Source data changed since training")
    return cfg, frame, get("partition"), get("selection")


def plan(cfg):
    frame = read(cfg.data)
    parts = partition(frame, cfg)
    candidates = list(cfg.grid.candidates())
    return dict(
        subjects=frame.subject.nunique(),
        samples=len(frame),
        development=len(parts["development"]),
        holdout=len(parts["test"]),
        folds=len(parts["folds"]),
        candidates=candidates,
        cv_fits=len(parts["folds"]) * len(candidates),
        refits=len(cfg.grid.architecture),
    )


def search(cfg, dev, parts, out):
    results = []
    by_arch = {}
    previous = None
    for i, p in enumerate(cfg.grid.candidates()):
        arch = p["architecture"]
        folder = out / "search" / f"candidate_{i:04d}"
        key = p["window"], p["stride"]
        if key != previous:
            items = windows(dev, cfg, p)
            previous = key
        spec = specification(cfg, p, len(items.channels))
        log = []
        for j, fold in enumerate(parts["folds"]):
            train = items.select(fold["train"])
            val = items.select(fold["validation"])
            print(
                f"Candidate {i} {p} | fold {j + 1}/{len(parts['folds'])} | train {len(train.y)} validation {len(val.y)}"
            )
            best = fit(cfg, p, train, folder / f"fold_{j:03d}", cfg.seed + j, cfg.epochs, val, spec)
            log.append(dict(fold=j, validation_windows=len(val.y), **best))
        table = pd.DataFrame(log)
        table.to_csv(folder / "folds.csv", index=False)
        score = float(table.val_macro_f1.mean())
        epochs = max(1, int(np.floor(table.epoch.median() + 0.5)))
        results.append(
            dict(
                candidate=i,
                **p,
                mean_validation_f1=score,
                sd_validation_f1=table.val_macro_f1.std(),
                refit_epochs=epochs,
            )
        )
        pd.DataFrame(results).to_csv(out / "search.csv", index=False)
        if arch not in by_arch or by_arch[arch]["score"] < score:
            by_arch[arch] = dict(
                candidate=i,
                params=p,
                epochs=epochs,
                score=score,
                spec=spec.model_dump(mode="json"),
                groups=list(cfg.data.sensors),
            )
    return dict(winner=max(by_arch, key=lambda name: by_arch[name]["score"]), models=by_arch)


def finish(cfg, frame, parts, choice, out, *, exploratory=False):
    save(out / "selection.json", choice)
    dev = subset(frame, parts["development"])
    # All specifications and epoch counts are frozen before the first test evaluation.
    for name, row in choice["models"].items():
        p = row["params"]
        train = windows(dev, cfg, p, row["groups"]).select(parts["development"])
        print(f"Refit {name} | {len(train.y)} windows")
        fit(
            cfg,
            p,
            train,
            out / "models" / name,
            cfg.seed,
            row["epochs"],
            spec=ModelSpecification.model_validate(row["spec"]),
        )
    records = []
    subjects = {}
    test = parts["test"]
    evaluation = subset(frame, test) if test else dev
    for name, row in choice["models"].items():
        p = row["params"]
        folder = out / "models" / name
        items = windows(evaluation, cfg, p, row["groups"]).select(test or parts["development"])
        if test:
            mode = "holdout"
            prob = infer(folder / "checkpoint.pt", items)
        else:
            mode = "selection CV"
            prob = np.zeros((len(items.y), len(cfg.data.classes)), dtype="float32")
            for j, fold in enumerate(parts["folds"]):
                if exploratory:
                    cv_folder = out / "search" / name / f"fold_{j:03d}"
                    fit(
                        cfg,
                        p,
                        items.select(fold["train"]),
                        cv_folder,
                        cfg.seed + j,
                        row["epochs"],
                        spec=ModelSpecification.model_validate(row["spec"]),
                    )
                else:
                    cv_folder = (
                        out / "search" / f"candidate_{row['candidate']:04d}" / f"fold_{j:03d}"
                    )
                ids = fold["validation"]
                prob[items.rows.subject.isin(ids)] = infer(
                    cv_folder / "checkpoint.pt", items.select(ids)
                )
        if exploratory:
            mode = "exploratory " + mode
        subjects[name], metrics = evaluate(folder, cfg, items, prob, mode)
        records.append(dict(name=name, **metrics))
    comparison(out, subjects)
    summary(out, records, choice["winner"])


def run(cfg, out):
    out = Path(out)
    frame = read(cfg.data)
    parts = partition(frame, cfg)
    snapshot(out, cfg, frame, parts)
    choice = search(cfg, subset(frame, parts["development"]), parts, out)
    finish(cfg, frame, parts, choice, out)
    return choice["winner"]


def ablate(root, out, model=None):
    cfg, frame, parts, choice = load_run(root)
    name = model or choice["winner"]
    base = choice["models"][name]
    if not cfg.ablations or "all_sensors" in cfg.ablations:
        raise ValueError("Configure sensor subsets and reserve all_sensors for the reference")
    out = Path(out)
    snapshot(out, cfg, frame, parts)
    selection = dict(winner="all_sensors", source_model=name, models={"all_sensors": base})
    for case, groups in cfg.ablations.items():
        width = sum(len(cfg.data.sensors[g]) + int(g in cfg.data.magnitudes) for g in groups)
        spec = specification(cfg, base["params"], width)
        if name in cfg.variants:
            original = base["spec"]["architecture_parameters"]["_variant"]
            if spec.architecture_parameters["_variant"] != original:
                raise ValueError("Model variant changed after selection")
        selection["models"][case] = dict(base, groups=groups, spec=spec.model_dump(mode="json"))
    finish(cfg, frame, parts, selection, out, exploratory=True)


def predict(root, source, out, model=None):
    """External labelled evaluation using exactly the fitted preprocessing."""
    root = Path(root)
    cfg = Recipe.model_validate_json((root / "recipe.json").read_text(encoding="utf-8"))
    cfg.data.path = Path(source).resolve()
    torch.set_num_threads(cfg.threads)
    choice = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    name = model or choice["winner"]
    row = choice["models"][name]
    frame = read(cfg.data)
    parts = json.loads((root / "partition.json").read_text(encoding="utf-8"))
    if set(frame.subject) & set(parts["development"] + parts["test"]):
        raise ValueError("Use previously unseen subjects with globally unique IDs")
    items = windows(frame, cfg, row["params"], row["groups"]).select(frame.subject.unique())
    prob = infer(root / "models" / name / "checkpoint.pt", items)
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    evaluate(out, cfg, items, prob, "external")
