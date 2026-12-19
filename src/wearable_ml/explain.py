"""Audit selected predictions against frozen checkpoints, then explain logits."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients, Saliency
from matplotlib.figure import Figure

from .data import windows
from .pipeline import load_run, subset
from .reports import save
from .training import restore
from .xai.gradcam import compute_gradcam_1d, resolve_gradcam_layer
from .xai.runtime import gradient_backend_context, resolve_device


class Margin(torch.nn.Module):
    """Difference between two logits chosen at the explained input."""

    def __init__(self, model, top, alternative):
        super().__init__()
        self.model = model
        self.top = top
        self.alternative = alternative

    def forward(self, x):
        logits = self.model(x)
        return (logits[:, self.top] - logits[:, self.alternative]).unsqueeze(1)


def explain(root, out, model=None, steps=64, limit=12, target="predicted"):
    if limit < 1 or steps < 2 or target not in ("predicted", "reference", "contrast"):
        raise ValueError("Check explanation limit, target and steps")
    root = Path(root)
    out = Path(out)
    cfg, frame, parts, choice = load_run(root)
    name = model or choice["winner"]
    row = choice["models"][name]
    ids = parts["test"] or parts["development"]
    items = windows(subset(frame, ids), cfg, row["params"], row["groups"]).select(ids)
    folder = root / "models" / name
    saved = pd.read_csv(folder / "predictions.csv", dtype=str, keep_default_na=False)
    for col in ["subject", "site", "trial", "start", "stop"]:
        if not saved[col].equals(items.rows[col].astype(str)):
            raise ValueError("Prediction metadata no longer align")
    probs = saved[["prob_" + c for c in cfg.data.classes]].to_numpy(dtype=float)
    rng = np.random.default_rng(cfg.seed)
    # Round-robin across reference classes.
    order = np.concatenate(
        [rng.permutation(np.flatnonzero(items.y == i)) for i in np.unique(items.y)]
    )
    counts = pd.Series(items.y[order]).groupby(items.y[order]).cumcount()
    chosen = order[np.argsort(counts.to_numpy(), kind="stable")[:limit]]
    device = resolve_device(cfg.device)
    folds = {s: i for i, fold in enumerate(parts["folds"]) for s in fold["validation"]}
    records = []
    arrays = {}
    current = None
    for i in chosen:
        location = folder
        if not parts["test"]:
            subdir = name if "source_model" in choice else f"candidate_{row['candidate']:04d}"
            location = root / "search" / subdir / f"fold_{folds[items.rows.subject.iloc[i]]:03d}"
        if location != current:
            net, ck = restore(location / "checkpoint.pt")
            net.to(device)
            current = location
        x = (
            ((torch.from_numpy(items.x[i : i + 1]) - ck["shift"]) / ck["scale"])
            .to(device)
            .requires_grad_()
        )
        top, alternative = np.argsort(-probs[i], kind="stable")[:2].tolist()
        label = int(items.y[i]) if target == "reference" else top
        target_name = cfg.data.classes[label]
        objective = net
        if target == "contrast":
            objective = Margin(net, top, alternative).eval()
            target_name += " vs " + cfg.data.classes[alternative]
            label = 0
        with gradient_backend_context(net, device):
            with torch.no_grad():
                actual = net(x).softmax(1).cpu().numpy()[0]
            if not np.allclose(actual, probs[i], atol=2e-5, rtol=1e-4):
                raise ValueError("Checkpoint prediction differs from saved evaluation")
            ig, delta = IntegratedGradients(objective).attribute(
                x,
                baselines=0.0,
                target=label,
                n_steps=steps,
                internal_batch_size=min(16, steps),
                return_convergence_delta=True,
            )
            saliency = Saliency(objective).attribute(x, target=label, abs=False)
            result = {"ig": ig, "saliency": saliency}
            if any(isinstance(m, torch.nn.Conv1d) for m in net.modules()):
                cam, _ = compute_gradcam_1d(
                    objective, x, torch.tensor([label], device=device), resolve_gradcam_layer(net)
                )
                result["gradcam"] = cam
            for key, attr in result.items():
                if not torch.isfinite(attr).all():
                    raise ValueError("Non-finite explanation")
                arrays.setdefault(key, []).append(attr.detach().cpu().numpy()[0])
            records.append(
                dict(
                    window=int(i),
                    target=target_name,
                    delta=float(delta.detach().cpu().item()),
                )
            )
    out.mkdir(exist_ok=False, parents=True)
    arrays = {k: np.stack(v) for k, v in arrays.items()}
    np.savez_compressed(
        out / "attribution.npz", indices=chosen, channels=np.asarray(items.channels), **arrays
    )
    log = pd.DataFrame(records)
    log.to_csv(out / "convergence.csv", index=False)
    save(
        out / "method.json",
        dict(
            model=name,
            target=target,
            baseline="zero in model units",
            steps=steps,
            max_absolute_delta=float(log.delta.abs().max()),
            mean_absolute_delta=float(log.delta.abs().mean()),
        ),
    )
    ranks = pd.DataFrame(
        {k: np.abs(arrays[k]).mean((0, 1)) for k in ("ig", "saliency")}, index=items.channels
    )
    ranks.to_csv(out / "channels.csv", index_label="channel")
    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(np.abs(arrays["ig"]).mean(0).T, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(items.channels)), items.channels)
    ax.set(title="Mean absolute Integrated Gradients", xlabel="Sample within window")
    fig.colorbar(im, ax=ax)
    fig.savefig(out / "importance.png", dpi=130)
