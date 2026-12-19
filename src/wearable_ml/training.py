"""Participant-isolated training, selection and checkpoint inference."""

import random
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from .data import fit_scale
from .models import (
    ModelSpecification,
    academic_har_model_specification,
    build_variant_model_specification,
    create_default_model_factory,
)
from .xai.runtime import resolve_device


def specification(cfg, p, n_channels):
    arch = p["architecture"]
    kwargs = dict(
        input_channel_count=n_channels,
        output_class_count=len(cfg.data.classes),
        sequence_length_samples=p["window"],
        dropout_probability=p["dropout"],
    )
    if arch in cfg.variants:
        spec = build_variant_model_specification(cfg.variants[arch], **kwargs)
        if spec.architecture_name != arch:
            raise ValueError(f"Variant mismatch for {arch}")
        return spec
    return academic_har_model_specification(arch, **kwargs)


def scores(y, pred, n):
    cm = np.bincount(y * n + pred, minlength=n * n).reshape(n, n)
    return dict(
        accuracy=float(np.trace(cm) / len(y)),
        macro_f1=float(np.mean(2 * np.diag(cm) / np.maximum(1, cm.sum(0) + cm.sum(1)))),
    )


@torch.inference_mode()
def probabilities(model, x, device, batch):
    model.eval()
    prob = torch.cat([model(b.to(device)).softmax(1).cpu() for b in x.split(batch)])
    if not torch.isfinite(prob).all():
        raise ValueError("Non-finite model probabilities")
    return prob.numpy()


def fit(cfg, p, train, folder, seed, epochs, validation=None, spec=None):
    """Stop only on validation macro-F1. With no validation run exactly epochs."""
    folder.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device = resolve_device(cfg.device)
    spec = spec or specification(cfg, p, len(train.channels))
    model = create_default_model_factory().create(spec).to(device)
    n = len(cfg.data.classes)
    counts = np.bincount(train.y, minlength=n)
    if not counts.all():
        raise ValueError(f"Training fold missing a class. Counts in class order: {counts.tolist()}")
    weights = None
    if p["balance"] == "weighted":
        weights = torch.tensor(len(train.y) / (n * counts), device=device, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weights, reduction="none")
    shift, scale = fit_scale(train.x, p["normalization"])
    x = torch.from_numpy((train.x - shift) / scale)
    y = torch.from_numpy(train.y)
    if validation is not None:
        vx = torch.from_numpy((validation.x - shift) / scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    scheduler = (
        torch.optim.lr_scheduler.StepLR(optimizer, cfg.scheduler_step, gamma=cfg.scheduler_gamma)
        if cfg.scheduler_step
        else None
    )
    history = []
    best = -1
    best_epoch = 0
    batch = p["batch"]
    rng = torch.Generator().manual_seed(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(x), generator=rng)
        predictions = np.empty_like(train.y)
        total = denominator = 0.0
        batches = list(order.split(batch))
        if len(batches) > 1 and len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            labels = y[indices].to(device)
            logits = model(x[indices].to(device))
            losses = loss_fn(logits, labels)
            weight = float(weights[labels].sum()) if weights is not None else len(indices)
            loss = losses.sum() / weight
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            predictions[indices.numpy()] = logits.detach().argmax(1).cpu().numpy()
            total += float(losses.detach().sum())
            denominator += weight
        row = dict(
            epoch=epoch,
            lr=optimizer.param_groups[0]["lr"],
            train_loss=total / denominator,
            **{"train_" + k: v for k, v in scores(train.y, predictions, n).items()},
        )
        if scheduler:
            scheduler.step()
        if validation is not None:
            prob = probabilities(model, vx, device, batch)
            metrics = scores(validation.y, prob.argmax(1), n)
            row.update({"val_" + k: v for k, v in metrics.items()})
            row["val_loss"] = float(
                -np.log(prob[np.arange(len(prob)), validation.y].clip(1e-12)).mean()
            )
            if metrics["macro_f1"] > best:
                best = metrics["macro_f1"]
                best_epoch = epoch
                state = deepcopy(model.state_dict())
        history.append(row)
        print(
            f"  {epoch:>3}/{epochs} loss={row['train_loss']:.4f} F1={row['train_macro_f1']:.3f}"
            + (f" validation F1={row['val_macro_f1']:.3f}" if validation is not None else ""),
            flush=True,
        )
        if validation is not None and epoch - best_epoch >= cfg.patience:
            break
    if validation is not None:
        model.load_state_dict(state)
    else:
        best_epoch = epochs
    pd.DataFrame(history).to_csv(folder / "epochs.csv", index=False)
    checkpoint = dict(
        spec=spec.model_dump(mode="json"),
        state=model.cpu().state_dict(),
        shift=torch.from_numpy(shift),
        scale=torch.from_numpy(scale),
        channels=train.channels,
        classes=cfg.data.classes,
        params=p,
        seed=seed,
        epoch=best_epoch,
        counts=counts.tolist(),
        hz=cfg.data.hz,
    )
    torch.save(checkpoint, folder / "checkpoint.pt")
    return history[best_epoch - 1]


def restore(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    spec = ModelSpecification.model_validate(checkpoint["spec"])
    model = create_default_model_factory().create(spec)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint


def infer(path, items):
    model, ck = restore(path)
    if items.channels != ck["channels"] or items.x.shape[1] != ck["params"]["window"]:
        raise ValueError("Checkpoint input schema mismatch")
    x = (torch.from_numpy(items.x) - ck["shift"]) / ck["scale"]
    return probabilities(model, x, "cpu", ck["params"]["batch"])
