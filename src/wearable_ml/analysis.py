"""Descriptive statistics and paired feature contrasts on development subjects."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.signal import periodogram

from .data import read, windows
from .reports import paired, save
from .splits import partition
from .statistics.corrections import benjamini_hochberg


def features(items, hz):
    """Time and frequency features for each window and channel."""
    chunks = []
    for lo in range(0, len(items.y), 512):
        x = items.x[lo : lo + 512].astype("float64")
        freq, psd = periodogram(x, fs=hz, axis=1, window="hann", scaling="spectrum")
        power = psd[:, 1:]
        total = power.sum(1)
        distribution = power / np.maximum(total[:, None, :], 1e-20)
        values = {
            "mean": x.mean(1),
            "std": x.std(1),
            "rms": np.sqrt((x * x).mean(1)),
            "range": np.ptp(x, axis=1),
            "mean_absolute_change": np.abs(np.diff(x, axis=1)).mean(1),
            "dominant_hz": np.where(total > 1e-20, freq[1:][power.argmax(1)], 0),
            "spectral_entropy": -(distribution * np.log2(distribution.clip(1e-20))).sum(1),
        }
        chunks.append(
            pd.DataFrame(
                {
                    channel + "__" + key: arr[:, j]
                    for key, arr in values.items()
                    for j, channel in enumerate(items.channels)
                }
            )
        )
    return pd.concat(chunks, ignore_index=True)


def plots(dev, items, cfg, out):
    fig = Figure(figsize=(11, 4.8), layout="constrained", facecolor="#f5f8fc")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.65, 1])
    axes = [fig.add_subplot(grid[i, 0]) for i in range(2)]
    first = dev.iloc[0]
    group = dev[(dev.subject == first.subject) & (dev.trial == first.trial)].iloc[
        : int(cfg.data.hz * 12) + 1
    ]
    t = (group["sample"] - group["sample"].iloc[0]) / cfg.data.hz
    groups = list(cfg.data.sensors.items())[:2]
    for ax, (name, columns) in zip(axes, groups):
        for j, c in enumerate(columns[:3]):
            ax.plot(
                t,
                group[c].where(group["sample"].diff().fillna(1) == 1),
                color=["#006f7e", "#5660c3", "#d07031"][j],
                lw=1,
                label=c,
            )
        ax.set_title(name.replace("_", " ").title(), loc="left", weight="bold", color="#19334f")
        ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1), fontsize=8, frameon=False)
        ax.set_xlim(0, max(float(t.max()), 1 / cfg.data.hz))
    if len(groups) == 1:
        axes[1].set_visible(False)
    axes[len(groups) - 1].set_xlabel("Time (s)")
    hist = fig.add_subplot(grid[:, 1])
    counts = np.bincount(items.y, minlength=len(cfg.data.classes))
    positions = np.arange(len(counts))
    hist.bar_label(hist.barh(positions, counts, color="#087c84", height=0.56), padding=4)
    hist.set_xlim(0, max(counts) * 1.18)
    hist.set_yticks(positions, cfg.data.classes)
    hist.set_title("Development windows", loc="left", weight="bold", color="#19334f")
    hist.set_xlabel("Count")
    for ax in [*axes, hist]:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.14)
    fig.savefig(out / "signals.png", dpi=145)


def analyze(cfg, out):
    out = Path(out)
    frame = read(cfg.data)
    parts = partition(frame, cfg)
    dev = frame.loc[frame.subject.isin(parts["development"])]
    params = next(cfg.grid.candidates())
    items = windows(dev, cfg, params).select(parts["development"])
    out.mkdir(exist_ok=False, parents=True)
    save(
        out / "scope.json",
        dict(params=params, development=parts["development"], skipped_segments=items.skipped),
    )
    dev[cfg.data.axes].describe().T.to_csv(out / "samples.csv")
    quality = dev.groupby(["subject", "site", "trial"])["sample"].agg(["min", "max", "size"])
    quality["missing_within_span"] = quality["max"] - quality["min"] + 1 - quality["size"]
    quality.to_csv(out / "coverage.csv")
    dev.groupby(["subject", "label"]).size().unstack(fill_value=0).to_csv(out / "class_counts.csv")
    values = features(items, cfg.data.hz)
    table = items.rows.assign(label=np.asarray(cfg.data.classes)[items.y])
    pd.concat([table, values], axis=1).to_csv(out / "features.csv", index=False)
    medians = values.groupby([table.subject, table.label]).median()
    medians.to_csv(out / "participant_medians.csv")
    contrasts = []
    for col in medians.columns:
        wide = medians[col].unstack()
        for a, b in combinations(wide.columns, 2):
            pair = wide[[a, b]].dropna()
            if len(pair) >= 2:
                contrasts.append(dict(feature=col, first=a, second=b, **paired(pair[a], pair[b])))
    if contrasts:
        tests = pd.DataFrame(contrasts)
        tests["q_bh"] = benjamini_hochberg(tests.p)
        tests.to_csv(out / "exploratory_contrasts.csv", index=False)
    plots(dev, items, cfg, out)
    return table, values
