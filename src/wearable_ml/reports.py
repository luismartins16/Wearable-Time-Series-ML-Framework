"""Model-independent reports. Participants are the resampling unit."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import friedmanchisquare, rankdata, wilcoxon

from .evaluation.metrics import compute_classification_metrics
from .statistics.corrections import holm
from .statistics.effect_sizes import kendalls_w, matched_pairs_rank_biserial
from .training import scores


def save(path, data):
    path.write_text(
        json.dumps(data, indent=2, default=lambda obj: obj.tolist(), allow_nan=False) + "\n",
        encoding="utf-8",
    )


def signed_rank_p(delta):
    """Two-sided signed-rank test. Enumerate small samples, retaining ties."""
    nz = delta[delta != 0]
    if len(nz) == 0:
        return 1.0
    if len(nz) > 30:
        return float(wilcoxon(nz, method="approx").pvalue)
    ranks = (2 * rankdata(np.abs(nz))).astype(int)
    # Exact null distribution of the positive rank sum under sign flips.
    counts = np.ones(1, dtype=np.int64)
    for rank in ranks:
        counts = np.pad(counts, (0, rank)) + np.pad(counts, (rank, 0))
    observed = ranks[nz > 0].sum()
    distance = abs(2 * observed - ranks.sum())
    tails = np.abs(2 * np.arange(len(counts)) - ranks.sum()) >= distance
    return float(counts[tails].sum() / counts.sum())


def paired(a, b):
    delta = np.round(np.asarray(a) - np.asarray(b), 12)
    return dict(
        n=len(delta),
        median_delta=float(np.median(delta)),
        rank_biserial=matched_pairs_rank_biserial(delta),
        p=signed_rank_p(delta),
    )


def comparison(out, subjects):
    if len(subjects) < 2:
        return
    table = pd.DataFrame(subjects)
    if table.isna().any().any():
        raise ValueError("Unmatched evaluation subjects")
    table.to_csv(out / "paired_subject_macro_f1.csv")
    if len(table) < 2:
        return
    records = [
        dict(first=a, second=b, **paired(table[a], table[b])) for a, b in combinations(table, 2)
    ]
    frame = pd.DataFrame(records)
    frame["p_holm"] = holm(frame.p)
    frame.to_csv(out / "paired_exploratory.csv", index=False)
    if len(subjects) >= 3 and table.nunique(axis=1).max() > 1:
        stat, p = friedmanchisquare(*table.to_numpy().T)
        save(
            out / "friedman.json",
            dict(statistic=stat, p=p, kendalls_w=kendalls_w(stat, *table.shape)),
        )


def confusion(matrix, names, path):
    width = max(5, len(names) * 0.6)
    fig = Figure(figsize=(width + 1, width), layout="constrained")
    ax = fig.subplots()
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ticks = np.arange(len(names))
    ax.set_xticks(ticks, names, rotation=35, ha="right")
    ax.set_yticks(ticks, names)
    ax.set(title="Recall by class", xlabel="Predicted", ylabel="Reference")
    fig.colorbar(im, ax=ax, shrink=0.75)
    if len(names) <= 14:
        for i, j in np.ndindex(matrix.shape):
            ax.text(
                j,
                i,
                f"{matrix[i, j]:.0%}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > 0.55 else "#142850",
            )
    fig.savefig(path, dpi=130)


def evaluate(out, cfg, items, prob, mode):
    names = cfg.data.classes
    pred = prob.argmax(1)
    result = compute_classification_metrics(
        true_labels=items.y, predicted_labels=pred, probabilities=prob, class_names=names
    )
    table = items.rows.copy()
    table["reference"] = np.asarray(names)[items.y]
    table["prediction"] = np.asarray(names)[pred]
    table["error"] = pred != items.y
    table["boundary"] = table.purity < 1
    for i, name in enumerate(names):
        table["prob_" + name] = prob[:, i]
    table.to_csv(out / "predictions.csv", index=False)
    table.loc[table.error].to_csv(out / "errors.csv", index=False)
    table.groupby("boundary").error.agg(["size", "sum", "mean"]).to_csv(out / "boundary_errors.csv")
    rows = []
    for subject, sub in table.groupby("subject"):
        idx = sub.index.to_numpy()
        rows.append(
            dict(
                subject=subject,
                site=sub.site.iloc[0],
                windows=len(sub),
                **scores(items.y[idx], pred[idx], len(names)),
            )
        )
    subjects = pd.DataFrame(rows).set_index("subject")
    subjects.to_csv(out / "subjects.csv")
    subjects.groupby("site")[["accuracy", "macro_f1"]].mean().to_csv(out / "site_means.csv")
    values = subjects.macro_f1.to_numpy()
    result["scope"] = mode
    result["classes"] = names
    result["mean_subject_macro_f1"] = float(values.mean())
    if len(values) > 1:
        rng = np.random.default_rng(cfg.seed)
        means = [rng.choice(values, len(values)).mean() for _ in range(cfg.bootstrap)]
        result["subject_bootstrap_95"] = np.quantile(means, [0.025, 0.975])
    result["skipped_segments"] = items.skipped
    save(out / "metrics.json", result)
    confusion(result["confusion_true_normalized"], names, out / "confusion.png")
    return subjects.macro_f1, dict(
        scope=mode,
        windows=len(pred),
        subjects=len(values),
        mean_subject_macro_f1=values.mean(),
        **scores(items.y, pred, len(names)),
    )


def summary(folder, records, winner):
    df = pd.DataFrame(records)
    df.to_csv(folder / "summary.csv", index=False)
    lines = [
        "# Classification report",
        "",
        (
            "Exploratory sensor comparison · all sensors as reference"
            if winner == "all_sensors"
            else f"Selected on development folds · **{winner}**"
        ),
        "",
        "Scope | Model | Windows | Accuracy | Macro-F1 | Mean participant macro-F1",
        "---|---|---:|---:|---:|---:",
    ]
    for r in records:
        lines.append(
            f"{r['scope']} | [{r['name']}](models/{r['name']}/metrics.json) | {r['windows']} | "
            f"{r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['mean_subject_macro_f1']:.3f}"
        )
    lines += [
        "",
        "Selection CV uses the same folds as tuning. Only a reserved test set gives a separate evaluation.",
        "Paired comparisons and sensor ablations are exploratory. Each model uses its own window grid.",
        "Synthetic inputs demonstrate execution only. Keep run folders private.",
    ]
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
