"""Input adapters share a lossless, non-pickle sample table."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

FIELDS = ["subject", "trial", "sample", "site", "split", "label"]
UCI_AXES = [
    f"{signal}_{axis}" for signal in ("body_acc", "body_gyro", "total_acc") for axis in "xyz"
]


def uci(root, axes):
    """Preserve each official, overlapping 128-row window as a separate unit."""
    if set(axes) - set(UCI_AXES):
        raise ValueError(f"UCI channels must come from {UCI_AXES}")
    frames = []
    for part in ("train", "test"):
        directory = root / part
        labels = np.loadtxt(directory / f"y_{part}.txt", dtype=int, ndmin=1)
        subjects = np.loadtxt(directory / f"subject_{part}.txt", dtype=int, ndmin=1)
        if subjects.shape != labels.shape or labels.ndim != 1:
            raise ValueError("Malformed UCI subject or label vector")
        sensor = {}
        for name in axes:
            matrix = np.loadtxt(directory / "Inertial Signals" / f"{name}_{part}.txt", ndmin=2)
            if matrix.shape != (len(labels), 128):
                raise ValueError(f"Invalid UCI window matrix for {name}")
            sensor[name] = matrix.ravel()
        frames.append(
            pd.DataFrame(
                dict(
                    **sensor,
                    subject=subjects.repeat(128).astype(str),
                    label=labels.repeat(128).astype(str),
                    trial=np.arange(len(labels)).repeat(128).astype(str),
                    sample=np.tile(np.arange(128), len(labels)),
                    split=part,
                    site="unknown",
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def _csv(source):
    paths = sorted(source.path.rglob("*.csv")) if source.path.is_dir() else [source.path]
    if not paths:
        raise ValueError("No CSV input found")
    frames = []
    for path in paths:
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        table = table.rename(columns={v: k for k, v in source.columns.items()})
        if table.columns.duplicated().any() or table.empty:
            raise ValueError("Duplicate column mapping or empty CSV")
        for key, default in (("site", "unknown"), ("split", "")):
            if key not in table and key not in source.columns:
                table[key] = default
        missing = set(FIELDS + source.axes) - set(table)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")
        frames.append(table[FIELDS + source.axes])
    return pd.concat(frames, ignore_index=True)


def read(source):
    if source.format == "uci_har":
        frame = uci(source.path, source.axes)
    elif source.format == "csv":
        frame = _csv(source)
    else:
        with np.load(source.path, allow_pickle=False) as data:
            if data["hz"].item() != source.hz or data["channels"].tolist() != source.axes:
                raise ValueError("Archive sample rate or channel order differs")
            frame = pd.DataFrame(data["X"], columns=source.axes)
            for k in FIELDS:
                frame[k] = data[k]
    for k in ["subject", "site", "trial", "split", "label"]:
        frame[k] = frame[k].astype(str).str.strip()
        if k != "split" and (frame[k] == "").any():
            raise ValueError(f"Blank {k}")
    if set(frame.split) not in [set([""]), {"train", "test"}]:
        raise ValueError("Split column must be absent or contain both train and test")
    if frame.groupby("subject")[["site", "split"]].nunique().gt(1).any().any():
        raise ValueError("Subject crosses sites or official partitions. Use globally unique IDs")
    samples = pd.to_numeric(frame["sample"]).to_numpy()
    if not np.isfinite(samples).all() or not (samples == np.floor(samples)).all():
        raise ValueError("Sample indices must be integers")
    frame["sample"] = samples.astype(np.int64)
    if frame.groupby(["subject", "trial"], sort=False)["sample"].diff().le(0).any():
        raise ValueError("Duplicate or unordered sample indices in a trial")
    # Retain gaps from invalid annotations. Segment creation never interpolates.
    before = set(frame.subject)
    if source.format != "npz":
        frame = frame.loc[~frame.label.isin(source.excluded_labels)].copy()
    if before != set(frame.subject):
        raise ValueError("An entire subject was excluded. Review the cohort before splitting")
    if frame.empty:
        raise ValueError("No valid data")
    if source.format != "npz":
        frame["label"] = frame.label.replace(source.label_map)
    if set(frame.label) - set(source.classes):
        raise ValueError("Unknown labels after mapping")
    for col in source.axes:
        frame[col] = pd.to_numeric(frame[col], errors="raise").astype("float64")
    if not np.isfinite(frame[source.axes].to_numpy()).all():
        raise ValueError("Non-finite sensor value")
    return frame[FIELDS + source.axes].reset_index(drop=True)


def export_npz(frame, source, output):
    """Canonical sample rows, mapped labels and original sample indices, before filtering."""
    output = Path(output)
    if output.suffix.lower() != ".npz":
        raise ValueError("Use an .npz destination")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as file:
        np.savez_compressed(
            file,
            X=frame[source.axes].to_numpy(dtype=np.float64),
            channels=np.array(source.axes),
            hz=source.hz,
            **{k: frame[k].to_numpy(dtype=np.int64 if k == "sample" else str) for k in FIELDS},
        )


@dataclass
class Windows:
    x: np.ndarray
    y: np.ndarray
    rows: pd.DataFrame
    channels: list[str]
    skipped: int

    def select(self, subjects):
        mask = self.rows.subject.isin(subjects).to_numpy()
        if set(self.rows.loc[mask, "subject"]) != set(subjects):
            raise ValueError("A requested subject has no usable windows")
        return Windows(
            self.x[mask],
            self.y[mask],
            self.rows.loc[mask].reset_index(drop=True),
            self.channels,
            self.skipped,
        )


def windows(frame, cfg, params, groups=None):
    """Never cross a subject, trial or sample gap. Filter segments before slicing."""
    source = cfg.data
    size, stride = params["window"], params["stride"]
    selected = list(source.sensors) if groups is None else list(groups)
    axes = [k for group in selected for k in source.sensors[group]]
    norms = [g for g in source.magnitudes if g in selected]
    channels = axes + [g + "_norm" for g in norms]
    sos = (
        butter(source.filter_order, source.lowpass_hz, fs=source.hz, output="sos")
        if source.lowpass_hz
        else None
    )
    samples = []
    labels = []
    records = []
    skipped = 0
    lookup = {name: i for i, name in enumerate(source.classes)}
    frame = frame.sort_values(["subject", "trial", "sample"], kind="stable")
    values = frame[axes].to_numpy(dtype=np.float64)
    target = frame.label.map(lookup).to_numpy(dtype=int)
    indices = frame["sample"].to_numpy()
    change = (
        frame.subject.ne(frame.subject.shift())
        | frame.trial.ne(frame.trial.shift())
        | frame["sample"].diff().ne(1)
    ).to_numpy()
    breaks = np.r_[np.flatnonzero(change), len(frame)]
    meta = frame[["subject", "site", "trial"]].to_numpy()
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        if hi - lo < size:
            skipped += 1
            continue
        block = values[lo:hi]
        if sos is not None:
            if len(block) <= 3 * (source.filter_order + 1):
                raise ValueError("Segment too short for the configured zero-phase filter")
            block = sosfiltfilt(sos, block, axis=0)
        if norms:
            derived = [
                np.linalg.norm(block[:, [axes.index(c) for c in source.sensors[g]]], axis=1)
                for g in norms
            ]
            block = np.column_stack([block, *derived])
        subject, site, trial = meta[lo]
        starts = np.arange(0, len(block) - size + 1, stride)
        label_windows = np.lib.stride_tricks.sliding_window_view(target[lo:hi], size)[::stride]
        counts = np.stack([(label_windows == i).sum(axis=1) for i in range(len(lookup))], axis=1)
        modes = (
            label_windows[:, size // 2] if cfg.label_policy == "center" else counts.argmax(axis=1)
        )
        purity = counts[np.arange(len(modes)), modes] / size
        keep = purity >= (1 if cfg.label_policy == "strict_pure" else cfg.min_purity)
        if not keep.any():
            skipped += 1
            continue
        x = np.lib.stride_tricks.sliding_window_view(block, size, axis=0)[::stride].transpose(
            0, 2, 1
        )
        samples.append(x[keep].astype(np.float32))
        labels.append(modes[keep])
        records.extend(
            (
                subject,
                site,
                trial,
                int(indices[lo] + start),
                int(indices[lo] + start + size),
                float(q),
            )
            for start, q in zip(starts[keep], purity[keep])
        )
    if not samples:
        raise ValueError("No eligible windows. Check lengths, purity and gaps")
    rows = pd.DataFrame(records, columns=["subject", "site", "trial", "start", "stop", "purity"])
    return Windows(
        np.concatenate(samples), np.concatenate(labels).astype(np.int64), rows, channels, skipped
    )


def fit_scale(x, method):
    if method == "standard":
        shift = x.mean((0, 1), dtype=np.float64)
        scale = x.std((0, 1), dtype=np.float64, ddof=1)
    elif method == "minmax":
        shift = x.min((0, 1))
        scale = x.max((0, 1)) - shift
    elif method == "none":
        shift = np.zeros(x.shape[-1])
        scale = np.ones_like(shift)
    else:
        raise ValueError("Unknown scale mode")
    return shift.astype("float32"), np.where(scale > 1e-8, scale, 1).astype("float32")
