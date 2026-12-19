"""Artificial motion-like signals, independent of any participant recording."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate(path, seed=17):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    frames = []
    for person in range(8):
        gain = rng.uniform(0.8, 1.2)
        bias = rng.normal(0, 0.035, 6)
        for trial in range(2):
            t = np.arange(360) / 40
            blocks = rng.permutation(["rest", "periodic", "burst"]).repeat(120)
            phase = 2 * np.pi * rng.uniform(1.3, 1.9) * t
            a = np.where(
                blocks == "rest",
                0.025,
                np.where(blocks == "burst", 1.3 * (np.sin(phase) ** 6), 0.55),
            )
            wave = np.stack(
                [
                    np.sin(phase),
                    np.cos(phase),
                    np.sin(2 * phase),
                    np.cos(2 * phase),
                    np.sin(phase + 0.3),
                    np.cos(phase - 0.4),
                ],
                axis=1,
            )
            signal = wave * a[:, None] * gain + bias + rng.normal(0, 0.04, wave.shape)
            signal[:, 2] += 1
            f = pd.DataFrame(signal, columns="ax ay az gx gy gz".split())
            frames.append(
                f.assign(
                    subject=f"sim_{person}",
                    site="lab_" + "abcd"[person // 2],
                    trial=f"take_{trial}",
                    sample=np.arange(len(t)),
                    label=blocks,
                )
            )
    pd.concat(frames, ignore_index=True).to_csv(path, index=False, mode="x", float_format="%.7f")
