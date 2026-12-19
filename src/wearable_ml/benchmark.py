"""Forward-pass timing on synthetic tensors using saved refit checkpoints."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .reports import save
from .training import restore
from .xai.runtime import resolve_device


@torch.inference_mode()
def benchmark(root, out, repeats=50, device="cpu", threads=1):
    if repeats < 2 or threads < 1:
        raise ValueError("Use at least two repetitions and one thread")
    root = Path(root)
    out = Path(out)
    torch.set_num_threads(threads)
    hardware = resolve_device(device)

    def sync():
        if hardware.type == "cuda":
            torch.cuda.synchronize(hardware)

    selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
    results = []
    for name in selection["models"]:
        path = root / "models" / name / "checkpoint.pt"
        model, ck = restore(path)
        model.to(hardware)
        for size in (1, ck["params"]["batch"]):
            x = torch.zeros(size, ck["params"]["window"], len(ck["channels"]), device=hardware)
            for _ in range(5):
                model(x)
            sync()
            if hardware.type == "cuda":
                torch.cuda.reset_peak_memory_stats(hardware)
            samples = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                model(x)
                sync()
                samples.append((time.perf_counter_ns() - start) / 1e6)
            results.append(
                dict(
                    model=name,
                    parameters=sum(p.numel() for p in model.parameters()),
                    checkpoint_bytes=path.stat().st_size,
                    batch=size,
                    p50_ms=np.median(samples),
                    p95_ms=np.percentile(samples, 95),
                    windows_per_s=1000 * size / np.mean(samples),
                    peak_cuda_bytes=torch.cuda.max_memory_allocated(hardware)
                    if hardware.type == "cuda"
                    else None,
                )
            )
    out.mkdir(exist_ok=False, parents=True)
    save(
        out / "benchmark.json",
        dict(
            device=str(hardware),
            threads=threads,
            repeats=repeats,
            gpu=torch.cuda.get_device_name(hardware) if hardware.type == "cuda" else None,
            scope="Forward only, synthetic tensors already on device, 5 warmups per shape",
        ),
    )
    pd.DataFrame(results).to_csv(out / "latency.csv", index=False)
