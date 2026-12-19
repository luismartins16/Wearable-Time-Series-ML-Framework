"""Command-line entry point. Every run writes to a new directory."""

import argparse
import json
from pathlib import Path

from .config import load
from .synthetic import generate


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="wearable-ml", description="Wearable time-series classification"
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in {
        "generate": "Write an artificial six-axis CSV",
        "convert": "Convert validated samples to a flat NPZ",
        "plan": "Show subject counts and the candidate grid without training",
        "eda": "Analyze development signals and paired feature contrasts",
        "run": "Tune, refit and evaluate each architecture",
        "ablate": "Retrain the chosen configuration for each sensor subset",
        "explain": "Explain saved predictions with frozen weights",
        "predict": "Evaluate a refit on new labelled subjects",
        "benchmark": "Profile frozen refits with synthetic tensors",
        "demo": "Run the synthetic example from a source checkout",
    }.items():
        sub = commands.add_parser(name, help=description)
        if name in ("convert", "plan", "eda", "run"):
            sub.add_argument("config", type=Path)
        if name in ("ablate", "explain", "predict"):
            sub.add_argument("run", type=Path)
            sub.add_argument("--model", help="Defaults to the validation winner")
        if name == "benchmark":
            sub.add_argument("run", type=Path)
            sub.add_argument("--repeats", type=int, default=50)
            sub.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
            sub.add_argument("--threads", type=int, default=1)
        if name == "predict":
            sub.add_argument("source", type=Path)
        if name == "demo":
            sub.add_argument("--config", default=Path("configs/demo.yaml"), type=Path)
        if name == "explain":
            sub.add_argument("--steps", type=int, default=64)
            sub.add_argument("--limit", type=int, default=12)
            sub.add_argument(
                "--target", choices=["predicted", "reference", "contrast"], default="predicted"
            )
        if name != "plan":
            sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    action = args.action
    if hasattr(args, "out") and args.out.exists():
        parser.error(f"Choose a new output path. Already exists: {args.out}")
    if action == "generate":
        generate(args.out)
        return
    if action == "convert":
        from .data import export_npz, read

        source = load(args.config).data
        export_npz(read(source), source, args.out)
        return
    from .pipeline import ablate, plan, predict, run

    if action == "plan":
        print(json.dumps(plan(load(args.config)), indent=2))
        return
    out = args.out.resolve()
    if action == "run":
        run(load(args.config), out)
    elif action == "benchmark":
        from .benchmark import benchmark

        benchmark(args.run, out, args.repeats, args.device, args.threads)
    elif action == "predict":
        predict(args.run, args.source, out, args.model)
    elif action == "ablate":
        ablate(args.run, out, args.model)
    elif action == "explain":
        from .explain import explain

        explain(args.run, out, args.model, args.steps, args.limit, args.target)
    elif action == "eda":
        from .analysis import analyze

        analyze(load(args.config), out)
    elif action == "demo":
        from .analysis import analyze
        from .explain import explain

        cfg = load(args.config)
        cfg.data.path = out / "synthetic.csv"
        generate(cfg.data.path)
        analyze(cfg, out / "eda")
        run(cfg, out / "experiment")
        explain(out / "experiment", out / "explanations", steps=32, limit=3)
        print(out / "experiment" / "REPORT.md")
    print(f"Output: {out}")
