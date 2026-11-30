import argparse
from pathlib import Path

from tflr.data import OPENML, download, names
from tflr.evaluate import evaluate
from tflr.experiments import METHODS, run


def main() -> None:
    p = argparse.ArgumentParser(prog="tflr")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("data")
    d.add_argument("--datasets", default="all")
    d.add_argument("--data", type=Path, default=Path("data/datasets"))

    r = sub.add_parser("run")
    r.add_argument("--rep", type=int, default=0)
    r.add_argument("--datasets", default="all")
    r.add_argument("--methods", required=True)
    r.add_argument("--data", type=Path, default=Path("data/datasets"))
    r.add_argument("--results", type=Path, default=Path("results"))

    e = sub.add_parser("evaluate")
    e.add_argument("--data", type=Path, default=Path("data/datasets"))
    e.add_argument("--results", type=Path, default=Path("results"))
    e.add_argument("--published", type=Path, default=Path("data/published"))
    e.add_argument("--calibration-reps", default=None)

    a = p.parse_args()
    if a.command == "data":
        datasets = names(a.datasets)
        unknown = [n for n in datasets if n not in OPENML]
        if unknown:
            raise SystemExit(f"unknown datasets: {', '.join(unknown)}")
        download(a.data, datasets)
    elif a.command == "run":
        methods = a.methods.split(",")
        unknown = [m for m in methods if m not in METHODS]
        if unknown:
            raise SystemExit(f"unknown methods: {', '.join(unknown)}")
        run(a.data, a.results, names(a.datasets), methods, a.rep)
    else:
        reps = None if a.calibration_reps is None else [int(x) for x in a.calibration_reps.split(",")]
        evaluate(a.data, a.results, a.published, reps)
