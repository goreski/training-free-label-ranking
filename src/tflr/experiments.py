import time
from pathlib import Path

import numpy as np

from tflr import models
from tflr.data import load
from tflr.ranking import completer, labelwise, pooled_pairs, rpc, rpc_tuned

SCENARIOS = {"m30": 0.3, "m60": 0.6}
FRACTIONS = {"f10": 0.10, "f25": 0.25, "f50": 0.50}


def _methods() -> dict:
    m = {
        "rpc-tabpfn": lambda X, Y, rep, cache: rpc(X, Y, models.tabpfn_classifier, rep),
        "lw-tabpfn": lambda X, Y, rep, cache: (labelwise(X, Y, models.tabpfn_regressor, rep), None),
        "rpc-lgbm": lambda X, Y, rep, cache: rpc(X, Y, models.lgbm_classifier, rep),
        "lw-lgbm": lambda X, Y, rep, cache: (labelwise(X, Y, models.lgbm_regressor, rep), None),
        "rpc-dt": lambda X, Y, rep, cache: rpc(X, Y, models.tree_platt, rep, min_rarer=2),
        "rpc-tabicl": lambda X, Y, rep, cache: rpc(X, Y, models.tabicl_classifier, rep),
        "lw-tabicl": lambda X, Y, rep, cache: (labelwise(X, Y, models.tabicl_regressor, rep), None),
        "rpc-lgbm-tuned": lambda X, Y, rep, cache: rpc_tuned(X, Y, models.LGBM_GRID, models.lgbm_with, rep),
    }
    for key, p in SCENARIOS.items():
        m[f"rpc-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: rpc(X, Y, models.tabpfn_classifier, rep, missing=p)
        m[f"rpc-lgbm-{key}"] = lambda X, Y, rep, cache, p=p: rpc(X, Y, models.lgbm_classifier, rep, missing=p)
        m[f"rpc-tabicl-{key}"] = lambda X, Y, rep, cache, p=p: rpc(X, Y, models.tabicl_classifier, rep, missing=p)
        m[f"rpc-lgbm-tuned-{key}"] = lambda X, Y, rep, cache, p=p: rpc_tuned(
            X, Y, models.LGBM_GRID, models.lgbm_with, rep, missing=p)
    for key, p in {"m0": 0.0, **SCENARIOS}.items():
        m[f"rpc-lgbm-small-{key}"] = lambda X, Y, rep, cache, p=p: rpc(
            X, Y, models.lgbm_small_classifier, rep, missing=p)
        m[f"pair-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: pooled_pairs(
            X, Y, models.tabpfn_classifier, rep, missing=p)
        m[f"pair-lgbm-{key}"] = lambda X, Y, rep, cache, p=p: pooled_pairs(X, Y, models.lgbm_classifier, rep, missing=p)
        m[f"pair-lgbm-small-{key}"] = lambda X, Y, rep, cache, p=p: pooled_pairs(
            X, Y, models.lgbm_small_classifier, rep, missing=p)
    for key, p in SCENARIOS.items():
        m[f"ft-pair-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: pooled_pairs(
            X, Y, models.finetuned_tabpfn, rep, missing=p)
        m[f"ft0-pair-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: pooled_pairs(
            X, Y, lambda: models.finetuned_tabpfn(epochs=0), rep, missing=p)
        m[f"comp-rpc-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: rpc(
            X, Y, models.tabpfn_classifier, rep,
            ytrain=completer(X, Y, models.tabpfn_classifier, p, "tabpfn", rep, cache))
        m[f"comp-lw-tabpfn-{key}"] = lambda X, Y, rep, cache, p=p: (labelwise(
            X, Y, models.tabpfn_regressor, rep,
            ytrain=completer(X, Y, models.tabpfn_classifier, p, "tabpfn", rep, cache)), None)
        m[f"comp-rpc-lgbm-{key}"] = lambda X, Y, rep, cache, p=p: rpc(
            X, Y, models.lgbm_small_classifier, rep,
            ytrain=completer(X, Y, models.lgbm_small_classifier, p, "lgbm-small", rep, cache))
    for key, f in FRACTIONS.items():
        m[f"rpc-tabpfn-{key}"] = lambda X, Y, rep, cache, f=f: rpc(X, Y, models.tabpfn_classifier, rep, fraction=f)
        m[f"rpc-lgbm-{key}"] = lambda X, Y, rep, cache, f=f: rpc(X, Y, models.lgbm_classifier, rep, fraction=f)
        m[f"rpc-lgbm-small-{key}"] = lambda X, Y, rep, cache, f=f: rpc(
            X, Y, models.lgbm_small_classifier, rep, fraction=f)
    return m


METHODS = _methods()


def run(data: Path, results: Path, datasets: list[str], methods: list[str], rep: int) -> None:
    saved = results / f"rep{rep}"
    saved.mkdir(parents=True, exist_ok=True)
    for name in datasets:
        X, Y = load(data, name)
        for method in methods:
            path = saved / f"{name}-{method}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            result = METHODS[method](X, Y, rep, results / "cache")
            seconds = time.perf_counter() - start
            pos, Pij = result[:2]
            extra = {} if Pij is None else {"pairwise": Pij}
            if len(result) > 2:
                extra["config"] = result[2]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, positions=pos, seconds=seconds, **extra)
            tmp.replace(path)
            print(f"rep {rep} {name} {method}: {seconds:.0f} s", flush=True)
