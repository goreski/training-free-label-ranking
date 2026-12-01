from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from tflr.data import DATASETS, INCOMPLETE, LARGE, SEMI_SYNTHETIC, load
from tflr.metrics import kendall_tau, pairwise_brier, sub2_ece
from tflr.models import LGBM_GRID
from tflr.ranking import folds

SCENARIO = {"m0": "complete", "m30": "missing30", "m60": "missing60", "f10": "rows10", "f25": "rows25",
            "f50": "rows50"}
FAMILIES = {
    ("zhou_random_2018", "CC"): ["cc"],
    ("zhou_random_2018", "LL"): ["ll"],
    ("zhou_random_2018", "RPC"): ["rpc"],
    ("zhou_random_2018", "IB-Mallows"): ["ib-mal"],
    ("zhou_random_2018", "IB-PL"): ["ib-pl"],
    ("zhou_random_2018", "LRT"): ["lrt"],
    ("zhou_random_2018", "LR-RF"): ["lr-rf"],
    ("zhou_random_2018", "bagged LRT"): ["lrt+bag", "w-lrt+bag", "f-lrt+bag"],
    ("dery_boostlr_2020", "BoostLR"): ["boostlr"],
    ("rodrigo_oblique_2024", "LROTree"): ["lrotree-grid", "lrotree-pno", "lrotree-p2c"],
    ("rodrigo_ensembles_2024", "DLRT ensembles"): [f"{v}-{m}" for v in ("tree", "tree-pruned", "bagging", "forest")
                                                   for m in ("lrt", "dlrt-k", "dlrt-tauk")],
    ("rodrigo_mixture_2021", "GMSNB-LR"): ["gmsnb-lr-f", "gmsnb-lr-t"],
}
TESTS = {
    "complete, 16 semi-synthetic": ("complete", SEMI_SYNTHETIC, None),
    "complete, 21 datasets": ("complete", DATASETS, ["BoostLR", "LROTree", "DLRT ensembles", "GMSNB-LR"]),
    "missing 30%, 12 datasets": ("missing30", INCOMPLETE, None),
    "missing 60%, 12 datasets": ("missing60", INCOMPLETE, None),
}


def split_method(method: str) -> tuple[str, str]:
    for key, scenario in SCENARIO.items():
        if method.endswith(f"-{key}"):
            return method[: -len(key) - 1], scenario
    return method, "complete"


def outputs(results: Path, reps: list[int] | None = None) -> dict:
    found = defaultdict(list)
    for folder in sorted(results.glob("rep*"), key=lambda p: p.name):
        if not folder.is_dir() or not folder.name[3:].isdigit():
            continue
        rep = int(folder.name[3:])
        if reps is not None and rep not in reps:
            continue
        for path in sorted(folder.glob("*.npz")):
            if path.name.endswith(".tmp.npz"):
                continue
            name, method = path.stem.split("-", 1)
            found[(name, method)].append((rep, path))
    return {k: sorted(v) for k, v in found.items()}


def scores(data: Path, results: Path) -> pd.DataFrame:
    rows = []
    for (name, method), runs in sorted(outputs(results).items()):
        X, Y = load(data, name)
        per_fold, seconds = [], []
        for rep, path in runs:
            z = np.load(path)
            tau = kendall_tau(Y, z["positions"])
            per_fold += [float(tau[test].mean()) for _, test in folds(len(Y), rep)]
            seconds.append(float(z["seconds"]))
        base, scenario = split_method(method)
        rows.append({"dataset": name, "method": method, "base": base, "scenario": scenario,
                     "tau": float(np.mean(per_fold)), "tau_fold_sd": float(np.std(per_fold)), "reps": len(runs),
                     "seconds_per_rep": float(np.mean(seconds))})
    return pd.DataFrame(rows)


def main_methods(table: pd.DataFrame) -> pd.DataFrame:
    jobs = [(d, "complete", "tabpfn", "lw-tabpfn" if d in LARGE else "rpc-tabpfn") for d in DATASETS]
    jobs += [(d, "complete", "rpc-lgbm", "rpc-lgbm") for d in DATASETS]
    for key in ("m30", "m60"):
        jobs += [(d, SCENARIO[key], "tabpfn", f"rpc-tabpfn-{key}") for d in INCOMPLETE]
        jobs += [(d, SCENARIO[key], "rpc-lgbm", f"rpc-lgbm-small-{key}") for d in INCOMPLETE]
    t = table.set_index(["dataset", "method"])
    rows = []
    for name, scenario, label, method in jobs:
        if (name, method) in t.index:
            r = t.loc[(name, method)]
            rows.append({"dataset": name, "scenario": scenario, "method": label, "source": method,
                         "tau": r.tau, "tau_fold_sd": r.tau_fold_sd, "reps": int(r.reps)})
    return pd.DataFrame(rows)


def robustness(data: Path, results: Path) -> pd.DataFrame:
    jobs = [(d, "complete", {"tabpfn": "lw-tabpfn" if d in LARGE else "rpc-tabpfn",
                             "tabicl": "lw-tabicl" if d in LARGE else "rpc-tabicl",
                             "lgbm": "rpc-lgbm", "lgbm_tuned": "rpc-lgbm-tuned"}) for d in DATASETS]
    for key in ("m30", "m60"):
        jobs += [(d, SCENARIO[key], {"tabpfn": f"rpc-tabpfn-{key}", "tabicl": f"rpc-tabicl-{key}",
                                     "lgbm": f"rpc-lgbm-small-{key}", "lgbm_tuned": f"rpc-lgbm-tuned-{key}"})
                 for d in INCOMPLETE]
    rows = []
    for name, scenario, methods in jobs:
        X, Y = load(data, name)
        row = {"dataset": name, "scenario": scenario}
        for column, method in methods.items():
            path = results / "rep0" / f"{name}-{method}.npz"
            if path.exists():
                tau = kendall_tau(Y, np.load(path)["positions"])
                row[column] = float(np.mean([tau[test].mean() for _, test in folds(len(Y))]))
            else:
                row[column] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def tuned_settings(results: Path) -> pd.DataFrame:
    chosen = [np.load(path)["config"] for path in sorted((results / "rep0").glob("*-rpc-lgbm-tuned*.npz"))]
    counts = np.bincount(np.concatenate(chosen).astype(int) if chosen else np.zeros(0, int), minlength=len(LGBM_GRID))
    return pd.DataFrame([{**params, "chosen": int(c)} for params, c in zip(LGBM_GRID, counts)])


def calibration(data: Path, results: Path, reps: list[int] | None = None) -> pd.DataFrame:
    rows = []
    for (name, method), runs in sorted(outputs(results, reps).items()):
        X, Y = load(data, name)
        per_fold = {"ece": [], "ece_jeff": [], "brier": []}
        for rep, path in runs:
            z = np.load(path)
            if "pairwise" not in z.files:
                break
            Pij = z["pairwise"]
            for _, test in folds(len(Y), rep):
                per_fold["ece"].append(sub2_ece(Y[test], Pij[test]))
                per_fold["ece_jeff"].append(sub2_ece(Y[test], Pij[test], "jeff"))
                per_fold["brier"].append(pairwise_brier(Y[test], Pij[test]))
        if not per_fold["ece"]:
            continue
        base, scenario = split_method(method)
        rows.append({"dataset": name, "method": method, "scenario": scenario,
                     **{m: float(np.mean(v)) for m, v in per_fold.items()},
                     "ece_fold_sd": float(np.std(per_fold["ece"])), "reps": len(runs)})
    return pd.DataFrame(rows)


def published(folder: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(folder.glob("*.csv")):
        f = pd.read_csv(path, dtype={"score": str})
        f["paper"] = path.stem
        frames.append(f[f.metric == "kendall_tau"])
    p = pd.concat(frames)
    p["decimals"] = p.score.str.split(".").str[1].str.len()
    p["score"] = p.score.astype(float)
    return p


def bars(folder: Path) -> pd.DataFrame:
    p = published(folder)
    rows = []
    for (dataset, scenario), g in p.groupby(["dataset", "scenario"]):
        best = g.score.max()
        top = g[g.score == best]
        rows.append({"dataset": dataset, "scenario": scenario, "bar": best, "decimals": int(top.decimals.max()),
                     "by": "; ".join(sorted(set(top.method + " (" + top.paper + ")")))})
    return pd.DataFrame(rows)


def bar_check(main: pd.DataFrame, folder: Path) -> pd.DataFrame:
    t = main[main.method == "tabpfn"].merge(bars(folder), on=["dataset", "scenario"], how="left")
    t["at_or_above"] = [round(tau, int(d)) >= b for tau, d, b in zip(t.tau, t.decimals, t.bar)]
    t["margin"] = t.tau - t.bar
    return t


def _published_matrix(folder: Path, scenario: str, datasets: list[str], only: list[str] | None) -> dict:
    p = published(folder)
    p = p[(p.scenario == scenario) & p.dataset.isin(datasets)]
    columns = {}
    for (paper, family), variants in FAMILIES.items():
        if only is not None and family not in only:
            continue
        g = p[(p.paper == paper) & p.method.isin(variants)].pivot_table(index="dataset", columns="method",
                                                                         values="score")
        g = g.reindex(datasets)
        full = [v for v in g.columns if g[v].notna().all()]
        if not full:
            continue
        best = max(full, key=lambda v: g[v].mean())
        columns[f"{family} ({best})"] = g[best]
    return columns


def rank_tests(main: pd.DataFrame, folder: Path, alpha: float = 0.05) -> pd.DataFrame:
    rows = []
    for test, (scenario, datasets, only) in TESTS.items():
        cols = {}
        for method, label in (("tabpfn", "TabPFN"), ("rpc-lgbm", "RPC-LightGBM")):
            s = main[(main.scenario == scenario) & (main.method == method)].set_index("dataset").tau.reindex(datasets)
            cols[label] = s
        cols.update(_published_matrix(folder, scenario, datasets, only))
        M = pd.DataFrame(cols)
        if M.isna().any().any():
            rows.append({"test": test, "method": "incomplete matrix", "missing": int(M.isna().sum().sum())})
            continue
        N, k = M.shape
        ranks = M.apply(lambda r: pd.Series(stats.rankdata(-r.values), index=M.columns), axis=1)
        R = ranks.mean()
        chi2 = 12 * N / (k * (k + 1)) * (np.sum(R ** 2) - k * (k + 1) ** 2 / 4)
        F = (N - 1) * chi2 / (N * (k - 1) - chi2)
        p_f = float(stats.f.sf(F, k - 1, (k - 1) * (N - 1)))
        se = np.sqrt(k * (k + 1) / (6 * N))
        z = (R - R["TabPFN"]) / se
        p = pd.Series(2 * stats.norm.sf(np.abs(z)), index=R.index).drop("TabPFN")
        order = p.sort_values().index
        reject, still = {}, True
        for i, m in enumerate(order):
            still = still and p[m] <= alpha / (len(order) - i)
            reject[m] = still
        for m in R.sort_values().index:
            rows.append({"test": test, "method": m, "avg_rank": float(R[m]), "mean_tau": float(M[m].mean()),
                         "z_vs_tabpfn": float(z[m]), "p": float(p.get(m, np.nan)), "holm_reject": reject.get(m),
                         "N": N, "k": k, "friedman_chi2": float(chi2), "iman_davenport_F": float(F),
                         "p_friedman": p_f})
    return pd.DataFrame(rows)


def evaluate(data: Path, results: Path, folder: Path, calibration_reps: list[int] | None = None) -> None:
    table = scores(data, results)
    table.to_csv(results / "scores.csv", index=False)
    main = main_methods(table)
    main.to_csv(results / "main.csv", index=False)
    bar_check(main, folder).to_csv(results / "bar.csv", index=False)
    rank_tests(main, folder).to_csv(results / "ranks.csv", index=False)
    calibration(data, results, calibration_reps).to_csv(results / "calibration.csv", index=False)
    robustness(data, results).to_csv(results / "robustness.csv", index=False)
    tuned_settings(results).to_csv(results / "tuned.csv", index=False)
