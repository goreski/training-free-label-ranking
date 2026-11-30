import argparse
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold
from sklr.metrics import kendall_tau_score
from sklr.neighbors import KNeighborsLabelRanker
from sklr.tree import DecisionTreeLabelRanker

DATASETS = ["iris", "wine", "glass", "vehicle", "authorship", "housing", "stock", "vowel", "cold", "diau", "bodyfat",
            "segment", "wisconsin", "cpu", "spo", "heat", "dtt", "calhousing", "elevators", "fried", "pendigits"]
GRID = {"n_neighbors": [5, 10, 15, 20]}
INNER = KFold(n_splits=5, shuffle=True, random_state=0)


def remove_labels(Y, random_state, probability):
    Y = Y.astype(float)
    Y[random_state.rand(*Y.shape) < probability] = np.nan
    return rankdata(Y, axis=1, method="dense", nan_policy="omit")


def observed_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ranked = ~np.isnan(y_true)
    masks, groups = np.unique(ranked, axis=0, return_inverse=True)
    total, n_scored = 0.0, 0
    for group, mask in enumerate(masks):
        if mask.sum() < 2:
            continue
        rows = groups == group
        true = y_true[np.ix_(rows, mask)]
        pred = rankdata(y_pred[np.ix_(rows, mask)], method="dense", axis=1)
        total += kendall_tau_score(true, pred) * rows.sum()
        n_scored += rows.sum()
    return total / n_scored if n_scored else 0.0


def iblr_m(K, scoring=None):
    return GridSearchCV(KNeighborsLabelRanker(model="mallows", weights="dudani"), GRID, cv=INNER, scoring=scoring)


def ib_pl(K, scoring=None):
    return GridSearchCV(KNeighborsLabelRanker(model="plackett_luce", weights="uniform"), GRID, cv=INNER,
                        scoring=scoring)


def lrt(K, scoring=None):
    return DecisionTreeLabelRanker(random_state=0, min_samples_split=2 * K)


METHODS = {"iblr-m": iblr_m, "ib-pl": ib_pl, "lrt": lrt}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--methods", default=",".join(METHODS))
    p.add_argument("--missing", type=float, default=0.0)
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--data", type=Path, default=Path("data/datasets"))
    p.add_argument("--results", type=Path, default=Path("results"))
    a = p.parse_args()
    suffix = f"-m{round(100 * a.missing)}" if a.missing else ""
    scoring = make_scorer(observed_score) if a.missing else None
    saved = a.results / f"rep{a.rep}"
    saved.mkdir(parents=True, exist_ok=True)
    for name in a.datasets.split(","):
        z = np.load(a.data / f"{name}.npz")
        X, Y = z["X"], z["Y"].astype(int)
        for method in a.methods.split(","):
            path = saved / f"{name}-{method}{suffix}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            pos = np.zeros_like(Y)
            for fold, (train, test) in enumerate(KFold(n_splits=10, shuffle=True, random_state=a.rep).split(X)):
                rs = np.random.RandomState(10 * a.rep + fold)
                Ytr = remove_labels(Y[train], rs, a.missing) if a.missing else Y[train]
                pos[test] = METHODS[method](Y.shape[1], scoring).fit(X[train], Ytr).predict(X[test])
            seconds = time.perf_counter() - start
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, positions=pos, seconds=seconds)
            tmp.replace(path)
            print(f"rep {a.rep} {name} {method}{suffix}: {seconds:.0f} s", flush=True)


if __name__ == "__main__":
    main()
