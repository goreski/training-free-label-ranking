import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import KFold


def folds(n: int, rep: int = 0):
    return list(KFold(n_splits=10, shuffle=True, random_state=rep).split(np.zeros(n)))


def removal_seed(fold: int, rep: int = 0) -> np.random.RandomState:
    return np.random.RandomState(10 * rep + fold)


def subsample(train: np.ndarray, fold: int, fraction: float, rep: int = 0) -> np.ndarray:
    keep = max(2, int(round(fraction * len(train))))
    order = np.random.RandomState(1000 + 10 * rep + fold).permutation(len(train))
    return np.sort(train[order[:keep]])


def positions(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, axis=1, kind="stable")
    pos = np.empty_like(order)
    rows = np.arange(len(scores))[:, None]
    pos[rows, order] = np.arange(1, scores.shape[1] + 1)
    return pos


def remove_labels(Y: np.ndarray, random_state: np.random.RandomState, probability: float) -> np.ndarray:
    Y = Y.astype(float)
    Y[random_state.rand(*Y.shape) < probability] = np.nan
    return rankdata(Y, axis=1, method="dense", nan_policy="omit")


def rpc(X: np.ndarray, Y: np.ndarray, make, rep: int = 0, min_rarer: int = 1, missing: float = 0.0,
        ytrain=None, fraction: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    n, K = Y.shape
    Pij = np.full((n, K, K), np.nan)
    for fold, (train, test) in enumerate(folds(n, rep)):
        if fraction < 1:
            train = subsample(train, fold, fraction, rep)
        if ytrain is not None:
            Ytr = ytrain(fold, train)
        else:
            Ytr = remove_labels(Y[train], removal_seed(fold, rep), missing) if missing else Y[train]
        for i, j in combinations(range(K), 2):
            rows = ~(np.isnan(Ytr[:, i]) | np.isnan(Ytr[:, j]))
            target = (Ytr[rows, i] < Ytr[rows, j]).astype(int)
            if not rows.any():
                p = np.full(len(test), 0.5)
            elif min(target.sum(), len(target) - target.sum()) < max(min_rarer, 1):
                p = np.full(len(test), target.mean())
            else:
                p = make().fit(X[train][rows], target).predict_proba(X[test])[:, 1]
            Pij[test, i, j], Pij[test, j, i] = p, 1 - p
    return positions(np.nansum(Pij, axis=2)), Pij


def labelwise(X: np.ndarray, Y: np.ndarray, make, rep: int = 0, ytrain=None) -> np.ndarray:
    n, K = Y.shape
    pred = np.zeros((n, K))
    for fold, (train, test) in enumerate(folds(n, rep)):
        Ytr = Y[train] if ytrain is None else ytrain(fold, train)
        for k in range(K):
            pred[test, k] = make().fit(X[train], Ytr[:, k]).predict(X[test])
    return positions(-pred)


def pooled_fit_predict(Xa: np.ndarray, Ya: np.ndarray, Xb: np.ndarray, make) -> np.ndarray:
    K = Ya.shape[1]
    pairs = list(combinations(range(K), 2))
    code = np.zeros((len(pairs), K))
    for q, (i, j) in enumerate(pairs):
        code[q, i], code[q, j] = 1.0, -1.0
    rows, pair, target = [], [], []
    for q, (i, j) in enumerate(pairs):
        r = np.flatnonzero(~(np.isnan(Ya[:, i]) | np.isnan(Ya[:, j])))
        rows.append(r)
        pair.append(np.full(len(r), q))
        target.append(Ya[r, i] < Ya[r, j])
    rows, pair, target = np.concatenate(rows), np.concatenate(pair), np.concatenate(target).astype(int)
    Xt = np.hstack([np.repeat(Xb, len(pairs), axis=0), np.tile(code, (len(Xb), 1))])
    if len(target) == 0 or target.min() == target.max():
        p = np.full(len(Xt), target.mean() if len(target) else 0.5)
    else:
        p = make().fit(np.hstack([Xa[rows], code[pair]]), target).predict_proba(Xt)[:, 1]
    p = p.reshape(len(Xb), len(pairs))
    P = np.full((len(Xb), K, K), np.nan)
    for q, (i, j) in enumerate(pairs):
        P[:, i, j], P[:, j, i] = p[:, q], 1 - p[:, q]
    return P


def pooled_pairs(X: np.ndarray, Y: np.ndarray, make, rep: int = 0,
                 missing: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    n, K = Y.shape
    Pij = np.full((n, K, K), np.nan)
    for fold, (train, test) in enumerate(folds(n, rep)):
        Ytr = remove_labels(Y[train], removal_seed(fold, rep), missing) if missing else Y[train].astype(float)
        Pij[test] = pooled_fit_predict(X[train], Ytr, X[test], make)
    return positions(np.nansum(Pij, axis=2)), Pij


def complete(Ytr: np.ndarray, P: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    n, K = Ytr.shape
    L = np.log(np.clip(P, eps, 1 - eps))
    out = np.empty((n, K))
    for r in range(n):
        observed = np.flatnonzero(~np.isnan(Ytr[r]))
        seq = list(observed[np.argsort(Ytr[r, observed], kind="stable")])
        removed = np.flatnonzero(np.isnan(Ytr[r]))
        borda = np.nansum(P[r], axis=1)
        for m in removed[np.argsort(-borda[removed], kind="stable")]:
            above = np.concatenate([[0.0], np.cumsum([L[r, l, m] for l in seq])])
            below = np.concatenate([np.cumsum([L[r, m, l] for l in seq[::-1]])[::-1], [0.0]])
            seq.insert(int(np.argmax(above + below)), m)
        out[r, seq] = np.arange(1, K + 1)
    return out


def completer(X: np.ndarray, Y: np.ndarray, make, missing: float, tag: str, rep: int, cache: Path):
    key = hashlib.md5(X.tobytes() + Y.tobytes()).hexdigest()[:12]
    cache.mkdir(parents=True, exist_ok=True)

    def ytrain(fold: int, train: np.ndarray) -> np.ndarray:
        path = cache / f"{key}-{tag}-m{round(100 * missing)}{f'-r{rep}' if rep else ''}-f{fold}.npy"
        if path.exists():
            return np.load(path)
        Ytr = remove_labels(Y[train], removal_seed(fold, rep), missing)
        P = np.full((len(train), Y.shape[1], Y.shape[1]), np.nan)
        for inner_train, inner_test in KFold(n_splits=5, shuffle=True, random_state=10 * rep + fold).split(Ytr):
            P[inner_test] = pooled_fit_predict(X[train][inner_train], Ytr[inner_train], X[train][inner_test], make)
        Yc = complete(Ytr, P)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, Yc)
        tmp.replace(path)
        return Yc

    return ytrain
