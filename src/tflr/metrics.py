from itertools import combinations

import numpy as np


def kendall_tau(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    K = Y.shape[1]
    total = np.zeros(len(Y))
    for i, j in combinations(range(K), 2):
        total += np.sign(Y[:, i] - Y[:, j]) * np.sign(P[:, i] - P[:, j])
    return total / (K * (K - 1) / 2)


def observed_tau(Y: np.ndarray, P: np.ndarray) -> np.ndarray:
    Y = Y.astype(float)
    agree, pairs = np.zeros(len(Y)), np.zeros(len(Y))
    for i, j in combinations(range(Y.shape[1]), 2):
        both = ~(np.isnan(Y[:, i]) | np.isnan(Y[:, j]))
        agree += np.where(both, np.sign(Y[:, i] - Y[:, j]) * np.sign(P[:, i] - P[:, j]), 0.0)
        pairs += both
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(pairs > 0, agree / pairs, np.nan)


def binary_ece(y: np.ndarray, p: np.ndarray, discrepancy: str = "abs", eps: float = 1e-12) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    idx = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = 0.0
    for b in range(10):
        mask = idx == b
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        p_hat, q_hat = float(y[mask].mean()), float(p[mask].mean())
        if discrepancy == "abs":
            d = abs(p_hat - q_hat)
        elif discrepancy == "jeff":
            f = (float(y[mask].sum()) + 0.5) / (cnt + 1)
            q = min(max(q_hat, eps), 1 - eps)
            kl_fq = f * np.log(f / q) + (1 - f) * np.log((1 - f) / (1 - q))
            kl_qf = q * np.log(q / f) + (1 - q) * np.log((1 - q) / (1 - f))
            d = 1 - np.exp(-(kl_fq + kl_qf))
        else:
            raise ValueError(discrepancy)
        ece += cnt / len(y) * d
    return float(ece)


def sub2_ece(Y: np.ndarray, Pij: np.ndarray, discrepancy: str = "abs") -> float:
    K = Y.shape[1]
    pairs = [(a, b) for a in range(K) for b in range(K) if a != b]
    if K >= 8:
        pairs = [(a, b) for a, b in pairs if (Y[:, a] < Y[:, b]).any()]
    return float(np.mean([binary_ece((Y[:, a] < Y[:, b]).astype(float), Pij[:, a, b], discrepancy)
                          for a, b in pairs]))


def pairwise_brier(Y: np.ndarray, Pij: np.ndarray) -> float:
    K = Y.shape[1]
    return float(np.mean([np.mean((Pij[:, a, b] - (Y[:, a] < Y[:, b])) ** 2) for a, b in combinations(range(K), 2)]))
