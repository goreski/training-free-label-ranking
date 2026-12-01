import numpy as np
from scipy.stats import kendalltau

from tflr.metrics import binary_ece, kendall_tau, observed_tau, sub2_ece
from tflr.ranking import complete, pooled_pairs, positions, remove_labels, rpc, rpc_tuned, subsample


def test_positions_highest_score_first_ties_by_index():
    assert positions(np.array([[0.1, 0.9, 0.5]])).tolist() == [[3, 1, 2]]
    assert positions(np.array([[1.0, 1.0, 0.0]])).tolist() == [[1, 2, 3]]


def test_kendall_tau_matches_scipy():
    rng = np.random.default_rng(0)
    Y = np.array([rng.permutation(6) + 1 for _ in range(50)])
    P = np.array([rng.permutation(6) + 1 for _ in range(50)])
    ours = kendall_tau(Y, P)
    theirs = [kendalltau(y, p).statistic for y, p in zip(Y, P)]
    assert np.allclose(ours, theirs)
    assert np.allclose(kendall_tau(Y, Y), 1) and np.allclose(kendall_tau(Y, 7 - Y), -1)


def test_binary_ece_by_hand():
    y = np.array([1.0, 0.0, 1.0, 1.0])
    p = np.array([0.95, 0.05, 0.85, 0.85])
    assert np.isclose(binary_ece(y, p), 0.05 / 4 + 0.05 / 4 + 0.15 * 2 / 4)
    assert np.isclose(binary_ece(np.array([1.0, 0.0]), np.array([1.0, 0.0])), 0)
    assert 0 < binary_ece(y, p, "jeff") < 1


def test_sub2_ece_zero_for_exact_pairwise_indicators():
    rng = np.random.default_rng(0)
    Y = np.array([rng.permutation(5) + 1 for _ in range(40)])
    exact = (Y[:, :, None] < Y[:, None, :]).astype(float)
    assert np.isclose(sub2_ece(Y, exact), 0)
    assert sub2_ece(Y, np.full_like(exact, 0.5)) > 0


def test_rpc_rare_pair_gets_training_frequency():
    class Never:
        def fit(self, X, y):
            raise AssertionError

    Y = np.tile([1, 2], (20, 1))
    Y[3] = [2, 1]
    _, Pij = rpc(np.zeros((20, 1)), Y, Never, min_rarer=2)
    p = Pij[:, 0, 1]
    assert np.isclose(p[3], 1.0)
    assert np.allclose(p[np.arange(20) != 3][p[np.arange(20) != 3] < 1], 17 / 18)


def test_remove_labels_keeps_order_of_the_labels_left():
    rng = np.random.default_rng(0)
    Y = np.array([rng.permutation(6) + 1 for _ in range(400)])
    R = remove_labels(Y, np.random.RandomState(0), 0.3)
    assert abs(np.isnan(R).mean() - 0.3) < 0.03
    for y, r in zip(Y, R):
        kept = ~np.isnan(r)
        assert sorted(r[kept]) == list(range(1, kept.sum() + 1))
        assert (np.argsort(y[kept]) == np.argsort(r[kept])).all()


def test_rpc_missing_pairs_without_rows_get_one_half():
    class Never:
        def fit(self, X, y):
            raise AssertionError

    Y = np.tile([1, 2, 3], (20, 1))
    _, Pij = rpc(np.zeros((20, 1)), Y, Never, missing=0.999999)
    assert np.allclose(Pij[:, 0, 1], 0.5) and np.allclose(Pij[:, 2, 1], 0.5)


def test_pooled_pairs_reads_the_pair_code_in_the_right_order():
    utility = np.array([3.0, 1.0, 2.0, 0.0])

    class BradleyTerry:
        def fit(self, X, y):
            assert X.shape[1] == 2 + 4
            return self

        def predict_proba(self, X):
            p = 1 / (1 + np.exp(-(X[:, 2:] @ utility)))
            return np.column_stack([1 - p, p])

    rng = np.random.default_rng(0)
    Y = np.array([rng.permutation(4) + 1 for _ in range(30)])
    pos, Pij = pooled_pairs(rng.normal(size=(30, 2)), Y, BradleyTerry, missing=0.3)
    assert (pos == [1, 3, 2, 4]).all()
    assert np.allclose(Pij[:, 0, 1], 1 / (1 + np.exp(-2.0))) and np.allclose(Pij[:, 1, 0], 1 - Pij[:, 0, 1])


def test_complete_keeps_the_observed_order_and_fills_by_likelihood():
    utility = np.array([0.0, 3.0, 1.0, 2.0])
    P = 1 / (1 + np.exp(-(utility[:, None] - utility[None, :])))
    np.fill_diagonal(P, np.nan)
    Ytr = np.array([[np.nan, np.nan, np.nan, np.nan],
                    [1.0, np.nan, 2.0, np.nan],
                    [np.nan, 2.0, 1.0, np.nan]])
    out = complete(Ytr, np.repeat(P[None], 3, axis=0))
    assert out[0].tolist() == [4, 1, 3, 2]
    assert out[1].tolist() == [3, 1, 4, 2]
    assert out[2].tolist() == [4, 3, 2, 1]


def test_subsample_is_nested_and_keeps_at_least_two_rows():
    train = np.arange(100, 300)
    a, b, c = (subsample(train, 3, f) for f in (0.10, 0.25, 0.50))
    assert len(a) == 20 and len(b) == 50 and len(c) == 100
    assert set(a) <= set(b) <= set(c) <= set(train)
    assert len(subsample(np.arange(5), 0, 0.10)) == 2


def test_observed_tau_ignores_removed_labels():
    rng = np.random.default_rng(0)
    Y = np.array([rng.permutation(5) + 1 for _ in range(30)])
    P = np.array([rng.permutation(5) + 1 for _ in range(30)])
    assert np.allclose(observed_tau(Y, P), kendall_tau(Y, P))
    R = remove_labels(Y, np.random.RandomState(1), 0.4)
    for r, y, p in zip(observed_tau(R, P), R, P):
        kept = ~np.isnan(y)
        if kept.sum() < 2:
            assert np.isnan(r)
        else:
            assert np.isclose(r, kendall_tau(y[kept][None], p[kept][None])[0])


def test_rpc_tuned_with_one_setting_is_rpc():
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    Y = np.argsort(np.argsort(-(X @ rng.normal(size=(3, 4))), axis=1), axis=1) + 1

    def make_with(params):
        return DummyClassifier if params.get("dummy") else LogisticRegression

    pos, Pij, chosen = rpc_tuned(X, Y, [{}], make_with, missing=0.3)
    ref_pos, ref_Pij = rpc(X, Y, LogisticRegression, missing=0.3)
    assert (pos == ref_pos).all() and np.allclose(Pij, ref_Pij, equal_nan=True) and (chosen == 0).all()
    _, _, chosen = rpc_tuned(X, Y, [{"dummy": True}, {}], make_with)
    assert (chosen == 1).all()
