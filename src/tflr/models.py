def tabpfn_classifier():
    from tabpfn import TabPFNClassifier

    return TabPFNClassifier(device="cuda", random_state=0)


def tabpfn_regressor():
    from tabpfn import TabPFNRegressor

    return TabPFNRegressor(device="cuda", random_state=0)


def finetuned_tabpfn(epochs: int = 30):
    from tabpfn.finetuning import FinetunedTabPFNClassifier

    return FinetunedTabPFNClassifier(device="cuda", random_state=0, epochs=epochs)


def lgbm_classifier():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=0, n_jobs=4, verbose=-1)


def lgbm_regressor():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(random_state=0, n_jobs=4, verbose=-1)


LGBM_GRID = [{"min_child_samples": m, "num_leaves": leaves, "n_estimators": n, "learning_rate": r}
             for n, r in ((100, 0.1), (300, 0.03)) for leaves in (31, 7) for m in (20, 5, 2)]


def lgbm_with(params: dict):
    def make():
        from lightgbm import LGBMClassifier

        return LGBMClassifier(random_state=0, n_jobs=4, verbose=-1, **params)

    return make


def tabicl_classifier():
    from tabicl import TabICLClassifier

    return TabICLClassifier(device="cuda", random_state=0)


def tabicl_regressor():
    from tabicl import TabICLRegressor

    return TabICLRegressor(device="cuda", random_state=0)


def lgbm_small_classifier():
    from lightgbm import LGBMClassifier

    return LGBMClassifier(random_state=0, n_jobs=4, verbose=-1, min_child_samples=5)


def tree_platt():
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.tree import DecisionTreeClassifier

    return CalibratedClassifierCV(DecisionTreeClassifier(random_state=0), cv=2, method="sigmoid")
