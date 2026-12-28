"""Additional estimators. Imported by exported predictors as well as training."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier,
                              RandomForestRegressor, StackingClassifier, StackingRegressor,
                              VotingClassifier, VotingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import check_array
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.metaestimators import available_if


class _Ordered:
    """scikit-learn adds a forest's trees up in whichever order its threads finish,
    which moves the last bit of a prediction from one call to the next. That is enough
    to fail a replay. The trees still run in parallel here; they are summed in order."""
    def _mean(self, method, X):
        from joblib import Parallel, delayed
        X = check_array(X, dtype=np.float32, accept_sparse="csr")
        parts = Parallel(n_jobs=self.n_jobs, prefer="threads", return_as="generator")(
            delayed(getattr(tree, method))(X, check_input=False) for tree in self.estimators_)
        return sum(parts) / len(self.estimators_)


class OrderedForestClassifier(_Ordered, RandomForestClassifier):
    plain = RandomForestClassifier   # what a converter that matches exact types should see

    def predict_proba(self, X):
        return self._mean("predict_proba", X)


class OrderedForestRegressor(_Ordered, RandomForestRegressor):
    plain = RandomForestRegressor

    def predict(self, X):
        return self._mean("predict", X)


class ManagedClassifier(ClassifierMixin, BaseEstimator):
    """Encode arbitrary labels, adapt booster shapes and balance only training rows."""
    def __init__(self, estimator, balance, seed):
        self.estimator = estimator
        self.balance = balance
        self.seed = seed

    def fit(self, X, y):
        self.classes_, codes, counts = np.unique(y, return_inverse=True, return_counts=True)
        self.estimator_ = clone(self.estimator)
        kwargs = {}
        if self.balance == "weighted":
            # Inside a pipeline only the model takes weights, not the scaler before it.
            key = "model__sample_weight" if isinstance(self.estimator, Pipeline) else "sample_weight"
            kwargs[key] = compute_sample_weight("balanced", codes)
        elif self.balance in ("oversample", "undersample"):
            rng = np.random.default_rng(self.seed)
            n = counts.max() if self.balance == "oversample" else counts.min()
            if n * len(counts) > 10 * len(y):
                raise ValueError("Oversampling exceeds 10x the training rows. Use class weights.")
            parts = []
            for i in range(len(counts)):
                idx = np.flatnonzero(codes == i)
                parts.append(np.r_[idx, rng.choice(idx, n-len(idx))] if n >= len(idx)
                             else rng.choice(idx, n, replace=False))
            rows = rng.permutation(np.concatenate(parts))
            X, codes = X[rows], codes[rows]
        self.estimator_.fit(X, codes, **kwargs)
        return self

    def predict(self, X):
        return self.classes_[np.asarray(self.estimator_.predict(X)).reshape(-1).astype(int)]

    @available_if(lambda self: hasattr(self.estimator, "predict_proba"))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)


class Decided(ClassifierMixin, BaseEstimator):
    """A fitted binary classifier with a reviewed operating point: optional
    probability calibration, then a threshold on the outcome to catch, which is
    the class at `positive`."""
    positive = 1   # for versions registered before the outcome could be chosen

    def __init__(self, model, threshold=0.5, calibrator=None, positive=1):
        self.model = model
        self.threshold = threshold
        self.calibrator = calibrator
        self.positive = positive

    @property
    def classes_(self):
        return self.model.classes_

    def predict_proba(self, X):
        p = self.model.predict_proba(X)[:, self.positive]
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.column_stack((1 - p, p) if self.positive else (p, 1 - p))

    def predict(self, X):
        caught = self.predict_proba(X)[:, self.positive] >= self.threshold
        return self.classes_[np.where(caught, self.positive, 1 - self.positive)]


class _Blend(BaseEstimator):
    def __init__(self, seed, estimators):
        self.seed = seed
        self.estimators = estimators

    def fit(self, X, y):
        classify = isinstance(self, ClassifierMixin)
        even = classify and np.unique(y, return_counts=True)[1].min() > 1   # one row cannot be on both sides
        a, b, ya, yb = train_test_split(X, y, test_size=.25, random_state=self.seed, stratify=y if even else None)
        fitted = [(k, clone(m).fit(a, ya)) for k, m in self.estimators]
        stack = StackingClassifier if classify else StackingRegressor
        self.model_ = stack(estimators=fitted, cv="prefit").fit(b, yb)
        if classify:
            self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(X)


class BlendClassifier(ClassifierMixin, _Blend):
    def predict_proba(self, X):
        return self.model_.predict_proba(X)


class BlendRegressor(RegressorMixin, _Blend):
    pass


def neural_network(network, hp, classify, seed):
    """Dense layers that scale their own inputs, encoded categories included, and a numeric
    target. Without that a target the size of a house price never converges."""
    if "learning_rate" in hp:   # scikit-learn uses that name for the schedule
        hp["learning_rate_init"] = hp.pop("learning_rate")
    model = (MLPClassifier if classify else MLPRegressor)(
        hidden_layer_sizes=tuple(layer.units for layer in network.layers), activation=network.activation,
        early_stopping=network.early_stopping, random_state=seed, **hp)
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
    return pipe if classify else TransformedTargetRegressor(pipe, transformer=StandardScaler())


def extra_model(name, hp, classify, seed):
    if name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor
        return (XGBClassifier if classify else XGBRegressor)(random_state=seed, n_jobs=1, **hp)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor
        return (LGBMClassifier if classify else LGBMRegressor)(random_state=seed, n_jobs=1, verbosity=-1, **hp)
    if name == "catboost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        return (CatBoostClassifier if classify else CatBoostRegressor)(
            random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False,
            iterations=hp.pop("n_estimators", 100), **hp)
    if name == "knn":
        return (KNeighborsClassifier if classify else KNeighborsRegressor)(**hp)
    forest = (ExtraTreesClassifier if classify else ExtraTreesRegressor)(random_state=seed, n_jobs=1, **hp)
    if name == "extra_trees":
        return forest
    linear = LogisticRegression(max_iter=1000, random_state=seed) if classify else Ridge()
    members = [("linear", linear), ("trees", forest)]
    if name == "voting":
        return VotingClassifier(members, voting="soft") if classify else VotingRegressor(members)
    if name == "stacking":
        return (StackingClassifier if classify else StackingRegressor)(members, cv=3)
    if name == "blending":
        return (BlendClassifier if classify else BlendRegressor)(seed, members)
    raise ValueError(f"Unknown model {name}")
