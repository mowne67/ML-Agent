"""Feature recipes shared by training, replay and standalone prediction."""
import ast
import operator

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif, f_regression

BINARY = {"product": operator.mul, "ratio": operator.truediv, "difference": operator.sub, "sum": operator.add}
DATES = {"year", "month", "day", "dayofweek", "hour"}
HISTORY = {"lag", "rolling"}
PAIRS = set(BINARY) | {"similarity"}
OPS = PAIRS | DATES | HISTORY | {"length", "words", "missing", "log", "bins", "frequency", "formula"}
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def formula(source, x):
    """Interpret a small Python expression over a Series. Never execute recipe code."""
    def visit(node):
        if isinstance(node, ast.Name) and node.id == "x":
            return x
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords:
            functions = {"abs": np.abs, "sqrt": np.sqrt, "log1p": np.log1p}
            if node.func.id in functions:
                return functions[node.func.id](visit(node.args[0]))
        raise ValueError("Use x, numbers, +, -, *, /, abs, sqrt or log1p.")
    if not isinstance(source, str) or len(source) > 180:
        raise ValueError("Use a formula of up to 180 characters.")
    try:
        result = visit(ast.parse(source, mode="eval").body)
    except (SyntaxError, ArithmeticError) as exc:
        raise ValueError("Invalid feature formula.") from exc
    if not isinstance(result, pd.Series):
        raise ValueError("Include x in the feature formula.")
    return result


def validate(recipe, profile, time_col):
    if not isinstance(recipe, dict) or set(recipe) - {"name", "steps", "keep"}:
        raise ValueError("Invalid feature set.")
    steps = recipe.get("steps")
    keep = recipe.get("keep", 0)
    if not isinstance(steps, list) or len(steps) > 32 or type(keep) is not int or not 0 <= keep <= 100000:
        raise ValueError("Choose up to 32 features and a valid selection count.")
    if not isinstance(recipe.get("name"), str) or not 1 <= len(recipe["name"].strip()) <= 80:
        raise ValueError("Name the feature set.")
    cols = profile["columns"]
    names = set(cols) | {profile["target"], time_col}
    for step in steps:
        if not isinstance(step, dict) or set(step) - {"op", "column", "other", "name", "value", "derived_only"}:
            raise ValueError("Invalid transformation.")
        if type(step.get("derived_only", False)) is not bool:
            raise ValueError("Choose whether to include the raw input.")
        op, name = step.get("op"), step.get("name")
        if op not in OPS or not isinstance(name, str) or not name.strip() or len(name) > 80 or name in names:
            raise ValueError("Choose a valid operation and a unique feature name.")
        names.add(name)
        for col in sources(step):
            if col not in cols or col in profile["excluded"]:
                raise ValueError(f"{col} is unavailable or excluded. Review the input columns.")
            if op in set(BINARY) | HISTORY | {"log", "bins", "formula"} and cols[col]["dtype"] != "numeric":
                raise ValueError(f"{name} requires numeric inputs.")
            if op == "similarity" and cols[col]["dtype"] == "numeric":
                raise ValueError(f"{name} compares two texts.")
        if op in HISTORY and not time_col:
            raise ValueError("Choose future data and a time column to use history features.")
        if op in HISTORY | {"bins"}:
            n = step.get("value")
            if type(n) is not int or not (2 if op == "bins" else 1) <= n <= 1000:
                raise ValueError("Use 2–1000 bins or a window of 1–1000 observations.")
        if op == "formula":
            formula(step.get("value"), pd.Series([1.0]))


def release(recipe, profile):
    """A date or a text that never repeats is no input as it stands, but its parts are. Take
    such columns off the excluded list when the recipe uses only their parts."""
    steps = recipe.get("steps") if isinstance(recipe, dict) else None
    parts = {s.get("column") for s in steps or [] if isinstance(s, dict) and s.get("derived_only") is True}
    parts = {c for c in parts & set(profile["identifiers"]) if profile["columns"][c].get("kind")}
    for key in ("identifiers", "excluded"):
        profile[key] = [c for c in profile[key] if c not in parts]


def derived_only(steps):
    return {s["column"] for s in steps if s.get("derived_only")}


def sources(step):
    return [step.get("column"), step.get("other")] if step.get("op") in PAIRS else [step.get("column")]


def clock(series):
    if series.isna().any():
        raise ValueError("History features require a timestamp for each prediction.")
    return series if pd.api.types.is_numeric_dtype(series) else pd.to_datetime(series, utc=True, format="mixed")


class Engineer(TransformerMixin, BaseEstimator):
    def __init__(self, steps, time_col=None):
        self.steps = steps
        self.time_col = time_col

    def fit(self, X, y=None):
        self.feature_names_in_ = np.array(X.columns, dtype=object)
        self.learned_ = {}
        for step in self.steps:
            op, key = step["op"], step["name"]
            s = X[step["column"]]
            if op == "bins":
                self.learned_[key] = np.unique(s.quantile(np.arange(1, step["value"]) / step["value"]).dropna())
            elif op == "similarity":
                from .text import strings, vectorizer
                self.learned_[key] = vectorizer(strings(s) + strings(X[step["other"]]), ngram_range=(1, 1))
            elif op == "frequency":
                self.learned_[key] = s.value_counts(normalize=True).to_dict()
            elif op in HISTORY:
                t = clock(X[self.time_col])
                values = pd.Series(s.to_numpy(), index=t).sort_index(kind="stable")
                n = step["value"]
                past = values.shift(n - 1) if op == "lag" else values.rolling(n, min_periods=1).mean()
                self.learned_[key] = past
        return self

    def transform(self, X):
        output = X.copy()
        for step in self.steps:
            op, key = step["op"], step["name"]
            s = X[step["column"]]
            if op in BINARY:
                v = BINARY[op](s.astype(float), X[step["other"]].astype(float))
            elif op in DATES:
                v = getattr(pd.to_datetime(s, errors="coerce", utc=True, format="mixed").dt, op)
            elif op == "missing":
                v = s.isna()
            elif op == "length":
                v = s.astype("string").str.len()
            elif op == "words":
                v = s.astype("string").str.count(r"\S+")
            elif op == "similarity":
                from .text import strings
                terms, (a, b) = self.learned_[key], (strings(s), strings(X[step["other"]]))
                # Both sides have length one, so this is the cosine of the angle between them.
                v = pd.Series(0.0 if terms is None else np.asarray(
                    terms.transform(a).multiply(terms.transform(b)).sum(axis=1)).ravel(), index=X.index)
            elif op == "log":
                v = np.log1p(s.where(s >= 0))
            elif op == "bins":
                v = pd.Series(np.searchsorted(self.learned_[key], s.fillna(0)), index=X.index).mask(s.isna())
            elif op == "frequency":
                v = s.map(self.learned_[key]).astype(float).fillna(0)
            elif op in HISTORY:
                past = self.learned_[key]
                # Strictly earlier training rows only, including when timestamps tie.
                pos = past.index.searchsorted(clock(X[self.time_col]), side="left") - 1
                v = pd.Series(past.to_numpy()[pos], index=X.index).mask(pos < 0)
            elif op == "formula":
                with np.errstate(all="ignore"):
                    v = formula(step["value"], s.astype(float))
            else:
                raise ValueError("Unknown operation")
            output[key] = v.astype(float).replace([np.inf, -np.inf], np.nan)
        return output

    def get_feature_names_out(self, input_features=None):
        return np.array([*self.feature_names_in_, *(s["name"] for s in self.steps)], dtype=object)


class SelectBest(TransformerMixin, BaseEstimator):
    def __init__(self, keep, task):
        self.keep = keep
        self.task = task

    def fit(self, X, y):
        score = f_classif if self.task == "classification" else f_regression
        self.selector_ = SelectKBest(score, k=min(self.keep, X.shape[1])).fit(X, y)
        return self

    def transform(self, X):
        return self.selector_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return self.selector_.get_feature_names_out(input_features)
