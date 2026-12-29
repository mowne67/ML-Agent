"""Free text as model input. Exported predictors carry this file too, so it imports nothing of MLAgent
except, while training, the engines."""
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

MAX_TOKENS = 256      # what the encoder was made for; the rest of a longer text is not read
MAX_TERMS = 50_000
DENSE = 100           # columns a tree or a network gets in place of thousands of sparse ones
UNSPACED = re.compile("[\u0e00-\u0eff\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff]")   # Thai, Lao, Khmer, Japanese, Chinese
REMEMBERED = 100_000  # texts whose vectors stay in memory, about 150 MB


def strings(values):
    return pd.Series(values).astype("string").fillna("").tolist()


def unspaced(texts):
    """Whether these are written without spaces, so that single characters have to stand in for words."""
    sample = texts[:: max(1, len(texts) // 200)]
    return 2 * sum(bool(UNSPACED.search(t)) for t in sample) > len(sample)


def vectorizer(texts, kind="words", **options):
    """TF-IDF fitted on these texts, or None when they hold no words at all."""
    if unspaced(texts):
        options |= dict(analyzer="char", ngram_range=(1, 3))
    elif kind == "characters":
        options |= dict(analyzer="char_wb", ngram_range=(3, 5))
    for least in (2, 1) if len(texts) >= 50 else (1,):   # a term seen once teaches nothing, if there are others
        try:
            return TfidfVectorizer(**{"ngram_range": (1, 2), "sublinear_tf": True, "max_features": MAX_TERMS,
                                      "min_df": least, **options}).fit(texts)
        except ValueError:
            continue
    return None


_here = threading.local()


class Encoder:
    """A transformer in ONNX form with its tokenizer. It travels inside a saved model, so nothing that
    serves the model needs PyTorch or a download."""
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self._open()

    def _open(self):
        self._session, self._lock, self._known = None, threading.Lock(), {}

    def __getstate__(self):
        return {"model": self.model, "tokenizer": self.tokenizer}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._open()

    def _start(self):
        with self._lock:
            if self._session is None:
                import onnxruntime as ort
                from tokenizers import Tokenizer
                options = ort.SessionOptions()
                options.intra_op_num_threads, options.log_severity_level = 1, 3
                session = ort.InferenceSession(self.model, options, providers=["CPUExecutionProvider"])
                self._names = [i.name for i in session.get_inputs()]
                self._tokens = Tokenizer.from_str(json.dumps({**json.loads(self.tokenizer), "padding": None, "truncation": {
                    "direction": "Right", "max_length": MAX_TOKENS, "strategy": "LongestFirst", "stride": 0}}))
                self._session = session

    def _one(self, text):
        ids = np.array([self._tokens.encode(text).ids], np.int64)
        given = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
        out = self._session.run(None, {name: given[name] for name in self._names})[0][0]
        return out.mean(axis=0) if out.ndim == 2 else out

    @staticmethod
    @contextmanager
    def fresh():
        """Read every text again inside this block, to time a model as new rows would find it."""
        _here.fresh = True
        try:
            yield
        finally:
            _here.fresh = False

    def __call__(self, texts):
        """One row per text. Each text runs alone: padding and neighbours would change the last bits,
        and then the same row would score differently in another batch."""
        self._start()
        fresh = getattr(_here, "fresh", False)
        new = [t for t in dict.fromkeys(texts) if fresh or t not in self._known]
        with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            found = dict(zip(new, pool.map(self._one, new)))
        rows = np.vstack([found[t] if t in found else self._known[t] for t in texts])
        if len(self._known) + len(found) <= REMEMBERED:   # folds and candidates ask for the same texts again
            self._known.update(found)
        return rows


class TextVectors(TransformerMixin, BaseEstimator):
    """One text column as numbers: weighted words and word pairs, pieces of words, or meaning.
    `dense` squeezes the sparse kinds into at most 100 columns, for models that need every value filled in."""
    def __init__(self, kind="words", dense=False, seed=0):
        self.kind = kind
        self.dense = dense
        self.seed = seed

    def fit(self, X, y=None):
        self.terms_ = self.squeeze_ = self.encoder_ = None
        if self.kind == "embeddings":
            from .engines import encoder
            self.encoder_ = encoder()
            self.width_ = 384
            return self
        texts = strings(X)
        self.terms_ = vectorizer(texts, self.kind)
        self.width_ = len(self.terms_.vocabulary_) if self.terms_ else 1
        if self.dense and self.width_ > DENSE:
            table = self.terms_.transform(texts)
            size = min(DENSE, table.shape[0] - 1)
            if size > 0:
                self.squeeze_ = TruncatedSVD(size, random_state=self.seed).fit(table)
                self.width_ = size
        return self

    def transform(self, X):
        texts = strings(X)
        if self.encoder_ is not None:
            rows = self.encoder_(texts)
            return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
        if self.terms_ is None:
            return np.zeros((len(texts), 1))
        table = self.terms_.transform(texts)
        if self.squeeze_ is not None:
            return self.squeeze_.transform(table)
        return table.toarray() if self.dense else table

    def get_feature_names_out(self, input_features=None):
        if self.terms_ is not None and self.squeeze_ is None:
            return self.terms_.get_feature_names_out()
        return np.array([f"{self.kind} {i + 1}" for i in range(self.width_)], dtype=object)


class ReadRow(TransformerMixin, BaseEstimator):
    """Every input a transformer reads, written out as one text. A lone text column goes in as it is."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def transform(self, X):
        if len(self.columns) == 1:
            rows = strings(X[self.columns[0]])
        else:
            parts = [[f"{name}: {v:g}" if isinstance(v, float) else f"{name}: {v}" if v else "" for v in
                      (X[name].astype(float).where(X[name].notna(), None).tolist()
                       if pd.api.types.is_numeric_dtype(X[name]) else strings(X[name]))] for name in self.columns]
            rows = ["\n".join(p for p in row if p and not p.endswith(": nan")) for row in zip(*parts)]
        out = np.empty((len(rows), 1), dtype=object)
        out[:, 0] = rows
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(["text"], dtype=object)


class _FineTuned(BaseEstimator):
    """A small language model trained further on these texts, in the text engine's own process.
    What comes back is an ONNX model, so predicting needs no PyTorch."""
    def __init__(self, learning_rate=5e-5, max_iter=3, batch_size=16, seed=0):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        from .engines import train_text
        if isinstance(self, ClassifierMixin):
            self.classes_, y = np.unique(y, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError("A text model needs at least two classes in its training rows.")
            outputs = 1 if len(self.classes_) == 2 else len(self.classes_)
        else:
            y, outputs = np.asarray(y, float), 0
            self.center_, self.spread_ = float(y.mean()), float(y.std()) or 1.0
            y = (y - self.center_) / self.spread_
        self.encoder_ = Encoder(*train_text({
            **self.get_params(), "outputs": outputs, "texts": [str(t) for t in np.asarray(X)[:, 0]], "y": y.tolist(),
            "weights": None if sample_weight is None else np.asarray(sample_weight, float).tolist()}))
        self.encoder_._start()   # so that loading it does not count as the time of the first prediction
        return self

    def _scores(self, X):
        return self.encoder_([str(t) for t in np.asarray(X)[:, 0]]).astype(float)


class FineTunedClassifier(ClassifierMixin, _FineTuned):
    def predict_proba(self, X):
        scores = self._scores(X)
        if scores.shape[1] == 1:
            p = expit(scores)
            return np.hstack((1 - p, p))
        return softmax(scores, axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FineTunedRegressor(RegressorMixin, _FineTuned):
    def predict(self, X):
        return self._scores(X)[:, 0] * self.spread_ + self.center_
