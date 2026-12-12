"""Atomic run records, dataset identity and a process-safe run lease."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

import pandas as pd


def write_json(path: Path, value: dict) -> None:
    from .tools import _jsonable

    tmp = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with tmp.open('w') as stream:
            json.dump(value, stream, indent=2, default=_jsonable)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def dataset_id(df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([(str(c), str(t)) for c, t in zip(df.columns, df.dtypes)]).encode())
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return digest.hexdigest()


def environment() -> dict:
    code = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob('*.py')):
        code.update(source.name.encode())
        code.update(source.read_bytes())
    return {'implementation': code.hexdigest(), 'python': platform.python_version(), **{p: version(p) for p in
            ('scikit-learn', 'pandas', 'numpy', 'scipy', 'joblib', 'pyarrow', 'mlagent', 'xgboost', 'lightgbm', 'catboost', 'optuna', 'statsmodels')}}


@contextmanager
def run_lease(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(out_dir / '.run-lock.sqlite', timeout=0)
    try:
        try:
            connection.execute('BEGIN EXCLUSIVE')
        except sqlite3.OperationalError as exc:
            raise ValueError('this run is already active in another process') from exc
        yield
    finally:
        connection.close()
