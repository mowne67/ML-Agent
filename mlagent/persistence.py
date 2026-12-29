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

from .engines import INSTALLED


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


# A score moves when one of these does, so a run takes no new models after they change.
MEASURING = ('scikit-learn', 'pandas', 'numpy', 'scipy', 'xgboost', 'lightgbm', 'catboost')


def libraries(env: dict) -> dict:
    return {name: env[name] for name in MEASURING if name in env}


def earlier_runs(folder: Path, cfg, metric: str, dataset: str) -> dict | None:
    """What completed runs beside this one learned about the same question: their three best
    plans, and the plans whose scores are already known because nothing has changed since."""
    rows, tried = [], set()
    asked = ('target', 'metric', 'positive', 'group_col', 'time_col', 'features')
    for path in sorted(folder.glob('*/run.json'), key=lambda p: p.stat().st_mtime, reverse=True)[:200]:
        try:
            record = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        old, same = record.get('config', {}), record.get('dataset_id') == dataset
        if (record.get('status') != 'completed' or record.get('replay')
                or not (same or cfg.data and old.get('data') == cfg.data)
                or any(old.get(k) != {**cfg.__dict__, 'metric': metric}[k] for k in asked)):
            continue
        split = same and all(old.get(k) == getattr(cfg, k) for k in ('seed', 'holdout'))
        for e in record['experiments']:
            if e['status'] != 'ok' or e.get('component') or e['plan']['model'] == 'ensemble':
                continue
            if split and old.get('folds') == cfg.folds:
                tried.add(e['plan_hash'])
            if any(not INSTALLED[name]() for name in e.get('engine', {})):   # the gate would turn it away
                continue
            # Only what the plan dropped by choice. Today's profile decides the rest.
            drop = sorted(set(e['plan']['drop_columns']) - set(record['profile']['excluded']))
            rows.append({'run': path.parent.name, 'score': e['score'], 'clean': split,
                         'plan': {**e['plan'], 'drop_columns': drop, 'rationale': ''}})
    best = {}
    for row in sorted(rows, key=lambda r: -r['score']):
        best.setdefault(json.dumps(row['plan'], sort_keys=True), row)
    plans = list(best.values())[:3]
    return {'plans': plans, 'tried': sorted(tried)} if plans else None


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
