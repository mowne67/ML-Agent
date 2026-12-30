"""Local Data Studio worker. One JSON request per line, no server or network listener."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype, is_bool_dtype

from . import tools
from .cli import load_env, load_frame
from .persistence import dataset_id, run_lease, write_json

PAGE = 50
MAX_COLUMNS = 512
MAX_ROWS = 1_000_000


def clean_frame(frame):
    if not 1 <= len(frame.columns) <= MAX_COLUMNS or len(frame) > MAX_ROWS:
        raise ValueError(f"Studio supports 1–{MAX_COLUMNS} columns and up to {MAX_ROWS:,} rows.")
    frame = frame.reset_index(drop=True)
    frame.columns = frame.columns.map(str)
    if any(not c.strip() or len(c) > 256 for c in frame) or frame.columns.str.lower().duplicated().any():
        raise ValueError("Use unique column names of 1–256 characters, ignoring case.")
    return frame


def number(x):
    return float(x) if pd.notna(x) and math.isfinite(x) else None


def limits(s):
    q1, q3 = s.quantile([0.25, 0.75])
    span = 1.5 * (q3 - q1)
    return q1 - span, q3 + span


def numeric(s):
    return is_numeric_dtype(s) and not is_bool_dtype(s)


def finite(s):
    return s.astype(float).replace([np.inf, -np.inf], np.nan).dropna()


def profile(df):
    columns = []
    for name, s in df.items():
        item = dict(name=name, dtype=str(s.dtype), missing=int(s.isna().sum()),
                    unique=int(s.nunique()), outliers=0, infinite=0, bars=[], labels=[])
        if numeric(s):
            values = finite(s)
            item["infinite"] = int(s.count() - len(values))
            if len(values):
                lo, hi = limits(values)
                item.update(min=number(values.min()), max=number(values.max()), mean=number(values.mean()),
                            median=number(values.median()), std=number(values.std()),
                            outliers=int(((values < lo) | (values > hi)).sum()))
                if item["unique"] <= 12:
                    counts = values.value_counts().sort_index()
                    item.update(labels=[f"{x:g}" for x in counts.index], bars=counts.tolist())
                else:
                    bars, edges = np.histogram(values, bins=16)
                    item.update(bars=bars.tolist(), labels=[f"{a:.4g} – {b:.4g}" for a, b in zip(edges, edges[1:])])
        else:
            if not is_bool_dtype(s) and tools.number_share(s) >= .9:
                item["numbers_as_text"] = True
            counts = s.value_counts().head(12)
            item.update(labels=[str(x)[:100] for x in counts.index], bars=counts.tolist())
        columns.append(item)
    blanks = {c: n for c, n in df.attrs.get("blanks", {}).items() if c in df}
    return dict(columns=columns, blanks=blanks, rows=len(df), duplicates=int(df.duplicated().sum()),
                missing=sum(c["missing"] for c in columns))


def cell(value):
    if pd.isna(value):
        return None
    text = str(value)
    return text if len(text) <= 300 else text[:299] + "…"


def page(df, opts):
    mode = opts.get("filter", "")
    col = opts.get("column")
    if mode == "duplicates":
        df = df[df.duplicated(keep=False)]
    elif mode == "missing":
        df = df[df[col].isna()] if col is not None else df[df.isna().any(axis=1)]
    elif mode == "outliers":
        values = finite(df[col])
        lo, hi = limits(values)
        df = df.loc[values.index[(values < lo) | (values > hi)]]
    elif mode == "infinite":
        df = df[np.isinf(df[col].astype(float))]
    query = opts.get("search", "").strip()
    if query:
        mask = np.zeros(len(df), dtype=bool)
        for _, s in df.items():
            mask |= s.astype("string").str.contains(query, case=False, regex=False, na=False).to_numpy(dtype=bool)
        df = df[mask]
    if opts.get("sort"):
        df = df.sort_values(opts["sort"], ascending=not opts.get("desc"), kind="stable")
    start = min(max(0, int(opts.get("offset", 0))), max(0, (len(df) - 1) // PAGE * PAGE))
    rows = [[int(row[0]) + 1, *map(cell, row[1:])] for row in df.iloc[start:start + PAGE].itertuples(name=None)]
    return dict(total=len(df), offset=start, rows=rows)


def select(df, sql, other=None):
    if not isinstance(sql, str) or not sql.strip() or len(sql) > 32000:
        raise ValueError("Enter a SELECT query of up to 32,000 characters.")
    config = dict(enable_external_access=False, python_enable_replacements=False,
                  autoinstall_known_extensions=False, autoload_known_extensions=False,
                  threads=2, memory_limit="512MB", temp_directory="")
    with duckdb.connect(config=config) as db:
        db.register("data", df)
        if other is not None:
            db.register("other", other)
        db.execute("SET lock_configuration=true")
        statements = db.extract_statements(sql)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only one read-only SELECT query is allowed.")
        # Cap the result before converting it to pandas, including cross joins.
        result = db.sql(sql).limit(MAX_ROWS + 1)
        if len(result.columns) > MAX_COLUMNS:
            raise ValueError("Select fewer columns.")
        return clean_frame(result.df())


def transform(df, opts, other=None):
    op = opts["op"]
    col = opts.get("column")
    if op == "sql":
        return select(df, opts["sql"], other)
    if op == "deduplicate":
        result = df.drop_duplicates()
    elif op == "drop_missing":
        result = df.dropna(subset=[col] if col is not None else None)
    elif op == "drop":
        result = df.drop(columns=[col])
    elif op == "rename":
        result = df.rename(columns={col: opts["value"].strip()})
    elif op == "fill":
        value = opts["value"]
        if numeric(df[col]):
            value = float(value)
            if not math.isfinite(value):
                raise ValueError("Enter a finite number.")
        result = df.copy()
        result[col] = result[col].fillna(value)
    elif op == "trim":
        result = df.copy()
        result[col] = result[col].astype("string").str.strip()
    elif op == "number":
        text = df[col].astype("string").str.strip()
        result = df.copy()
        result[col] = pd.to_numeric(text, errors="coerce").astype("float64")
        if result[col].isna().all():
            raise ValueError(f"{col} holds no numbers.")
    else:
        raise ValueError("Unknown transformation.")
    return clean_frame(result)


def read_source(source):
    if source.startswith("kaggle:"):
        load_env()
    if source.startswith(("demo:", "kaggle:")):
        return load_frame(source)
    path = Path(source).expanduser()
    if path.suffix.lower() not in {".csv", ".parquet", ".pq", ".xlsx"} or not path.is_file():
        raise ValueError("Select a local CSV, Parquet or XLSX file.")
    if path.stat().st_size > 500_000_000:
        raise ValueError("Choose a file smaller than 500 MB.")
    return load_frame(str(path))


def quote(text):
    return "'" + str(text).replace("'", "''") + "'"


def connect(opts):
    """One query result from the user's own database or bucket, through a DuckDB extension.
    The first use of an extension downloads it. Credentials are used once and never saved."""
    kind, target, sql = opts["kind"], str(opts.get("target") or "").strip(), opts.get("sql") or ""
    if kind not in ("postgres", "mysql", "sqlite", "duckdb", "s3") or not target:
        raise ValueError("Choose a source and enter its connection.")
    with duckdb.connect(config=dict(threads=2, memory_limit="2GB")) as db:
        try:
            if kind == "s3":
                if not target.startswith("s3://"):
                    raise ValueError("Enter the s3:// address of a Parquet or CSV file.")
                db.execute("INSTALL httpfs; LOAD httpfs")
                if opts.get("key"):
                    db.execute(f"CREATE SECRET (TYPE s3, KEY_ID {quote(opts['key'])}, SECRET {quote(opts.get('secret', ''))}, "
                               f"REGION {quote(opts.get('region') or 'us-east-1')})")
                sql = sql or "SELECT * FROM " + quote(target)
            else:
                if kind != "duckdb":
                    db.execute(f"INSTALL {kind}; LOAD {kind}")
                db.execute(f"ATTACH {quote(target)} AS source (TYPE {kind}, READ_ONLY); USE source")
            statements = db.extract_statements(sql)
            if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                raise ValueError("Enter one read-only SELECT query.")
            return clean_frame(db.sql(sql).limit(MAX_ROWS + 1).df())
        except duckdb.Error as exc:
            # Driver errors quote the connection string, password included.
            raise ValueError(str(exc).replace(target, "(connection)")[:1200]) from None


def diff(before, after):
    """Column, row and distribution changes from one version to another."""
    from .serving import compare, distribution

    reference, counts = [], []
    for name in after:
        if name not in before or numeric(before[name]) != numeric(after[name]):
            continue
        spec = {"name": name}
        if numeric(before[name]):
            values = finite(before[name])
            spec["edges"] = [float(v) for v in np.unique(np.quantile(values, np.linspace(0, 1, 11)))] if len(values) else []
        else:
            spec["keys"] = before[name].dropna().astype(str).value_counts().head(32).index.tolist()
        spec["counts"] = distribution(before[name], spec)
        reference.append(spec)
        counts.append(distribution(after[name], spec))
    return dict(rows=[len(before), len(after)], added=[c for c in after if c not in before],
                removed=[c for c in before if c not in after],
                retyped=[dict(name=c, before=str(before[c].dtype), after=str(after[c].dtype))
                         for c in after if c in before and before[c].dtype != after[c].dtype],
                changes=compare(reference, counts))


class Studio:
    def __init__(self, root):
        self.root = Path(root)
        self.cache = None
        self.preview = None

    def library(self):
        records = []
        for path in self.root.glob("*/version.json"):
            if re.fullmatch("[0-9a-f]{32}", path.parent.name):
                meta = json.loads(path.read_text())
                meta["path"] = str(path.parent / Path(meta["path"]).name)
                records.append(meta)
        return sorted(records, key=lambda r: r["created"], reverse=True)

    def load(self, key):
        if not isinstance(key, str) or not re.fullmatch("[0-9a-f]{32}", key):
            raise ValueError("Choose a saved dataset version.")
        if self.cache is None or self.cache[0]["id"] != key:
            folder = self.root / key
            if not (folder / "version.json").is_file():
                raise ValueError("This dataset version was deleted.")
            meta = json.loads((folder / "version.json").read_text())
            file = folder / Path(meta["path"]).name
            frame = pd.read_parquet(file)
            if dataset_id(frame) != meta["fingerprint"]:
                raise ValueError("Snapshot changed on disk. Import the source again.")
            self.cache = ({**meta, "path": str(file)}, frame, profile(frame))
        return self.cache

    def save(self, frame, name, recipe, parent=None):
        if frame.empty:
            raise ValueError("Cannot save an empty dataset.")
        key = uuid4().hex
        family = parent["family"] if parent else key
        slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")[:60] or "dataset"
        with run_lease(self.root):
            versions = [m["version"] for m in self.library() if m["family"] == family]
            version = max(versions, default=0) + 1
            folder = self.root / key
            file = folder / f"{slug}-v{version}.parquet"
            tmp = Path(tempfile.mkdtemp(dir=self.root, prefix=".saving-"))
            try:
                frame.to_parquet(tmp / file.name, index=False)
                stored = pd.read_parquet(tmp / file.name)
                stats = profile(stored)
                meta = dict(id=key, family=family, name=name, version=version, path=str(file),
                            parent=parent["id"] if parent else None, recipe=recipe, rows=len(stored),
                            columns=list(stored), fingerprint=dataset_id(stored),
                            created=datetime.now(timezone.utc).isoformat())
                write_json(tmp / "version.json", meta)
                tmp.rename(folder)
            finally:
                if tmp.exists():
                    shutil.rmtree(tmp)
        self.cache = meta, stored, stats
        return dict(library=self.library(), meta=meta, stats=stats, page=page(stored, {}))

    def request(self, opts):
        action = opts["action"]
        if action == "import":
            source = opts["source"]
            df = clean_frame(read_source(source))
            name = source[5:].replace("_", " ").title() if source.startswith("demo:") else Path(source).stem
            return self.save(df, name, dict(op="import", source=source))
        if action == "connect":
            kind = opts["kind"]
            name = str(opts.get("name") or "").strip()[:80] or kind.title() + " import"
            return self.save(connect(opts), name, dict(op="import", source="db:" + kind, sql=opts.get("sql") or ""))
        meta, frame, stats = self.load(opts["id"])
        if action == "diff":
            kept = self.cache
            before = self.load(opts["other"])[1]
            self.cache = kept
            return diff(before, frame)
        if action == "refresh":
            # The first version may be gone. A later snapshot of the same file names it too.
            original = next((m for m in reversed(self.library())
                             if m["family"] == meta["family"] and "source" in m["recipe"]), None)
            if original is None:
                raise ValueError("The versions read from a file were deleted. Import the file again.")
            source = original["recipe"]["source"]
            if source.startswith(("demo:", "kaggle:", "db:")):
                raise ValueError("Refresh is available for local files.")
            return self.save(clean_frame(read_source(source)), original["name"],
                             dict(op="refresh", source=source), original)
        if action == "open":
            return dict(meta=meta, stats=stats, page=page(frame, {}))
        if action == "page":
            return page(frame, opts)
        if action == "correlation":
            names = opts["columns"]
            if not 2 <= len(names) <= 40 or any(not numeric(frame[c]) for c in names):
                raise ValueError("Choose 2–40 numeric columns.")
            matrix = frame[names].replace([np.inf, -np.inf], np.nan).corr()
            return [[number(x) for x in row] for row in matrix.to_numpy()]
        if action == "preview":
            recipe = opts["recipe"]
            other = self.load(recipe["other"])[1] if recipe.get("other") else None
            self.preview = None
            result = transform(frame, recipe, other)
            token = uuid4().hex
            self.preview = token, meta, recipe, result
            return dict(token=token, stats=profile(result), page=page(result, {}))
        if action == "save":
            if not self.preview or self.preview[0] != opts["token"] or self.preview[1]["id"] != meta["id"]:
                raise ValueError("Preview expired. Run the preview again before saving.")
            _, parent, recipe, result = self.preview
            saved = self.save(result, parent["name"], recipe, parent)
            self.preview = None
            return saved
        raise ValueError("Unknown Studio request.")


def serve():
    studio = Studio(sys.argv[1])
    for line in sys.stdin:
        try:
            data = studio.request(json.loads(line))
            print(json.dumps({"data": data}, allow_nan=False), flush=True)
        except (Exception, SystemExit) as exc:
            print(json.dumps({"error": str(exc)[:1500] or "Studio request failed."}), flush=True)


if __name__ == "__main__":
    serve()
