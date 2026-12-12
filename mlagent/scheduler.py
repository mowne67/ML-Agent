"""Persistent schedules served by a worker independent of the desktop window."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .persistence import run_lease, write_json

PERIODS = {'daily': 86400, 'weekly': 604800}


def schedule_key(data, target):
    return hashlib.sha256(f'{data}\n{target}'.encode()).hexdigest()


def update(root: Path, source: Path, every: str) -> dict:
    record = json.loads((source / 'run.json').read_text())
    key = schedule_key(record['config']['data'], record['config']['target'])
    folder = root / '.schedules'
    folder.mkdir(parents=True, exist_ok=True)
    with run_lease(folder):
        path = folder / f'{key}.json'
        if every == 'off':
            path.unlink(missing_ok=True)
            return {}
        if (source / 'recipe.json').exists():
            recipe = json.loads((source / 'recipe.json').read_text())
        else:
            kind, *settings = record['planner'].split(':')
            recipe = {'version': 1, 'config': record['config'], 'planner': {
                'kind': kind, 'model': settings[0] if settings and settings[0] != 'default' else None,
                'reasoning': settings[1] if len(settings) > 1 and settings[1] != 'default' else None}}
        entry = {'key': key, 'data': recipe['config']['data'], 'target': recipe['config']['target'],
                 'every': every, 'next': time.time() + PERIODS[every], 'recipe': recipe, 'last': None,
                 'previous': {'metric': record['config']['metric'], 'score': record['winner']['score'],
                              'spread': record['winner']['score_std']} if record.get('winner') else None}
        if source.resolve().parent == root.resolve():
            entry['source_run'] = source.name
        write_json(path, entry)
        return entry


def entries(root: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((root / '.schedules').glob('*.json'))]


def tick(root: Path, now=None) -> bool:
    now = time.time() if now is None else now
    folder = root / '.schedules'
    folder.mkdir(parents=True, exist_ok=True)
    with run_lease(folder):
        due = next((s for s in entries(root) if s['next'] <= now), None)
        if due is None:
            return False
        key = due['key']
        due['next'] += (int((now - due['next']) // PERIODS[due['every']]) + 1) * PERIODS[due['every']]
        name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%f') + '-scheduled'
        due['last'] = {'at': now * 1000, 'dir': name, 'text': 'Scheduled run started', 'running': True}
        write_json(folder / f'{key}.json', due)
        recipe_path = folder / f'{key}.recipe'
        write_json(recipe_path, due['recipe'])
    out = root / name
    try:
        with (folder / f'{key}.log').open('w') as log:
            result = subprocess.run([sys.executable, '-m', 'mlagent.cli', 'run',
                *([f"--parent-run={due['source_run']}"] if due.get('source_run') else []),
                f'--recipe={recipe_path}', f'--out={out}'], stdout=log, stderr=log)
        text = 'Scheduled run finished' if result.returncode == 0 else 'Scheduled run failed. See scheduler log.'
        moved = False
        previous = due.get('previous')
        if result.returncode == 0:
            record = json.loads((out / 'run.json').read_text())
            current = {'metric': record['config']['metric'], 'score': record['winner']['score'],
                       'spread': record['winner']['score_std']}
            if previous and previous['metric'] == current['metric']:
                moved = abs(current['score'] - previous['score']) > previous['spread']
            due['previous'] = current
            text += f". CV score {current['score']:.6g}" + ('. Score moved.' if moved else '.')
        last = {'at': time.time() * 1000, 'dir': name, 'text': text, 'moved': moved, 'running': False}
    except Exception as exc:
        last = {'at': time.time() * 1000, 'text': f'Scheduled run failed: {exc}', 'running': False}
    with run_lease(folder):
        path = folder / f'{key}.json'
        if path.exists():
            latest = json.loads(path.read_text())
            if (latest.get('last') or {}).get('dir') != name:
                return True
            latest['last'] = last
            if 'previous' in due:
                latest['previous'] = due['previous']
            write_json(path, latest)
    return True


def serve(root: Path):
    # A separate lease lets schedule edits proceed while the worker trains a model.
    with run_lease(root / '.scheduler-worker'):
        folder = root / '.schedules'
        with run_lease(folder):
            for entry in entries(root):
                if (entry.get('last') or {}).get('running'):
                    entry['last'] = {**entry['last'], 'at': time.time() * 1000,
                        'text': 'Worker interrupted. Resume the saved run from the sidebar.', 'running': False}
                    write_json(folder / f"{entry['key']}.json", entry)
        while True:
            try:
                if tick(root):
                    continue
            except Exception as exc:
                print(f'Scheduler: {exc}', file=sys.stderr, flush=True)
            time.sleep(30)
