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


def _outcomes(path: Path) -> list[dict]:
    """What a schedule has done so far, kept when its settings change."""
    return json.loads(path.read_text()).get('history', []) if path.exists() else []


def _settled(entry: dict, last: dict) -> dict:
    # ponytail: the latest 100 outcomes. The app reads every entry each 30 seconds. A model's checks are kept in full.
    return {**entry, 'last': last, 'history': [*entry.get('history', []), last][-100:]}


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
                 'history': _outcomes(path),
                 'previous': {'metric': record['config']['metric'], 'score': record['winner']['score'],
                              'spread': record['winner']['score_std']} if record.get('winner') else None}
        if source.resolve().parent == root.resolve():
            entry['source_run'] = source.name
        write_json(path, entry)
        return entry


def update_scoring(root: Path, registry: Path, model: str, source: str, output: str, every: str) -> dict:
    """Score one table with whatever version of a model is in production, starting now."""
    folder = root / '.schedules'
    folder.mkdir(parents=True, exist_ok=True)
    key = schedule_key(f'score\n{registry}\n{model}', source)
    with run_lease(folder):
        path = folder / f'{key}.json'
        if every == 'off':
            path.unlink(missing_ok=True)
            return {}
        entry = {'key': key, 'kind': 'score', 'project': registry.name, 'registry': str(registry), 'model': model,
                 'data': source, 'output': output, 'every': every, 'next': time.time(), 'last': None,
                 'history': _outcomes(path)}
        write_json(path, entry)
        return entry


def cancel(root: Path, keys: list[str]) -> None:
    """Drop schedules whose data or project is about to be deleted."""
    folder = root / '.schedules'
    with run_lease(folder):
        if any((e.get('last') or {}).get('running') for e in entries(root) if e['key'] in keys):
            raise ValueError('A scheduled job is using this now. Try again when it finishes.')
        for key in keys:
            (folder / f'{key}.json').unlink(missing_ok=True)


def _score(due: dict) -> dict:
    """One scoring job in its own process, through the same door the app uses."""
    request = {'action': 'batch', 'model': due['model'], 'input': due['data'], 'output': due['output']}
    done = subprocess.run([sys.executable, '-m', 'mlagent.production', due['registry']],
                          input=json.dumps(request), capture_output=True, text=True)
    answer = json.loads(done.stdout.splitlines()[-1]) if done.stdout.strip() else {'error': done.stderr.strip()[-300:]}
    if 'error' in answer:
        return {'text': f"Scoring failed. {answer['error']}", 'failed': True}
    data = answer['data']
    batch = data['batch']
    version = next(v['version'] for v in data['versions'] if v['id'] == data['id'])
    text = f"Scored {batch['rows']:,} rows with {due['model']} v{version}."
    if batch.get('score'):
        text += f" {batch['score']['metric']} {batch['score']['value']:.4g}."
    if batch['alert']:
        moved = batch['moved']
        text += f" The data has shifted in {', '.join(moved[:3])}{' and more' if len(moved) > 3 else ''}."
    return {'text': text, 'alert': batch['alert'], 'rows': batch['rows']}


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
        scoring = due.get('kind') == 'score'
        due['last'] = {'at': now * 1000, 'dir': name, 'text': f"Scheduled {'scoring' if scoring else 'run'} started", 'running': True}
        write_json(folder / f'{key}.json', due)
        recipe_path = folder / f'{key}.recipe'
        if not scoring:
            write_json(recipe_path, due['recipe'])
    out = root / name
    try:
        if scoring:
            return _finish(folder, key, name, {'at': time.time() * 1000, 'dir': name, 'running': False, **_score(due)})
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
    return _finish(folder, key, name, last, **({'previous': due['previous']} if 'previous' in due else {}))


def _finish(folder: Path, key: str, name: str, last: dict, **changes) -> bool:
    """Record the outcome, unless the schedule was changed or removed while the job ran."""
    with run_lease(folder):
        path = folder / f'{key}.json'
        if path.exists():
            latest = json.loads(path.read_text())
            if (latest.get('last') or {}).get('dir') == name:
                write_json(path, {**_settled(latest, last), **changes})
    return True


def serve(root: Path):
    # A separate lease lets schedule edits proceed while the worker trains a model.
    with run_lease(root / '.scheduler-worker'):
        folder = root / '.schedules'
        with run_lease(folder):
            for entry in entries(root):
                if (entry.get('last') or {}).get('running'):
                    last = {**entry['last'], 'at': time.time() * 1000,
                        'text': 'Scoring was interrupted. It runs again at the next time.' if entry.get('kind') == 'score'
                        else 'Worker interrupted. Resume the saved run from the sidebar.', 'running': False}
                    write_json(folder / f"{entry['key']}.json", _settled(entry, last))
        while True:
            try:
                if tick(root):
                    continue
            except Exception as exc:
                print(f'Scheduler: {exc}', file=sys.stderr, flush=True)
            time.sleep(30)
