import json

import pytest

from mlagent import cli, scheduler
from mlagent.controller import RunConfig


def recipe():
    return {'version': 1, 'config': {**RunConfig(target='target', data='demo:iris', folds=2,
        max_experiments=1, seed=17, metric='accuracy', max_tokens=1234).__dict__, 'allow': []},
        'planner': {'kind': 'fake', 'model': None, 'reasoning': None}}


def test_cli_recipe_inherits_all_settings_and_explicit_flags_win(tmp_path, monkeypatch):
    path = tmp_path / 'recipe.json'
    path.write_text(json.dumps(recipe()))
    captured = []
    monkeypatch.setattr(cli, '_execute', lambda df, cfg, *args: captured.append(cfg) or 0)
    assert cli.main(['run', f'--recipe={path}', '--seed=19']) == 0
    cfg = captured[0]
    assert cfg.data == 'demo:iris'
    assert cfg.metric == 'accuracy'
    assert cfg.folds == 2
    assert cfg.max_tokens == 1234
    assert cfg.seed == 19


def test_scheduler_catches_up_once_and_records_real_run(tmp_path):
    source = tmp_path / 'original'
    source.mkdir()
    saved = recipe()
    (source / 'recipe.json').write_text(json.dumps(saved))
    (source / 'run.json').write_text(json.dumps({'config': saved['config'], 'planner': 'fake'}))
    entry = scheduler.update(tmp_path, source, 'daily')
    now = entry['next'] + 3 * 86400
    assert scheduler.tick(tmp_path, now=now)
    result = scheduler.entries(tmp_path)[0]
    assert result['next'] > now
    assert result['last']['running'] is False
    run = json.loads((tmp_path / result['last']['dir'] / 'run.json').read_text())
    assert run['status'] == 'completed'
    assert run['config']['parent_run'] == 'original'
    assert run['config']['seed'] == 17
    assert run['config']['metric'] == 'accuracy'
    assert scheduler.tick(tmp_path, now=now) is False
    scheduler.update(tmp_path, source, 'off')
    assert scheduler.entries(tmp_path) == []


def test_deleting_something_drops_only_the_schedules_that_need_it(tmp_path):
    for key, extra in {'table': {'data': 'gone.parquet'}, 'run': {'source_run': 'gone'}, 'scoring': {'project': 'gone'},
                       'other': {'source_run': 'kept', 'project': 'kept'},
                       'busy': {'project': 'working', 'last': {'running': True}}}.items():
        (tmp_path / '.schedules').mkdir(exist_ok=True)
        (tmp_path / '.schedules' / f'{key}.json').write_text(json.dumps({'key': key, 'data': 'kept.csv', **extra}))
    left = lambda: [s['key'] for s in scheduler.entries(tmp_path)]
    scheduler.forget(str(tmp_path), data=['gone.parquet'])
    assert left() == ['busy', 'other', 'run', 'scoring']
    scheduler.forget(str(tmp_path), runs=['gone'], project='gone')
    with pytest.raises(ValueError, match='Try again'):   # its run would outlive the project
        scheduler.forget(str(tmp_path), runs=['kept'], project='working')
    assert left() == ['busy', 'other']


def test_rescheduling_during_training_keeps_new_settings(tmp_path, monkeypatch):
    source = tmp_path / 'original'
    source.mkdir()
    saved = recipe()
    (source / 'recipe.json').write_text(json.dumps(saved))
    (source / 'run.json').write_text(json.dumps({'config': saved['config'], 'planner': 'fake'}))
    entry = scheduler.update(tmp_path, source, 'daily')

    def reschedule(*args, **kwargs):
        from types import SimpleNamespace
        scheduler.update(tmp_path, source, 'weekly')
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(scheduler.subprocess, 'run', reschedule)
    scheduler.tick(tmp_path, now=entry['next'])
    latest = scheduler.entries(tmp_path)[0]
    assert latest['every'] == 'weekly'
    assert latest['last'] is None
