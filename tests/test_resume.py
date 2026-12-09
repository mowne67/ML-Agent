"""Recovery must preserve measured experiments and the sealed holdout score."""
import json

import pytest
from sklearn.datasets import load_iris

from mlagent import tools
from mlagent.controller import RunConfig, run
from mlagent.persistence import run_lease
from mlagent.planner import FakePlanner


def test_resume_preserves_completed_experiments_and_rejects_changed_data(tmp_path):
    frame = load_iris(as_frame=True).frame
    cfg = RunConfig(target='target', folds=2, max_experiments=2, data='demo:iris')

    def disconnect(event):
        if event['event'] == 'experiment':
            raise SystemExit('connection lost')

    with pytest.raises(SystemExit):
        run(frame, cfg, FakePlanner(), tmp_path, disconnect)
    saved = json.loads((tmp_path / 'run.json').read_text())
    assert len(saved['experiments']) == 1
    changed = frame.copy()
    changed.iloc[0, 0] += 1
    with pytest.raises(ValueError, match='changed'):
        run(changed, cfg, FakePlanner(), tmp_path, resume=True)
    result = run(frame, cfg, FakePlanner(), tmp_path, resume=True)
    assert result['experiments'][0] == saved['experiments'][0]
    assert [e['model'] for e in result['experiments']] == ['hist_gbdt', 'rf']
    assert result['status'] == 'completed'
    assert tools.load_predictor(tmp_path).predict(frame.drop(columns='target').head()).shape == (5,)
    with pytest.raises(ValueError, match='already finished'):
        run(frame, cfg, FakePlanner(), tmp_path, resume=True)
    with pytest.raises(ValueError, match='already contains'):
        run(frame, cfg, FakePlanner(), tmp_path)


def test_packaging_recovery_reuses_holdout(tmp_path, monkeypatch):
    frame = load_iris(as_frame=True).frame
    cfg = RunConfig(target='target', folds=2, max_experiments=1)
    train = tools.train
    monkeypatch.setattr(tools, 'train', lambda *a, **kw: (_ for _ in ()).throw(SystemExit()))
    with pytest.raises(SystemExit):
        run(frame, cfg, FakePlanner(), tmp_path)
    saved = json.loads((tmp_path / 'run.json').read_text())
    assert saved['status'] == 'finalizing'
    monkeypatch.setattr(tools, 'train', train)
    monkeypatch.setattr(tools, 'score_holdout', lambda *a, **kw: pytest.fail('holdout scored twice'))
    result = run(frame, cfg, FakePlanner(), tmp_path, resume=True)
    assert result['holdout'] == saved['holdout']


def test_run_lease_rejects_concurrent_writer(tmp_path):
    with run_lease(tmp_path):
        with pytest.raises(ValueError, match='already active'):
            with run_lease(tmp_path):
                pytest.fail('second writer admitted')
    with run_lease(tmp_path):
        pass


def test_cli_resume_streams_saved_history(tmp_path, capsys):
    from mlagent.cli import main

    frame = load_iris(as_frame=True).frame
    cfg = RunConfig(target='target', folds=2, max_experiments=1, data='demo:iris')

    def disconnect(event):
        if event['event'] == 'experiment':
            raise SystemExit()

    with pytest.raises(SystemExit):
        run(frame, cfg, FakePlanner(), tmp_path, disconnect)
    assert main(['resume', '--events', str(tmp_path)]) == 0
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(events[0]['experiments']) == 1
    assert events[-1]['event'] == 'done'
