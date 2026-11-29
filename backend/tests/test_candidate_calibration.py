"""Synthetic-only tests; no production market data or final test access."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ml.modeling import candidate_calibration as c
from ml.modeling import explore_candidate_calibration as cli


def frame(start,n,seed):
    opens = pd.date_range(start,periods=n,freq='min',tz='UTC').as_unit('us')
    times = pd.DataFrame({'open_time':opens,'prediction_time':opens+pd.Timedelta(minutes=1),
                          'target_time':opens+pd.Timedelta(minutes=16)}).astype('datetime64[us, UTC]')
    y = pd.Series(np.arange(n)%3,dtype='int8')
    X = pd.DataFrame(np.random.default_rng(seed).normal(size=(n,28)),columns=c.search.MODEL_FEATURE_COLUMNS)
    X.iloc[:,0] += y.to_numpy()
    return X,y,times


def spec(X,y,t):
    return {'start':t.open_time.iloc[0].strftime('%Y-%m-%d %H:%M:%S'),
            'end':t.target_time.iloc[-1].strftime('%Y-%m-%d %H:%M:%S'),
            'rows':len(y),'class_counts':c.search.class_counts(y),
            'labels_sha256':c.initial.array_sha256(y.to_numpy(dtype=np.int8)),
            'month_counts':t.open_time.dt.strftime('%Y-%m').value_counts().to_dict()}


@pytest.fixture
def experiment(monkeypatch,tmp_path):
    X,y,t = frame('2025-12-31 23:20',65,42)
    validation = frame('2026-04-01',30,43)
    reserve = tuple(v.iloc[40:].reset_index(drop=True) for v in (X,y,t))
    monkeypatch.setattr(c.search,'TRAIN_ROWS',65)
    monkeypatch.setattr(c.search,'FIRST_OPEN',t.open_time.iloc[0])
    monkeypatch.setattr(c.search,'TRAIN_END',t.target_time.iloc[-1])
    monkeypatch.setattr(c.candidate,'FIT_ROWS',25)
    monkeypatch.setattr(c.candidate,'RESERVE_ROWS',25)
    monkeypatch.setattr(c.search,'load_training',lambda:(X,y,t))
    monkeypatch.setattr(c,'PARTITIONS',{'calibration':spec(*reserve),'validation':spec(*validation)})
    monkeypatch.setattr(c,'load_validation',lambda:validation)
    monkeypatch.setattr(c,'BACKEND',tmp_path)
    root = tmp_path/'reports/modeling-v1'
    monkeypatch.setattr(c.candidate,'RUN_DIRECTORY',root/'final-candidate-v1')
    monkeypatch.setattr(c,'REPORT_PATH',root/c.VERSION/'candidate_calibration.json')
    params = {**c.search.configurations()['fast'],'n_estimators':3}
    context = {'feature_contract':{'model_parameters':params,'feature_columns':list(X.columns),'class_names':['DOWN','NEUTRAL','UP']}}
    monkeypatch.setattr(c.candidate,'source_context',lambda:context)
    parent,status = c.candidate.run_candidate()
    assert status == 'CREATED'
    monkeypatch.setattr(c,'CANDIDATE_ID',parent['candidate_id'])
    monkeypatch.setattr(c,'MODEL_FP',parent['model_fingerprint'])
    monkeypatch.setattr(c,'validation_provenance',lambda:'synthetic-validation-manifest')
    for name in c.IMPLEMENTATIONS:
        path = tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'synthetic source bytes')
    return parent,reserve,validation


def test_production_contract():
    assert c.PARTITIONS['calibration']['rows'] == 129585
    assert c.PARTITIONS['validation']['rows'] == 131025
    for row in c.PARTITIONS.values():
        assert sum(row['month_counts'].values()) == sum(row['class_counts']) == row['rows']
    assert c.PARTITIONS['calibration']['end'] == c.PARTITIONS['validation']['start']
    assert c.POLICY['test_partition_used'] is False


def test_parent(experiment):
    parent,_ = c.source_context()
    assert parent == experiment[0]


def test_reserve(experiment):
    for actual,expected in zip(c.load_reserve(experiment[0]),experiment[1]):
        assert actual.equals(expected)


@pytest.mark.parametrize('problem',['count','index','columns','dtype','nonfinite','labels','label_order','timestamp_dtype','target','boundary'])
def test_bad_partition(experiment,problem):
    X,y,t = (v.copy() for v in experiment[1])
    columns = list(X.columns)
    if problem == 'count': X = X.iloc[:-1]
    elif problem == 'index': y.index += 1
    elif problem == 'columns': X = X.iloc[:,::-1]
    elif problem == 'dtype': X = X.astype('float32')
    elif problem == 'nonfinite': X.iloc[0,0] = np.inf
    elif problem == 'labels': y.iloc[0] = 3
    elif problem == 'label_order': y.iloc[0],y.iloc[1] = y.iloc[1],y.iloc[0]
    elif problem == 'timestamp_dtype': t = t.astype('datetime64[ns, UTC]')
    elif problem == 'target': t.loc[0,'target_time'] += pd.Timedelta(minutes=1)
    elif problem == 'boundary': t += pd.Timedelta(minutes=1)
    with pytest.raises(ValueError): c.partition_contract(X,y,t,'calibration',columns)


def test_native_lifecycle(experiment):
    parent,reserve,validation = experiment
    model_path = c.candidate.RUN_DIRECTORY/c.candidate.MODEL_FILENAME
    original = model_path.read_bytes()
    original_fit = c.cal.fit_temperature
    calls = []
    def fit(p,y):
        calls.append('fit')
        assert len(p) == len(reserve[1])
        assert y.equals(reserve[1])
        return original_fit(p,y)
    def load_validation():
        assert calls == ['fit']
        calls.append('validation')
        return validation
    with patch.object(c.cal,'fit_temperature',fit),patch.object(c,'load_validation',load_validation),patch.object(c.XGBClassifier,'fit',side_effect=AssertionError('no trees')):
        report,status = c.run_calibration()
    assert calls == ['fit','validation'] and status == 'CREATED'
    raw = c.REPORT_PATH.read_bytes()
    with patch.object(c.cal,'fit_temperature',side_effect=AssertionError('no scalar refit')):
        assert c.run_calibration() == (report,'REUSED')
        assert c.run_calibration(verify_only=True) == (report,'VERIFIED')
    assert c.run_calibration(verify_only=True,recompute_temperature=True) == (report,'RECOMPUTED')
    assert model_path.read_bytes() == original and c.REPORT_PATH.read_bytes() == raw
    assert report['recorded_base_model_fits'] == 0 and report['recorded_temperature_fits'] == 1
    for item in report['partitions'].values():
        a,b = (item['results'][name]['overall'] for name in c.VARIANTS)
        assert a['predictions_sha256'] == b['predictions_sha256']
        assert a['metrics']['confusion_matrix'] == b['metrics']['confusion_matrix']
        assert len(a['top_label']['bins']) == 10


def test_no_validation_labels_for_fit(experiment,monkeypatch):
    def fail(*args): raise ValueError('fit stopped')
    monkeypatch.setattr(c.cal,'fit_temperature',fail)
    monkeypatch.setattr(c,'load_validation',lambda:pytest.fail('validation loaded too early'))
    with pytest.raises(ValueError,match='fit stopped'): c.run_calibration()
    assert not c.REPORT_PATH.exists()


def test_missing_verify(experiment):
    with pytest.raises(FileNotFoundError): c.run_calibration(verify_only=True)


def test_recompute_requires_verify(experiment):
    with pytest.raises(ValueError): c.run_calibration(recompute_temperature=True)


@pytest.mark.parametrize('problem',['model','report','source','validation_manifest'])
def test_parent_changes(experiment,monkeypatch,problem):
    if problem == 'model':
        path = c.candidate.RUN_DIRECTORY/c.candidate.MODEL_FILENAME
        path.write_bytes(path.read_bytes()+b'x')
    elif problem == 'report':
        path = c.candidate.RUN_DIRECTORY/c.candidate.REPORT_FILENAME
        d = json.loads(path.read_bytes()); d['recorded_base_model_fits'] = 2
        d.pop('candidate_id'); d['candidate_id'] = c.decision.identity(d)
        path.write_text(json.dumps(d),encoding='utf-8')
    elif problem == 'source': monkeypatch.setattr(c.candidate,'source_context',lambda:{})
    else:
        c.run_calibration()
        monkeypatch.setattr(c,'validation_provenance',lambda:'changed')
    with pytest.raises(ValueError): c.run_calibration()


@pytest.mark.parametrize('problem',['identity','temperature','validation_metric','policy','source'])
def test_report_tampering(experiment,problem):
    report,_ = c.run_calibration()
    if problem == 'identity': report['calibration_id'] = 'x'
    elif problem == 'temperature': report['temperature_fit']['temperature'] *= 2
    elif problem == 'validation_metric': report['partitions']['validation']['deltas']['overall']['log_loss'] += .1
    elif problem == 'policy': report['policy'] = {**report['policy'],'final_variant_selected':True}
    elif problem == 'source': (c.BACKEND/c.IMPLEMENTATIONS[0]).write_bytes(b'changed')
    if problem not in ('identity','source'):
        report.pop('calibration_id');report['calibration_id'] = c.decision.identity(report)
    c.REPORT_PATH.write_text(json.dumps(report),encoding='utf-8')
    old = c.REPORT_PATH.read_bytes()
    with pytest.raises(ValueError): c.run_calibration(verify_only=True)
    assert c.REPORT_PATH.read_bytes() == old


def test_temperature_optimum():
    p = np.array([[.7,.2,.1],[.1,.7,.2],[.2,.1,.7],[.6,.1,.3],[.2,.6,.2],[.2,.3,.5]])
    y = np.array([0,1,2,2,0,1],dtype=np.int8)
    state = c.cal.fit_temperature(p,y)
    c.verify_temperature(state,p,y)
    assert state['nll_after'] <= state['nll_before']+1e-12
    state['gradient'] += .1
    with pytest.raises(ValueError): c.verify_temperature(state,p,y)


@pytest.mark.parametrize('path',['data/processed/BTCUSDT/candles_2026-07.parquet','data/supervised-v1/test/test_supervised.parquet','data/supervised-v1/test/supervised_manifest.json'])
def test_test_guard(path):
    with pytest.raises(AssertionError): cli.guard_path(path)


def test_validation_allowed():
    cli.guard_path('data/supervised-v1/validation/validation_supervised.parquet')
    cli.guard_path('data/processed/BTCUSDT/candles_2026-04.parquet')


def test_cli(experiment,capsys):
    report,status = c.run_calibration()
    cli.print_report(report,status)
    out = capsys.readouterr().out
    assert 'PHASE 3.8B: PASSED' in out and 'CALIBRATION (25 rows)' in out and 'VALIDATION (30 rows)' in out


def test_monthly_reconciliation():
    # Three distinct months; all three labels in each. Test report arithmetic
    # independently of production timestamps and native model training.
    y = np.tile(np.array([0,1,2],dtype=np.int8),6)
    months = pd.Series(np.repeat(['2026-04','2026-05','2026-06'],6))
    p = np.random.default_rng(123).dirichlet([2,5,2],size=len(y))
    meta = {'month_counts':{'2026-04':6,'2026-05':6,'2026-06':6},'observations':18}
    results = c.compare_partition(y,months,p,.9,meta)
    delta = c.deltas(results)
    assert set(delta['months']) == set(meta['month_counts'])
    for variant in results.values():
        assert sum(row['metrics']['observations'] for row in variant['months'].values()) == 18
    assert np.isclose(delta['overall']['log_loss'],np.mean([r['log_loss'] for r in delta['months'].values()]))


@pytest.mark.parametrize('correct',[True,False])
def test_constrained_temperature_bound(correct):
    p = np.tile([.8,.1,.1],(3,1))
    # All classes represented. Rotate probabilities to make every classification
    # either correct or incorrect, forcing a constrained optimum.
    p = np.array([np.roll(row,i) for i,row in enumerate(p)])
    y = np.arange(3,dtype=np.int8) if correct else np.array([1,2,0],dtype=np.int8)
    state = c.cal.fit_temperature(p,y)
    assert state['at_bound']
    assert state['inverse_temperature'] == c.cal.BETA_BOUNDS[int(correct)]
    c.verify_temperature(state,p,y)
