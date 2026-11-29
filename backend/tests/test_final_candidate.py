"""Synthetic tests; never load the real training, validation or test artifacts."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from ml.modeling import final_candidate as c
from ml.modeling import explore_final_candidate as cli


@pytest.fixture
def synthetic(monkeypatch, tmp_path):
    opens = pd.date_range('2025-12-31 23:20', periods=65, freq='min', tz='UTC').as_unit('us')
    t = pd.DataFrame({'open_time': opens, 'prediction_time': opens + pd.Timedelta(minutes=1),
                      'target_time': opens + pd.Timedelta(minutes=16)}).astype('datetime64[us, UTC]')
    y = pd.Series(np.arange(65) % 3, dtype='int8')
    X = pd.DataFrame(np.random.default_rng(42).normal(size=(65,28)), columns=c.search.MODEL_FEATURE_COLUMNS)
    X.iloc[:,0] += y.to_numpy()
    monkeypatch.setattr(c.search, 'TRAIN_ROWS', 65)
    monkeypatch.setattr(c.search, 'FIRST_OPEN', opens[0])
    monkeypatch.setattr(c.search, 'TRAIN_END', t.target_time.iloc[-1])
    monkeypatch.setattr(c, 'FIT_ROWS', 25)
    monkeypatch.setattr(c, 'RESERVE_ROWS', 25)
    monkeypatch.setattr(c, 'RUN_DIRECTORY', tmp_path / 'candidate')
    params = {**c.search.configurations()['fast'], 'n_estimators': 3}
    context = {'decision_id': c.DECISION_ID, 'feature_contract_id': c.CONTRACT_ID,
               'feature_contract': {'model_parameters': params}}
    monkeypatch.setattr(c, 'source_context', lambda: context)
    monkeypatch.setattr(c.search, 'load_training', lambda: (X,y,t))
    return X,y,t,context


def test_production_counts():
    assert c.FIT_ROWS == 612426 and c.PURGED_ROWS == 15 and c.RESERVE_ROWS == 129585
    assert c.FIT_ROWS + c.PURGED_ROWS + c.RESERVE_ROWS == c.search.TRAIN_ROWS
    assert c.search.configurations()['fast']['n_estimators'] == 100


def test_split(synthetic):
    X,y,t,_ = synthetic
    xf,yf,m = c.split_training(X,y,t)
    pd.testing.assert_frame_equal(xf,X.iloc[:25])
    pd.testing.assert_series_equal(yf,y.iloc[:25])
    assert m['fit_last_target'] == m['reserve_first_open'] == '2026-01-01T00:00:00+00:00'
    assert m['purged_rows'] == 15
    assert sum(m['fit_class_counts']) == 25


def test_reserve_mutation_does_not_affect_fit(synthetic):
    X,y,t,_ = synthetic
    old = c.split_training(X,y,t)
    X.iloc[25:] = 123.0
    y.iloc[25:] = 1
    new = c.split_training(X,y,t)
    pd.testing.assert_frame_equal(old[0], new[0])
    pd.testing.assert_series_equal(old[1], new[1])
    assert old[2] == new[2]


@pytest.mark.parametrize('problem',['order','dtype','label','index','timestamp','count'])
def test_reject_bad_training(synthetic,problem):
    X,y,t,_ = synthetic
    X,y,t = X.copy(),y.copy(),t.copy()
    if problem == 'order': X = X.iloc[:,::-1]
    if problem == 'dtype': X = X.astype('float32')
    if problem == 'label': y.iloc[0] = 3
    if problem == 'index': y.index += 1
    if problem == 'timestamp': t.loc[0,'target_time'] += pd.Timedelta(minutes=1)
    if problem == 'count': X = X.iloc[:-1]
    with pytest.raises(ValueError): c.split_training(X,y,t)


def test_wrong_split_count(synthetic,monkeypatch):
    monkeypatch.setattr(c,'FIT_ROWS',26)
    with pytest.raises(ValueError,match='split count'): c.split_training(*synthetic[:3])


def test_native_lifecycle(synthetic):
    X,y,_,_ = synthetic
    original = c.XGBClassifier.fit
    calls = []
    def fit(self, x, labels, *args, **kwargs):
        calls.append(len(x))
        pd.testing.assert_frame_equal(x,X.iloc[:25])
        pd.testing.assert_series_equal(labels,y.iloc[:25])
        assert not args and not kwargs
        return original(self,x,labels)
    with patch.object(c.XGBClassifier,'fit',fit):
        report,status = c.run_candidate()
    assert status == 'CREATED' and calls == [25]
    files = {p.name:p.read_bytes() for p in c.RUN_DIRECTORY.iterdir()}
    assert set(files) == {c.MODEL_FILENAME,c.REPORT_FILENAME}
    assert report['model_structure']['tree_count'] == 9
    assert report['training_score']['metrics']['observations'] == 25
    assert report['model_fingerprint'] == c.decision.fingerprint(files[c.MODEL_FILENAME])
    with patch.object(c.XGBClassifier,'fit',side_effect=AssertionError('forbidden')):
        assert c.run_candidate() == (report,'REUSED')
        assert c.run_candidate(verify_only=True) == (report,'VERIFIED')
    assert files == {p.name:p.read_bytes() for p in c.RUN_DIRECTORY.iterdir()}


def test_missing_verify(synthetic):
    with pytest.raises(FileNotFoundError): c.run_candidate(verify_only=True)
    assert not c.RUN_DIRECTORY.exists()


@pytest.mark.parametrize('tamper',['model','report','extra','identity','split','prediction'])
def test_tamper_rejected(synthetic,tamper):
    r,_ = c.run_candidate()
    p = c.RUN_DIRECTORY / c.REPORT_FILENAME
    if tamper == 'model':
        with (c.RUN_DIRECTORY / c.MODEL_FILENAME).open('ab') as f: f.write(b'x')
    elif tamper == 'extra': (c.RUN_DIRECTORY/'unexpected').write_text('x')
    elif tamper == 'report': p.write_text('{}')
    else:
        if tamper == 'identity': r['candidate_id'] = '0'*64
        else:
            if tamper == 'split': r['split_contract']['fit_rows'] += 1
            if tamper == 'prediction': r['training_score']['raw_sha256'] = '0'*64
            r.pop('candidate_id'); r['candidate_id'] = c.decision.identity(r)
        p.write_text(json.dumps(r))
    files = {p.name:p.read_bytes() for p in c.RUN_DIRECTORY.iterdir()}
    with pytest.raises((ValueError,KeyError)): c.run_candidate(verify_only=True)
    assert files == {p.name:p.read_bytes() for p in c.RUN_DIRECTORY.iterdir()}


def test_changed_source(synthetic,monkeypatch):
    c.run_candidate()
    monkeypatch.setattr(c,'source_context',lambda: {**synthetic[3], 'changed': True})
    with pytest.raises(ValueError,match='provenance'): c.run_candidate()


def test_source_changes_during_creation(synthetic,monkeypatch):
    context = synthetic[3]
    with patch.object(c,'source_context',side_effect=[context,{**context,'changed':True}]):
        with pytest.raises(ValueError,match='Source changed'): c.run_candidate()
    assert not c.RUN_DIRECTORY.exists()
    assert not list(c.RUN_DIRECTORY.parent.glob('.final-candidate-stage-*'))


def test_failed_reload_does_not_publish(synthetic,monkeypatch):
    monkeypatch.setattr(c,'load_candidate',lambda *a: (_ for _ in ()).throw(ValueError('bad model')))
    with pytest.raises(ValueError,match='bad model'): c.run_candidate()
    assert not c.RUN_DIRECTORY.exists()
    assert not list(c.RUN_DIRECTORY.parent.glob('.final-candidate-stage-*'))


@pytest.mark.parametrize('path',['data/supervised-v1/test/test_supervised.parquet',
    'data/supervised-v1/validation/validation_supervised.parquet','raw/candles_2026-07.parquet',
    'raw/candles_2026-04.parquet'])
def test_guard(path):
    with pytest.raises(AssertionError): cli.guard_path(path)


def test_cli_display(synthetic,capsys):
    r,s = c.run_candidate()
    cli.print_report(r,s)
    output = capsys.readouterr().out
    assert r['candidate_id'] in output and 'PHASE 3.8A: PASSED' in output
    assert 'In-sample diagnostics only' in output


def test_policy():
    for key in ('reserve_used_for_fitting','reserve_scored','external_validation_scored',
                'test_partition_used','calibration_fitted','final_model_selected','threshold_selected'):
        assert c.POLICY[key] is False
    assert c.POLICY['sample_weight'] is None


@pytest.fixture
def provenance(monkeypatch,tmp_path):
    contract = {'selected_subset':'all_features','configuration_name':'fast',
                'feature_columns':list(c.search.MODEL_FEATURE_COLUMNS),'feature_dtype':'float64',
                'class_ids':[0,1,2],'class_names':['DOWN','NEUTRAL','UP'],'sample_weight':None,
                'dataset_id':c.search.EXPECTED_DATASET_ID,'model_parameters':c.search.configurations()['fast']}
    contract_id = c.decision.identity(contract)
    monkeypatch.setattr(c,'CONTRACT_ID',contract_id)
    parent = {'decision_id':c.DECISION_ID,'feature_contract_id':contract_id,
              'feature_contract':contract,'source_context':{'synthetic':True}}
    live = {'dataset_id':c.search.EXPECTED_DATASET_ID,'synthetic':True}
    monkeypatch.setattr(c,'BACKEND',tmp_path)
    for name in (c.decision.REPORT_PATH,*c.IMPLEMENTATIONS):
        path=tmp_path/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(b'fixture')
    monkeypatch.setattr(c.decision,'run_decision',lambda **kw: (parent,'VERIFIED'))
    monkeypatch.setattr(c.search,'source_context',lambda:live)
    monkeypatch.setattr(c.decision,'read_verified',lambda *args: ({'source_context':dict(live)},None))
    return parent,live


def test_source_context(provenance):
    parent,live = provenance
    result = c.source_context()
    assert result['feature_contract'] == parent['feature_contract']
    assert result['training_source_context'] == live
    assert set(result['implementation_fingerprints']) == set(c.IMPLEMENTATIONS)


@pytest.mark.parametrize('problem',['decision_id','contract_id','live_context'])
def test_unapproved_source_context(provenance,monkeypatch,problem):
    parent,live = provenance
    if problem == 'decision_id': parent['decision_id'] = '0'*64
    if problem == 'contract_id': parent['feature_contract_id'] = '0'*64
    if problem == 'live_context':
        monkeypatch.setattr(c.decision,'read_verified',lambda *args: ({'source_context':{}},None))
    with pytest.raises(ValueError): c.source_context()
