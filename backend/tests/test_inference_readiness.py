"""Synthetic native models only; no historical data or production model required."""
import copy
import json
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBClassifier, Booster

from ml.modeling import inference as inf
from ml.modeling import inference_readiness as r
from ml.modeling import explore_inference_readiness as cli
from ml.modeling import final_model as b
from ml.modeling import candidate_calibration as c
from ml.modeling import xgboost_initial as initial
from ml.modeling import candidate_comparison as comparison
from ml.modeling.explore_calibration import guard_path


@pytest.fixture(scope='module')
def native(tmp_path_factory):
    path=tmp_path_factory.mktemp('native')
    columns=list(c.search.MODEL_FEATURE_COLUMNS)
    params=c.search.configurations()['fast']
    X=pd.DataFrame(np.random.default_rng(42).normal(size=(90,28)),columns=columns)
    y=pd.Series(np.arange(90)%3,dtype='int8')
    X.iloc[:,0]+=y.to_numpy()
    model=XGBClassifier(**params).fit(X,y)
    model.save_model(path/'model.ubj')
    fp=b.fingerprint((path/'model.ubj').read_bytes())
    feature={'feature_columns':columns,'feature_count':28,'feature_dtype':'float64',
             'class_ids':[0,1,2],'class_names':['DOWN','NEUTRAL','UP'],'selected_subset':'all_features',
             'configuration_name':'fast','sample_weight':None,'model_parameters':params,'dataset_id':'synthetic'}
    contract={'feature_contract_id':b.identity(feature),'feature_contract':feature,'model_fingerprint':fp,
              'model_format':'ubj','probability_variant':'raw','temperature_scaling_enabled':False,
              'effective_temperature':None,'weight_correction_enabled':False,'trading_thresholds':None,
              'probability_normalization':{'implementation':'ml.modeling.xgboost_initial.prepare_probabilities',
                   'raw_row_sum_atol':1e-6,'normalized_row_sum_atol':1e-12,'output_dtype':'float64'},
              'prediction':{'implementation':'predict_proba','validate_features':True,'iteration_range':[0,100],
                            'tie_break_class_ids':[1,0,2]}}
    manifest={'version':'final-model-v1','status':'PASSED','model_filename':'model.ubj','model_fingerprint':fp,
              'inference_contract':contract,'inference_contract_id':b.identity(contract),
              'model_structure':inf.validate_structure(model,columns,params),
              'policy':{'test_partition_used':False,'trading_approved':False}}
    # Independent reference uses the old native prediction call, not the new interface.
    X=X.iloc[:30].copy(); y=y.iloc[:30].copy()
    opens=pd.date_range('2026-04-30 23:50',periods=len(X),freq='min',tz='UTC').as_unit('us')
    t=pd.DataFrame({'open_time':opens,'prediction_time':opens+pd.Timedelta(minutes=1),
                    'target_time':opens+pd.Timedelta(minutes=16)}).astype('datetime64[us, UTC]')
    p,_=initial.prepare_probabilities(model.predict_proba(X,validate_features=True,iteration_range=(0,100)),len(X))
    months=t.open_time.dt.strftime('%Y-%m')
    spec={'start':t.open_time.iloc[0].strftime('%Y-%m-%d %H:%M:%S'),
          'end':t.target_time.iloc[-1].strftime('%Y-%m-%d %H:%M:%S'),'rows':len(y),
          'class_counts':[int((y==i).sum()) for i in range(3)],'labels_sha256':initial.array_sha256(y.to_numpy()),
          'month_counts':months.value_counts().to_dict()}
    meta={'observations':len(y),'class_counts':spec['class_counts'],'month_counts':spec['month_counts'],
          'first_open':t.open_time.iloc[0].isoformat(),'last_open':t.open_time.iloc[-1].isoformat(),
          'last_target':t.target_time.iloc[-1].isoformat(),'labels_sha256':spec['labels_sha256'],
          'features_sha256':initial.array_sha256(X.to_numpy())}
    sections={}
    for period in ['overall',*spec['month_counts']]:
        mask=np.ones(len(y),dtype=bool) if period=='overall' else np.asarray(months==period)
        score=comparison.summarize(y.iloc[mask],p[mask])
        sections[period]={'raw':b.metrics(score),'raw_probabilities_sha256':score['probabilities_sha256'],
                          'predictions_sha256':score['predictions_sha256'],'directional_outcomes':score['directional_outcomes']}
    manifest['development_evidence']={'validation':{'partition':meta,'comparisons':sections}}
    manifest['model_id']=b.identity(manifest)
    (path/'model_manifest.json').write_bytes(b.canonical(manifest))
    return path,manifest,X,y,t,spec,p


@pytest.fixture
def fixture(native,monkeypatch,tmp_path):
    path,manifest,X,y,t,spec,p=native
    folder=tmp_path/b.DIRECTORY; folder.mkdir(parents=True)
    for file in path.iterdir(): (folder/file.name).write_bytes(file.read_bytes())
    monkeypatch.setattr(inf,'MODEL_ID',manifest['model_id'])
    monkeypatch.setattr(inf,'INFERENCE_CONTRACT_ID',manifest['inference_contract_id'])
    monkeypatch.setattr(inf,'FEATURE_CONTRACT_ID',manifest['inference_contract']['feature_contract_id'])
    monkeypatch.setattr(inf,'MODEL_FP',manifest['model_fingerprint'])
    monkeypatch.setattr(c,'PARTITIONS',{'validation':spec})
    monkeypatch.setattr(r,'BACKEND',tmp_path)
    monkeypatch.setattr(r,'CHUNK_SIZE',7)
    context={'model_id':manifest['model_id'],'inference_contract_id':manifest['inference_contract_id'],
             'model_fingerprint':manifest['model_fingerprint']}
    monkeypatch.setattr(r,'snapshot',lambda:(manifest,context))
    monkeypatch.setattr(c,'load_validation',lambda:(X.copy(),y.copy(),t.copy()))
    return folder,manifest,X.copy(),y.copy(),t.copy(),p.copy()


def test_production_pins():
    assert inf.MODEL_ID=='a2ee1a0e36ee9ac23d9fe6dc47555250f428c6a00e5c664ad41ac6271d7539e1'
    assert inf.INFERENCE_CONTRACT_ID=='6007512734f8c95b3b36533f66072b345ea78a079b4db5ea3eaf0e9c18bea236'
    assert inf.MODEL_FP['bytes']==505690 and r.POLICY['test_partition_used'] is False
    assert c.PARTITIONS['validation']['rows']==131025


def test_native_batch(fixture):
    folder,_,X,_,_,p=fixture
    engine=inf.InferenceEngine.load(folder)
    X.index=pd.RangeIndex(100,130)
    out=engine.predict_batch(X)
    np.testing.assert_array_equal(out[list(inf.PROBABILITY_COLUMNS)].to_numpy(),p)
    assert out.index.equals(X.index) and tuple(out.columns)==inf.OUTPUT_COLUMNS
    assert engine.feature_columns==tuple(X.columns)
    assert r.check_outputs(out,X.index)<=1e-12


def test_single(fixture):
    folder,_,X,_,_,_=fixture
    e=inf.InferenceEngine.load(folder)
    out=e.predict_one(X.iloc[0]); expected=e.predict_batch(X.iloc[:1]).iloc[0]
    assert type(out['predicted_class_id']) is int and type(out['p_down']) is float
    assert json.loads(json.dumps(out))==out
    assert out['predicted_class']==expected.predicted_class
    assert math.isclose(out['p_down'],expected.p_down,abs_tol=1e-7)


@pytest.mark.parametrize('case',['empty','missing','extra','reordered','duplicate_column','float32','integer','object','nullable','nan','inf','duplicate_index','array','series'])
def test_invalid_features(fixture,case):
    folder,_,X,*_=fixture
    e=inf.InferenceEngine.load(folder)
    if case=='empty': X=X.iloc[:0]
    elif case=='missing': X=X.iloc[:,:-1]
    elif case=='extra': X=X.assign(extra=0.)
    elif case=='reordered': X=X.iloc[:,::-1]
    elif case=='duplicate_column': X.columns=[X.columns[1],*X.columns[1:]]
    elif case=='float32': X=X.astype('float32')
    elif case=='integer': X=X.astype('int64')
    elif case=='object': X=X.astype('object')
    elif case=='nullable': X=X.astype('Float64')
    elif case=='nan': X.iloc[0,0]=np.nan
    elif case=='inf': X.iloc[0,0]=np.inf
    elif case=='duplicate_index': X.index=[0]*len(X)
    elif case=='array': X=X.to_numpy()
    else: X=X.iloc[0]
    with pytest.raises(ValueError): e.predict_batch(X)


@pytest.mark.parametrize('case',['array','reorder','float32','missing'])
def test_invalid_single(fixture,case):
    folder,_,X,*_=fixture; row=X.iloc[0]
    if case=='array': row=row.to_numpy()
    elif case=='reorder': row=row.iloc[::-1]
    elif case=='float32': row=row.astype('float32')
    else: row=row.iloc[:-1]
    with pytest.raises(ValueError): inf.InferenceEngine.load(folder).predict_one(row)


def test_ties_and_zero_movement():
    p=np.array([[.5,0,.5],[.25,.5,.25],[1/3,1/3,1/3],[0,1,0],[.1,.1,.8]])
    out=inf.probability_output(p,pd.RangeIndex(5))
    assert out.predicted_class_id.tolist()==[0,1,1,1,2]
    assert out.p_up_given_movement.iloc[3]==.5 and out.p_movement.iloc[3]==0
    assert out.p_up_given_movement.iloc[4]==.8/.9


@pytest.mark.parametrize('case',['model','manifest','rehashed','extra','missing'])
def test_bundle_tamper(fixture,case):
    folder,manifest,*_=fixture
    if case=='model': (folder/'model.ubj').write_bytes(b'changed')
    elif case=='manifest': (folder/'model_manifest.json').write_bytes(b'{}')
    elif case=='rehashed':
        m=copy.deepcopy(manifest);m.pop('model_id');m['policy']['trading_approved']=True;m['model_id']=b.identity(m)
        (folder/'model_manifest.json').write_bytes(b.canonical(m))
    elif case=='extra': (folder/'extra').write_text('unexpected')
    else: (folder/'model.ubj').unlink()
    with pytest.raises(ValueError): inf.InferenceEngine.load(folder)


def test_lifecycle(fixture):
    folder,_,X,*_=fixture; original={p.name:p.read_bytes() for p in folder.iterdir()}
    report,status=r.run_readiness(); assert status=='CREATED'
    path=r.BACKEND/r.REPORT_PATH; raw=path.read_bytes()
    assert r.run_readiness()==(report,'REUSED')
    assert r.run_readiness(verify_only=True)==(report,'VERIFIED')
    assert path.read_bytes()==raw and {p.name:p.read_bytes() for p in folder.iterdir()}==original
    assert report['replay']['repeat_full_batch_exact'] and report['replay']['chunked']['batches']==5
    assert report['replay']['sections']['overall']['observations']==len(X)
    assert len(report['replay']['sections'])==3


def test_missing_verify(fixture):
    with pytest.raises(FileNotFoundError): r.run_readiness(verify_only=True)


@pytest.mark.parametrize('case',['features','labels','timestamps','probability_hash','prediction_hash','metrics','outcomes'])
def test_replay_reject(fixture,case):
    folder,manifest,X,y,t,_=fixture; m=copy.deepcopy(manifest)
    row=m['development_evidence']['validation']['comparisons']['overall']
    if case=='features': X.iloc[0,0]+=1
    elif case=='labels': y.iloc[0]=2
    elif case=='timestamps': t.loc[0,'target_time']+=pd.Timedelta(minutes=1)
    elif case=='probability_hash': row['raw_probabilities_sha256']='wrong'
    elif case=='prediction_hash': row['predictions_sha256']='wrong'
    elif case=='metrics': row['raw']['log_loss']+=.1
    else: row['directional_outcomes']['count']+=1
    with pytest.raises(ValueError): r.replay(inf.InferenceEngine.load(folder),X,y,t,m)


def test_changed_source(fixture,monkeypatch):
    _,m,*_=fixture
    snapshots=iter([(m,{'x':1}),(m,{'x':2})])
    monkeypatch.setattr(r,'snapshot',lambda:next(snapshots))
    with pytest.raises(ValueError,match='Source changed'): r.run_readiness()
    assert not (r.BACKEND/r.REPORT_PATH).exists()


def test_report_tamper(fixture):
    r.run_readiness(); path=r.BACKEND/r.REPORT_PATH
    report=json.loads(path.read_bytes());report.pop('readiness_id');report['policy']['trading_approved']=True
    report['readiness_id']=b.identity(report);path.write_bytes(b.canonical(report));raw=path.read_bytes()
    with pytest.raises(ValueError): r.run_readiness(verify_only=True)
    assert path.read_bytes()==raw


@pytest.mark.parametrize('action',['fit','update','boost','temperature','sealed'])
def test_protection(fixture,monkeypatch,action):
    def forbidden():
        if action=='fit': XGBClassifier().fit(None,None)
        elif action=='update': Booster().update(None,0)
        elif action=='boost': Booster().boost(None,0,None,None)
        elif action=='temperature': r.cal.fit_temperature(None,None)
        else: pd.read_parquet('data/supervised-v1/test/test_supervised.parquet')
    monkeypatch.setattr(c,'load_validation',forbidden)
    with pytest.raises(AssertionError): r.run_readiness()
    assert not (r.BACKEND/r.REPORT_PATH).exists()


def test_no_dataset_needed_for_inference(fixture,monkeypatch):
    folder,_,X,*_=fixture
    monkeypatch.setattr(c,'load_validation',lambda:pytest.fail('data access'))
    with patch.object(XGBClassifier,'fit',side_effect=AssertionError('fit')):
        e=inf.InferenceEngine.load(folder); e.predict_batch(X); e.predict_one(X.iloc[0])


def test_differences_reject(fixture):
    folder,_,X,*_=fixture; out=inf.InferenceEngine.load(folder).predict_batch(X)
    changed=out.copy(); changed.loc[0,'p_down']+=.001
    with pytest.raises(ValueError,match='numerical inconsistency'): r.differences(out,changed)
    changed=out.copy(); changed.loc[0,'predicted_class_id']=int((int(out.loc[0,'predicted_class_id'])+1)%3)
    with pytest.raises(ValueError,match='class or index'): r.differences(out,changed)


def test_cli(fixture,capsys):
    cli.print_report(*r.run_readiness()); text=capsys.readouterr().out
    assert 'PHASE 3.8D: PASSED' in text and 'EXACT MATCH' in text


@pytest.mark.parametrize('path',['data/candles_2026-07.parquet','data/supervised-v1/test/supervised_manifest.json','data/test_supervised.parquet'])
def test_guard(path):
    with pytest.raises(AssertionError): guard_path(path)
