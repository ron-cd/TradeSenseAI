"""Synthetic byte artifacts only: no trained model or market data needed."""
import ast
import copy
import json
from pathlib import Path

import pytest
from ml.modeling import final_model as f
from ml.modeling import explore_final_model as cli


def write(root,name,data):
    p=root/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_bytes(data); return p


def report(root,name,key,body,monkeypatch,constant):
    body=dict(body); body[key]=f.identity(body)
    monkeypatch.setattr(f,constant,body[key])
    p=write(root,name,json.dumps(body).encode()); return body,f.fingerprint(p.read_bytes())


def row(n,scaled):
    return {'metrics':{'observations':n,'log_loss':.4+scaled*.01,'multiclass_brier_score':.2+scaled*.01,
                       'confusion_matrix':[[1,0,0],[0,n-2,0],[0,0,1]]},
            'top_label':{'ece':.01+scaled*.01},'classwise_ece_mean':.02+scaled*.01,
            'directional_sign_auc':.52,'movement_detection':{'roc_auc':.78,'average_precision':.3},
            'predictions_sha256':'a'*64,'probabilities_sha256':('c' if scaled else 'b')*64,
            'directional_outcomes':{'correct_direction':2,'opposite_direction':0,'actual_neutral':0,'count':2}}


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    model=b'synthetic opaque UBJ bytes, not a real model'; monkeypatch.setattr(f,'MODEL_FP',f.fingerprint(model))
    write(tmp_path,f.CANDIDATE_MODEL,model)
    for name in f.IMPLEMENTATIONS: write(tmp_path,name,b'# synthetic source\n')
    src='ml/modeling/older.py'; sp=write(tmp_path,src,b'# older source\r\n')
    fps={src:f.fingerprint(sp.read_bytes())}
    contract={'dataset_id':f.DATASET_ID,'selected_subset':'all_features','configuration_name':'fast',
              'sample_weight':None,'feature_dtype':'float64','feature_count':28,'feature_columns':[f'f{i}' for i in range(28)],
              'class_ids':[0,1,2],'class_names':f.NAMES,'model_parameters':{'n_estimators':100,'learning_rate':.1,'objective':'multi:softprob','num_class':3}}
    monkeypatch.setattr(f,'CONTRACT_ID',f.identity(contract))
    d={'parent_fingerprints':{},'approved_source_fingerprints':fps,'implementation_fingerprints':{},
       'inherited_modeling_environment':{},'inherited_registry_fingerprint':{},'inherited_training_manifest_id':'train'}
    decision,df=report(tmp_path,f.DECISION_PATH,'decision_id',{'status':'PASSED','source_context':d,'feature_contract':contract,'feature_contract_id':f.CONTRACT_ID},monkeypatch,'DECISION_ID')
    c={'decision_id':f.DECISION_ID,'decision_report_fingerprint':df,'decision_source_context':d,
       'feature_contract':contract,'feature_contract_id':f.CONTRACT_ID,
       'training_source_context':{'approved_source_fingerprints':fps,'implementation_fingerprints':{}},'implementation_fingerprints':{}}
    candidate,cf=report(tmp_path,f.CANDIDATE_PATH,'candidate_id',{'status':'PASSED','source_context':c,
       'model_filename':'candidate.ubj','model_fingerprint':f.MODEL_FP,'model_structure':{'objective':'multi:softprob','class_ids':[0,1,2],'feature_columns':contract['feature_columns'],'boosting_rounds':100,'tree_count':300},
       'recorded_base_model_fits':1,'split_contract':{},'policy':{'test_partition_used':False}},monkeypatch,'CANDIDATE_ID')
    k={'candidate_id':f.CANDIDATE_ID,'candidate_report_fingerprint':cf,'candidate_source_context':c,
       'model_fingerprint':f.MODEL_FP,'validation_manifest_id':'val','implementation_fingerprints':{}}
    parts={}
    for name,counts in [('calibration',{'2026-01':44640,'2026-02':40320,'2026-03':44625}),('validation',{'2026-04':43200,'2026-05':44640,'2026-06':43185})]:
        n=sum(counts.values());results={v:{'overall':row(n,s),'months':{m:row(c,s) for m,c in counts.items()}} for v,s in [('raw',0),('temperature_scaled',1)]}
        delta={m:f.metrics(row(n,1))[m]-v for m,v in f.metrics(row(n,0)).items()}
        parts[name]={'partition':{'observations':n,'month_counts':counts},'results':results,'deltas':{'overall':delta,'months':{m:delta for m in counts}}}
    calibration,kf=report(tmp_path,f.CALIBRATION_PATH,'calibration_id',{'status':'PASSED','source_context':k,'feature_columns':contract['feature_columns'],'class_names':f.NAMES,
      'recorded_base_model_fits':0,'recorded_temperature_fits':1,'temperature_fit':{'temperature':1.04},'partitions':parts,
      'policy':{'test_partition_used':False,'final_variant_selected':False,'external_validation_used_for_calibration_fit':False}},monkeypatch,'CALIBRATION_ID')
    return tmp_path


def test_lifecycle(workspace):
    first,status=f.run_final_model(backend=workspace);assert status=='CREATED'
    path=workspace/f.DIRECTORY; before={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in path.iterdir()}
    assert (path/f.MODEL_FILENAME).read_bytes()==(workspace/f.CANDIDATE_MODEL).read_bytes()
    assert f.run_final_model(backend=workspace)==(first,'REUSED')
    assert f.run_final_model(backend=workspace,verify_only=True)==(first,'VERIFIED')
    assert before=={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in path.iterdir()}
    assert f.identity(first['inference_contract'])==first['inference_contract_id']
    body=dict(first); assert body.pop('model_id')==f.identity(body)
    assert first['inference_contract']['temperature_scaling_enabled'] is False
    assert first['policy']['model_fits']==first['policy']['calibrator_fits']==0


def test_missing_verify(workspace):
    with pytest.raises(FileNotFoundError): f.run_final_model(backend=workspace,verify_only=True)
    assert not (workspace/f.DIRECTORY).exists()


@pytest.mark.parametrize('name',[f.CANDIDATE_PATH,f.CALIBRATION_PATH,f.DECISION_PATH,f.CANDIDATE_MODEL,'ml/modeling/older.py'])
def test_changed_parent(workspace,name):
    p=workspace/name;p.write_bytes(p.read_bytes()+b'x')
    with pytest.raises(ValueError): f.run_final_model(backend=workspace)
    assert not (workspace/f.DIRECTORY).exists()


@pytest.mark.parametrize('case',['model','manifest','rehashed','extra','missing'])
def test_bundle_tampering(workspace,case):
    f.run_final_model(backend=workspace);p=workspace/f.DIRECTORY
    manifest=p/f.MANIFEST_FILENAME
    if case=='model': (p/f.MODEL_FILENAME).write_bytes(b'changed')
    elif case=='manifest': manifest.write_bytes(b'{}')
    elif case=='rehashed':
        r=json.loads(manifest.read_bytes());r.pop('model_id');r['policy']['trading_approved']=True;r['model_id']=f.identity(r);manifest.write_bytes(f.canonical(r))
    elif case=='extra': (p/'extra.txt').write_text('extra')
    else: (p/f.MODEL_FILENAME).unlink()
    before={x.name:x.read_bytes() for x in p.iterdir()}
    with pytest.raises(ValueError): f.run_final_model(backend=workspace)
    assert before=={x.name:x.read_bytes() for x in p.iterdir()}


@pytest.mark.parametrize('name',['data/test.parquet','../outside.py','/absolute.py','ml/modeling/../bad.py','C:/x.py','reports/modeling-v1/test/test.parquet','ml/modeling/x.txt','ml\\modeling\\x.py'])
def test_forbidden_paths(workspace,name):
    with pytest.raises(ValueError): f.safe_path(workspace,name)


@pytest.mark.parametrize('raw',[b'{"a":1,"a":2}',b'{"a":NaN}',b'[]',b'{"a":Infinity}'])
def test_strict_json(raw):
    with pytest.raises(ValueError): f.parse(raw)


@pytest.mark.parametrize('case',['delta','predictions','observations','selection'])
def test_evidence(workspace,case):
    cal=f.parse((workspace/f.CALIBRATION_PATH).read_bytes());part=cal['partitions']['validation'];s=part['results']['temperature_scaled']['overall']
    if case=='delta': part['deltas']['overall']['log_loss']=10
    elif case=='predictions': s['predictions_sha256']='wrong'
    elif case=='observations': s['metrics']['observations']=1
    else:
        s['metrics']['log_loss']=.3;part['deltas']['overall']['log_loss']=.3-.4
    with pytest.raises(ValueError): f.evidence(cal)


def test_source_changes_during_publish(workspace,monkeypatch):
    real=f.source_context; calls=[]
    def changed(root):
        result=real(root);calls.append(1)
        if len(calls)==2: raise ValueError('changed')
        return result
    monkeypatch.setattr(f,'source_context',changed)
    with pytest.raises(ValueError): f.run_final_model(backend=workspace)
    assert not (workspace/f.DIRECTORY).exists()
    assert not list((workspace/f.ROOT).glob('.final-model-*'))


def test_lock(workspace):
    lock=workspace/f.ROOT/'.final-model-v1.lock';lock.mkdir()
    with pytest.raises(FileExistsError): f.run_final_model(backend=workspace)
    assert lock.is_dir()


def test_imports():
    for module in (f,cli):
        tree=ast.parse(Path(module.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): assert all(a.name.split('.')[0] not in {'xgboost','numpy','pandas','sklearn','pyarrow'} for a in node.names)
            elif isinstance(node,ast.ImportFrom): assert not (node.module or '').startswith(('ml.preprocessing','xgboost','numpy','pandas','sklearn','pyarrow'))


def test_cli(workspace,monkeypatch,capsys):
    monkeypatch.setattr(f,'BACKEND',workspace);monkeypatch.setattr('sys.argv',['cli'])
    cli.main();assert 'PHASE 3.8C: PASSED' in capsys.readouterr().out
