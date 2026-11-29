"""Synthetic tests: no historical dataset or saved classifier is required."""
import copy
import json
from pathlib import Path
from statistics import mean

import pytest

from ml.modeling import feature_subset_decision as d
from ml.modeling import explore_feature_subset_decision as cli


def make_score(index):
    matrix = [[2, 1, 0], [1, 5, 1], [0, 1, 2]]
    p = [2/3, 5/7, 2/3]
    m = {'observations':13, 'correct_predictions':9, 'accuracy':9/13,
         'balanced_accuracy':mean(p), 'macro_recall':mean(p), 'macro_precision':mean(p),
         'macro_f1':mean(p), 'weighted_f1':9/13, 'directional_macro_f1':2/3,
         'directional_prediction_rate':6/13, 'probabilities_available':True,
         'confusion_matrix':matrix, 'log_loss':0.4+index/100,
         'multiclass_brier_score':0.3+index/100,
         'per_class':{k:{'class_id':j,'precision':p[j],'recall':p[j],'f1':p[j],
                         'support':[3,7,3][j], 'predicted_count':[3,7,3][j]}
                      for j,k in enumerate(('DOWN','NEUTRAL','UP'))}}
    return {'metrics':m, 'sign_auc':0.6-index/100, 'movement_auc':0.8-index/100,
            'movement_ap':0.5-index/100, 'movement_prevalence':6/13}


def save(root, path, obj):
    p = root / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(json.dumps(obj, indent=2, allow_nan=False).encode('utf-8'))
    return d.fingerprint(p.read_bytes())


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    # Deliberately small synthetic supports; only production identifiers and counts
    # are patched in tests. The real workflow has no test-mode identity bypass.
    monkeypatch.setattr(d, 'COUNTS', ((20,13),(33,13),(46,13)))
    features = ['atr_14_relative']+[f'f{i}' for i in range(27)]
    groups = {'volatility':features[:4], 'trend':features[4:12], 'momentum':features[12:18],
              'volume_order_flow':features[18:21], 'candlestick':features[21:24], 'returns':features[24:28]}
    subsets = {d.REFERENCE:features, **{f'without_{k}':[f for f in features if f not in v] for k,v in groups.items()},
               'without_atr':features[1:], 'atr_only':features[:1]}
    folds = {f:{'fit_rows':nf,'score_rows':ns,'fit_last_target':'boundary','score_first_open':'boundary',
                'fit_class_counts':[1,nf-2,1], 'score_class_counts':[3,7,3]}
             for f,(nf,ns) in zip(d.FOLDS,d.COUNTS)}
    params = {'n_estimators':100,'learning_rate':0.1,'max_depth':4,'objective':'multi:softprob','num_class':3,'n_jobs':1}
    policy = {k:False for k in ('early_stopping','external_validation_scored','test_partition_used','calibration_fitted',
                                'final_model_fitted','threshold_selected','feature_subset_selected')}
    policy.update(sample_weight=None,fit_partition='training_only',aggregation='equal_fold_mean',temporary_feature_ablation=True)
    results = {n:{f:make_score(j) for f in d.FOLDS} for j,n in enumerate(d.CANDIDATES)}
    summary = {}
    for n in d.CANDIDATES:
        v = {k:results[n][d.FOLDS[0]].get(k,results[n][d.FOLDS[0]]['metrics'].get(k)) for k in d.MEASURES}
        ref = {k:results[d.REFERENCE][d.FOLDS[0]].get(k,results[d.REFERENCE][d.FOLDS[0]]['metrics'].get(k)) for k in d.MEASURES}
        delta = {k:v[k]-ref[k] for k in v}
        summary[n] = {'mean_metrics':v,'minimum_sign_auc':v['sign_auc'],
                      'fold_deltas':{f:dict(delta) for f in d.FOLDS},'mean_deltas':delta,
                      'sign_auc_improved_folds':0,'sign_auc_worst_delta':delta['sign_auc'],
                      'directional_outcomes':{'correct_direction':12,'opposite_direction':0,'actual_neutral':6}}
    # Source files are opaque bytes: no module importing or UBJ deserialization.
    source = 'ml/modeling/approved.py'
    source_path = tmp_path/source
    source_path.parent.mkdir(parents=True)
    source_path.write_bytes(b'# approved\n')
    for name in d.IMPLEMENTATIONS:
        (tmp_path/name).write_bytes(b'# new implementation fixture\n')
    assessment_fp = save(tmp_path,d.ASSESSMENT_PATH,{'synthetic':True})
    sc = {'dataset_id':d.DATASET_ID,'assessment_id':d.ASSESSMENT_ID,'assessment_fingerprint':assessment_fp,
          'approved_source_fingerprints':{source:d.fingerprint(source_path.read_bytes())},
          'implementation_fingerprints':{},'registry_fingerprint':{},'training_manifest_id':'synthetic','environment':{}}
    s = {'status':'PASSED','source_context':sc,'selected_configuration':'fast','configurations':{'fast':params},
         'feature_columns':features,'folds':folds,'results':{'fast':results[d.REFERENCE]},'fit_count':18,'policy':policy}
    s['search_id'] = d.identity(s)
    sfp = save(tmp_path,d.PARENTS['search'][0],s)
    ic = {'search_id':s['search_id'],'search_report_fingerprint':sfp,'search_source_context':sc,'implementation_fingerprints':{}}
    i = {'status':'PASSED','source_context':ic,'configuration':params,'feature_columns':features,'groups':groups,
         'folds':folds,'results':{f:{'score':results[d.REFERENCE][f]} for f in d.FOLDS},'fit_count':3,'policy':policy,
         'summary':{'synthetic':True}}
    i['importance_id'] = d.identity(i)
    ifp = save(tmp_path,d.PARENTS['importance'][0],i)
    ac = {'search_id':s['search_id'],'importance_id':i['importance_id'],'importance_report_fingerprint':ifp,
          'importance_source_context':ic,'implementation_fingerprints':{}}
    a = {'status':'PASSED','source_context':ac,'configuration':params,'feature_columns':features,'groups':groups,
         'feature_subsets':subsets,'folds':folds,'policy':policy,'fit_count':27,'metric_directions':d.MEASURES,
         'results':results,'summary':summary}
    a['ablation_id'] = d.identity(a)
    save(tmp_path,d.PARENTS['ablation'][0],a)
    reports = {'search':s,'importance':i,'ablation':a}
    monkeypatch.setattr(d,'PARENTS',{k:(v[0],v[1],reports[k][v[1]]) for k,v in d.PARENTS.items()})
    return tmp_path, reports


def test_canonical_order():
    assert d.identity({'a':1,'b':2}) == d.identity({'b':2,'a':1})


@pytest.mark.parametrize('raw',[b'{"a":1,"a":2}', b'{"a":NaN}', b'[]'])
def test_invalid_json(raw):
    with pytest.raises(ValueError):
        d.parse(raw)


@pytest.mark.parametrize('name',['../foo.py','/tmp/foo.py','data/test/test_supervised.parquet',
                                 'reports/modeling-v1/x/test.parquet','ml/preprocessing/loader.py','C:/x.py'])
def test_forbidden_path(tmp_path,name):
    with pytest.raises(ValueError):
        d.safe_path(tmp_path,name)


def test_duplicate_conflicting_fingerprint():
    with pytest.raises(ValueError,match='Conflicting'):
        d.merge_fingerprints({'x':d.fingerprint(b'a')},{'x':d.fingerprint(b'b')})


def test_load_parent_lineage(fixture):
    root, reports = fixture
    actual, ctx = d.load_parents(root)
    assert actual == reports
    assert ctx['parent_ids']['ablation'] == reports['ablation']['ablation_id']


def test_report_contract(fixture):
    root, _ = fixture
    report,status = d.run_decision(backend=root)
    assert status == 'CREATED'
    assert report['feature_contract']['feature_count'] == 28
    assert report['feature_contract']['feature_columns'] == report['feature_subsets']['all_features']
    assert report['feature_contract_id'] == d.identity(report['feature_contract'])
    payload = dict(report)
    assert payload.pop('decision_id') == d.identity(payload)
    assert report['policy']['model_fits'] == report['policy']['calibrator_fits'] == 0
    assert not report['policy']['market_data_loaded']
    assert report['decision']['selection_timing'] == 'post_ablation_development_review'


def test_immutable_lifecycle(fixture):
    root,_ = fixture
    report,status = d.run_decision(backend=root)
    path = root/d.REPORT_PATH
    before = path.read_bytes(),path.stat().st_mtime_ns
    assert d.run_decision(backend=root) == (report,'REUSED')
    assert d.run_decision(backend=root,verify_only=True) == (report,'VERIFIED')
    assert before == (path.read_bytes(),path.stat().st_mtime_ns)


def test_missing_verify(fixture):
    with pytest.raises(FileNotFoundError):
        d.run_decision(backend=fixture[0],verify_only=True)


def test_tampered_output_not_overwritten(fixture):
    root,_ = fixture
    d.run_decision(backend=root)
    path = root/d.REPORT_PATH
    path.write_bytes(b'{"tampered":true}')
    with pytest.raises(ValueError,match='not overwritten'):
        d.run_decision(backend=root,verify_only=True)
    assert path.read_bytes() == b'{"tampered":true}'


def test_wrong_parent_id(fixture):
    root,reports = fixture
    a = copy.deepcopy(reports['ablation'])
    a['status']='OTHER'
    save(root,d.PARENTS['ablation'][0],a)
    with pytest.raises(ValueError,match='Unapproved'):
        d.run_decision(backend=root)
    assert not (root/d.REPORT_PATH).exists()


def test_changed_source(fixture):
    root,_=fixture
    (root/'ml/modeling/approved.py').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Approved source changed'):
        d.run_decision(backend=root)


def test_changed_parent_bytes(fixture):
    root,_=fixture
    p=root/d.PARENTS['importance'][0]
    p.write_bytes(p.read_bytes()+b'\n')
    with pytest.raises(ValueError,match='Parent byte fingerprint'):
        d.run_decision(backend=root)


def test_changed_source_during_run(fixture,monkeypatch):
    root,_=fixture
    original=d.load_parents
    count=0
    def changed(backend):
        nonlocal count
        count+=1
        r,c=original(backend)
        if count==2:
            c['implementation_fingerprints']={}
        return r,c
    monkeypatch.setattr(d,'load_parents',changed)
    with pytest.raises(ValueError,match='Source changed during'):
        d.run_decision(backend=root)
    assert not (root/d.REPORT_PATH).exists()


@pytest.mark.parametrize('field',['accuracy','directional_macro_f1','macro_precision','weighted_f1'])
def test_classification_tamper(fixture,field):
    _,reports=fixture
    a=copy.deepcopy(reports['ablation'])
    a['results']['atr_only']['fold_1']['metrics'][field]=0
    with pytest.raises(ValueError,match='Metric mismatch'):
        d.reconstruct(a)


def test_summary_tamper(fixture):
    _,reports=fixture
    a=copy.deepcopy(reports['ablation'])
    a['summary']['atr_only']['mean_metrics']['sign_auc']=1
    with pytest.raises(ValueError,match='summary differs'):
        d.reconstruct(a)


def test_subset_order_tamper(fixture):
    _,reports=fixture
    a=copy.deepcopy(reports)
    a['ablation']['feature_subsets']['without_atr'].reverse()
    with pytest.raises(ValueError,match='Feature subsets changed'):
        d.validate_contract(a)


def test_reference_tamper(fixture):
    _,reports=fixture
    a={k:copy.deepcopy(v) for k,v in reports.items()}
    a['ablation']['results']['all_features']['fold_1']['sign_auc']=0.9
    with pytest.raises(ValueError,match='reference changed'):
        d.validate_contract(a)


def test_forbidden_policy(fixture):
    _,reports=fixture
    a=copy.deepcopy(reports)
    a['ablation']['policy']['test_partition_used']=True
    with pytest.raises(ValueError,match='Parent policy changed'):
        d.validate_contract(a)


def test_cli_schema(fixture,capsys):
    report,status=d.run_decision(backend=fixture[0])
    cli.print_report(report,status)
    output=capsys.readouterr().out
    assert 'PHASE 3.7C: PASSED' in output
    assert 'Selected feature subset: all_features' in output
    assert 'No model fitting' in output


def test_no_ml_imports():
    import ast
    for module in (d,cli):
        tree=ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                assert all(a.name.split('.')[0] not in {'xgboost','numpy','pandas','pyarrow','sklearn','scipy'} for a in node.names)
            elif isinstance(node,ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in {'xgboost','numpy','pandas','pyarrow','sklearn','scipy'}
                assert not (node.module or '').startswith('ml.preprocessing')
