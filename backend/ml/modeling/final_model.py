"""Phase 3.8C: byte-preserving model packaging, not training or inference.
Only standard-library imports. No historical data or model deserialization.
Run in a trusted, single-writer workspace; application checks are not a sandbox.
"""
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path, PurePosixPath

BACKEND = Path(__file__).resolve().parents[2]
ROOT = 'reports/modeling-v1'
VERSION = 'final-model-v1'
DIRECTORY = f'{ROOT}/{VERSION}'
MODEL_FILENAME = 'model.ubj'
MANIFEST_FILENAME = 'model_manifest.json'
CANDIDATE_PATH = f'{ROOT}/final-candidate-v1/candidate_training.json'
CANDIDATE_MODEL = f'{ROOT}/final-candidate-v1/candidate.ubj'
CALIBRATION_PATH = f'{ROOT}/candidate-calibration-v1/candidate_calibration.json'
DECISION_PATH = f'{ROOT}/feature-subset-decision-v1/feature_subset_decision.json'
CANDIDATE_ID = 'c573fcc95e7d746c44e985e1bb279e48c77100f86930874628b4f0373e94cb48'
CALIBRATION_ID = '0f3416f497dc7b4c2c654fe7932170e6192374fad9af8fe5a4e33921179d2cbd'
DECISION_ID = '731f7423fce137a6b4b936e201990b7bb7a08eb0f8dd83c2076db06dac4a20e6'
CONTRACT_ID = '81cb161638e086b99645a244421a9a63229749bfe7fc602e2d682850e2c86b8c'
DATASET_ID = '3918ba0a65d9493fa07d44ff1b242932571b92425f6557ec23beb2ded4cfcd5a'
MODEL_FP = {'bytes': 505690, 'sha256': '89080a9daee3ec44756107f8752c16395cd3f641474eafbbe8ba9fcd2be55546'}
IMPLEMENTATIONS = ('ml/modeling/final_model.py', 'ml/modeling/explore_final_model.py')
PRIMARY = ('log_loss', 'multiclass_brier_score', 'top_label_ece', 'classwise_ece_mean')
NAMES = ['DOWN', 'NEUTRAL', 'UP']
POLICY = {'model_fits': 0, 'calibrator_fits': 0, 'prediction_recomputations': 0,
          'market_data_loaded': False, 'model_deserialized': False,
          'dataset_bytes_reverified': False, 'environment_reverified': False,
          'external_validation_scored': False, 'test_partition_used': False,
          'threshold_selected': False, 'final_variant_selected': True,
          'trading_approved': False, 'base_model_bytes_preserved': True}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('utf-8')


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def fingerprint(data):
    return {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}


def parse(data):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, f'Duplicate key: {key}')
            out[key] = value
        return out
    value = json.loads(data.decode('utf-8'), object_pairs_hook=pairs)
    require(type(value) is dict, 'Expected JSON object.')
    canonical(value)
    return value


def safe_path(backend, name):
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and ':' not in name and '\\' not in name,
            f'Unsafe path: {name}')
    require((len(p.parts) == 3 and p.parts[:2] == ('ml', 'modeling') and p.suffix == '.py') or
            (len(p.parts) == 4 and p.parts[:2] == ('reports', 'modeling-v1') and p.suffix in ('.json', '.ubj')),
            f'Forbidden path: {name}')
    path = backend.joinpath(*p.parts)
    require(path.resolve() == path, f'Redirected path: {name}')
    return path


def read_parent(backend, path, key, expected):
    raw = safe_path(backend, path).read_bytes()
    report = parse(raw)
    body = dict(report)
    require(body.pop(key, None) == expected == identity(body) and report['status'] == 'PASSED',
            f'Unapproved parent: {key}')
    return report, fingerprint(raw)


def merge(*groups):
    result = {}
    for group in groups:
        for name, fp in group.items():
            require(name not in result or result[name] == fp, f'Conflicting fingerprint: {name}')
            result[name] = fp
    return result


def source_context(backend):
    candidate, cf = read_parent(backend, CANDIDATE_PATH, 'candidate_id', CANDIDATE_ID)
    calibration, kf = read_parent(backend, CALIBRATION_PATH, 'calibration_id', CALIBRATION_ID)
    decision, df = read_parent(backend, DECISION_PATH, 'decision_id', DECISION_ID)
    c, k, d = candidate['source_context'], calibration['source_context'], decision['source_context']
    require(k['candidate_id'] == CANDIDATE_ID and k['candidate_report_fingerprint'] == cf
            and k['candidate_source_context'] == c, 'Candidate lineage mismatch.')
    require(c['decision_id'] == DECISION_ID and c['decision_report_fingerprint'] == df
            and c['decision_source_context'] == d, 'Decision lineage mismatch.')
    require(candidate['model_filename'] == 'candidate.ubj' and
            candidate['model_fingerprint'] == k['model_fingerprint'] == MODEL_FP, 'Model identity mismatch.')
    contract = c['feature_contract']
    require(identity(contract) == c['feature_contract_id'] == decision['feature_contract_id'] == CONTRACT_ID
            and contract == decision['feature_contract'], 'Feature contract mismatch.')
    require(contract['dataset_id'] == DATASET_ID and contract['selected_subset'] == 'all_features'
            and contract['configuration_name'] == 'fast' and contract['sample_weight'] is None
            and contract['feature_dtype'] == 'float64' and contract['feature_count'] == 28
            and len(set(contract['feature_columns'])) == len(contract['feature_columns']) == 28
            and contract['class_ids'] == [0,1,2] and contract['class_names'] == NAMES
            and calibration['feature_columns'] == contract['feature_columns']
            and calibration['class_names'] == NAMES, 'Invalid feature/class contract.')
    params = contract['model_parameters']
    structure = candidate['model_structure']
    require(params['n_estimators'] == 100 and params['learning_rate'] == .1
            and params['objective'] == 'multi:softprob' and params['num_class'] == 3
            and structure == {'objective':'multi:softprob','class_ids':[0,1,2],
                              'feature_columns':contract['feature_columns'],
                              'boosting_rounds':100,'tree_count':300}, 'Model structure mismatch.')
    require(candidate['recorded_base_model_fits'] == 1 and calibration['recorded_base_model_fits'] == 0
            and calibration['recorded_temperature_fits'] == 1, 'Parent fitting policy mismatch.')
    require(candidate['policy']['test_partition_used'] is False and
            calibration['policy']['test_partition_used'] is False and
            calibration['policy']['final_variant_selected'] is False and
            calibration['policy']['external_validation_used_for_calibration_fit'] is False,
            'Parent policy mismatch.')
    sources = merge(d['parent_fingerprints'], d['approved_source_fingerprints'],
                    d['implementation_fingerprints'], c['training_source_context']['approved_source_fingerprints'],
                    c['training_source_context']['implementation_fingerprints'],
                    c['implementation_fingerprints'], k['implementation_fingerprints'],
                    {DECISION_PATH:df, CANDIDATE_PATH:cf, CALIBRATION_PATH:kf, CANDIDATE_MODEL:MODEL_FP})
    for name, expected in sources.items():
        require(fingerprint(safe_path(backend,name).read_bytes()) == expected, f'Approved source changed: {name}')
    own = {name:fingerprint(safe_path(backend,name).read_bytes()) for name in IMPLEMENTATIONS}
    return candidate, calibration, contract, {'parent_ids':{'decision':DECISION_ID,'candidate':CANDIDATE_ID,
            'calibration':CALIBRATION_ID}, 'feature_contract_id':CONTRACT_ID,
            'approved_artifact_fingerprints':sources,'implementation_fingerprints':own,
            'inherited_modeling_environment':d['inherited_modeling_environment'],
            'inherited_registry_fingerprint':d['inherited_registry_fingerprint'],
            'inherited_training_manifest_id':d['inherited_training_manifest_id'],
            'inherited_validation_manifest_id':k['validation_manifest_id']}


def metrics(row):
    return {'log_loss':row['metrics']['log_loss'], 'multiclass_brier_score':row['metrics']['multiclass_brier_score'],
            'top_label_ece':row['top_label']['ece'], 'classwise_ece_mean':row['classwise_ece_mean'],
            'sign_auc':row['directional_sign_auc'], 'movement_auc':row['movement_detection']['roc_auc'],
            'movement_ap':row['movement_detection']['average_precision']}


def evidence(calibration):
    output = {}
    for name,n,months in [('calibration',129585,{'2026-01':44640,'2026-02':40320,'2026-03':44625}),
                          ('validation',131025,{'2026-04':43200,'2026-05':44640,'2026-06':43185})]:
        part = calibration['partitions'][name]
        meta = part['partition']
        require(meta['observations']==n and meta['month_counts']==months, 'Partition changed.')
        a,b = (part['results'][v] for v in ('raw','temperature_scaled'))
        comparisons = {}
        for period in ['overall',*months]:
            x,y = (a['overall'],b['overall']) if period=='overall' else (a['months'][period],b['months'][period])
            raw,scaled = metrics(x),metrics(y)
            delta = {m:scaled[m]-raw[m] for m in raw}
            recorded = part['deltas']['overall'] if period=='overall' else part['deltas']['months'][period]
            require(set(delta)==set(recorded) and all(math.isclose(v,recorded[m],abs_tol=1e-12,rel_tol=0)
                    for m,v in delta.items()), 'Metric delta mismatch.')
            require(x['predictions_sha256']==y['predictions_sha256'] and x['metrics']['confusion_matrix']==y['metrics']['confusion_matrix'],
                    'Hard-decision mismatch.')
            require(x['metrics']['observations']==y['metrics']['observations']==(n if period=='overall' else months[period]),
                    'Score observation count mismatch.')
            comparisons[period] = {'raw':raw,'temperature_scaled':scaled,'scaled_minus_raw':delta,
                                   'raw_probabilities_sha256':x['probabilities_sha256'],
                                   'temperature_scaled_probabilities_sha256':y['probabilities_sha256'],
                                   'predictions_sha256':x['predictions_sha256'],
                                   'directional_outcomes':x['directional_outcomes']}
        output[name] = {'partition':meta,'comparisons':comparisons}
    overall = output['validation']['comparisons']['overall']
    require(all(overall['scaled_minus_raw'][m]>0 for m in PRIMARY) and overall['scaled_minus_raw']['sign_auc']==0,
            'Approved raw selection rationale no longer holds.')
    return output


def build_manifest(candidate, calibration, contract, context):
    comparisons = evidence(calibration)
    inference = {'feature_contract_id':CONTRACT_ID,'feature_contract':contract,'model_fingerprint':MODEL_FP,
                 'model_format':'ubj','probability_variant':'raw','temperature_scaling_enabled':False,
                 'effective_temperature':None,'weight_correction_enabled':False,
                 'probability_normalization':{'implementation':'ml.modeling.xgboost_initial.prepare_probabilities',
                     'raw_row_sum_atol':1e-6,'normalized_row_sum_atol':1e-12,'output_dtype':'float64'},
                 'prediction':{'implementation':'predict_proba','validate_features':True,'iteration_range':[0,100],
                               'tie_break_class_ids':[1,0,2]},
                 'market':{'exchange':'Binance','symbol':'BTCUSDT','market_type':'spot','candle_interval_minutes':1,
                           'prediction_horizon_minutes':15,'label_threshold':.003,'label_absolute_tolerance':1e-12,
                           'prediction_time_offset_minutes':1,'target_time_offset_minutes':16,'warmup_candles':1000},
                 'trading_thresholds':None}
    report = {'version':VERSION,'status':'PASSED','source_context':context,'model_filename':MODEL_FILENAME,
              'model_fingerprint':MODEL_FP,'model_structure':candidate['model_structure'],
              'split_contract':candidate['split_contract'],'inference_contract':inference,
              'inference_contract_id':identity(inference),'development_evidence':comparisons,
              'rejected_temperature_fit':calibration['temperature_fit'],
              'selection':{'selected_variant':'raw','user_approved':True,
                           'selection_timing':'post_calibration_development_review',
                           'primary_metrics':list(PRIMARY),'rationale':'Raw has lower aggregate validation log loss, Brier score, top-label and mean classwise ECE; identical directional ranking and hard decisions. Scaled improves reserve log loss and June validation loss, but not aggregate validation probability quality.',
                           'limitations':['Development periods previously examined; not pristine holdouts.',
                                          'Weak directional discrimination and rare directional decisions.',
                                          'No statistical significance or trading profitability established.',
                                          'Overlapping targets and serial dependence; final test not evaluated.']},
              'policy':dict(POLICY)}
    report['model_id'] = identity(report)
    return report


def bundle_path(backend):
    path = backend / DIRECTORY
    require(path.resolve()==path, 'Redirected bundle directory.')
    return path


def verify_bundle(path, expected):
    require(path.is_dir() and not path.is_symlink(), 'Invalid bundle directory.')
    require({p.name for p in path.iterdir()}=={MODEL_FILENAME,MANIFEST_FILENAME}, 'Unexpected bundle contents.')
    for name in (MODEL_FILENAME,MANIFEST_FILENAME):
        p=path/name
        require(p.is_file() and p.resolve()==p, f'Redirected or missing bundle file: {name}')
    require(fingerprint((path/MODEL_FILENAME).read_bytes())==MODEL_FP, 'Bundle model bytes changed.')
    require(canonical(parse((path/MANIFEST_FILENAME).read_bytes()))==canonical(expected),
            'Existing manifest differs; not overwritten.')


def run_final_model(*, verify_only=False, backend=None):
    backend = BACKEND if backend is None else Path(backend).resolve()
    path = bundle_path(backend)
    if verify_only and not path.exists():
        raise FileNotFoundError(path)
    snapshot = source_context(backend)
    report = build_manifest(*snapshot)
    if path.exists():
        verify_bundle(path,report)
        require(source_context(backend)==snapshot, 'Source changed during verification.')
        return report, 'VERIFIED' if verify_only else 'REUSED'
    if verify_only:
        raise FileNotFoundError(path)
    # Cooperative exclusive lock. A stale lock after a crash requires manual review.
    lock = path.parent / '.final-model-v1.lock'
    require(lock.resolve()==lock, 'Redirected publication lock.')
    lock.mkdir()
    stage = None
    try:
        require(not path.exists(), 'Bundle appeared during publication.')
        stage = Path(tempfile.mkdtemp(prefix='.final-model-stage-',dir=path.parent))
        source = safe_path(backend,CANDIDATE_MODEL).read_bytes()
        require(fingerprint(source)==MODEL_FP,'Candidate bytes changed before copy.')
        for name,data in [(MODEL_FILENAME,source),(MANIFEST_FILENAME,(json.dumps(report,indent=4,ensure_ascii=True,allow_nan=False)+'\n').encode())]:
            with (stage/name).open('xb') as f:
                f.write(data); f.flush(); os.fsync(f.fileno())
        verify_bundle(stage,report)
        require(source_context(backend)==snapshot,'Source changed during publication.')
        require(not path.exists(),'Bundle appeared during publication.')
        stage.rename(path)
        stage = None
        return report,'CREATED'
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.rmdir()
