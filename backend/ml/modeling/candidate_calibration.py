"""Phase 3.8B: calibrate the pinned unweighted candidate, never refit its trees.

Fit one scalar on the reserved training slice, then assess both variants on
later development validation. These periods have been studied before. No test
access, weighting correction, threshold tuning, or final variant selection.
"""
import math
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from xgboost import XGBClassifier, Booster

from ml.modeling import final_candidate as candidate
from ml.modeling import feature_subset_decision as decision
from ml.modeling import walk_forward_search as search
from ml.modeling import probability_calibration as cal
from ml.modeling import candidate_comparison as comparison
from ml.modeling import xgboost_initial as initial
from ml.modeling.baseline_metrics import probabilities_to_predictions
from ml.preprocessing.supervised_config import BACKEND
from ml.preprocessing.feature_storage import fingerprint
from ml.preprocessing.dataset_registry import canonical_sha256

VERSION = 'candidate-calibration-v1'
REPORT_PATH = BACKEND / 'reports/modeling-v1' / VERSION / 'candidate_calibration.json'
CANDIDATE_ID = 'c573fcc95e7d746c44e985e1bb279e48c77100f86930874628b4f0373e94cb48'
MODEL_FP = {'bytes': 505690, 'sha256': '89080a9daee3ec44756107f8752c16395cd3f641474eafbbe8ba9fcd2be55546'}
IMPLEMENTATIONS = ('ml/modeling/candidate_calibration.py', 'ml/modeling/explore_candidate_calibration.py')
PARTITIONS = {
    'calibration': {'start': '2026-01-01', 'end': '2026-04-01', 'rows': 129585,
                    'class_counts': [12077,106021,11487],
                    'labels_sha256': '3a0da885650337c1e45662d9bba4e0ebba3fdf218ac8dcda9ca5b4f7ff64544e',
                    'month_counts': {'2026-01': 44640, '2026-02': 40320, '2026-03': 44625}},
    'validation': {'start': '2026-04-01', 'end': '2026-07-01', 'rows': 131025,
                   'class_counts': [7608,116091,7326],
                   'labels_sha256': '3f0d4d9308a5909fdb2e722d99356b3fcd38836efa754a4035faaa4f3bc9cca1',
                   'month_counts': {'2026-04': 43200, '2026-05': 44640, '2026-06': 43185}},
}
VARIANTS = ('raw', 'temperature_scaled')
POLICY = {'base_model_fitted': False, 'calibrator_fit_partition': 'calibration_reserve_only',
          'calibration_sample_weight': None, 'weight_correction_applied': False,
          'external_validation_used_for_calibration_fit': False, 'external_validation_scored': True,
          'test_partition_used': False, 'threshold_selected': False, 'final_variant_selected': False,
          'development_periods_previously_examined': True, 'monthly_grouping': 'UTC_open_time',
          'calibration_metrics_are_in_sample_for_temperature': True}
require = decision.require
ATOL = 1e-12


def validation_provenance():
    from ml.preprocessing import dataset_registry as registry
    from ml.preprocessing.partition_config import VALIDATION
    return canonical_sha256(registry.verify_partition_files(VALIDATION))


def source_context():
    path = candidate.RUN_DIRECTORY / candidate.REPORT_FILENAME
    model_path = candidate.RUN_DIRECTORY / candidate.MODEL_FILENAME
    parent, report_fp = decision.read_verified(BACKEND, (path.relative_to(BACKEND), 'candidate_id', CANDIDATE_ID))
    model_path = decision.safe_path(BACKEND, model_path.relative_to(BACKEND))
    live = candidate.source_context()
    require(parent['source_context'] == live, 'Candidate source context changed.')
    require(parent['model_fingerprint'] == MODEL_FP == fingerprint(model_path), 'Approved model bytes changed.')
    require(parent['version'] == candidate.VERSION and parent['policy'] == candidate.POLICY
            and parent['recorded_base_model_fits'] == 1 and parent['model_filename'] == candidate.MODEL_FILENAME,
            'Candidate contract changed.')
    return parent, {'candidate_id': CANDIDATE_ID, 'candidate_report_fingerprint': report_fp,
                    'model_fingerprint': MODEL_FP, 'candidate_source_context': live,
                    'validation_manifest_id': validation_provenance(),
                    'implementation_fingerprints': {n: fingerprint(decision.safe_path(BACKEND,n)) for n in IMPLEMENTATIONS}}


def partition_contract(X, y, t, name, columns):
    spec = PARTITIONS[name]
    n = spec['rows']
    require(len(X) == len(y) == len(t) == n and X.index.equals(y.index)
            and X.index.equals(t.index), f'{name}: observation alignment changed.')
    require(list(X.columns) == list(columns) and X.dtypes.eq(np.dtype('float64')).all()
            and np.isfinite(X.to_numpy()).all(), f'{name}: invalid feature matrix.')
    require(str(y.dtype) == 'int8' and np.isin(y,[0,1,2]).all(), f'{name}: invalid labels.')
    counts = search.class_counts(y)
    label_hash = initial.array_sha256(y.to_numpy(dtype=np.int8))
    require(counts == spec['class_counts'] and label_hash == spec['labels_sha256'], f'{name}: labels changed.')
    require(tuple(t.columns) == ('open_time','prediction_time','target_time')
            and all(str(d) == 'datetime64[us, UTC]' for d in t.dtypes)
            and not t.isna().any().any(), f'{name}: timestamp schema changed.')
    minute = pd.Timedelta(minutes=1)
    start, end = pd.Timestamp(spec['start'],tz='UTC'), pd.Timestamp(spec['end'],tz='UTC')
    require(t.open_time.iloc[0] == start and t.target_time.iloc[-1] == end
            and t.open_time.diff().iloc[1:].eq(minute).all()
            and t.prediction_time.eq(t.open_time+minute).all()
            and t.target_time.eq(t.prediction_time+15*minute).all(), f'{name}: timestamp boundary changed.')
    months = t.open_time.dt.strftime('%Y-%m')
    require(months.value_counts().to_dict() == spec['month_counts'], f'{name}: monthly counts changed.')
    return {'observations': n, 'class_counts': counts, 'month_counts': spec['month_counts'],
            'first_open': t.open_time.iloc[0].isoformat(), 'last_open': t.open_time.iloc[-1].isoformat(),
            'last_target': t.target_time.iloc[-1].isoformat(), 'labels_sha256': label_hash,
            'features_sha256': initial.array_sha256(X.to_numpy(dtype=np.float64))}, months


def load_reserve(parent):
    X,y,t = search.load_training()
    xf,yf,split = candidate.split_training(X,y,t)
    require(split == parent['split_contract'], 'Approved candidate split changed.')
    del xf,yf
    pos = np.flatnonzero((t.open_time >= candidate.FIT_END).to_numpy())
    return tuple(v.iloc[pos].reset_index(drop=True) for v in (X,y,t))


def load_validation():
    from ml.preprocessing.dataset_loader import load_development_partition, extract_timestamps
    from ml.preprocessing.partition_config import VALIDATION
    from ml.preprocessing.supervised_dataset import extract_xy
    frame = load_development_partition(VALIDATION)
    X,y = extract_xy(frame,VALIDATION)
    return X,y,extract_timestamps(frame)


def probabilities(model,X,params):
    raw = model.predict_proba(X,validate_features=True,iteration_range=(0,params['n_estimators']))
    p,diag = initial.prepare_probabilities(raw,len(X))
    return p, {**diag,'raw_sha256':initial.array_sha256(raw)}


def verify_temperature(state,p,y):
    """Check the saved scalar against the calibration objective without refitting."""
    require(set(state) == {'inverse_temperature','temperature','nll_before','nll_after','gradient','at_bound'}, 'Temperature state schema changed.')
    beta = state['inverse_temperature']
    lo,hi = cal.BETA_BOUNDS
    require(all(math.isfinite(state[k]) for k in ('inverse_temperature','temperature','nll_before','nll_after','gradient'))
            and lo <= beta <= hi and state['temperature'] > 0
            and math.isclose(beta*state['temperature'],1,rel_tol=0,abs_tol=ATOL)
            and state['at_bound'] is (beta in cal.BETA_BOUNDS), 'Invalid temperature state.')
    z = cal.log_scores(p)
    labels = np.asarray(y,dtype=np.int8)
    true = z[np.arange(len(z)),labels]
    def loss(b):
        return float(np.mean(logsumexp(b*z,axis=1)-b*true))
    grad = float(np.mean((softmax(beta*z,axis=1)*z).sum(axis=1)-true))
    for key,value in [('nll_before',loss(1.0)),('nll_after',loss(beta)),('gradient',grad)]:
        require(math.isclose(state[key],value,rel_tol=0,abs_tol=ATOL),f'Temperature {key} changed.')
    require(state['nll_after'] <= state['nll_before']+ATOL, 'Calibration objective worsened.')
    require((beta == lo and grad >= -ATOL) or (beta == hi and grad <= ATOL)
            or (lo < beta < hi and abs(grad) <= ATOL), 'Temperature is not a constrained optimum.')


def compare_partition(y,months,p,beta,meta):
    q = cal.apply_temperature(p,beta)
    require(np.array_equal(probabilities_to_predictions(p),probabilities_to_predictions(q)),
            'Temperature changed hard class decisions.')
    result = {}
    for name,values in zip(VARIANTS,(p,q)):
        overall = comparison.summarize(y,values)
        monthly = {month: comparison.summarize(np.asarray(y)[np.asarray(months == month)], values[np.asarray(months == month)])
                   for month in meta['month_counts']}
        require(np.array_equal(np.sum([r['metrics']['confusion_matrix'] for r in monthly.values()],axis=0),
                               overall['metrics']['confusion_matrix']), 'Monthly confusion matrices disagree.')
        for key in ('log_loss','multiclass_brier_score'):
            weighted = math.fsum(meta['month_counts'][m]*r['metrics'][key] for m,r in monthly.items()) / meta['observations']
            require(math.isclose(weighted,overall['metrics'][key],rel_tol=0,abs_tol=ATOL), 'Monthly probability loss mismatch.')
        result[name] = {'overall':overall,'months':monthly}
    for a,b in [(result['raw']['overall'],result['temperature_scaled']['overall']),
                *((result['raw']['months'][m],result['temperature_scaled']['months'][m]) for m in meta['month_counts'])]:
        require(a['predictions_sha256'] == b['predictions_sha256'], 'Hard prediction fingerprint changed.')
    return result


def metric_values(row):
    return {'log_loss':row['metrics']['log_loss'], 'multiclass_brier_score':row['metrics']['multiclass_brier_score'],
            'top_label_ece':row['top_label']['ece'], 'classwise_ece_mean':row['classwise_ece_mean'],
            'sign_auc':row['directional_sign_auc'], 'movement_auc':row['movement_detection']['roc_auc'],
            'movement_ap':row['movement_detection']['average_precision']}


def deltas(results):
    def diff(a,b):
        aa,bb = metric_values(a),metric_values(b)
        return {k:bb[k]-aa[k] if aa[k] is not None and bb[k] is not None else None for k in aa}
    a,b = results['raw'],results['temperature_scaled']
    return {'overall':diff(a['overall'],b['overall']),
            'months':{m:diff(a['months'][m],b['months'][m]) for m in a['months']}}


def run_calibration(*,verify_only=False,recompute_temperature=False):
    require(not recompute_temperature or verify_only,'Temperature recomputation requires --verify-only.')
    path = decision.safe_path(BACKEND,REPORT_PATH.relative_to(BACKEND))
    existing = path.exists()
    if verify_only and not existing:
        raise FileNotFoundError(path)
    saved = None
    saved_bytes = path.read_bytes() if existing else None
    if existing:
        saved = decision.parse(saved_bytes)
        payload = dict(saved)
        require(payload.pop('calibration_id',None) == decision.identity(payload),'Saved calibration identity mismatch.')
    with patch.object(XGBClassifier,'fit',side_effect=AssertionError('Base model fitting forbidden.')), \
         patch.object(Booster,'update',side_effect=AssertionError('Booster update forbidden.')):
        parent,context = source_context()
        if saved is not None:
            require(saved['source_context'] == context,'Calibration provenance changed.')
        contract = parent['source_context']['feature_contract']
        params,columns = contract['model_parameters'],contract['feature_columns']
        model = candidate.load_candidate(candidate.RUN_DIRECTORY/candidate.MODEL_FILENAME,columns,params)
        require(candidate.validate_model(model,columns,params) == parent['model_structure'],'Candidate structure changed.')
        X,y,t = load_reserve(parent)
        meta,months = partition_contract(X,y,t,'calibration',columns)
        p,diag = probabilities(model,X,params)
        if not existing or recompute_temperature:
            state = cal.fit_temperature(p,y)
        else:
            state = saved['temperature_fit']
        verify_temperature(state,p,y)
        sections = {'calibration':{'partition':meta,'raw_probability_diagnostics':diag,
                                  'results':compare_partition(y,months,p,state['inverse_temperature'],meta)}}
        del X,y,t,p,months
        # Validation observations are loaded only after the scalar is frozen.
        X,y,t = load_validation()
        meta,months = partition_contract(X,y,t,'validation',columns)
        p,diag = probabilities(model,X,params)
        sections['validation'] = {'partition':meta,'raw_probability_diagnostics':diag,
                                  'results':compare_partition(y,months,p,state['inverse_temperature'],meta)}
        for item in sections.values():
            item['deltas'] = deltas(item['results'])
        report = {'version':VERSION,'status':'PASSED','source_context':context,
                  'class_names':contract['class_names'],'feature_columns':columns,
                  'temperature_fit':state,'configuration':{'method':'scalar_temperature_on_normalized_probabilities',
                      'inverse_temperature_bounds':list(cal.BETA_BOUNDS),'bisection_steps':cal.BISECTION_STEPS,
                      'reliability_bins':cal.BINS},'partitions':sections,'policy':POLICY,
                  'recorded_base_model_fits':0,'recorded_temperature_fits':1}
        report['calibration_id'] = decision.identity(report)
        require(source_context() == (parent,context),'Source changed during calibration.')
        if existing:
            require(path.read_bytes() == saved_bytes,'Existing report changed during verification.')
        status = decision.publish(path,report,verify_only=verify_only)
        return report, 'RECOMPUTED' if recompute_temperature else status
