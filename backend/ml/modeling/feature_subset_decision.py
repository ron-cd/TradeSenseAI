"""Phase 3.7C: immutable, report-only feature subset decision.

No ML imports, dataset loaders, model deserialization, or fitting. All scores
are inherited development observations, not newly measured performance.
"""
import hashlib
import json
import math
import os
import re
import tempfile
from pathlib import Path, PurePosixPath
from statistics import mean

BACKEND = Path(__file__).resolve().parents[2]
ROOT = Path('reports/modeling-v1')
VERSION = 'feature-subset-decision-v1'
REPORT_PATH = ROOT / VERSION / 'feature_subset_decision.json'
PARENTS = {
    'search': (ROOT / 'walk-forward-search-v1/walk_forward_report.json', 'search_id',
               'a1ef522a362b11d70622bb97e1f8189dd1cc7808af6cd5eaacf43ab6c9ff684c'),
    'importance': (ROOT / 'feature-importance-v1/feature_importance.json', 'importance_id',
                   '98b2f3648ffb78189567b1b51691908fae416fed0462c58a9d3ce1f20ff88143'),
    'ablation': (ROOT / 'feature-ablation-v1/feature_ablation.json', 'ablation_id',
                 '4166a8496a08cf5174fd1e1d2827380876b2de6c7c22ce7f03b4f686316d7f10'),
}
DATASET_ID = '3918ba0a65d9493fa07d44ff1b242932571b92425f6557ec23beb2ded4cfcd5a'
ASSESSMENT_ID = '3ad58a7d3959114cf5b5164998f1a9697918778538394df1a0f8da592505adef'
ASSESSMENT_PATH = ROOT / 'candidate-comparison-v1/candidate_comparison.json'
IMPLEMENTATIONS = ('ml/modeling/feature_subset_decision.py',
                   'ml/modeling/explore_feature_subset_decision.py')
REFERENCE = 'all_features'
FOLDS = ('fold_1', 'fold_2', 'fold_3')
COUNTS = ((216426, 131025), (347466, 132465), (479946, 132465))
CANDIDATES = (REFERENCE, 'without_trend', 'without_momentum', 'without_volatility',
              'without_volume_order_flow', 'without_candlestick', 'without_returns',
              'without_atr', 'atr_only')
SIZES = (28, 20, 22, 24, 25, 25, 24, 27, 1)
MEASURES = {'sign_auc': 'higher', 'movement_auc': 'higher', 'movement_ap': 'higher',
            'log_loss': 'lower', 'multiclass_brier_score': 'lower',
            'directional_macro_f1': 'higher', 'balanced_accuracy': 'higher',
            'macro_f1': 'higher', 'accuracy': 'higher', 'directional_prediction_rate': 'descriptive'}
PRIMARY = ('sign_auc', 'movement_auc', 'log_loss')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True, allow_nan=False).encode('utf-8')


def identity(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f'Duplicate JSON key: {k}')
        result[k] = v
    return result


def parse(raw):
    result = json.loads(raw.decode('utf-8'), object_pairs_hook=unique_pairs)
    require(isinstance(result, dict), 'Expected JSON object.')
    canonical_bytes(result)  # reject nonfinite JSON values
    return result


def fingerprint(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def safe_path(backend, name):
    """Only approved Python sources and modeling JSON/UBJ artifacts, never data."""
    name = str(name).replace('\\', '/')
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and ':' not in name,
            f'Unsafe artifact path: {name}')
    allowed = (len(p.parts) == 3 and p.parts[:2] == ('ml', 'modeling') and p.suffix == '.py') or (
        len(p.parts) == 4 and p.parts[:2] == ('reports', 'modeling-v1')
        and p.suffix in ('.json', '.ubj'))
    require(allowed, f'Forbidden artifact path: {name}')
    target = backend.joinpath(*p.parts)
    # Reject redirected file or directory paths, including symlink/junction escapes.
    require(target.resolve() == backend.resolve().joinpath(*p.parts),
            f'Redirected artifact path: {name}')
    return target


def read_verified(backend, spec):
    path, key, expected = spec
    raw = safe_path(backend, path).read_bytes()
    report = parse(raw)
    payload = dict(report)
    require(payload.pop(key, None) == expected == identity(payload), f'Unapproved {key}.')
    require(report['status'] == 'PASSED', f'Parent not passed: {key}')
    return report, fingerprint(raw)


def merge_fingerprints(*groups):
    result = {}
    for group in groups:
        for name, fp in group.items():
            require(name not in result or result[name] == fp, f'Conflicting fingerprint: {name}')
            require(set(fp) == {'bytes', 'sha256'} and type(fp['bytes']) is int and fp['bytes'] >= 0
                    and re.fullmatch('[0-9a-f]{64}', fp['sha256']) is not None,
                    f'Invalid fingerprint: {name}')
            result[name] = fp
    return result


def load_parents(backend):
    reports, fps = {}, {}
    for name, spec in PARENTS.items():
        reports[name], fps[name] = read_verified(backend, spec)
    s, i, a = (reports[k] for k in ('search', 'importance', 'ablation'))
    sc, ic, ac = (r['source_context'] for r in (s, i, a))
    require(sc['dataset_id'] == DATASET_ID and sc['assessment_id'] == ASSESSMENT_ID,
            'Dataset or assessment lineage changed.')
    require(ic['search_id'] == s['search_id'] == ac['search_id']
            and ac['importance_id'] == i['importance_id'], 'Parent identity linkage changed.')
    require(ic['search_report_fingerprint'] == fps['search']
            and ac['importance_report_fingerprint'] == fps['importance'], 'Parent byte fingerprint changed.')
    require(ic['search_source_context'] == sc and ac['importance_source_context'] == ic,
            'Nested parent context changed.')
    sources = merge_fingerprints(sc['approved_source_fingerprints'], sc['implementation_fingerprints'],
                                 ic['implementation_fingerprints'], ac['implementation_fingerprints'],
                                 {ASSESSMENT_PATH.as_posix(): sc['assessment_fingerprint']})
    for name, expected in sources.items():
        require(fingerprint(safe_path(backend, name).read_bytes()) == expected,
                f'Approved source changed: {name}')
    own = {name: fingerprint(safe_path(backend, name).read_bytes()) for name in IMPLEMENTATIONS}
    return reports, {'dataset_id': DATASET_ID, 'assessment_id': ASSESSMENT_ID,
                     'parent_ids': {name: reports[name][spec[1]] for name, spec in PARENTS.items()},
                     'parent_fingerprints': {PARENTS[k][0].as_posix(): v for k, v in fps.items()},
                     'approved_source_fingerprints': sources, 'implementation_fingerprints': own,
                     'inherited_registry_fingerprint': sc['registry_fingerprint'],
                     'inherited_training_manifest_id': sc['training_manifest_id'],
                     'inherited_modeling_environment': sc['environment']}


def close(actual, expected):
    require(math.isclose(actual, expected, abs_tol=1e-12, rel_tol=0),
            f'Metric mismatch: {actual} != {expected}')


def score_values(record, meta):
    m = record['metrics']
    matrix = m['confusion_matrix']
    require(len(matrix) == 3 and all(len(row) == 3 for row in matrix)
            and all(type(x) is int and x >= 0 for row in matrix for x in row), 'Invalid confusion matrix.')
    support = [sum(row) for row in matrix]
    predicted = [sum(row[j] for row in matrix) for j in range(3)]
    n = sum(support)
    require(n == m['observations'] == meta['score_rows'] and support == meta['score_class_counts']
            and all(support), 'Fold supports changed.')
    tp = [matrix[j][j] for j in range(3)]
    require(sum(tp) == m['correct_predictions'] and m['probabilities_available'] is True,
            'Classification counts changed.')
    precision = [tp[j]/predicted[j] if predicted[j] else 0.0 for j in range(3)]
    recall = [tp[j]/support[j] for j in range(3)]
    f1 = [2*tp[j]/(support[j]+predicted[j]) for j in range(3)]
    for j, label in enumerate(('DOWN', 'NEUTRAL', 'UP')):
        p = m['per_class'][label]
        require((p['class_id'], p['support'], p['predicted_count']) == (j, support[j], predicted[j]),
                'Per-class counts changed.')
        for key, expected in (('precision', precision[j]), ('recall', recall[j]), ('f1', f1[j])):
            close(p[key], expected)
    for key, expected in {'accuracy':sum(tp)/n, 'balanced_accuracy':mean(recall),
                          'macro_recall':mean(recall), 'macro_precision':mean(precision), 'macro_f1':mean(f1),
                          'weighted_f1':sum(f1[j]*support[j] for j in range(3))/n,
                          'directional_macro_f1':mean((f1[0], f1[2])),
                          'directional_prediction_rate':(predicted[0]+predicted[2])/n}.items():
        close(m[key], expected)
    close(record['movement_prevalence'], (support[0]+support[2])/n)
    values = {k: record[k] if k in ('sign_auc','movement_auc','movement_ap') else m[k] for k in MEASURES}
    for k, v in values.items():
        bound = 2 + 1e-12 if k == 'multiclass_brier_score' else math.inf if k == 'log_loss' else 1
        require(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= bound, f'Invalid metric: {k}')
    return values, {'correct_direction': tp[0]+tp[2], 'opposite_direction': matrix[0][2]+matrix[2][0],
                    'actual_neutral': matrix[1][0]+matrix[1][2]}


def reconstruct(ablation):
    require(set(ablation['results']) == set(CANDIDATES) and ablation['metric_directions'] == MEASURES,
            'Candidate or metric set changed.')
    values, outcomes = {}, {}
    for name in CANDIDATES:
        folds = ablation['results'][name]
        require(set(folds) == set(FOLDS), 'Fold set changed.')
        values[name], outcomes[name] = {}, {}
        for fold in FOLDS:
            values[name][fold], outcomes[name][fold] = score_values(folds[fold], ablation['folds'][fold])
    result = {}
    for name in CANDIDATES:
        vals = values[name]
        deltas = {f: {k: vals[f][k]-values[REFERENCE][f][k] for k in MEASURES} for f in FOLDS}
        result[name] = {
            'mean_metrics': {k: mean(vals[f][k] for f in FOLDS) for k in MEASURES},
            'minimum_sign_auc': min(vals[f]['sign_auc'] for f in FOLDS),
            'fold_deltas': deltas,
            'mean_deltas': {k: mean(deltas[f][k] for f in FOLDS) for k in MEASURES},
            'sign_auc_improved_folds': sum(deltas[f]['sign_auc'] > 0 for f in FOLDS),
            'sign_auc_worst_delta': min(deltas[f]['sign_auc'] for f in FOLDS),
            'directional_outcomes': {k: sum(outcomes[name][f][k] for f in FOLDS)
                                     for k in ('correct_direction','opposite_direction','actual_neutral')},
        }
    require(result == ablation['summary'], 'Reconstructed ablation summary differs.')
    return result


def validate_contract(reports):
    s, i, a = (reports[k] for k in ('search','importance','ablation'))
    require(s['selected_configuration'] == 'fast' and s['configurations']['fast'] == i['configuration'] == a['configuration'],
            'Fast configuration changed.')
    p = a['configuration']
    require(p['n_estimators'] == 100 and p['learning_rate'] == 0.1 and p['max_depth'] == 4
            and p['objective'] == 'multi:softprob' and p['num_class'] == 3 and p['n_jobs'] == 1,
            'Unexpected fast configuration.')
    features = a['feature_columns']
    require(features == i['feature_columns'] == s['feature_columns'] and len(features) == len(set(features)) == 28,
            'Ordered feature contract changed.')
    groups = a['groups']
    flat = [f for v in groups.values() for f in v]
    require(groups == i['groups'] and len(groups) == 6 and len(flat) == 28 and set(flat) == set(features),
            'Feature group contract changed.')
    expected = {REFERENCE: features, **{f'without_{g}': [f for f in features if f not in members]
                for g, members in groups.items()}, 'without_atr': [f for f in features if f != 'atr_14_relative'],
                'atr_only':['atr_14_relative']}
    require(expected == a['feature_subsets'] and tuple(len(expected[k]) for k in CANDIDATES) == SIZES,
            'Feature subsets changed.')
    require(a['folds'] == i['folds'] == s['folds'] and set(a['folds']) == set(FOLDS), 'Fold contract changed.')
    for f, (nf, ns) in zip(FOLDS, COUNTS):
        meta = a['folds'][f]
        require((meta['fit_rows'], meta['score_rows']) == (nf, ns)
                and meta['fit_last_target'] == meta['score_first_open']
                and sum(meta['fit_class_counts']) == nf and sum(meta['score_class_counts']) == ns,
                'Fold boundary or count changed.')
        require(a['results'][REFERENCE][f] == i['results'][f]['score'] == s['results']['fast'][f],
                'Full-feature reference changed.')
    require(a['fit_count'] == 27 and i['fit_count'] == 3 and s['fit_count'] == 18, 'Parent fit counts changed.')
    for r in (s, i, a):
        policy = r['policy']
        for key in ('early_stopping','external_validation_scored','test_partition_used','calibration_fitted',
                    'final_model_fitted','threshold_selected'):
            require(policy[key] is False, f'Parent policy changed: {key}')
        require(policy['sample_weight'] is None and policy['fit_partition'] == 'training_only', 'Parent fit policy changed.')
    require(a['policy']['feature_subset_selected'] is False and a['policy']['aggregation'] == 'equal_fold_mean'
            and a['policy']['temporary_feature_ablation'] is True and 'selected_subset' not in a,
            'Parent selection policy changed.')
    return features


def build_report(reports, context):
    features = validate_contract(reports)
    a = reports['ablation']
    summary = reconstruct(a)
    ranking = {k: sorted(CANDIDATES, key=lambda n: ((-1 if direction == 'higher' else 1)*summary[n]['mean_metrics'][k], CANDIDATES.index(n)))
               for k, direction in MEASURES.items() if direction != 'descriptive'}
    require(all(ranking[k][0] == REFERENCE for k in PRIMARY), 'Approved decision rationale no longer holds.')
    require(all(summary[n]['mean_deltas']['sign_auc'] < 0 for n in CANDIDATES if n != REFERENCE),
            'Reduced candidate improves primary directional objective.')
    contract = {'selected_subset': REFERENCE, 'feature_count': len(features), 'feature_columns': features,
                'feature_dtype': 'float64', 'class_ids': [0,1,2], 'class_names': ['DOWN','NEUTRAL','UP'],
                'configuration_name': 'fast', 'model_parameters': a['configuration'],
                'sample_weight': None, 'dataset_id': context['dataset_id']}
    report = {'version': VERSION, 'status': 'PASSED', 'source_context': context,
              'feature_contract': contract, 'feature_contract_id': identity(contract),
              'folds': a['folds'], 'groups': a['groups'], 'feature_subsets': a['feature_subsets'],
              'metric_directions': MEASURES, 'candidate_summary': summary, 'rankings': ranking,
              'importance_evidence': reports['importance']['summary'],
              'decision': {'selected_subset': REFERENCE, 'user_approved': True,
                           'selection_timing': 'post_ablation_development_review',
                           'primary_metrics': list(PRIMARY),
                           'rationale': ['highest_mean_sign_auc','highest_mean_movement_auc','lowest_mean_log_loss',
                                         'no_reduced_subset_improved_mean_sign_auc','preserve_existing_ordered_schema'],
                           'secondary_metric_leaders': {k: v[0] for k,v in ranking.items() if k not in PRIMARY},
                           'limitations': ['reused_development_folds','no_statistical_significance_claim',
                                           'no_runtime_benchmark','directional_discrimination_remains_weak',
                                           'not_final_model_or_trading_approval']},
              'policy': {'model_fits': 0, 'calibrator_fits': 0, 'prediction_recomputations': 0,
                         'market_data_loaded': False, 'external_validation_scored': False,
                         'test_partition_used': False, 'threshold_selected': False,
                         'final_model_selected': False, 'feature_subset_selected': True,
                         'dataset_bytes_reverified': False, 'environment_reverified': False,
                         'verification_scope': 'approved_report_identities_recorded_artifact_bytes_and_arithmetic'}}
    report['decision_id'] = identity(report)
    return report


def publish(path, report, *, verify_only=False):
    if path.exists():
        raw = path.read_bytes()
        require(canonical_bytes(parse(raw)) == canonical_bytes(report), 'Existing decision differs; not overwritten.')
        return 'VERIFIED' if verify_only else 'REUSED'
    if verify_only:
        raise FileNotFoundError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Same-directory exclusive link: do not overwrite if another writer wins.
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=path.parent, prefix='.decision-', suffix='.tmp', delete=False) as h:
            tmp = Path(h.name)
            h.write((json.dumps(report, indent=4, ensure_ascii=True, allow_nan=False)+'\n').encode('utf-8'))
            h.flush()
            os.fsync(h.fileno())
        os.link(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return 'CREATED'


def run_decision(*, verify_only=False, backend=None):
    backend = BACKEND if backend is None else Path(backend).resolve()
    path = safe_path(backend, REPORT_PATH)
    if verify_only and not path.is_file():
        raise FileNotFoundError(path)
    reports, context = load_parents(backend)
    report = build_report(reports, context)
    require(load_parents(backend) == (reports, context), 'Source changed during decision verification.')
    return report, publish(path, report, verify_only=verify_only)
