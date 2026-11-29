"""Phase 3.8A: train and persist one unweighted development candidate.

The training loader reads the original training artifact, including the reserve;
only the purged pre-January slice is passed to fit or predict. No calibration,
external-validation scoring, threshold tuning or final-test access.
"""
import json
import os
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from ml.modeling import feature_subset_decision as decision
from ml.modeling import walk_forward_search as search
from ml.modeling import xgboost_initial as initial
from ml.preprocessing.supervised_config import BACKEND

VERSION = 'final-candidate-v1'
RUN_DIRECTORY = BACKEND / 'reports/modeling-v1' / VERSION
MODEL_FILENAME = 'candidate.ubj'
REPORT_FILENAME = 'candidate_training.json'
DECISION_ID = '731f7423fce137a6b4b936e201990b7bb7a08eb0f8dd83c2076db06dac4a20e6'
CONTRACT_ID = '81cb161638e086b99645a244421a9a63229749bfe7fc602e2d682850e2c86b8c'
FIT_END = pd.Timestamp('2026-01-01T00:00:00Z')
FIT_ROWS = 612426
RESERVE_ROWS = 129585
PURGED_ROWS = 15
IMPLEMENTATIONS = ('ml/modeling/final_candidate.py', 'ml/modeling/explore_final_candidate.py')
POLICY = {
    'fit_partition': 'training_pre_2026_01_01', 'sample_weight': None,
    'early_stopping': False, 'calibration_fitted': False,
    'reserve_used_for_fitting': False, 'reserve_scored': False,
    'external_validation_scored': False, 'test_partition_used': False,
    'threshold_selected': False, 'final_model_selected': False,
    'training_metrics_are_in_sample': True, 'original_training_artifact_loaded': True,
    'persisted_candidate_not_trading_approval': True,
}
require = decision.require


def source_context():
    parent, status = decision.run_decision(verify_only=True)
    require(status == 'VERIFIED' and parent['decision_id'] == DECISION_ID,
            'Unapproved feature decision.')
    contract = parent['feature_contract']
    require(parent['feature_contract_id'] == CONTRACT_ID == decision.identity(contract),
            'Unapproved feature contract.')
    require(contract['selected_subset'] == 'all_features' and contract['configuration_name'] == 'fast'
            and contract['feature_columns'] == list(search.MODEL_FEATURE_COLUMNS)
            and contract['feature_dtype'] == 'float64' and contract['class_ids'] == [0,1,2]
            and contract['class_names'] == ['DOWN','NEUTRAL','UP'] and contract['sample_weight'] is None
            and contract['dataset_id'] == search.EXPECTED_DATASET_ID
            and contract['model_parameters'] == search.configurations()['fast'], 'Model contract changed.')
    # Revalidate the actual installed environment, registry, and training-file bytes.
    live = search.source_context()
    saved = decision.read_verified(BACKEND, decision.PARENTS['search'])[0]['source_context']
    require(live == saved, 'Live training provenance differs from approved search.')
    return {
        'decision_id': DECISION_ID, 'feature_contract_id': CONTRACT_ID,
        'decision_report_fingerprint': decision.fingerprint((BACKEND / decision.REPORT_PATH).read_bytes()),
        'decision_source_context': parent['source_context'], 'feature_contract': contract,
        'training_source_context': live,
        'implementation_fingerprints': {n: decision.fingerprint((BACKEND / n).read_bytes()) for n in IMPLEMENTATIONS},
    }


def split_training(X, y, t):
    search.validate_training(X, y, t)
    fit = np.flatnonzero(((t.open_time < FIT_END) & (t.target_time <= FIT_END)).to_numpy())
    reserve = np.flatnonzero((t.open_time >= FIT_END).to_numpy())
    purge = np.flatnonzero(((t.open_time < FIT_END) & (t.target_time > FIT_END)).to_numpy())
    require(len(fit) == FIT_ROWS and len(reserve) == RESERVE_ROWS and len(purge) == PURGED_ROWS,
            'Training/calibration split count mismatch.')
    require(np.array_equal(np.concatenate([fit, purge, reserve]), np.arange(len(t))),
            'Noncontiguous or overlapping split.')
    require(t.target_time.iloc[fit[-1]] == FIT_END == t.open_time.iloc[reserve[0]],
            'Target boundary changed.')
    xf, yf = X.iloc[fit].reset_index(drop=True), y.iloc[fit].reset_index(drop=True)
    meta = {
        'fit_rows': len(fit), 'purged_rows': len(purge), 'reserve_rows': len(reserve),
        'fit_first_open': t.open_time.iloc[fit[0]].isoformat(),
        'fit_last_open': t.open_time.iloc[fit[-1]].isoformat(),
        'fit_last_target': t.target_time.iloc[fit[-1]].isoformat(),
        'purged_first_open': t.open_time.iloc[purge[0]].isoformat(),
        'purged_last_open': t.open_time.iloc[purge[-1]].isoformat(),
        'reserve_first_open': t.open_time.iloc[reserve[0]].isoformat(),
        'reserve_last_open': t.open_time.iloc[reserve[-1]].isoformat(),
        'reserve_last_target': t.target_time.iloc[reserve[-1]].isoformat(),
        'fit_class_counts': search.class_counts(yf),
        'fit_features_sha256': initial.array_sha256(xf.to_numpy(dtype=np.float64)),
        'fit_labels_sha256': initial.array_sha256(yf.to_numpy(dtype=np.int8)),
    }
    return xf, yf, meta


def validate_model(model, columns, params):
    booster = model.get_booster()
    learner = json.loads(booster.save_config())['learner']
    rounds = params['n_estimators']
    require(learner['objective']['name'] == 'multi:softprob'
            and int(learner['learner_model_param']['num_class']) == 3
            and np.array_equal(model.classes_, [0,1,2])
            and tuple(booster.feature_names or ()) == tuple(columns)
            and booster.num_features() == len(columns)
            and booster.num_boosted_rounds() == rounds
            and len(booster.get_dump()) == 3 * rounds, 'Unexpected candidate model structure.')
    return {'objective': 'multi:softprob', 'class_ids': [0,1,2], 'feature_columns': list(columns),
            'boosting_rounds': rounds, 'tree_count': 3 * rounds}


def score(model, X, y, params):
    structure = validate_model(model, X.columns, params)
    raw = model.predict_proba(X, validate_features=True, iteration_range=(0, params['n_estimators']))
    p, diagnostics = initial.prepare_probabilities(raw, len(X))
    result = {**search.metrics(y, p), 'raw_sha256': initial.array_sha256(raw), 'normalization': diagnostics}
    return structure, result


def load_candidate(path, columns, params):
    model = XGBClassifier(**params)
    model.load_model(path)
    validate_model(model, columns, params)
    return model


def build_report(context, split, model_fp, structure, training_score):
    report = {'version': VERSION, 'status': 'PASSED', 'source_context': context,
              'split_contract': split, 'model_filename': MODEL_FILENAME,
              'model_fingerprint': model_fp, 'model_structure': structure,
              'training_score': training_score, 'policy': POLICY,
              'recorded_base_model_fits': 1}
    report['candidate_id'] = decision.identity(report)
    return report


def verify_existing(directory, context, X, y, split, params):
    require(not directory.is_symlink() and directory.resolve() == directory.absolute(), 'Redirected candidate directory.')
    require({p.name for p in directory.iterdir()} == {MODEL_FILENAME, REPORT_FILENAME}, 'Unexpected candidate directory layout.')
    model_path, report_path = directory / MODEL_FILENAME, directory / REPORT_FILENAME
    require(all(p.is_file() and not p.is_symlink() and p.resolve() == p.absolute()
                for p in (model_path, report_path)), 'Redirected or missing candidate file.')
    raw_report = report_path.read_bytes()
    report = decision.parse(raw_report)
    payload = dict(report)
    require(payload.pop('candidate_id', None) == decision.identity(payload), 'Candidate identity mismatch.')
    model_fp = decision.fingerprint(model_path.read_bytes())
    require(report['source_context'] == context and report['split_contract'] == split
            and report['model_fingerprint'] == model_fp, 'Candidate provenance or model bytes changed.')
    model = load_candidate(model_path, X.columns, params)
    structure, result = score(model, X, y, params)
    rebuilt = build_report(context, split, model_fp, structure, result)
    require(decision.canonical_bytes(report) == decision.canonical_bytes(rebuilt), 'Saved model prediction or report mismatch.')
    require(decision.fingerprint(model_path.read_bytes()) == model_fp and report_path.read_bytes() == raw_report,
            'Candidate files changed during verification.')
    return report


def run_candidate(*, verify_only=False):
    directory = RUN_DIRECTORY
    require(directory.resolve() == directory.absolute(), 'Redirected candidate path.')
    exists = directory.exists()
    if verify_only and not exists:
        raise FileNotFoundError(directory)
    context = source_context()
    X, y, t = search.load_training()
    X_fit, y_fit, split = split_training(X, y, t)
    del X, y, t
    params = context['feature_contract']['model_parameters']
    if exists:
        with patch.object(XGBClassifier, 'fit', side_effect=AssertionError('Fit forbidden during verification.')):
            report = verify_existing(directory, context, X_fit, y_fit, split, params)
            require(source_context() == context, 'Source changed during verification.')
        return report, 'VERIFIED' if verify_only else 'REUSED'
    directory.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.final-candidate-stage-', dir=directory.parent))
    try:
        print(f'Fitting one fast candidate on {len(X_fit)} rows.', flush=True)
        model = XGBClassifier(**params)
        model.fit(X_fit, y_fit)
        before = score(model, X_fit, y_fit, params)
        model_path = stage / MODEL_FILENAME
        model.save_model(model_path)
        fp = decision.fingerprint(model_path.read_bytes())
        reloaded = load_candidate(model_path, X_fit.columns, params)
        after = score(reloaded, X_fit, y_fit, params)
        require(decision.canonical_bytes(before) == decision.canonical_bytes(after),
                'Save/reload prediction reproduction failed.')
        report = build_report(context, split, fp, *after)
        (stage / REPORT_FILENAME).write_bytes((json.dumps(report, indent=4, allow_nan=False)+'\n').encode('utf-8'))
        require(verify_existing(stage, context, X_fit, y_fit, split, params) == report,
                'Staged artifact verification failed.')
        require(source_context() == context, 'Source changed during fitting.')
        # Windows directory rename fails if destination exists. Also reject an
        # existing destination before publication; no concurrent writers supported.
        require(not directory.exists(), 'Candidate destination already exists.')
        os.rename(stage, directory)
        return report, 'CREATED'
    finally:
        if stage.exists():
            shutil.rmtree(stage)
