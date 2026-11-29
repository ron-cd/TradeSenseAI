"""CLI for the training-only optimized candidate; reuse existing file guards."""
import argparse
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling import final_candidate as candidate
from ml.modeling.explore_walk_forward import guard_path, guarded


def print_report(report, status):
    print('\nTradeSense AI - Phase 3.8A Optimized Candidate Training')
    print('Artifact status:', status)
    print('Candidate ID:', report['candidate_id'])
    print('Feature contract ID:', report['source_context']['feature_contract_id'])
    print('Candidate model SHA-256:', report['model_fingerprint']['sha256'])
    split = report['split_contract']
    print('Fitting rows:', split['fit_rows'])
    print('Purged rows:', split['purged_rows'])
    print('Calibration reserve rows (not fitted or scored):', split['reserve_rows'])
    print('Fit class counts:', split['fit_class_counts'])
    print('Boosting rounds:', report['model_structure']['boosting_rounds'])
    print('Trees:', report['model_structure']['tree_count'])
    print('In-sample diagnostics only:')
    score = report['training_score']
    for name in ('sign_auc', 'movement_auc', 'movement_ap'):
        print(f'  {name}: {score[name]:.6f}')
    for name in ('log_loss', 'multiclass_brier_score', 'directional_macro_f1'):
        print(f'  {name}: {score["metrics"][name]:.6f}')
    print('Saved-model prediction reproduction: PASSED')
    print('Targeted validation/test access guard: PASSED')
    print('No reserve scoring, calibration fitting, final model selection or threshold tuning.')
    print('Directory:', candidate.RUN_DIRECTORY)
    print('PHASE 3.8A: PASSED')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    import pandas as pd
    import pyarrow.parquet as pq
    def audit(event, arguments):
        if event == 'open' and arguments:
            guard_path(arguments[0])
    sys.addaudithook(audit)
    with ExitStack() as stack:
        for module, name in ((pd, 'read_parquet'), (pq, 'ParquetFile'), (pq, 'read_table')):
            stack.enter_context(patch.object(module, name, guarded(getattr(module, name))))
        report, status = candidate.run_candidate(verify_only=args.verify_only)
    print_report(report, status)


if __name__ == '__main__':
    main()
