"""Phase 3.8B CLI: permit development validation, forbid sealed test files."""
import argparse
import sys
from contextlib import ExitStack
from unittest.mock import patch

from ml.modeling import candidate_calibration as experiment
from ml.modeling.explore_calibration import guard_path, guarded


def print_report(report,status):
    print('\nTradeSense AI - Phase 3.8B Candidate Calibration')
    print('Artifact status:',status)
    print('Calibration ID:',report['calibration_id'])
    print('Parent candidate ID:',report['source_context']['candidate_id'])
    print('Candidate model SHA-256:',report['source_context']['model_fingerprint']['sha256'])
    print('Temperature:',report['temperature_fit']['temperature'])
    print('Inverse temperature:',report['temperature_fit']['inverse_temperature'])
    print('At bound:',report['temperature_fit']['at_bound'])
    for name,part in report['partitions'].items():
        print(f'\n{name.upper()} ({part["partition"]["observations"]} rows)')
        print(f'{"Variant":20} {"Log loss":>10} {"Brier":>10} {"Top ECE":>10} {"Class ECE":>10} {"Sign AUC":>10} {"Move AUC":>10}')
        for variant,record in part['results'].items():
            m = experiment.metric_values(record['overall'])
            print(f'{variant:20} '+ ' '.join(f'{m[k]:10.6f}' for k in ('log_loss','multiclass_brier_score','top_label_ece','classwise_ece_mean','sign_auc','movement_auc')))
        for month,row in part['deltas']['months'].items():
            print(f'  {month}: calibrated minus raw log loss {row["log_loss"]:+.6f}')
    print('Base model and approved source fingerprints: UNCHANGED')
    print('Base model fit/update guard: PASSED')
    print('Targeted sealed test-file guard: PASSED')
    print('No weighting correction, threshold tuning or final variant selection.')
    print('Development periods previously examined; not pristine holdouts.')
    print('Report:',experiment.REPORT_PATH)
    print('PHASE 3.8B: PASSED')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    parser.add_argument('--recompute-temperature',action='store_true')
    args = parser.parse_args(argv)
    if args.recompute_temperature and not args.verify_only:
        parser.error('--recompute-temperature requires --verify-only')
    import pandas as pd
    import pyarrow.parquet as pq
    def audit(event,arguments):
        if event == 'open' and arguments:
            guard_path(arguments[0])
    sys.addaudithook(audit)
    with ExitStack() as stack:
        for module,name in ((pd,'read_parquet'),(pq,'ParquetFile'),(pq,'read_table')):
            stack.enter_context(patch.object(module,name,guarded(getattr(module,name))))
        report,status = experiment.run_calibration(verify_only=args.verify_only,recompute_temperature=args.recompute_temperature)
    print_report(report,status)


if __name__ == '__main__':
    main()
