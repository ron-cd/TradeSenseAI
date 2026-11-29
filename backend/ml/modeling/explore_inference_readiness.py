"""Phase 3.8D CLI: replay development validation, not the sealed final test."""
import argparse
import sys

from ml.modeling import inference_readiness as readiness
from ml.modeling.explore_calibration import guard_path


def print_report(report,status):
    r=report['replay']; c=report['source_context']; overall=r['sections']['overall']
    print('TradeSense AI - Phase 3.8D Inference Readiness')
    print('Artifact status:',status)
    print('Readiness ID:',report['readiness_id'])
    print('Model ID:',c['model_id'])
    print('Inference contract ID:',c['inference_contract_id'])
    print('Model SHA-256:',c['model_fingerprint']['sha256'])
    print('Validation observations:',r['partition']['observations'])
    print('Normalized probability SHA-256:',overall['probabilities_sha256'])
    print('Class prediction SHA-256:',overall['predictions_sha256'])
    print('Full-batch and monthly fingerprints: EXACT MATCH')
    print('Repeated full-batch output: EXACT MATCH')
    print('Maximum normalized row-sum error:',r['maximum_normalized_row_sum_error'])
    for key in ('chunked','single'):
        print(key.capitalize()+' consistency:',r[key])
    print('Original model/source fingerprints: UNCHANGED')
    print('No model/calibrator fitting; targeted sealed-test guard: PASSED')
    print('Development replay only; no new independent evaluation or trading approval.')
    print('Report:',readiness.BACKEND/readiness.REPORT_PATH)
    print('PHASE 3.8D: PASSED')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(argv)
    def audit(event,arguments):
        if event=='open' and arguments:
            guard_path(arguments[0])
    sys.addaudithook(audit)
    print_report(*readiness.run_readiness(verify_only=args.verify_only))


if __name__=='__main__':
    main()
