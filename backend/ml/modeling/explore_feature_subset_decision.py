"""Create or verify the report-only Phase 3.7C decision contract."""
import argparse
from ml.modeling import feature_subset_decision as decision


def print_report(report, status):
    print('\nTradeSense AI - Phase 3.7C Feature-Subset Decision')
    print('Artifact status:', status)
    print('Decision ID:', report['decision_id'])
    print('Feature contract ID:', report['feature_contract_id'])
    print('Ablation ID:', report['source_context']['parent_ids']['ablation'])
    print('Candidate                         N    Sign AUC   Move AUC   Log loss')
    for name in decision.CANDIDATES:
        m = report['candidate_summary'][name]['mean_metrics']
        print(f'{name:30s} {len(report["feature_subsets"][name]):3d} '
              f'{m["sign_auc"]:11.6f} {m["movement_auc"]:10.6f} {m["log_loss"]:10.6f}')
    contract = report['feature_contract']
    print('Selected feature subset:', contract['selected_subset'])
    print('Ordered feature count:', contract['feature_count'])
    print('Configuration:', contract['configuration_name'])
    print('Approved parent identities and recorded source bytes: PASSED')
    print('Reconstructed classification and paired metrics: PASSED')
    print('No model fitting, calibration fitting, prediction recomputation or market data loading.')
    print('Report-only verification; dataset bytes and environment not reverified here.')
    print('Decision is post-ablation development evidence, not final model approval.')
    print('Report:', decision.BACKEND / decision.REPORT_PATH)
    print('PHASE 3.7C: PASSED')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args(argv)
    report, status = decision.run_decision(verify_only=args.verify_only)
    print_report(report, status)


if __name__ == '__main__':
    main()
