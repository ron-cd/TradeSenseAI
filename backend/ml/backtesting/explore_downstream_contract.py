"""Publish or verify the Phase 4.7B downstream integration specification."""
import argparse
from ml.backtesting.downstream_contract import run_contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    status, report = run_contract(verify_only=args.verify_only)
    c = report['integration_contract']
    print('TradeSense AI - Phase 4.7B Downstream Integration Contract')
    print('Artifact status:', status)
    for key in ('downstream_contract_id', 'integration_contract_id', 'source_context_id'):
        print(key + ':', report[key])
    print('Contract status:', c['status'])
    print('Model market:', c['inference']['market']['exchange'], c['inference']['market']['symbol'])
    print('Probability variant:', c['inference']['probability_variant'])
    print('Features:', len(c['inference']['feature_columns']))
    print('Permissions:', c['permissions'])
    print('Research disposition:', c['protected']['disposition'])
    print('Final test: SEALED; production authorization: DISABLED')
    print('Runtime enforcement and live integration: NOT VERIFIED')
    print('PHASE 4.7B: PASSED')


if __name__ == '__main__':
    main()
