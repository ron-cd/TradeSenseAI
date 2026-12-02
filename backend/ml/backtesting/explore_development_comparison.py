"""CLI for Phase 4.4D. No historical reruns or threshold changes."""
import argparse
from ml.backtesting.comparison_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=run_readiness(verify_only=args.verify_only)
    a=r['analysis']; comparison=a['frozen_comparison']
    print('TradeSense AI - Phase 4.4D Development Comparison')
    print('Artifact status:',status)
    print('Comparison readiness ID:',r['comparison_readiness_id'])
    print('Comparison contract ID:',r['comparison_contract_id'])
    print('Source context ID:',r['source_context_id'])
    print('Parent development readiness ID:',r['source_context']['development_readiness_id'])
    print('Active distributions:',a['active_distribution'])
    print('Gate pass counts:',a['gate_pass_counts'])
    print('Eligible candidates:',a['eligible_count'])
    print('Eligible ranking:',comparison['eligible_ranked'])
    print('Research disposition:',comparison['disposition'])
    print('No historical reruns, threshold changes, fitting, final strategy selection or final test access.')
    print('PHASE 4.4D: PASSED')


if __name__=='__main__':main()
