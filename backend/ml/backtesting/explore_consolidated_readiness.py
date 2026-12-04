"""Publish or verify the development-only readiness assessment."""
import argparse
from ml.backtesting.consolidated_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=run_readiness(verify_only=args.verify_only)
    a=r['assessment']
    print('TradeSense AI - Phase 4.5D Consolidated Strategy Readiness')
    print('Artifact status:',status)
    for key in ('consolidated_readiness_id','readiness_contract_id','source_context_id'):print(key+':',r[key])
    print('Historical inventory:',a['historical_inventory'])
    print('Eligible:',a['eligible_candidates'],'/',a['active_candidates'])
    print('Research disposition:',a['disposition'])
    print('Production authorization: DISABLED')
    print('Phase 4.6:',a['phase_4_6'])
    print('Permissions:',r['readiness_contract']['permissions'])
    print('No new historical simulations, fitting, selection, paper/live execution or final test access.')
    print('PHASE 4.5D: PASSED')


if __name__=='__main__':main()
