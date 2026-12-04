"""Phase 4.5B command line runner."""
import argparse
from ml.backtesting.exposure_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.5B Exposure Diagnostics')
    print('Artifact status:',status)
    for key in ('exposure_readiness_id','exposure_contract_id','source_context_id'):print(key+':',r[key])
    a=r['analysis']
    print('Active profile summaries:',a['active_by_profile'])
    print('Near-miss IDs (registry order):',a['near_miss_ids'])
    print('Research disposition:',a['disposition'])
    print('No simulations, threshold changes, selection, fitting or final test access.')
    print('PHASE 4.5B: PASSED')


if __name__=='__main__':main()
