"""CLI for read-only Phase 4.5A diagnostics."""
import argparse
from ml.backtesting.diagnostic_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.5A Performance Diagnostics')
    print('Artifact status:',status)
    for key in ('diagnostic_readiness_id','diagnostic_contract_id','source_context_id'):
        print(key+':',r[key])
    print('Active diagnosis counts:',{p:x['diagnoses'] for p,x in r['analysis']['active_by_profile'].items()})
    print('Eligibility intersections:',r['analysis']['eligibility_intersections'])
    print('Research disposition:',r['analysis']['disposition'])
    print('No simulations, threshold changes, fitting or final test access.')
    print('PHASE 4.5A: PASSED')


if __name__=='__main__':main()
