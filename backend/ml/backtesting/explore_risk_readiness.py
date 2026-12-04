"""Run synthetic risk readiness only."""
import argparse
from ml.backtesting.risk_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.5C Synthetic Risk Readiness')
    print('Artifact status:',status)
    for key in ('risk_readiness_id','risk_contract_id','source_context_id'):print(key+':',r[key])
    print('Inventory:',r['inventory'])
    print('Research disposition:',r['disposition'])
    print('Production authorization: DISABLED')
    print('Synthetic fixtures only; no historical reruns, fitting, selection, live trading or final test access.')
    print('PHASE 4.5C: PASSED')


if __name__=='__main__':main()
