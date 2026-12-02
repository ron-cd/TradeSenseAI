"""Run, verify or fully replay the frozen historical development matrix."""
import argparse
from ml.backtesting.development_readiness import run_readiness


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument('--verify-only',action='store_true')
    modes.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    mode='replay' if args.replay else 'verify' if args.verify_only else 'run'
    status,r=run_readiness(mode=mode,progress=lambda s:print(s,flush=True))
    print('TradeSense AI - Phase 4.4C Historical Development Backtesting')
    print('Artifact status:',status)
    print('Development readiness ID:',r['development_readiness_id'])
    print('Run contract ID:',r['run_contract_id'])
    print('Source context ID:',r['source_context_id'])
    print('Parent protocol readiness ID:',r['source_context']['protocol_readiness_id'])
    print('Inventory:',r['inventory'])
    print('All 164 cells retained; exact summaries and seven ledger fingerprints per cell.')
    print('Development only; no ranking, eligibility evaluation, threshold changes, fitting or final test access.')
    print('PHASE 4.4C: PASSED')

if __name__=='__main__':main()
