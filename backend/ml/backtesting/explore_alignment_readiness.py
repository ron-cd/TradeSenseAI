"""Development candle/feature/prediction alignment, not strategy backtesting."""
import argparse
import sys
from ml.backtesting import alignment_readiness as ready


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args(argv)
    from ml.modeling.explore_calibration import guard_path
    def audit(event,arguments):
        if event=='open' and arguments: guard_path(arguments[0])
    sys.addaudithook(audit)
    status,r=ready.run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.4A Historical Alignment')
    print('Artifact status:',status)
    print('Alignment readiness ID:',r['alignment_readiness_id'])
    print('Alignment contract ID:',r['alignment_contract_id'])
    print('Parent cost readiness ID:',r['source_context']['cost_readiness_id'])
    e=r['evidence']
    print('Continuous prefix candles:',e['historical_context_rows'])
    print('Exact 28-feature rebuild:',e['features_sha256'])
    for k,v in e['sections'].items(): print(k,v)
    print('Execution boundaries:',e['boundaries'])
    print('Label-free CSV fingerprint:',r['stream_fingerprint'])
    print('No historical strategy evaluation, threshold selection, fitting or final test access.')
    print('PHASE 4.4A: PASSED')

if __name__=='__main__': main()
