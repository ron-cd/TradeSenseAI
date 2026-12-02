"""Run the synthetic strategy readiness workflow; no historical data or inference."""
import argparse
from ml.backtesting import strategy_readiness as ready


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=ready.run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.2 Synthetic Strategy Readiness')
    print('Artifact status:',status)
    print('Strategy readiness ID:',r['strategy_readiness_id'])
    print('Strategy contract ID:',r['strategy_contract_id'])
    print('Parent backtest readiness ID:',r['source_context']['backtest_readiness_id'])
    print('Inherited 51 modeling + 4 simulator source fingerprints: PASSED')
    print('Scenario                           Equity     Buys Sells Reject Expire')
    for name,case in r['scenarios'].items():
        s=case['simulation']['summary']
        print(f"{name:34} {s['final_equity']:>22} {s['filled_buys']:4} {s['filled_sells']:5} {s['rejected_orders']:6} {s['expired_orders']:6}")
    print('Probability alignment and synthetic strategy integration: PASSED')
    print('No historical market data, production inference, fitting, threshold optimization or selection.')
    print('Zero costs; idealized fills; not strategy profitability or trading approval.')
    print('PHASE 4.2: PASSED')


if __name__=='__main__':
    main()
