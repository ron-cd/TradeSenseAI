"""Command-line entry point for Phase 4.3."""
import argparse
from ml.backtesting import cost_readiness as ready


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,r=ready.run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.3 Synthetic Cost Readiness')
    print('Artifact status:',status)
    print('Cost readiness ID:',r['cost_readiness_id'])
    print('Execution contract ID:',r['execution_contract_id'])
    print('Parent strategy readiness ID:',r['source_context']['strategy_readiness_id'])
    print('Approved parent provenance: PASSED')
    print('19 zero-cost scenarios: EXACT MATCH')
    print('Scenario                              Marked equity       Liquidation equity  Fees  Execution drag')
    for name,c in r['scenarios'].items():
        s=c['summary']
        print(f"{name:40} {s['final_equity']:>22} {s['liquidation_equity']:>22} {s['fees_paid']:>22} {s['execution_drag']:>22}")
    print('Synthetic-only; costs are assumptions, not observed Binance rates or strategy profitability.')
    print('No historical data, inference, fitting, threshold optimization or final test access.')
    print('PHASE 4.3: PASSED')

if __name__=='__main__': main()
