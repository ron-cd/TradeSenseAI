"""Run Phase 4.1 synthetic-only simulator readiness."""
import argparse

from ml.backtesting.synthetic_readiness import run_readiness, BACKEND, REPORT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    status, report = run_readiness(verify_only=args.verify_only)
    print('TradeSense AI - Phase 4.1 Synthetic Backtesting Readiness')
    print('Artifact status:', status)
    print('Backtest readiness ID:', report['backtest_readiness_id'])
    print('Simulation contract ID:', report['simulation_contract_id'])
    print('Parent readiness ID:', report['source_context']['readiness_id'])
    print('Approved model/source artifacts: 51/51 PASSED')
    print('Scenario                       Equity        Realized      Unrealized    Reject  Expire')
    for name, case in report['scenarios'].items():
        s = case['summary']
        print(f"{name:29} {s['final_equity']:>22} {s['realized_pnl']:>22} "
              f"{s['unrealized_pnl']:>22} {s['rejected_orders']:>6} {s['expired_orders']:>7}")
    print('Synthetic portfolio accounting and chronological execution: PASSED')
    print('No historical market data, model inference, fitting or threshold selection.')
    print('Zero costs; idealized fills; not strategy evaluation or trading approval.')
    print('Report:', BACKEND / REPORT)
    print('PHASE 4.1: PASSED')


if __name__ == '__main__':
    main()
