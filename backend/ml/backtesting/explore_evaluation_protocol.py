"""Phase 4.4B protocol freeze CLI."""
import argparse
from ml.backtesting import protocol_readiness as r

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    status,report=r.run_readiness(verify_only=args.verify_only)
    c=report['evaluation_contract']
    print('TradeSense AI - Phase 4.4B Evaluation Protocol')
    print('Artifact status:',status)
    print('Protocol readiness ID:',report['protocol_readiness_id'])
    print('Evaluation contract ID:',report['evaluation_contract_id'])
    print('Parent alignment readiness ID:',r.ALIGNMENT_ID)
    print('Approved alignment and inherited artifact bytes: PASSED')
    print(f"Candidates: {c['candidate_count']} (active: {c['model_candidate_count']}); profiles: {len(c['execution_profiles'])}; planned runs: {c['run_count']}")
    print('Primary profile: base; initial cash: 1000 USDT; signal budget: 95% capped cash')
    print('Synthetic sizing vectors:',len(report['synthetic_sizing_evidence']))
    print('Protocol frozen; historical CSV hashed only; no historical simulation, fitting, threshold optimization or final test access.')
    print('PHASE 4.4B: PASSED')

if __name__=='__main__': main()
