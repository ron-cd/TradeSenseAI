"""Phase 3.8C CLI; standard library only."""
import argparse
from ml.modeling import final_model as final


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    report,status=final.run_final_model(verify_only=args.verify_only)
    print('TradeSense AI - Phase 3.8C Final Model Selection and Persistence')
    print('Artifact status:',status)
    print('Model ID:',report['model_id'])
    print('Inference contract ID:',report['inference_contract_id'])
    print('Model SHA-256:',report['model_fingerprint']['sha256'])
    print('Selected probability variant: raw (normalized; no temperature scaling)')
    print('Ordered features:',report['inference_contract']['feature_contract']['feature_count'])
    comp=report['development_evidence']['validation']['comparisons']['overall']
    print('Development validation (inherited, not rescored):')
    for name in final.PRIMARY:
        print(f'  {name}: raw={comp["raw"][name]:.9f} scaled={comp["temperature_scaled"][name]:.9f}')
    print('Approved parent and source fingerprints: PASSED')
    print('Byte-identical native model bundle: PASSED')
    print('No model deserialization, training, calibration fitting or market data loading.')
    print('Report-only provenance; dataset bytes and environment not reverified here.')
    print('Not approved for trading; final test not evaluated.')
    print('Directory:',final.BACKEND/final.DIRECTORY)
    print('PHASE 3.8C: PASSED')


if __name__=='__main__':
    main()
