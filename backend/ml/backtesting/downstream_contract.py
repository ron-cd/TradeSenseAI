"""Phase 4.7B: declarative, immutable downstream integration contract.
No network, inference, market-data ingestion, order handling or authorization grants.
"""
from copy import deepcopy
import json
from pathlib import Path

from ml.backtesting import alignment_readiness as ar
from ml.backtesting import development_readiness as dr
from ml.backtesting import engineering_inventory as parent
from ml.backtesting import synthetic_readiness as p

BACKEND = parent.BACKEND
VERSION = 'downstream-contract-v1'
REPORT = f'reports/backtesting-v1/{VERSION}/downstream_contract.json'
PARENT_ID = '487fb6767675a737f6ce3ce77a99b7db8922877979737421da77be3fff52150b'
PARENT_CONTEXT_ID = 'eb228e00d34f50a9adf287aa474983c5d9128fc0ff20e7697507bde639c58adf'
PARENT_FP = {'bytes': 5134, 'sha256': 'a868ab4b5c33d366748490df9a68e4eb5a1c148becc82d054f302aa3075f3269'}
MANIFEST_FP = {'bytes': 37558, 'sha256': 'bc9a82677ccad1889da5c006c6a54d68d50306bcff09614c4e99e0f078f12073'}
FEATURE_ID = '81cb161638e086b99645a244421a9a63229749bfe7fc602e2d682850e2c86b8c'
IMPLEMENTATIONS = (
    'ml/backtesting/downstream_contract.py',
    'ml/backtesting/explore_downstream_contract.py',
)
require = p.require


def authenticate_inventory(raw):
    require(p.fingerprint(raw) == PARENT_FP, 'Approved inventory bytes changed')
    a = p.verified(raw, 'engineering_inventory_id', PARENT_ID)
    require(a['source_context_id'] == PARENT_CONTEXT_ID == p.identity(a['source_context']), 'Inventory context mismatch')
    require(a['version'] == 'engineering-inventory-v1' and a['disposition'] == 'NO_TRADE'
            and a['eligible_candidates'] == 0 and a['economic_readiness'] == 'NOT_ESTABLISHED'
            and a['production_authorization'] is False and a['final_test_sealed'] is True
            and a['phase_4_6'] == 'DEFERRED_NO_ELIGIBLE_STRATEGY', 'Protected inventory decision changed')
    require(a['permissions'] == parent.parent.contract()['permissions'], 'Permission contract changed')
    require(a['policy'] == parent.parent.policy(), 'Inventory policy changed')
    require(a['verification']['approved_parent_chain_verified'] is True
            and a['verification']['live_services_verified'] is False, 'Inventory verification boundary changed')
    return a


def authenticate_manifest(raw):
    require(p.fingerprint(raw) == MANIFEST_FP, 'Approved manifest bytes changed')
    m = p.verified(raw, 'model_id', p.MODEL_ID)
    c = m['inference_contract']
    f = c['feature_contract']
    require(m['inference_contract_id'] == p.CONTRACT_ID == p.identity(c)
            and c['feature_contract_id'] == FEATURE_ID == p.identity(f), 'Model contract identity mismatch')
    require(m['model_fingerprint'] == c['model_fingerprint'] == p.MODEL_FP
            and c['probability_variant'] == 'raw' and c['temperature_scaling_enabled'] is False
            and c['weight_correction_enabled'] is False and c['trading_thresholds'] is None,
            'Unsupported inference configuration')
    require(f['class_names'] == ['DOWN', 'NEUTRAL', 'UP'] and f['class_ids'] == [0, 1, 2]
            and f['feature_dtype'] == 'float64' and f['feature_count'] == len(f['feature_columns']) == len(set(f['feature_columns'])) == 28,
            'Feature schema mismatch')
    require(c['market'] == {'exchange': 'Binance', 'symbol': 'BTCUSDT', 'market_type': 'spot',
            'candle_interval_minutes': 1, 'prediction_horizon_minutes': 15, 'label_threshold': .003,
            'label_absolute_tolerance': 1e-12, 'prediction_time_offset_minutes': 1,
            'target_time_offset_minutes': 16, 'warmup_candles': 1000}, 'Market scope mismatch')
    require(m['policy']['test_partition_used'] is False and m['policy']['trading_approved'] is False,
            'Model policy changed')
    return m


def contract(inventory, manifest):
    """Requirements for future implementation, not a runtime validator."""
    c = manifest['inference_contract']
    f = c['feature_contract']
    return {
        'version': VERSION,
        'status': 'SPECIFICATION_ONLY',
        'permissions': deepcopy(inventory['permissions']),
        'startup': {
            'authorization_interface': 'ml.backtesting.consolidated_readiness.authorize',
            'require_verified_inventory_and_handoff': True,
            'unknown_capability': 'DENY', 'missing_or_invalid_evidence': 'DENY',
            'authorization_scope': 'development_only',
            'verification_timing': 'startup_and_reinitialization_after_evidence_or_configuration_change',
            'per_candle_full_verification': False,
            'runtime_enforcement': 'future_phase_required',
        },
        'market_data': {
            'providers': {
                'Binance': {'scope': 'read_only_development', 'model_market': True},
                'Coins.ph': {'scope': 'future_read_only_development', 'model_market': False},
            },
            'private_account_or_order_endpoints': False,
            'credentials_required_for_contract': False,
            'normalized_candle_fields': ['exchange', 'symbol', 'market_type', 'open_time_utc_ms',
                'end_time_exclusive_utc_ms', 'open', 'high', 'low', 'close', 'base_volume',
                'quote_volume', 'trade_count', 'taker_buy_base_volume', 'taker_buy_quote_volume', 'completed'],
            'interval_ms': 60000,
            'time_convention': 'UTC integer epoch milliseconds; end exclusive = open + interval',
            'requirements': ['completed_only', 'finite_valid_ohlcv', 'nonnegative_volume',
                'strict_chronological_continuity', 'unique_market_and_open_time',
                'reject_conflicting_duplicates', 'reconcile_gaps_before_resume',
                'verify_provider_field_semantics', 'no_fabricated_taker_volume'],
            'freshness_limit_ms': None,
            'clock_skew_limit_ms': None,
            'unset_or_unverified_limits': 'NO_PREDICTION',
            'provider_compatibility': 'must_be_verified_before_model_use',
        },
        'inference': {
            'model_id': manifest['model_id'], 'inference_contract_id': manifest['inference_contract_id'],
            'feature_contract_id': c['feature_contract_id'], 'model_fingerprint': deepcopy(c['model_fingerprint']),
            'market': deepcopy(c['market']), 'feature_version': 'feature-v1', 'label_version': 'label-v1',
            'feature_columns': deepcopy(f['feature_columns']), 'feature_dtype': f['feature_dtype'],
            'class_ids': deepcopy(f['class_ids']), 'class_names': deepcopy(f['class_names']),
            'probability_variant': c['probability_variant'], 'calibrated': False,
            'normalization': deepcopy(c['probability_normalization']), 'prediction': deepcopy(c['prediction']),
            'cross_exchange_model_use': 'DENY', 'trading_thresholds': None,
            'warmup_is_minimum_not_parity_proof': True,
            'require_training_inference_feature_parity': True,
            'loader': 'ml.modeling.inference.InferenceEngine.load',
        },
        'prediction_delivery': {
            'states': ['AVAILABLE', 'UNAVAILABLE'],
            'available_required_fields': ['state', 'exchange', 'symbol', 'market_type', 'candle_open_time_utc_ms',
                'prediction_time_utc_ms', 'target_time_utc_ms', 'generated_at_utc_ms', 'data_status',
                'model_id', 'inference_contract_id', 'feature_contract_id', 'feature_version', 'label_version',
                'downstream_contract_id', 'p_down', 'p_neutral', 'p_up', 'predicted_class_id',
                'predicted_class', 'probability_variant', 'calibrated', 'recommendation', 'production_authorization'],
            'prediction_time': 'candle_end_exclusive', 'target_time': 'prediction_time_plus_15_minutes',
            'probabilities': 'finite in [0,1]; normalized sum tolerance inherited; class tie break inherited',
            'unavailable_required_fields': ['state', 'data_status', 'reason', 'recommendation', 'production_authorization'],
            'unavailable_probability_fields': 'omit',
            'data_status_for_available': 'FRESH_VALID_COMPLETE',
            'data_status_for_unavailable': 'UNAVAILABLE',
            'stale_prediction_as_current': False,
            'record_historical_predictions': 'append_only_with_provenance_future_implementation',
            'recommendation': 'NO_TRADE', 'production_authorization': False,
            'failure_reasons': ['EVIDENCE_UNVERIFIED', 'DATA_UNAVAILABLE', 'DATA_STALE', 'CLOCK_UNVERIFIED',
                'INCOMPLETE_CANDLE', 'DATA_GAP', 'INVALID_DATA', 'UNSUPPORTED_MARKET', 'WARMUP_INCOMPLETE',
                'FEATURE_MISMATCH', 'MODEL_UNAVAILABLE', 'INFERENCE_FAILURE'],
        },
        'phase_boundaries': {
            '4.7C': 'implement_and_test_contract_enforcement_with_fictional_inputs',
            '4.7D': 'final_readiness_handoff_and_review',
            '5': 'read_only_multi_exchange_market_data_development',
            '6': 'real_time_probability_inference_and_shadow_monitoring',
            '7': 'frontend_monitoring_and_non_executing_deployment',
        },
        'presentation': {'raw_probabilities_are_not_calibrated_confidence': True,
            'distinguish_prediction_from_recommendation': True, 'show_freshness_and_unavailable_reason': True,
            'entry_exit_order_or_position_sizing_advice': False},
        'protected': {'disposition': 'NO_TRADE', 'economic_readiness': 'NOT_ESTABLISHED',
            'eligible_candidates': 0, 'production_authorization': False, 'final_test_sealed': True,
            'phase_4_6': 'DEFERRED_NO_ELIGIBLE_STRATEGY'},
        'limitations': deepcopy(inventory['limitations']),
    }


def read_sources(root):
    names = (parent.REPORT, p.MANIFEST, *IMPLEMENTATIONS)
    return {n: ar.checked_path(root, n).read_bytes() for n in names}


def snapshot(root):
    raw = read_sources(root)
    a = authenticate_inventory(raw[parent.REPORT])
    m = authenticate_manifest(raw[p.MANIFEST])
    status, verified = parent.run_inventory(verify_only=True, backend=root)
    require(status == 'VERIFIED' and p.canonical(verified) == p.canonical(a), 'Parent inventory verification mismatch')
    require(read_sources(root) == raw, 'Sources changed during verification')
    ctx = {'parent_report': parent.REPORT, 'parent_fingerprint': deepcopy(PARENT_FP),
           'engineering_inventory_id': PARENT_ID, 'parent_source_context_id': PARENT_CONTEXT_ID,
           'model_manifest': p.MANIFEST, 'manifest_fingerprint': deepcopy(MANIFEST_FP),
           'model_id': m['model_id'], 'inference_contract_id': m['inference_contract_id'],
           'implementation_fingerprints': {n: p.fingerprint(raw[n]) for n in IMPLEMENTATIONS}}
    return ctx, a, m


def build_report(ctx, a, m):
    c = contract(a, m)
    report = {'version': VERSION, 'status': 'PASSED', 'source_context': deepcopy(ctx),
              'source_context_id': p.identity(ctx), 'integration_contract': c,
              'integration_contract_id': p.identity(c), 'policy': deepcopy(a['policy']),
              'verification': {'parent_inventory_verified': True, 'manifest_authenticated': True,
                  'runtime_enforcement_verified': False, 'live_services_verified': False,
                  'network_calls_performed': False, 'model_predictions_generated': False,
                  'new_authorization_granted': False}}
    report['downstream_contract_id'] = p.identity(report)
    return report


def run_contract(*, verify_only=False, backend=BACKEND):
    root = Path(backend).resolve()
    target = ar.checked_path(root, REPORT)
    require(not verify_only or target.is_file(), 'Downstream contract missing')
    ctx, a, m = snapshot(root)
    expected = build_report(ctx, a, m)
    encoded = json.dumps(expected, indent=2, ensure_ascii=True, allow_nan=False).encode() + b'\n'
    current = read_sources(root)
    require(p.fingerprint(current[parent.REPORT]) == PARENT_FP
            and p.fingerprint(current[p.MANIFEST]) == MANIFEST_FP
            and {n: p.fingerprint(current[n]) for n in IMPLEMENTATIONS} == ctx['implementation_fingerprints'],
            'Sources changed before publication')
    require(ar.checked_path(root, REPORT) == target, 'Contract target redirected')
    if target.exists():
        require(target.read_bytes() == encoded, 'Existing contract differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'), expected
    require(not verify_only, 'Downstream contract missing')
    dr.atomic_publish(target, expected)
    return 'CREATED', expected
