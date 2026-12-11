"""Publish or verify deterministic fictional handoff evidence, never live readiness."""
from copy import deepcopy
import json
from pathlib import Path

from ml.backtesting import alignment_readiness as ar
from ml.backtesting import development_readiness as dr
from ml.backtesting import handoff_enforcement as e
from ml.backtesting import downstream_contract as parent
from ml.backtesting import synthetic_readiness as p

BACKEND = parent.BACKEND
VERSION = 'handoff-readiness-v1'
REPORT = f'reports/backtesting-v1/{VERSION}/handoff_readiness.json'
IMPLEMENTATIONS = tuple('ml/backtesting/' + name + '.py' for name in (
    'handoff_enforcement', 'handoff_readiness', 'explore_handoff_readiness'))
LIMITS = e.FictionalLimits(freshness_ms=2000, skew_ms=500)

# Fixed, non-market fixtures. Names, paths, changes and expected outcomes are
# deliberately explicit. No threshold fitting or model calls take place.
CASES = (
    ('valid_up', None, None, 'AVAILABLE', 2),
    ('valid_down', ('probabilities',), [0.7, 0.2, 0.1], 'AVAILABLE', 0),
    ('valid_neutral', ('probabilities',), [0.2, 0.7, 0.1], 'AVAILABLE', 1),
    ('tie_neutral_up', ('probabilities',), [0.0, 0.5, 0.5], 'AVAILABLE', 1),
    ('tie_down_up', ('probabilities',), [0.5, 0.0, 0.5], 'AVAILABLE', 0),
    ('tie_down_neutral', ('probabilities',), [0.5, 0.5, 0.0], 'AVAILABLE', 1),
    ('freshness_boundary', ('clock',), {'now_utc_ms': 60002000, 'reference_utc_ms': 60002000, 'fictional_verified': True}, 'AVAILABLE', 2),
    ('clock_boundary', ('clock', 'reference_utc_ms'), 60000500, 'AVAILABLE', 2),
    ('no_candles', ('candles',), [], 'UNAVAILABLE', 'DATA_UNAVAILABLE'),
    ('null_candles', ('candles',), None, 'UNAVAILABLE', 'DATA_UNAVAILABLE'),
    ('bad_candle_container', ('candles',), {}, 'UNAVAILABLE', 'INVALID_DATA'),
    ('incomplete', ('candles', -1, 'completed'), False, 'UNAVAILABLE', 'INCOMPLETE_CANDLE'),
    ('nonboolean_complete', ('candles', -1, 'completed'), 1, 'UNAVAILABLE', 'INCOMPLETE_CANDLE'),
    ('coins_ph', ('candles', -1, 'exchange'), 'Coins.ph', 'UNAVAILABLE', 'UNSUPPORTED_MARKET'),
    ('wrong_symbol', ('candles', -1, 'symbol'), 'ETHUSDT', 'UNAVAILABLE', 'UNSUPPORTED_MARKET'),
    ('wrong_market', ('candles', -1, 'market_type'), 'futures', 'UNAVAILABLE', 'UNSUPPORTED_MARKET'),
    ('misaligned_open', ('candles', -1, 'open_time_utc_ms'), 59940001, 'UNAVAILABLE', 'INVALID_DATA'),
    ('bad_end', ('candles', -1, 'end_time_exclusive_utc_ms'), 60000001, 'UNAVAILABLE', 'INVALID_DATA'),
    ('future_candle', ('clock',), {'now_utc_ms': 59999999, 'reference_utc_ms': 59999999, 'fictional_verified': True}, 'UNAVAILABLE', 'INVALID_DATA'),
    ('bad_high', ('candles', -1, 'high'), 100.0, 'UNAVAILABLE', 'INVALID_DATA'),
    ('zero_price', ('candles', -1, 'open'), 0.0, 'UNAVAILABLE', 'INVALID_DATA'),
    ('negative_volume', ('candles', -1, 'base_volume'), -1.0, 'UNAVAILABLE', 'INVALID_DATA'),
    ('excess_taker_base', ('candles', -1, 'taker_buy_base_volume'), 11.0, 'UNAVAILABLE', 'INVALID_DATA'),
    ('excess_taker_quote', ('candles', -1, 'taker_buy_quote_volume'), 1001.0, 'UNAVAILABLE', 'INVALID_DATA'),
    ('fractional_trades', ('candles', -1, 'trade_count'), 0.5, 'UNAVAILABLE', 'INVALID_DATA'),
    ('boolean_trades', ('candles', -1, 'trade_count'), True, 'UNAVAILABLE', 'INVALID_DATA'),
    ('gap', 'remove_middle', None, 'UNAVAILABLE', 'DATA_GAP'),
    ('duplicate', 'duplicate', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('conflicting_duplicate', 'conflicting_duplicate', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('reordered', 'reorder', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('missing_taker_field', 'missing_taker', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('stale', ('clock',), {'now_utc_ms': 60002001, 'reference_utc_ms': 60002001, 'fictional_verified': True}, 'UNAVAILABLE', 'DATA_STALE'),
    ('short_warmup', 'short_warmup', None, 'UNAVAILABLE', 'WARMUP_INCOMPLETE'),
    ('clock_unverified', ('clock', 'fictional_verified'), False, 'UNAVAILABLE', 'CLOCK_UNVERIFIED'),
    ('clock_skew', ('clock', 'reference_utc_ms'), 60000499, 'UNAVAILABLE', 'CLOCK_UNVERIFIED'),
    ('bad_clock_type', ('clock', 'now_utc_ms'), True, 'UNAVAILABLE', 'CLOCK_UNVERIFIED'),
    ('unapproved_scope', ('scope',), 'LIVE', 'UNAVAILABLE', 'INVALID_DATA'),
    ('reversed_columns', 'reverse_columns', None, 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('wrong_dtype', ('features', 'dtype'), 'float32', 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('wrong_feature_id', ('features', 'feature_contract_id'), 'wrong', 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('short_features', ('features', 'values'), [0.0], 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('integer_feature', ('features', 'values', 0), 0, 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('parity_unverified', ('features', 'fictional_parity_verified'), False, 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('provider_semantics_unverified', ('features', 'fictional_provider_semantics_verified'), False, 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('model_missing', ('model', 'fictional_available'), False, 'UNAVAILABLE', 'MODEL_UNAVAILABLE'),
    ('wrong_model_id', ('model', 'model_id'), 'wrong', 'UNAVAILABLE', 'MODEL_UNAVAILABLE'),
    ('wrong_inference_id', ('model', 'inference_contract_id'), 'wrong', 'UNAVAILABLE', 'MODEL_UNAVAILABLE'),
    ('wrong_model_hash', ('model', 'model_fingerprint', 'sha256'), 'wrong', 'UNAVAILABLE', 'MODEL_UNAVAILABLE'),
    ('bad_probability_sum', ('probabilities',), [0.1, 0.1, 0.1], 'UNAVAILABLE', 'INFERENCE_FAILURE'),
    ('negative_probability', ('probabilities',), [-0.1, 0.5, 0.6], 'UNAVAILABLE', 'INFERENCE_FAILURE'),
    ('boolean_probability', ('probabilities',), [True, 0, 0], 'UNAVAILABLE', 'INFERENCE_FAILURE'),
    ('short_probability', ('probabilities',), [0.5, 0.5], 'UNAVAILABLE', 'INFERENCE_FAILURE'),
    ('null_probability', ('probabilities',), None, 'UNAVAILABLE', 'INFERENCE_FAILURE'),
    ('generated_before_close', ('generated_at_utc_ms',), 59999999, 'UNAVAILABLE', 'INVALID_DATA'),
    ('generated_future', ('generated_at_utc_ms',), 60001001, 'UNAVAILABLE', 'INVALID_DATA'),
    ('extra_trade_field', 'extra_trade', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('nonfinite_price', 'nonfinite_price', None, 'UNAVAILABLE', 'INVALID_DATA'),
    ('nonfinite_feature', 'nonfinite_feature', None, 'UNAVAILABLE', 'FEATURE_MISMATCH'),
    ('nonfinite_probability', 'nonfinite_probability', None, 'UNAVAILABLE', 'INFERENCE_FAILURE'),
)


def make_case(c, spec):
    _, path, value, _, _ = spec
    x = e.fixture(c)
    if path is None:
        pass
    elif type(path) is tuple:
        target = x
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = deepcopy(value)
    elif path == 'remove_middle':
        x['candles'].pop(500)
    elif path == 'duplicate':
        x['candles'].insert(500, deepcopy(x['candles'][500]))
    elif path == 'conflicting_duplicate':
        bar = deepcopy(x['candles'][500]); bar['close'] = 100.0
        x['candles'].insert(500, bar)
    elif path == 'reorder':
        x['candles'][500], x['candles'][501] = x['candles'][501], x['candles'][500]
    elif path == 'missing_taker':
        del x['candles'][-1]['taker_buy_base_volume']
    elif path == 'short_warmup':
        x['candles'].pop(0)
    elif path == 'reverse_columns':
        x['features']['columns'].reverse()
    elif path == 'extra_trade':
        x['recommendation'] = 'BUY'
    elif path == 'nonfinite_price':
        x['candles'][-1]['open'] = float('nan')
    elif path == 'nonfinite_feature':
        x['features']['values'][0] = float('inf')
    elif path == 'nonfinite_probability':
        x['probabilities'][0] = float('nan')
    else:
        raise ValueError('Unknown fixture mutation')
    return x


def check_result(c, result, state, expectation):
    p.require(result['scope'] == e.SCOPE and result['official_live_prediction'] is False, 'Scope violation')
    d = result['delivery']
    spec = c['prediction_delivery']
    p.require(d['state'] == state and d['recommendation'] == 'NO_TRADE' and d['production_authorization'] is False, 'Delivery policy violation')
    if state == 'AVAILABLE':
        p.require(set(d) == set(spec['available_required_fields']) and d['predicted_class_id'] == expectation
                  and d['predicted_class'] == c['inference']['class_names'][expectation]
                  and d['prediction_time_utc_ms'] == 60000000 and d['target_time_utc_ms'] == 60900000
                  and d['candle_open_time_utc_ms'] == 59940000 and d['calibrated'] is False
                  and d['probability_variant'] == 'raw', 'Available delivery mismatch')
    else:
        p.require(set(d) == set(spec['unavailable_required_fields']) and d['reason'] == expectation, 'Unavailable delivery mismatch')
    return result


def exercise(session, c):
    p.require(session.authenticated, 'Synthetic startup authentication failed')
    rows = []
    for spec in CASES:
        name, _, _, state, expectation = spec
        x = make_case(c, spec)
        result = check_result(c, session.evaluate(x), state, expectation)
        if state == 'AVAILABLE':
            d = result['delivery']
            p.require([d[k] for k in ('p_down', 'p_neutral', 'p_up')] == x['probabilities']
                      and d['generated_at_utc_ms'] == x['generated_at_utc_ms']
                      and all(d[k] == c['inference'][k] for k in ('model_id', 'inference_contract_id', 'feature_contract_id', 'feature_version', 'label_version'))
                      and d['downstream_contract_id'] == e.PARENT_ID, 'Probability or provenance mismatch')
        rows.append({'name': name, 'expected_state': state, 'expected_outcome': expectation, 'result': result})
    # No cached success survives explicit invalidation. The caller must
    # invalidate/reinitialize after any evidence or configuration change.
    session.invalidate()
    result = check_result(c, session.evaluate(e.fixture(c)), 'UNAVAILABLE', 'EVIDENCE_UNVERIFIED')
    rows.append({'name': 'invalidated_session', 'expected_state': 'UNAVAILABLE', 'expected_outcome': 'EVIDENCE_UNVERIFIED', 'result': result})
    return rows


def read_sources(root):
    return {name: ar.checked_path(root, name).read_bytes() for name in (parent.REPORT, *IMPLEMENTATIONS)}


def build_report(ctx, approved, rows):
    c = approved['integration_contract']
    contract = {'version': VERSION, 'scope': e.SCOPE, 'parent_contract_id': e.CONTRACT_ID,
                'fictional_limits': {'freshness_ms': LIMITS.freshness_ms, 'clock_skew_ms': LIMITS.skew_ms},
                'operational_limits': {'freshness_ms': None, 'clock_skew_ms': None},
                'permissions': deepcopy(c['permissions']), 'protected': deepcopy(c['protected']),
                'case_order': [s[0] for s in CASES] + ['invalidated_session'],
                'startup_capabilities': list(e.CAPABILITIES),
                'startup_only_authentication': True, 'invalidate_on_evidence_or_configuration_change': True,
                'official_live_prediction': False, 'live_services_verified': False,
                'boundary': 'Fictional fixture attestations are not live provider, clock, feature parity or model execution proof.'}
    p.require([r['name'] for r in rows] == contract['case_order'], 'Case inventory mismatch')
    report = {'version': VERSION, 'status': 'PASSED', 'source_context': deepcopy(ctx),
              'source_context_id': p.identity(ctx), 'handoff_contract': contract,
              'handoff_contract_id': p.identity(contract), 'cases': deepcopy(rows),
              'inventory': {'cases': len(rows), 'available': sum(r['expected_state'] == 'AVAILABLE' for r in rows),
                            'unavailable': sum(r['expected_state'] == 'UNAVAILABLE' for r in rows)},
              'policy': deepcopy(approved['policy']),
              'verification': {'approved_parent_verified': True, 'fictional_enforcement_verified': True,
                               'live_services_verified': False, 'operational_limits_approved': False,
                               'model_predictions_generated': False, 'network_calls_performed': False,
                               'new_authorization_granted': False}}
    report['handoff_readiness_id'] = p.identity(report)
    return report


def run_readiness(*, verify_only=False, backend=BACKEND):
    root = Path(backend).resolve()
    target = ar.checked_path(root, REPORT)
    p.require(not verify_only or target.is_file(), 'Handoff readiness missing')
    raw = read_sources(root)
    approved = e.authenticate(raw[parent.REPORT])
    session = e.FictionalSession.initialize(backend=root, limits=LIMITS)
    rows = exercise(session, approved['integration_contract'])
    ctx = {'parent_report': parent.REPORT, 'parent_fingerprint': deepcopy(e.PARENT_FP),
           'downstream_contract_id': e.PARENT_ID, 'integration_contract_id': e.CONTRACT_ID,
           'parent_source_context_id': e.CONTEXT_ID,
           'implementation_fingerprints': {n: p.fingerprint(raw[n]) for n in IMPLEMENTATIONS}}
    expected = build_report(ctx, approved, rows)
    encoded = json.dumps(expected, indent=2, ensure_ascii=True, allow_nan=False).encode() + b'\n'
    p.require(read_sources(root) == raw, 'Sources changed during handoff verification')
    p.require(ar.checked_path(root, REPORT) == target, 'Handoff target redirected')
    if target.exists():
        p.require(target.read_bytes() == encoded, 'Existing handoff differs; refusing overwrite')
        return ('VERIFIED' if verify_only else 'REUSED'), expected
    p.require(not verify_only, 'Handoff readiness missing')
    dr.atomic_publish(target, expected)
    return 'CREATED', expected
