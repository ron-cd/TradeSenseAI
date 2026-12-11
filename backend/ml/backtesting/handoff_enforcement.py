"""Phase 4.7C: isolated fictional contract exercise; never a live service.
No exchange client, model loader, credentials, orders or final-test data.
Caller must discard/reinitialize on evidence or configuration change. Python
objects are not a security boundary; fixture attestations are not live proofs.
"""
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path

from ml.backtesting import alignment_readiness as ar
from ml.backtesting import consolidated_readiness as gate
from ml.backtesting import downstream_contract as parent
from ml.backtesting import synthetic_readiness as p

BACKEND = parent.BACKEND
PARENT_ID = '99ffb4d075c8a4d835dbd5e09b8e48cc2ac2626b91c79d7f0c2354c379c0231b'
CONTRACT_ID = 'f2636c6be2d43e018819cf27cd2f15a5dd723df5cbe976aa170fd955249c5601'
CONTEXT_ID = '4c6bb5589be59fafb5893be9503c8a42b4626e1452749d4089c656bcccb44a5e'
PARENT_FP = {'bytes': 12113, 'sha256': '12bc9b5d7b47939824d5084cc286c74403fd0d0fcd648b5e44b6e3c35e975b14'}
CAPABILITIES = ('synthetic_testing', 'read_only_prediction_development')
SCOPE = 'FICTIONAL_ONLY'
# These timestamps and limits belong to the fictional fixture, not operations.
START = 0
NOW = 60_001_000


def authenticate(raw):
    p.require(p.fingerprint(raw) == PARENT_FP, 'Approved downstream bytes changed')
    r = p.verified(raw, 'downstream_contract_id', PARENT_ID)
    c = r['integration_contract']
    p.require(r['integration_contract_id'] == CONTRACT_ID == p.identity(c)
              and r['source_context_id'] == CONTEXT_ID == p.identity(r['source_context']), 'Parent identity mismatch')
    p.require(c['status'] == 'SPECIFICATION_ONLY' and c['permissions'] == gate.contract()['permissions']
              and c['protected'] == {'disposition': 'NO_TRADE', 'economic_readiness': 'NOT_ESTABLISHED',
              'eligible_candidates': 0, 'production_authorization': False, 'final_test_sealed': True,
              'phase_4_6': 'DEFERRED_NO_ELIGIBLE_STRATEGY'}, 'Protected contract changed')
    p.require(c['market_data']['freshness_limit_ms'] is None and c['market_data']['clock_skew_limit_ms'] is None
              and c['inference']['cross_exchange_model_use'] == 'DENY'
              and c['inference']['probability_variant'] == 'raw' and c['inference']['calibrated'] is False,
              'Unsupported operational configuration')
    p.require(r['policy'] == gate.policy() and r['verification']['runtime_enforcement_verified'] is False,
              'Parent policy changed')
    return r


def verified_parent(root):
    path = ar.checked_path(root, parent.REPORT)
    raw = path.read_bytes()
    approved = authenticate(raw)
    status, actual = parent.run_contract(verify_only=True, backend=root)
    p.require(status == 'VERIFIED' and p.canonical(actual) == p.canonical(approved), 'Parent verification mismatch')
    for capability in CAPABILITIES:
        p.require(gate.authorize(capability, backend=root) == {'allowed': True, 'reason': 'DEVELOPMENT_ONLY'},
                  'Development capability denied: ' + capability)
    p.require(path.read_bytes() == raw, 'Parent changed during startup')
    return approved


def unavailable(reason):
    return {'state': 'UNAVAILABLE', 'data_status': 'UNAVAILABLE', 'reason': reason,
            'recommendation': 'NO_TRADE', 'production_authorization': False}


def numeric(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except (OverflowError, TypeError):
        return False


def integer(x):
    return type(x) is int and x >= 0


def exact_keys(obj, keys):
    return type(obj) is dict and set(obj) == set(keys)


@dataclass(frozen=True)
class FictionalLimits:
    freshness_ms: int | None = None
    skew_ms: int | None = None

    def valid(self):
        return integer(self.freshness_ms) and self.freshness_ms > 0 and integer(self.skew_ms)


class FictionalSession:
    """Startup-authenticated, fixed-configuration test session, not live inference."""
    def __init__(self):
        self._contract = None
        self._limits = FictionalLimits()

    @classmethod
    def initialize(cls, *, backend=BACKEND, limits=FictionalLimits()):
        session = cls()
        try:
            p.require(type(limits) is FictionalLimits, 'Invalid fictional limits')
            r = verified_parent(Path(backend).resolve())
            session._contract = deepcopy(r['integration_contract'])
            session._limits = limits
        except Exception:
            session.invalidate()
        return session

    def invalidate(self):
        self._contract = None

    @property
    def authenticated(self):
        return self._contract is not None

    def evaluate(self, fixture):
        # Results are wrapped to distinguish them from any official delivery.
        if not self.authenticated:
            result = unavailable('EVIDENCE_UNVERIFIED')
        else:
            try:
                result = _evaluate(self._contract, self._limits, fixture)
            except Exception:
                result = unavailable('INVALID_DATA')
        return {'scope': SCOPE, 'official_live_prediction': False, 'delivery': result}


def _evaluate(c, limits, x):
    fail = unavailable
    inf, market = c['inference'], c['inference']['market']
    fields = c['market_data']['normalized_candle_fields']
    if not exact_keys(x, ('scope', 'candles', 'clock', 'features', 'model', 'probabilities', 'generated_at_utc_ms')) or x['scope'] != SCOPE:
        return fail('INVALID_DATA')
    clock = x['clock']
    if (not limits.valid() or not exact_keys(clock, ('now_utc_ms', 'reference_utc_ms', 'fictional_verified'))
            or clock['fictional_verified'] is not True or not integer(clock['now_utc_ms'])
            or not integer(clock['reference_utc_ms']) or abs(clock['now_utc_ms'] - clock['reference_utc_ms']) > limits.skew_ms):
        return fail('CLOCK_UNVERIFIED')
    now = clock['now_utc_ms']
    candles = x['candles']
    if candles is None or (type(candles) is list and not candles):
        return fail('DATA_UNAVAILABLE')
    if type(candles) is not list:
        return fail('INVALID_DATA')
    starts = []
    for bar in candles:
        if not exact_keys(bar, fields):
            return fail('INVALID_DATA')
        if any(bar[k] != market[k] for k in ('exchange', 'symbol', 'market_type')):
            return fail('UNSUPPORTED_MARKET')
        if bar['completed'] is not True:
            return fail('INCOMPLETE_CANDLE')
        start, end = bar['open_time_utc_ms'], bar['end_time_exclusive_utc_ms']
        if not integer(start) or not integer(end) or start % 60000 or end != start + 60000 or end > now:
            return fail('INVALID_DATA')
        prices = [bar[k] for k in ('open', 'high', 'low', 'close')]
        volumes = [bar[k] for k in ('base_volume', 'quote_volume', 'taker_buy_base_volume', 'taker_buy_quote_volume')]
        if (not all(numeric(v) and v > 0 for v in prices) or not all(numeric(v) and v >= 0 for v in volumes)
                or not integer(bar['trade_count'])):
            return fail('INVALID_DATA')
        o, h, l, close = prices
        base, quote, buy_base, buy_quote = volumes
        if not l <= min(o, close) <= max(o, close) <= h or buy_base > base or buy_quote > quote:
            return fail('INVALID_DATA')
        starts.append(start)
    if any(b <= a for a, b in zip(starts, starts[1:])):
        return fail('INVALID_DATA')
    if any(b - a != 60000 for a, b in zip(starts, starts[1:])):
        return fail('DATA_GAP')
    previous = starts[-1] + 60000
    if now - previous > limits.freshness_ms:
        return fail('DATA_STALE')
    if len(candles) < market['warmup_candles']:
        return fail('WARMUP_INCOMPLETE')
    f = x['features']
    if (not exact_keys(f, ('columns', 'dtype', 'values', 'feature_contract_id', 'fictional_parity_verified', 'fictional_provider_semantics_verified'))
            or f['columns'] != inf['feature_columns'] or f['dtype'] != inf['feature_dtype']
            or f['feature_contract_id'] != inf['feature_contract_id']
            or f['fictional_parity_verified'] is not True or f['fictional_provider_semantics_verified'] is not True
            or type(f['values']) is not list or len(f['values']) != len(inf['feature_columns'])
            or not all(type(v) is float and numeric(v) for v in f['values'])):
        return fail('FEATURE_MISMATCH')
    model = x['model']
    if (not exact_keys(model, ('model_id', 'inference_contract_id', 'model_fingerprint', 'fictional_available'))
            or model['fictional_available'] is not True or any(model[k] != inf[k] for k in ('model_id', 'inference_contract_id', 'model_fingerprint'))):
        return fail('MODEL_UNAVAILABLE')
    probs = x['probabilities']
    tol = inf['normalization']['normalized_row_sum_atol']
    if (type(probs) is not list or len(probs) != 3 or not all(numeric(v) and 0 <= v <= 1 for v in probs)
            or abs(math.fsum(probs) - 1) > tol):
        return fail('INFERENCE_FAILURE')
    generated = x['generated_at_utc_ms']
    if not integer(generated) or not previous <= generated <= now:
        return fail('INVALID_DATA')
    predicted = max(inf['prediction']['tie_break_class_ids'], key=lambda i: probs[i])
    last = candles[-1]
    return {'state': 'AVAILABLE', **{k: market[k] for k in ('exchange', 'symbol', 'market_type')},
            'candle_open_time_utc_ms': last['open_time_utc_ms'], 'prediction_time_utc_ms': previous,
            'target_time_utc_ms': previous + market['prediction_horizon_minutes'] * 60000,
            'generated_at_utc_ms': generated, 'data_status': 'FRESH_VALID_COMPLETE',
            **{k: inf[k] for k in ('model_id', 'inference_contract_id', 'feature_contract_id', 'feature_version', 'label_version')},
            'downstream_contract_id': PARENT_ID, 'p_down': probs[0], 'p_neutral': probs[1], 'p_up': probs[2],
            'predicted_class_id': predicted, 'predicted_class': inf['class_names'][predicted],
            'probability_variant': 'raw', 'calibrated': False, 'recommendation': 'NO_TRADE', 'production_authorization': False}


def fixture(c):
    """Fictional candles, features, clock and probabilities; no model call."""
    inf = c['inference']
    candles = []
    for i in range(1000):
        candles.append({'exchange': 'Binance', 'symbol': 'BTCUSDT', 'market_type': 'spot',
            'open_time_utc_ms': START + i * 60000, 'end_time_exclusive_utc_ms': START + (i+1)*60000,
            'open': 100.0, 'high': 101.0, 'low': 99.0, 'close': 100.5, 'base_volume': 10.0,
            'quote_volume': 1000.0, 'trade_count': 4, 'taker_buy_base_volume': 4.0,
            'taker_buy_quote_volume': 400.0, 'completed': True})
    return {'scope': SCOPE, 'candles': candles, 'clock': {'now_utc_ms': NOW, 'reference_utc_ms': NOW, 'fictional_verified': True},
            'features': {'columns': deepcopy(inf['feature_columns']), 'dtype': 'float64', 'values': [0.0]*28,
                         'feature_contract_id': inf['feature_contract_id'], 'fictional_parity_verified': True,
                         'fictional_provider_semantics_verified': True},
            'model': {**{k: deepcopy(inf[k]) for k in ('model_id', 'inference_contract_id', 'model_fingerprint')}, 'fictional_available': True},
            'probabilities': [0.1, 0.25, 0.65], 'generated_at_utc_ms': NOW}
