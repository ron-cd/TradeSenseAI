"""Contract and immutable publication tests; no real market data or models loaded."""
from copy import deepcopy
import json

import pytest

from ml.backtesting import downstream_contract as d
from ml.backtesting import synthetic_readiness as p


def encode(obj):
    return json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False).encode() + b'\n'


def seal(obj, key):
    obj.pop(key, None)
    obj[key] = p.identity(obj)
    return obj


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    a = {'version': 'engineering-inventory-v1', 'status': 'PASSED',
         'source_context': {'fictional': True}, 'disposition': 'NO_TRADE',
         'eligible_candidates': 0, 'economic_readiness': 'NOT_ESTABLISHED',
         'production_authorization': False, 'final_test_sealed': True,
         'phase_4_6': 'DEFERRED_NO_ELIGIBLE_STRATEGY',
         'permissions': d.parent.parent.contract()['permissions'],
         'policy': d.parent.parent.policy(), 'limitations': ['Fictional evidence'],
         'verification': {'approved_parent_chain_verified': True, 'live_services_verified': False}}
    a['source_context_id'] = p.identity(a['source_context'])
    seal(a, 'engineering_inventory_id')
    f = {'class_names': ['DOWN', 'NEUTRAL', 'UP'], 'class_ids': [0, 1, 2],
         'feature_dtype': 'float64', 'feature_count': 28, 'feature_columns': [f'f{i}' for i in range(28)]}
    c = {'feature_contract': f, 'feature_contract_id': p.identity(f),
         'model_fingerprint': deepcopy(p.MODEL_FP), 'probability_variant': 'raw',
         'temperature_scaling_enabled': False, 'weight_correction_enabled': False, 'trading_thresholds': None,
         'probability_normalization': {'normalized_row_sum_atol': 1e-12},
         'prediction': {'tie_break_class_ids': [1, 0, 2]},
         'market': {'exchange': 'Binance', 'symbol': 'BTCUSDT', 'market_type': 'spot',
                    'candle_interval_minutes': 1, 'prediction_horizon_minutes': 15, 'label_threshold': .003,
                    'label_absolute_tolerance': 1e-12, 'prediction_time_offset_minutes': 1,
                    'target_time_offset_minutes': 16, 'warmup_candles': 1000}}
    m = seal({'status': 'PASSED', 'inference_contract': c, 'inference_contract_id': p.identity(c),
              'model_fingerprint': deepcopy(p.MODEL_FP), 'policy': {'test_partition_used': False, 'trading_approved': False}}, 'model_id')
    for mod, key, value in [(d, 'PARENT_ID', a['engineering_inventory_id']),
                            (d, 'PARENT_CONTEXT_ID', a['source_context_id']), (d, 'PARENT_FP', p.fingerprint(encode(a))),
                            (d, 'MANIFEST_FP', p.fingerprint(encode(m))), (d, 'FEATURE_ID', c['feature_contract_id']),
                            (p, 'MODEL_ID', m['model_id']), (p, 'CONTRACT_ID', m['inference_contract_id'])]:
        monkeypatch.setattr(mod, key, value)
    for name, raw in [(d.parent.REPORT, encode(a)), (p.MANIFEST, encode(m)),
                      *((name, b'# fixture\n') for name in d.IMPLEMENTATIONS)]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    def verify(*, verify_only, backend):
        assert verify_only and backend == tmp_path
        return 'VERIFIED', deepcopy(a)
    monkeypatch.setattr(d.parent, 'run_inventory', verify)
    return tmp_path, a, m


def test_lifecycle(evidence):
    root, a, m = evidence
    status, report = d.run_contract(backend=root)
    assert status == 'CREATED'
    assert report['integration_contract'] == d.contract(a, m)
    assert report['source_context_id'] == p.identity(report['source_context'])
    assert report['integration_contract_id'] == p.identity(report['integration_contract'])
    body = dict(report)
    assert body.pop('downstream_contract_id') == p.identity(body)
    target = root / d.REPORT
    raw = target.read_bytes()
    assert d.run_contract(backend=root) == ('REUSED', report)
    assert d.run_contract(backend=root, verify_only=True) == ('VERIFIED', report)
    assert target.read_bytes() == raw


def test_specification_semantics(evidence):
    _, a, m = evidence
    c = d.contract(a, m)
    assert c['status'] == 'SPECIFICATION_ONLY'
    assert c['permissions'] == a['permissions']
    assert list(c['permissions'].values()).count('ALLOW_DEVELOPMENT_ONLY') == 4
    assert list(c['permissions'].values()).count('DENY') == 11
    assert c['protected'] == {k: a[k] for k in c['protected']}
    assert c['startup']['unknown_capability'] == c['startup']['missing_or_invalid_evidence'] == 'DENY'
    assert c['startup']['per_candle_full_verification'] is False
    assert c['inference']['market'] == m['inference_contract']['market']
    assert c['inference']['feature_columns'] == m['inference_contract']['feature_contract']['feature_columns']
    assert c['inference']['calibrated'] is False and c['inference']['trading_thresholds'] is None
    assert c['inference']['cross_exchange_model_use'] == 'DENY'
    assert c['market_data']['providers']['Coins.ph']['model_market'] is False
    assert c['market_data']['freshness_limit_ms'] is None and c['market_data']['clock_skew_limit_ms'] is None
    assert c['market_data']['unset_or_unverified_limits'] == 'NO_PREDICTION'
    delivery = c['prediction_delivery']
    assert delivery['recommendation'] == 'NO_TRADE' and delivery['production_authorization'] is False
    assert delivery['unavailable_probability_fields'] == 'omit'
    assert not set(['p_down', 'p_neutral', 'p_up']) & set(delivery['unavailable_required_fields'])
    assert 'state' in delivery['available_required_fields'] and 'state' in delivery['unavailable_required_fields']
    assert delivery['stale_prediction_as_current'] is False


def test_contract_is_copy(evidence):
    _, a, m = evidence
    before = deepcopy((a, m))
    c = d.contract(a, m)
    c['permissions'].clear()
    c['inference']['feature_columns'].clear()
    c['limitations'].clear()
    assert (a, m) == before


@pytest.mark.parametrize('name', ['parent', 'manifest', 'implementation'])
def test_source_missing(evidence, name):
    root, _, _ = evidence
    path = {'parent': d.parent.REPORT, 'manifest': p.MANIFEST, 'implementation': d.IMPLEMENTATIONS[0]}[name]
    (root / path).unlink()
    with pytest.raises(FileNotFoundError):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


@pytest.mark.parametrize('name', ['parent', 'manifest'])
def test_pinned_bytes_tampered(evidence, name):
    root, _, _ = evidence
    path = root / (d.parent.REPORT if name == 'parent' else p.MANIFEST)
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='bytes changed'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


@pytest.mark.parametrize('key,value', [('disposition', 'BUY'), ('eligible_candidates', 1),
    ('production_authorization', True), ('final_test_sealed', False), ('economic_readiness', 'ESTABLISHED'),
    ('phase_4_6', 'AUTHORIZED'), ('permissions', {'live_trading': 'ALLOW_DEVELOPMENT_ONLY'}), ('policy', {})])
def test_rehashed_protected_inventory_rejected(evidence, monkeypatch, key, value):
    _, a, _ = evidence
    a[key] = value
    seal(a, 'engineering_inventory_id')
    raw = encode(a)
    monkeypatch.setattr(d, 'PARENT_FP', p.fingerprint(raw))
    monkeypatch.setattr(d, 'PARENT_ID', a['engineering_inventory_id'])
    with pytest.raises(ValueError):
        d.authenticate_inventory(raw)


@pytest.mark.parametrize('field,value', [('probability_variant', 'calibrated'), ('trading_thresholds', [.5]),
    ('temperature_scaling_enabled', True), ('weight_correction_enabled', True), ('market', {'exchange': 'Coins.ph'})])
def test_rehashed_manifest_rejected(evidence, monkeypatch, field, value):
    _, _, m = evidence
    m['inference_contract'][field] = value
    m['inference_contract_id'] = p.identity(m['inference_contract'])
    seal(m, 'model_id')
    raw = encode(m)
    monkeypatch.setattr(d, 'MANIFEST_FP', p.fingerprint(raw))
    monkeypatch.setattr(p, 'MODEL_ID', m['model_id'])
    monkeypatch.setattr(p, 'CONTRACT_ID', m['inference_contract_id'])
    with pytest.raises(ValueError):
        d.authenticate_manifest(raw)


@pytest.mark.parametrize('status', ['CREATED', 'REUSED', 'FAILED'])
def test_bad_parent_status(evidence, monkeypatch, status):
    root, a, _ = evidence
    monkeypatch.setattr(d.parent, 'run_inventory', lambda **kw: (status, a))
    with pytest.raises(ValueError, match='verification mismatch'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


def test_parent_mismatch(evidence, monkeypatch):
    root, a, _ = evidence
    bad = deepcopy(a)
    bad['production_authorization'] = True
    monkeypatch.setattr(d.parent, 'run_inventory', lambda **kw: ('VERIFIED', bad))
    with pytest.raises(ValueError, match='verification mismatch'):
        d.run_contract(backend=root)


def test_parent_failure(evidence, monkeypatch):
    root, _, _ = evidence
    def fail(**kw):
        raise ValueError('Inherited evidence changed')
    monkeypatch.setattr(d.parent, 'run_inventory', fail)
    with pytest.raises(ValueError, match='Inherited evidence changed'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


@pytest.mark.parametrize('name', ['parent', 'manifest', 'implementation'])
def test_change_during_verification(evidence, monkeypatch, name):
    root, a, _ = evidence
    path = root / {'parent': d.parent.REPORT, 'manifest': p.MANIFEST, 'implementation': d.IMPLEMENTATIONS[0]}[name]
    def changed(**kw):
        path.write_bytes(path.read_bytes() + b' ')
        return 'VERIFIED', a
    monkeypatch.setattr(d.parent, 'run_inventory', changed)
    with pytest.raises(ValueError, match='Sources changed'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


def test_change_before_publish(evidence, monkeypatch):
    root, _, _ = evidence
    original = d.build_report
    def changed(*args):
        out = original(*args)
        (root / d.IMPLEMENTATIONS[0]).write_bytes(b'changed')
        return out
    monkeypatch.setattr(d, 'build_report', changed)
    with pytest.raises(ValueError, match='before publication'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()


def test_verify_missing(evidence):
    root, _, _ = evidence
    with pytest.raises(ValueError, match='missing'):
        d.run_contract(backend=root, verify_only=True)
    assert not (root / d.REPORT).exists()


@pytest.mark.parametrize('verify_only', [True, False])
def test_no_overwrite(evidence, verify_only):
    root, _, _ = evidence
    d.run_contract(backend=root)
    target = root / d.REPORT
    target.write_bytes(b'changed')
    with pytest.raises(ValueError, match='refusing overwrite'):
        d.run_contract(backend=root, verify_only=verify_only)
    assert target.read_bytes() == b'changed'


def test_changed_implementation(evidence):
    root, _, _ = evidence
    d.run_contract(backend=root)
    target = root / d.REPORT
    original = target.read_bytes()
    (root / d.IMPLEMENTATIONS[0]).write_bytes(b'changed')
    with pytest.raises(ValueError, match='refusing overwrite'):
        d.run_contract(backend=root, verify_only=True)
    assert target.read_bytes() == original


def test_redirected_source(evidence):
    root, _, _ = evidence
    target = root / d.IMPLEMENTATIONS[0]
    other = root / 'other.py'
    target.rename(other)
    try:
        target.symlink_to(other)
    except OSError:
        pytest.skip('Symlink unavailable on this platform')
    with pytest.raises(ValueError, match='Redirected'):
        d.run_contract(backend=root)
    assert not (root / d.REPORT).exists()
