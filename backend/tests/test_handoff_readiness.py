"""Synthetic unit/integration tests; no local historical/model artifacts needed."""
from copy import deepcopy
import json

import pytest

from ml.backtesting import handoff_enforcement as e
from ml.backtesting import handoff_readiness as r
from ml.backtesting import downstream_contract as parent
from ml.backtesting import consolidated_readiness as gate
from ml.backtesting import synthetic_readiness as p


def encoded(obj):
    return json.dumps(obj, indent=2, ensure_ascii=True, allow_nan=False).encode() + b'\n'


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    # Metadata only. Every numeric input, clock and probability is fictional.
    c = {
        'status': 'SPECIFICATION_ONLY', 'permissions': gate.contract()['permissions'],
        'protected': {'disposition': 'NO_TRADE', 'economic_readiness': 'NOT_ESTABLISHED',
                      'eligible_candidates': 0, 'production_authorization': False, 'final_test_sealed': True,
                      'phase_4_6': 'DEFERRED_NO_ELIGIBLE_STRATEGY'},
        'market_data': {'freshness_limit_ms': None, 'clock_skew_limit_ms': None,
                        'normalized_candle_fields': ['exchange', 'symbol', 'market_type', 'open_time_utc_ms',
                            'end_time_exclusive_utc_ms', 'open', 'high', 'low', 'close', 'base_volume', 'quote_volume',
                            'trade_count', 'taker_buy_base_volume', 'taker_buy_quote_volume', 'completed']},
        'inference': {'market': {'exchange': 'Binance', 'symbol': 'BTCUSDT', 'market_type': 'spot',
                                 'prediction_horizon_minutes': 15, 'warmup_candles': 1000},
                      'model_id': 'fictional-model', 'inference_contract_id': 'fictional-inference',
                      'feature_contract_id': 'fictional-features', 'model_fingerprint': {'bytes': 1, 'sha256': 'fictional'},
                      'feature_version': 'feature-v1', 'label_version': 'label-v1',
                      'feature_columns': [f'f{i}' for i in range(28)], 'feature_dtype': 'float64',
                      'cross_exchange_model_use': 'DENY', 'probability_variant': 'raw', 'calibrated': False,
                      'class_names': ['DOWN', 'NEUTRAL', 'UP'], 'normalization': {'normalized_row_sum_atol': 1e-12},
                      'prediction': {'tie_break_class_ids': [1, 0, 2]}},
        'prediction_delivery': {'available_required_fields': ['state', 'exchange', 'symbol', 'market_type',
            'candle_open_time_utc_ms', 'prediction_time_utc_ms', 'target_time_utc_ms', 'generated_at_utc_ms', 'data_status',
            'model_id', 'inference_contract_id', 'feature_contract_id', 'feature_version', 'label_version',
            'downstream_contract_id', 'p_down', 'p_neutral', 'p_up', 'predicted_class_id', 'predicted_class',
            'probability_variant', 'calibrated', 'recommendation', 'production_authorization'],
            'unavailable_required_fields': ['state', 'data_status', 'reason', 'recommendation', 'production_authorization']},
    }
    report = {'version': 'downstream-contract-v1', 'status': 'PASSED', 'source_context': {'fixture': True},
              'integration_contract': c, 'policy': gate.policy(), 'verification': {'runtime_enforcement_verified': False}}
    report['source_context_id'] = p.identity(report['source_context'])
    report['integration_contract_id'] = p.identity(c)
    report['downstream_contract_id'] = p.identity(report)
    raw = encoded(report)
    for name, value in [('PARENT_FP', p.fingerprint(raw)), ('PARENT_ID', report['downstream_contract_id']),
                        ('CONTRACT_ID', report['integration_contract_id']), ('CONTEXT_ID', report['source_context_id'])]:
        monkeypatch.setattr(e, name, value)
    path = tmp_path / parent.REPORT
    path.parent.mkdir(parents=True)
    path.write_bytes(raw)
    for name in r.IMPLEMENTATIONS:
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b'# fictional source\n')
    def verify(*, verify_only, backend):
        assert verify_only is True and backend == tmp_path
        return 'VERIFIED', deepcopy(report)
    def allow(capability, *, backend):
        assert backend == tmp_path and capability in e.CAPABILITIES
        return {'allowed': True, 'reason': 'DEVELOPMENT_ONLY'}
    monkeypatch.setattr(parent, 'run_contract', verify)
    monkeypatch.setattr(gate, 'authorize', allow)
    return tmp_path, report


@pytest.fixture
def session(workspace):
    root, report = workspace
    s = e.FictionalSession.initialize(backend=root, limits=r.LIMITS)
    assert s.authenticated
    return s, report['integration_contract']


@pytest.mark.parametrize('spec', r.CASES, ids=[x[0] for x in r.CASES])
def test_fictional_delivery(session, spec):
    s, c = session
    x = r.make_case(c, spec)
    out = s.evaluate(x)
    r.check_result(c, out, *spec[3:])
    if spec[3] == 'AVAILABLE':
        d = out['delivery']
        assert [d[k] for k in ('p_down', 'p_neutral', 'p_up')] == x['probabilities']
        assert d['model_id'] == c['inference']['model_id']
        assert d['downstream_contract_id'] == e.PARENT_ID
        assert d['data_status'] == 'FRESH_VALID_COMPLETE'
    else:
        assert set(out['delivery']) == {'state', 'data_status', 'reason', 'recommendation', 'production_authorization'}


def test_no_cached_prediction(session):
    s, c = session
    assert s.evaluate(e.fixture(c))['delivery']['state'] == 'AVAILABLE'
    x = e.fixture(c); x['candles'] = []
    assert s.evaluate(x)['delivery'] == e.unavailable('DATA_UNAVAILABLE')
    assert s.evaluate(e.fixture(c))['delivery']['state'] == 'AVAILABLE'
    s.invalidate()
    assert s.evaluate(e.fixture(c))['delivery'] == e.unavailable('EVIDENCE_UNVERIFIED')


@pytest.mark.parametrize('limits', [e.FictionalLimits(), e.FictionalLimits(0, 500), e.FictionalLimits(2000, -1),
                                   e.FictionalLimits(True, 500), e.FictionalLimits(2000, True)])
def test_unset_invalid_limits(workspace, limits):
    root, report = workspace
    s = e.FictionalSession.initialize(backend=root, limits=limits)
    assert s.evaluate(e.fixture(report['integration_contract']))['delivery'] == e.unavailable('CLOCK_UNVERIFIED')


@pytest.mark.parametrize('capability', e.CAPABILITIES)
def test_startup_denied(workspace, monkeypatch, capability):
    root, report = workspace
    def deny(cap, **kw):
        return {'allowed': cap != capability, 'reason': 'DEVELOPMENT_ONLY' if cap != capability else 'EVIDENCE_UNVERIFIED'}
    monkeypatch.setattr(gate, 'authorize', deny)
    s = e.FictionalSession.initialize(backend=root, limits=r.LIMITS)
    assert not s.authenticated
    assert s.evaluate(e.fixture(report['integration_contract']))['delivery'] == e.unavailable('EVIDENCE_UNVERIFIED')


@pytest.mark.parametrize('status', ['CREATED', 'REUSED', 'FAILED'])
def test_wrong_parent_status(workspace, monkeypatch, status):
    root, report = workspace
    monkeypatch.setattr(parent, 'run_contract', lambda **kw: (status, report))
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated


def test_missing_parent(workspace):
    root, _ = workspace
    (root / parent.REPORT).unlink()
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated
    with pytest.raises(FileNotFoundError): r.run_readiness(backend=root)
    assert not (root / r.REPORT).exists()


def test_changed_parent(workspace):
    root, _ = workspace
    path = root / parent.REPORT
    path.write_bytes(path.read_bytes() + b' ')
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated
    with pytest.raises(ValueError, match='bytes changed'): r.run_readiness(backend=root)


def test_changed_during_startup(workspace, monkeypatch):
    root, report = workspace
    def changed(*args, **kw):
        path = root / parent.REPORT; path.write_bytes(path.read_bytes() + b' ')
        return {'allowed': True, 'reason': 'DEVELOPMENT_ONLY'}
    monkeypatch.setattr(gate, 'authorize', changed)
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated


def test_parent_mismatch(workspace, monkeypatch):
    root, report = workspace
    bad = deepcopy(report); bad['integration_contract']['protected']['production_authorization'] = True
    monkeypatch.setattr(parent, 'run_contract', lambda **kw: ('VERIFIED', bad))
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated


def test_parent_exception(workspace, monkeypatch):
    root, _ = workspace
    def fail(**kw): raise RuntimeError('fictional authentication failure')
    monkeypatch.setattr(parent, 'run_contract', fail)
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated


@pytest.mark.parametrize('section,key,value', [
    ('protected','production_authorization',True), ('protected','final_test_sealed',False),
    ('protected','disposition','BUY'), ('protected','eligible_candidates',1),
    ('permissions','live_trading','ALLOW_DEVELOPMENT_ONLY'), ('market_data','freshness_limit_ms',2000),
    ('inference','cross_exchange_model_use','ALLOW'), ('inference','calibrated',True)])
def test_rehashed_protected_contract(workspace, monkeypatch, section, key, value):
    _, report = workspace
    bad = deepcopy(report); bad['integration_contract'][section][key] = value
    bad['integration_contract_id'] = p.identity(bad['integration_contract'])
    del bad['downstream_contract_id']; bad['downstream_contract_id'] = p.identity(bad)
    raw = encoded(bad)
    # Even if test pins are changed, semantic protections still reject this.
    monkeypatch.setattr(e, 'PARENT_FP', p.fingerprint(raw))
    monkeypatch.setattr(e, 'PARENT_ID', bad['downstream_contract_id'])
    monkeypatch.setattr(e, 'CONTRACT_ID', bad['integration_contract_id'])
    with pytest.raises(ValueError): e.authenticate(raw)


def test_report_lifecycle(workspace):
    root, _ = workspace
    status, report = r.run_readiness(backend=root)
    assert status == 'CREATED' and report['inventory'] == {'cases': 60, 'available': 8, 'unavailable': 52}
    raw = (root / r.REPORT).read_bytes()
    assert r.run_readiness(backend=root) == ('REUSED', report)
    assert r.run_readiness(backend=root, verify_only=True) == ('VERIFIED', report)
    assert (root / r.REPORT).read_bytes() == raw
    body = dict(report); assert body.pop('handoff_readiness_id') == p.identity(body)
    assert report['verification']['model_predictions_generated'] is False


def test_verify_missing(workspace):
    root, _ = workspace
    with pytest.raises(ValueError, match='missing'): r.run_readiness(backend=root, verify_only=True)
    assert not (root / r.REPORT).exists()


@pytest.mark.parametrize('verify_only', [True, False])
def test_no_overwrite(workspace, verify_only):
    root, _ = workspace
    r.run_readiness(backend=root)
    path = root / r.REPORT; path.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='refusing overwrite'): r.run_readiness(backend=root, verify_only=verify_only)
    assert path.read_bytes() == b'tampered'


def test_source_changed_during_exercise(workspace, monkeypatch):
    root, _ = workspace
    original = r.exercise
    def changed(*args):
        rows = original(*args)
        (root / r.IMPLEMENTATIONS[0]).write_bytes(b'changed')
        return rows
    monkeypatch.setattr(r, 'exercise', changed)
    with pytest.raises(ValueError, match='Sources changed'): r.run_readiness(backend=root)
    assert not (root / r.REPORT).exists()


def test_source_changed_after_publication(workspace):
    root, _ = workspace
    r.run_readiness(backend=root)
    path = root / r.REPORT; raw = path.read_bytes()
    (root / r.IMPLEMENTATIONS[0]).write_bytes(b'changed')
    with pytest.raises(ValueError, match='refusing overwrite'): r.run_readiness(backend=root, verify_only=True)
    assert path.read_bytes() == raw


def test_redirected_parent(workspace):
    root, _ = workspace
    path = root / parent.REPORT
    other = root / 'other.json'; other.write_bytes(path.read_bytes()); path.unlink()
    try: path.symlink_to(other)
    except OSError: pytest.skip('Symbolic links unavailable')
    assert not e.FictionalSession.initialize(backend=root, limits=r.LIMITS).authenticated


def test_reinitialization_requires_authentication(workspace):
    root, report = workspace
    s = e.FictionalSession.initialize(backend=root, limits=r.LIMITS)
    assert s.authenticated
    s.invalidate()
    (root / parent.REPORT).unlink()
    s = e.FictionalSession.initialize(backend=root, limits=r.LIMITS)
    assert s.evaluate(e.fixture(report['integration_contract']))['delivery'] == e.unavailable('EVIDENCE_UNVERIFIED')
