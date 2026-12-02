"""Phase 4.1 immutable synthetic-only readiness report.

No market partition or model is opened for inference. The approved model bytes
and modeling report/source fingerprints are read only for provenance.
"""
import hashlib
import json
import os
import tempfile
from dataclasses import fields, is_dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path, PurePosixPath

from ml.backtesting.simulator import Action, Candle, Order, simulate, require

BACKEND = Path(__file__).resolve().parents[2]
VERSION = 'synthetic-backtest-v1'
REPORT = 'reports/backtesting-v1/synthetic-backtest-v1/synthetic_backtest.json'
READINESS = 'reports/modeling-v1/inference-readiness-v1/inference_readiness.json'
MANIFEST = 'reports/modeling-v1/final-model-v1/model_manifest.json'
MODEL = 'reports/modeling-v1/final-model-v1/model.ubj'
READINESS_ID = '63c6fc84111105f2f3d22b206efc34ceb57667fc943277bc7b346c7a413a1968'
MODEL_ID = 'a2ee1a0e36ee9ac23d9fe6dc47555250f428c6a00e5c664ad41ac6271d7539e1'
CONTRACT_ID = '6007512734f8c95b3b36533f66072b345ea78a079b4db5ea3eaf0e9c18bea236'
MODEL_FP = {'bytes': 505690, 'sha256': '89080a9daee3ec44756107f8752c16395cd3f641474eafbbe8ba9fcd2be55546'}
MILESTONE_COMMIT = 'f2771276a7bdb094a934eb3cc23e718da04fd8c9'
IMPLEMENTATIONS = tuple('ml/backtesting/' + name for name in (
    '__init__.py', 'simulator.py', 'synthetic_readiness.py', 'explore_synthetic_backtest.py'))
CONTRACT = {
    'market': 'Binance BTCUSDT spot semantics', 'candle_interval_minutes': 1,
    'position_mode': 'one_long_position_or_flat', 'buy_quantity': 'explicit_base_quantity',
    'sell_quantity': 'entire_position', 'decision_event': 'completed_candle_close',
    'execution_event': 'immediately_following_candle_open',
    'same_timestamp_event_order': 'prior_close_then_next_open',
    'fill_assumption': 'idealized_zero_latency_full_fill_at_open',
    'rejected_order_policy': 'cancel_without_retry', 'end_policy': 'mark_open_position_and_expire_pending',
    'fee_rate': '0', 'spread': '0', 'slippage': '0', 'input_fractional_places': 8,
    'quote_accounting_fractional_places': 16, 'exchange_filters_applied': False,
    'intrabar_execution': False, 'trading_thresholds': None,
}
POLICY = {'synthetic_data_only': True, 'historical_market_data_loaded': False,
          'model_deserialized': False, 'model_predictions_generated': False,
          'model_fits': 0, 'calibrator_fits': 0, 'test_partition_used': False,
          'threshold_selected': False, 'strategy_selected': False, 'trading_approved': False,
          'modeling_artifact_bytes_reverified': True, 'dataset_bytes_reverified': False,
          'environment_reverified': False, 'remote_commit_reverified': False}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                      allow_nan=False).encode('utf-8')


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def fingerprint(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def parse(raw):
    def pairs(items):
        result = {}
        for k, v in items:
            require(k not in result, f'Duplicate JSON key: {k}')
            result[k] = v
        return result
    value = json.loads(raw.decode('utf-8'), object_pairs_hook=pairs)
    require(type(value) is dict, 'Expected JSON object.')
    canonical(value)
    return value


def safe(backend, name):
    """Narrow allowlist; never read dataset or test-market paths."""
    require(type(name) is str, 'Expected relative path.')
    p = PurePosixPath(name)
    require(not p.is_absolute() and '..' not in p.parts and '\\' not in name and ':' not in name,
            'Unsafe artifact path.')
    require((len(p.parts) == 3 and p.parts[:2] == ('ml', 'modeling') and p.suffix == '.py') or
            (len(p.parts) == 4 and p.parts[:2] == ('reports', 'modeling-v1') and p.suffix in ('.json', '.ubj')) or
            name in IMPLEMENTATIONS or name == REPORT, 'Forbidden artifact path.')
    target = backend.joinpath(*p.parts)
    require(target.resolve() == target, f'Redirected artifact path: {name}')
    return target


def verified(raw, key, expected):
    report = parse(raw)
    body = dict(report)
    require(body.pop(key, None) == expected == identity(body) and report['status'] == 'PASSED',
            f'Unapproved {key}.')
    return report


def snapshot(backend):
    rbytes = safe(backend, READINESS).read_bytes()
    r = verified(rbytes, 'readiness_id', READINESS_ID)
    mbytes = safe(backend, MANIFEST).read_bytes()
    m = verified(mbytes, 'model_id', MODEL_ID)
    c = r['source_context']
    require(c['model_id'] == MODEL_ID and c['inference_contract_id'] == m['inference_contract_id'] ==
            identity(m['inference_contract']) == CONTRACT_ID and c['model_fingerprint'] ==
            m['model_fingerprint'] == MODEL_FP and c['manifest_fingerprint'] == fingerprint(mbytes) and
            c['model_source_context'] == m['source_context'], 'Model provenance mismatch.')
    require(r['policy']['test_partition_used'] is False and r['policy']['model_fits'] == 0 and
            r['policy']['calibrator_fits'] == 0 and r['replay']['repeat_full_batch_exact'] is True and
            r['replay']['partition']['observations'] == 131025, 'Readiness policy mismatch.')
    require(m['inference_contract']['probability_variant'] == 'raw' and
            m['inference_contract']['trading_thresholds'] is None, 'Unexpected inference contract.')
    recorded = {}
    for group in (m['source_context']['approved_artifact_fingerprints'],
                  m['source_context']['implementation_fingerprints'], c['implementation_fingerprints'],
                  {MANIFEST: c['manifest_fingerprint'], MODEL: MODEL_FP}):
        for name, fp in group.items():
            require(name not in recorded or recorded[name] == fp, 'Conflicting source fingerprints.')
            recorded[name] = fp
    require(len(recorded) == 51 and sum(k.endswith('.py') for k in recorded) == 33,
            'Unexpected approved artifact inventory.')
    for name, fp in recorded.items():
        require(fingerprint(safe(backend, name).read_bytes()) == fp, f'Approved bytes changed: {name}')
    own = {name: fingerprint(safe(backend, name).read_bytes()) for name in IMPLEMENTATIONS}
    return {'readiness_id': READINESS_ID, 'model_id': MODEL_ID, 'inference_contract_id': CONTRACT_ID,
            'model_fingerprint': MODEL_FP, 'reference_git_commit': MILESTONE_COMMIT,
            'readiness_report_fingerprint': fingerprint(rbytes), 'approved_artifact_fingerprints': recorded,
            'implementation_fingerprints': own}


# The prices and orders below are deliberately fictional, NOT a trading strategy.
# Each row: open, close, action, requested BTC quantity (BUY only).
SCENARIOS = {
    'hold_only': ('1000', [('100','101','HOLD',None), ('102','100','HOLD',None)]),
    'profitable_round_trip': ('1000', [('100','105','BUY','2'), ('110','120','SELL',None), ('130','125','HOLD',None)]),
    'losing_round_trip': ('1000', [('100','105','BUY','2'), ('110','100','SELL',None), ('90','95','HOLD',None)]),
    'rejections_and_retry': ('100', [('10','10','SELL',None), ('11','11','BUY','10'),
        ('12','12','BUY','5'), ('10','11','BUY','1'), ('12','12','SELL',None), ('13','13','HOLD',None)]),
    'open_position': ('1000', [('100','105','BUY','2'), ('110','115','HOLD',None), ('115','120','SELL',None)]),
    'last_signal_expired': ('1000', [('100','100','BUY','1')]),
    'fractional_exact': ('1', [('1','1','BUY','0.12345678'), ('1.23456789','1.5','SELL',None),
        ('2.34567891','2','HOLD',None)]),
    'two_round_trips': ('100', [('10','10','BUY','10'), ('10','10','SELL',None), ('12','12','BUY','10'),
        ('11','11','SELL',None), ('9','9','HOLD',None)]),
}
START = datetime(2000, 1, 1, tzinfo=timezone.utc)


def encode(value):
    if isinstance(value, Decimal):
        return format(value, 'f')
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {f.name: encode(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    return value


def scenarios():
    results = {}
    for name, (cash, rows) in SCENARIOS.items():
        candles, commands = [], {}
        for i, (op, cl, action, qty) in enumerate(rows):
            o, c = Decimal(op), Decimal(cl)
            t = START + timedelta(minutes=i)
            candle = Candle(t, o, max(o,c), min(o,c), c)
            candles.append(candle)
            commands[candle.close_time] = Order(Action(action), None if qty is None else Decimal(qty))
        result = simulate(iter(candles), lambda ctx: commands[ctx.decision_time], initial_cash=Decimal(cash))
        results[name] = {**encode(result), 'summary': encode(result.summary)}
    return results


def build_report(context):
    report = {'version': VERSION, 'status': 'PASSED', 'source_context': context,
              'simulation_contract': CONTRACT, 'simulation_contract_id': identity(CONTRACT),
              'scenarios': scenarios(), 'policy': POLICY}
    report['backtest_readiness_id'] = identity(report)
    return report


def run_readiness(*, verify_only=False, backend=BACKEND):
    backend = Path(backend).resolve()
    path = safe(backend, REPORT)
    if verify_only:
        require(path.is_file(), 'Missing synthetic readiness report.')
    context = snapshot(backend)
    report = build_report(context)
    require(snapshot(backend) == context, 'Source bytes changed during simulation.')
    if path.exists():
        require(canonical(parse(path.read_bytes())) == canonical(report), 'Existing report differs; no overwrite.')
        return ('VERIFIED' if verify_only else 'REUSED'), report
    require(not verify_only, 'Missing synthetic readiness report.')
    path.parent.mkdir(parents=True, exist_ok=True)
    # Atomic no-overwrite publication using hardlink; same filesystem as report.
    # Requires an NTFS or other hardlink-capable filesystem.
    fd, temp = tempfile.mkstemp(prefix='.synthetic-stage-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(json.dumps(report, indent=4, ensure_ascii=True, allow_nan=False).encode('utf-8') + b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        require(snapshot(backend) == context, 'Source bytes changed before publication.')
        try:
            os.link(temp, path)
        except FileExistsError:
            require(canonical(parse(path.read_bytes())) == canonical(report), 'Concurrent report differs.')
            return 'REUSED', report
        return 'CREATED', report
    finally:
        Path(temp).unlink(missing_ok=True)
