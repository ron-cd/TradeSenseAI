"""Phase 4.1 tests: no real market data or model inference."""
from dataclasses import FrozenInstanceError
from datetime import datetime, timedelta, timezone
from decimal import Decimal, localcontext
import json
from pathlib import Path
import shutil

import pytest

from ml.backtesting import simulator as sim
from ml.backtesting import synthetic_readiness as ready

D = Decimal
T = datetime(2000, 1, 1, tzinfo=timezone.utc)
HOLD = sim.Order(sim.Action.HOLD)
SELL = sim.Order(sim.Action.SELL)
BUY = sim.Order(sim.Action.BUY, D('1'))


def candle(i=0, op='10', cl='10'):
    o,c = D(op),D(cl)
    return sim.Candle(T+timedelta(minutes=i), o,max(o,c),min(o,c),c)


def run(bars, orders, cash='100'):
    it = iter(orders)
    return sim.simulate(iter(bars), lambda _: next(it), initial_cash=D(cash))


@pytest.mark.parametrize('name,final,pnl,unrealized,rejections,expired', [
    ('hold_only','1000','0','0',0,0),
    ('profitable_round_trip','1040','40','0',0,0),
    ('losing_round_trip','960','-40','0',0,0),
    ('rejections_and_retry','115','15','0',3,0),
    ('open_position','1020','0','20',0,1),
    ('last_signal_expired','1000','0','0',0,1),
    ('fractional_exact','1.1371741887517156','0.1371741887517156','0',0,0),
    ('two_round_trips','100','0','0',0,0),
])
def test_scenario(name,final,pnl,unrealized,rejections,expired):
    s = ready.scenarios()[name]['summary']
    assert D(s['final_equity'])==D(final)
    assert D(s['realized_pnl'])==D(pnl)
    assert D(s['unrealized_pnl'])==D(unrealized)
    assert (s['rejected_orders'],s['expired_orders'])==(rejections,expired)


def test_next_open_not_signal_close():
    r=run([candle(0,'10','12'),candle(1,'20','30'),candle(2,'40','50')],[BUY,SELL,HOLD])
    assert [e.fill_price for e in r.orders]==[D('20'),D('40')]
    assert r.orders[0].signal_time==r.orders[0].execution_time==T+sim.MINUTE
    assert r.steps[0].portfolio.quantity==0
    assert r.steps[1].portfolio.cash==80 and r.steps[1].portfolio.equity==110
    assert r.final_portfolio.cash==120


def test_no_read_ahead():
    seen=[]
    def stream():
        yield candle(0)
        assert seen==[T+sim.MINUTE]
        yield candle(1)
        assert seen==[T+sim.MINUTE,T+2*sim.MINUTE]
    def decision(ctx):
        seen.append(ctx.decision_time)
        return BUY if len(seen)==1 else HOLD
    assert sim.simulate(stream(),decision,initial_cash=D('100')).final_portfolio.quantity==1


def test_prefix_independence():
    a=[candle(0),candle(1,'10','12'),candle(2,'10','11')]
    b=[*a[:2],candle(2,'99','95')]
    ra=run(a,[BUY,SELL,HOLD]);rb=run(b,[BUY,SELL,HOLD])
    assert ra.steps[:2]==rb.steps[:2]
    assert ra.orders[0]==rb.orders[0]
    assert ra.orders[1].fill_price!=rb.orders[1].fill_price


def test_open_fill_independent_of_intrabar_prices():
    a=run([candle(0),candle(1,'10','11')],[BUY,HOLD])
    b=run([candle(0),candle(1,'10','99')],[BUY,HOLD])
    assert a.orders==b.orders
    assert a.final_portfolio.equity!=b.final_portfolio.equity


def test_immutable_context():
    def decide(ctx):
        with pytest.raises(FrozenInstanceError):ctx.portfolio.cash=D('999')
        with pytest.raises(FrozenInstanceError):ctx.candle.close=D('999')
        assert not hasattr(ctx,'future_candles')
        return HOLD
    sim.simulate([candle()],decide,initial_cash=D('100'))


@pytest.mark.parametrize('indices', [[],[0,0],[1,0],[0,2]])
def test_invalid_chronology(indices):
    with pytest.raises(ValueError):run([candle(i) for i in indices],[HOLD]*len(indices))


@pytest.mark.parametrize('time', [T.replace(tzinfo=None),T.replace(second=1),T.replace(microsecond=1),
    T.astimezone(timezone(timedelta(hours=8))),T.replace(fold=1)])
def test_invalid_timestamp(time):
    with pytest.raises(ValueError):sim.Candle(time,D('10'),D('10'),D('10'),D('10'))


@pytest.mark.parametrize('bad', [D('NaN'),D('Infinity'),D('0'),D('-1'),D('0.000000001'),
    D('1000000000001'),10,10.0,'10'])
def test_invalid_prices(bad):
    with pytest.raises(ValueError):sim.Candle(T,bad,D('10'),D('10'),D('10'))


@pytest.mark.parametrize('h,l', [('9','8'),('11','11'),('9','11')])
def test_invalid_ohlc(h,l):
    with pytest.raises(ValueError):sim.Candle(T,D('10'),D(h),D(l),D('10'))


@pytest.mark.parametrize('action,quantity', [(sim.Action.BUY,None),(sim.Action.BUY,D('0')),
    (sim.Action.BUY,D('-1')),(sim.Action.BUY,D('0.000000001')),(sim.Action.BUY,1),
    (sim.Action.SELL,D('1')),(sim.Action.HOLD,D('1')),('BUY',D('1'))])
def test_invalid_order(action,quantity):
    with pytest.raises(ValueError):sim.Order(action,quantity)


@pytest.mark.parametrize('cash', [D('0'),D('-1'),D('NaN'),D('0.000000001'),100])
def test_invalid_cash(cash):
    with pytest.raises(ValueError):sim.simulate([candle()],lambda _:HOLD,initial_cash=cash)


def test_invalid_callback():
    with pytest.raises(ValueError):sim.simulate([candle()],lambda _: 'BUY',initial_cash=D('100'))
    with pytest.raises(ValueError):sim.simulate([candle()],None,initial_cash=D('100'))


def test_invalid_candle_object():
    with pytest.raises(ValueError):sim.simulate([{}],lambda _: HOLD,initial_cash=D('100'))


def test_rejections_no_mutation():
    r=ready.scenarios()['rejections_and_retry']
    assert [e['reason'] for e in r['orders']]==['NO_OPEN_POSITION','INSUFFICIENT_CASH',None,'POSITION_ALREADY_OPEN',None]
    for e in r['orders']:
        if e['status']=='REJECTED':assert D(e['notional'])==D(e['filled_quantity'])==0


def test_no_overspend_when_gap_up():
    r=run([candle(0,'10','10'),candle(1,'101','1')],[BUY,HOLD])
    assert r.orders[0].reason=='INSUFFICIENT_CASH' and r.final_portfolio.cash==100


def test_exact_cash_allowed():
    r=run([candle(0),candle(1,'100','100')],[BUY,HOLD])
    assert r.final_portfolio.cash==0 and r.final_portfolio.quantity==1


def test_decimal_context_independence():
    expected=ready.scenarios()
    with localcontext() as context:
        context.prec=2
        assert ready.scenarios()==expected


def test_trade_and_equity_invariants():
    for case in ready.scenarios().values():
        initial=D(case['initial_cash'])
        for row in case['steps']:
            p={k:D(v) for k,v in row['portfolio'].items()}
            assert p['cash']>=0 and p['quantity']>=0
            assert p['cash']+p['cost_basis']==initial+p['realized_pnl']
            assert p['market_value']==p['quantity']*D(row['candle']['close'])
            assert p['equity']==p['cash']+p['market_value']==initial+p['realized_pnl']+p['unrealized_pnl']
        assert sum(D(t['realized_pnl']) for t in case['closed_trades'])==D(case['summary']['realized_pnl'])


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    """Synthetic opaque model bytes and report identities; not production pins."""
    def write(name,data):
        p=tmp_path/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(data);return ready.fingerprint(data)
    sources={}
    for i in range(30):
        name=f'ml/modeling/old_{i}.py';sources[name]=write(name,b'# synthetic\n')
    for i in range(16):
        name=f'reports/modeling-v1/fixture-{i}/report.json';sources[name]=write(name,b'{}\n')
    implementations={}
    for name in ('inference.py','inference_readiness.py','explore_inference_readiness.py'):
        path='ml/modeling/'+name;implementations[path]=write(path,b'# synthetic inference\n')
    for name in ready.IMPLEMENTATIONS:
        write(name,b'# synthetic backtesting implementation\n')
    model=write(ready.MODEL,b'opaque fixture; never deserialized')
    contract={'probability_variant':'raw','trading_thresholds':None}
    manifest={'status':'PASSED','source_context':{'approved_artifact_fingerprints':sources,
        'implementation_fingerprints':{}},'model_fingerprint':model,'inference_contract':contract,
        'inference_contract_id':ready.identity(contract)}
    manifest['model_id']=ready.identity(manifest)
    mfp=write(ready.MANIFEST,ready.canonical(manifest))
    r={'status':'PASSED','source_context':{'model_id':manifest['model_id'],
        'inference_contract_id':manifest['inference_contract_id'],'model_fingerprint':model,
        'manifest_fingerprint':mfp,'model_source_context':manifest['source_context'],
        'implementation_fingerprints':implementations},'policy':{'test_partition_used':False,
        'model_fits':0,'calibrator_fits':0},'replay':{'repeat_full_batch_exact':True,
        'partition':{'observations':131025}}}
    r['readiness_id']=ready.identity(r)
    write(ready.READINESS,ready.canonical(r))
    for attr,value in [('MODEL_FP',model),('MODEL_ID',manifest['model_id']),
        ('CONTRACT_ID',manifest['inference_contract_id']),('READINESS_ID',r['readiness_id'])]:
        monkeypatch.setattr(ready,attr,value)
    return tmp_path


def test_report_lifecycle(workspace):
    status,r=ready.run_readiness(backend=workspace)
    assert status=='CREATED'
    before=(workspace/ready.REPORT).read_bytes()
    assert ready.run_readiness(backend=workspace)==('REUSED',r)
    assert ready.run_readiness(backend=workspace,verify_only=True)==('VERIFIED',r)
    assert (workspace/ready.REPORT).read_bytes()==before
    assert not list((workspace/ready.REPORT).parent.glob('*.tmp'))


def test_missing_verify(workspace):
    with pytest.raises(ValueError,match='Missing'):ready.run_readiness(backend=workspace,verify_only=True)
    assert not (workspace/ready.REPORT).exists()


@pytest.mark.parametrize('name',[ready.READINESS,ready.MANIFEST,ready.MODEL,'ml/modeling/old_0.py','ml/modeling/inference.py'])
def test_parent_tampering(workspace,name):
    (workspace/name).write_bytes(b'{}')
    with pytest.raises((ValueError,KeyError)):ready.run_readiness(backend=workspace)
    assert not (workspace/ready.REPORT).exists()


def test_report_tamper_even_rehashed(workspace):
    ready.run_readiness(backend=workspace)
    p=workspace/ready.REPORT;r=json.loads(p.read_bytes())
    r['scenarios']['hold_only']['summary']['final_equity']='999'
    del r['backtest_readiness_id'];r['backtest_readiness_id']=ready.identity(r)
    p.write_bytes(ready.canonical(r));before=p.read_bytes()
    with pytest.raises(ValueError,match='no overwrite'):ready.run_readiness(backend=workspace)
    assert p.read_bytes()==before


def test_new_source_changed(workspace):
    ready.run_readiness(backend=workspace)
    (workspace/ready.IMPLEMENTATIONS[1]).write_bytes(b'changed')
    with pytest.raises(ValueError,match='no overwrite'):ready.run_readiness(backend=workspace)


def test_publish_failure_cleanup(workspace,monkeypatch):
    def fail(*args):raise OSError('synthetic failure')
    monkeypatch.setattr(ready.os,'link',fail)
    with pytest.raises(OSError):ready.run_readiness(backend=workspace)
    assert not (workspace/ready.REPORT).exists()
    assert not list((workspace/ready.REPORT).parent.glob('*.tmp'))


@pytest.mark.parametrize('name',['data/test.parquet','../x.py','/x.py','C:/x.py','ml/modeling/../x.py',
    'reports/modeling-v1/test/test.parquet','ml/modeling/x.txt','ml\\modeling\\x.py'])
def test_forbidden_paths(workspace,name):
    with pytest.raises(ValueError):ready.safe(workspace,name)


def test_no_market_reads(workspace,monkeypatch):
    original=Path.read_bytes
    def guarded(p):
        name=p.relative_to(workspace).as_posix()
        assert name.startswith(('reports/modeling-v1/','ml/modeling/','ml/backtesting/'))
        return original(p)
    monkeypatch.setattr(Path,'read_bytes',guarded)
    assert ready.run_readiness(backend=workspace)[0]=='CREATED'


def test_cli(workspace,monkeypatch,capsys):
    from ml.backtesting import explore_synthetic_backtest as cli
    monkeypatch.setattr(cli,'run_readiness',lambda **kw:ready.run_readiness(backend=workspace,**kw))
    monkeypatch.setattr('sys.argv',['runner'])
    cli.main()
    assert 'PHASE 4.1: PASSED' in capsys.readouterr().out
