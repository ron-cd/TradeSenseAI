"""Phase 4.2 synthetic tests. No production model or market data is opened."""
from dataclasses import FrozenInstanceError
from datetime import timedelta, timezone
from decimal import Decimal, localcontext
import json

import pytest

from ml.backtesting import simulator as sim
from ml.backtesting import strategy as st
from ml.backtesting import strategy_readiness as ready
from ml.backtesting import synthetic_readiness as parent

D=Decimal
T=parent.START


def bar(i=0, op='10', close='10'):
    o,c=D(op),D(close)
    return sim.Candle(T+i*sim.MINUTE,o,max(o,c),min(o,c),c)


def obs(i=0,p=(.1,.2,.7)):
    return st.ProbabilityObservation(bar(i).close_time,*p)


def record(p):
    return {k:getattr(p,k) for k in st.OUTPUT_COLUMNS}


@pytest.mark.parametrize('name,actions,equity,buys,sells,reject,expire',[
    ('cash_only','HHHHHHHHHH','1000',0,0,0,0),
    ('buy_and_hold','BHHHHHHHHH','1010',1,0,0,0),
    ('class_based','BHSHBHHSHB','1020',2,2,0,1),
    ('up_probability','BHSHBHHSHB','1020',2,2,0,1),
    ('movement_direction','BHSHHHBSHB','980',2,2,0,1),
    ('gap_rejection_then_new_signal','BBSB','110',1,1,1,1),
    ('signal_close_unaffordable','HBS','100',1,0,0,1),
    ('passive_gap_no_retry','BHH','100',0,0,1,0),
    ('movement_boundary_and_zero','BHSHB','100',1,1,0,1),
    ('up_entry_and_exit_while_neutral','BSH','102',1,1,0,0),
    ('one_minute_timeout','BSB','102',1,1,0,1),
])
def test_scenario(name,actions,equity,buys,sells,reject,expire):
    v=ready.scenarios()[name];s=v['simulation']['summary']
    assert ''.join(x['order']['action'][0] for x in v['decisions'])==actions
    assert D(s['final_equity'])==D(equity)
    assert (s['filled_buys'],s['filled_sells'],s['rejected_orders'],s['expired_orders'])==(buys,sells,reject,expire)


@pytest.mark.parametrize('p,cls,conditional', [((0.,1.,0.),1,.5),((.5,0.,.5),0,.5),
    ((.5,.5,0.),1,0.),((0.,.5,.5),1,1.),((.1,.2,.7),2,.875),((1.,0.,0.),0,0.)])
def test_inference_contract(p,cls,conditional):
    a=obs(p=p)
    assert a.predicted_class_id==cls and a.p_up_given_movement==pytest.approx(conditional)
    assert st.ProbabilityObservation.from_inference(a.prediction_time,record(a))==a


@pytest.mark.parametrize('p', [(0,1.,0.),(True,0.,0.),('0',1.,0.),(D('0'),1.,0.),
    (float('nan'),1.,0.),(float('inf'),0.,0.),(-.1,.6,.5),(1.1,0.,0.),(.1,.2,.6),(.5,.5,.00001)])
def test_invalid_probabilities(p):
    with pytest.raises(ValueError):obs(p=p)


@pytest.mark.parametrize('t',[T.replace(tzinfo=None),T.replace(second=1),T.replace(microsecond=1),
    T.astimezone(timezone(timedelta(hours=8))),T.replace(fold=1),'2000-01-01T00:00:00Z'])
def test_invalid_timestamp(t):
    with pytest.raises(ValueError):st.ProbabilityObservation(t,.1,.2,.7)


@pytest.mark.parametrize('key,bad',[('p_movement',.1),('p_up_given_movement',.1),('confidence',.1),
    ('predicted_class_id',0),('predicted_class_id',True),('predicted_class','DOWN'),
    ('confidence',float('nan')),('p_movement',True),('p_up_given_movement','0.875')])
def test_wrong_inference_fields(key,bad):
    a=obs();r=record(a);r[key]=bad
    with pytest.raises(ValueError):st.ProbabilityObservation.from_inference(a.prediction_time,r)


@pytest.mark.parametrize('extra',[False,True])
def test_inference_schema(extra):
    a=obs();r=record(a)
    if extra:r['future_return']=.1
    else:del r['p_down']
    with pytest.raises(ValueError):st.ProbabilityObservation.from_inference(a.prediction_time,r)


@pytest.mark.parametrize('family,kwargs',[(st.Family.CASH,{'buy_quantity':D('1')}),
    (st.Family.BUY_HOLD,{}),(st.Family.CLASS,{'buy_quantity':D('1')}),
    (st.Family.BUY_HOLD,{'buy_quantity':D('1'),'max_holding_minutes':3}),
    (st.Family.CLASS,{'buy_quantity':D('1'),'max_holding_minutes':True}),
    (st.Family.CLASS,{'buy_quantity':D('1'),'max_holding_minutes':0}),
    (st.Family.CLASS,{'buy_quantity':D('1'),'max_holding_minutes':10081}),
    (st.Family.CLASS,{'buy_quantity':D('1'),'max_holding_minutes':1,'entry_up':.4}),
    (st.Family.UP,{'buy_quantity':D('1'),'max_holding_minutes':1,'entry_up':.4}),
    (st.Family.UP,{'buy_quantity':D('1'),'max_holding_minutes':1,'entry_up':0.,'exit_down':.4}),
    (st.Family.MOVEMENT,{'buy_quantity':D('1'),'max_holding_minutes':1,'movement_min':.4,'direction_entry':.5,'direction_exit':.7}),
    (st.Family.MOVEMENT,{'buy_quantity':D('1'),'max_holding_minutes':1,'movement_min':0.,'direction_entry':.7,'direction_exit':.7}),
    (st.Family.BUY_HOLD,{'buy_quantity':D('0.000000001')}),
    ('cash_only',{})])
def test_invalid_config(family,kwargs):
    with pytest.raises(ValueError):st.StrategyConfig(family,**kwargs)


@pytest.mark.parametrize('indices',[[],[0],[0,0],[1,0],[0,2],[0,1,2]])
def test_missing_stale_future_duplicate_extra(indices):
    with pytest.raises(ValueError):st.simulate_strategy([bar(0),bar(1)],ready.config(st.Family.CLASS),
        initial_cash=D('100'),observations=[obs(i) for i in indices])


@pytest.mark.parametrize('family,observations',[(st.Family.CASH,[]),(st.Family.BUY_HOLD,[obs()]),(st.Family.CLASS,None)])
def test_wrong_stream(family,observations):
    with pytest.raises(ValueError):st.simulate_strategy([bar()],ready.config(family),initial_cash=D('100'),observations=observations)


def test_lazy_alignment():
    seen=[]
    def bars():
        for i in range(3):
            assert seen==list(range(i));yield bar(i)
    def probabilities():
        for i in range(3):
            seen.append(i);yield obs(i)
    r,a=st.simulate_strategy(bars(),ready.config(st.Family.CLASS),initial_cash=D('100'),observations=probabilities())
    assert seen==[0,1,2] and len(a)==3


def test_prefix_independence():
    cfg=ready.config(st.Family.CLASS)
    a=st.simulate_strategy([bar(i) for i in range(3)],cfg,initial_cash=D('100'),observations=[obs(i) for i in range(3)])
    b=st.simulate_strategy([bar(0),bar(1),bar(2,'99','99')],cfg,initial_cash=D('100'),observations=[obs(0),obs(1),obs(2,(1.,0.,0.))])
    assert a[0].steps[:2]==b[0].steps[:2] and a[1][:2]==b[1][:2]


def test_rejection_does_not_start_holding_clock():
    a=ready.scenarios()['gap_rejection_then_new_signal']
    assert [d['holding_minutes'] for d in a['decisions']]==[0,0,1,0]
    assert a['simulation']['orders'][0]['reason']=='INSUFFICIENT_CASH'
    assert a['decisions'][2]['reason']=='MAX_HOLDING_DURATION'


def test_timed_exit_precedence_and_real_holding():
    a=ready.scenarios()['class_based']
    assert a['decisions'][7]['reason']=='MAX_HOLDING_DURATION'
    assert a['decisions'][7]['holding_minutes']==3
    t=a['simulation']['closed_trades'][1]
    assert (st.datetime.fromisoformat(t['exit_time'])-st.datetime.fromisoformat(t['entry_time']))==3*sim.MINUTE


def test_movement_gate_and_boundaries():
    a=ready.scenarios()['movement_boundary_and_zero']
    assert [d['reason'] for d in a['decisions']]==['ENTRY_SIGNAL','POSITION_HOLD','EXIT_SIGNAL','NO_ENTRY_SIGNAL','ENTRY_SIGNAL']
    b=ready.scenarios()['movement_direction']
    assert b['decisions'][3]['reason']==b['decisions'][4]['reason']=='NO_ENTRY_SIGNAL'
    assert b['decisions'][6]['order']['action']=='BUY'


def test_neutral_absolute_up_and_down_thresholds():
    a=ready.scenarios()['up_entry_and_exit_while_neutral']
    assert [obs(p=tuple(x[k] for k in st.OUTPUT_COLUMNS[:3])).predicted_class for x in a['observations']]==['NEUTRAL']*3
    assert [d['order']['action'] for d in a['decisions']]==['BUY','SELL','HOLD']


def test_decimal_context_independence():
    before=ready.scenarios()
    with localcontext() as c:
        c.prec=2
        assert ready.scenarios()==before


def test_fresh_session_repeat():
    assert ready.scenarios()==ready.scenarios()


def test_immutable_config_observation():
    with pytest.raises(FrozenInstanceError):obs().p_up=.2
    with pytest.raises(FrozenInstanceError):ready.config(st.Family.CLASS).buy_quantity=D('3')


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    context={'synthetic_fixture':True}
    monkeypatch.setattr(parent,'snapshot',lambda root:context)
    r=parent.build_report(context)
    monkeypatch.setattr(ready,'PARENT_ID',r['backtest_readiness_id'])
    for name,data in [(parent.REPORT,parent.canonical(r)),*((n,b'# test fixture\n') for n in ready.IMPLEMENTATIONS)]:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return tmp_path


def test_report_lifecycle(workspace):
    status,r=ready.run_readiness(backend=workspace);assert status=='CREATED'
    raw=(workspace/ready.REPORT).read_bytes()
    assert ready.run_readiness(backend=workspace)==('REUSED',r)
    assert ready.run_readiness(backend=workspace,verify_only=True)==('VERIFIED',r)
    assert (workspace/ready.REPORT).read_bytes()==raw


def test_missing_verify(workspace):
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace,verify_only=True)


def test_parent_changed(workspace):
    p=workspace/parent.REPORT;r=json.loads(p.read_bytes());r['policy']['test_partition_used']=True;p.write_bytes(parent.canonical(r))
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)


def test_parent_live_context_changed(workspace,monkeypatch):
    monkeypatch.setattr(parent,'snapshot',lambda root:{'changed':True})
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)


def test_rehashed_report_tamper(workspace):
    _,r=ready.run_readiness(backend=workspace);r['policy']['strategy_selected']=True
    r.pop('strategy_readiness_id');r['strategy_readiness_id']=parent.identity(r)
    p=workspace/ready.REPORT;p.write_bytes(parent.canonical(r))
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace,verify_only=True)


def test_source_changed(workspace):
    ready.run_readiness(backend=workspace);(workspace/ready.IMPLEMENTATIONS[0]).write_bytes(b'changed')
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)


def test_publish_failure_cleanup(workspace,monkeypatch):
    def fail(*args):raise OSError('test failure')
    monkeypatch.setattr(ready.os,'link',fail)
    with pytest.raises(OSError):ready.run_readiness(backend=workspace)
    assert not (workspace/ready.REPORT).exists() and not list((workspace/ready.REPORT).parent.glob('*.tmp'))


@pytest.mark.parametrize('name',['data/test.parquet','../x.py','reports/backtesting-v1/other/x.json','ml/backtesting/other.py'])
def test_forbidden_paths(workspace,name):
    with pytest.raises(ValueError):ready.safe(workspace,name)


def test_cli(workspace,monkeypatch,capsys):
    from ml.backtesting import explore_strategy_readiness as cli
    original=ready.run_readiness
    monkeypatch.setattr(ready,'run_readiness',lambda **kw:original(backend=workspace,**kw))
    monkeypatch.setattr('sys.argv',['phase42']);cli.main()
    assert 'PHASE 4.2: PASSED' in capsys.readouterr().out
