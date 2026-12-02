"""Synthetic tests for the versioned cost-aware engine. No historical I/O."""
from copy import deepcopy
from decimal import Decimal as D, localcontext
from dataclasses import FrozenInstanceError
import json
import pytest
from ml.backtesting import simulator as sim, strategy as st
from ml.backtesting import synthetic_readiness as p, strategy_readiness as s
from ml.backtesting import cost_execution as ex, cost_readiness as ready


@pytest.fixture(scope='module')
def cases(): return ready.scenarios()


@pytest.mark.parametrize('name',list(p.SCENARIOS))
def test_zero_sim(name,cases):
    assert cases['zero_sim/'+name]['simulation']==p.scenarios()[name]


@pytest.mark.parametrize('name',list(s.fixtures()))
def test_zero_strategy(name,cases):
    a=cases['zero_strategy/'+name];b=s.scenarios()[name]
    assert all(a[k]==b[k] for k in ('config','observations','decisions','simulation'))
    assert D(a['summary']['fees_paid'])==D(a['summary']['execution_drag'])==0
    assert a['summary']['liquidation_equity']==a['summary']['final_equity']


@pytest.mark.parametrize('profile,expected',[
    ('base',['1000','1009.724945','1018.875005','1018.875005','978.824995']),
    ('stress',['1000','1009.614835','1018.425015','1018.425015','978.354985']),
    ('delay',['1000','989.69994','948.8624875','948.8624875','939.1374275']),
])
@pytest.mark.parametrize('family',list(st.Family))
def test_profiles(profile,expected,family,cases):
    a=cases[profile+'/'+family.value]['summary']
    assert D(a['final_equity'])==D(expected[list(st.Family).index(family)])
    assert D(a['liquidation_equity'])<=D(a['final_equity'])


@pytest.mark.parametrize('field', ['buy_fee_ppm','sell_fee_ppm','half_spread_ppm','slippage_ppm','extra_delay_bars'])
@pytest.mark.parametrize('value',[-1,100001,True,1.5,'1',None])
def test_invalid_config(field,value):
    kwargs={k:0 for k in ('buy_fee_ppm','sell_fee_ppm','half_spread_ppm','slippage_ppm','extra_delay_bars')}
    kwargs[field]=value
    with pytest.raises(ValueError): ex.ExecutionConfig(**kwargs)


def test_delay_limit():
    with pytest.raises(ValueError): ex.ExecutionConfig(0,0,0,0,61)
    assert ex.ExecutionConfig(0,0,0,0,60).extra_delay_bars==60


def test_config_frozen():
    with pytest.raises(FrozenInstanceError): ex.BASE.buy_fee_ppm=0


def test_exact_rounding():
    cfg=ex.ExecutionConfig(1,1,1,0,0)
    # Reference 1.00000001, quantity 0.00000001; round adversely and fee up.
    assert ex.amounts(cfg,sim.Action.BUY,100000001,1)==(100000102,100000102,101,101)
    assert ex.amounts(cfg,sim.Action.SELL,100000001,1)==(99999900,99999900,100,101)


def test_asymmetric_fees():
    a=ready.direct('1000',[('100','100','BUY','1'),('100','100','SELL',None),('100','100','HOLD',None)],ex.ExecutionConfig(1000,2000,0,0,0))
    assert D(a['summary']['final_equity'])==D('999.7')
    assert [D(x['fee']) for x in a['order_costs']]==[D('.1'),D('.2')]


def test_fee_rejection(cases):
    a=cases['edge/fee_rejection'];e=a['simulation']['orders'][0]
    assert e['status']=='REJECTED' and e['reason']=='INSUFFICIENT_CASH'
    assert D(a['summary']['fees_paid'])==0 and D(a['summary']['final_cash'])==100


def test_exact_affordability():
    a=ready.direct('100.1',[('100','100','BUY','1'),('100','100','HOLD',None)],ex.ExecutionConfig(1000,0,0,0,0))
    assert a['simulation']['orders'][0]['status']=='FILLED'
    assert D(a['summary']['final_cash'])==0


def test_signal_cost_guard(cases):
    a=cases['edge/signal_cost_rejection']
    assert not a['simulation']['orders']
    assert all(x['disposition']=='SIGNAL_CLOSE_COST_INSUFFICIENT_CASH' for x in a['step_costs'])
    assert all(x['order']['action']=='BUY' for x in a['decisions'])


def test_cost_rounding_fixture(cases):
    a=cases['edge/rounding']['summary']
    assert D(a['final_equity'])==D('1.1366217148426974')
    assert D(a['gross_total_pnl'])==D('0.1371741887517156')


def test_liquidation(cases):
    a=cases['base/buy_and_hold']['summary']
    assert D(a['final_equity'])==D('1009.724945')
    assert D(a['liquidation_equity'])==D('1009.4375025')
    assert a['filled_sells']==0 and D(a['realized_pnl'])==0


def test_zero_tick(cases):
    a=cases['edge/zero_sell_tick']
    assert a['simulation']['orders'][1]['reason']=='PRICE_BELOW_TICK'
    assert D(a['summary']['liquidation_equity'])==D(a['summary']['final_cash'])
    assert D(a['summary']['final_quantity'])==1


def test_delayed_expiry(cases):
    a=cases['edge/delayed_expiry']
    assert a['step_costs'][1]['disposition']=='PENDING_ORDER'
    assert len(a['simulation']['orders'])==1 and a['simulation']['orders'][0]['status']=='EXPIRED'


def test_delayed_holding_clock(cases):
    a=cases['delay/class_based']; audit=a['decisions'];e=a['simulation']['orders'][0]
    assert e['execution_time']=='2000-01-01T00:02:00+00:00'
    assert audit[1]['holding_minutes']==0 and audit[2]['holding_minutes']==1
    assert a['simulation']['closed_trades'][0]['exit_time']=='2000-01-01T00:04:00+00:00'


def test_all_accounting(cases):
    for a in cases.values():
        for step,c in zip(a['simulation']['steps'],a['step_costs'],strict=True):
            v=step['portfolio'];eq=D(v['equity']);initial=D(a['simulation']['initial_cash'])
            assert eq==initial+D(c['gross_total_pnl'])-D(c['fees_paid'])-D(c['execution_drag'])
            assert eq-D(c['estimated_exit_fee'])-D(c['estimated_exit_drag'])==D(c['liquidation_equity'])
        for t in a['trade_costs']:
            assert D(t['gross_pnl'])-D(t['fees'])-D(t['execution_drag'])==D(t['net_pnl'])


def test_context_independence(cases):
    with localcontext() as ctx:
        ctx.prec=2
        assert ready.scenarios()==cases


def test_lazy_stream():
    bars=ready.candles([('10','10')]*3);seen=[]
    def gen():
        for i,b in enumerate(bars):
            assert len(seen)==i
            yield b
    def decide(ctx):
        seen.append(ctx.decision_time);return sim.Order(sim.Action.BUY,D('1'))
    result=ex.simulate_cost(gen(),decide,initial_cash=D('100'),execution=ex.ExecutionConfig(0,0,0,0,1))
    assert len(result.simulation.steps)==3


def test_prefix_independence():
    cfg=ex.ExecutionConfig(1000,1000,100,150,1)
    def run(prices):return ready.direct('100',[(*v,'BUY','1') for v in prices],cfg)
    a=run([('10','10'),('11','12'),('15','15')]);b=run([('10','10'),('11','12'),('90','90')])
    assert a['simulation']['steps'][:2]==b['simulation']['steps'][:2]
    assert a['step_costs'][:2]==b['step_costs'][:2]


@pytest.mark.parametrize('indices',[[],[0],[1,0],[0,0],[0,1,2]])
def test_invalid_probability_stream(indices):
    bars=ready.candles([('10','10')]*2)
    obs=[st.ProbabilityObservation(p.START+sim.MINUTE*(i+1),0.,0.,1.) for i in indices]
    with pytest.raises(ValueError): ex.simulate_cost_strategy(bars,s.config(st.Family.CLASS,'1'),initial_cash=D('100'),execution=ex.BASE,observations=obs)


@pytest.mark.parametrize('indices',[[],[1,0],[0,0],[0,2]])
def test_bad_chronology(indices):
    bars=ready.candles([('10','10')]*3)
    with pytest.raises(ValueError): ex.simulate_cost([bars[i] for i in indices],lambda ctx:ex.HOLD,initial_cash=D('100'),execution=ex.BASE)


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    ctx={'synthetic_fixture':True};monkeypatch.setattr(s,'snapshot',lambda root:ctx)
    parent=s.build_report(ctx);monkeypatch.setattr(ready,'PARENT_ID',parent['strategy_readiness_id'])
    for n,data in [(s.REPORT,p.canonical(parent)),*((n,b'# synthetic fixture\n') for n in ready.IMPLEMENTATIONS)]:
        path=tmp_path/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    return tmp_path


def test_report_lifecycle(workspace):
    status,r=ready.run_readiness(backend=workspace);assert status=='CREATED'
    raw=(workspace/ready.REPORT).read_bytes()
    assert ready.run_readiness(backend=workspace)==('REUSED',r)
    assert ready.run_readiness(backend=workspace,verify_only=True)==('VERIFIED',r)
    assert (workspace/ready.REPORT).read_bytes()==raw


def test_missing_report(workspace):
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace,verify_only=True)


def test_parent_changed(workspace):
    path=workspace/s.REPORT; r=json.loads(path.read_bytes());r['policy']['test_partition_used']=True;path.write_bytes(p.canonical(r))
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)


def test_rehashed_tamper(workspace):
    _,r=ready.run_readiness(backend=workspace);r['policy']['trading_approved']=True
    r.pop('cost_readiness_id');r['cost_readiness_id']=p.identity(r)
    (workspace/ready.REPORT).write_bytes(p.canonical(r))
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)
    assert ready.POLICY['trading_approved'] is False


def test_source_changed(workspace):
    ready.run_readiness(backend=workspace);(workspace/ready.IMPLEMENTATIONS[0]).write_bytes(b'changed')
    with pytest.raises(ValueError):ready.run_readiness(backend=workspace)


def test_failed_publication(workspace,monkeypatch):
    def fail(*a):raise OSError('test failure')
    monkeypatch.setattr(ready.os,'link',fail)
    with pytest.raises(OSError):ready.run_readiness(backend=workspace)
    assert not (workspace/ready.REPORT).exists() and not list((workspace/ready.REPORT).parent.glob('*.tmp'))


@pytest.mark.parametrize('path',['../x.py','data/test.parquet','ml/backtesting/other.py','reports/backtesting-v1/other/x.json'])
def test_forbidden_paths(workspace,path):
    with pytest.raises(ValueError):ready.safe(workspace,path)


def test_cli(workspace,monkeypatch,capsys):
    from ml.backtesting import explore_cost_readiness as cli
    run=ready.run_readiness;monkeypatch.setattr(ready,'run_readiness',lambda **kw:run(backend=workspace,**kw))
    monkeypatch.setattr('sys.argv',['phase43']);cli.main()
    assert 'PHASE 4.3: PASSED' in capsys.readouterr().out
