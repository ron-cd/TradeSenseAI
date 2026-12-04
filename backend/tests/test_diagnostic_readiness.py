"""Synthetic diagnostic fixtures. No actual market stream or fitting."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import pytest
from ml.backtesting import performance_diagnostics as d, diagnostic_readiness as r
from ml.backtesting import evaluation_protocol as e, synthetic_readiness as p


def profile(gross=10,cost=2,n=4,flat=True):
    net=F(gross)-F(cost); realized=net if flat else F(0)
    return {'total_liquidation_cost_usdt':str(cost),'metrics':{'initial_cash':'1000','gross_total_pnl':str(gross),
        'net_return':str(net/1000),'final_liquidation_equity':str(1000+net),'fees_paid':str(cost),
        'execution_drag':'0','estimated_exit_fee':'0','estimated_exit_drag':'0','closed_trades':n,
        'wins':n,'losses':0,'breakeven_trades':0,'final_quantity':'0' if flat else '1',
        'closed_trade_net_profit':str(realized),'net_realized_pnl':str(realized),
        'expectancy_usdt':str(realized/n) if n else None,'win_rate':'1' if n else None,
        'profit_factor':None,'exposure':'1/10','max_drawdown':'1/20','turnover':'2','mean_holding_minutes':'5' if n else None}}


def fixture():
    rows=[]
    for c in e.candidates():
        name=c.candidate_id
        rows.append({'candidate_id':name,'family':c.family.value,'profiles':{x:profile() if name not in ('cash','passive') else profile(0,0,0) for x in d.PROFILES},
                     'eligibility':None if name in ('cash','passive') else {'gates':{'minimum_trades':False,'beats_cash':True}}})
    return {'source_context':{},'analysis':{'rows':rows,'frozen_comparison':{'disposition':'NO_TRADE','eligible_ranked':[]},'eligible_count':0}}


@pytest.mark.parametrize('name,pr',list(product(e.registry(),d.PROFILES)))
def test_each_cell(name,pr):
    src=fixture(); result=d.analyze(src)
    row=next(x for x in result['rows'] if x['candidate_id']==name); original=next(x for x in src['analysis']['rows'] if x['candidate_id']==name)['profiles'][pr]
    assert row['profiles'][pr]==d.cell(original)
    assert F(row['profiles'][pr]['gross_return'])-F(row['profiles'][pr]['cost_return_drag'])==F(row['profiles'][pr]['net_return'])


@pytest.mark.parametrize('gross,cost,label',[(10,2,'NET_POSITIVE'),(10,10,'COST_ERODED'),(10,11,'COST_ERODED'),(-1,2,'GROSS_NONPOSITIVE'),(0,2,'GROSS_NONPOSITIVE'),(0,0,'FLAT_NO_COST')])
def test_classes(gross,cost,label):
    assert d.cell(profile(gross,cost))['diagnosis']==label


def test_open_and_zero_trades():
    for x in (profile(0,0,0),profile(10,2,1,False)):
        out=d.cell(x); assert out['gross_per_closed_trade_usdt'] is None and out['cost_per_closed_trade_usdt'] is None


def test_exact_rational():
    out=d.cell(profile(F(7,3),F(1,3),3)); assert out['gross_per_closed_trade_usdt']=='7/9' and out['cost_per_closed_trade_usdt']=='1/9' and out['cost_fraction_of_positive_gross']=='1/7'


@pytest.mark.parametrize('mutation',[lambda x:x['metrics'].update(net_return='1'),lambda x:x['metrics'].update(wins=0),lambda x:x['metrics'].update(expectancy_usdt='1'),lambda x:x['metrics'].update(initial_cash='999'),lambda x:x.update(total_liquidation_cost_usdt='99'),lambda x:x['metrics'].update(fees_paid='-1'),lambda x:x['metrics'].update(net_realized_pnl='99')])
def test_tampering(mutation):
    x=profile(); mutation(x)
    with pytest.raises(ValueError):d.cell(x)


def test_intersection_transitions():
    src=fixture(); row=src['analysis']['rows'][2]; row['profiles']['base']=profile(10,12,4)
    result=d.analyze(src); assert result['active_by_profile']['base']['diagnoses']['COST_ERODED']==1
    assert result['positive_return_transitions']['zero_to_base']['positive_to_nonpositive']==1
    assert result['eligibility_intersections']['base_positive_and_minimum_30_trades']==0
    assert result['eligibility_intersections']['only_minimum_trades_failed']==[c.candidate_id for c in e.candidates()[2:]]


def test_median_nulls():
    result=d.group([d.cell(profile(0,0,0)),d.cell(profile(10,2,2))]); assert result['median_net_expectancy_usdt']=='4' and result['median_net_return']=='1/250'


@pytest.mark.parametrize('mutation',[lambda s:s['analysis']['rows'].pop(),lambda s:s['analysis']['rows'][2]['profiles'].pop('base'),lambda s:s['analysis']['frozen_comparison'].update(disposition='REVIEW_SHORTLIST'),lambda s:s['analysis']['rows'][2]['eligibility'].update(gates={'minimum_trades':True})])
def test_invalid_parent(mutation):
    src=fixture();mutation(src)
    with pytest.raises(ValueError):d.analyze(src)


def test_publication(tmp_path,monkeypatch):
    src=fixture();ctx=r.context_for(src,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS})
    monkeypatch.setattr(r,'snapshot',lambda root:(deepcopy(ctx),deepcopy(src)))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path,verify_only=True)
    status,report=r.run_readiness(backend=tmp_path); assert status=='CREATED'
    path=tmp_path/r.REPORT; before=path.read_bytes()
    assert r.run_readiness(backend=tmp_path)==('REUSED',report)
    assert r.run_readiness(backend=tmp_path,verify_only=True)==('VERIFIED',report)
    assert path.read_bytes()==before
    report['analysis']['disposition']='REVIEW_SHORTLIST';report.pop('diagnostic_readiness_id');report['diagnostic_readiness_id']=p.identity(report)
    path.write_bytes(p.canonical(report))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)


def test_changed_snapshot(tmp_path,monkeypatch):
    src=fixture();ctx=r.context_for(src,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS}); newer=deepcopy(ctx)
    newer['implementation_fingerprints'][r.IMPLEMENTATIONS[0]]['bytes']=2
    pairs=iter([(ctx,src),(newer,src)]);monkeypatch.setattr(r,'snapshot',lambda root:next(pairs))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert not (tmp_path/r.REPORT).exists()


def test_parent_pin():
    with pytest.raises(ValueError):r.authenticate(b'{}')
