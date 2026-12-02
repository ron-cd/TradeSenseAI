"""Synthetic metric fixtures only. No historical data or fitting."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import json
import pytest
from ml.backtesting import development_comparison as d, comparison_readiness as r
from ml.backtesting import evaluation_protocol as e


def metric(ret='0',dd='0',trades=0,fee='0',months=('0','0','0'),filled=None):
    # Fictional compact comparison inputs; full accounting schema tested in 4.4C.
    return {'initial_cash':'1000','net_return':ret,'final_liquidation_equity':str(1000*(1+F(ret))),
            'gross_total_pnl':str(1000*F(ret)+F(fee)), 'max_drawdown':dd,'closed_trades':trades,
            'filled_buys':trades if filled is None else filled,'exposure':'0','turnover':'0',
            'fees_paid':fee,'execution_drag':'0','estimated_exit_fee':'0','estimated_exit_drag':'0',
            'months':{k:{'return':v} for k,v in zip(d.MONTHS,months,strict=True)}}


def grid():
    m={(n,p):metric() for n,p in product(e.registry(),e.profiles())}
    for p in d.PROFILES:m['passive',p]=metric('-1/10','1/5',filled=1)
    return m


def qualify(m,n='class_h05',ret='1/20',dd='1/20',trades=30,months=('1/100','1/100','0')):
    for p in d.PROFILES:m[n,p]=metric(ret,dd,trades,'2' if p!='zero' else '0',months)
    return m


@pytest.mark.parametrize('n,p',list(product(e.registry(),e.profiles())))
def test_every_profile_preserved(n,p):
    m=grid(); qualify(m); a=d.analyze(m); row=next(x for x in a['rows'] if x['candidate_id']==n)
    x=row['profiles'][p]; original=m[n,p]
    assert x['metrics']==original and x['metrics'] is not original
    assert F(x['excess_cash'])==F(original['net_return'])-F(m['cash',p]['net_return'])
    assert F(x['excess_passive'])==F(original['net_return'])-F(m['passive',p]['net_return'])
    assert F(x['gross_reference_return'])-F(x['liquidation_cost_ratio'])==F(original['net_return'])


@pytest.mark.parametrize('gate,edit',[('passive_base_filled',lambda m:m['passive','base'].update(filled_buys=0)),
 ('beats_cash',lambda m:m.__setitem__(('class_h05','base'),metric('0','1/20',30,months=('1/100','1/100','0')))),
 ('beats_passive',lambda m:m.__setitem__(('passive','base'),metric('1/20','1/5',filled=1))),
 ('minimum_trades',lambda m:m['class_h05','base'].update(closed_trades=29)),
 ('drawdown',lambda m:m['class_h05','base'].update(max_drawdown='100001/1000000')),
 ('stress_positive',lambda m:m.__setitem__(('class_h05','stress'),metric('0'))),
 ('delay_positive',lambda m:m.__setitem__(('class_h05','delay'),metric('0'))),
 ('positive_months',lambda m:m['class_h05','base'].update(months={k:{'return':v} for k,v in zip(d.MONTHS,('1/100','0',None),strict=True)}))])
def test_each_gate(gate,edit):
    m=qualify(grid());edit(m);a=d.analyze(m)
    check=a['rows'][2]['eligibility'];assert check['gates'][gate] is False and not check['eligible']
    assert a['frozen_comparison']['disposition']=='NO_TRADE'


def test_no_trade_and_flat_retained():
    a=d.analyze(grid());assert a['eligible_count']==0 and a['frozen_comparison']['disposition']=='NO_TRADE'
    assert a['active_distribution']['base']['flat']==39 and a['active_distribution']['base']['zero_closed_trades']==39


def test_exact_rank_and_boundary():
    m=qualify(grid(),'class_h05','1/20','1/10');qualify(m,'class_h15','1/20','1/20');qualify(m,'class_h30','1/20','1/20');qualify(m,'up20_h05','50000000000000000001/1000000000000000000000','1/10')
    assert d.analyze(m)['frozen_comparison']['eligible_ranked']==['up20_h05','class_h15','class_h30','class_h05']
    assert d.analyze(m)['frozen_comparison']['final_strategy_selected'] is False


def test_relative_drawdown_boundary():
    m=qualify(grid(),dd='1/20');m['passive','base']['max_drawdown']='1/25'
    assert not d.analyze(m)['rows'][2]['eligibility']['gates']['drawdown']
    m['passive','base']['max_drawdown']='1/20';assert d.analyze(m)['rows'][2]['eligibility']['gates']['drawdown']


def test_signed_contrasts_and_cost_decomposition():
    m=qualify(grid());m['class_h05','zero']=metric('1/10','1/25',40);m['class_h05','delay']=metric('-1/50','1/10',20,'3')
    s=d.analyze(m)['rows'][2]['sensitivity'];assert s['base_minus_zero']['net_return']=='-1/20'
    assert s['delay_minus_base']['net_return']=='-7/100' and s['delay_minus_base']['closed_trades']==-10
    assert s['delay_minus_base']['total_liquidation_cost_usdt']=='1'
    assert s['delay_minus_base']['gross_total_pnl']=='-69'


@pytest.mark.parametrize('mutation',[lambda m:m.pop(('class_h05','base')),lambda m:m.update({('extra','base'):metric()}),
 lambda m:m['cash','zero'].update(net_return='1'),lambda m:m['class_h05','base'].update(initial_cash='999'),
 lambda m:m['class_h05','base'].update(gross_total_pnl='1'),lambda m:m['class_h05','base']['months'].pop('2026-04')])
def test_invalid_grid(mutation):
    m=grid();mutation(m)
    with pytest.raises(ValueError):d.analyze(m)


def fixture(monkeypatch):
    parent={'source_context':{},'inventory':{'runs':164},'cells':[{'candidate_id':n,'profile_id':p,'payload':{'metrics':m}} for (n,p),m in qualify(grid()).items()]}
    ctx=r.context_for(parent,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS})
    monkeypatch.setattr(r,'snapshot',lambda root:(deepcopy(ctx),deepcopy(parent)))
    return ctx,parent


def test_publication_lifecycle(tmp_path,monkeypatch):
    fixture(monkeypatch)
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path,verify_only=True)
    s,a=r.run_readiness(backend=tmp_path);assert s=='CREATED'
    target=tmp_path/r.REPORT; before=target.read_bytes()
    assert r.run_readiness(backend=tmp_path)==('REUSED',a)
    assert r.run_readiness(backend=tmp_path,verify_only=True)==('VERIFIED',a)
    assert target.read_bytes()==before


def test_rehashed_report_tampering(tmp_path,monkeypatch):
    fixture(monkeypatch);_,a=r.run_readiness(backend=tmp_path)
    a['analysis']['eligible_count']=0;a.pop('comparison_readiness_id');a['comparison_readiness_id']=r.p.identity(a)
    path=tmp_path/r.REPORT;path.write_text(json.dumps(a));before=path.read_bytes()
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert path.read_bytes()==before


def test_changed_sources(tmp_path,monkeypatch):
    ctx,parent=fixture(monkeypatch);next_ctx=deepcopy(ctx);next_ctx['implementation_fingerprints'][r.IMPLEMENTATIONS[0]]['bytes']=2
    source=iter([(ctx,parent),(next_ctx,parent)]);monkeypatch.setattr(r,'snapshot',lambda root:next(source))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert not (tmp_path/r.REPORT).exists()


def test_pinned_report_rejects_changes():
    with pytest.raises(ValueError):r.authenticate_report(b'{}')


def test_no_reexecution(monkeypatch,tmp_path):
    fixture(monkeypatch)
    def forbidden(*a,**kw):raise AssertionError('Unexpected simulation')
    monkeypatch.setattr(e,'simulate_candidate',forbidden);monkeypatch.setattr(r.dr,'load_market',forbidden)
    _,a=r.run_readiness(backend=tmp_path);assert a['policy']['historical_simulations_executed']==0


def test_contract_id():
    assert r.p.identity(r.contract())=='50fe58205df7999a2835b9f9304e1fd0a5dd6684baa937cea67262e0e6c30156'
