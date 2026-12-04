"""Synthetic summary fixtures only: no historical market inputs."""
from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import pytest
from ml.backtesting import exposure_diagnostics as ex, exposure_readiness as r
from ml.backtesting import evaluation_protocol as ep, synthetic_readiness as p


def fixture_cell(changes=(2,-1,3),held=10,trades=2,flat=True):
    capital=F(1000); before=capital; months={}
    for (name,bars),delta in zip(ex.MONTHS.items(),changes,strict=True):
        after=before+delta;months[name]={'bars':bars,'start_liquidation_equity':str(before),'end_liquidation_equity':str(after),'return':str(F(delta)/before)};before=after
    duration=held if flat else 0
    mean=str(F(duration,trades)) if trades else None
    m={'initial_cash':'1000','closed_trades':trades,'final_quantity':'0' if flat else '1','mean_holding_minutes':mean,'exposure':str(F(held,ex.BARS)),'turnover':'1','max_drawdown':'1/100','months':months,'final_liquidation_equity':str(before),'net_return':str((before-capital)/capital)}
    e={'bars':ex.BARS,'bars_in_position':held,'closed_trades':trades,'holding_minutes_sum':duration,'turnover_notional':'1000','drawdown_witness':{'peak':'1000','trough':'990','peak_time':None,'trough_time':'2026-04-01T00:05:00+00:00'}}
    d={k:m[k] for k in ('mean_holding_minutes','exposure','turnover','max_drawdown','net_return')};d.update(terminal_flat=flat,liquidation_pnl_usdt=str(before-capital))
    return m,e,d


def fixture():
    ds=[];cs=[];cells=[]
    for candidate in ep.candidates():
        name=candidate.candidate_id;family=candidate.family.value if hasattr(candidate.family,'value') else candidate.family
        failures=None if name in ('cash','passive') else ['minimum_trades'];dp={};cp={}
        for pr in ex.PROFILES:
            m,e,d=fixture_cell();dp[pr]=d;cp[pr]={'metrics':m};cells.append({'candidate_id':name,'profile_id':pr,'payload':{'metrics':deepcopy(m),'evidence':e}})
        ds.append({'candidate_id':name,'family':family,'profiles':dp,'failed_gates':failures});cs.append({'candidate_id':name,'family':family,'profiles':cp,'eligibility':None if failures is None else {'gates':{'minimum_trades':False}}})
    diag={'source_context':{},'analysis':{'rows':ds,'disposition':'NO_TRADE','eligibility_intersections':{'only_minimum_trades_failed':[x['candidate_id'] for x in ds[2:]]}}}
    cmp={'analysis':{'rows':cs,'eligible_count':0,'frozen_comparison':{'disposition':'NO_TRADE','eligible_ranked':[]}}}
    return diag,cmp,{'cells':cells}


@pytest.mark.parametrize('name,profile',list(product(ep.registry(),ex.PROFILES)))
def test_each_cell(name,profile):
    inputs=fixture();out=ex.analyze(*inputs);row=next(x for x in out['rows'] if x['candidate_id']==name);x=row['profiles'][profile]
    assert x['holding_bars']+x['flat_bars']==131025 and F(x['exposure'])+F(x['flat_fraction'])==1
    assert sum(F(v['pnl_usdt']) for v in x['months'].values())==F(x['net_pnl_usdt'])==4
    assert sum(F(v['share_of_absolute_month_pnl']) for v in x['months'].values())==1
    assert sum(F(v['share_of_positive_month_pnl']) for v in x['months'].values())==1
    assert x['june_share_of_net_pnl']=='3/4' and x['drawdown_witness']['peak_to_trough_minutes']==5


@pytest.mark.parametrize('changes,positive,absolute,june', [((0,0,0),None,None,None),((1,-2,1),'1/2','1/2',None),((-1,-2,-3),None,'1/2','1/2'),((-2,0,3),'1','3/5','3'),((2,0,-3),'1','3/5','3')])
def test_concentration(changes,positive,absolute,june):
    x=ex.cell(*fixture_cell(changes));assert (x['largest_positive_month_share'],x['largest_absolute_month_share'],x['june_share_of_net_pnl'])==(positive,absolute,june)


def test_open_holding():
    x=ex.cell(*fixture_cell(held=131024,trades=0,flat=False));assert x['mean_holding_minutes'] is None and x['flat_bars']==1


def test_zero_drawdown():
    m,e,d=fixture_cell((0,0,0),0,0);m['max_drawdown']=d['max_drawdown']='0';e['drawdown_witness']={'peak':'1000','trough':'1000','peak_time':None,'trough_time':None};x=ex.cell(m,e,d);assert x['drawdown_witness']['peak_to_trough_minutes'] is None


@pytest.mark.parametrize('mutate',[lambda m,e,d:e.update(bars=1),lambda m,e,d:e.update(bars_in_position=131026),lambda m,e,d:e.update(holding_minutes_sum=9),lambda m,e,d:d.update(exposure='0'),lambda m,e,d:e.update(turnover_notional='999'),lambda m,e,d:e['drawdown_witness'].update(trough='989'),lambda m,e,d:e['drawdown_witness'].update(trough_time='2026-07-01T00:00:00+00:00'),lambda m,e,d:e['drawdown_witness'].update(peak_time='2026-04-01T00:06:00+00:00'),lambda m,e,d:m['months']['2026-05'].update(start_liquidation_equity='1000'),lambda m,e,d:m['months']['2026-06'].update({'return':'0'}),lambda m,e,d:m['months']['2026-06'].update(bars=43200),lambda m,e,d:d.update(liquidation_pnl_usdt='99')])
def test_invalid_cell(mutate):
    args=fixture_cell();mutate(*args)
    with pytest.raises(ValueError):ex.cell(*args)


@pytest.mark.parametrize('mutate',[lambda d,c,v:v['cells'].pop(),lambda d,c,v:v['cells'].__setitem__(1,deepcopy(v['cells'][0])),lambda d,c,v:d['analysis'].update(disposition='REVIEW_SHORTLIST'),lambda d,c,v:c['analysis']['rows'][2]['profiles']['base']['metrics'].update(net_return='1'),lambda d,c,v:d['analysis']['eligibility_intersections'].update(only_minimum_trades_failed=[]),lambda d,c,v:d['analysis']['rows'][2].update(failed_gates=[])])
def test_invalid_parent(mutate):
    args=fixture();mutate(*args)
    with pytest.raises(ValueError):ex.analyze(*args)


def test_publication(tmp_path,monkeypatch):
    d,c,v=fixture();ctx=r.context_for(d,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS});args=(ctx,d,c,v)
    monkeypatch.setattr(r,'snapshot',lambda root:deepcopy(args))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path,verify_only=True)
    status,out=r.run_readiness(backend=tmp_path);assert status=='CREATED';path=tmp_path/r.REPORT;before=path.read_bytes()
    assert r.run_readiness(backend=tmp_path)==('REUSED',out) and r.run_readiness(backend=tmp_path,verify_only=True)==('VERIFIED',out) and path.read_bytes()==before
    out['analysis']['rows'][0]['profiles']['base']['flat_bars']=1;out.pop('exposure_readiness_id');out['exposure_readiness_id']=p.identity(out);path.write_bytes(p.canonical(out))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)


def test_changed_source(tmp_path,monkeypatch):
    d,c,v=fixture();ctx=r.context_for(d,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS});args=(ctx,d,c,v);changed=deepcopy(args);changed[0]['implementation_fingerprints'][r.IMPLEMENTATIONS[0]]['bytes']=2;it=iter((args,changed));monkeypatch.setattr(r,'snapshot',lambda root:next(it))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert not (tmp_path/r.REPORT).exists()


def test_parent_pin():
    with pytest.raises(ValueError):r.authenticate(b'{}')
