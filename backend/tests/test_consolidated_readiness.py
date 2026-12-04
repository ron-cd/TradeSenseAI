"""Synthetic summary fixtures; no market stream or held-out data reads."""
from copy import deepcopy
import json
import pytest
from ml.backtesting import consolidated_readiness as r, readiness_assessment as a
from ml.backtesting import evaluation_protocol as ep


def fixture():
    names=list(ep.registry()); assert names[:2]==['cash','passive']
    policy=r.policy(); c=[];d=[];e=[]; gates=[]
    for i,n in enumerate(names):
        positive=2<=i<12; enough=12<=i<36; near=2<=i<5
        g=dict(passive_base_filled=True,beats_cash=positive,beats_passive=True,minimum_trades=enough,
               drawdown=True,stress_positive=near,delay_positive=near,positive_months=near)
        eligibility=None if i<2 else {'candidate_id':n,'gates':g,'eligible':False}
        if eligibility:gates.append(eligibility)
        m={'net_return':'1/100' if positive else '-1/100','closed_trades':30 if enough else 5}
        x={**m,'holding_bars':10,'exposure':'2/26205','max_drawdown':'1/100','june_share_of_net_pnl':'1/2'}
        c.append({'candidate_id':n,'profiles':{p:{'metrics':deepcopy(m)} for p in ('zero','base','stress','delay')},'eligibility':eligibility})
        d.append({'candidate_id':n,'profiles':{p:{'diagnosis':'NET_POSITIVE' if positive else 'COST_ERODED'} for p in ('zero','base','stress','delay')}})
        e.append({'candidate_id':n,'profiles':{p:deepcopy(x) for p in ('zero','base','stress','delay')}})
    ps=('zero','base','stress','delay'); counts={'NET_POSITIVE':10,'COST_ERODED':29,'GROSS_NONPOSITIVE':0,'FLAT_NO_COST':0}
    base={'status':'PASSED','policy':policy,'source_context':{}}
    cmp={**deepcopy(base),'parent_inventory':{'runs':164},'analysis':{'rows':c,'eligible_count':0,'frozen_comparison':{'disposition':'NO_TRADE','eligible_ranked':[],'final_strategy_selected':False,'candidates':gates},'gate_pass_counts':{k:sum(x['gates'][k] for x in gates) for k in g},'active_distribution':{p:{'positive':10,'closed_trades':770} for p in ps}}}
    diag={**deepcopy(base),'analysis':{'rows':d,'disposition':'NO_TRADE','active_by_profile':{p:{'diagnoses':counts.copy()} for p in ps},'eligibility_intersections':{'only_minimum_trades_failed':names[2:5]}}}
    exp={**deepcopy(base),'analysis':{'rows':e,'disposition':'NO_TRADE','near_miss_ids':names[2:5],'active_by_profile':{p:{'median_exposure':'2/26205','median_max_drawdown':'1/100'} for p in ps}}}
    risk={**deepcopy(base),'disposition':'NO_TRADE','risk_contract':{'production_authorization':False,'default_config':{'synthetic_authorized':False}},'inventory':{'cases':22,'events':127},'cases':[{'journal':{'records':[{}]*n}} for n in [6]*17+[5]*5]}
    return cmp,diag,exp,risk


def inputs():
    parents=fixture();return r.context_for(parents,{n:{'bytes':1,'sha256':'0'*64} for n in r.IMPLEMENTATIONS}),parents


def test_assessment():
    out=a.assess(*fixture());assert out['disposition']=='NO_TRADE' and out['base_positive']==10 and out['base_minimum_trades']==24 and out['base_positive_and_minimum_trades']==0
    assert len(out['near_misses'])==3 and out['eligible_ranked']==[] and out['phase_4_6']=='DEFERRED_NO_ELIGIBLE_STRATEGY'
    assert not out['production_authorization'] and not out['final_test_access']


@pytest.mark.parametrize('cap',a.DENIED+('', '*','BUY','SELL','paper_trading','read_only_monitoring','synthetic-fixture','SYNTHETIC_TESTING',' synthetic_testing',None,False,0,[],{},b'synthetic_testing'))
def test_denied_without_io(cap,monkeypatch):
    def fail(**kw):pytest.fail('Denied capability must not read workspace')
    monkeypatch.setattr(r,'run_readiness',fail)
    assert r.authorize(cap)['allowed'] is False


@pytest.mark.parametrize('cap',a.ALLOWED)
def test_allow_requires_verified_report(cap,monkeypatch,tmp_path):
    args=inputs();monkeypatch.setattr(r,'snapshot',lambda root:deepcopy(args))
    assert r.authorize(cap,backend=tmp_path)=={'allowed':False,'reason':'EVIDENCE_UNVERIFIED'}
    r.run_readiness(backend=tmp_path)
    assert r.authorize(cap,backend=tmp_path)=={'allowed':True,'reason':'DEVELOPMENT_ONLY'}
    path=tmp_path/r.REPORT;path.write_bytes(path.read_bytes()+b' ')
    assert not r.authorize(cap,backend=tmp_path)['allowed']


@pytest.mark.parametrize('cap',a.ALLOWED)
@pytest.mark.parametrize('error',[ValueError,FileNotFoundError,PermissionError,RuntimeError])
def test_fail_closed_on_errors(cap,error,monkeypatch):
    def fail(**kw):raise error('failure')
    monkeypatch.setattr(r,'run_readiness',fail)
    assert r.authorize(cap)=={'allowed':False,'reason':'EVIDENCE_UNVERIFIED'}


@pytest.mark.parametrize('idx',range(4))
@pytest.mark.parametrize('field,value',[('final_strategy_selected',True),('trading_approved',True),('test_partition_used',True),('threshold_changes',True),('model_fits',1),('calibrator_fits',1),('new_configurations',1),('historical_simulations_executed',1)])
def test_protected_policy(idx,field,value):
    parents=fixture();parents[idx]['policy'][field]=value
    with pytest.raises(ValueError):a.assess(*parents)


@pytest.mark.parametrize('mutation',[lambda c,d,e,k:c['analysis']['rows'].pop(),lambda c,d,e,k:d['analysis']['rows'].reverse(),lambda c,d,e,k:e['analysis']['rows'][2]['profiles'].pop('base'),lambda c,d,e,k:k['inventory'].update(events=126),lambda c,d,e,k:k['risk_contract'].update(production_authorization=True),lambda c,d,e,k:k['risk_contract']['default_config'].update(synthetic_authorized=True),lambda c,d,e,k:c['analysis']['frozen_comparison'].update(eligible_ranked=['x']),lambda c,d,e,k:d['analysis'].update(disposition='REVIEW_SHORTLIST'),lambda c,d,e,k:e['analysis'].update(near_miss_ids=[]),lambda c,d,e,k:c['analysis']['gate_pass_counts'].update(beats_cash=9),lambda c,d,e,k:d['analysis']['rows'][2]['profiles']['base'].update(diagnosis='COST_ERODED')])
def test_inconsistent_evidence(mutation):
    parents=fixture();mutation(*parents)
    with pytest.raises(ValueError):a.assess(*parents)


def test_lifecycle(monkeypatch,tmp_path):
    args=inputs();monkeypatch.setattr(r,'snapshot',lambda root:deepcopy(args))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path,verify_only=True)
    status,out=r.run_readiness(backend=tmp_path);assert status=='CREATED';path=tmp_path/r.REPORT;before=path.read_bytes()
    assert r.run_readiness(backend=tmp_path)==('REUSED',out)
    assert r.run_readiness(backend=tmp_path,verify_only=True)==('VERIFIED',out) and path.read_bytes()==before
    out['readiness_contract']['permissions']['live_trading']='ALLOW_DEVELOPMENT_ONLY'
    out['readiness_contract_id']=r.p.identity(out['readiness_contract']);out.pop('consolidated_readiness_id');out['consolidated_readiness_id']=r.p.identity(out)
    path.write_bytes(json.dumps(out,indent=2).encode()+b'\n');bad=path.read_bytes()
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert path.read_bytes()==bad and not r.authorize('synthetic_testing',backend=tmp_path)['allowed'] and not r.authorize('live_trading',backend=tmp_path)['allowed']


def test_source_change(monkeypatch,tmp_path):
    first=inputs();second=deepcopy(first);second[0]['implementation_fingerprints'][r.IMPLEMENTATIONS[0]]['bytes']=2
    it=iter((first,second));monkeypatch.setattr(r,'snapshot',lambda root:next(it))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert not (tmp_path/r.REPORT).exists()


@pytest.mark.parametrize('raws',[(),(b'{}',)*4,(b'{}',)*3,(b'{}',)*5])
def test_bad_pins(raws):
    with pytest.raises(ValueError):r.authenticate_bundle(raws)


def test_permission_contract_is_copy():
    x=a.permissions();x['live_trading']='ALLOW_DEVELOPMENT_ONLY';assert a.permissions()['live_trading']=='DENY'


def test_no_path_overwrite(monkeypatch,tmp_path):
    args=inputs();monkeypatch.setattr(r,'snapshot',lambda root:deepcopy(args))
    path=tmp_path/r.REPORT;path.parent.mkdir(parents=True);path.write_bytes(b'bad')
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)
    assert path.read_bytes()==b'bad'
