"""Synthetic-only risk-control tests; no model, market or held-out data reads."""
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
from math import ceil, floor
import json
import pytest
from ml.backtesting import risk_readiness as rr
from ml.backtesting.risk_controls import (RiskConfig,RiskEngine,Q,ACK,SYNTHETIC_STRATEGY,buy_cost,sell_value,identity)

T=rr.T; P=rr.P; SIZE=rr.SIZE


def ev(kind,t=0,**kw):return {'kind':kind,'now':T+t,**kw}
def mark(t=0,p=P):return ev('MARK',t,close_time=T+t,price=p)
def buy(t=0,q=SIZE):return ev('REQUEST',t,side='BUY',quantity=q,strategy=SYNTHETIC_STRATEGY)
def sell(t=0):return ev('REQUEST',t,side='SELL',quantity=0,strategy='exit')
def active(**kw):return RiskEngine(RiskConfig(synthetic_authorized=True,**kw))
def queued(e,t=0,q=SIZE):
    e.apply(mark(t));return e.apply(buy(t,q))['order_id']
def filled(e,t=0,q=SIZE):
    oid=queued(e,t,q);return e.apply(ev('FILL',t,order_id=oid,price=P))
def verdict(r):return r['outcome']+(':'+r['reason'] if r['reason'] else '')


def replay_spec(spec,*,restart_every=False):
    eng=RiskEngine(RiskConfig(**spec['config']))
    for template,expected in zip(spec['events'],spec['expected'],strict=True):
        event=deepcopy(template)
        if event.get('order_id')=='pending':event['order_id']=eng.state['pending']['id']
        if event.get('expected_head')=='head':event['expected_head']=eng.head
        assert verdict(eng.apply(event))==expected
        if restart_every:
            serial=json.loads(json.dumps(eng.journal()));restored=RiskEngine.restore(serial,trusted_head=eng.head)
            assert restored.state==eng.state and restored.journal()==eng.journal();eng=restored
    return eng


@pytest.mark.parametrize('spec',rr.fixtures(),ids=lambda x:x['name'])
def test_scenario(spec):
    a=replay_spec(spec);b=replay_spec(spec,restart_every=True)
    assert a.journal()==b.journal()


@pytest.mark.parametrize('price',[1,3,99999999,P,P+1,10**20])
@pytest.mark.parametrize('qty',[1,17,SIZE,10**20])
@pytest.mark.parametrize('fee,adverse',[(0,0),(1000,250),(100000,100000)])
def test_rounding(price,qty,fee,adverse):
    cfg=RiskConfig(fee_ppm=fee,adverse_ppm=adverse)
    b=ceil(Fraction(price*(1000000+adverse),1000000))*qty
    s=floor(Fraction(price*(1000000-adverse),1000000))*qty
    assert buy_cost(price,qty,cfg)==b+ceil(Fraction(b*fee,1000000))
    assert sell_value(price,qty,cfg)==s-ceil(Fraction(s*fee,1000000))


@pytest.mark.parametrize('field,value', [('synthetic_authorized',1),('max_allocation_ppm',0),('max_allocation_ppm',1000000),('reserve_atoms',-1),('reserve_atoms',True),('max_quantity_atoms',0),('daily_loss_ppm',0),('drawdown_ppm',1000000),('max_failures',0),('max_failures',101),('freshness_seconds',0),('freshness_seconds',61),('pending_seconds',0),('pending_seconds',3601),('fee_ppm',-1),('fee_ppm',100001),('adverse_ppm',False),('adverse_ppm',100001)])
def test_invalid_config(field,value):
    with pytest.raises(ValueError):replace(RiskConfig(),**{field:value})


@pytest.mark.parametrize('event',[{},ev('UNKNOWN'),ev('MARK',close_time=T,price=0),ev('MARK',close_time=T,price=True),ev('MARK',close_time=T,price=1.1),ev('MARK',close_time=T,price=10**20+1),ev('MARK',close_time=T,price=P,extra=1),ev('MARK',close_time='bad',price=P),ev('REQUEST',side='BUY',quantity=0,strategy='x'),ev('REQUEST',side='SELL',quantity=1,strategy='x'),ev('REQUEST',side='HOLD',quantity=0,strategy=''),ev('REQUEST',side='SHORT',quantity=1,strategy='x'),ev('REQUEST',side='BUY',quantity=True,strategy='x'),ev('ACCOUNT',cash=-1,quantity=0),ev('ACCOUNT',cash=1,quantity=False),ev('FILL',order_id=1,price=P),ev('REJECT',order_id=1),ev('CANCEL',order_id=1),ev('EXPIRE',order_id=1),ev('RECOVER',ack=1,expected_head='bad'),ev('EMERGENCY',-1),ev('EMERGENCY',now_bad=1),{'kind':'EMERGENCY','now':True}])
def test_invalid_events_are_atomic(event):
    e=active();e.apply(mark());before=e.journal()
    with pytest.raises(ValueError):e.apply(event)
    assert e.journal()==before


@pytest.mark.parametrize('age,allowed',[(0,True),(59,True),(60,True),(61,False),(119,False)])
def test_freshness_boundary(age,allowed):
    e=active();e.apply(mark());r=e.apply(buy(age));assert (r['outcome']=='QUEUED')==allowed


@pytest.mark.parametrize('qty,allowed',[(49999999,True),(50000000,True),(50000001,False)])
def test_exact_allocation_boundary(qty,allowed):
    e=active(fee_ppm=0,adverse_ppm=0);e.apply(mark());assert (e.apply(buy(q=qty))['outcome']=='QUEUED')==allowed


@pytest.mark.parametrize('reserve_delta,allowed',[(-1,True),(0,True),(1,False)])
def test_exact_reserve_boundary(reserve_delta,allowed):
    cash=1000*Q;cost=buy_cost(P,SIZE,RiskConfig());e=active(reserve_atoms=cash-cost+reserve_delta);e.apply(mark());assert (e.apply(buy())['outcome']=='QUEUED')==allowed


@pytest.mark.parametrize('p,day,draw',[(950*10**8+1,False,False),(950*10**8,True,False),(950*10**8-1,True,False),(875*10**8+1,True,False),(875*10**8,True,True),(875*10**8-1,True,True)])
def test_exact_loss_boundaries(p,day,draw):
    e=active(fee_ppm=0,adverse_ppm=0);filled(e);e.apply(mark(60,p));assert e.state['daily_halt']==day;assert ('DRAWDOWN' in e.state['latches'])==draw


def test_no_pyramiding_and_wrong_token():
    e=active();oid=queued(e);before=e.journal()
    with pytest.raises(ValueError):e.apply(ev('FILL',order_id=oid+1,price=P))
    assert e.journal()==before
    e.apply(ev('FILL',order_id=oid,price=P));assert verdict(e.apply(buy()))=='BLOCKED:POSITION_ALREADY_OPEN'
    with pytest.raises(ValueError):e.apply(ev('FILL',order_id=oid,price=P))


def test_new_day_no_mark():
    e=active();e.apply(mark(86340));assert verdict(e.apply(buy(86400)))=='BLOCKED:DATA_NOT_FRESH'
    e.apply(mark(86400));assert verdict(e.apply(buy(86400)))=='BLOCKED:PERSISTENT_SUSPENSION'


def test_latched_daily_cannot_recover_same_day_even_after_equity_improves():
    e=active(fee_ppm=0,adverse_ppm=0);filled(e);e.apply(mark(60,950*10**8));e.apply(mark(120,1100*10**8));assert e.state['daily_halt']
    oid=e.apply(sell(120))['order_id'];e.apply(ev('FILL',120,order_id=oid,price=1100*10**8));assert verdict(e.apply(ev('RECOVER',120,ack=ACK,expected_head=e.head)))=='BLOCKED:RECOVERY_LOSS_LIMIT'


def test_fill_rechecks_account():
    e=active();oid=queued(e);e.apply(ev('ACCOUNT',cash=1,quantity=0));assert verdict(e.apply(ev('FILL',order_id=oid,price=P)))=='REJECTED:ACCOUNT_UNRECONCILED'
    assert e.state['quantity']==0 and e.state['pending'] is None


def test_fill_rechecks_freshness():
    e=active();oid=queued(e);assert verdict(e.apply(ev('FILL',61,order_id=oid,price=P)))=='REJECTED:DATA_NOT_FRESH'
    assert e.state['quantity']==0


def test_failure_counter_reset_not_latch():
    e=active();filled(e);oid=e.apply(sell())['order_id'];e.apply(ev('REJECT',order_id=oid));oid=e.apply(sell())['order_id'];e.apply(ev('REJECT',order_id=oid));assert 'EXECUTION' in e.state['latches']
    oid=e.apply(sell())['order_id'];e.apply(ev('FILL',order_id=oid,price=P));assert e.state['failures']==0 and 'EXECUTION' in e.state['latches']


def test_nonmutating_views():
    e=active();r=e.apply(mark());r['state']['cash']=0;j=e.journal();j['records'][0]['state']['cash']=0;s=e.state;s['cash']=0
    assert e.state['cash']==1000*Q and RiskEngine.restore(e.journal(),trusted_head=e.head).state==e.state


@pytest.mark.parametrize('mutation',[lambda j:j['records'][0]['state'].update(cash=0),lambda j:j['records'][0]['event'].update(price=1),lambda j:j['records'].reverse(),lambda j:j['records'].pop(),lambda j:j['genesis']['config'].update(synthetic_authorized=False),lambda j:j.update(head='0'*64),lambda j:j['records'][0].update(record_id='0'*64)])
def test_tampered_journal(mutation):
    e=active();filled(e);j=e.journal();mutation(j)
    with pytest.raises(ValueError):RiskEngine.restore(j,trusted_head=e.head)


def test_rollback_with_coherent_prefix():
    e=active();e.apply(mark());prefix=e.journal();e.apply(buy())
    with pytest.raises(ValueError):RiskEngine.restore(prefix,trusted_head=e.head)


def test_rehashed_record_rejected():
    e=active();filled(e);j=e.journal();last=j['records'][-1];last['state']['cash']+=1;last.pop('record_id');last['record_id']=identity(last);j['head']=last['record_id']
    with pytest.raises(ValueError):RiskEngine.restore(j,trusted_head=j['head'])


def test_chronological_reversal_atomic():
    e=active();e.apply(mark(60));before=e.journal()
    with pytest.raises(ValueError):e.apply(ev('EMERGENCY',59))
    assert e.journal()==before


def fake_inputs():
    parent={'source_context':{'synthetic_test':True}}
    fps={n:{'bytes':1,'sha256':'a'*64} for n in rr.IMPLEMENTATIONS}
    return rr.context_for(parent,fps),parent


def test_publication(tmp_path,monkeypatch):
    inputs=fake_inputs();monkeypatch.setattr(rr,'snapshot',lambda root:deepcopy(inputs))
    with pytest.raises(ValueError,match='missing'):rr.run_readiness(backend=tmp_path,verify_only=True)
    status,first=rr.run_readiness(backend=tmp_path);assert status=='CREATED'
    target=tmp_path/rr.REPORT;original=target.read_bytes()
    assert rr.run_readiness(backend=tmp_path)==('REUSED',first)
    assert rr.run_readiness(backend=tmp_path,verify_only=True)==('VERIFIED',first)
    assert target.read_bytes()==original
    tampered=deepcopy(first);tampered['disposition']='REVIEW_SHORTLIST';tampered.pop('risk_readiness_id');tampered['risk_readiness_id']=rr.p.identity(tampered);target.write_bytes(rr.p.canonical(tampered))
    with pytest.raises(ValueError,match='overwrite'):rr.run_readiness(backend=tmp_path)
    assert target.read_bytes()==rr.p.canonical(tampered)


def test_changed_source(tmp_path,monkeypatch):
    a=fake_inputs();b=deepcopy(a);b[0]['implementation_fingerprints'][rr.IMPLEMENTATIONS[0]]['bytes']=2
    seq=iter([a,b]);monkeypatch.setattr(rr,'snapshot',lambda root:next(seq))
    with pytest.raises(ValueError,match='Sources changed'):rr.run_readiness(backend=tmp_path)
    assert not (tmp_path/rr.REPORT).exists()


def test_parent_pin():
    with pytest.raises(ValueError,match='bytes changed'):rr.authenticate(b'{}')


def test_protected_contract():
    c=rr.contract();assert c['disposition']=='NO_TRADE' and not c['production_authorization'] and not c['default_config']['synthetic_authorized']
    assert not rr.policy()['trading_approved'] and not rr.policy()['test_partition_used'] and rr.policy()['historical_simulations_executed']==0
