"""Synthetic-only tests. No production data, inference or model fitting."""
from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal as D
from fractions import Fraction
from itertools import product
import hashlib
import json
import pytest
from ml.backtesting import development_backtest as d, development_readiness as r
from ml.backtesting import evaluation_protocol as e, historical_alignment as a
from ml.backtesting import simulator as sim, strategy as st, synthetic_readiness as p
from ml.backtesting import protocol_readiness as pr, alignment_readiness as ar


def market(prices=None, probs=None):
    if prices is None:
        prices=[('100','100'),('100','102'),('102','101'),('101','99'),('99','98'),('98','101'),('101','102'),('102','100'),('100','99'),('99','98'),('98','100'),('100','103')]*4
    start=datetime(2026,4,30,23,58,tzinfo=timezone.utc)
    cs=tuple(sim.Candle(start+i*sim.MINUTE,D(o),max(D(o),D(c)),min(D(o),D(c)),D(c)) for i,(o,c) in enumerate(prices))
    if probs is None:probs=[[(.05,.9,.05),(.05,.25,.7),(.7,.25,.05),(.2,.2,.6),(.15,.65,.2),(.3,.3,.4)][i%6] for i in range(len(cs))]
    return a.AlignedMarket(cs,tuple(st.ProbabilityObservation(c.close_time,*v) for c,v in zip(cs,probs,strict=True)))


def small_contract(m,order=None):
    c=r.run_contract(); months={}
    for candle in m.candles:
        k=candle.open_time.strftime('%Y-%m');months[k]=months.get(k,0)+1
    if order is not None:c['run_order']=order;c['run_count']=len(order)
    c.update(rows_per_run=len(m.candles),months=months,first_open=m.candles[0].open_time.isoformat(),last_open=m.candles[-1].open_time.isoformat(),last_mark=m.candles[-1].close_time.isoformat())
    return c


def raw_result(m, candidate,profile):
    return e.simulate_candidate(iter(m.candles),candidate,profile,observations=iter(m.observations) if e.registry()[candidate].family in st.MODEL_FAMILIES else None)


@pytest.mark.parametrize('candidate,profile',list(product(e.registry(),e.profiles())))
def test_full_grid(candidate,profile):
    m=market(); x=d.execute_cell(m,candidate,profile);c=small_contract(m)
    r.validate_payload(x,c,candidate,profile)
    assert x['evidence']['bars']==48
    assert x['metrics']['months']['2026-04']['bars']==2
    assert x['metrics']['months']['2026-05']['bars']==46
    assert Fraction(x['metrics']['net_return'])+1== (1+Fraction(x['metrics']['months']['2026-04']['return']))*(1+Fraction(x['metrics']['months']['2026-05']['return']))


@pytest.mark.parametrize('profile',list(e.profiles()))
def test_deterministic_hashes(profile):
    m=market();x=d.execute_cell(m,'up20_h05',profile)
    assert x==d.execute_cell(m,'up20_h05',profile)
    res,audit=raw_result(m,'up20_h05',profile);s=res.simulation
    records={'steps':s.steps,'orders':s.orders,'trades':s.closed_trades,'decisions':audit,'step_costs':res.step_costs,'order_costs':res.order_costs,'trade_costs':res.trade_costs}
    assert x['ledger_sha256']=={k:hashlib.sha256(b''.join(p.canonical(p.encode(v))+b'\n' for v in vs)).hexdigest() for k,vs in records.items()}


@pytest.mark.parametrize('profile',list(e.profiles()))
def test_no_trade_retained(profile):
    m=market([('100','100')]*6,[(0.,1.,0.)]*6);x=d.execute_cell(m,'class_h05',profile)
    assert x['metrics']['net_return']=='0' and x['metrics']['closed_trades']==0
    assert x['metrics']['profit_factor'] is None and x['ledger_sha256']['trades']==hashlib.sha256(b'').hexdigest()


@pytest.mark.parametrize('profile',list(e.profiles()))
def test_losing_retained(profile):
    m=market([('100','100'),('100','80'),('80','60'),('60','50'),('50','40')],[(0.,0.,1.)]+[(1.,0.,0.)]*4)
    x=d.execute_cell(m,'class_h05',profile)
    assert Fraction(x['metrics']['net_return'])<0 and x['metrics']['closed_trades']==1


@pytest.mark.parametrize('profile',list(e.profiles()))
def test_gap_rejection(profile):
    m=market([('100','100'),('200','200'),('200','200')],[(0.,0.,1.)]*3)
    x=d.execute_cell(m,'passive',profile); assert x['metrics']['rejected_orders']==1 and x['metrics']['filled_buys']==0 and x['metrics']['net_return']=='0'


@pytest.mark.parametrize('profile',list(e.profiles()))
def test_last_instruction_expires(profile):
    m=market([('100','100')]*2,[(0.,1.,0.),(0.,0.,1.)]);x=d.execute_cell(m,'class_h05',profile)
    assert x['metrics']['expired_orders']==1 and x['metrics']['filled_buys']==0


def test_pending_and_timeout():
    m=market([('100','100')]*20,[(0.,0.,1.)]*20); x=d.execute_cell(m,'class_h05','delay')
    assert x['metrics']['pending_suppressions']>0 and Fraction(x['metrics']['mean_holding_minutes'])==6


def test_rounding_and_tiny_sell_price():
    m=market([('0.00000001','0.00000001')]*8,[(0.,0.,1.)]+[(1.,0.,0.)]*7)
    x=d.execute_cell(m,'class_h05','base'); assert x['metrics']['filled_buys']==1 and x['metrics']['rejected_orders']>0 and x['metrics']['final_quantity']!='0E-8'
    r.validate_payload(x,small_contract(m),'class_h05','base')


@pytest.mark.parametrize('field',['cash','quantity','cost_basis','realized_pnl','unrealized_pnl','market_value','equity'])
def test_tampered_portfolio(field):
    m=market();res,audit=raw_result(m,'up20_h05','base');s=res.simulation;steps=list(s.steps)
    port=steps[4].portfolio;steps[4]=replace(steps[4],portfolio=replace(port,**{field:getattr(port,field)+D('1')}))
    with pytest.raises(ValueError):d.audit_run(m,'up20_h05','base',replace(res,simulation=replace(s,steps=tuple(steps))),audit)


@pytest.mark.parametrize('field',['liquidation_equity','fees_paid','execution_drag','gross_total_pnl','estimated_exit_fee','estimated_exit_drag'])
def test_tampered_step_cost(field):
    m=market();res,audit=raw_result(m,'up20_h05','base');sc=list(res.step_costs);sc[4]={**sc[4],field:sc[4][field]+D('1')}
    with pytest.raises(ValueError):d.audit_run(m,'up20_h05','base',replace(res,step_costs=tuple(sc)),audit)


def test_tampered_order():
    m=market();res,audit=raw_result(m,'up20_h05','base');s=res.simulation;events=list(s.orders);events[0]=replace(events[0],execution_time=events[0].execution_time+sim.MINUTE)
    with pytest.raises(ValueError):d.audit_run(m,'up20_h05','base',replace(res,simulation=replace(s,orders=tuple(events))),audit)


def test_tampered_trade():
    m=market();res,audit=raw_result(m,'up20_h05','base');s=res.simulation;trades=list(s.closed_trades);trades[0]=replace(trades[0],realized_pnl=trades[0].realized_pnl+D('1'))
    with pytest.raises(ValueError):d.audit_run(m,'up20_h05','base',replace(res,simulation=replace(s,closed_trades=tuple(trades))),audit)


def test_tampered_sizing():
    m=market();res,audit=raw_result(m,'up20_h05','base');audit=list(audit);i=next(i for i,x in enumerate(audit) if x['sizing']);audit[i]=deepcopy(audit[i]);audit[i]['sizing']['budget']+=D('1')
    with pytest.raises(ValueError):d.audit_run(m,'up20_h05','base',res,audit)


def test_tampered_frozen_summary(monkeypatch):
    m=market();original=e.summarize
    monkeypatch.setattr(e,'summarize',lambda *args:{**original(*args),'net_return':'100'})
    with pytest.raises(ValueError,match='Frozen summary'):d.execute_cell(m,'class_h05','base')


@pytest.fixture
def workspace(tmp_path,monkeypatch):
    m=market();order=[['cash','base'],['passive','base'],['class_h05','delay'],['up20_h05','stress']]
    contract=small_contract(m,order);context={'test_fixture':'synthetic only','source':'unchanged'}
    monkeypatch.setattr(r,'snapshot',lambda root:deepcopy(context));monkeypatch.setattr(r,'run_contract',lambda:deepcopy(contract));monkeypatch.setattr(r,'load_market',lambda root:m)
    monkeypatch.setattr(e,'compare',lambda *_:pytest.fail('Ranking forbidden'))
    return tmp_path,m,context,contract


def run(root,mode='run'):return r.run_readiness(backend=root,mode=mode,progress=lambda _:None)


def test_lifecycle(workspace,monkeypatch):
    root,m,context,c=workspace;status,report=run(root);assert status=='CREATED'
    raw=(root/r.REPORT).read_bytes();original=d.execute_cell
    monkeypatch.setattr(d,'execute_cell',lambda *args:pytest.fail('Unexpected simulation'))
    monkeypatch.setattr(r,'load_market',lambda *args:pytest.fail('Unexpected market decoding'))
    assert run(root)==('REUSED',report) and run(root,'verify')==('VERIFIED',report)
    monkeypatch.setattr(d,'execute_cell',original);monkeypatch.setattr(r,'load_market',lambda _:m)
    assert run(root,'replay')==('REPLAYED',report) and (root/r.REPORT).read_bytes()==raw


def test_interrupted_resume(workspace,monkeypatch):
    root,m,context,c=workspace;original=d.execute_cell;calls=[]
    def interrupted(m,c,p):
        calls.append((c,p))
        if len(calls)==3:raise KeyboardInterrupt()
        return original(m,c,p)
    monkeypatch.setattr(d,'execute_cell',interrupted)
    with pytest.raises(KeyboardInterrupt):run(root)
    assert len(list((root/r.CHECKPOINTS).iterdir()))==2 and not (root/r.REPORT).exists() and not (root/r.LOCK).exists()
    calls.clear()
    def resumed(m,c,p):calls.append((c,p));return original(m,c,p)
    monkeypatch.setattr(d,'execute_cell',resumed);status,report=run(root)
    assert status=='CREATED' and calls==[tuple(x) for x in c['run_order'][2:]] and len(report['cells'])==4


def test_all_checkpoint_no_report(workspace,monkeypatch):
    root,*_=workspace;_,report=run(root);(root/r.REPORT).unlink()
    monkeypatch.setattr(d,'execute_cell',lambda *args:pytest.fail('Unexpected simulation'))
    assert run(root)==('CREATED',report)


@pytest.mark.parametrize('mode',['verify','replay'])
def test_missing_report(workspace,mode):
    with pytest.raises(ValueError,match='Complete report'):run(workspace[0],mode)


def test_gap_checkpoint(workspace):
    root,*_=workspace;run(root);next((root/r.CHECKPOINTS).glob('002*')).unlink()
    with pytest.raises(ValueError,match='contiguous prefix'):run(root)


def test_extra_checkpoint(workspace):
    root,*_=workspace;run(root);(root/r.CHECKPOINTS/'unexpected.json').write_text('{}')
    with pytest.raises(ValueError,match='contiguous prefix'):run(root)


def test_source_context_change(workspace):
    root,m,ctx,c=workspace;run(root);ctx['source']='changed'
    with pytest.raises(ValueError,match='Checkpoint identity'):run(root)


def test_rehashed_report_tamper(workspace):
    root,*_=workspace;_,report=run(root);report['policy']['candidate_ranked']=True;report.pop('development_readiness_id');report['development_readiness_id']=p.identity(report);(root/r.REPORT).write_bytes(p.canonical(report))
    with pytest.raises(ValueError,match='Published report differs'):run(root,'verify')


def test_rehashed_invalid_checkpoint(workspace):
    root,*_=workspace;_,report=run(root);cp=next((root/r.CHECKPOINTS).glob('001*'));cell=p.parse(cp.read_bytes());cell['payload']['metrics']['net_return']='99';cell.pop('checkpoint_id');cell['checkpoint_id']=p.identity(cell);cp.write_bytes(p.canonical(cell))
    with pytest.raises(ValueError,match='Summary ratio'):run(root)


def test_rehashed_consistent_ledger_change_requires_replay(workspace):
    root,m,ctx,c=workspace;_,report=run(root)
    # Hashes cannot authenticate fabricated ledger bytes without replay. Change
    # only a nonempty ledger hash and coherently rehash both artifacts.
    cell=report['cells'][0];cell['payload']['ledger_sha256']['steps']='a'*64;cell.pop('checkpoint_id');cell['checkpoint_id']=p.identity(cell)
    cp=next((root/r.CHECKPOINTS).glob('001*'));cp.write_bytes(p.canonical(cell));report.pop('development_readiness_id');report['development_readiness_id']=p.identity(report);(root/r.REPORT).write_bytes(p.canonical(report))
    assert run(root,'verify')[0]=='VERIFIED'
    with pytest.raises(ValueError,match='Replay mismatch'):run(root,'replay')


def test_source_change_during_run(workspace,monkeypatch):
    root,m,ctx,c=workspace;original=d.execute_cell
    def change(*args):
        x=original(*args);ctx['source']='changed';return x
    monkeypatch.setattr(d,'execute_cell',change)
    with pytest.raises(ValueError,match='Sources changed before checkpoint'):run(root)
    assert not (root/r.CHECKPOINTS).exists() and not (root/r.REPORT).exists()


def test_lock(workspace):
    root,*_=workspace;(root/r.LOCK).mkdir(parents=True)
    with pytest.raises(ValueError,match='lock exists'):run(root)
    assert (root/r.LOCK).is_dir()


def test_no_overwrite(tmp_path):
    target=tmp_path/'test.json';r.atomic_publish(target,{'a':1});before=target.read_bytes()
    with pytest.raises(FileExistsError):r.atomic_publish(target,{'a':2})
    assert target.read_bytes()==before and list(tmp_path.iterdir())==[target]


def test_failed_publication_cleanup(tmp_path,monkeypatch):
    def fail(*args):raise OSError('mock failure')
    monkeypatch.setattr(r.os,'link',fail)
    with pytest.raises(OSError):r.atomic_publish(tmp_path/'test.json',{'a':1})
    assert not list(tmp_path.iterdir())


def test_contract_id():
    c=r.run_contract();assert p.identity(c)=='b783cb63c84aa96b68c607d5b12657885a71083e33a4de672017a02c7416f3c0'
    assert c['run_count']==164 and c['rows_per_run']==131025 and sum(c['months'].values())==131025


def test_pinned_market_loader(tmp_path,monkeypatch):
    m=market();raw=a.encode(m);report={'status':'PASSED','stream_fingerprint':p.fingerprint(raw),'evidence':{'sections':a.sections(m),'boundaries':a.boundaries(m)}}
    report['alignment_readiness_id']=p.identity(report);b=p.canonical(report);directory=tmp_path/ar.DIRECTORY;directory.mkdir(parents=True);(directory/ar.REPORT).write_bytes(b);(directory/ar.STREAM).write_bytes(raw)
    monkeypatch.setattr(pr,'ALIGNMENT_FP',p.fingerprint(b));monkeypatch.setattr(pr,'ALIGNMENT_ID',report['alignment_readiness_id']);monkeypatch.setattr(pr,'CSV_FP',p.fingerprint(raw))
    monkeypatch.setattr(a,'ROWS',len(m.candles));monkeypatch.setattr(a,'START',m.candles[0].open_time);monkeypatch.setattr(a,'LAST_OPEN',m.candles[-1].open_time)
    assert r.load_market(tmp_path)==m
    (directory/ar.STREAM).write_bytes(raw+b'\n')
    with pytest.raises(ValueError,match='Approved CSV bytes changed'):r.load_market(tmp_path)


def test_protocol_snapshot(tmp_path,monkeypatch):
    context={'fixture':True};report=pr.build_report(context);raw=p.canonical(report);target=tmp_path/pr.REPORT;target.parent.mkdir(parents=True);target.write_bytes(raw)
    monkeypatch.setattr(r,'PROTOCOL_FP',p.fingerprint(raw));monkeypatch.setattr(r,'PROTOCOL_ID',report['protocol_readiness_id']);monkeypatch.setattr(r,'CONTRACT_ID',report['evaluation_contract_id']);monkeypatch.setattr(pr,'snapshot',lambda _:context)
    for name in r.IMPLEMENTATIONS:
        path=tmp_path/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(name.encode())
    snap=r.snapshot(tmp_path);assert snap['parent_source_context']==context and len(snap['implementation_fingerprints'])==3
    target.write_bytes(raw+b'\n')
    with pytest.raises(ValueError,match='protocol bytes changed'):r.snapshot(tmp_path)


def test_complete_matrix_publication(tmp_path,monkeypatch):
    m=market([('100','100'),('100','101'),('101','99'),('99','100')]*3)
    context={'fixture':'complete synthetic matrix'};contract=small_contract(m)
    monkeypatch.setattr(r,'snapshot',lambda _:deepcopy(context));monkeypatch.setattr(r,'run_contract',lambda:deepcopy(contract));monkeypatch.setattr(r,'load_market',lambda _:m)
    monkeypatch.setattr(e,'compare',lambda *_:pytest.fail('Ranking forbidden'))
    status,report=run(tmp_path)
    assert status=='CREATED' and report['inventory']['runs']==164 and report['inventory']['completed_candle_events']==164*12
    assert len(list((tmp_path/r.CHECKPOINTS).iterdir()))==164
    assert [(x['candidate_id'],x['profile_id']) for x in report['cells']]==[tuple(x) for x in contract['run_order']]
    assert run(tmp_path,'verify')==('VERIFIED',report)
