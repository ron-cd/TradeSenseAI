from copy import deepcopy
from datetime import datetime, timezone, timedelta
from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import json
import pytest
from ml.backtesting import evaluation_protocol as e, protocol_readiness as r
from ml.backtesting import simulator as sim, strategy as st, cost_execution as ex
from ml.backtesting import synthetic_readiness as p, alignment_readiness as ar

D=Decimal

def bars(prices, start=datetime(2026,4,30,23,58,tzinfo=timezone.utc)):
    return [sim.Candle(start+i*sim.MINUTE,D(o),max(D(o),D(c)),min(D(o),D(c)),D(c)) for i,(o,c) in enumerate(prices)]

def obs(candles, probs=None):
    return [st.ProbabilityObservation(c.close_time,*v) for c,v in zip(candles,probs or [(0.,0.,1.)]*len(candles),strict=True)]

@pytest.mark.parametrize('family,count',[(st.Family.CASH,1),(st.Family.BUY_HOLD,1),(st.Family.CLASS,3),(st.Family.UP,9),(st.Family.MOVEMENT,27)])
def test_grid(family,count):
    cs=[c for c in e.candidates() if c.family is family]
    assert len(cs)==count and len(set(c.candidate_id for c in cs))==count
    for c in cs:
        cfg=c.config();assert cfg.family==family
        if family in st.MODEL_FAMILIES: assert cfg.max_holding_minutes in (5,15,30)
        if family is st.Family.UP: assert cfg.entry_up==cfg.exit_down in (.2,.3,.4)
        if family is st.Family.MOVEMENT: assert cfg.movement_min in (.2,.4,.6) and cfg.direction_entry==cfg.direction_exit in (.55,.60,.65)

def test_grid_unique():
    c=r.contract();assert len(e.registry())==41 and len(c['run_order'])==len(set(map(tuple,c['run_order'])))==164
    assert c['run_order']==[list(x) for x in product(e.registry(),e.profiles())]
    assert c['primary_profile']=='base' and c['comparison']['no_eligible']=='NO_TRADE'

@pytest.mark.parametrize('profile,values',[('zero',(0,0,0,0,0)),('base',(1000,1000,100,150,0)),('stress',(1000,1000,250,500,0)),('delay',(1000,1000,100,150,1))])
def test_profiles(profile,values):
    assert e.profiles()[profile]==ex.ExecutionConfig(*values)

@pytest.mark.parametrize('profile,cash,close',r.VECTORS)
def test_sizing(profile,cash,close):
    c=e.profiles()[profile]; qty,budget,estimated=e.size_at_close(D(cash),D(close),c)
    # Independent rational cost oracle (round toward adverse side).
    def ceil(x):return -(-x.numerator//x.denominator)
    budget_atoms=Fraction(min(D(cash),D('1000')))*Fraction(95,100)*10**16
    assert Fraction(budget)*10**16==budget_atoms.numerator//budget_atoms.denominator
    tick=ceil(Fraction(D(close))*10**8*(1+Fraction(c.half_spread_ppm+c.slippage_ppm,10**6)))
    def cost(q):
        notional=tick*q
        return notional+ceil(Fraction(notional*c.buy_fee_ppm,10**6))
    n=int(Fraction(qty)*10**8)
    assert cost(n)==Fraction(estimated)*10**16<=Fraction(budget)*10**16
    assert n==sim.MAX_INPUT*10**8 or cost(n+1)>Fraction(budget)*10**16
    with localcontext() as ctx:
        ctx.prec=2;assert e.size_at_close(D(cash),D(close),c)==(qty,budget,estimated)

@pytest.mark.parametrize('cash,price',[(D('-1'),D('100')),(D('NaN'),D('100')),(D('1e-17'),D('100')),(D('1'),D('0')),(D('1'),D('1e-9')),(D('1'),D('Infinity')),(1,D('100'))])
def test_invalid_sizing(cash,price):
    with pytest.raises(ValueError):e.size_at_close(cash,price,ex.BASE)

def test_invalid_execution():
    with pytest.raises(ValueError):e.size_at_close(D('1000'),D('100'),None)

@pytest.mark.parametrize('candidate_id,profile',list(product(e.registry(),e.profiles())))
def test_all_cells(candidate_id,profile):
    cs=bars([('100','100')]*3+[('100','101')]*3+[('101','102')]*3+[('102','102')]*3)
    needs=e.registry()[candidate_id].family in st.MODEL_FAMILIES
    probabilities=obs(cs,[(0.,0.,1.)]*5+[(1.,0.,0.)]*7) if needs else None
    result,audit=e.simulate_candidate(iter(cs),candidate_id,profile,observations=probabilities)
    m=e.summarize(result,audit)
    assert len(audit)==len(cs)==len(result.simulation.steps)
    assert all(x.portfolio.cash>=0 and x.portfolio.quantity>=0 for x in result.simulation.steps)
    assert all(a['decision'].order.quantity!=e.PROBE for a in audit if a['sizing'] and a['sizing']['quantity']>e.PROBE)
    assert Fraction(m['net_return'])==(Fraction(D(m['final_liquidation_equity']))-1000)/1000
    assert sum(x['bars'] for x in m['months'].values())==len(cs)
    a,b=m['months'].values();assert a['end_liquidation_equity']==b['start_liquidation_equity']
    assert (1+Fraction(a['return']))*(1+Fraction(b['return']))==1+Fraction(m['net_return'])
    if candidate_id=='cash': assert m['net_return']=='0' and m['closed_trades']==0 and m['turnover']=='0'
    else: assert m['filled_buys']>=1

@pytest.mark.parametrize('profile',e.profiles())
def test_matched_initial_size(profile):
    cs=bars([('100','100')]*3)
    p_result,p_audit=e.simulate_candidate(cs,'passive',profile)
    a_result,a_audit=e.simulate_candidate(cs,'class_h05',profile,observations=obs(cs))
    assert p_audit[0]['sizing']==a_audit[0]['sizing']
    assert p_result.simulation.orders[0].filled_quantity==a_result.simulation.orders[0].filled_quantity

@pytest.mark.parametrize('profile',('zero','base','stress','delay'))
def test_gap_reject(profile):
    cs=bars([('100','100'),('200','200'),('200','200')])
    result,audit=e.simulate_candidate(cs,'passive',profile)
    assert len(result.simulation.orders)==1 and result.simulation.orders[0].status=='REJECTED'
    assert result.simulation.final_portfolio.cash==D('1000')
    assert audit[1]['decision'].reason=='PASSIVE_HOLD'

@pytest.mark.parametrize('kind',('missing','extra','stale','future','passive_obs','wrong_candidate','wrong_profile'))
def test_invalid_stream(kind):
    cs=bars([('100','100')]*2); o=obs(cs); c='class_h05';profile='base'
    if kind=='missing': o=o[:1]
    if kind=='extra': o+=o[-1:]
    if kind=='stale': o=[o[0],o[0]]
    if kind=='future': o=list(reversed(o))
    if kind=='passive_obs':c='cash'
    if kind=='wrong_candidate':c='unknown'
    if kind=='wrong_profile':profile='unknown'
    with pytest.raises(ValueError):e.simulate_candidate(cs,c,profile,observations=o)

def test_causal_prefix():
    a=bars([('100','100')]*3+[('100','100')]); b=bars([('100','100')]*3+[('900','900')])
    r1,d1=e.simulate_candidate(a,'class_h05','base',observations=obs(a))
    r2,d2=e.simulate_candidate(b,'class_h05','base',observations=obs(b))
    assert r1.simulation.steps[:3]==r2.simulation.steps[:3] and d1[:3]==d2[:3]


def test_metric_exact_roundtrip():
    cs=bars([('100','100'),('100','110'),('120','120')]); o=obs(cs,[(0.,0.,1.),(1.,0.,0.),(0.,1.,0.)])
    result,audit=e.simulate_candidate(cs,'class_h05','zero',observations=o);m=e.summarize(result,audit)
    assert m['closed_trades']==1 and m['wins']==1 and m['profit_factor'] is None
    assert m['final_liquidation_equity']=='1190.0000000000000000' and m['net_return']=='19/100'
    assert m['max_drawdown']=='0' and m['expectancy_usdt']=='190' and m['worst_trade_usdt']=='190.0000000000000000'
    assert m['exposure']=='1/3' and m['turnover']=='209/100' and m['mean_holding_minutes']=='1'
    assert m['months']['2026-04']['return']=='19/200' and Fraction(m['months']['2026-05']['return'])==Fraction(95,1095)


def test_metric_loss_and_drawdown():
    cs=bars([('100','100'),('100','90'),('80','80')]);o=obs(cs,[(0.,0.,1.),(1.,0.,0.),(0.,1.,0.)])
    result,audit=e.simulate_candidate(cs,'class_h05','zero',observations=o);m=e.summarize(result,audit)
    assert m['net_return']=='-19/100' and m['max_drawdown']=='19/100' and m['profit_factor']=='0' and m['win_rate']=='0'


def test_no_trade_metrics():
    result,audit=e.simulate_candidate(bars([('100','100')]),'cash','base'); m=e.summarize(result,audit)
    assert m['net_return']==m['max_drawdown']=='0'
    assert all(m[k] is None for k in ('win_rate','profit_factor','expectancy_usdt','worst_trade_usdt','mean_holding_minutes'))


def fake_metrics():
    def row(ret='0',dd='0',trades=0,monthly='0',buys=0):
        return {'net_return':ret,'max_drawdown':dd,'closed_trades':trades,'filled_buys':buys,
                'months':{k:{'return':monthly} for k in ('2026-04','2026-05','2026-06')}}
    m={x:row() for x in product(e.registry(),e.profiles())}
    m['passive','base']=row('1/100','1/20',buys=1)
    for p in e.profiles():m['class_h05',p]=row('1/20','1/25',30,'1/100',30)
    return m


def test_comparison_rank():
    m=fake_metrics();a=e.compare(m);assert a['eligible_ranked']==['class_h05'] and a['disposition']=='REVIEW_SHORTLIST' and not a['final_strategy_selected']
    for profile in e.profiles():m['class_h15',profile]=deepcopy(m['class_h05',profile])
    assert e.compare(m)['eligible_ranked']==['class_h05','class_h15']
    m['class_h15','base']['max_drawdown']='1/30';assert e.compare(m)['eligible_ranked']==['class_h15','class_h05']

@pytest.mark.parametrize('case',('cash','passive','trades','dd','stress','delay','months','passive_rejected'))
def test_gate_failure(case):
    m=fake_metrics();b=m['class_h05','base']
    if case=='cash':b['net_return']='0'
    if case=='passive':b['net_return']='1/100'
    if case=='trades':b['closed_trades']=29
    if case=='dd':b['max_drawdown']='1/19'
    if case=='stress':m['class_h05','stress']['net_return']='0'
    if case=='delay':m['class_h05','delay']['net_return']='-1/100'
    if case=='months':b['months']['2026-04']['return']='0';b['months']['2026-05']['return']='0'
    if case=='passive_rejected':m['passive','base']['filled_buys']=0
    out=e.compare(m);assert not out['eligible_ranked'] and out['disposition']=='NO_TRADE'


def test_comparison_missing():
    m=fake_metrics();del m['cash','zero']
    with pytest.raises(ValueError):e.compare(m)


def test_report_copy():
    c={'x':{'y':1}};report=r.build_report(c);report['policy']['model_fits']=1;report['source_context']['x']['y']=2
    assert r.build_report(c)['policy']['model_fits']==0 and c['x']['y']==1
    original=r.build_report(c);body=dict(original);assert body.pop('protocol_readiness_id')==p.identity(body)


def test_publish(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'snapshot',lambda root:{'dummy':1})
    assert r.run_readiness(backend=tmp_path)[0]=='CREATED'
    assert r.run_readiness(backend=tmp_path)[0]=='REUSED'
    assert r.run_readiness(backend=tmp_path,verify_only=True)[0]=='VERIFIED'
    path=tmp_path/r.REPORT;report=p.parse(path.read_bytes());report['policy']['historical_strategy_evaluated']=True
    report.pop('protocol_readiness_id');report['protocol_readiness_id']=p.identity(report);path.write_text(json.dumps(report))
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path)


def test_missing(tmp_path):
    with pytest.raises(ValueError):r.run_readiness(backend=tmp_path,verify_only=True)


def test_publication_failure(tmp_path,monkeypatch):
    monkeypatch.setattr(r,'snapshot',lambda root:{'dummy':1})
    def fail(*a):raise OSError('fail')
    monkeypatch.setattr(r.os,'link',fail)
    with pytest.raises(OSError):r.run_readiness(backend=tmp_path)
    assert list((tmp_path/r.REPORT).parent.iterdir())==[]


def test_snapshot(tmp_path,monkeypatch):
    # Authenticate a tiny opaque stream; must never decode or call model or market loader.
    root=tmp_path;directory=root/ar.DIRECTORY;directory.mkdir(parents=True)
    data=b'not a CSV';fp=p.fingerprint(data);(directory/ar.STREAM).write_bytes(data)
    context={'fake':'approved'}
    report=ar.make_report(context,{},data);raw=p.canonical(report);(directory/ar.REPORT).write_bytes(raw)
    monkeypatch.setattr(r,'ALIGNMENT_ID',report['alignment_readiness_id']);monkeypatch.setattr(r,'ALIGNMENT_FP',p.fingerprint(raw));monkeypatch.setattr(r,'CSV_FP',fp)
    monkeypatch.setattr(ar,'parent_snapshot',lambda root:(None,None,None,context))
    monkeypatch.setattr(ar,'load_aligned',lambda **kw:pytest.fail('Historical decoding prohibited'))
    for n in r.IMPLEMENTATIONS:
        path=root/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'fixture')
    assert r.snapshot(root)['aligned_csv_fingerprint']==fp
    (directory/ar.STREAM).write_bytes(b'changed')
    with pytest.raises(ValueError):r.snapshot(root)
