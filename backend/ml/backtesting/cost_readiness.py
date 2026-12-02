"""Phase 4.3 synthetic-only cost and execution readiness, immutable publication."""
from copy import deepcopy
from decimal import Decimal
from datetime import timedelta
from pathlib import Path
import json
import os
import tempfile
from ml.backtesting import simulator as sim, strategy as st
from ml.backtesting import synthetic_readiness as p, strategy_readiness as s
from ml.backtesting import cost_execution as ex

BACKEND = p.BACKEND
REPORT = 'reports/backtesting-v1/cost-readiness-v1/cost_readiness.json'
VERSION = 'cost-readiness-v1'
PARENT_ID = 'd3eb034106ed9079e7cc8f8fe8e41233ae5a58172221a3fa5238c13563318e64'
STRATEGY_ID = '352a725484ccd82ec0cfd256eacf475d9900982ae8f3ae3ffc01b3709089be94'
IMPLEMENTATIONS = tuple('ml/backtesting/'+n for n in ('cost_execution.py','cost_readiness.py','explore_cost_readiness.py'))
CONTRACT = {
    'parent_strategy_contract_id': STRATEGY_ID, 'parent_simulation_contract_id': s.SIMULATION_ID,
    'rates': 'integer_ppm_per_side', 'rate_range': [0,100000],
    'price_adjustment': 'add_half_spread_and_slippage_once_adverse_to_side',
    'price_rounding': 'buy_ceil_sell_floor_1e-8', 'fee_rounding': 'ceil_1e-16_quote_atoms',
    'fee_currency': 'USDT', 'quote_accounting_places': 16,
    'delay': 'next_open_plus_additional_whole_bars', 'delay_range': [0,60],
    'pending_policy': 'one_pending_order_no_replacement_suppress_new_nonhold_instructions',
    'signal_cash_check': 'strategy_only_estimated_cost_at_signal_close_then_actual_open_check',
    'mark': 'unadjusted_close_no_exit_charge', 'liquidation': 'hypothetical_net_sale_at_close_no_mutation',
    'zero_sell_tick': 'reject_sale_liquidation_value_zero',
    'gross_pnl': 'reference_open_to_reference_open_or_mark_same_executed_quantity',
    'net_pnl': 'gross_less_actual_fees_and_adverse_price_drag_including_rounding',
    'end_policy': p.CONTRACT['end_policy'], 'production_costs_selected': False,
    'profiles': {k:p.encode(v) for k,v in [('zero',ex.ZERO),('base',ex.BASE),('stress',ex.STRESS)]},
}
POLICY = {**s.POLICY, 'parent_strategy_preserved':True, 'exchange_filters_applied':False,
          'historical_costs_estimated':False, 'cost_profiles_are_synthetic_assumptions':True}


def safe(root,name):
    if name not in (*IMPLEMENTATIONS,REPORT): return s.safe(root,name)
    path=root/name
    sim.require(path.resolve()==path,'Redirected cost artifact.')
    return path


def snapshot(root):
    raw=safe(root,s.REPORT).read_bytes()
    approved=p.verified(raw,'strategy_readiness_id',PARENT_ID)
    context=s.snapshot(root)
    sim.require(approved['source_context']==context and approved['strategy_contract_id']==STRATEGY_ID==
        p.identity(approved['strategy_contract']) and p.canonical(approved)==p.canonical(s.build_report(context)),
        'Phase 4.2 provenance or reconstruction mismatch.')
    return {'strategy_readiness_id':PARENT_ID,'strategy_contract_id':STRATEGY_ID,
        'strategy_report_fingerprint':p.fingerprint(raw),'parent_source_context':context,
        'implementation_fingerprints':{n:p.fingerprint(safe(root,n).read_bytes()) for n in IMPLEMENTATIONS}}


def candles(prices):
    result=[]
    for i,(op,cl) in enumerate(prices):
        o,c=Decimal(op),Decimal(cl)
        result.append(sim.Candle(p.START+timedelta(minutes=i),o,max(o,c),min(o,c),c))
    return result


def encode_result(result):
    return {**p.encode(result), 'simulation':{**p.encode(result.simulation),'summary':p.encode(result.simulation.summary)},
            'summary':p.encode(result.summary)}


def direct(cash, rows, execution):
    bars=candles([(o,c) for o,c,_,_ in rows])
    orders=iter(sim.Order(sim.Action(a),None if q is None else Decimal(q)) for _,_,a,q in rows)
    return {'config':None,'observations':None,'decisions':None,
        **encode_result(ex.simulate_cost(iter(bars),lambda ctx:next(orders),initial_cash=Decimal(cash),execution=execution))}


def strategy_case(fixture,execution):
    cfg,cash,prices,probs=fixture
    bars=candles(prices)
    obs=None if probs is None else [st.ProbabilityObservation(c.close_time,*v) for c,v in zip(bars,probs,strict=True)]
    result,audit=ex.simulate_cost_strategy(iter(bars),cfg,initial_cash=Decimal(cash),execution=execution,observations=obs)
    return {'config':p.encode(cfg),'observations':p.encode(obs),'decisions':p.encode(audit),**encode_result(result)}


def scenarios():
    out={}
    old=p.scenarios(); old_s=s.scenarios()
    for n,(cash,rows) in p.SCENARIOS.items():
        case=direct(cash,rows,ex.ZERO)
        sim.require(case['simulation']==old[n],f'Zero-cost simulator mismatch: {n}')
        out['zero_sim/'+n]=case
    fixtures=s.fixtures()
    for n,fixture in fixtures.items():
        case=strategy_case(fixture,ex.ZERO)
        sim.require(all(case[k]==old_s[n][k] for k in ('config','observations','decisions','simulation')),
                    f'Zero-cost strategy mismatch: {n}')
        out['zero_strategy/'+n]=case
    for profile,execution in [('base',ex.BASE),('stress',ex.STRESS),('delay',ex.ExecutionConfig(1000,1000,100,150,1))]:
        for family in st.Family:
            out[profile+'/'+family.value]=strategy_case(fixtures[family.value],execution)
    out['edge/fee_rejection']=direct('100',[('100','100','BUY','1'),('100','100','HOLD',None)],ex.ExecutionConfig(1000,0,0,0,0))
    out['edge/rounding']=direct('1',[('1','1','BUY','0.12345678'),('1.23456789','1.5','SELL',None),('2.34567891','2','HOLD',None)],ex.BASE)
    out['edge/zero_sell_tick']=direct('1',[('0.00000001','0.00000001','BUY','1'),('0.00000001','0.00000001','SELL',None),('0.00000001','0.00000001','HOLD',None)],ex.BASE)
    out['edge/delayed_expiry']=direct('100',[('10','10','BUY','1'),('20','20','SELL',None)],ex.ExecutionConfig(0,0,0,0,2))
    out['edge/signal_cost_rejection']=strategy_case((s.config(st.Family.CLASS,'1',1),'100',[('100','100')]*2,[(0.,0.,1.)]*2),ex.BASE)
    return out


def build_report(context):
    report={'version':VERSION,'status':'PASSED','source_context':deepcopy(context),'execution_contract':deepcopy(CONTRACT),
        'execution_contract_id':p.identity(CONTRACT),'scenarios':scenarios(),'policy':dict(POLICY)}
    report['cost_readiness_id']=p.identity(report)
    return report


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve();path=safe(root,REPORT)
    if verify_only: sim.require(path.is_file(),'Missing cost readiness report.')
    context=snapshot(root);report=build_report(context)
    sim.require(snapshot(root)==context,'Source bytes changed during simulation.')
    if path.exists():
        sim.require(p.canonical(p.parse(path.read_bytes()))==p.canonical(report),'Existing report differs; no overwrite.')
        return ('VERIFIED' if verify_only else 'REUSED'),report
    sim.require(not verify_only,'Missing cost readiness report.')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.cost-stage-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(json.dumps(report,indent=4,ensure_ascii=True,allow_nan=False).encode()+b'\n')
            stream.flush();os.fsync(stream.fileno())
        sim.require(snapshot(root)==context,'Source bytes changed before publication.')
        try: os.link(temp,path)
        except FileExistsError:
            sim.require(p.canonical(p.parse(path.read_bytes()))==p.canonical(report),'Concurrent report differs.')
            return 'REUSED',report
        return 'CREATED',report
    finally: Path(temp).unlink(missing_ok=True)
