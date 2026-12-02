"""Synthetic-only Phase 4.2 readiness; preserve all Phase 4.1 artifacts."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from datetime import timedelta
from decimal import Decimal

from ml.backtesting import synthetic_readiness as parent
from ml.backtesting import simulator as sim
from ml.backtesting import strategy as st

BACKEND = parent.BACKEND
VERSION = 'strategy-readiness-v1'
REPORT = 'reports/backtesting-v1/strategy-readiness-v1/strategy_readiness.json'
PARENT_ID = '13a923feb644c04909c6a84e0073526b076fa2802d9940614ca0265b4f369ae0'
SIMULATION_ID = '2db56842e23b6d54530a3582b5b7eac54fe2e847a5dc6cd9bc7c99016d12c397'
IMPLEMENTATIONS = tuple('ml/backtesting/' + n for n in (
    'strategy.py', 'strategy_readiness.py', 'explore_strategy_readiness.py'))
CONTRACT = {
    'families': [f.value for f in st.Family],
    'probability_columns': list(st.OUTPUT_COLUMNS),
    'probability_row_sum_atol': st.ATOL,
    'derived_score_atol': st.ATOL,
    'tie_break_class_ids': [1, 0, 2],
    'zero_movement_conditional_up': .5,
    'timestamp': 'prediction_time_equals_completed_candle_close_utc',
    'stream': 'one_observation_per_model_decision_no_lookahead_or_surplus',
    'sizing': 'explicit_fixed_base_quantity_signal_close_affordability_then_next_open_check',
    'buy_and_hold': 'first_bar_only_no_retry_no_exit',
    'class_based': 'enter_up_exit_down',
    'up_probability': 'enter_p_up_ge_entry_up_exit_p_down_ge_exit_down',
    'movement_direction': 'movement_gate_both_sides_conditional_up_entry_conditional_down_exit',
    'threshold_comparison': 'inclusive_float64_no_threshold_rounding',
    'holding_duration': 'minutes_from_observed_entry_open_timed_exit_precedes_probability_exit',
    'holding_duration_range': [1, 10080],
    'rejected_entry': 'no_automatic_retry_new_model_signal_may_submit_new_order',
    'end_policy': parent.CONTRACT['end_policy'],
    'execution_contract_id': SIMULATION_ID,
    'production_thresholds': None,
}
POLICY = {**parent.POLICY, 'synthetic_probability_inputs_only': True,
          'historical_threshold_optimization': False, 'parent_simulation_preserved': True}


def safe(backend, name):
    if name not in (*IMPLEMENTATIONS, REPORT):
        return parent.safe(backend, name)
    path = backend / name
    sim.require(path.resolve() == path, 'Redirected strategy artifact.')
    return path


def snapshot(backend):
    raw = safe(backend, parent.REPORT).read_bytes()
    approved = parent.verified(raw, 'backtest_readiness_id', PARENT_ID)
    context = parent.snapshot(backend)
    sim.require(approved['source_context'] == context and approved['simulation_contract_id'] ==
                SIMULATION_ID == parent.identity(approved['simulation_contract']) and
                approved['simulation_contract'] == parent.CONTRACT and approved['policy'] == parent.POLICY,
                'Phase 4.1 provenance or contract mismatch.')
    sim.require(parent.canonical(approved) == parent.canonical(parent.build_report(context)),
                'Phase 4.1 synthetic reconstruction mismatch.')
    return {'backtest_readiness_id': PARENT_ID, 'simulation_contract_id': SIMULATION_ID,
            'backtest_report_fingerprint': parent.fingerprint(raw), 'parent_source_context': context,
            'implementation_fingerprints': {n: parent.fingerprint(safe(backend,n).read_bytes())
                                            for n in IMPLEMENTATIONS}}


# Deliberately fictional, shared prices and synthetic probability observations.
# No candidate is ranked, selected or optimized. All values are test fixtures.
PRICES = [('100','100'),('110','115'),('120','119'),('105','105'),('100','100'),
          ('110','112'),('120','120'),('130','128'),('125','125'),('115','115')]
PROBS = [(0.1,0.2,0.7),(0.2,0.6,0.2),(0.5,0.25,0.25),(0.05,0.65,0.3),
         (0.35,0.2,0.45),(0.1,0.8,0.1),(0.1,0.5,0.4),(0.6,0.2,0.2),
         (0.,1.,0.),(0.1,0.2,0.7)]


def config(family, quantity='2', duration=3):
    return st.StrategyConfig(family, None if family is st.Family.CASH else Decimal(quantity),
        duration if family in st.MODEL_FAMILIES else None,
        entry_up=.4 if family is st.Family.UP else None,
        exit_down=.4 if family is st.Family.UP else None,
        movement_min=.4 if family is st.Family.MOVEMENT else None,
        direction_entry=.65 if family is st.Family.MOVEMENT else None,
        direction_exit=.65 if family is st.Family.MOVEMENT else None)


def fixtures():
    cases = {f.value: (config(f), '1000', PRICES, PROBS if f in st.MODEL_FAMILIES else None)
             for f in st.Family}
    cases.update({
        'gap_rejection_then_new_signal': (config(st.Family.CLASS,'2',1), '100',
            [('40','40'),('60','40'),('40','40'),('45','45')], [(0.,0.,1.)]*4),
        'signal_close_unaffordable': (config(st.Family.CLASS,'2',1), '100',
            [('60','60'),('40','40'),('40','40')], [(0.,0.,1.)]*3),
        'passive_gap_no_retry': (config(st.Family.BUY_HOLD,'2'), '100',
            [('40','40'),('60','40'),('40','40')], None),
        'movement_boundary_and_zero': (st.StrategyConfig(st.Family.MOVEMENT,Decimal('1'),3,
            movement_min=.5,direction_entry=.75,direction_exit=.75), '100',
            [('10','10')]*5, [(.125,.5,.375),(0.,1.,0.),(.375,.5,.125),(.0,1.,0.),(.125,.5,.375)]),
        'up_entry_and_exit_while_neutral': (config(st.Family.UP,'1'), '100',
            [('10','10'),('11','12'),('13','13')], [(.1,.5,.4),(.4,.5,.1),(0.,1.,0.)]),
        'one_minute_timeout': (config(st.Family.UP,'1',1), '100',
            [('10','10'),('11','12'),('13','13')], [(0.,0.,1.)]*3),
    })
    return cases


def scenarios():
    out = {}
    for name,(cfg,cash,prices,probs) in fixtures().items():
        candles=[]
        for i,(op,cl) in enumerate(prices):
            o,c=Decimal(op),Decimal(cl)
            candles.append(sim.Candle(parent.START+timedelta(minutes=i),o,max(o,c),min(o,c),c))
        observations = None if probs is None else [st.ProbabilityObservation(c.close_time,*p)
                                                    for c,p in zip(candles,probs,strict=True)]
        result,audit = st.simulate_strategy(iter(candles),cfg,initial_cash=Decimal(cash),observations=observations)
        out[name] = {'config':parent.encode(cfg),'observations':parent.encode(observations),
                     'decisions':parent.encode(audit),'simulation':{**parent.encode(result),'summary':parent.encode(result.summary)}}
    return out


def build_report(context):
    report={'version':VERSION,'status':'PASSED','source_context':context,'strategy_contract':deepcopy(CONTRACT),
            'strategy_contract_id':parent.identity(CONTRACT),'scenarios':scenarios(),'policy':dict(POLICY)}
    report['strategy_readiness_id']=parent.identity(report)
    return report


def run_readiness(*,verify_only=False,backend=BACKEND):
    root=Path(backend).resolve();path=safe(root,REPORT)
    if verify_only:
        sim.require(path.is_file(),'Missing strategy readiness report.')
    context=snapshot(root);report=build_report(context)
    sim.require(snapshot(root)==context,'Source bytes changed during simulation.')
    if path.exists():
        sim.require(parent.canonical(parent.parse(path.read_bytes()))==parent.canonical(report),
                    'Existing strategy report differs; no overwrite.')
        return ('VERIFIED' if verify_only else 'REUSED'),report
    sim.require(not verify_only,'Missing strategy readiness report.')
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(prefix='.strategy-stage-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(json.dumps(report,indent=4,ensure_ascii=True,allow_nan=False).encode('utf-8')+b'\n')
            stream.flush();os.fsync(stream.fileno())
        sim.require(snapshot(root)==context,'Source bytes changed before publication.')
        try:
            os.link(temp,path)
        except FileExistsError:
            sim.require(parent.canonical(parent.parse(path.read_bytes()))==parent.canonical(report),
                        'Concurrent report differs.')
            return 'REUSED',report
        return 'CREATED',report
    finally:
        Path(temp).unlink(missing_ok=True)
