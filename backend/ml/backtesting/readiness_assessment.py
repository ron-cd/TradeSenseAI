"""Phase 4.5D: development-only assessment, not an execution or security boundary."""
from fractions import Fraction
from collections import Counter
from copy import deepcopy

# Exact identifiers; no aliases, implicit grants, wildcards or caller overrides.
ALLOWED = ('read_only_monitoring_development', 'read_only_prediction_development',
           'synthetic_testing', 'approved_report_analysis')
DENIED = ('active_strategy_selection', 'model_driven_paper_trading', 'live_trading',
          'exchange_order_submission', 'final_test_access', 'final_test_unseal',
          'production_authorization', 'threshold_optimization', 'model_fitting',
          'historical_strategy_reevaluation', 'new_candidate_configuration')
ENGINEERING = (
    ('historical_data_processing', 'VERIFIED_DEVELOPMENT'),
    ('feature_engineering', 'VERIFIED_DEVELOPMENT'),
    ('probability_inference', 'VERIFIED_DEVELOPMENT'),
    ('chronological_simulation', 'VERIFIED_DEVELOPMENT'),
    ('cost_aware_backtesting', 'VERIFIED_DEVELOPMENT'),
    ('historical_diagnostics', 'VERIFIED_DEVELOPMENT'),
    ('risk_controls', 'VERIFIED_SYNTHETIC_ONLY'),
    ('read_only_monitoring', 'DEVELOPMENT_NOT_YET_VERIFIED'),
    ('read_only_prediction_delivery', 'DEVELOPMENT_NOT_YET_VERIFIED'),
    ('live_execution', 'NOT_AUTHORIZED_NOT_VERIFIED'),
)
LIMITATIONS = (
    'Development period previously used for model selection; overlapping candidates are not independent samples.',
    'No active candidate meets all frozen gates; positive returns do not establish economic readiness.',
    'Hypothetical execution costs, no observed order book, exchange filters or account fee validation.',
    'Sparse near-miss trading, limited exposure and monthly profit concentration; no causal attribution.',
    'Aggregate evidence lacks intrabar risk, capital-weighted exposure, recovery duration and trade-level concentration.',
    'Risk controls are synthetic single-writer tests, not a live execution guarantee; gaps can exceed loss limits.',
    'Live integration needs authenticated operator controls, trusted clocks/data, durable journals with external anchors, concurrency and real account/order reconciliation.',
    'No partial-fill handling, exchange order lifecycle integration or verified emergency execution path.',
    'Permission decisions are development policy checks, not an OS sandbox, credential system or broker enforcement boundary.',
)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def permissions():
    return {**{x: 'ALLOW_DEVELOPMENT_ONLY' for x in ALLOWED},
            **{x: 'DENY' for x in DENIED}}


def _policy_decision(capability):
    """Pure policy mapping, NOT an artifact authentication method.

    Use consolidated_readiness.authorize for a workspace-authenticated decision.
    """
    if type(capability) is not str:
        return {'allowed': False, 'reason': 'UNKNOWN_CAPABILITY'}
    if capability in ALLOWED:
        return {'allowed': True, 'reason': 'DEVELOPMENT_ONLY'}
    return {'allowed': False, 'reason': 'NO_TRADE_RESTRICTION' if capability in DENIED else 'UNKNOWN_CAPABILITY'}


def assess(comparison, diagnostics, exposure, risk):
    """Consolidate already authenticated summaries; never read candles or trade."""
    c, d, e = (x['analysis'] for x in (comparison, diagnostics, exposure))
    frozen = c['frozen_comparison']
    require(frozen['disposition'] == d['disposition'] == e['disposition'] == risk['disposition'] == 'NO_TRADE', 'Disposition mismatch')
    require(frozen['eligible_ranked'] == [] and frozen['final_strategy_selected'] is False and c['eligible_count'] == 0, 'Selection/eligibility mismatch')
    require(risk['risk_contract']['production_authorization'] is False and risk['risk_contract']['default_config']['synthetic_authorized'] is False, 'Authorization mismatch')
    for parent in (comparison, diagnostics, exposure, risk):
        require(parent['status'] == 'PASSED', 'Parent not ready')
        for key in ('final_strategy_selected','trading_approved','test_partition_used','threshold_changes'):
            require(parent['policy'][key] is False, 'Protected policy changed: '+key)
        for key in ('model_fits','calibrator_fits','historical_simulations_executed','new_configurations'):
            require(type(parent['policy'][key]) is int and parent['policy'][key] == 0, 'Protected count changed: '+key)
    ids = [r['candidate_id'] for r in c['rows']]
    require(len(ids) == len(set(ids)) == 41 and ids[:2] == ['cash','passive'], 'Candidate inventory')
    require(all([r['candidate_id'] for r in x['rows']] == ids for x in (d,e)), 'Candidate alignment')
    profiles = ('zero','base','stress','delay')
    for group in (c,d,e):
        require(all(set(r['profiles']) == set(profiles) for r in group['rows']), 'Profile inventory')
    active = c['rows'][2:]
    require([r['candidate_id'] for r in frozen['candidates']] == ids[2:], 'Eligibility inventory')
    require(all(r['eligibility'] == f for r,f in zip(active,frozen['candidates'],strict=True)), 'Eligibility row mismatch')
    gates = {k:sum(r['eligibility']['gates'][k] is True for r in active) for k in c['gate_pass_counts']}
    require(gates == c['gate_pass_counts'] and len(gates)==8, 'Gate counts changed')
    require(all(not all(r['eligibility']['gates'].values()) and r['eligibility']['eligible'] is False for r in active), 'Unexpected eligible configuration')
    positive = [r['candidate_id'] for r in active if Fraction(r['profiles']['base']['metrics']['net_return']) > 0]
    enough = [r['candidate_id'] for r in active if r['profiles']['base']['metrics']['closed_trades'] >= 30]
    overlap = [n for n in positive if n in enough]
    require(not overlap and len(positive)==10 and len(enough)==24, 'Frozen trade-count intersection changed')
    near = [r['candidate_id'] for r in active if [k for k,v in r['eligibility']['gates'].items() if not v] == ['minimum_trades']]
    require(near == e['near_miss_ids'] == d['eligibility_intersections']['only_minimum_trades_failed'], 'Near-miss alignment')
    by_profile = {}
    for profile in profiles:
        counts = Counter(r['profiles'][profile]['diagnosis'] for r in d['rows'][2:])
        counts = {k:counts[k] for k in ('NET_POSITIVE','COST_ERODED','GROSS_NONPOSITIVE','FLAT_NO_COST')}
        require(counts == d['active_by_profile'][profile]['diagnoses'] and counts['NET_POSITIVE']==c['active_distribution'][profile]['positive'], 'Diagnosis alignment')
        by_profile[profile] = {'diagnoses':counts,'median_exposure':e['active_by_profile'][profile]['median_exposure'],
                               'median_max_drawdown':e['active_by_profile'][profile]['median_max_drawdown'],
                               'closed_trades':c['active_distribution'][profile]['closed_trades']}
    near_rows=[]
    for n in near:
        r=e['rows'][ids.index(n)]['profiles']['base']
        near_rows.append({'candidate_id':n, **{k:r[k] for k in ('net_return','closed_trades','holding_bars','exposure','max_drawdown','june_share_of_net_pnl')}})
    require(risk['inventory']=={'cases':22,'events':127}, 'Synthetic inventory changed')
    require(len(risk['cases'])==22 and sum(len(x['journal']['records']) for x in risk['cases'])==127,'Synthetic journals incomplete')
    return {'disposition':'NO_TRADE','historical_inventory':deepcopy(comparison['parent_inventory']),
            'registered_candidates':41,'active_candidates':39,'eligible_candidates':0,'eligible_ranked':[],
            'gate_pass_counts':gates,'base_positive':len(positive),'base_minimum_trades':len(enough),
            'base_positive_and_minimum_trades':len(overlap),'profiles':by_profile,'near_misses':near_rows,
            'synthetic_risk_inventory':deepcopy(risk['inventory']),
            'engineering':dict(ENGINEERING),'economic_readiness':'NOT_ESTABLISHED',
            'production_authorization':False,'final_strategy_selected':False,'final_test_access':False,
            'phase_4_6':'DEFERRED_NO_ELIGIBLE_STRATEGY','next_development':'NON_EXECUTING_INFRASTRUCTURE_AND_READINESS_REVIEW',
            'limitations':list(LIMITATIONS)}
