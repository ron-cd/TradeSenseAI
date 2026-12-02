"""Read-only comparison of authenticated Phase 4.4C metrics. No simulation.
All differences use exact rational strings; return differences are ratio units,
not percentages. A shortlist is development evidence only, not authorization.
"""
from copy import deepcopy
from fractions import Fraction as F
from ml.backtesting import evaluation_protocol as e

PROFILES = ('zero', 'base', 'stress', 'delay')
MONTHS = ('2026-04', '2026-05', '2026-06')
RATIO_DELTAS = ('net_return', 'max_drawdown', 'exposure', 'turnover')
COST_FIELDS = ('fees_paid', 'execution_drag', 'estimated_exit_fee', 'estimated_exit_drag')
CONTRASTS = (('base_minus_zero', 'base', 'zero'),
             ('stress_minus_base', 'stress', 'base'),
             ('delay_minus_base', 'delay', 'base'))


def total_cost(m):
    return sum((F(m[k]) for k in COST_FIELDS), F(0))


def compare_profile(m, cash, passive):
    """Preserve the original exact metrics; add matched benchmark differences."""
    r = F(m['net_return']); total = total_cost(m)
    e.require(F(m['initial_cash']) == F(cash['initial_cash']) == F(passive['initial_cash']) == 1000,
              'Nonmatching initial capital.')
    e.require(set(m['months']) == set(MONTHS), 'Incomplete months.')
    e.require(F(m['final_liquidation_equity']) - 1000 == F(m['gross_total_pnl']) - total,
              'Liquidation cost reconciliation failed.')
    return {'metrics': deepcopy(m),
            'excess_cash': str(r-F(cash['net_return'])),
            'excess_passive': str(r-F(passive['net_return'])),
            'passive_entry_filled': passive['filled_buys'] == 1,
            'total_liquidation_cost_usdt': str(total),
            'gross_reference_return': str(F(m['gross_total_pnl'])/1000),
            'liquidation_cost_ratio': str(total/1000),
            'positive_months': sum(m['months'][k]['return'] is not None and F(m['months'][k]['return'])>0 for k in MONTHS)}


def contrast(a, b):
    """Matched candidate, profile A minus B; not a causal cost attribution."""
    out = {k: str(F(a[k])-F(b[k])) for k in RATIO_DELTAS+COST_FIELDS}
    out['closed_trades'] = a['closed_trades']-b['closed_trades']
    out['total_liquidation_cost_usdt'] = str(total_cost(a)-total_cost(b))
    out['gross_total_pnl'] = str(F(a['gross_total_pnl'])-F(b['gross_total_pnl']))
    out['monthly_return'] = {k: None if a['months'][k]['return'] is None or b['months'][k]['return'] is None else
                             str(F(a['months'][k]['return'])-F(b['months'][k]['return'])) for k in MONTHS}
    return out


def distribution(rows, profile):
    rs = [r['profiles'][profile] for r in rows]
    returns = [F(r['metrics']['net_return']) for r in rs]
    return {'count': len(rs), 'positive': sum(v>0 for v in returns),
            'negative': sum(v<0 for v in returns), 'flat': sum(v==0 for v in returns),
            'zero_closed_trades': sum(r['metrics']['closed_trades']==0 for r in rs),
            'closed_trades': sum(r['metrics']['closed_trades'] for r in rs)}


def analyze(metrics):
    """Apply the approved compare() unchanged. Retain every cell in grid order."""
    frozen = e.compare(metrics)
    by_id = {r['candidate_id']:r for r in frozen['candidates']}
    rows = []
    for c in e.candidates():
        n = c.candidate_id
        mp = {k:metrics[n,k] for k in PROFILES}
        rows.append({'candidate_id': n, 'family': c.family.value,
                     'profiles': {k: compare_profile(mp[k],metrics['cash',k],metrics['passive',k]) for k in PROFILES},
                     'sensitivity': {label:contrast(mp[a],mp[b]) for label,a,b in CONTRASTS},
                     'eligibility': deepcopy(by_id.get(n))})
    active = rows[2:]
    gates = tuple(frozen['candidates'][0]['gates'])
    counts = {g:sum(r['gates'][g] for r in frozen['candidates']) for g in gates}
    families = dict.fromkeys(r['family'] for r in active)
    return {'rows':rows, 'frozen_comparison':frozen,
            'gate_pass_counts':counts,
            'active_distribution':{p:distribution(active,p) for p in PROFILES},
            'family_distribution':{family:{p:distribution([r for r in active if r['family']==family],p)
                                         for p in PROFILES} for family in families},
            'eligible_count':len(frozen['eligible_ranked'])}
