"""Phase 4.5A: exact descriptive diagnostics, no simulations or selection."""
from collections import Counter
from fractions import Fraction as F
from statistics import median

PROFILES = ('zero', 'base', 'stress', 'delay')
COSTS = ('fees_paid', 'execution_drag', 'estimated_exit_fee', 'estimated_exit_drag')
CLASSES = ('NET_POSITIVE', 'COST_ERODED', 'GROSS_NONPOSITIVE', 'FLAT_NO_COST')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cell(profile):
    m = profile['metrics']
    capital, gross, net = F(m['initial_cash']), F(m['gross_total_pnl']), F(m['net_return'])
    fees, drag, exit_fee, exit_drag = (F(m[k]) for k in COSTS)
    total = fees + drag + exit_fee + exit_drag
    require(capital == 1000 and min(fees, drag, exit_fee, exit_drag) >= 0, 'Invalid capital/costs')
    pnl = F(m['final_liquidation_equity']) - capital
    require(pnl == gross - total == net * capital and total == F(profile['total_liquidation_cost_usdt']), 'Cost reconciliation')
    n = m['closed_trades']
    require(type(n) is int and n >= 0 and sum(m[k] for k in ('wins','losses','breakeven_trades')) == n, 'Trade count mismatch')
    flat = F(m['final_quantity']) == 0
    trade_net = F(m['closed_trade_net_profit'])
    require(trade_net == F(m['net_realized_pnl']), 'Realized trade mismatch')
    require((m['expectancy_usdt'] is None if not n else F(m['expectancy_usdt']) == trade_net/n), 'Expectancy mismatch')
    if flat:
        require(pnl == trade_net and exit_fee == exit_drag == 0, 'Flat portfolio mismatch')
    diagnosis = ('NET_POSITIVE' if pnl > 0 else 'COST_ERODED' if gross > 0 else
                 'FLAT_NO_COST' if gross == total == 0 else 'GROSS_NONPOSITIVE')
    # Gross and cost per CLOSED round trip only if no terminal position remains.
    # Otherwise aggregate gross/cost includes an open trade and cannot be divided by closed trades.
    per_trade = flat and n > 0
    return {'diagnosis': diagnosis, 'gross_pnl_usdt': str(gross), 'liquidation_pnl_usdt': str(pnl),
            'paid_fees_usdt': str(fees), 'execution_drag_usdt': str(drag),
            'estimated_exit_cost_usdt': str(exit_fee+exit_drag), 'total_cost_usdt': str(total),
            'gross_return': str(gross/capital), 'net_return': str(net), 'cost_return_drag': str(total/capital),
            'cost_fraction_of_positive_gross': str(total/gross) if gross > 0 else None,
            'closed_trades': n, 'terminal_flat': flat, 'wins': m['wins'], 'losses': m['losses'],
            'breakeven_trades': m['breakeven_trades'], 'win_rate': m['win_rate'], 'profit_factor': m['profit_factor'],
            'net_expectancy_usdt': m['expectancy_usdt'],
            'gross_per_closed_trade_usdt': str(gross/n) if per_trade else None,
            'cost_per_closed_trade_usdt': str(total/n) if per_trade else None,
            'exposure': m['exposure'], 'max_drawdown': m['max_drawdown'], 'turnover': m['turnover'],
            'mean_holding_minutes': m['mean_holding_minutes']}


def group(cells):
    c = Counter(x['diagnosis'] for x in cells)
    require(bool(cells), 'Empty group')
    def med(k):
        vals = [F(x[k]) for x in cells if x[k] is not None]
        return str(median(vals)) if vals else None
    return {'count': len(cells), 'diagnoses': {k:c[k] for k in CLASSES},
            'closed_trades': sum(x['closed_trades'] for x in cells),
            'median_net_return': med('net_return'), 'median_gross_return': med('gross_return'),
            'median_cost_return_drag': med('cost_return_drag'),
            'median_net_expectancy_usdt': med('net_expectancy_usdt'),
            'median_cost_per_closed_trade_usdt': med('cost_per_closed_trade_usdt')}


def analyze(parent):
    src = parent['analysis']; rows = src['rows']; ids = [r['candidate_id'] for r in rows]
    require(len(ids)==41 and len(set(ids))==41 and ids[:2]==['cash','passive'], 'Candidate inventory')
    require(src['frozen_comparison']['disposition']=='NO_TRADE' and src['eligible_count']==0 and
            src['frozen_comparison']['eligible_ranked']==[], 'Approved disposition changed')
    out=[]
    for r in rows:
        require(set(r['profiles'])==set(PROFILES), 'Profile inventory')
        diag={p:cell(r['profiles'][p]) for p in PROFILES}
        out.append({'candidate_id':r['candidate_id'], 'family':r['family'], 'profiles':diag,
                    'failed_gates':None if r['eligibility'] is None else [k for k,v in r['eligibility']['gates'].items() if not v]})
    active=out[2:]; base=[r['profiles']['base'] for r in active]
    positive=[r for r in active if F(r['profiles']['base']['net_return'])>0]
    require(all(r['failed_gates'] for r in active),'Unexpected eligible candidate')
    intersections={'base_positive':len(positive), 'base_minimum_30_trades':sum(x['closed_trades']>=30 for x in base),
                   'base_positive_and_minimum_30_trades':sum(x['closed_trades']>=30 and F(x['net_return'])>0 for x in base),
                   'positive_base_below_30_trades':[r['candidate_id'] for r in positive if r['profiles']['base']['closed_trades']<30],
                   'only_minimum_trades_failed':[r['candidate_id'] for r in active if r['failed_gates']==['minimum_trades']]}
    # Sign transitions are matched comparisons, not pure causal estimates.
    transitions={}
    for a,b in (('zero','base'),('base','stress'),('base','delay')):
        counts=Counter(('positive' if F(r['profiles'][a]['net_return'])>0 else 'nonpositive')+'_to_'+
                       ('positive' if F(r['profiles'][b]['net_return'])>0 else 'nonpositive') for r in active)
        transitions[a+'_to_'+b]={x+'_to_'+y:counts[x+'_to_'+y] for x in ('positive','nonpositive') for y in ('positive','nonpositive')}
    return {'rows':out,'active_by_profile':{p:group([r['profiles'][p] for r in active]) for p in PROFILES},
            'active_by_family':{f:{p:group([r['profiles'][p] for r in active if r['family']==f]) for p in PROFILES} for f in sorted({r['family'] for r in active})},
            'positive_return_transitions':transitions,'eligibility_intersections':intersections,'disposition':'NO_TRADE'}
