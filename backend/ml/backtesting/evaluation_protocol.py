"""Phase 4.4B research design and causal sizing adapter. No data or model I/O.
Only synthetic inputs are used by the readiness runner. Historical runs belong
 to a separately approved Phase 4.4C runner. Ratios are exact rational strings.
"""
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import product
from ml.backtesting import simulator as sim, strategy as st, cost_execution as ex

INITIAL_CASH = Decimal('1000')
ALLOCATION_PPM = 950_000
DURATIONS = (5, 15, 30)
UP_LEVELS = (20, 30, 40)
MOVEMENT_LEVELS = (20, 40, 60)
DIRECTION_LEVELS = (55, 60, 65)
PROBE = Decimal('0.00000001')
require = sim.require

@dataclass(frozen=True, slots=True)
class Candidate:
    candidate_id: str
    family: st.Family
    holding: int | None = None
    up_pct: int | None = None
    movement_pct: int | None = None
    direction_pct: int | None = None

    def config(self):
        return st.StrategyConfig(self.family, None if self.family is st.Family.CASH else PROBE,
            self.holding, None if self.up_pct is None else self.up_pct / 100,
            None if self.up_pct is None else self.up_pct / 100,
            None if self.movement_pct is None else self.movement_pct / 100,
            None if self.direction_pct is None else self.direction_pct / 100,
            None if self.direction_pct is None else self.direction_pct / 100)


def candidates():
    return (Candidate('cash', st.Family.CASH), Candidate('passive', st.Family.BUY_HOLD),
        *(Candidate(f'class_h{h:02}', st.Family.CLASS, h) for h in DURATIONS),
        *(Candidate(f'up{u:02}_h{h:02}', st.Family.UP, h, u) for u,h in product(UP_LEVELS,DURATIONS)),
        *(Candidate(f'm{m:02}_d{d:02}_h{h:02}', st.Family.MOVEMENT,h,None,m,d)
          for m,d,h in product(MOVEMENT_LEVELS,DIRECTION_LEVELS,DURATIONS)))


def profiles():
    return {'zero':ex.ZERO,'base':ex.BASE,'stress':ex.STRESS,
            'delay':ex.ExecutionConfig(1000,1000,100,150,1)}


def registry():
    return {c.candidate_id:c for c in candidates()}


def atoms(value):
    require(type(value) is Decimal and value.is_finite() and -32<=value.as_tuple().exponent<=32,
            'Expected exact finite Decimal quote amount.')
    n,d=value.as_integer_ratio(); q,r=divmod(n*10**sim.QUOTE_SCALE,d)
    require(r==0,'Nonintegral quote atoms.'); return q


def size_at_close(cash, close, execution):
    """Max whole BTC atoms with fee-inclusive estimated cost <= capped budget.
    No future price or holdings information. The next-open engine rechecks cash.
    Budget is a signal-time target, not a guaranteed fill-time notional cap.
    """
    require(type(execution) is ex.ExecutionConfig,'Expected execution config.')
    available=atoms(cash); require(available>=0,'Negative cash.')
    ref=sim.units(close)
    budget=min(available,atoms(INITIAL_CASH))*ALLOCATION_PPM//ex.PPM
    tick,_,_,_=ex.amounts(execution,sim.Action.BUY,ref,1)
    qty=min(sim.MAX_INPUT*10**sim.BASE_SCALE,
            budget*ex.PPM//(tick*(ex.PPM+execution.buy_fee_ppm)))
    _,notional,fee,_=ex.amounts(execution,sim.Action.BUY,ref,qty)
    require(notional+fee<=budget<=available,'Sizing invariant failed.')
    return sim.base(qty),sim.quote(budget),sim.quote(notional+fee)


def simulate_candidate(candles, candidate_id, profile_id, *, observations=None):
    """Reuse frozen rule logic with one-atom probe; replace BUY quantity only.
    The probe is never executed. If even one atom is unaffordable the original
    session returns HOLD. Pending-order and fill logic stay in Phase 4.3.
    """
    require(candidate_id in registry() and profile_id in profiles(),'Unknown candidate/profile.')
    c=registry()[candidate_id]; execution=profiles()[profile_id]
    session=st.StrategySession(c.config()); needs=c.family in st.MODEL_FAMILIES
    require((observations is not None)==needs,'Incorrect probability stream.')
    stream=iter(observations) if needs else None
    audit=[]
    def decide(ctx):
        obs=next(stream,None) if needs else None
        rule=session.decide(ctx,obs)
        decision=rule; sizing=None
        if rule.order.action is sim.Action.BUY:
            qty,budget,cost=size_at_close(ctx.portfolio.cash,ctx.candle.close,execution)
            sizing={'budget':budget,'estimated_cost':cost,'quantity':qty}
            decision=st.Decision(sim.Order(sim.Action.BUY,qty) if qty>0 else st.HOLD,
                                 rule.reason if qty>0 else 'SIZE_BELOW_ONE_ATOM',rule.holding_minutes)
        audit.append({'decision':decision,'sizing':sizing})
        return decision.order
    result=ex.simulate_cost(candles,decide,initial_cash=INITIAL_CASH,execution=execution,signal_cash_check=True)
    if needs:
        marker=object(); require(next(stream,marker) is marker,'Extra probability observations.')
    return result,tuple(audit)


def ratio(n,d):
    return str(Fraction(n,d)) if d else None


def summarize(result, audit):
    """Exact metrics for a completed run; no annualization or inference.
    Month membership follows candle open UTC; carry equity and position forward.
    All return/drawdown/exposure/turnover ratios are rational strings (not percent).
    """
    require(type(result) is ex.CostResult,'Expected cost result.')
    s=result.simulation; steps=s.steps; costs=result.step_costs
    require(len(steps)==len(costs)==len(audit)>0,'Ledger length mismatch.')
    initial=atoms(s.initial_cash); peak=initial; dd=Fraction(0); months={}; last=initial
    for step,cost in zip(steps,costs,strict=True):
        v=atoms(cost['liquidation_equity']); require(v>=0,'Negative liquidation equity.')
        peak=max(peak,v); dd=max(dd,Fraction(peak-v,peak))
        m=step.candle.open_time.strftime('%Y-%m')
        if m not in months: months[m]={'start_liquidation_equity':str(sim.quote(last)), 'bars':0}
        row=months[m]; row['bars']+=1; row['end_liquidation_equity']=str(sim.quote(v))
        last=v
    for row in months.values():
        start=atoms(Decimal(row['start_liquidation_equity'])); end_month=atoms(Decimal(row['end_liquidation_equity']))
        row['return']=ratio(end_month-start,start)
    pnl=[atoms(t.realized_pnl) for t in s.closed_trades]; wins=sum(x>0 for x in pnl); losses=sum(x<0 for x in pnl)
    positives=sum(x for x in pnl if x>0); negatives=-sum(x for x in pnl if x<0)
    filled=[e for e in s.orders if e.status=='FILLED']
    dispositions=[r['disposition'] for r in costs]
    end=costs[-1]; mark=atoms(s.final_portfolio.equity)
    return {'initial_cash':str(s.initial_cash),'final_marked_equity':str(s.final_portfolio.equity),
        'final_liquidation_equity':str(end['liquidation_equity']), 'marked_return':ratio(mark-initial,initial),
        'net_return':ratio(last-initial,initial),'max_drawdown':str(dd),'closed_trades':len(pnl),
        'wins':wins,'losses':losses,'breakeven_trades':len(pnl)-wins-losses,'win_rate':ratio(wins,len(pnl)),
        'profit_factor':ratio(positives,negatives),'closed_trade_net_profit':str(sim.quote(sum(pnl))),
        'expectancy_usdt':ratio(sum(pnl),len(pnl)*10**16),'worst_trade_usdt':str(sim.quote(min(pnl))) if pnl else None,
        'mean_holding_minutes':ratio(sum((t.exit_time-t.entry_time)//sim.MINUTE for t in s.closed_trades),len(pnl)),
        'exposure':ratio(sum(x.portfolio.quantity>0 for x in steps),len(steps)),
        'turnover':ratio(sum(atoms(e.notional) for e in filled),initial),
        'filled_buys':sum(e.order.action is sim.Action.BUY for e in filled),
        'filled_sells':sum(e.order.action is sim.Action.SELL for e in filled),
        'rejected_orders':sum(e.status=='REJECTED' for e in s.orders),
        'expired_orders':sum(e.status=='EXPIRED' for e in s.orders),
        'pending_suppressions':dispositions.count('PENDING_ORDER'),
        'fee_suppressions':dispositions.count('SIGNAL_CLOSE_COST_INSUFFICIENT_CASH'),
        'sizing_suppressions':sum(x['decision'].reason=='SIZE_BELOW_ONE_ATOM' for x in audit),
        'signal_cash_suppressions':sum(x['decision'].reason=='SIGNAL_CLOSE_INSUFFICIENT_CASH' for x in audit),
        'fees_paid':str(end['fees_paid']),'execution_drag':str(end['execution_drag']),
        'estimated_exit_fee':str(end['estimated_exit_fee']),'estimated_exit_drag':str(end['estimated_exit_drag']),
        'gross_total_pnl':str(end['gross_total_pnl']),'net_realized_pnl':str(s.final_portfolio.realized_pnl),
        'net_unrealized_pnl':str(s.final_portfolio.unrealized_pnl),'final_quantity':str(s.final_portfolio.quantity),
        'months':months}


def compare(metrics):
    """Predeclared shortlist only; call in 4.4D, never in protocol creation.
    Input: complete {(candidate_id,profile_id): summary} mapping. Exact comparisons.
    """
    require(set(metrics)==set(product(registry(),profiles())),'Incomplete or extra experiment cells.')
    f=Fraction; cash=metrics['cash','base']; passive=metrics['passive','base']
    require(all(f(metrics['cash',p]['net_return'])==0 for p in profiles()),'Invalid cash benchmark.')
    out=[]
    for c in candidates():
        if c.family not in st.MODEL_FAMILIES: continue
        n=c.candidate_id; b=metrics[n,'base']; ret=f(b['net_return']); dd=f(b['max_drawdown'])
        require(set(b['months'])=={'2026-04','2026-05','2026-06'},'Incomplete development months.')
        gates={'passive_base_filled':passive['filled_buys']==1, 'beats_cash':ret>f(cash['net_return']), 'beats_passive':ret>f(passive['net_return']),
            'minimum_trades':b['closed_trades']>=30, 'drawdown':dd<=min(f('1/10'),f(passive['max_drawdown'])),
            'stress_positive':f(metrics[n,'stress']['net_return'])>0,
            'delay_positive':f(metrics[n,'delay']['net_return'])>0,
            'positive_months':sum(v['return'] is not None and f(v['return'])>0 for v in b['months'].values())>=2}
        out.append({'candidate_id':n,'gates':gates,'eligible':all(gates.values()),
            'base_excess_cash':str(ret-f(cash['net_return'])),'base_excess_passive':str(ret-f(passive['net_return']))})
    ranked=sorted((r['candidate_id'] for r in out if r['eligible']),key=lambda n:
        (-f(metrics[n,'base']['net_return']),f(metrics[n,'base']['max_drawdown']),n))
    return {'candidates':out,'eligible_ranked':ranked,'disposition':'REVIEW_SHORTLIST' if ranked else 'NO_TRADE',
            'final_strategy_selected':False}
