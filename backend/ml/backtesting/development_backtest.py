"""Phase 4.4C: exact audit of one frozen candidate run, no filesystem I/O.
The approved engine executes the strategy. This module separately reconciles
cash, quantity, fee rounding, queued orders, trades and every close valuation.
Hashes are incremental, not a giant JSON serialization of the full ledger.
"""
from fractions import Fraction
from decimal import Decimal
import hashlib
from ml.backtesting import evaluation_protocol as e, simulator as sim
from ml.backtesting import strategy as st, synthetic_readiness as p

require = sim.require
Q = 10**16
B = 10**8
PPM = 10**6
MONTHS = {'2026-04':43200, '2026-05':44640, '2026-06':43185}


def atom(x, scale=Q):
    require(type(x) is Decimal and x.is_finite(), 'Invalid monetary amount.')
    a,b=x.as_integer_ratio(); n,r=divmod(a*scale,b)
    require(r==0,'Nonintegral ledger amount.'); return n


def money(n): return str(sim.quote(n))
def ratio(n,d): return str(Fraction(n,d)) if d else None


def amounts(cfg, side, price, qty):
    """Independent audit in exact integer units; no engine amounts() call."""
    adverse=cfg.half_spread_ppm+cfg.slippage_ppm
    buy=side is sim.Action.BUY
    n=price*(PPM+adverse if buy else PPM-adverse)
    tick=(n+PPM-1)//PPM if buy else n//PPM
    notional=tick*qty
    fee=(notional*(cfg.buy_fee_ppm if buy else cfg.sell_fee_ppm)+PPM-1)//PPM
    return tick,notional,fee,abs(tick-price)*qty


def add_hash(h, record):
    h.update(p.canonical(p.encode(record))); h.update(b'\n')


def audit_run(market, candidate_id, profile_id, result, audit):
    """Replay actual queued orders and reconcile each accounting record.
    Strategy-rule semantics are supplied by the approved strategy implementation;
    the audit checks order scheduling, sizing and all financial state separately.
    """
    s=result.simulation; cfg=e.profiles()[profile_id]
    require(result.execution==cfg and s.initial_cash==e.INITIAL_CASH and
            len(s.steps)==len(result.step_costs)==len(audit)==len(market.candles)>0 and
            len(s.orders)==len(result.order_costs) and len(s.closed_trades)==len(result.trade_costs), 'Ledger length/config mismatch.')
    initial=atom(e.INITIAL_CASH); cash=initial; qty=cost=realized=fees=drag=gross_real=0
    entry=pending=None; oi=ti=0; exposure=turnover=hold_sum=0
    wins=losses=breakeven=positive=negative=0; worst=None
    counts=dict.fromkeys(('filled_buys','filled_sells','rejected_orders','expired_orders','pending_suppressions','fee_suppressions','sizing_suppressions','signal_cash_suppressions'),0)
    peak=initial; peak_at=None; dd=Fraction(0); witness={'peak':money(initial),'trough':money(initial),'peak_time':None,'trough_time':None}
    months={}; last=initial; hashes={k:hashlib.sha256() for k in ('steps','orders','trades','decisions','step_costs','order_costs','trade_costs')}
    actions=sim.Action
    for i,(c,step,sc,audit_row) in enumerate(zip(market.candles,s.steps,result.step_costs,audit,strict=True)):
        require(step.candle==c,'Candle mismatch.')
        t=c.open_time; mark=atom(c.close,B)
        if pending is not None and pending[0]==i:
            _,signal,order=pending; pending=None
            require(oi<len(s.orders),'Missing order event.')
            ev,oc=s.orders[oi],result.order_costs[oi]; oi+=1
            ref=atom(c.open,B); side=order.action; requested=atom(order.quantity,B) if side is actions.BUY else qty
            tick,n,f,d=amounts(cfg,side,ref,requested)
            reason=('POSITION_ALREADY_OPEN' if qty else 'INSUFFICIENT_CASH' if n+f>cash else None) if side is actions.BUY else ('NO_OPEN_POSITION' if not qty else 'PRICE_BELOW_TICK' if not tick else None)
            pnl=0
            if reason:
                counts['rejected_orders']+=1
                require(ev.status=='REJECTED' and ev.reason==reason and ev.fill_price is None and ev.filled_quantity==ev.notional==ev.realized_pnl==0 and oc['fee']==oc['execution_drag']==0,'Rejected order mismatch.')
            else:
                fees+=f; drag+=d; turnover+=n
                if side is actions.BUY:
                    counts['filled_buys']+=1; qty=requested; cost=n+f; cash-=cost; entry=(t,tick,ref,f,d)
                else:
                    counts['filled_sells']+=1
                    require(entry is not None and ti<len(s.closed_trades),'Missing entry/trade.')
                    et,ep,er,ef,ed=entry; proceeds=n-f; pnl=proceeds-cost; gross=qty*(ref-er); gross_real+=gross
                    tr,tc=s.closed_trades[ti],result.trade_costs[ti]; ti+=1
                    require((tr.entry_time,tr.exit_time)==(et,t) and (atom(tr.quantity,B),atom(tr.entry_price,B),atom(tr.exit_price,B),atom(tr.cost_basis),atom(tr.proceeds),atom(tr.realized_pnl))==(qty,ep,tick,cost,proceeds,pnl),'Closed trade mismatch.')
                    require((atom(tc['entry_reference_price'],B),atom(tc['exit_reference_price'],B),atom(tc['gross_pnl']),atom(tc['fees']),atom(tc['execution_drag']),atom(tc['net_pnl']))==(er,ref,gross,ef+f,ed+d,pnl) and pnl==gross-ef-f-ed-d,'Trade cost mismatch.')
                    wins+=pnl>0; losses+=pnl<0; breakeven+=pnl==0; positive+=max(pnl,0); negative+=max(-pnl,0)
                    worst=pnl if worst is None else min(worst,pnl); hold_sum+=(t-et)//sim.MINUTE
                    cash+=proceeds; realized+=pnl; qty=cost=0; entry=None
                    add_hash(hashes['trades'],tr); add_hash(hashes['trade_costs'],tc)
                require(ev.status=='FILLED' and ev.reason is None and (atom(ev.fill_price,B),atom(ev.filled_quantity,B),atom(ev.notional),atom(ev.realized_pnl),atom(oc['fee']),atom(oc['execution_drag']))==(tick,requested,n,pnl,f,d),'Fill mismatch.')
            require((ev.signal_time,ev.execution_time,ev.order)==(signal,t,order) and atom(oc['reference_price'],B)==ref,'Execution timing/reference mismatch.')
            require((atom(ev.cash_after),atom(ev.quantity_after,B),atom(ev.cost_basis_after))==(cash,qty,cost),'Order post-state mismatch.')
            add_hash(hashes['orders'],ev); add_hash(hashes['order_costs'],oc)
        market_value=qty*mark; unreal=market_value-cost; equity=cash+market_value
        gross_unreal=qty*(mark-entry[2]) if entry else 0
        _,_,exit_fee,exit_drag=amounts(cfg,actions.SELL,mark,qty)
        liquidation=equity-exit_fee-exit_drag
        port=step.portfolio
        require(cash>=0 and qty>=0 and liquidation>=0 and cash+cost==initial+realized and equity==initial+realized+unreal==initial+gross_real+gross_unreal-fees-drag,'Portfolio accounting mismatch.')
        require((atom(port.cash),atom(port.quantity,B),atom(port.cost_basis),atom(port.realized_pnl),atom(port.unrealized_pnl),atom(port.market_value),atom(port.equity))==(cash,qty,cost,realized,unreal,market_value,equity),'Close state mismatch.')
        require(tuple(atom(sc[k]) for k in ('gross_realized_pnl','gross_unrealized_pnl','gross_total_pnl','fees_paid','execution_drag','estimated_exit_fee','estimated_exit_drag','liquidation_equity'))==(gross_real,gross_unreal,gross_real+gross_unreal,fees,drag,exit_fee,exit_drag,liquidation),'Close cost mismatch.')
        decision=audit_row['decision']; sizing=audit_row['sizing']; order=decision.order
        require(decision.holding_minutes==((c.close_time-entry[0])//sim.MINUTE if entry else 0),'Holding clock mismatch.')
        require(sc['requested_order']==order,'Requested order mismatch.')
        if sizing is not None:
            budget=min(cash,initial)*95//100
            tick,_,_,_=amounts(cfg,actions.BUY,mark,1)
            nqty=atom(sizing['quantity'],B); require(0<=nqty<=sim.MAX_INPUT*B,'Sizing quantity out of range.'); _,n,f,_=amounts(cfg,actions.BUY,mark,nqty)
            _,n1,f1,_=amounts(cfg,actions.BUY,mark,nqty+1)
            require(atom(sizing['budget'])==budget and atom(sizing['estimated_cost'])==n+f<=budget and (nqty==sim.MAX_INPUT*B or n1+f1>budget),'Sizing mismatch.')
            require((order.action is actions.BUY and atom(order.quantity,B)==nqty and nqty>0) or (nqty==0 and order.action is actions.HOLD and decision.reason=='SIZE_BELOW_ONE_ATOM'),'Sizing decision mismatch.')
        else: require(order.action is not actions.BUY,'Missing sizing.')
        counts['sizing_suppressions']+=decision.reason=='SIZE_BELOW_ONE_ATOM'
        counts['signal_cash_suppressions']+=decision.reason=='SIGNAL_CLOSE_INSUFFICIENT_CASH'
        disposition='HOLD'; expected=sim.Order(actions.HOLD)
        if order.action is not actions.HOLD:
            if pending is not None:
                disposition='PENDING_ORDER'; counts['pending_suppressions']+=1
            elif order.action is actions.BUY and sum(amounts(cfg,actions.BUY,mark,atom(order.quantity,B))[1:3])>cash:
                disposition='SIGNAL_CLOSE_COST_INSUFFICIENT_CASH'; counts['fee_suppressions']+=1
            else:
                disposition='QUEUED'; expected=order; pending=(i+1+cfg.extra_delay_bars,c.close_time,order)
        require(sc['disposition']==disposition and step.decision==expected,'Queue disposition mismatch.')
        exposure+=qty>0
        if liquidation>peak: peak=liquidation; peak_at=c.close_time.isoformat()
        if (peak-liquidation)*dd.denominator>dd.numerator*peak:
            dd=Fraction(peak-liquidation,peak); witness={'peak':money(peak),'trough':money(liquidation),'peak_time':peak_at,'trough_time':c.close_time.isoformat()}
        month=t.strftime('%Y-%m')
        if month not in months: months[month]={'start_liquidation_equity':money(last),'bars':0}
        row=months[month]; row['bars']+=1; row['end_liquidation_equity']=money(liquidation); last=liquidation
        for key,record in (('steps',step),('step_costs',sc),('decisions',audit_row)): add_hash(hashes[key],record)
    if pending is not None:
        require(oi<len(s.orders),'Missing expiry.')
        _,signal,order=pending; ev,oc=s.orders[oi],result.order_costs[oi]; oi+=1
        require((ev.signal_time,ev.execution_time,ev.order,ev.status,ev.reason,ev.fill_price)==(signal,None,order,'EXPIRED','NO_NEXT_CANDLE',None) and ev.filled_quantity==ev.notional==ev.realized_pnl==oc['fee']==oc['execution_drag']==0 and oc['reference_price'] is None and (atom(ev.cash_after),atom(ev.quantity_after,B),atom(ev.cost_basis_after))==(cash,qty,cost),'Expired order mismatch.')
        counts['expired_orders']+=1; add_hash(hashes['orders'],ev); add_hash(hashes['order_costs'],oc)
    require(oi==len(s.orders) and ti==len(s.closed_trades),'Unexpected trailing event or trade.')
    for row in months.values():
        start=atom(Decimal(row['start_liquidation_equity'])); end=atom(Decimal(row['end_liquidation_equity'])); row['return']=ratio(end-start,start)
    metrics={'initial_cash':money(initial),'final_marked_equity':money(equity),'final_liquidation_equity':money(liquidation),
        'marked_return':ratio(equity-initial,initial),'net_return':ratio(liquidation-initial,initial),'max_drawdown':str(dd),
        'closed_trades':ti,'wins':wins,'losses':losses,'breakeven_trades':breakeven,'win_rate':ratio(wins,ti),'profit_factor':ratio(positive,negative),
        'closed_trade_net_profit':money(realized),'expectancy_usdt':ratio(realized,ti*Q),'worst_trade_usdt':money(worst) if worst is not None else None,
        'mean_holding_minutes':ratio(hold_sum,ti),'exposure':ratio(exposure,len(s.steps)),'turnover':ratio(turnover,initial),**counts,
        'fees_paid':money(fees),'execution_drag':money(drag),'estimated_exit_fee':money(exit_fee),'estimated_exit_drag':money(exit_drag),
        'gross_total_pnl':money(gross_real+gross_unreal),'net_realized_pnl':money(realized),'net_unrealized_pnl':money(unreal),'final_quantity':str(sim.base(qty)),'months':months}
    require(p.canonical(metrics)==p.canonical(e.summarize(result,audit)),'Frozen summary differs from audited ledger.')
    evidence={'bars':len(s.steps),'order_events':oi,'closed_trades':ti,'bars_in_position':exposure,'turnover_notional':money(turnover),
              'winning_pnl':money(positive),'losing_pnl_absolute':money(negative),'holding_minutes_sum':hold_sum,
              'final_cash':money(cash),'final_cost_basis':money(cost),'final_market_value':money(market_value),
              'gross_realized_pnl':money(gross_real),'gross_unrealized_pnl':money(gross_unreal),'drawdown_witness':witness}
    return {'metrics':metrics,'evidence':evidence,'ledger_sha256':{k:h.hexdigest() for k,h in hashes.items()}}


def execute_cell(market,candidate_id,profile_id):
    needs=e.registry()[candidate_id].family in st.MODEL_FAMILIES
    result,audit=e.simulate_candidate(iter(market.candles),candidate_id,profile_id,
            observations=iter(market.observations) if needs else None)
    # Full result is scoped to one call; only compact primitives escape.
    return audit_run(market,candidate_id,profile_id,result,audit)
