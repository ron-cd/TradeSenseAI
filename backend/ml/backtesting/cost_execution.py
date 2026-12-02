"""Phase 4.3 cost-aware chronological simulator; no market or model I/O.

All monetary operations use integer atoms. Rates are integer parts per million.
Existing simulator and strategy types are reused, not modified. Delay is measured
in whole additional bars; outstanding orders are not replaced by new signals.
"""
from dataclasses import dataclass
from decimal import Decimal
from ml.backtesting import simulator as sim
from ml.backtesting import strategy as st

PPM = 1_000_000
HOLD = sim.Order(sim.Action.HOLD)


@dataclass(frozen=True, slots=True)
class ExecutionConfig:
    buy_fee_ppm: int
    sell_fee_ppm: int
    half_spread_ppm: int
    slippage_ppm: int
    extra_delay_bars: int

    def __post_init__(self):
        for k in ('buy_fee_ppm', 'sell_fee_ppm', 'half_spread_ppm', 'slippage_ppm'):
            v = getattr(self, k)
            sim.require(type(v) is int and 0 <= v <= 100_000, f'Invalid {k}.')
        sim.require(type(self.extra_delay_bars) is int and 0 <= self.extra_delay_bars <= 60,
                    'Invalid execution delay.')


ZERO = ExecutionConfig(0, 0, 0, 0, 0)
BASE = ExecutionConfig(1000, 1000, 100, 150, 0)
STRESS = ExecutionConfig(1000, 1000, 250, 500, 0)


def ceildiv(a, b):
    return -(-a // b)


def amounts(config, action, reference, quantity):
    """Return price ticks, fill notional, quote fee and adverse execution drag.

    Reference and quantity are integer 1e-8 units. A zero sell price is
    unexecutable; the liquidation estimate conservatively values it at zero.
    """
    adjustment = config.half_spread_ppm + config.slippage_ppm
    if action is sim.Action.BUY:
        price = ceildiv(reference * (PPM + adjustment), PPM)
        rate = config.buy_fee_ppm
    else:
        price = reference * (PPM - adjustment) // PPM
        rate = config.sell_fee_ppm
    notional = price * quantity
    fee = ceildiv(notional * rate, PPM)
    drag = abs(price - reference) * quantity
    return price, notional, fee, drag


@dataclass(frozen=True, slots=True)
class CostResult:
    execution: ExecutionConfig
    simulation: sim.SimulationResult
    step_costs: tuple
    order_costs: tuple
    trade_costs: tuple

    @property
    def summary(self):
        last = self.step_costs[-1]
        return {**self.simulation.summary, **{k: last[k] for k in (
            'gross_realized_pnl', 'gross_unrealized_pnl', 'gross_total_pnl',
            'fees_paid', 'execution_drag', 'estimated_exit_fee', 'estimated_exit_drag',
            'liquidation_equity')}}


def simulate_cost(candles, decide, *, initial_cash, execution, signal_cash_check=False):
    """Process opens then closes lazily; a single pending order has priority.

    Every candle still reaches decide(), including while a delayed order is
    pending. New non-HOLD instructions during that period are suppressed and
    audited, not queued. No forced liquidation. Fee-inclusive basis and net
    proceeds are exposed through the original Portfolio/ClosedTrade types.
    """
    sim.require(type(execution) is ExecutionConfig and callable(decide) and
                type(signal_cash_check) is bool, 'Invalid execution inputs.')
    cash = starting = sim.units(initial_cash) * 10**sim.BASE_SCALE
    qty = cost = realized = fees = drag = gross_realized = 0
    entry = None
    pending = previous = None
    steps, events, trades, sc, ec, tc = [], [], [], [], [], []
    q, b = sim.quote, sim.base

    def event(signal, time, order, status, reason, ref=None, price=None,
              filled=0, notional=0, fee=0, impact=0, pnl=0):
        events.append(sim.OrderEvent(signal, time, order, status, reason,
            None if price is None else b(price), b(filled), q(notional), q(pnl),
            q(cash), b(qty), q(cost)))
        ec.append({'reference_price': None if ref is None else b(ref),
                   'fee': q(fee), 'execution_drag': q(impact)})

    for i, candle in enumerate(candles):
        sim.require(type(candle) is sim.Candle and (previous is None or
            candle.open_time == previous.close_time), 'Candles must be contiguous ordered minute bars.')
        if pending is not None and pending[0] == i:
            _, signal, order = pending
            ref = sim.units(candle.open)
            requested = sim.units(order.quantity) if order.action is sim.Action.BUY else qty
            price, notional, fee, impact = amounts(execution, order.action, ref, requested)
            reason = None
            if order.action is sim.Action.BUY:
                if qty: reason = 'POSITION_ALREADY_OPEN'
                elif notional + fee > cash: reason = 'INSUFFICIENT_CASH'
            elif not qty: reason = 'NO_OPEN_POSITION'
            elif price == 0: reason = 'PRICE_BELOW_TICK'
            if reason:
                event(signal, candle.open_time, order, 'REJECTED', reason, ref=ref)
            else:
                pnl = 0
                fees += fee; drag += impact
                if order.action is sim.Action.BUY:
                    qty, cost = requested, notional + fee
                    cash -= cost
                    entry = (candle.open_time, price, ref, fee, impact)
                else:
                    proceeds = notional - fee
                    pnl = proceeds - cost
                    gross = qty * (ref - entry[2])
                    gross_realized += gross
                    sim.require(pnl == gross - entry[3] - fee - entry[4] - impact,
                                'Closed trade cost reconciliation failed.')
                    trades.append(sim.ClosedTrade(entry[0], candle.open_time, b(qty),
                        b(entry[1]), b(price), q(cost), q(proceeds), q(pnl)))
                    tc.append({'entry_reference_price': b(entry[2]), 'exit_reference_price': b(ref),
                        'gross_pnl': q(gross), 'fees': q(entry[3]+fee),
                        'execution_drag': q(entry[4]+impact), 'net_pnl': q(pnl)})
                    cash += proceeds; realized += pnl; qty = cost = 0; entry = None
                event(signal, candle.open_time, order, 'FILLED', None, ref, price,
                      requested, notional, fee, impact, pnl)
            pending = None
        mark = sim.units(candle.close)
        market = qty * mark
        unrealized = market - cost
        equity = cash + market
        gross_unrealized = qty * (mark - entry[2]) if entry else 0
        _, _, exit_fee, exit_drag = amounts(execution, sim.Action.SELL, mark, qty)
        sim.require(cash >= 0 and qty >= 0 and (qty == 0) == (cost == 0) and
            cash + cost == starting + realized and
            equity == starting + realized + unrealized ==
            starting + gross_realized + gross_unrealized - fees - drag,
            'Cost-aware portfolio invariant failed.')
        state = sim.Portfolio(q(cash), b(qty), q(cost), q(realized), q(unrealized), q(market), q(equity))
        requested_order = decide(sim.DecisionContext(candle, state))
        sim.require(type(requested_order) is sim.Order, 'Expected Order.')
        order = requested_order
        disposition = 'HOLD' if order.action is sim.Action.HOLD else 'QUEUED'
        if order.action is not sim.Action.HOLD:
            if pending is not None:
                disposition, order = 'PENDING_ORDER', HOLD
            elif signal_cash_check and order.action is sim.Action.BUY:
                _, n, f, _ = amounts(execution, order.action, mark, sim.units(order.quantity))
                if n + f > cash:
                    disposition, order = 'SIGNAL_CLOSE_COST_INSUFFICIENT_CASH', HOLD
            if order.action is not sim.Action.HOLD:
                pending = (i + 1 + execution.extra_delay_bars, candle.close_time, order)
        steps.append(sim.Step(candle, state, order))
        sc.append({'requested_order': requested_order, 'disposition': disposition,
                   'gross_realized_pnl': q(gross_realized), 'gross_unrealized_pnl': q(gross_unrealized),
                   'gross_total_pnl': q(gross_realized+gross_unrealized), 'fees_paid': q(fees),
                   'execution_drag': q(drag), 'estimated_exit_fee': q(exit_fee),
                   'estimated_exit_drag': q(exit_drag), 'liquidation_equity': q(equity-exit_fee-exit_drag)})
        previous = candle
    sim.require(bool(steps), 'Cannot simulate empty candle stream.')
    if pending is not None:
        _, signal, order = pending
        event(signal, None, order, 'EXPIRED', 'NO_NEXT_CANDLE')
    return CostResult(execution, sim.SimulationResult(q(starting), tuple(steps), tuple(events), tuple(trades)),
                      tuple(sc), tuple(ec), tuple(tc))


def simulate_cost_strategy(candles, config, *, initial_cash, execution, observations=None):
    """Use the unchanged Phase 4.2 decision session; audit proposed vs queued orders."""
    session = st.StrategySession(config)
    needs = config.family in st.MODEL_FAMILIES
    sim.require((observations is not None) == needs, 'Incorrect probability stream.')
    stream = iter(observations) if needs else None
    audit = []
    def callback(ctx):
        obs = next(stream, None) if needs else None
        decision = session.decide(ctx, obs)
        audit.append(decision)
        return decision.order
    result = simulate_cost(candles, callback, initial_cash=initial_cash, execution=execution,
                           signal_cash_check=True)
    if needs:
        sentinel = object()
        sim.require(next(stream, sentinel) is sentinel, 'Extra probability observations.')
    return result, tuple(audit)
