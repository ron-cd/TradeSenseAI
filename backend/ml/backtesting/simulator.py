"""Synthetic-first chronological spot simulator (Phase 4.1).

Decision callbacks receive only immutable completed-candle and portfolio values.
A non-HOLD instruction is attempted once at the immediately following open.
No fees, spread, slippage, partial fills, pyramiding or forced liquidation.
This is an idealized accounting engine, not an exchange execution model.
No model, data-loader, network, or filesystem dependencies.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from enum import Enum
from typing import Callable, Iterable

MINUTE = timedelta(minutes=1)
BASE_SCALE = 8
QUOTE_SCALE = 16
MAX_INPUT = 10**12
ZERO = Decimal('0')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def units(value, scale=BASE_SCALE, *, allow_zero=False):
    """Convert a bounded exact Decimal to integer units without context rounding."""
    require(type(value) is Decimal and value.is_finite(), 'Expected finite Decimal.')
    require((0 <= value if allow_zero else 0 < value) and value <= MAX_INPUT,
            'Decimal outside supported range.')
    # Reject pathological exponents before as_integer_ratio allocates large ints.
    # Trailing zeroes within this bound are fine; no numerical rounding occurs.
    require(-32 <= value.as_tuple().exponent <= 32, 'Unsupported Decimal exponent.')
    numerator, denominator = value.as_integer_ratio()
    q, rem = divmod(numerator * 10**scale, denominator)
    require(rem == 0, f'More than {scale} significant fractional places.')
    return q


def decimal_units(value, scale):
    """Return exact Decimal, independent of caller's active decimal context."""
    sign = '-' if value < 0 else ''
    integer, fraction = divmod(abs(value), 10**scale)
    return Decimal(f'{sign}{integer}.{fraction:0{scale}d}')


def quote(value):
    return decimal_units(value, QUOTE_SCALE)


def base(value):
    return decimal_units(value, BASE_SCALE)


@dataclass(frozen=True, slots=True)
class Candle:
    open_time: datetime
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal

    def __post_init__(self):
        t = self.open_time
        require(type(t) is datetime and t.tzinfo is timezone.utc and
                t.second == t.microsecond == 0 and t.fold == 0,
                'Expected minute-aligned datetime with timezone.utc.')
        require(t <= datetime.max.replace(tzinfo=timezone.utc) - MINUTE,
                'Candle close time overflows datetime.')
        o, h, l, c = (units(x) for x in (self.open, self.high, self.low, self.close))
        require(l <= min(o, c) <= max(o, c) <= h, 'Invalid OHLC bounds.')

    @property
    def close_time(self):
        return self.open_time + MINUTE


class Action(str, Enum):
    HOLD = 'HOLD'
    BUY = 'BUY'
    SELL = 'SELL'


@dataclass(frozen=True, slots=True)
class Order:
    action: Action
    quantity: Decimal | None = None

    def __post_init__(self):
        require(type(self.action) is Action, 'Expected Action enum.')
        if self.action is Action.BUY:
            units(self.quantity)
        else:
            require(self.quantity is None, 'Only BUY accepts an explicit base quantity.')


@dataclass(frozen=True, slots=True)
class Portfolio:
    cash: Decimal
    quantity: Decimal
    cost_basis: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    market_value: Decimal
    equity: Decimal


@dataclass(frozen=True, slots=True)
class DecisionContext:
    candle: Candle
    portfolio: Portfolio

    @property
    def decision_time(self):
        return self.candle.close_time


@dataclass(frozen=True, slots=True)
class OrderEvent:
    signal_time: datetime
    execution_time: datetime | None
    order: Order
    status: str
    reason: str | None
    fill_price: Decimal | None
    filled_quantity: Decimal
    notional: Decimal
    realized_pnl: Decimal
    cash_after: Decimal
    quantity_after: Decimal
    cost_basis_after: Decimal


@dataclass(frozen=True, slots=True)
class Step:
    candle: Candle
    portfolio: Portfolio
    decision: Order


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    entry_time: datetime
    exit_time: datetime
    quantity: Decimal
    entry_price: Decimal
    exit_price: Decimal
    cost_basis: Decimal
    proceeds: Decimal
    realized_pnl: Decimal


@dataclass(frozen=True, slots=True)
class SimulationResult:
    initial_cash: Decimal
    steps: tuple[Step, ...]
    orders: tuple[OrderEvent, ...]
    closed_trades: tuple[ClosedTrade, ...]

    @property
    def final_portfolio(self):
        return self.steps[-1].portfolio

    @property
    def summary(self):
        p = self.final_portfolio
        # Derive all monetary differences in integer quote atoms.
        initial = _signed_atoms(self.initial_cash)
        equity = _signed_atoms(p.equity)
        return {
            'candles': len(self.steps),
            'initial_cash': self.initial_cash,
            'final_cash': p.cash,
            'final_quantity': p.quantity,
            'final_equity': p.equity,
            'realized_pnl': p.realized_pnl,
            'unrealized_pnl': p.unrealized_pnl,
            'total_pnl': quote(equity-initial),
            'filled_buys': sum(e.status == 'FILLED' and e.order.action is Action.BUY for e in self.orders),
            'filled_sells': sum(e.status == 'FILLED' and e.order.action is Action.SELL for e in self.orders),
            'rejected_orders': sum(e.status == 'REJECTED' for e in self.orders),
            'expired_orders': sum(e.status == 'EXPIRED' for e in self.orders),
            'closed_trades': len(self.closed_trades),
            'bars_in_position': sum(s.portfolio.quantity > ZERO for s in self.steps),
        }


def _signed_atoms(value):
    a, b = value.as_integer_ratio()
    q, rem = divmod(a * 10**QUOTE_SCALE, b)
    require(rem == 0, 'Nonintegral quote atoms.')
    return q


def simulate(candles: Iterable[Candle], decide: Callable[[DecisionContext], Order],
             *, initial_cash: Decimal) -> SimulationResult:
    """Process an iterable lazily. No future candle is requested before decide returns.

    Invalid chronology aborts the run; no result is published. Callbacks must be
    causal and free of external side effects; Python cannot sandbox caller code.
    Inputs support up to eight fractional places, including initial quote cash.
    Internal quote accounting uses integer 10^-16 atoms. Full exit only.
    """
    cash = starting = units(initial_cash) * 10**BASE_SCALE
    require(callable(decide), 'Expected decision callback.')
    quantity = cost = realized = 0
    entry_time = entry_price = None
    previous = None
    pending = None
    steps, events, trades = [], [], []

    def portfolio(mark):
        market = quantity * mark
        equity = cash + market
        unrealized = market - cost
        require(cash >= 0 and quantity >= 0 and cost >= 0 and
                (quantity == 0) == (cost == 0) and
                cash + cost == starting + realized and
                equity == starting + realized + unrealized,
                'Portfolio accounting invariant failed.')
        return Portfolio(quote(cash), base(quantity), quote(cost), quote(realized),
                         quote(unrealized), quote(market), quote(equity))

    for candle in candles:
        require(type(candle) is Candle, 'Expected Candle object.')
        require(previous is None or candle.open_time == previous.close_time,
                'Candles must be contiguous, ordered, unique one-minute bars.')
        # OPEN event: prior close instruction only. Never use current high/low/close.
        if pending is not None:
            signal_time, order = pending
            require(signal_time == candle.open_time, 'Unexpected execution time.')
            price = units(candle.open)
            fill_qty = notional = pnl = 0
            reason = None
            if order.action is Action.BUY:
                requested = units(order.quantity)
                if quantity:
                    reason = 'POSITION_ALREADY_OPEN'
                elif requested * price > cash:
                    reason = 'INSUFFICIENT_CASH'
                else:
                    fill_qty, notional = requested, requested * price
                    quantity, cost = requested, notional
                    cash -= notional
                    entry_time, entry_price = candle.open_time, price
            elif order.action is Action.SELL:
                if not quantity:
                    reason = 'NO_OPEN_POSITION'
                else:
                    fill_qty, notional = quantity, quantity * price
                    pnl = notional - cost
                    trades.append(ClosedTrade(entry_time, candle.open_time, base(quantity),
                        base(entry_price), base(price), quote(cost), quote(notional), quote(pnl)))
                    cash += notional
                    realized += pnl
                    quantity = cost = 0
                    entry_time = entry_price = None
            events.append(OrderEvent(signal_time, candle.open_time, order,
                'REJECTED' if reason else 'FILLED', reason,
                None if reason else base(price), base(fill_qty), quote(notional), quote(pnl),
                quote(cash), base(quantity), quote(cost)))
            pending = None
        # CLOSE event: current candle is now complete; mark equity and decide.
        state = portfolio(units(candle.close))
        order = decide(DecisionContext(candle, state))
        require(type(order) is Order, 'Decision callback must return an Order.')
        steps.append(Step(candle, state, order))
        if order.action is not Action.HOLD:
            pending = (candle.close_time, order)
        previous = candle

    require(bool(steps), 'Cannot simulate an empty candle stream.')
    if pending is not None:
        signal_time, order = pending
        events.append(OrderEvent(signal_time, None, order, 'EXPIRED', 'NO_NEXT_CANDLE',
            None, base(0), quote(0), quote(0), quote(cash), base(quantity), quote(cost)))
    return SimulationResult(quote(starting), tuple(steps), tuple(events), tuple(trades))
