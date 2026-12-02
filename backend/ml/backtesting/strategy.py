"""Phase 4.2: position-aware candidate rules, separate from execution.

Only completed-candle decisions. No data loader, model fitting, trading API,
implicit sizing, or selected production thresholds. Use a fresh rule per run.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from enum import Enum
from fractions import Fraction
import math

from ml.backtesting import simulator as sim

ATOL = 1e-12
CLASS_NAMES = ('DOWN', 'NEUTRAL', 'UP')
OUTPUT_COLUMNS = ('p_down', 'p_neutral', 'p_up', 'p_movement',
                  'p_up_given_movement', 'predicted_class_id', 'predicted_class', 'confidence')
HOLD = sim.Order(sim.Action.HOLD)
SELL = sim.Order(sim.Action.SELL)
require = sim.require


def utc_minute(value):
    require(type(value) is datetime and value.tzinfo is timezone.utc and
            value.second == value.microsecond == value.fold == 0,
            'Expected minute-aligned timezone.utc timestamp.')


def probability(value):
    require(type(value) is float and math.isfinite(value) and 0 <= value <= 1,
            'Expected finite Python float probability in [0, 1].')


@dataclass(frozen=True, slots=True)
class ProbabilityObservation:
    prediction_time: datetime
    p_down: float
    p_neutral: float
    p_up: float

    def __post_init__(self):
        utc_minute(self.prediction_time)
        for value in self.probabilities:
            probability(value)
        require(abs(sum(self.probabilities) - 1) <= ATOL, 'Probability row does not sum to one.')

    @property
    def probabilities(self):
        return (self.p_down, self.p_neutral, self.p_up)

    @property
    def p_movement(self):
        return self.p_down + self.p_up

    @property
    def p_up_given_movement(self):
        return self.p_up / self.p_movement if self.p_movement else .5

    @property
    def predicted_class_id(self):
        return max((1, 0, 2), key=lambda i: self.probabilities[i])

    @property
    def predicted_class(self):
        return CLASS_NAMES[self.predicted_class_id]

    @property
    def confidence(self):
        return max(self.probabilities)

    @classmethod
    def from_inference(cls, prediction_time, record):
        """Consume the JSON-compatible result of approved predict_one().

        The caller supplies the completed-candle prediction timestamp. Neither
        a timestamp nor a probability schema proves feature causality.
        """
        require(type(record) is dict and set(record) == set(OUTPUT_COLUMNS),
                'Unexpected inference output schema.')
        obj = cls(prediction_time, *(record[k] for k in OUTPUT_COLUMNS[:3]))
        for k in ('p_movement', 'p_up_given_movement', 'confidence'):
            v = record[k]
            require(type(v) is float and math.isfinite(v) and 0 <= v <= 1 + ATOL and
                    abs(v - getattr(obj, k)) <= ATOL, f'Inconsistent {k}.')
        require(type(record['predicted_class_id']) is int and
                record['predicted_class_id'] == obj.predicted_class_id and
                type(record['predicted_class']) is str and
                record['predicted_class'] == obj.predicted_class,
                'Inconsistent predicted class or tie break.')
        return obj


class Family(str, Enum):
    CASH = 'cash_only'
    BUY_HOLD = 'buy_and_hold'
    CLASS = 'class_based'
    UP = 'up_probability'
    MOVEMENT = 'movement_direction'


MODEL_FAMILIES = (Family.CLASS, Family.UP, Family.MOVEMENT)


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    family: Family
    buy_quantity: Decimal | None = None
    max_holding_minutes: int | None = None
    entry_up: float | None = None
    exit_down: float | None = None
    movement_min: float | None = None
    direction_entry: float | None = None
    direction_exit: float | None = None

    def __post_init__(self):
        require(type(self.family) is Family, 'Expected strategy family enum.')
        if self.family is Family.CASH:
            require(self.buy_quantity is None, 'Cash strategy has no buy quantity.')
        else:
            sim.units(self.buy_quantity)
        if self.family in MODEL_FAMILIES:
            require(type(self.max_holding_minutes) is int and 1 <= self.max_holding_minutes <= 10080,
                    'Expected holding duration of 1 to 10080 minutes.')
        else:
            require(self.max_holding_minutes is None, 'Passive baseline has no timed exit.')
        fields = ('entry_up', 'exit_down', 'movement_min', 'direction_entry', 'direction_exit')
        active = {Family.UP: ('entry_up', 'exit_down'),
                  Family.MOVEMENT: ('movement_min', 'direction_entry', 'direction_exit')}.get(self.family, ())
        for k in fields:
            v = getattr(self, k)
            if k in active:
                probability(v)
                require(v > (.5 if k.startswith('direction_') else 0), f'Invalid threshold {k}.')
            else:
                require(v is None, f'Unused threshold {k}.')


@dataclass(frozen=True, slots=True)
class Decision:
    order: sim.Order
    reason: str
    holding_minutes: int


class StrategySession:
    """State from completed bars and observed fills, never from submitted orders."""
    def __init__(self, config):
        require(type(config) is StrategyConfig, 'Expected StrategyConfig.')
        self.config = config
        self._last = None
        self._entry = None

    def decide(self, context, observation=None):
        require(type(context) is sim.DecisionContext, 'Expected DecisionContext.')
        t = context.decision_time
        require(self._last is None or t == self._last + sim.MINUTE, 'Noncontiguous strategy decision time.')
        cfg = self.config
        if cfg.family in MODEL_FAMILIES:
            require(type(observation) is ProbabilityObservation and observation.prediction_time == t,
                    'Missing or misaligned probability observation.')
        else:
            require(observation is None, 'Passive strategy must not consume probabilities.')
        first = self._last is None
        long = context.portfolio.quantity > 0
        require(not first or not long, 'Session must start flat.')
        # A flat->long transition means the queued BUY filled at this bar's open.
        entry = (self._entry or context.candle.open_time) if long else None
        age = (t - entry) // sim.MINUTE if long else 0
        self._last, self._entry = t, entry

        def result(order, reason):
            return Decision(order, reason, age)

        def buy():
            # Only signal-close affordability is known; the simulator checks the next open.
            if Fraction(cfg.buy_quantity) * Fraction(context.candle.close) > Fraction(context.portfolio.cash):
                return result(HOLD, 'SIGNAL_CLOSE_INSUFFICIENT_CASH')
            return result(sim.Order(sim.Action.BUY, cfg.buy_quantity), 'ENTRY_SIGNAL')

        if cfg.family is Family.CASH:
            return result(HOLD, 'CASH_ONLY')
        if cfg.family is Family.BUY_HOLD:
            return buy() if first else result(HOLD, 'PASSIVE_HOLD')
        if long and age >= cfg.max_holding_minutes:
            return result(SELL, 'MAX_HOLDING_DURATION')
        p = observation
        if cfg.family is Family.CLASS:
            enter, exit_ = p.predicted_class_id == 2, p.predicted_class_id == 0
        elif cfg.family is Family.UP:
            enter, exit_ = p.p_up >= cfg.entry_up, p.p_down >= cfg.exit_down
        else:
            active = p.p_movement >= cfg.movement_min
            enter = active and p.p_up_given_movement >= cfg.direction_entry
            # Compare conditional DOWN directly to avoid cancellation at boundaries.
            exit_ = active and p.p_down / p.p_movement >= cfg.direction_exit
        if long:
            return result(SELL, 'EXIT_SIGNAL') if exit_ else result(HOLD, 'POSITION_HOLD')
        return buy() if enter else result(HOLD, 'NO_ENTRY_SIGNAL')


def simulate_strategy(candles, config, *, initial_cash, observations=None):
    """Consume one observation only inside each completed-candle callback.

    Reject missing, stale, future, duplicate and extra observations. Extra rows
    are checked after simulation, not before the last decision. This is an
    application-level causal interface, not a sandbox for caller-owned iterators.
    """
    session = StrategySession(config)
    needs = config.family in MODEL_FAMILIES
    require((observations is not None) == needs, 'Incorrect probability stream for strategy.')
    stream = iter(observations) if needs else None
    audit = []

    def callback(ctx):
        if needs:
            try:
                obs = next(stream)
            except StopIteration as exc:
                raise ValueError('Probability stream ended before candle stream.') from exc
        else:
            obs = None
        decision = session.decide(ctx, obs)
        audit.append(decision)
        return decision.order

    result = sim.simulate(candles, callback, initial_cash=initial_cash)
    if needs:
        sentinel = object()
        require(next(stream, sentinel) is sentinel, 'Extra probability observations.')
    return result, tuple(audit)
