"""Label-free aligned market stream, with no trading decisions or model fitting."""
import csv
import hashlib
import io
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from ml.backtesting import simulator as sim, strategy as st

UTC = timezone.utc
START = datetime(2026, 4, 1, tzinfo=UTC)
END = datetime(2026, 7, 1, tzinfo=UTC)
LAST_OPEN = END - timedelta(minutes=16)
ROWS = 131025
OHLC = ('open', 'high', 'low', 'close')
CANDLE_COLUMNS = ('open_time', *OHLC)
COLUMNS = (*CANDLE_COLUMNS, 'prediction_time', 'p_down', 'p_neutral', 'p_up', 'predicted_class_id')
require = sim.require


@dataclass(frozen=True, slots=True)
class AlignedMarket:
    candles: tuple[sim.Candle, ...]
    observations: tuple[st.ProbabilityObservation, ...]

    def __post_init__(self):
        require(type(self.candles) is tuple and type(self.observations) is tuple and
                len(self.candles) == len(self.observations) > 0, 'Nonempty paired tuples required.')
        previous = None
        for c, p in zip(self.candles, self.observations, strict=True):
            require(type(c) is sim.Candle and type(p) is st.ProbabilityObservation and
                    p.prediction_time == c.close_time, 'Candle and probability timestamp mismatch.')
            require(previous is None or c.open_time == previous + sim.MINUTE, 'Noncontiguous candles.')
            previous = c.open_time


def utc_datetime(value):
    # pandas Timestamp is accepted only via this adapter, not via the simulator.
    require(isinstance(value, datetime) and value.utcoffset() == timedelta(0) and
            value.second == value.microsecond == getattr(value, 'nanosecond', 0) == 0,
            'Expected UTC minute timestamp.')
    return datetime(value.year, value.month, value.day, value.hour, value.minute, tzinfo=UTC)


def price(value):
    # Shortest round-trip representation of the stored float, not Decimal(float).
    # No price rounding: reject if the simulator's eight-place grid cannot hold it.
    require(type(value) is float, 'Expected Python float price.')
    result = Decimal(str(value))
    sim.units(result)
    require(float(result) == value, 'Price conversion changed stored value.')
    return result


def align_frames(candles, X, timestamps, output, columns):
    """Strict position AND timestamp alignment; never accepts labels or targets."""
    import numpy as np
    import pandas as pd
    require(tuple(candles.columns) == CANDLE_COLUMNS, 'Unexpected candle schema.')
    require(tuple(timestamps.columns) == ('open_time', 'prediction_time'), 'Unexpected timing schema.')
    require(tuple(X.columns) == tuple(columns) and len(columns) == len(set(columns)) == 28,
            'Unexpected ordered feature schema.')
    require(all(d == np.dtype('float64') for d in X.dtypes) and np.isfinite(X.to_numpy()).all(),
            'Invalid float64 feature matrix.')
    require(tuple(output.columns) == st.OUTPUT_COLUMNS, 'Unexpected inference output schema.')
    require(all(output[k].dtype == np.dtype('float64') for k in
                ('p_down','p_neutral','p_up','p_movement','p_up_given_movement','confidence')) and
            output.predicted_class_id.dtype == np.dtype('int8'), 'Unexpected inference output dtype.')
    require(all(candles[k].dtype == np.dtype('float64') for k in OHLC), 'Invalid OHLC dtype.')
    require(len(X) > 0 and X.index.is_unique and all(f.index.equals(X.index) for f in
            (candles, timestamps, output)), 'Row index mismatch.')
    for col in (candles.open_time, timestamps.open_time, timestamps.prediction_time):
        require(isinstance(col.dtype, pd.DatetimeTZDtype) and str(col.dt.tz) == 'UTC' and
                not col.isna().any(), 'Invalid UTC timestamp column.')
    require(candles.open_time.equals(timestamps.open_time) and
            timestamps.prediction_time.eq(timestamps.open_time + pd.Timedelta(minutes=1)).all(),
            'Timestamp alignment mismatch.')
    bars, obs = [], []
    for (t,*prices), pt, values in zip(candles.itertuples(index=False,name=None),
            timestamps.prediction_time, output.itertuples(index=False,name=None), strict=True):
        bar = sim.Candle(utc_datetime(t), *(price(float(x)) for x in prices))
        rec = dict(zip(st.OUTPUT_COLUMNS, values, strict=True))
        # Pandas scalars are normalized explicitly only after dtype validation.
        for k in ('p_down','p_neutral','p_up','p_movement','p_up_given_movement','confidence'):
            rec[k] = float(rec[k])
        rec['predicted_class_id'] = int(rec['predicted_class_id'])
        bars.append(bar)
        obs.append(st.ProbabilityObservation.from_inference(utc_datetime(pt), rec))
    return AlignedMarket(tuple(bars), tuple(obs))


def encode(market):
    stream = io.StringIO(newline='')
    writer = csv.writer(stream, lineterminator='\n')
    writer.writerow(COLUMNS)
    for c, p in zip(market.candles, market.observations, strict=True):
        writer.writerow((c.open_time.isoformat(), *(format(getattr(c,k),'f') for k in OHLC),
                         p.prediction_time.isoformat(), *(repr(v) for v in p.probabilities),
                         p.predicted_class_id))
    return stream.getvalue().encode('ascii')


def decode(data):
    """Parse strict canonical CSV; only candles and immutable observations emerge."""
    reader = csv.reader(io.StringIO(data.decode('ascii'), newline=''), strict=True)
    require(next(reader, None) == list(COLUMNS), 'Unexpected aligned CSV schema.')
    bars, obs = [], []
    for row in reader:
        require(len(row) == len(COLUMNS), 'Unexpected aligned row width.')
        t = datetime.fromisoformat(row[0]); pt = datetime.fromisoformat(row[5])
        c = sim.Candle(t, *(Decimal(v) for v in row[1:5]))
        p = st.ProbabilityObservation(pt, *(float(v) for v in row[6:9]))
        require(row[9] == str(p.predicted_class_id), 'Predicted class mismatch.')
        bars.append(c); obs.append(p)
    market = AlignedMarket(tuple(bars), tuple(obs))
    require(encode(market) == data, 'Noncanonical aligned stream bytes.')
    return market


def sections(market):
    groups = {}
    for c,p in zip(market.candles, market.observations, strict=True):
        for k in ('overall', c.open_time.strftime('%Y-%m')):
            if k not in groups: groups[k] = [0,hashlib.sha256(),hashlib.sha256()]
            state = groups[k]
            state[0] += 1
            state[1].update(struct.pack('<3d', *p.probabilities))
            state[2].update(struct.pack('b', p.predicted_class_id))
    return {k:{'observations':v[0], 'probabilities_sha256':v[1].hexdigest(),
               'predictions_sha256':v[2].hexdigest()} for k,v in groups.items()}


def boundaries(market):
    first,last = market.candles[0],market.candles[-1]
    return {'rows':len(market.candles),'first_open':first.open_time.isoformat(),
            'first_decision':first.close_time.isoformat(), 'first_possible_fill':
                market.candles[1].open_time.isoformat() if len(market.candles)>1 else None,
            'last_open':last.open_time.isoformat(), 'last_possible_fill':
                last.open_time.isoformat() if len(market.candles)>1 else None,
            'last_decision':last.close_time.isoformat(), 'last_mark':last.close_time.isoformat()}


def validate_development(market, expected):
    require(len(market.candles)==ROWS and market.candles[0].open_time==START and
            market.candles[-1].open_time==LAST_OPEN, 'Approved development stream boundary changed.')
    actual=sections(market)
    require(actual==expected, 'Approved prediction fingerprints changed.')
    return boundaries(market)
