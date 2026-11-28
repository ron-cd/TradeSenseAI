
"""Approved TradeSense AI label-v1 configuration."""


LABEL_VERSION = "label-v1"

LABEL_METHOD = "fixed_horizon_close_return"

CANDLE_INTERVAL_MINUTES = 1
HORIZON_MINUTES = 15
HORIZON_CANDLES = 15

UP_THRESHOLD = 0.003
DOWN_THRESHOLD = -0.003

RETURN_TOLERANCE = 1e-12

CLASS_NAMES = (
    "DOWN",
    "NEUTRAL",
    "UP",
)

CLASS_TO_ID = {
    "DOWN": 0,
    "NEUTRAL": 1,
    "UP": 2,
}

ID_TO_CLASS = {
    class_id: name
    for name, class_id in CLASS_TO_ID.items()
}

TRAIN_START = "2024-11-01T00:00:00+00:00"
TRAIN_END = "2026-04-01T00:00:00+00:00"

VALIDATION_START = "2026-04-01T00:00:00+00:00"
VALIDATION_END = "2026-07-01T00:00:00+00:00"

TEST_START = "2026-07-01T00:00:00+00:00"
TEST_END = "2026-11-01T00:00:00+00:00"

EXPECTED_TRAIN_CANDLES = 743_040
EXPECTED_TRAIN_LABELS = 743_025

# Regression reference from Phase 2.1.
EXPECTED_TRAIN_CLASS_COUNTS = {
    "DOWN": 53_541,
    "NEUTRAL": 636_119,
    "UP": 53_365,
}

LABEL_COLUMNS = [
    "open_time",
    "prediction_time",
    "target_time",
    "reference_close",
    "future_close",
    "future_return",
    "label",
    "label_id",
]


def get_label_definition():
    """Return the versioned target definition."""

    return {
        "label_version": LABEL_VERSION,
        "method": LABEL_METHOD,
        "candle_interval_minutes": CANDLE_INTERVAL_MINUTES,
        "horizon_minutes": HORIZON_MINUTES,
        "horizon_candles": HORIZON_CANDLES,
        "up_threshold": UP_THRESHOLD,
        "down_threshold": DOWN_THRESHOLD,
        "return_tolerance": RETURN_TOLERANCE,
        "class_to_id": CLASS_TO_ID.copy(),
        "return_unit": "decimal",
        "reference_price": "completed_candle_close",
        "future_price": "close_15_candles_later",
        "timezone": "UTC",
        "boundary_policy": (
            "exclude_targets_outside_partition"
        ),
        "incomplete_horizon_policy": "exclude",
        "trading_costs_included": False,
    }
