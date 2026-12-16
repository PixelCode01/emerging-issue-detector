"""Spot clusters that are growing.

A cluster's tickets are counted in the most recent window (24 hours by default)
and in the window before it. The ratio between the two says whether an issue is
new, rising, steady or falling, which is what makes it "emerging" rather than
just big.
"""
from datetime import datetime, timedelta, timezone

MIN_RECENT_FOR_RISING = 3   # don't call 1 -> 2 tickets a spike
RISING_FACTOR = 2.0


def parse_timestamp(value):
    if isinstance(value, datetime):
        dt = value
    else:
        try:
            dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def cluster_trend(timestamps, now=None, window_hours=24):
    now = now or datetime.now(timezone.utc)
    window = timedelta(hours=window_hours)
    recent = previous = older = 0
    for value in timestamps:
        ts = parse_timestamp(value)
        if ts is None:
            continue
        if now - window < ts <= now:
            recent += 1
        elif now - 2 * window < ts <= now - window:
            previous += 1
        elif ts <= now - 2 * window:
            older += 1

    if recent == 0 and previous == 0:
        label = "quiet"
    elif previous == 0 and older == 0:
        # Nothing before the last window at all. A long-running cluster
        # with a quiet day in between is not new.
        label = "new"
    elif previous == 0:
        label = "rising" if recent >= MIN_RECENT_FOR_RISING else "steady"
    elif recent >= MIN_RECENT_FOR_RISING and recent >= RISING_FACTOR * previous:
        label = "rising"
    elif recent * RISING_FACTOR <= previous:
        label = "falling"
    else:
        label = "steady"

    growth = round((recent - previous) / previous, 2) if previous else None
    return {"recent": recent, "previous": previous, "growth": growth, "label": label}


def daily_counts(timestamps, now=None, days=14):
    """Tickets per 24-hour step over the last `days` days, oldest first."""
    now = now or datetime.now(timezone.utc)
    counts = [0] * days
    for value in timestamps:
        ts = parse_timestamp(value)
        if ts is None or ts > now:
            continue
        age = int((now - ts) / timedelta(days=1))
        if age < days:
            counts[days - 1 - age] += 1
    return counts
