from datetime import datetime, timedelta, timezone

from trends import cluster_trend

NOW = datetime(2026, 1, 10, 12, 0, tzinfo=timezone.utc)


def ago(hours):
    return (NOW - timedelta(hours=hours)).isoformat()


def test_rising():
    stamps = [ago(1)] * 6 + [ago(30)] * 2
    assert cluster_trend(stamps, NOW) == {"recent": 6, "previous": 2, "growth": 2.0, "label": "rising"}


def test_new_falling_steady_quiet():
    assert cluster_trend([ago(2)], NOW)["label"] == "new"
    assert cluster_trend([ago(2)] + [ago(30)] * 4, NOW)["label"] == "falling"
    assert cluster_trend([ago(2)] * 3 + [ago(30)] * 3, NOW)["label"] == "steady"
    assert cluster_trend([ago(24 * 10)], NOW)["label"] == "quiet"


def test_small_counts_are_not_a_spike():
    assert cluster_trend([ago(1), ago(2), ago(30)], NOW)["label"] == "steady"


def test_window_size_and_naive_timestamps():
    naive = (NOW - timedelta(hours=50)).replace(tzinfo=None).isoformat()
    assert cluster_trend([naive], NOW, window_hours=72)["recent"] == 1
    assert cluster_trend(["not a date", ago(1)], NOW)["recent"] == 1


def test_old_cluster_with_a_quiet_day_is_not_new():
    stamps = [ago(24 * 10)] * 20 + [ago(2)] * 2
    assert cluster_trend(stamps, NOW)["label"] == "steady"
    stamps = [ago(24 * 10)] * 20 + [ago(2)] * 5
    assert cluster_trend(stamps, NOW)["label"] == "rising"


def test_daily_counts():
    from trends import daily_counts
    counts = daily_counts([ago(1), ago(2), ago(30), ago(24 * 13 + 1), ago(24 * 20), ago(-5), "junk"], NOW)
    assert len(counts) == 14
    assert counts[-1] == 2 and counts[-2] == 1 and counts[0] == 1 and sum(counts) == 4
