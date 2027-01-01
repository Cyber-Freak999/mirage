"""Tests for the retraining scheduler drift-check accumulation and persistence."""

import sqlite3
import time

import numpy as np
import pytest

import app.honeypot as honeypot_mod
import app.retrain.scheduler as sched_mod
from app.retrain.scheduler import RetrainingConfig, RetrainingScheduler


@pytest.fixture
def sched_env(tmp_path, monkeypatch):
    """Redirect scheduler + honeypot artifacts to tmp paths."""
    monkeypatch.setattr(honeypot_mod, "DB_PATH", tmp_path / "honeypot.db")
    monkeypatch.setattr(sched_mod, "SCHEDULER_DB", tmp_path / "scheduler.db")
    honeypot_mod.init_db()
    return tmp_path


def _seed_captures(db_path, n: int, base_ts: float, attack_type="sqli"):
    """Insert n capture rows into the honeypot DB."""
    conn = sqlite3.connect(str(db_path))
    rows = [
        (
            base_ts + i,
            "10.0.0.9",
            "POST",
            "/login",
            "",
            "evil-bot/1.0",
            "username=" + "x" * 500,
            attack_type,
            '{"user-agent": "evil-bot/1.0"}',
            "application/x-www-form-urlencoded",
        )
        for i in range(n)
    ]
    conn.executemany(
        "INSERT INTO requests (timestamp, source_ip, method, path, query_string,"
        " user_agent, raw_request, attack_type, headers_json, content_type)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    conn.commit()
    conn.close()


def test_accumulates_across_ticks_until_min_samples(sched_env, monkeypatch):
    """200 rows arriving over several ticks trigger drift only at the threshold."""
    # Drift monitor with a reference far from the capture distribution.
    from app.schema.features import FEATURE_NAMES

    rng = np.random.RandomState(42)
    X_ref = rng.normal(size=(300, 25)).astype(float)

    config = RetrainingConfig(
        min_samples=200,
        max_hours=24,
        k_folds=2,
        cicids_dir=sched_env / "cicids",
        unsw_dir=sched_env / "unsw",
    )
    (sched_env / "cicids").mkdir()
    (sched_env / "unsw").mkdir()

    base_ts = 1_700_000_000.0

    scheduler = RetrainingScheduler(config)
    scheduler.drift_monitor.set_reference(X_ref, FEATURE_NAMES, dict.fromkeys(FEATURE_NAMES, 0.04))
    # last_check_time is real time (recent, so 24h cap doesn't fire early);
    # last_processed_row is before capture timestamps so rows are fetched.
    scheduler._last_check_time = time.time()
    scheduler._last_processed_row = base_ts - 1000

    # Monkeypatch run_full_retrain to avoid heavy training.
    monkeypatch.setattr("app.retrain.scheduler.run_full_retrain", lambda *a, **k: (None, None))

    # Tick 1: 50 rows -> no check yet.
    _seed_captures(honeypot_mod.DB_PATH, 50, base_ts)
    result = scheduler.check_drift_and_queue()
    assert result is None, "50 rows < 200: no drift check yet"
    assert scheduler._samples_since_check == 50

    # Tick 2: another 50 rows -> still no check.
    _seed_captures(honeypot_mod.DB_PATH, 50, base_ts + 1000)
    result = scheduler.check_drift_and_queue()
    assert result is None, "100 rows < 200: no drift check yet"
    assert scheduler._samples_since_check == 100

    # Tick 3: another 50 rows -> still no check.
    _seed_captures(honeypot_mod.DB_PATH, 50, base_ts + 2000)
    result = scheduler.check_drift_and_queue()
    assert result is None, "150 rows < 200: no drift check yet"
    assert scheduler._samples_since_check == 150

    # Tick 4: 60 rows -> total 210 >= 200, drift check runs.
    _seed_captures(honeypot_mod.DB_PATH, 60, base_ts + 3000)
    result = scheduler.check_drift_and_queue()
    assert result is not None, "210 rows >= 200: drift check should run"
    assert result.sample_size == 210
    assert scheduler._samples_since_check == 0, "Counter reset after check"


def test_24_hour_cap_triggers_with_floor(sched_env, monkeypatch):
    """At the 24-hour cap, a batch down to the floor (50) triggers a check."""
    from app.schema.features import FEATURE_NAMES

    rng = np.random.RandomState(42)
    X_ref = rng.normal(size=(300, 25)).astype(float)

    base_ts = 1_700_000_000.0

    config = RetrainingConfig(
        min_samples=200,
        max_hours=24,
        k_folds=2,
        cicids_dir=sched_env / "cicids",
        unsw_dir=sched_env / "unsw",
    )
    (sched_env / "cicids").mkdir()
    (sched_env / "unsw").mkdir()

    scheduler = RetrainingScheduler(config)
    scheduler.drift_monitor.set_reference(X_ref, FEATURE_NAMES, dict.fromkeys(FEATURE_NAMES, 0.04))
    scheduler._last_check_time = time.time()
    scheduler._last_processed_row = base_ts - 1000

    monkeypatch.setattr("app.retrain.scheduler.run_full_retrain", lambda *a, **k: (None, None))

    # Simulate the last check being 25 hours ago.
    scheduler._last_check_time = base_ts - 25 * 3600

    # Only 30 rows (< floor of 50) -> keep accumulating, no check.
    _seed_captures(honeypot_mod.DB_PATH, 30, base_ts)
    result = scheduler.check_drift_and_queue()
    assert result is None, "30 rows < floor 50: keep accumulating despite 24h cap"
    assert scheduler._samples_since_check == 30

    # Add 30 more -> total 60 >= floor 50 -> check runs at 24h cap.
    _seed_captures(honeypot_mod.DB_PATH, 30, base_ts + 1000)
    result = scheduler.check_drift_and_queue()
    assert result is not None, "60 rows >= floor 50: check runs at 24h cap"
    assert result.sample_size == 60


def test_state_persists_across_restart(sched_env, monkeypatch):
    """Accumulated state survives scheduler restart."""
    from app.schema.features import FEATURE_NAMES

    rng = np.random.RandomState(42)
    X_ref = rng.normal(size=(300, 25)).astype(float)

    base_ts = 1_700_000_000.0

    config = RetrainingConfig(
        min_samples=200,
        max_hours=24,
        k_folds=2,
        cicids_dir=sched_env / "cicids",
        unsw_dir=sched_env / "unsw",
    )
    (sched_env / "cicids").mkdir()
    (sched_env / "unsw").mkdir()

    scheduler = RetrainingScheduler(config)
    scheduler.drift_monitor.set_reference(X_ref, FEATURE_NAMES, dict.fromkeys(FEATURE_NAMES, 0.04))
    scheduler._last_check_time = time.time()
    scheduler._last_processed_row = base_ts - 1000

    monkeypatch.setattr("app.retrain.scheduler.run_full_retrain", lambda *a, **k: (None, None))

    # Accumulate 120 rows, then "restart" (new scheduler instance on same DB).
    _seed_captures(honeypot_mod.DB_PATH, 120, base_ts)
    scheduler.check_drift_and_queue()
    assert scheduler._samples_since_check == 120
    scheduler._persist_state()

    # New scheduler instance loads persisted state.
    scheduler2 = RetrainingScheduler(config)
    assert scheduler2._samples_since_check == 120
    assert scheduler2._last_processed_row == scheduler._last_processed_row

    # Add 90 more -> total 210 >= 200 -> check runs.
    _seed_captures(honeypot_mod.DB_PATH, 90, base_ts + 2000)
    result = scheduler2.check_drift_and_queue()
    assert result is not None
    assert result.sample_size == 210
