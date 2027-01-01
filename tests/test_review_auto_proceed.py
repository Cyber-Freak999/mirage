"""Tests for the auto_proceed setting on timed-out reviews."""

import time

import app.retrain.review_gate as review_mod
from app.retrain.review_gate import ReviewGate, ReviewStatus


def test_timed_out_review_stays_pending_by_default(tmp_path, monkeypatch):
    """With auto_proceed=False (default), a timed-out review stays PENDING."""
    monkeypatch.setattr(review_mod, "REVIEW_DB", tmp_path / "review.db")

    gate = ReviewGate(timeout_hours=1)  # short timeout for testing
    review = gate.create_review(
        drift_result_id=1,
        max_psi=0.5,
        psi_scores={"a": 0.5},
        sample_size=10,
        sample_data={"count": 10},
    )

    # Manually backdate the review so it's past the timeout.
    conn = __import__("sqlite3").connect(str(tmp_path / "review.db"))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "UPDATE review_queue SET timestamp = ? WHERE id = ?",
        (time.time() - 2 * 3600, review.id),
    )
    conn.commit()
    conn.close()

    # _check_timeouts should NOT auto-proceed when auto_proceed is False.
    gate._check_timeouts()
    entry = gate.get_review(review.id)
    assert entry.status == ReviewStatus.PENDING, f"Expected PENDING, got {entry.status.value}"


def test_timed_out_review_auto_proceeds_when_enabled(tmp_path, monkeypatch):
    """With auto_proceed=True, a timed-out review becomes AUTO_PROCEEDED."""
    monkeypatch.setattr(review_mod, "REVIEW_DB", tmp_path / "review.db")

    gate = ReviewGate(timeout_hours=1, auto_proceed=True)
    review = gate.create_review(
        drift_result_id=1,
        max_psi=0.5,
        psi_scores={"a": 0.5},
        sample_size=10,
        sample_data={"count": 10},
    )

    # Manually backdate the review so it's past the timeout.
    conn = __import__("sqlite3").connect(str(tmp_path / "review.db"))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "UPDATE review_queue SET timestamp = ? WHERE id = ?",
        (time.time() - 2 * 3600, review.id),
    )
    conn.commit()
    conn.close()

    gate._check_timeouts()
    entry = gate.get_review(review.id)
    assert entry.status == ReviewStatus.AUTO_PROCEEDED, f"Expected AUTO_PROCEEDED, got {entry.status.value}"


def test_review_gate_accepts_auto_proceed_param():
    """ReviewGate accepts auto_proceed constructor parameter."""
    gate = ReviewGate(auto_proceed=True)
    assert gate.auto_proceed is True

    gate2 = ReviewGate()
    assert gate2.auto_proceed is False
