"""Tests for handling failed retraining without automatic retry."""

from app.retrain.review_gate import ReviewGate, ReviewStatus


def test_failed_review_is_marked_and_not_retried(tmp_path, monkeypatch):
    """When process_review raises, the review is marked FAILED and not retried."""
    import app.honeypot as honeypot_mod
    import app.retrain.scheduler as sched_mod
    from app.retrain.scheduler import RetrainingConfig, RetrainingScheduler

    monkeypatch.setattr(honeypot_mod, "DB_PATH", tmp_path / "honeypot.db")
    monkeypatch.setattr(sched_mod, "SCHEDULER_DB", tmp_path / "scheduler.db")
    honeypot_mod.init_db()

    gate = ReviewGate()
    review = gate.create_review(
        drift_result_id=1,
        max_psi=0.5,
        psi_scores={"a": 0.5},
        sample_size=10,
        sample_data={"count": 10},
    )
    assert gate.approve(review.id, "tester") is True

    def failing_retrain(X_new, y_new, **kwargs):
        raise RuntimeError("retraining boom")

    monkeypatch.setattr("app.retrain.scheduler.run_full_retrain", failing_retrain)

    scheduler = RetrainingScheduler(RetrainingConfig())

    # First sweep: process_review raises, review should be marked FAILED.
    processed = scheduler.sweep_reviews()
    assert processed == [], "Failed retrain should not be reported as processed"

    entry = gate.get_review(review.id)
    assert entry.status == ReviewStatus.FAILED, f"Expected FAILED, got {entry.status.value}"
    assert entry.review_notes is not None and "retraining boom" in entry.review_notes

    # Second sweep: FAILED review must not be retried.
    processed2 = scheduler.sweep_reviews()
    assert processed2 == [], "FAILED review must not be retried on next sweep"

    entry2 = gate.get_review(review.id)
    assert entry2.status == ReviewStatus.FAILED, "Review should still be FAILED"
