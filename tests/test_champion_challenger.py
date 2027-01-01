"""Tests for champion/challenger validation and retraining integrity."""

import time

import numpy as np
import pytest

import app.retrain.champion_challenger as cc_mod


@pytest.fixture
def cc_env(tmp_path, monkeypatch):
    """Redirect champion/challenger artifacts to tmp paths."""
    monkeypatch.setattr(cc_mod, "VALIDATION_DB", tmp_path / "validation.db")
    monkeypatch.setattr(cc_mod, "VALIDATION_SET_PATH", tmp_path / "validation_set.npz")
    return tmp_path


def test_validation_rows_dropped_from_retraining(cc_env, tmp_path, monkeypatch):
    """No validation vector may appear in the retraining matrix."""
    from app.retrain.champion_challenger import run_full_retrain

    rng = np.random.RandomState(7)

    # Validation set: 3 distinct float32 vectors.
    X_val = rng.normal(size=(3, 25)).astype(np.float32)
    y_val = np.array([0, 1, 0])
    np.savez(cc_env / "validation_set.npz", X=X_val, y=y_val)

    # Public data: 10 rows, two of which exactly match validation rows.
    X_public = rng.normal(size=(10, 25)).astype(np.float32)
    X_public[0] = X_val[0]  # exact duplicate of validation row 0
    X_public[5] = X_val[2]  # exact duplicate of validation row 2
    y_public = np.array([0] * 10)

    # New honeypot data (all attack, label 1).
    X_new = rng.normal(size=(5, 25)).astype(np.float32)
    y_new = np.ones(5)

    captured = {}

    def fake_load(cicids_dir=None, unsw_dir=None, *args, **kwargs):
        return X_public, y_public

    def fake_train(X, y, **kwargs):
        captured["X"] = X
        captured["y"] = y
        from app.model.ensemble import StackingEnsemble

        ensemble = StackingEnsemble(k_folds=2)
        ensemble.version = type("V", (), {"version_id": "v-test"})()
        return ensemble

    monkeypatch.setattr(cc_mod, "load_combined_datasets", fake_load)
    monkeypatch.setattr("app.model.ensemble.train_initial_model", fake_train)

    # Stub out validation so we don't need a real champion.
    monkeypatch.setattr(cc_mod.ChampionChallenger, "validate", lambda self, challenger, **kwargs: _fake_result())

    (tmp_path / "cicids").mkdir()
    (tmp_path / "unsw").mkdir()
    run_full_retrain(X_new, y_new, cicids_dir=tmp_path / "cicids", unsw_dir=tmp_path / "unsw")

    X_train = captured["X"]
    # 10 public + 5 new = 15 rows, minus 2 validation duplicates = 13 rows.
    assert len(X_train) == 13, f"Expected 13 rows after dropping validation duplicates, got {len(X_train)}"

    # No training row may match any validation row (compare float32 byte hashes).
    val_hashes = {hash(row.tobytes()) for row in X_val}
    for row in X_train:
        assert hash(row.tobytes()) not in val_hashes, "A validation row leaked into the training matrix"


def test_run_full_retrain_fails_without_validation_set(cc_env, tmp_path, monkeypatch):
    """run_full_retrain must fail (raise) when the validation set is missing."""
    from app.retrain.champion_challenger import run_full_retrain

    # Ensure no validation set exists.
    assert not (cc_env / "validation_set.npz").exists()

    (tmp_path / "cicids").mkdir()
    (tmp_path / "unsw").mkdir()

    rng = np.random.RandomState(7)
    X_new = rng.normal(size=(5, 25)).astype(np.float32)
    y_new = np.ones(5)

    def fake_load(cicids_dir=None, unsw_dir=None, *args, **kwargs):
        return rng.normal(size=(10, 25)).astype(np.float32), np.zeros(10)

    monkeypatch.setattr(cc_mod, "load_combined_datasets", fake_load)

    with pytest.raises(FileNotFoundError):
        run_full_retrain(X_new, y_new, cicids_dir=tmp_path / "cicids", unsw_dir=tmp_path / "unsw")


def _fake_result():
    """Stand-in validation result."""
    from app.retrain.champion_challenger import ValidationResult

    return ValidationResult(
        timestamp=time.time(),
        challenger_version="v-test",
        champion_version="none",
        challenger_metrics={"f1": 0.9},
        champion_metrics={},
        promoted=True,
        reason="test",
    )
