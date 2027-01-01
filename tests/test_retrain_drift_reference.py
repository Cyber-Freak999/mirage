"""Tests that run_full_retrain sets the drift reference after promotion."""

import json
import time
from pathlib import Path

import numpy as np
import pytest

import app.retrain.champion_challenger as cc_mod
import app.retrain.drift as drift_mod
import app.retrain.scheduler as sched_mod
from app.model.ensemble import train_initial_model


@pytest.fixture
def ref_env(tmp_path, monkeypatch):
    """Redirect drift reference + champion/challenger artifacts to tmp."""
    reference = tmp_path / "reference"
    reference.mkdir()
    monkeypatch.setattr(drift_mod, "REFERENCE_DIR", reference)
    monkeypatch.setattr(drift_mod, "DRIFT_DB", tmp_path / "drift.db")
    monkeypatch.setattr(cc_mod, "VALIDATION_DB", tmp_path / "validation.db")
    monkeypatch.setattr(cc_mod, "VALIDATION_SET_PATH", tmp_path / "validation_set.npz")
    import app.model.ensemble as ensemble_mod

    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(ensemble_mod, "MODEL_DIR", models)
    return tmp_path


def _make_validation_set(path: Path):
    rng = np.random.RandomState(42)
    X_val = rng.normal(size=(60, 25)).astype(np.float32)
    y_val = np.array([0, 1] * 30)
    np.savez(path, X=X_val, y=y_val)


def _make_champion(tmp_path, version_id="v-old"):
    """Train and save a champion model."""

    rng = np.random.RandomState(42)
    X = rng.normal(size=(40, 25)).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20)
    ensemble = train_initial_model(X, y, k_folds=2, random_state=42)
    ensemble.version.version_id = version_id
    from app.model.ensemble import save_model

    save_model(ensemble)


def test_run_full_retrain_sets_drift_reference_after_promotion(ref_env, tmp_path, monkeypatch):
    """After promotion, run_full_retrain sets the drift reference from the new training matrix."""
    from app.retrain.champion_challenger import run_full_retrain

    _make_validation_set(ref_env / "validation_set.npz")
    _make_champion(tmp_path, "v-old")

    rng = np.random.RandomState(7)

    # Public data.
    X_public = rng.normal(size=(10, 25)).astype(np.float32)
    y_public = np.zeros(10)
    # New honeypot data.
    X_new = rng.normal(size=(5, 25)).astype(np.float32)
    y_new = np.ones(5)

    def fake_load(cicids_dir=None, unsw_dir=None, *args, **kwargs):
        return X_public, y_public

    monkeypatch.setattr(cc_mod, "load_combined_datasets", fake_load)
    (tmp_path / "cicids").mkdir()
    (tmp_path / "unsw").mkdir()

    # Stub validation to always promote.
    monkeypatch.setattr(
        cc_mod.ChampionChallenger, "validate", lambda self, challenger, **kwargs: _promoted_result(challenger)
    )

    run_full_retrain(X_new, y_new, cicids_dir=tmp_path / "cicids", unsw_dir=tmp_path / "unsw")

    # Drift reference must exist on disk after promotion.
    ref_path = ref_env / "reference" / "reference_distributions.npz"
    feat_path = ref_env / "reference" / "tracked_features.json"
    assert ref_path.exists(), "Drift reference not persisted after promotion"
    assert feat_path.exists(), "Tracked features not persisted after promotion"

    # Reference must contain the tracked features.
    data = np.load(ref_path)
    assert len(data.files) > 0, "Reference distributions are empty"

    with open(feat_path) as f:
        meta = json.load(f)
    assert "features" in meta
    assert len(meta["features"]) > 0


def test_scheduler_reloads_reference_after_promotion(ref_env, tmp_path, monkeypatch):
    """Running scheduler reloads drift reference from disk after promotion."""
    from app.retrain.champion_challenger import run_full_retrain

    _make_validation_set(ref_env / "validation_set.npz")
    _make_champion(tmp_path, "v-old")

    rng = np.random.RandomState(7)
    X_public = rng.normal(size=(10, 25)).astype(np.float32)
    y_public = np.zeros(10)
    X_new = rng.normal(size=(5, 25)).astype(np.float32)
    y_new = np.ones(5)

    def fake_load(cicids_dir=None, unsw_dir=None, *args, **kwargs):
        return X_public, y_public

    monkeypatch.setattr(cc_mod, "load_combined_datasets", fake_load)
    (tmp_path / "cicids").mkdir()
    (tmp_path / "unsw").mkdir()

    monkeypatch.setattr(
        cc_mod.ChampionChallenger, "validate", lambda self, challenger, **kwargs: _promoted_result(challenger)
    )

    # Create scheduler with reference from old champion's training data.
    scheduler = sched_mod.RetrainingScheduler(sched_mod.RetrainingConfig(min_samples=50, k_folds=2))

    # Scheduler's reference should initially be empty or old.
    assert scheduler.drift_monitor.tracked_features == [] or len(scheduler.drift_monitor.reference_distributions) == 0

    # After promotion, reload reference from disk.
    run_full_retrain(X_new, y_new, cicids_dir=tmp_path / "cicids", unsw_dir=tmp_path / "unsw")

    scheduler.drift_monitor.load_reference()
    assert len(scheduler.drift_monitor.tracked_features) > 0, "Scheduler did not reload drift reference after promotion"
    assert len(scheduler.drift_monitor.reference_distributions) > 0


def _promoted_result(challenger):
    """Stand-in validation that always promotes and logs it."""
    from app.retrain.champion_challenger import ChampionChallenger, ValidationResult

    challenger.version.validation_metrics = {"f1": 0.9}
    result = ValidationResult(
        timestamp=time.time(),
        challenger_version=challenger.version.version_id,
        champion_version="none",
        challenger_metrics={"f1": 0.9},
        champion_metrics={},
        promoted=True,
        reason="test",
    )
    gate = ChampionChallenger()
    gate._log_validation(result)
    return result
