"""Tests for API model auto-reload when champion changes on disk."""

import numpy as np
import pytest
from flask import Flask

import app.api as api_mod
from app.api import bp
from app.model.ensemble import StackingEnsemble, load_model, save_model


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    """Redirect API model + data dirs to tmp paths."""
    import app.model.ensemble as ensemble_mod
    import app.retrain.champion_challenger as cc_mod

    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(ensemble_mod, "MODEL_DIR", models)
    monkeypatch.setattr(cc_mod, "VALIDATION_DB", tmp_path / "validation.db")
    monkeypatch.setattr(cc_mod, "VALIDATION_SET_PATH", tmp_path / "validation_set.npz")
    monkeypatch.setattr(api_mod, "CHAMPION_META_PATH", models / "champion.json")
    # Also redirect the API's internal model cache via module attr.
    monkeypatch.setattr(api_mod, "_model", None)
    monkeypatch.setattr(api_mod, "_model_version", "unknown")
    return tmp_path


def _save_champion(models_dir, version_id, threshold=0.5):
    """Save a minimal fitted ensemble as champion with the given version id."""
    rng = np.random.RandomState(42)
    X = rng.normal(size=(40, 25)).astype(np.float32)
    y = np.array([0] * 20 + [1] * 20)
    ensemble = StackingEnsemble(k_folds=2)
    ensemble.fit(X, y)
    ensemble.version.version_id = version_id
    ensemble.version.decision_threshold = threshold
    save_model(ensemble)  # saves versioned + champion


def test_api_auto_reloads_when_champion_changes(api_env, tmp_path, monkeypatch):
    """API detects champion version change on disk and serves the new version."""
    import app.api as api_mod

    # Reset module-level model cache.
    api_mod._model = None
    api_mod._model_version = "unknown"

    _save_champion(api_env / "models", "v-old")

    app = Flask(__name__)
    app.register_blueprint(bp)
    client = app.test_client()

    # First request loads v-old.
    resp = client.get("/api/model/info")
    assert resp.status_code == 200
    assert resp.get_json()["version"] == "v-old"
    assert api_mod._model_version == "v-old"

    # Simulate the retrainer promoting a new champion on the shared volume.
    _save_champion(api_env / "models", "v-new")

    # Next request should detect the version change and auto-reload.
    resp = client.get("/api/model/info")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["version"] == "v-new", f"Expected v-new, got {data['version']}"
    assert api_mod._model_version == "v-new"

    # Direct load confirms the new champion is on disk.
    champion = load_model("champion")
    assert champion.version.version_id == "v-new"
