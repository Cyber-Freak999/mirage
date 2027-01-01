"""Tests for benign web training data in retraining."""

import numpy as np

import app.retrain.champion_challenger as cc_mod


def test_run_full_retrain_includes_web_benign_data(tmp_path, monkeypatch):
    """Benign web rows are included in training and logged by source/class."""
    from app.retrain.champion_challenger import run_full_retrain

    # Redirect validation artifacts to tmp.
    monkeypatch.setattr(cc_mod, "VALIDATION_SET_PATH", tmp_path / "validation_set.npz")
    monkeypatch.setattr(cc_mod, "VALIDATION_DB", tmp_path / "validation.db")

    rng = np.random.RandomState(7)

    # Validation set.
    X_val = rng.normal(size=(3, 25)).astype(np.float32)
    y_val = np.array([0, 1, 0])
    np.savez(tmp_path / "validation_set.npz", X=X_val, y=y_val)

    # Public data.
    X_public = rng.normal(size=(10, 25)).astype(np.float32)
    y_public = np.array([0] * 10)
    # Honeypot data (all attack).
    X_new = rng.normal(size=(5, 25)).astype(np.float32)
    y_new = np.ones(5)

    # Write a small benign web dataset JSONL.
    import json

    web_path = tmp_path / "web_benign.jsonl"
    rows = []
    for i in range(4):
        rows.append(
            {
                "method": "GET",
                "path": "/",
                "query_string": "",
                "headers": {},
                "body": "",
                "label": 0,
                "source": "web-benign",
                "group": f"web-benign-{i}",
            }
        )
    web_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    def fake_load(cicids_dir=None, unsw_dir=None, *args, **kwargs):
        return X_public, y_public

    captured = {}

    def fake_train(X, y, **kwargs):
        captured["X"] = X
        captured["y"] = y
        from app.model.ensemble import StackingEnsemble

        ensemble = StackingEnsemble(k_folds=2)
        ensemble.version = type("V", (), {"version_id": "v-test"})()
        return ensemble

    monkeypatch.setattr(cc_mod, "load_combined_datasets", fake_load)
    monkeypatch.setattr("app.model.ensemble.train_initial_model", fake_train)
    monkeypatch.setattr(cc_mod.ChampionChallenger, "validate", lambda self, c, **kwargs: _result())

    (tmp_path / "cicids").mkdir()
    (tmp_path / "unsw").mkdir()

    run_full_retrain(
        X_new,
        y_new,
        cicids_dir=tmp_path / "cicids",
        unsw_dir=tmp_path / "unsw",
        web_benign_data=web_path,
    )

    X_train = captured["X"]
    y_train = captured["y"]

    # 10 public + 5 honeypot + 4 web benign = 19 rows.
    assert len(X_train) == 19, f"Expected 19 rows, got {len(X_train)}"
    # 10 public benign + 4 web benign = 14 benign; 5 honeypot attack.
    assert int(y_train.sum()) == 5, f"Expected 5 attacks, got {int(y_train.sum())}"


def _result():
    import time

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
