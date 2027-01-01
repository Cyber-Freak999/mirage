"""Tests for labelled web dataset loader and grouped split."""

from pathlib import Path

import numpy as np
import pytest

from app.schema.web_dataset import (
    WebRequest,
    load_web_dataset,
    split_by_group,
    web_rows_to_features,
)

FIXTURES = Path(__file__).parent / "fixtures" / "web"


def test_load_web_dataset(tmp_path) -> None:
    """JSONL loader parses labelled web requests."""
    data = tmp_path / "web.jsonl"
    data.write_text(
        '{"method":"GET","path":"/login","query_string":"","headers":{},"body":"",'
        '"label":0,"source":"test","group":"g1"}\n'
        '{"method":"POST","path":"/search","query_string":"q=x","headers":{},"body":"",'
        '"label":1,"source":"test","group":"g2"}\n',
        encoding="utf-8",
    )

    reqs = load_web_dataset(data)
    assert len(reqs) == 2
    assert reqs[0].method == "GET"
    assert reqs[0].label == 0
    assert reqs[0].group == "g1"
    assert reqs[1].method == "POST"
    assert reqs[1].label == 1
    assert reqs[1].group == "g2"


def test_load_web_dataset_missing_file(tmp_path) -> None:
    """Missing file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_web_dataset(tmp_path / "nonexistent.jsonl")


def test_load_web_dataset_invalid_label(tmp_path) -> None:
    """Invalid label raises ValueError."""
    data = tmp_path / "web.jsonl"
    data.write_text(
        '{"method":"GET","path":"/","query_string":"","headers":{},"body":"",'
        '"label":2,"source":"test","group":"g1"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_web_dataset(data)


def test_web_rows_to_features() -> None:
    """Feature conversion produces (N, 25) matrix with correct labels."""
    reqs = [
        WebRequest("GET", "/", "", {}, "", 0, "src", "g1"),
        WebRequest("POST", "/login", "", {}, "", 1, "src", "g1"),
    ]
    X, y, groups = web_rows_to_features(reqs)
    assert X.shape == (2, 25)
    assert X.dtype == np.float32
    assert y.tolist() == [0, 1]
    assert groups == ["g1", "g1"]


def test_split_by_group_no_overlap() -> None:
    """Grouped split never places a group in more than one split."""
    reqs = []
    for g in range(10):
        reqs.append(WebRequest("GET", "/", "", {}, "", 0, "src", f"g{g}"))
        reqs.append(WebRequest("POST", "/", "", {}, "", 1, "src", f"g{g}"))

    train, calib, test = split_by_group(reqs, random_state=42)

    train_groups = {r.group for r in train}
    calib_groups = {r.group for r in calib}
    test_groups = {r.group for r in test}

    assert not (train_groups & calib_groups)
    assert not (train_groups & test_groups)
    assert not (calib_groups & test_groups)
    assert train_groups | calib_groups | test_groups == {f"g{g}" for g in range(10)}


def test_split_by_group_fractions_must_sum_to_one() -> None:
    """Invalid fractions raise ValueError."""
    reqs = [WebRequest("GET", "/", "", {}, "", 0, "src", "g1")]
    with pytest.raises(ValueError):
        split_by_group(reqs, train_frac=0.5, calib_frac=0.5, test_frac=0.5)


def test_fixture_split_files_exist() -> None:
    """Fixture train/calib/test files exist and load."""
    for name in ("web_train", "web_calib", "web_test"):
        path = FIXTURES / f"{name}.jsonl"
        assert path.exists(), f"{path} missing"
        reqs = load_web_dataset(path)
        assert len(reqs) > 0


def test_fixture_split_no_group_overlap() -> None:
    """Fixture splits have no group overlap between train/calib/test."""
    train = load_web_dataset(FIXTURES / "web_train.jsonl")
    calib = load_web_dataset(FIXTURES / "web_calib.jsonl")
    test = load_web_dataset(FIXTURES / "web_test.jsonl")

    train_groups = {r.group for r in train}
    calib_groups = {r.group for r in calib}
    test_groups = {r.group for r in test}

    assert not (train_groups & calib_groups)
    assert not (train_groups & test_groups)
    assert not (calib_groups & test_groups)


def test_fixture_awkward_select_is_benign() -> None:
    """Awkward-select requests (apostrophes, 'select' word) are labelled benign."""
    reqs = load_web_dataset(FIXTURES / "web_requests.jsonl")
    for req in reqs:
        if req.group == "awkward-select":
            assert req.label == 0, f"Awkward-select request should be benign: {req.path}?{req.query_string}"
