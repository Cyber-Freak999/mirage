"""Loader and feature conversion for labelled web-request datasets.

Reads JSON Lines files where each line is a labelled web request with keys:
method, path, query_string, headers, body, label (0 benign, 1 attack),
source, and group. Rows are converted to the unified 25-feature schema using
the same ``extract_features`` function used for honeypot captures, so web
traffic and honeypot captures live in the same feature space.

Near-identical requests should share a ``group`` so that grouped splits keep
semantically-duplicate traffic out of both training and test sets.
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import extract_features

logger = logging.getLogger(__name__)


@dataclass
class WebRequest:
    """One labelled web request."""

    method: str
    path: str
    query_string: str
    headers: dict[str, str]
    body: str
    label: int  # 0 benign, 1 attack
    source: str  # e.g. "honeypot-benign", "web-sqli-test", "manual"
    group: str  # split group; near-identical requests share a group


def load_web_dataset(path: Path) -> list[WebRequest]:
    """Load labelled web requests from a JSON Lines file.

    Args:
        path: Path to a .jsonl file with one request object per line.

    Returns:
        List of :class:`WebRequest` objects.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a line is missing required keys or has an invalid label.
    """
    if not path.exists():
        raise FileNotFoundError(f"Web dataset not found: {path}")

    requests: list[WebRequest] = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no}: {exc}") from exc

            try:
                label = int(obj["label"])
                if label not in (0, 1):
                    raise ValueError(f"label must be 0 or 1, got {label}")
                requests.append(
                    WebRequest(
                        method=str(obj.get("method", "GET")),
                        path=str(obj.get("path", "/")),
                        query_string=str(obj.get("query_string", "")),
                        headers={str(k): str(v) for k, v in obj.get("headers", {}).items()},
                        body=str(obj.get("body", "")),
                        label=label,
                        source=str(obj.get("source", "unknown")),
                        group=str(obj.get("group", "default")),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid request on line {line_no}: {exc}") from exc

    logger.info(f"Loaded {len(requests)} web requests from {path}")
    return requests


def web_rows_to_features(
    requests: list[WebRequest],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Convert labelled web requests to features, labels, and groups.

    Uses the same ``extract_features`` function as honeypot captures so web
    traffic and honeypot captures share the unified 25-feature schema.

    Args:
        requests: Labelled web requests.

    Returns:
        Tuple of ``(X, y, groups)`` where ``X`` is ``(N, 25)`` float32,
        ``y`` is binary labels, and ``groups`` is the group string per row.
    """
    if not requests:
        return np.zeros((0, 25), dtype=np.float32), np.zeros(0, dtype=int), []

    X = np.zeros((len(requests), 25), dtype=np.float32)
    y = np.zeros(len(requests), dtype=int)
    groups = []

    for i, req in enumerate(requests):
        X[i] = extract_features(
            method=req.method,
            path=req.path,
            query_string=req.query_string,
            headers=req.headers,
            body=req.body,
        )
        y[i] = req.label
        groups.append(req.group)

    return X, y, groups


def split_by_group(
    requests: list[WebRequest],
    train_frac: float = 0.6,
    calib_frac: float = 0.2,
    test_frac: float = 0.2,
    random_state: int = 42,
) -> tuple[list[WebRequest], list[WebRequest], list[WebRequest]]:
    """Split requests by group into training, calibration, and test sets.

    Near-identical requests share a ``group``, so splitting by group guarantees
    that no group appears in more than one split. This prevents leakage between
    training/calibration and the held-out test set.

    Args:
        requests: Labelled web requests to split.
        train_frac: Fraction of groups for training.
        calib_frac: Fraction of groups for calibration.
        test_frac: Fraction of groups for testing.
        random_state: Random seed for group shuffling.

    Returns:
        Tuple of ``(train, calibration, test)`` request lists.

    Raises:
        ValueError: If fractions do not sum to 1.0.
    """
    if abs(train_frac + calib_frac + test_frac - 1.0) > 1e-9:
        raise ValueError(f"Fractions must sum to 1.0, got {train_frac + calib_frac + test_frac}")

    # Group requests by group id.
    groups: dict[str, list[WebRequest]] = {}
    for req in requests:
        groups.setdefault(req.group, []).append(req)

    group_ids = list(groups.keys())
    rng = np.random.RandomState(random_state)
    rng.shuffle(group_ids)

    n_groups = len(group_ids)
    n_train = int(round(n_groups * train_frac))
    n_calib = int(round(n_groups * calib_frac))
    # Test gets the remainder to handle rounding.

    train_groups = group_ids[:n_train]
    calib_groups = group_ids[n_train : n_train + n_calib]
    test_groups = group_ids[n_train + n_calib :]

    train = [req for g in train_groups for req in groups[g]]
    calib = [req for g in calib_groups for req in groups[g]]
    test = [req for g in test_groups for req in groups[g]]

    logger.info(
        f"Grouped split: {len(train)} train / {len(calib)} calib / {len(test)} test "
        f"({len(train_groups)}/{len(calib_groups)}/{len(test_groups)} groups)"
    )
    return train, calib, test
