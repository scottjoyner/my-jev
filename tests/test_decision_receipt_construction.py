"""Hermetic receipt-construction tests fed by synthetic prediction files.

These exercise the pure boundary between a surface-local predictor (which emits
only question/options/probabilities) and the evidence-only decision receipt. No
model, evaluator, or live service is involved.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from my_jev.decision_receipt import (
    DecisionProvider,
    build_decision_receipt,
    deterministic_receipt_bytes,
)
from my_jev.schema import DecisionRecord, QuestionSpec, QuestionType


SURFACE_PREDICTIONS: list[dict[str, Any]] = [
    {
        "question": "route",
        "options": ["answer", "review"],
        "probabilities": [0.8, 0.2],
    },
    {
        "question": "urgent",
        "options": ["false", "true"],
        "probabilities": [0.25, 0.75],
    },
    {
        "question": "severity",
        "options": ["low", "medium", "high"],
        "probabilities": [0.1, 0.3, 0.6],
    },
]


def _record(*, state: str = '{"ticket":"refund failed"}') -> DecisionRecord:
    return DecisionRecord(
        state=state,
        questions={
            "route": QuestionSpec(
                type=QuestionType.CHOICE,
                instructions="Choose the route.",
                options=["answer", "review"],
            ),
            "urgent": QuestionSpec(
                type=QuestionType.NOUL,
                instructions="Is this urgent?",
            ),
            "severity": QuestionSpec(
                type=QuestionType.SCORE,
                instructions="Rate severity.",
                options=["low", "medium", "high"],
            ),
        },
    )


def _provider() -> DecisionProvider:
    return DecisionProvider(
        provider_id="my-jev",
        provider_version="test",
        model_id="fixture",
        model_artifact_sha256="a" * 64,
        runtime={"device": "cpu"},
    )


@pytest.fixture
def prediction_file(tmp_path: Path) -> Path:
    path = tmp_path / "policy-surface-predictions.json"
    path.write_text(
        json.dumps(SURFACE_PREDICTIONS) + "\n",
        encoding="utf-8",
    )
    return path


def _predictions(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build(path: Path, record: DecisionRecord | None = None, **kwargs: Any):
    return build_decision_receipt(
        record=record if record is not None else _record(),
        predictions=_predictions(path),
        provider=_provider(),
        latency_ms=1.0,
        **kwargs,
    )


def test_receipt_bytes_are_stable_across_rebuilds_and_disk_round_trip(
    tmp_path: Path,
    prediction_file: Path,
):
    first = _build(prediction_file)
    second = _build(prediction_file)

    raw = deterministic_receipt_bytes(first)
    assert raw == deterministic_receipt_bytes(second)
    assert (
        hashlib.sha256(raw).hexdigest()
        == hashlib.sha256(deterministic_receipt_bytes(second)).hexdigest()
    )

    saved = tmp_path / "receipt.json"
    saved.write_bytes(raw)
    reloaded = json.loads(saved.read_text(encoding="utf-8"))
    assert deterministic_receipt_bytes(reloaded) == raw

    hashes = {
        first.input_sha256,
        first.question_schema_sha256,
        first.candidate_set_sha256,
        first.response_sha256,
    }
    assert len(hashes) == 4


def test_hashes_bind_only_model_visible_inputs(
    tmp_path: Path,
    prediction_file: Path,
):
    base = _build(prediction_file)

    state_changed = _build(
        prediction_file,
        record=_record(state='{"ticket":"chargeback"}'),
    )
    assert state_changed.input_sha256 != base.input_sha256
    assert state_changed.question_schema_sha256 == base.question_schema_sha256
    assert state_changed.candidate_set_sha256 == base.candidate_set_sha256
    assert state_changed.response_sha256 == base.response_sha256

    metadata_changed = _build(
        prediction_file,
        record=_record().model_copy(update={"metadata": {"origin": "fixture"}}),
    )
    for field in (
        "input_sha256",
        "question_schema_sha256",
        "candidate_set_sha256",
        "response_sha256",
    ):
        assert getattr(metadata_changed, field) == getattr(base, field)

    predictions = _predictions(prediction_file)
    predictions[-1]["options"] = ["low", "high"]
    predictions[-1]["probabilities"] = [0.4, 0.6]
    options_path = tmp_path / "new-options.json"
    options_path.write_text(json.dumps(predictions) + "\n", encoding="utf-8")
    record = _record()
    record.questions["severity"].options = ["low", "high"]
    options_changed = _build(options_path, record=record)

    assert options_changed.input_sha256 == base.input_sha256
    assert options_changed.question_schema_sha256 != base.question_schema_sha256
    assert options_changed.candidate_set_sha256 != base.candidate_set_sha256
    assert options_changed.response_sha256 != base.response_sha256

    baseline_copy = _build(prediction_file)
    latency_changed = build_decision_receipt(
        record=_record(),
        predictions=_predictions(prediction_file),
        provider=_provider(),
        latency_ms=2.0,
    )
    assert deterministic_receipt_bytes(latency_changed) != deterministic_receipt_bytes(
        baseline_copy
    )
    assert latency_changed.response_sha256 == base.response_sha256


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda items: items[:-1],
            "prediction question mismatch",
        ),
        (
            lambda items: items + [{**items[0], "question": "surprise"}],
            "prediction question mismatch",
        ),
        (
            lambda items: items + [items[0]],
            "duplicate prediction",
        ),
        (
            lambda items: (
                [{key: value for key, value in items[0].items() if key != "question"}] + items[1:]
            ),
            "missing question name",
        ),
    ],
)
def test_incomplete_or_duplicate_predictions_fail_closed(
    prediction_file: Path,
    mutate,
    message: str,
):
    predictions = mutate(_predictions(prediction_file))
    with pytest.raises(ValueError, match=message):
        build_decision_receipt(
            record=_record(),
            predictions=predictions,
            provider=_provider(),
            latency_ms=1.0,
        )


def test_partial_derived_fields_fail_closed(prediction_file: Path, tmp_path: Path):
    predictions = _predictions(prediction_file)
    predictions[0]["type"] = "score"
    with pytest.raises(ValueError, match="prediction type mismatch"):
        build_decision_receipt(
            record=_record(),
            predictions=predictions,
            provider=_provider(),
            latency_ms=1.0,
        )

    predictions = _predictions(prediction_file)
    predictions[1]["options"] = ["no", "yes"]
    malformed = tmp_path / "malformed-noul.json"
    malformed.write_text(json.dumps(predictions) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot derive noul"):
        _build(malformed)

    predictions = _predictions(prediction_file)
    predictions[2]["probabilities"] = [-0.1, 0.5, 0.6]
    malformed = tmp_path / "malformed-probabilities.json"
    malformed.write_text(json.dumps(predictions) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="probabilities must be finite"):
        _build(malformed)
