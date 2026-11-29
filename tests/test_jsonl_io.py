"""The JSONL boundary every corpus artifact passes through.

`load_jsonl` and `dump_jsonl` are used by prepare, split, mix, benchmark, and
the bundle importers, but had no test of their own: the existing suites only
reach them on the happy path, through a producer that just wrote the file.
That leaves the boundary's actual contract -- one JSON object per non-blank
line, a readable file/line location when a record is rejected, and a stable
serialization for downstream hashes -- untested. These tests are hermetic:
they build the records in memory and use only ``tmp_path``.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from my_jev.data import (
    DecisionDataset,
    collate_records,
    dump_jsonl,
    load_jsonl,
)
from my_jev.schema import (
    DecisionRecord,
    QuestionSpec,
    QuestionType,
)


def _record(state: str = "state") -> DecisionRecord:
    return DecisionRecord(
        state=state,
        questions={
            "q": QuestionSpec(
                type=QuestionType.CHOICE,
                instructions="pick one",
                options=["left", "right"],
            )
        },
    )


def test_round_trip_preserves_records_and_unicode(tmp_path):
    records = [
        _record("café 🚦"),
        _record("second").model_copy(
            update={"metadata": {"note": "naïve"}}
        ),
    ]
    path = tmp_path / "data.jsonl"

    dump_jsonl(iter(records), path)

    raw = path.read_text(encoding="utf-8")
    assert len(raw.splitlines()) == len(records)
    assert raw.endswith("\n")
    # mode="json" is what makes the file a stable, plain-JSON artifact:
    # enums and metadata must not leak Python reprs into hashed inputs.
    assert json.loads(raw.splitlines()[0])["questions"]["q"]["type"] == "choice"
    assert "café 🚦" in raw
    assert load_jsonl(path) == records
    assert load_jsonl(str(path)) == records


def test_dump_of_empty_iterator_creates_an_empty_file(tmp_path):
    path = tmp_path / "empty.jsonl"

    dump_jsonl(iter(()), path)

    assert path.read_text(encoding="utf-8") == ""
    assert load_jsonl(path) == []


def test_blank_and_whitespace_only_lines_are_not_records(tmp_path):
    first = _record("first")
    second = _record("second")
    path = tmp_path / "spaced.jsonl"
    lines = [
        "",
        json.dumps(first.model_dump(mode="json")),
        "   \t  ",
        json.dumps(second.model_dump(mode="json")),
        "",
    ]
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")

    assert load_jsonl(path) == [first, second]


def test_malformed_json_names_the_file_and_physical_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        "\n".join(
            [
                "",
                json.dumps(_record().model_dump(mode="json")),
                "{not json}",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"invalid record at .*bad\.jsonl:3:",
    ) as caught:
        load_jsonl(path)

    assert isinstance(caught.value.__cause__, ValidationError)


def test_schema_invalid_record_names_the_file_and_line(tmp_path):
    path = tmp_path / "invalid.jsonl"
    path.write_text(
        "\n".join(
            [
                json.dumps({"state": "missing questions"}),
                json.dumps(_record().model_dump(mode="json")),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match=r"invalid record at .*invalid\.jsonl:1:",
    ) as caught:
        load_jsonl(path)

    assert isinstance(caught.value.__cause__, ValidationError)


def test_dataset_and_collate_read_the_same_records(tmp_path):
    records = [_record("a"), _record("b")]
    path = tmp_path / "data.jsonl"
    dump_jsonl(iter(records), path)

    dataset = DecisionDataset(path)

    assert len(dataset) == 2
    assert dataset[0] == records[0]
    assert dataset[1] == records[1]
    assert collate_records([records[1]]) == [records[1]]
