"""Hermetic coverage for the Bonsai decision contract's fail-closed validation.

The contract is what keeps a ternary Bonsai backbone evidence-only: a wrong hidden
size, an illegal tap, or a trainable backbone must fail before any payload reaches
the native bridge. Existing tests check the default shape and one rejection; these
pin every validation branch and the payload it guards, without a model, GPU, or a
network fetch.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from my_jev.bonsai_contract import (
    BONSAI2_HIDDEN_SIZE,
    BONSAI2_NUM_LAYERS,
    BonsaiDecisionContract,
    contract_payload,
    inspect_prism_llama_cpp,
)


def test_default_payload_carries_every_tap_and_the_evidence_boundary():
    payload = contract_payload(BonsaiDecisionContract())

    assert payload["schema_version"] == 1
    assert payload["provider"] == "bonsai2-ternary-llama-cpp"
    assert payload["hidden_size"] == BONSAI2_HIDDEN_SIZE
    assert payload["num_layers"] == BONSAI2_NUM_LAYERS
    assert payload["tap_count"] == 4
    assert payload["taps"] == [
        {"kind": "layer_input", "layer": 31},
        {"kind": "layer_input", "layer": 47},
        {"kind": "layer_input", "layer": 63},
        {"kind": "final_prenorm", "layer": BONSAI2_NUM_LAYERS},
    ]
    assert payload["authority_boundary"] == {
        "evidence_only": True,
        "dispatch_allowed": False,
        "runtime_authority_changed": False,
    }


def test_final_prenorm_can_be_the_only_tap():
    contract = BonsaiDecisionContract(
        layer_taps=(),
        include_final_prenorm=True,
    )
    contract.validate()

    assert contract.tap_count == 1
    assert contract_payload(contract)["taps"] == [
        {"kind": "final_prenorm", "layer": BONSAI2_NUM_LAYERS},
    ]


def test_first_and_last_layer_indices_are_valid_taps():
    contract = BonsaiDecisionContract(
        layer_taps=(0, BONSAI2_NUM_LAYERS - 1),
        include_final_prenorm=False,
    )
    contract.validate()

    assert contract.tap_count == 2
    assert contract_payload(contract)["tap_count"] == 2


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"layer_taps": (), "include_final_prenorm": False}, "at least one activation tap"),
        ({"layer_taps": (31, 31)}, "must be unique"),
        ({"layer_taps": (-1,)}, "out of range"),
        ({"layer_taps": (BONSAI2_NUM_LAYERS,)}, "out of range"),
        ({"hidden_size": BONSAI2_HIDDEN_SIZE + 1}, "hidden size must remain"),
        ({"num_layers": BONSAI2_NUM_LAYERS + 1}, "layer count must remain"),
        ({"option_pooling": "mean"}, "masked_mean option pooling"),
        ({"state_pooling": "mean"}, "token_memory state activations"),
        ({"backbone_trainable": True}, "remain frozen"),
    ],
)
def test_contract_refuses_every_out_of_contract_shape(update, message):
    with pytest.raises(ValueError, match=message):
        BonsaiDecisionContract(**update).validate()


def test_contract_payload_validates_before_emitting_anything():
    with pytest.raises(ValueError, match="remain frozen"):
        contract_payload(BonsaiDecisionContract(backbone_trainable=True))


def test_inspection_reports_all_symbols_when_headers_are_missing(tmp_path: Path):
    root = tmp_path / "not-a-checkout"

    report = inspect_prism_llama_cpp(root)

    assert report["ready"] is False
    assert report["root"] == str(root.resolve())
    assert report["missing_files"] == [
        str(root.resolve() / "src" / "llama-ext.h"),
        str(root.resolve() / "src" / "llama-context.h"),
    ]
    assert report["missing_symbols"] == report["required_symbols"]
    assert report["missing_symbols"]


def test_inspection_is_ready_when_both_headers_carry_the_symbols(tmp_path: Path):
    absent = inspect_prism_llama_cpp(tmp_path / "absent")
    symbols = absent["required_symbols"]
    src = tmp_path / "staging" / "src"
    src.mkdir(parents=True)
    for header in ("llama-ext.h", "llama-context.h"):
        (src / header).write_text("\n".join(symbols) + "\n", encoding="utf-8")

    report = inspect_prism_llama_cpp(tmp_path / "staging")

    assert report["ready"] is True
    assert report["missing_files"] == []
    assert report["missing_symbols"] == []
