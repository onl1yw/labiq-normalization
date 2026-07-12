from __future__ import annotations

import json

import pytest

from labnorm.document_matcher import _parse_decisions, build_document_prompt


def test_document_prompt_keeps_candidate_scores_and_ranks_hidden() -> None:
    rows = [
        {
            "sample_index": "1",
            "ocr_row_index": "0",
            "query_id": "query-1",
            "raw_name": "Hemoglobin",
            "raw_value_text": "140",
            "raw_unit": "g/L",
            "reference_text": "120-160",
            "panel_name": "CBC",
            "sample_type": "blood",
            "document_sample_type": "blood",
            "document_equipment": "Analyzer X100",
            "document_method_context": "automated count",
            "method": "",
            "raw_row_text": "Hemoglobin | 140 | g/L",
        }
    ]
    candidates = [
        {
            "ocr_row_index": "0",
            "query_id": "query-1",
            "rank": str(rank),
            "score": f"0.{rank}",
            "fsli_id": f"10{rank}",
            "full_name": f"Candidate {rank}",
        }
        for rank in range(1, 4)
    ]

    prompt, allowed, _ = build_document_prompt(rows, candidates, top_k=2)

    assert allowed == {1: {"101", "102"}}
    assert '"rank"' not in prompt
    assert '"score"' not in prompt
    assert "Candidate 3" not in prompt
    assert '"equipment":"Analyzer X100"' in prompt
    assert prompt.count("Analyzer X100") == 1
    assert prompt.count("Candidate 1") == 1
    assert "CANDIDATE_CATALOG=" in prompt
    assert "ROW_DATA=" in prompt


def test_parse_document_decisions_validates_every_row() -> None:
    body = _body(
        [
            _decision(2, "ambiguous", None, ["202"]),
            _decision(1, "match", "101", []),
        ]
    )

    decisions = _parse_decisions(body, {1: {"101"}, 2: {"202"}})

    assert [item["row_id"] for item in decisions] == [1, 2]


def test_parse_document_decisions_rejects_missing_row() -> None:
    body = _body([_decision(1, "match", "101", [])])

    with pytest.raises(ValueError, match="every row_id exactly once"):
        _parse_decisions(body, {1: {"101"}, 2: {"202"}})


def _decision(row_id, status, selected, alternatives):
    return {
        "row_id": row_id,
        "status": status,
        "selected_fsli_id": selected,
        "alternative_fsli_ids": alternatives,
        "rationale": "test",
    }


def _body(decisions):
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {"parts": [{"text": json.dumps({"decisions": decisions})}]},
            }
        ]
    }
