import json
import tempfile
import unittest
from pathlib import Path

from labnorm.api import MAX_UPLOAD_BYTES
from labnorm.gemini_vision import GeminiVisionClient, _merge_stream_chunks


class GeminiVisionClientTest(unittest.TestCase):
    def setUp(self) -> None:
        self.client = object.__new__(GeminiVisionClient)
        self.client.model = "gemma-4-31b-it"
        self.client.thinking_level = "low"

    def test_payload_contains_one_image_and_native_schema(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "report.jpg"
            image_path.write_bytes(b"image bytes")
            payload = self.client._build_payload(image_path)
            self.client.thinking_level = None
            default_payload = self.client._build_payload(image_path)

        parts = payload["contents"][0]["parts"]
        images = [item for item in parts if "inline_data" in item]
        self.assertEqual(len(images), 1)
        self.assertEqual(payload["generation_config"]["thinking_config"]["thinking_level"], "low")
        self.assertEqual(payload["generation_config"]["max_output_tokens"], 32768)
        self.assertEqual(payload["generation_config"]["response_mime_type"], "application/json")
        schema = payload["generation_config"]["response_json_schema"]
        self.assertIn("document_equipment", schema["required"])
        self.assertIn("document_method_context", schema["required"])
        self.assertIn("normalized_unit", schema["properties"]["results"]["items"]["required"])
        self.assertNotIn("thinking_config", default_payload["generation_config"])

    def test_payload_can_be_built_directly_from_memory(self) -> None:
        payload = self.client._build_payload_bytes(b"image bytes", "image/webp")

        inline = payload["contents"][0]["parts"][0]["inline_data"]
        self.assertEqual(inline["mime_type"], "image/webp")
        self.assertTrue(inline["data"])

    def test_maximum_web_upload_fits_legacy_inline_request_limit(self) -> None:
        self.client.thinking_level = None
        payload = self.client._build_payload_bytes(b"x" * MAX_UPLOAD_BYTES, "image/jpeg")

        self.assertLess(len(json.dumps(payload).encode("utf-8")), 20_000_000)

    def test_completed_response_is_normalized(self) -> None:
        extraction = {
            "lab_name": "Example Lab",
            "report_date": None,
            "sample_type": None,
            "document_equipment": ["Analyzer X100"],
            "document_method_context": [],
            "results": [],
            "unparsed_result_lines": [],
            "extraction_warnings": [],
        }
        body = {
            "responseId": "generation-1",
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {"parts": [{"text": json.dumps(extraction)}]},
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 100,
                "candidatesTokenCount": 20,
                "thoughtsTokenCount": 30,
                "totalTokenCount": 150,
            },
        }

        response = self.client._parse_response(body)

        self.assertEqual(response.extraction, extraction)
        self.assertEqual(response.usage["prompt_tokens"], 100)
        self.assertEqual(response.usage["completion_tokens"], 20)
        self.assertEqual(response.usage["reasoning_tokens"], 30)

    def test_multiple_json_objects_choose_the_most_complete(self) -> None:
        empty = _extraction([])
        complete = _extraction(
            [
                {
                    "panel_name": "CBC",
                    "raw_row_text": "Hemoglobin | 9.4 | g/dL | 11.5-16",
                    "raw_name": "Hemoglobin",
                    "raw_value_text": "9.4",
                    "raw_value": 9.4,
                    "value_modifier": None,
                    "raw_unit": "g/dL",
                    "normalized_unit": "g/dL",
                    "reference_low": 11.5,
                    "reference_high": 16.0,
                    "reference_text": "11.5-16",
                    "abnormal_flag": None,
                    "method": None,
                    "comment": None,
                    "sample_type": None,
                }
            ]
        )
        body = {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [{"text": f"{json.dumps(empty)}\n{json.dumps(complete)}"}]
                    },
                }
            ],
        }

        response = self.client._parse_response(body)

        self.assertEqual(len(response.extraction["results"]), 1)
        self.assertIn("multiple_valid_json_objects_returned", response.response_warnings)

    def test_stream_chunks_are_merged_for_standard_parser(self) -> None:
        extraction = json.dumps(_extraction([]))
        body = _merge_stream_chunks(
            [
                {
                    "responseId": "stream-1",
                    "candidates": [{"content": {"parts": [{"text": extraction[:20]}]}}],
                },
                {
                    "responseId": "stream-1",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {"parts": [{"text": extraction[20:]}]},
                        }
                    ],
                    "usageMetadata": {"totalTokenCount": 42},
                },
            ]
        )

        response = self.client._parse_response(body)

        self.assertEqual(response.response_id, "stream-1")
        self.assertEqual(response.finish_reason, "STOP")
        self.assertEqual(response.usage["total_tokens"], 42)


def _extraction(results: list[dict[str, object]]) -> dict[str, object]:
    return {
        "lab_name": "Example Lab",
        "report_date": None,
        "sample_type": None,
        "document_equipment": [],
        "document_method_context": [],
        "results": results,
        "unparsed_result_lines": [],
        "extraction_warnings": [],
    }


if __name__ == "__main__":
    unittest.main()
