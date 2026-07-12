import unittest

from labnorm.fsli import FsliTest, render_fsli_document, render_ocr_query


class FsliRenderingTest(unittest.TestCase):
    def test_renders_asymmetric_document_without_identifiers(self) -> None:
        record = FsliTest(
            fsli_id="1017854",
            loinc="4537-7",
            full_name="Скорость оседания эритроцитов по Вестергрену",
            english_name="Erythrocyte sedimentation rate by Westergren method",
            short_name="СОЭ по Вестергрену",
            synonyms="ESR",
            analyte="Скорость оседания эритроцитов",
            specific_analyte="Скорость",
            measurement="Линейная скорость",
            unit="мм/ч",
            specimen="Кровь венозная",
            time_characteristic="Одномоментный",
            method="Метод седиментации",
            scale="Количественная",
            status="Актуальный",
            group="Гематология",
            nmu="A12.05",
        )

        text = render_fsli_document(record)

        self.assertTrue(text.startswith("title: Скорость оседания"))
        self.assertIn("synonyms: ESR", text)
        self.assertIn("specimen: Кровь венозная", text)
        self.assertNotIn("1017854", text)
        self.assertNotIn("4537-7", text)

    def test_query_contains_context_but_not_value_or_lab(self) -> None:
        row = {
            "raw_name": "ESR",
            "panel_name": "HEMATOLOGY",
            "sample_type": "",
            "document_sample_type": "",
            "raw_unit": "mm/hr",
            "reference_text": "10-15",
            "reference_low": "10",
            "reference_high": "15",
            "method": "",
            "raw_value": "48",
            "lab_name": "GLOBAL DIAGNOSTICS",
        }

        text = render_ocr_query(row)

        self.assertTrue(text.startswith("task: search result | query:"))
        self.assertIn("test_name: ESR", text)
        self.assertIn("specimen: unknown", text)
        self.assertIn("reference_interval: 10-15", text)
        self.assertNotIn("48", text)
        self.assertNotIn("GLOBAL DIAGNOSTICS", text)

    def test_query_accepts_numeric_reference_bounds(self) -> None:
        text = render_ocr_query(
            {
                "raw_name": "Гемоглобин",
                "reference_text": None,
                "reference_low": 132.0,
                "reference_high": 172.0,
            }
        )

        self.assertIn("reference_interval: 132.0-172.0", text)


if __name__ == "__main__":
    unittest.main()
