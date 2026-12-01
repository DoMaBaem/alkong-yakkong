import json
import unittest
from pathlib import Path

from scripts.pregnancy_references import section_for


class TrainReferenceGroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset = Path(__file__).resolve().parents[1] / "data" / "train.jsonl"
        with dataset.open(encoding="utf-8") as stream:
            cls.samples = {row["id"]: row for row in map(json.loads, stream)}

    def test_patch_and_oral_capsule_use_their_own_source_conditions(self):
        patch = self.samples["train_0004"]["reference"]
        self.assertIn("임신 3기", patch)
        self.assertNotIn("20주", patch)
        capsule = self.samples["train_0065"]["reference"]
        self.assertIn("20주", capsule)
        self.assertNotIn("출혈", capsule)

    def test_unexplained_throat_spray_defers_without_gargle_claim(self):
        spray = self.samples["train_0758"]
        self.assertEqual(spray["response_type"], "판단 보류")
        self.assertIn("스프레이", spray["reference"])
        self.assertIn("사유", spray["reference"])
        self.assertNotIn("갑상선", spray["reference"])
        self.assertNotIn("가글", spray["reference"])

    def test_missing_clinical_evidence_does_not_import_a_pregnancy_reason(self):
        for row in self.samples.values():
            if row["category"] != "기타" or not row["split_group_id"].startswith("PW:"):
                continue
            if "[DUR " in row["evidence"]:
                continue
            with self.subTest(item=row["id"]):
                self.assertEqual(row["response_type"], "판단 보류")
                self.assertNotRegex(row["reference"], "20주|임신 3기|갑상선|동맥관")

    def test_source_section_is_selected_before_paraphrasing(self):
        record = {"ITEM_NAME": "시험제품", "FORM_NAME": "피부크림제", "PROHBT_CONTENT":
                  "(경구, 주사)첫째 문단(외용, 점안제)둘째 문단(원문 괄호)"}
        self.assertEqual(section_for("PW:diclofenac", record),
                         ("외용, 점안제", "둘째 문단(원문 괄호)"))

    def test_oral_spray_does_not_inherit_adjacent_gargle_or_aerosol_reason(self):
        record = {"ITEM_NAME": "시험인후스프레이", "FORM_NAME": "일반액상분무제", "PROHBT_CONTENT":
                  "(질용좌제, 외용액제, 연고제, 에어로솔제)첫째 사유 (가글제)둘째 사유 "
                  "(구강용 스프레이제) -"}
        self.assertEqual(section_for("PW:povidone-iodine", record), ("구강용 스프레이제", ""))


if __name__ == "__main__":
    unittest.main()
