"""No GPU or drug data required; all product and clinical strings are synthetic."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collect_dur import collect

from scripts.demo_dur import answer_pair, render_html, retrieve


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = dict(ITEM_SEQ="11", ITEM_NAME="가상하나정", INGR_KOR_NAME="예시 성분A",
                      ETC_OTC_NAME="전문의약품")
        self.ab = dict(**self.a, MIXTURE_ITEM_SEQ="22", MIXTURE_ITEM_NAME="가상둘정",
                       MIXTURE_INGR_KOR_NAME="예시 성분B", MIXTURE_ETC_OTC_NAME="일반의약품",
                       DUR_SEQ="7", PROHBT_CONTENT="가상 사유", REMARK="가상 조건과 예외")
        self.age = dict(ITEM_SEQ="33", ITEM_NAME="가상셋정", INGR_NAME="예시 성분C",
                        ETC_OTC_NAME="일반의약품", PROHBT_CONTENT="가상 연령 사유", AGE_BASE="")
        self.write_csv("dur_interaction.csv", [self.ab, self.ab])
        (self.root / "dur_특정연령대금기.json").write_text(json.dumps([self.age]), encoding="utf-8")

    def write_csv(self, name, rows):
        with (self.root / name).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)

    def test_pair_order_scope_conditions_provenance(self):
        result = retrieve(self.root, "interaction", "가상둘정과 가상하나정을 함께?")
        self.assertEqual("retrieved", result["status"])
        self.assertEqual(1, len(result["records"]))
        rec = result["records"][0]
        self.assertEqual(("dur_interaction.csv", 1), (rec["file"], rec["row"]))
        self.assertEqual([("11", "예시 성분A"), ("22", "예시 성분B")],
                         [(p["item_id"], p["ingredient"]) for p in rec["products"]])
        self.assertIn("가상 조건과 예외", result["evidence"])

    def test_missing_product_unknown_suffix_pair_without_known_rule(self):
        for text in ("가상하나정과 미등록약?", "가상하나정플러스와 가상둘정?"):
            self.assertEqual("missing_product", retrieve(self.root, "interaction", text)["status"])
        result = retrieve(self.root, "interaction", "가상둘정과 가상셋정?")
        self.assertEqual("no_matching_rule", result["status"])
        self.assertEqual("", result["evidence"])

    def test_trade_name_alias_preserves_strength_and_labels(self):
        official = dict(self.age, ITEM_NAME="가상셋정10mg(예시 성분C)")
        export = dict(self.age, ITEM_NAME="가상넷정(수출용)", ITEM_SEQ="44")
        (self.root / "dur_특정연령대금기.json").write_text(json.dumps([official, export]), encoding="utf-8")
        self.assertEqual("retrieved", retrieve(self.root, "age", "가상셋정10mg은?")["status"])
        self.assertEqual("missing_product", retrieve(self.root, "age", "가상셋정은?")["status"])
        self.assertEqual("missing_product", retrieve(self.root, "age", "가상넷정은?")["status"])
        result = retrieve(self.root, "age", "가상셋정10mg(예시 성분C)은?")
        self.assertEqual("retrieved", result["status"])

    def test_ambiguous_product_ids(self):
        self.write_csv("dur_interaction.csv", [self.ab, dict(self.ab, ITEM_SEQ="12")])
        result = retrieve(self.root, "interaction", "가상하나정과 가상둘정?")
        self.assertEqual("ambiguous_product", result["status"])
        self.assertEqual(["11", "12"], result["name_matches"]["가상하나정"])
        self.assertFalse(result["records"])

    def test_age_missing_threshold_preserved_and_html_escaped(self):
        result = retrieve(self.root, "age", "아이가 가상셋정을 사용?")
        self.assertEqual("retrieved", result["status"])
        self.assertEqual("", result["records"][0]["raw"]["AGE_BASE"])
        report = {"question": "<script>", "retrieval": result, "answers":
                  {"base": {"answer": "<foo>"}, "adapter": {"answer": "조정 후"}}}
        html = render_html(report)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("&lt;foo&gt;", html)
        self.assertIn("조정 후", html)

    def test_incomplete_records_and_prescription_only_pairs(self):
        self.write_csv("dur_interaction.csv", [dict(self.ab, PROHBT_CONTENT="_")])
        self.assertEqual("incomplete_record",
                         retrieve(self.root, "interaction", "가상하나정과 가상둘정?")["status"])
        self.write_csv("dur_interaction.csv", [dict(self.ab, MIXTURE_ETC_OTC_NAME="전문의약품")])
        self.assertEqual("no_matching_rule",
                         retrieve(self.root, "interaction", "가상하나정과 가상둘정?")["status"])

    def test_actual_collector_csv_writer_and_clinical_fields(self):
        data_dir = self.root / "portal"
        data_dir.mkdir()
        fixture = dict(self.age, AGE_BASE=None, REMARK="예외 원문")
        with patch("collect_dur.fetch_page", return_value=(1, 1, [fixture])):
            meta = collect("age", "test_endpoint", "", data_dir, 1000, None, False)
        self.assertTrue(meta["complete"])
        self.assertFalse((data_dir / "age.jsonl").exists())
        result = retrieve(data_dir, "age", "가상셋정을 사용?")
        self.assertEqual("retrieved", result["status"])
        self.assertEqual("", result["records"][0]["raw"]["AGE_BASE"])
        self.assertEqual("예외 원문", result["records"][0]["raw"]["REMARK"])

    def test_paired_generation_same_input_and_pinned_base(self):
        adapter = self.root / "adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps(
            {"base_model_name_or_path": "candidate", "peft_type": "LORA"}))
        calls, init, seeds, releases = [], [], [], []
        class GeneratorStub:
            def __init__(self, name, revision):
                init.append((name, revision))
                self.revision = revision or "test-commit"

            def __call__(self, prompt, payload, budget):
                calls.append((prompt, dict(payload), budget))
                return "응답", False

        result = answer_pair("질문", "원문", adapter, factory=GeneratorStub,
                             release=lambda: releases.append(True), seed_fn=seeds.append)
        self.assertEqual([("candidate", None), (str(adapter), "test-commit")], init)
        self.assertEqual([42, 42], seeds)
        self.assertEqual(2, len(releases))
        self.assertEqual(calls[0], calls[1])
        self.assertEqual(256, calls[0][-1])
        self.assertEqual("응답", result["adapter"]["answer"])


if __name__ == "__main__":
    unittest.main()
