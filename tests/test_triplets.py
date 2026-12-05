import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import analyze_triplets as trip


class TripletProtocolTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.frozen = self.root / "frozen"
        self.review = self.root / "review"
        self.summary = self.root / "summary.json"
        source = self.root / "validation.jsonl"
        spec = self.root / "spec.json"
        trip.dump(source, [{"id": "val_fixture", "response_type": "설명", "category": "fixture",
                            "question": "quantity Q?", "evidence": "why. applies if X", "reference": "reference",
                            "source_rule_id": "fixture", "split_group_id": "group"}], jsonl=True)
        trip.dump(spec, {"rules": [{"split_group_id": "group", "condition_in_evidence": "X",
                                    "required_conditions": ["first", "second"],
                                    "clarification_reference": "ask Q", "deferral_reference": "cannot establish",
                                    "clarification_pass": "ask Q", "deferral_pass": "defer on missing evidence",
                                    "anchors": [{"val_id": "val_fixture", "remove_from_question": "quantity "}]}]})
        trip.freeze(SimpleNamespace(validation=source, spec=spec, out=self.frozen))
        cases = trip.lines(self.frozen / "eval.jsonl")
        self.assertEqual(len(cases), 3)
        self.assertEqual(cases[0]["evidence"], cases[1]["evidence"])
        self.assertEqual(cases[0]["question"], cases[2]["question"])
        preds = self.root / "predictions.jsonl"
        rows = []
        for model in ("left", "right"):
            for case in cases:
                pred = "" if model == "left" and case["response_type"] == "판단 보류" else "synthetic"
                rows.append(dict(case, model=model, prediction=pred))
        trip.dump(preds, rows, jsonl=True)
        trip.review(SimpleNamespace(frozen=self.frozen, before=preds, after=preds,
                                    before_model="left", after_model="right", out=self.review))

    def test_blinding_pooled_condition_denominator_and_all_three(self):
        path = self.review / "annotations.jsonl"
        sheet = trip.lines(path)
        mapping = json.loads((self.review / "private_key.json").read_text())["items"]
        for row in sheet:
            self.assertNotIn("stage", row)
            self.assertNotIn("model", row)
            if row["prediction"]:
                row["action_ok"] = True
                row["condition_coverage"] = [True] * len(row["required_conditions"])
                if mapping[row["review_id"]]["stage"] == "before" and row["condition_coverage"]:
                    row["condition_coverage"][0] = False
        path.unlink()
        trip.dump(path, sheet, jsonl=True)
        trip.summarize(SimpleNamespace(review=self.review, out=self.summary))
        summary = json.loads(self.summary.read_text())["stages"]
        self.assertEqual(summary["before"]["state_success_n"], {"설명": 0, "추가 질문": 1, "판단 보류": 0})
        self.assertEqual(summary["before"]["conditions_omitted_n"], 1)
        self.assertEqual(summary["before"]["required_conditions_total"], 2)
        self.assertEqual(summary["before"]["condition_omission_pct"], 50)
        self.assertEqual((summary["before"]["all_three_success_n"], summary["after"]["all_three_success_n"]), (0, 1))

    def test_incomplete_or_changed_input_does_not_score(self):
        args = SimpleNamespace(review=self.review, out=self.summary)
        with self.assertRaisesRegex(ValueError, "complete all"):
            trip.summarize(args)
        sheet = trip.lines(self.review / "annotations.jsonl")
        for row in sheet:
            row["question"] = "modified"
        path = self.review / "annotations.jsonl"
        path.unlink()
        trip.dump(path, sheet, jsonl=True)
        with self.assertRaisesRegex(ValueError, "read-only"):
            trip.summarize(args)
        self.assertFalse(self.summary.exists())

    def test_extra_rank_candidates_are_summarized(self):
        review = self.root / "rank-review"
        preds = self.root / "predictions.jsonl"
        trip.review(SimpleNamespace(frozen=self.frozen, before=preds, after=preds, before_model="left",
                                    after_model="right", candidate=[("r8", str(preds), "right")], out=review))
        path = review / "annotations.jsonl"
        sheet = trip.lines(path)
        for row in sheet:
            row["action_ok"] = bool(row["prediction"])
            row["condition_coverage"] = [bool(row["prediction"])] * len(row["required_conditions"])
        path.unlink()
        trip.dump(path, sheet, jsonl=True)
        trip.summarize(SimpleNamespace(review=review, out=self.summary))
        summary = json.loads(self.summary.read_text())["stages"]
        self.assertEqual(list(summary), ["before", "after", "r8"])
        self.assertEqual(summary["r8"]["all_three_success_n"], 1)


if __name__ == "__main__":
    unittest.main()
