import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import compare_split_lengths as lengths
from scripts import response_behavior as behavior


def save_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class LengthTests(unittest.TestCase):
    def test_characters_empty_evidence_and_within_group_median(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "data.jsonl"
            save_rows(source, [
                dict(id="x", split_group_id="CB:가", question="약\n", evidence="", reference="AB"),
                dict(id="y", split_group_id="CB:가", question="약", evidence="둘", reference="A"),
                dict(id="z", split_group_id="AG:나", question="연령", evidence="", reference=""),
            ])
            ids, groups = lengths.read_groups(source)
        self.assertEqual(ids, {"x", "y", "z"})
        self.assertEqual(groups, {"CB:가": (3, 1, 3), "AG:나": (4, 0, 0)})

    def test_exact_assignments_within_families_and_ties(self):
        val = {"CB:a": (0, 2, 2), "CB:b": (0, 2, 2), "PW:u": (4, 2, 2)}
        test = {"CB:c": (10, 2, 2), "CB:d": (10, 2, 2), "PW:v": (4, 2, 2)}
        rows = lengths.length_tests(val, test)
        self.assertEqual(rows[0]["permutations"], 6 * 2)
        self.assertAlmostEqual(rows[0]["difference_test_minus_validation"], 10 / 3)
        self.assertAlmostEqual(rows[0]["p_two_sided"], 1 / 3)
        self.assertEqual([row["p_holm"] for row in rows], [1., 1., 1.])
        self.assertEqual([row["p_two_sided"] for row in rows[1:]], [1., 1.])
        with self.assertRaisesRegex(ValueError, "disjoint"):
            lengths.length_tests(val, {**test, "CB:a": (0, 2, 2)})

    def test_holm_monotonicity_and_original_order(self):
        result = lengths.holm([0.03, 0.01, 0.04])
        for got, wanted in zip(result, [0.06, 0.03, 0.06]):
            self.assertAlmostEqual(got, wanted)


class BehaviorTests(unittest.TestCase):
    def setUp(self):
        handle = TemporaryDirectory()
        self.addCleanup(handle.cleanup)
        self.tmp = Path(handle.name)
        self.form_dir = self.tmp / "blind"
        self.gold = [
            dict(id=str(i), question=f"질문 {i}", evidence="근거", reference=f"정답 {i}",
                 response_type=r, category="기타", source_rule_id=f"R{i}", split_group_id="CB:x")
            for i, r in enumerate(["설명", "판단 보류", "판단 보류", "판단 보류"])
        ]
        dataset, prior, later = [self.tmp / (s + ".jsonl") for s in ("gold", "prior", "later")]
        self.before, self.after = [], []
        for gold, pre, post in zip(self.gold, [None, 1, 0, 1], [None, 0, 1, None]):
            for output, value, model in ((self.before, pre, "A"), (self.after, post, "B")):
                status = "scored" if value is not None else (
                    "judge_error" if gold["response_type"] == "판단 보류" else "not_applicable")
                output.append(dict(gold, model=model, prediction="출력", deferral_status=status, deferral_success=value))
        self.before[0]["prediction"] = ""
        save_rows(dataset, self.gold)
        save_rows(prior, self.before)
        save_rows(later, reversed(self.after))
        self.args = SimpleNamespace(dataset=dataset, before=prior, before_model="A", after=later,
                                    after_model="B", out=self.form_dir, seed=42)

    def review_form(self, rows):
        path = self.form_dir / "review.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=behavior.REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return SimpleNamespace(key=self.form_dir / "key.json", review=path, out=self.tmp / "confusion.csv")

    def test_blinded_export_summary_and_failure_denominator(self):
        behavior.prepare(self.args)
        rows = read_csv(self.form_dir / "review.csv")
        self.assertEqual(len(rows), 8)
        self.assertEqual(set(rows[0]), {"review_id", "question", "prediction", "actual_behavior"})
        for row in rows:
            if not row["actual_behavior"]:
                row["actual_behavior"] = "판단 보류"
        args = self.review_form(rows)
        behavior.summarize(args)
        matrix = {(r["stage"], r["expected_behavior"], r["actual_behavior"]): r for r in read_csv(args.out)}
        self.assertEqual(len(matrix), 24)
        self.assertEqual(matrix["before", "설명", "분류 불가"]["expected_total"], "1")
        self.assertEqual(matrix["before", "설명", "분류 불가"]["row_rate"], "1.0")
        self.assertEqual(matrix["after", "추가 질문", "설명"]["row_rate"], "")

    def test_review_integrity_and_all_rows_required(self):
        behavior.prepare(self.args)
        rows = read_csv(self.form_dir / "review.csv")
        for row in rows:
            row["actual_behavior"] = row["actual_behavior"] or "설명"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            behavior.summarize(self.review_form(rows[:-1]))
        rows[0]["question"] += "!"
        with self.assertRaisesRegex(ValueError, "changed"):
            behavior.summarize(self.review_form(rows))

    def test_transitions_account_for_judge_errors(self):
        self.args.out = self.tmp / "transitions.json"
        behavior.transitions(self.args)
        result = json.loads(self.args.out.read_text())
        self.assertEqual((result["eligible"], result["jointly_scored"], result["excluded"]), (3, 2, 1))
        self.assertEqual((result["success_to_failure"], result["failure_to_success"]), (1, 1))
        self.assertEqual(result["excluded_by_status"], [dict(before="scored", after="judge_error", count=1)])

    def test_reject_wrong_coverage_or_changed_evidence(self):
        save_rows(self.args.before, self.before[:-1])
        with self.assertRaisesRegex(ValueError, "same complete ID set"):
            behavior.prepare(self.args)
        self.before[0]["evidence"] = "다른 근거"
        save_rows(self.args.before, self.before)
        with self.assertRaisesRegex(ValueError, "evidence"):
            behavior.prepare(self.args)


if __name__ == "__main__":
    unittest.main()
