import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import review_tie_conditions as tie


class TieConditionsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.val = self.work / "val.jsonl"
        self.draft = self.work / "draft.json"
        self.rubric = self.work / "rubric.json"
        self.review = self.work / "review"
        self.out = self.work / "omissions.csv"
        self.rows = [dict(id=f"val_{i}", category="sample", response_type=kind, question=f"question {i}",
                          evidence="if X and Y", reference="reference")
                     for i, kind in enumerate(["설명", "설명", "추가 질문"])]
        tie.dump(self.val, self.rows, jsonl=True)
        tie.template(SimpleNamespace(validation=self.val, out=self.draft))
        self.args = SimpleNamespace(validation=self.val, draft=self.draft, out=self.rubric)

    def edit(self):
        draft = tie.read(self.draft)
        draft["items"][0]["conditions"] = ["X", "Y"]
        draft["items"][1]["conditions"] = []
        self.draft.write_text(json.dumps(draft))

    def predictions(self):
        path = self.work / "predictions.jsonl"
        tie.dump(path, [dict(r, model=m, prediction="X" if m == "a" else "")
                        for m in ("a", "b") for r in self.rows], jsonl=True)
        return SimpleNamespace(rubric=self.rubric, out=self.review,
                               candidate=[("model", "8", str(path), "a"), ("model", "16", str(path), "b")])

    def test_unreviewed_partial_and_tampered_drafts(self):
        with self.assertRaisesRegex(ValueError, "unique, nonempty conditions"):
            tie.freeze(self.args)
        self.edit()
        draft = tie.read(self.draft)
        draft["items"][0]["prediction"] = "leak"
        self.draft.write_text(json.dumps(draft))
        with self.assertRaisesRegex(ValueError, "source fields changed"):
            tie.freeze(self.args)
        draft["items"].pop(0)
        self.draft.write_text(json.dumps(draft))
        with self.assertRaisesRegex(ValueError, "every Validation"):
            tie.freeze(self.args)

    def test_annotations_and_denominators(self):
        self.edit()
        tie.freeze(self.args)
        preds = self.predictions()
        tie.prepare(preds)
        marks = self.review / "annotations.jsonl"
        annotations = tie.lines(marks)
        self.assertEqual(len(annotations), 2)
        for row in annotations:
            self.assertEqual(set(row), {"review_id", "question", "evidence", "prediction", "conditions", "covered"})
        args = SimpleNamespace(out=self.out, review=self.review)
        with self.assertRaisesRegex(ValueError, "complete one boolean"):
            tie.summarize(args)
        for row in annotations:
            if row["prediction"]:
                row["covered"] = [True, False]
        marks.unlink()
        tie.dump(marks, annotations, jsonl=True)
        tie.summarize(args)
        with self.out.open() as src:
            counts = list(csv.DictReader(src))
        self.assertEqual([(r["rank"], r["omitted_conditions"], r["total_required_conditions"]) for r in counts],
                         [("8", "1", "2"), ("16", "2", "2")])

    def test_unknown_ids_and_changed_inputs_fail_before_export(self):
        self.edit()
        tie.freeze(self.args)
        args = self.predictions()
        path = Path(args.candidate[0][2])
        rows = tie.lines(path)
        rows[0]["question"] = "different"
        path.unlink()
        tie.dump(path, rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "source fields"):
            tie.prepare(args)
        rows[0]["id"] = "test_1"
        path.unlink()
        tie.dump(path, rows, jsonl=True)
        with self.assertRaisesRegex(ValueError, "exactly all Validation"):
            tie.prepare(args)
        self.assertFalse(self.review.exists())


if __name__ == "__main__":
    unittest.main()
