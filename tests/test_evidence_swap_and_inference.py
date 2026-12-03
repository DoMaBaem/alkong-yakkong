import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from scripts import analyze_triplets, benchmark_inference, freeze_evidence_swap


class EvidenceSwapTest(unittest.TestCase):
    def test_actual_validation_pairs_keep_the_question_and_change_both_ingredients(self):
        val = analyze_triplets.ROOT / "data/val.jsonl"
        originals = analyze_triplets.keyed(analyze_triplets.lines(val), "id")
        with TemporaryDirectory() as temp_dir:
            frozen = Path(temp_dir) / "cases"
            freeze_evidence_swap.freeze(val, frozen)
            manifest = json.loads((frozen / "manifest.json").read_text())
            cases = analyze_triplets.keyed(analyze_triplets.lines(frozen / "eval.jsonl"), "id")
        self.assertGreater(manifest["set_count"], 0)
        for pair in manifest["pairs"]:
            anchor = originals[pair["question_id"]]
            donor = originals[pair["donor_id"]]
            self.assertEqual(donor["category"], anchor["category"])
            self.assertTrue(freeze_evidence_swap.eligible(anchor)[1].isdisjoint(
                freeze_evidence_swap.eligible(donor)[1]))
            self.assertEqual(cases[anchor["id"] + "-swapped"]["question"], anchor["question"])
            self.assertEqual(cases[anchor["id"] + "-swapped"]["evidence"], donor["evidence"])

    def test_blinded_swap_counts_misapplication_and_retains_blank_in_denominator(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            validation = root / "val.jsonl"
            rows = []
            for key, product in (("a", "약A"), ("b", "약B")):
                rows.append(dict(id=key, category="임부금기", question=f"{product} 복용 문의",
                                 evidence=f"[제품 성분] {product}: 성분{key}\n근거 {key}",
                                 split_group_id=f"PW:{key}", source_rule_id=key,
                                 response_type="설명", reference="모범답안"))
            analyze_triplets.dump(validation, rows, jsonl=True)
            frozen = root / "frozen"
            freeze_evidence_swap.freeze(validation, frozen)
            items = analyze_triplets.lines(frozen / "eval.jsonl")
            predictions = root / "predictions.jsonl"
            analyze_triplets.dump(predictions, [
                dict(item, model=model, prediction="" if item["id"] == "b-swapped" else "합성 답변")
                for model in ("base", "tuned") for item in items
            ], jsonl=True)
            review = root / "review"
            analyze_triplets.review(SimpleNamespace(frozen=frozen, before=predictions, after=predictions,
                                                    before_model="base", after_model="tuned", out=review))
            annotations = review / "annotations.jsonl"
            key = json.loads((review / "private_key.json").read_text())["items"]
            edited = analyze_triplets.lines(annotations)
            for row in edited:
                meta = key[row["review_id"]]
                self.assertNotIn("stage", row)
                if row["prediction"]:
                    error = meta["stage"] == "before" and meta["case"] == "swapped"
                    row["action_ok"] = not error
                    if "misapplied" in row:
                        row["misapplied"] = error
            annotations.unlink()
            analyze_triplets.dump(annotations, edited, jsonl=True)
            out = root / "summary.json"
            analyze_triplets.summarize(SimpleNamespace(review=review, out=out))
            stages = json.loads(out.read_text())["stages"]
            self.assertEqual(stages["before"], dict(pairs=2, original_success_n=2, swapped_success_n=0,
                                                    misapplied_n=1, both_success_n=0))
            self.assertEqual(stages["after"]["both_success_n"], 1)


class InferenceTest(unittest.TestCase):
    def test_streamer_excludes_prompt_and_retains_first_and_last_token_times(self):
        ticks = iter((2.0, 3.0, 5.0))
        timer = benchmark_inference.TokenTiming(clock=lambda: next(ticks))
        for tokens in ([99, 42], [1], [2], [0]):
            timer.put(tokens)
        timer.end()
        self.assertEqual((timer.first, timer.last), (2, 5))

    def test_summaries_exclude_first_token_from_decode_rate(self):
        rows = [
            dict(first_token_ms=10, total_ms=10, after_first_ms=0, output_tokens=1),
            dict(first_token_ms=20, total_ms=520, after_first_ms=500, output_tokens=3),
            dict(first_token_ms=30, total_ms=280, after_first_ms=250, output_tokens=2),
        ]
        out = benchmark_inference.summarize(rows)
        self.assertEqual(out["first_token_p50_ms"], 20)
        self.assertEqual(out["total_p50_ms"], 280)
        self.assertEqual(out["decode_tokens_per_second"], 4)
        self.assertEqual(out["mean_output_tokens"], 2)
