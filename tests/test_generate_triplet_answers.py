from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import analyze_triplets as trip
from scripts import generate_triplet_answers as gen


class GenerationContract(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(validation=gen.ROOT / "data/val.jsonl",
                                    spec=gen.ROOT / "data/validation_triplet_specs.json",
                                    frozen=root / "frozen", out=root / "predictions",
                                    model=gen.baseline.MODELS[0], revision="a" * 40)
        trip.freeze(SimpleNamespace(**(vars(self.args) | {"out": self.args.frozen})))

    def test_prompt_payload_and_pin(self):
        model = Mock(revision=self.args.revision, base_model_name=self.args.model,
                     dtype="mock", return_value=("synthetic", False))
        with patch.object(gen.baseline, "Generator", return_value=model) as load, patch.object(gen, "initialize_seed") as seed:
            gen.generate(self.args)
        seed.assert_called_once_with(42)
        load.assert_called_once_with(self.args.model, revision=self.args.revision)
        for call in model.call_args_list:
            prompt, payload, budget = call.args
            self.assertEqual(set(payload), {"question", "evidence"})
            self.assertEqual((prompt, budget), (gen.baseline.ANSWER_PROMPT, 256))
        rows = trip.lines(self.args.out / "predictions.jsonl")
        self.assertEqual(len(rows), len(trip.lines(self.args.frozen / "eval.jsonl")))
        self.assertTrue(all(r["prediction"] == "synthetic" for r in rows))

    def test_mismatched_pin_or_tampered_frozen_file(self):
        model = Mock(revision="b" * 40, base_model_name=self.args.model)
        with patch.object(gen.baseline, "Generator", return_value=model), patch.object(gen, "initialize_seed"):
            with self.assertRaisesRegex(ValueError, "Loaded model"):
                gen.generate(self.args)
        self.assertFalse(self.args.out.exists())
        (self.args.frozen / "rubric.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            gen.generate(self.args)
        self.assertFalse(self.args.out.exists())


if __name__ == "__main__":
    unittest.main()
