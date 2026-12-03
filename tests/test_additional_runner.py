import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import run_additional as analysis


class AnalysisRunnerTests(unittest.TestCase):
    def test_checkpoint_recovers_from_interruption_and_rejects_stale_data(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "step"
            def interrupted(target):
                target.mkdir()
                (target / "partial").touch()
                raise RuntimeError("interrupted")
            with self.assertRaises(RuntimeError):
                analysis.checkpoint(folder, {"p": 1}, ["f"], interrupted)
            self.assertFalse(folder.exists())

            def complete(target):
                target.mkdir()
                (target / "f").write_text("original")
            analysis.checkpoint(folder, {"p": 1}, ["f"], complete)
            analysis.checkpoint(folder, {"p": 1}, ["f"], None)
            with self.assertRaisesRegex(ValueError, "inputs changed"):
                analysis.checkpoint(folder, {"p": 2}, ["f"], None)
            (folder / "f").write_text("modified")
            with self.assertRaisesRegex(ValueError, "changed step output"):
                analysis.checkpoint(folder, {"p": 1}, ["f"], None)

    def test_prepare_uses_selected_ids_and_does_not_overwrite_review(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            args = SimpleNamespace(out=base / "out", stage="prepare-review", frozen=base / "frozen",
                                   data=base / "data", results=base / "results")
            args.data.mkdir()
            args.frozen.mkdir()
            manifest = {}
            for key, path in (("spec", args.data / "validation_triplet_specs.json"),
                              ("validation", args.data / "val.jsonl"),
                              ("eval", args.frozen / "eval.jsonl"), ("rubric", args.frozen / "rubric.json")):
                path.write_text(key)
                manifest[key + "_sha256"] = analysis.experiment.sha(path)
            (args.frozen / "manifest.json").write_text(json.dumps(manifest))
            calls = []
            def fake_run(script, *argv):
                calls.append((script, list(argv)))
                out = Path(argv[argv.index("--out") + 1])
                out.mkdir()
                if script == "generate_triplet_answers.py":
                    filenames = ("predictions.jsonl", "run_config.json")
                elif script == "response_behavior.py":
                    filenames = ("review.csv", "key.json")
                else:
                    filenames = ("annotations.jsonl", "private_key.json")
                for file in filenames:
                    (out / file).write_text("initial")
            choice = ("org/base", "/ckpts/selected/adapter", "a" * 40, {"selection": "known"})
            with patch.object(analysis, "frozen_selection", return_value=choice), patch.object(analysis, "run", fake_run):
                analysis.pipeline(args)
                reviewer = args.out / "behavior-review/review.csv"
                reviewer.write_text("annotated")
                analysis.pipeline(args)
            self.assertEqual(reviewer.read_text(), "annotated")
            self.assertEqual(len(calls), 4)
            generated = [arguments for script, arguments in calls if script == "generate_triplet_answers.py"]
            self.assertEqual([args[args.index("--model") + 1] for args in generated], list(choice[:2]))
            self.assertTrue(all(args[args.index("--revision") + 1] == choice[2] for args in generated))


    def test_length_comparison_is_not_required_by_additional_pipeline(self):
        # Both stages must work without a split-lengths checkpoint or its CSV.
        # Mock checkpoint I/O and model-dependent inputs; verify the stage wiring.
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            args = SimpleNamespace(out=base / "out", frozen=base / "frozen",
                                   data=base / "data", results=base / "results",
                                   runs=base / "runs")
            choice = ("org/base", "/ckpts/selected/adapter", "a" * 40, {"selection": "known"})
            with patch.object(analysis, "frozen_selection", return_value=choice), \
                 patch.object(analysis, "checkpoint") as checkpoint, \
                 patch.object(analysis.experiment, "MODELS", ()), \
                 patch.object(analysis.experiment, "read_json", return_value={}), \
                 patch.object(analysis.experiment, "assert_fields"), \
                 patch.object(analysis.experiment, "sha", return_value="digest"):
                for stage in ("automatic", "finish-review"):
                    with self.subTest(stage=stage):
                        args.stage = stage
                        checkpoint.reset_mock()
                        analysis.pipeline(args)
                        calls = {call.args[0].name: call.args for call in checkpoint.call_args_list}
                        self.assertNotIn("split-lengths", calls)
                        self.assertIn("paired", calls)
                        self.assertIn("spectrum", calls)
                        self.assertIn("scale", calls)
                        self.assertEqual(calls["paired"][2], ["paired_faithfulness.json", "deferral.json"])
                        if stage == "finish-review":
                            self.assertIn("report", calls)
                            self.assertIsNone(calls["paired"][3])
                        else:
                            self.assertTrue(callable(calls["paired"][3]))


if __name__ == "__main__":
    unittest.main()
