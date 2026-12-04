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
            args.results.mkdir()
            (args.results / "selection.json").write_text(json.dumps({"selected": {"rank": 32}}))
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
                if script == "freeze_evidence_swap.py":
                    for name in ("eval", "rubric"):
                        (out / (name + (".jsonl" if name == "eval" else ".json"))).write_text(name)
                    frozen = {**manifest, "spec_sha256": analysis.experiment.sha(
                        analysis.ROOT / "scripts/freeze_evidence_swap.py")}
                    (out / "manifest.json").write_text(json.dumps(frozen))
                    return
                if script == "generate_triplet_answers.py":
                    filenames = ("predictions.jsonl", "run_config.json")
                elif script == "response_behavior.py":
                    filenames = ("review.csv", "key.json")
                else:
                    filenames = ("annotations.jsonl", "private_key.json")
                for file in filenames:
                    (out / file).write_text("initial")
            choice = ("org/base", "/ckpts/selected/adapter", "a" * 40, {"selection": "known"})
            def adapter(_args, _model, rank):
                return f"/ckpts/r{rank}/adapter", {"weights": str(rank)}

            with (patch.object(analysis, "frozen_selection", return_value=choice),
                  patch.object(analysis, "validated_adapter", side_effect=adapter),
                  patch.object(analysis, "run", fake_run)):
                analysis.pipeline(args)
                reviewer = args.out / "behavior-review/review.csv"
                reviewer.write_text("annotated")
                triplets = args.out / "triplet-rank-review/annotations.jsonl"
                triplets.write_text("rank annotations")
                analysis.pipeline(args)
                self.assertEqual(triplets.read_text(), "rank annotations")
            self.assertEqual(reviewer.read_text(), "annotated")
            self.assertEqual(len(calls), 10)
            generated = [arguments for script, arguments in calls if script == "generate_triplet_answers.py"]
            self.assertEqual([argv[argv.index("--model") + 1] for argv in generated],
                             [*choice[:2], "/ckpts/r8/adapter", "/ckpts/r16/adapter", *choice[:2]])
            reviews = [argv for script, argv in calls if script == "analyze_triplets.py"]
            self.assertEqual(reviews[0].count("--candidate"), 2)
            self.assertEqual(reviews[1].count("--candidate"), 0)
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
            # finish-review reads the selected rank and validates the other ranks' adapters.
            with patch.object(analysis, "frozen_selection", return_value=choice), \
                 patch.object(analysis, "checkpoint") as checkpoint, \
                 patch.object(analysis, "validated_adapter",
                              side_effect=lambda _args, _model, rank: (f"/ckpts/r{rank}/adapter", str(rank))), \
                 patch.object(analysis.experiment, "MODELS", ()), \
                 patch.object(analysis.experiment, "read_json", return_value={"selected": {"rank": 32}}), \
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
