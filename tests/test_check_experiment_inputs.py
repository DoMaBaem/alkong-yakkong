import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import check_experiment_inputs as preflight


class TinyTokenizer:
    eos_token = "<end>"

    def __init__(self, silently_shorten=False):
        self.silently_shorten = silently_shorten

    def __call__(self, text, add_special_tokens=False, truncation=None):
        ids = [ord(c) for c in text]
        if self.silently_shorten and truncation is None:
            ids = ids[:3]
        return {"input_ids": ids}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt=False,
                            return_dict=False, enable_thinking=False):
        rendered = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return self(rendered, truncation=False) if tokenize else rendered


class PreflightTests(unittest.TestCase):
    row = dict(id="train_1", question="질문?", evidence="조건\n조건2", reference="답변")

    def test_full_length_mask_and_overflow_id(self):
        clean = preflight.audit_rows(TinyTokenizer(), [self.row], preflight.MODELS[1])
        self.assertEqual(clean["issues"], [])
        n = clean["max_full_tokens"]
        overflow = preflight.audit_rows(TinyTokenizer(), [self.row], preflight.MODELS[1], max_len=n-1)
        self.assertEqual(overflow["issues"], [dict(id="train_1", error="sequence_too_long", tokens=n, limit=n-1)])
        shortened = preflight.audit_rows(TinyTokenizer(silently_shorten=True), [self.row], preflight.MODELS[1])
        self.assertIn("loss mask", shortened["issues"][0]["error"])

    def test_missing_archived_sha_and_package_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            versions = dict.fromkeys(["torch", "transformers", "bitsandbytes", "bert-score"], "1")
            for split in ["validation", "test"]:
                path = directory / split / "run_config.json"
                path.parent.mkdir()
                path.write_text(json.dumps(dict(versions=versions, revisions={}, dataset_sha256="sample")))
            report = {"data": {s: {"sha256": "sample"} for s in ("val", "test")}}
            with patch.object(preflight.importlib.metadata, "version", return_value="1"):
                self.assertEqual(preflight.read_baseline_pins(directory, report), {})
            self.assertEqual(report["baseline"]["splits"]["test"]["missing_revision_ids"],
                             [*preflight.MODELS, preflight.JUDGE])
            with patch.object(preflight.importlib.metadata, "version", return_value="2"):
                with self.assertRaisesRegex(ValueError, "test: torch archive='1' installed='2'"):
                    preflight.read_baseline_pins(directory, report)

    def test_passed_audits_both_candidates_and_pins_judge(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            row = dict(self.row, category="기타", response_type="판단 보류")
            for split in preflight.SPLITS:
                (data / f"{split}.jsonl").write_text(json.dumps(row))
            report = {"data": {}, "models": {}, "errors": []}
            passed = subprocess.CompletedProcess([], 0, "", "")
            with patch.object(preflight.subprocess, "run", return_value=passed), patch.object(
                preflight, "resolve_tokenizer", return_value=("a"*40, TinyTokenizer())
            ):
                preflight.inspect(data, None, report)
            self.assertEqual(report["errors"], [])
            for model in preflight.MODELS:
                self.assertEqual(set(report["models"][model]["splits"]), {"train", "val"})
                self.assertEqual(report["models"][model]["splits"]["train"]["n"], 1)
            self.assertEqual(report["models"][preflight.JUDGE]["tokenizer_revision"], "a"*40)

    def test_dataset_validation_failure_exits_nonzero_before_hub_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for split in preflight.SPLITS:
                (directory / f"{split}.jsonl").write_text("")
            path = directory / "preflight.json"
            run = subprocess.run([sys.executable, preflight.__file__, "--data", directory, "--out", path],
                                 capture_output=True, text=True)
            self.assertNotEqual(run.returncode, 0)
            out = json.loads(path.read_text())
            self.assertEqual(out["status"], "failed")
            self.assertNotEqual(out["dataset_validation"]["exit_code"], 0)
            self.assertEqual(set(out["data"]), set(preflight.SPLITS))
            self.assertFalse(out["models"])


if __name__ == "__main__":
    unittest.main()
