"""Offline regression of pinned, adapter-aware Validation selection and paired Test."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import run_experiment as run


class GeneratorTests(unittest.TestCase):
    def test_adapter_architecture_revision_and_active_weights(self):
        torch, transformers, peft = MagicMock(), MagicMock(), MagicMock()
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"
            adapter.mkdir()
            model, pin = run.MODELS[-1], "c" * 40
            run.write_json(adapter / "adapter_config.json", {"base_model_name_or_path": model, "peft_type": "LORA"})
            run.write_json(adapter / "tokenizer_config.json", {})
            run.write_json(adapter.parent / "train_config.json", {"model": model, "base_revision": pin})
            with patch.dict(sys.modules, {"torch": torch, "transformers": transformers, "peft": peft}):
                gen = run.evaluator.Generator(str(adapter), pin)
                self.assertTrue(gen.is_qwen35)
                backbone = transformers.AutoModelForImageTextToText.from_pretrained
                self.assertEqual(backbone.call_args.args, (model,))
                self.assertEqual(backbone.call_args.kwargs["revision"], pin)
                peft.PeftModel.from_pretrained.assert_called_once_with(backbone().eval(), str(adapter), is_trainable=False)
                self.assertIs(gen.model, peft.PeftModel.from_pretrained.return_value.eval.return_value)
                transformers.AutoTokenizer.from_pretrained.assert_called_with(str(adapter), revision=None)
                with self.assertRaisesRegex(ValueError, "revision"):
                    run.evaluator.Generator(str(adapter), "d" * 40)
                gen = run.evaluator.Generator(run.MODELS[0], pin)
                self.assertFalse(gen.is_qwen35)
                self.assertIsNone(gen.adapter)
                self.assertEqual(transformers.AutoModelForCausalLM.from_pretrained.call_args.args, (run.MODELS[0],))
                self.assertEqual(peft.PeftModel.from_pretrained.call_count, 1)

    def test_ties_require_review_before_memory(self):
        first = dict(model=run.MODELS[0], rank=8, faithfulness=0.875, faithfulness_n=4,
                     deferral_success_n=1, peak_gpu_memory_gb=4.0)
        second = dict(first, rank=16, deferral_success_n=2, peak_gpu_memory_gb=5.0)
        self.assertIs(run.select([first, second], {}), second)
        first["deferral_success_n"] = 2
        with self.assertRaisesRegex(ValueError, "Review omitted conditions"):
            run.select([first, second], {})
        keys = [(c["model"], c["rank"]) for c in (first, second)]
        self.assertIs(run.select([first, second], dict(zip(keys, [2, 0]))), second)
        self.assertIs(run.select([first, second], dict(zip(keys, [1, 1]))), first)
        second["faithfulness"] -= 1e-7
        self.assertIs(run.select([first, second], {}), first)


class PipelineTests(unittest.TestCase):
    """Mock GPU subprocess and inference; exercise real artifact parsing and releases."""
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data, self.results, self.runs = [self.root / d for d in ("data", "output", "runs")]
        self.archive = self.root / "archive"
        self.data.mkdir()
        hashes = {}
        for split, n in (("train", 800), ("val", 100), ("test", 100)):
            dataset = self.data / (split + ".jsonl")
            with dataset.open("w", encoding="utf-8") as out:
                for i in range(n):
                    item = dict(id=f"{split}-{i}", category="synthetic", question=f"sample {i}", evidence="text",
                                reference="reference", source_rule_id="r", split_group_id=f"g{i//10}",
                                response_type="판단 보류" if i % 3 == 0 else "설명")
                    out.write(json.dumps(item) + "\n")
            hashes[split] = {"sha256": run.sha(dataset)}
        self.pins = {m: str(i+1)*40 for i, m in enumerate([*run.MODELS, run.evaluator.JUDGE])}
        self.manifest = self.root / "preflight.json"
        run.write_json(self.manifest, {"status": "passed", "data": hashes,
                       "models": {m: {"base_revision": p, "tokenizer_revision": p} for m,p in self.pins.items()}})

    def train(self, cmd, check):
        def arg(key):
            return cmd[cmd.index(key) + 1]
        path, model, rank = Path(arg("--out")), arg("--model"), int(arg("--rank"))
        smoke = "--limit" in cmd
        adapter = path / "adapter"
        adapter.mkdir(parents=True)
        run.write_json(adapter / "adapter_config.json", dict(r=rank, lora_alpha=2*rank,
                       base_model_name_or_path=model, peft_type="LORA"))
        (adapter / "adapter_model.safetensors").write_bytes(b"dummy")
        run.write_json(adapter / "tokenizer_config.json", {})
        run.write_json(path / "log_history.json", [])
        self.assertTrue(check)
        self.assertEqual(arg("--revision"), self.pins[model])
        h = dict(lora_rank=rank, lora_alpha=2*rank, seed=42, epochs=1 if smoke else 10,
                 learning_rate=1e-4, batch_size=1, grad_accum=8, max_len=1024, lora_dropout=0.05,
                 lr_scheduler="cosine", warmup_ratio=0.05, optimizer="AdamW (torch)",
                 gradient_checkpointing=True, early_stopping_metric="eval_loss", early_stopping_patience=2)
        cfg = dict(model=model, method="QLoRA (4-bit NF4)", base_revision=self.pins[model],
                   tokenizer_revision=self.pins[model], hyperparameters=h, answer_prompt=run.evaluator.ANSWER_PROMPT,
                   data=dict(train_sha256=run.sha(self.data/"train.jsonl"), val_sha256=run.sha(self.data/"val.jsonl"),
                             limit=16 if smoke else None, train_n=16 if smoke else 800, val_n=16 if smoke else 100))
        cfg.update(dict.fromkeys(run.COSTS, 1))
        run.write_json(path / "train_config.json", cfg)

    def generate(self, dataset, output, *, split, models, revisions, limit=None):
        rows = list(run.frozen_ids(dataset, limit).values())
        output.mkdir(parents=True)
        packages = ("torch", "transformers", "bitsandbytes", "bert-score")
        config = dict(run.PROTOCOL, split=split, limit=limit, dataset_sha256=run.sha(dataset),
                      sample_count=len(rows), models=models, revisions=revisions, versions=dict.fromkeys(packages,"test"))
        run.write_json(output / "run_config.json", config)
        with (output / "overall.csv").open("w",newline="") as summary, (output/"per_example.jsonl").open("w") as lines:
            writer = csv.DictWriter(summary, ("model", *run.METRICS))
            writer.writeheader()
            for m in models:
                adapter = Path(m)/"adapter_config.json"
                base = run.read_json(adapter)["base_model_name_or_path"] if adapter.exists() else m
                rank = run.read_json(adapter)["r"] if adapter.exists() else 0
                score = {0:0.1, 8:0.5, 16:0.7, 32:0.6}[rank] + run.MODELS.index(base)*0.03
                self.assertEqual(revisions[m], self.pins[base])
                self.assertEqual(revisions[run.evaluator.JUDGE], self.pins[run.evaluator.JUDGE])
                count = sum(r["response_type"]=="판단 보류" for r in rows)
                writer.writerow(dict(model=m, rouge_l=0.5, bertscore_f1=0.6, faithfulness=score,
                                     faithfulness_n=len(rows), deferral_scored_n=count, deferral_success_n=count,
                                     deferral_success_rate=1.0))
                for r in rows:
                    lines.write(json.dumps(dict(r, model=m, faithfulness=score, faithfulness_status="scored",
                               rouge_l=0.5, bertscore_f1=0.6, deferral_success=1 if r["response_type"]=="판단 보류" else None))+"\n")

    def stage(self, stage):
        with patch.object(sys, "argv", ["runner", stage, "--preflight", str(self.manifest),
                          "--data", str(self.data), "--runs", str(self.runs), "--results", str(self.results),
                          "--baseline", str(self.archive)]):
            run.main()

    def test_archived_rows_verified_normalized_without_regeneration(self):
        from types import SimpleNamespace
        dataset = self.data / "test.jsonl"
        original = self.archive / "test"
        self.generate(dataset, original, split="test", models=run.MODELS, revisions=self.pins)
        raw_file = original / "per_example.jsonl"
        legacy = [json.loads(line) for line in raw_file.read_text().splitlines()]
        for item in legacy:
            item.pop("source_rule_id")
            item.pop("split_group_id")
        raw_file.write_text("".join(json.dumps(item) + "\n" for item in legacy))
        args = SimpleNamespace(baseline=self.archive, results=self.results, revisions=self.pins)
        with patch.object(run.evaluator, "evaluate", side_effect=AssertionError("reevaluated an archived row")):
            target, _ = run.baseline_rows(args, "test", dataset, [run.MODELS[1]])
        restored = [json.loads(row) for row in (target/"per_example.jsonl").read_text().splitlines()]
        self.assertEqual(len(restored), 100)
        self.assertTrue(all(r["model"] == run.MODELS[1] and r["split_group_id"] for r in restored))
        self.assertEqual(len(raw_file.read_text().splitlines()), 200)
        provenance = run.read_json(target/"provenance.json")
        self.assertEqual(provenance["differences_from_archived_summary"], {})
        self.assertEqual(provenance["archive_files"]["per_example.jsonl"], run.sha(raw_file))

    def test_frozen_inputs_reject_partial_publication_and_data_drift(self):
        self.assertEqual(run.preflight_revisions(self.manifest, self.data), self.pins)
        dataset = self.data / "val.jsonl"
        with dataset.open("a") as out:
            out.write("\n")
        with self.assertRaisesRegex(ValueError, "sha256"):
            run.preflight_revisions(self.manifest, self.data)
        csvpath = self.root / "validation.csv"
        run.write_csv(csvpath, [dict(model="original")])
        first = csvpath.read_bytes()
        with self.assertRaisesRegex(ValueError, "previously released"):
            run.write_csv(csvpath, [dict(model="modified")], frozen=True)
        self.assertEqual(csvpath.read_bytes(), first)
        with self.assertRaises(RuntimeError):
            with run.new_output(self.root/"unpublished") as staging:
                staging.mkdir()
                raise RuntimeError("training interrupted")
        self.assertFalse((self.root/"unpublished").exists())

    def test_all_stages_repeat_without_new_gpu_work(self):
        with patch.object(run.subprocess, "run", side_effect=self.train) as training, \
             patch.object(run.evaluator, "evaluate", side_effect=self.generate) as generation:
            for stage in ("smoke", "train", "validate", "test"):
                self.stage(stage)
            self.assertEqual(training.call_count, 8)
            self.assertEqual(generation.call_count, 10)
            seen = [(c.kwargs["split"], c.kwargs["models"]) for c in generation.call_args_list]
            self.assertTrue(all(len(ms)==1 for s,ms in seen if s=="test"))
            manifest = run.read_json(self.results/"selection.json")
            self.assertEqual((manifest["selected"]["model"], manifest["selected"]["rank"]), (run.MODELS[1],16))
            self.assertEqual(len(manifest["common_id_sensitivity"]), 3)
            self.assertEqual(len(run.read_csv(self.results/"validation.csv")), 8)
            self.assertEqual(len(run.read_csv(self.results/"test.csv")), 2)
            for stage in ("smoke", "train", "validate", "test"):
                self.stage(stage)
            self.assertEqual((training.call_count, generation.call_count), (8, 10))
            base = self.results/"test/base"
            rows = (base/"per_example.jsonl").read_text().splitlines()
            item = json.loads(rows[0])
            item.pop("split_group_id")
            rows[0] = json.dumps(item)
            (base/"per_example.jsonl").write_text("\n".join(rows)+"\n")
            ids = run.frozen_ids(self.data/"test.jsonl")
            restored = run.checked_rows(base/"per_example.jsonl", run.MODELS[1], ids)
            self.assertEqual(restored[item["id"]]["split_group_id"], ids[item["id"]]["split_group_id"])
            item["question"] = "changed"
            rows[0] = json.dumps(item)
            (base/"per_example.jsonl").write_text("\n".join(rows)+"\n")
            with self.assertRaisesRegex(ValueError,"question"):
                self.stage("test")


if __name__ == "__main__":
    unittest.main()
