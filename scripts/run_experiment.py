"""Run the frozen seed-42 smoke, training, Validation selection and final Test stages."""
import argparse
import csv
import fcntl
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import baseline_eval as evaluator  # noqa: E402

MODELS = evaluator.MODELS
RANKS = (8, 16, 32)
METRICS = ("rouge_l", "bertscore_f1", "faithfulness", "faithfulness_n", "deferral_success_n",
           "deferral_scored_n", "deferral_success_rate")
COSTS = ("best_epoch", "last_epoch", "best_eval_loss", "trainable_params", "train_time_sec",
         "peak_gpu_memory_gb")
FIELDS = ("model", "rank", "adapter", *METRICS, *COSTS)
PROTOCOL = dict(seed=42, demo=False, judge=evaluator.JUDGE, encoder=evaluator.ENCODER,
                max_new_tokens=256, judge_tokens=768, quantization="4-bit NF4", decoding="greedy",
                answer_prompt=evaluator.ANSWER_PROMPT, extraction_prompt=evaluator.EXTRACT,
                verification_prompt=evaluator.VERIFY, deferral_prompt=evaluator.CHECK_DEFERRAL)


def name(model, rank):
    return f"{model.split('/')[-1]}-r{rank}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows, frozen=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="",
                                     delete=False) as tmp:
        writer = csv.DictWriter(tmp, FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    staged = Path(tmp.name)
    if frozen and path.is_file() and sha(path) != sha(staged):
        staged.unlink()
        raise ValueError(f"{path}: previously released metrics have changed; use a new results directory")
    os.replace(staged, path)


def write_json(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8",
                                     delete=False) as tmp:
        tmp.write(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(tmp.name, path)


def assert_fields(actual, expected, context):
    for field, value in expected.items():
        if field not in actual or actual[field] != value:
            raise ValueError(f"{context}: {field} expected {value!r}, got {actual.get(field)!r}")


@contextmanager
def new_output(target):
    """The underlying train/eval tools require a non-existing path. Publish only on success."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
        staging = Path(tmp) / "output"
        yield staging
        staging.rename(target)


def check_train(folder, model, rank, data, revision, smoke=False):
    cfg = read_json(folder / "train_config.json")
    assert_fields(cfg, {"model": model, "base_revision": revision, "tokenizer_revision": revision,
                        "method": "QLoRA (4-bit NF4)",
                        "answer_prompt": evaluator.ANSWER_PROMPT}, folder)
    params = dict(lora_rank=rank, lora_alpha=2*rank, seed=42, epochs=1 if smoke else 10,
                  learning_rate=1e-4, batch_size=1, grad_accum=8, max_len=1024, lora_dropout=0.05,
                  lr_scheduler="cosine", warmup_ratio=0.05, optimizer="AdamW (torch)",
                  gradient_checkpointing=True, early_stopping_metric="eval_loss", early_stopping_patience=2)
    assert_fields(cfg["hyperparameters"], params, folder)
    assert_fields(cfg["data"], {"train_sha256": sha(data / "train.jsonl"),
                                "val_sha256": sha(data / "val.jsonl"), "limit": 16 if smoke else None,
                                "train_n": 16 if smoke else 800, "val_n": 16 if smoke else 100}, folder)
    adapter = folder / "adapter"
    assert_fields(read_json(adapter / "adapter_config.json"),
                  {"r": rank, "lora_alpha": 2*rank, "base_model_name_or_path": model}, adapter)
    if not any((adapter / f).is_file() and (adapter / f).stat().st_size
               for f in ("adapter_model.safetensors", "adapter_model.bin")):
        raise ValueError(f"Missing adapter weights in {adapter}")
    if not (folder / "log_history.json").is_file() or not (adapter / "tokenizer_config.json").is_file():
        raise ValueError(f"Incomplete trained model at {folder}")
    return cfg


def train_one(folder, model, rank, data, revision, smoke=False):
    if not folder.exists():
        with new_output(folder) as staging:
            cmd = [sys.executable, str(ROOT / "scripts/train_lora.py"), "--out", str(staging),
                   "--model", model, "--revision", revision, "--rank", str(rank), "--train", str(data / "train.jsonl"),
                   "--val", str(data / "val.jsonl")]
            if smoke:
                cmd.extend(["--limit", "16", "--epochs", "1"])
            subprocess.run(cmd, check=True)
            check_train(staging, model, rank, data, revision, smoke)
    return check_train(folder, model, rank, data, revision, smoke)


def frozen_ids(dataset, limit=None):
    rows = evaluator.load_data(dataset)
    return {r["id"]: r for r in (rows if limit is None else rows[:limit])}


def checked_rows(per_example, model, ids):
    """Restore metadata for legacy outputs only after matching the full frozen item contents."""
    selected = {}
    with per_example.open(encoding="utf-8-sig") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["model"] != model:
                continue
            key = row["id"]
            if key not in ids or key in selected:
                raise ValueError(f"{per_example}: unexpected/duplicate {key}")
            item = ids[key]
            for col in ("question", "evidence", "reference", "category", "response_type",
                        "source_rule_id", "split_group_id"):
                if col in ("source_rule_id", "split_group_id") and col not in row:
                    row[col] = item[col]
                assert_fields(row, {col: item[col]}, f"{per_example}: {key}")
            if row["faithfulness_status"] == "scored":
                value = row["faithfulness"]
                if type(value) not in (float, int) or not 0 <= value <= 1:
                    raise ValueError(f"{per_example}: invalid score at {key}")
            elif row["faithfulness"] is not None:
                raise ValueError(f"{per_example}: invalid score status at {key}")
            selected[key] = row
    if selected.keys() != ids.keys():
        raise ValueError(f"{per_example}: could not match all {len(ids)} items for {model}")
    return selected


def config_for(folder, dataset, split, models, limit=None):
    cfg = read_json(folder / "run_config.json")
    assert_fields(cfg, {**PROTOCOL, "split": split, "limit": limit, "dataset_sha256": sha(dataset),
                        "sample_count": len(frozen_ids(dataset, limit))}, folder)
    if any(m not in cfg["models"] for m in models):
        raise ValueError(f"{folder}: expected models {models}, got {cfg['models']}")
    return cfg


def adapter_hash(identifier):
    folder = Path(identifier)
    if not (folder / "adapter_config.json").is_file():
        return None
    weights = next(p for p in (folder / "adapter_model.safetensors", folder / "adapter_model.bin")
                   if p.is_file())
    inputs = [folder / "adapter_config.json", weights]
    # Customized tokenizer settings and chat templates can change predictions with identical weights.
    for pattern in ("tokenizer*.json", "special_tokens_map.json", "added_tokens.json", "vocab.*",
                    "merges.txt", "*.model", "*.jinja", "additional_chat_templates/*.jinja"):
        inputs.extend(folder.glob(pattern))
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(set(inputs)) if p.is_file()}


def evaluate_one(folder, dataset, split, identifiers, revisions, limit=None):
    fingerprints = {i: adapter_hash(i) for i in identifiers if (Path(i) / "adapter_config.json").is_file()}
    if not folder.exists():
        with new_output(folder) as staging:
            evaluator.evaluate(dataset, staging, split=split, models=identifiers, limit=limit, revisions=revisions)
            write_json(staging / "adapter_hashes.json", fingerprints)
            config_for(staging, dataset, split, identifiers, limit)
            ids = frozen_ids(dataset, limit)
            for identifier in identifiers:
                verify_summary(staging, identifier, ids)
    cfg = config_for(folder, dataset, split, identifiers, limit)
    assert_fields(cfg, {"models": identifiers}, folder)
    assert_fields(cfg["revisions"], revisions, folder)
    if read_json(folder / "adapter_hashes.json") != fingerprints:
        raise ValueError(f"{folder}: adapter changed after evaluation; use a new results directory")
    ids = frozen_ids(dataset, limit)
    for identifier in identifiers:
        verify_summary(folder, identifier, ids)
    return cfg


def metrics(folder, identifier, model, rank, config=None):
    rows = [r for r in read_csv(folder / "overall.csv") if r["model"] == identifier]
    if len(rows) != 1:
        raise ValueError(f"{folder}: expected one summary for {identifier}")
    summary = dict(model=model, rank=rank, adapter=identifier if rank else "")
    for field in METRICS:
        raw = rows[0][field]
        value = None if raw in ("", "N/A") else float(raw)
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{folder}: non-finite {field}")
        summary[field] = int(value) if value is not None and field.endswith("_n") else value
    for field in COSTS:
        summary[field] = config[field] if config else None
    return summary


def verify_summary(folder, identifier, ids):
    records = list(checked_rows(folder / "per_example.jsonl", identifier, ids).values())
    summary = metrics(folder, identifier, identifier, 0)
    scored = [r["faithfulness"] for r in records if r["faithfulness"] is not None]
    deferrals = [r["deferral_success"] for r in records if r["deferral_success"] is not None]
    if any(r["deferral_success"] is not None and r["response_type"] != "판단 보류" for r in records):
        raise ValueError(f"{folder}: an ineligible item has a deferral score")
    if any(x not in (0, 1) for x in deferrals):
        raise ValueError(f"{folder}: invalid deferral verdict")
    def mean(values):
        return math.fsum(values) / len(values) if values else None
    expected = dict(rouge_l=mean([r["rouge_l"] for r in records]),
                    bertscore_f1=mean([r["bertscore_f1"] for r in records]),
                    faithfulness=mean(scored), faithfulness_n=len(scored),
                    deferral_success_n=sum(deferrals), deferral_scored_n=len(deferrals),
                    deferral_success_rate=mean(deferrals))
    for k, v in expected.items():
        if v == summary[k]:
            continue
        # Older per-example JSONL exports used ten decimal places.
        if v is None or summary[k] is None or not math.isclose(v, summary[k], rel_tol=0, abs_tol=1e-9):
            raise ValueError(f"{folder}: raw rows disagree with {k} for {identifier}")


def same_environment(old, new, base_name, new_id):
    # Frozen records may have no model revision/GPU. Keep missing provenance explicit.
    for package in ("torch", "transformers", "bitsandbytes", "bert-score"):
        assert_fields(new["versions"], {package: old["versions"][package]}, "baseline environment")
    if old.get("gpu") and new.get("gpu") != old["gpu"]:
        raise ValueError(f"GPU differs: {old['gpu']} vs {new.get('gpu')}")
    for a, b in ((base_name, new_id), (evaluator.JUDGE, evaluator.JUDGE)):
        expected = old.get("compute_dtype", {}).get(a)
        if expected and new.get("compute_dtype", {}).get(b) != expected:
            raise ValueError(f"{a}: compute dtype differs")
        values = old.get("revisions", {}).get(a), new.get("revisions", {}).get(b)
        if all(values) and values[0] != values[1]:
            raise ValueError(f"{a}: model revision differs")
    if old.get("bertscore_hash") and new.get("bertscore_hash") and old["bertscore_hash"] != new["bertscore_hash"]:
        raise ValueError("BERTScore encoder hashes differ")


def select(candidates, omissions):
    if any(c["faithfulness"] is None or not c["faithfulness_n"] for c in candidates):
        raise ValueError("All candidates need at least one scored Validation answer; check the evaluation")
    pool = [c for c in candidates if c["faithfulness"] == max(x["faithfulness"] for x in candidates)]
    if len(pool) > 1:
        pool = [c for c in pool if c["deferral_success_n"] == max(x["deferral_success_n"] for x in pool)]
    if len(pool) > 1:
        keys = [(c["model"], c["rank"]) for c in pool]
        missing = [key for key in keys if key not in omissions]
        if missing:
            raise ValueError(f"Exact tie. Review omitted conditions for {missing}; pass --tie-omissions CSV")
        fewest = min(omissions[k] for k in keys)
        pool = [c for c in pool if omissions[c["model"], c["rank"]] == fewest]
    # Only an exact tie after memory is resolved by the prespecified reporting order.
    return min(pool, key=lambda c: (c["peak_gpu_memory_gb"], c["rank"], c["model"]))


def tie_counts(path):
    result = {}
    if path:
        for row in read_csv(path):
            key, count = (row["model"], int(row["rank"])), int(row["omitted_conditions"])
            if key in result or count < 0 or key[0] not in MODELS or key[1] not in RANKS:
                raise ValueError(f"{path}: invalid tie-break row {row}")
            result[key] = count
    return result


def sensitivity(chosen, ranked, eval_root, ids):
    other = max((x for x in ranked if x is not chosen),
                key=lambda x: (x["faithfulness"], x["deferral_success_n"], -x["rank"]))
    def scores(candidate):
        path = eval_root / name(candidate["model"], candidate["rank"]) / "per_example.jsonl"
        return checked_rows(path, candidate["adapter"], ids)
    a, b = scores(chosen), scores(other)
    common = [k for k in ids if a[k]["faithfulness"] is not None and b[k]["faithfulness"] is not None]
    a_mean = math.fsum(a[k]["faithfulness"] for k in common) / len(common) if common else None
    b_mean = math.fsum(b[k]["faithfulness"] for k in common) / len(common) if common else None
    status_counts = Counter((a[k]["faithfulness_status"], b[k]["faithfulness_status"]) for k in ids)
    return {"chosen": chosen["adapter"], "comparator": other["adapter"], "common_scored_ids": len(common),
            "chosen_common_mean": a_mean, "comparator_common_mean": b_mean,
            "mean_chosen_minus_comparator": a_mean - b_mean if common else None,
            "status_counts": [{"chosen": s1, "comparator": s2, "n": n}
                              for (s1, s2), n in sorted(status_counts.items())],
            "discordant_ids": [k for k in ids if a[k]["faithfulness_status"] != b[k]["faithfulness_status"]],
            "common_ids_by_largest_difference": sorted(common, key=lambda k: -abs(a[k]["faithfulness"] -
                                                                                  b[k]["faithfulness"]))}


def preflight_revisions(manifest, data):
    if not manifest.is_file():
        raise ValueError(f"Missing {manifest}; run scripts/check_experiment_inputs.py on the training server first")
    contract = read_json(manifest)
    assert_fields(contract, {"status": "passed"}, manifest)
    for split in ("train", "val", "test"):
        assert_fields(contract["data"][split], {"sha256": sha(data / (split + ".jsonl"))}, manifest)
    revisions = {}
    for model in [*MODELS, evaluator.JUDGE]:
        pin = contract["models"][model]["base_revision"]
        if not isinstance(pin, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", pin):
            raise ValueError(f"{manifest}: missing immutable revision for {model}")
        assert_fields(contract["models"][model], {"tokenizer_revision": pin}, manifest)
        revisions[model] = pin
    return revisions


def eval_revisions(revisions, models):
    pins = {evaluator.JUDGE: revisions[evaluator.JUDGE]}
    for identifier in models:
        adapter = Path(identifier) / "adapter_config.json"
        base = read_json(adapter)["base_model_name_or_path"] if adapter.is_file() else identifier
        pins[identifier] = revisions[base]
    return pins


def baseline_rows(args, split, dataset, models):
    original, target = args.baseline / split, args.results / split / "base"
    ids = frozen_ids(dataset)
    pins = eval_revisions(args.revisions, models)
    archive = config_for(original, dataset, split, models) if original.is_dir() else None
    if archive:
        for model, revision in pins.items():
            prior = archive.get("revisions", {}).get(model)
            if prior and prior != revision:
                raise ValueError(f"{original}: {model} revision differs from preflight")
    original_rows = original / "per_example.jsonl"
    archived_artifacts = ({filename: sha(original / filename)
                           for filename in ("run_config.json", "overall.csv")} if archive else {})
    if archive and original_rows.is_file():
        archived_artifacts["per_example.jsonl"] = sha(original_rows)
    if not target.exists():
        with new_output(target) as staging:
            if "per_example.jsonl" in archived_artifacts:
                staging.mkdir()
                with (staging / "per_example.jsonl").open("w", encoding="utf-8") as output:
                    for model in models:
                        for item in checked_rows(original_rows, model, ids).values():
                            output.write(json.dumps(item, ensure_ascii=False) + "\n")
                for filename in ("overall.csv", "run_config.json"):
                    shutil.copyfile(original / filename, staging / filename)
                kind = "original server rows matched to the frozen items"
            else:
                evaluate_one(staging, dataset, split, models, pins)
                kind = "new same-server baseline run for paired rows"
            current = config_for(staging, dataset, split, models)
            differences = {}
            for model in models:
                verify_summary(staging, model, ids)
                if archive:
                    same_environment(archive, current, model, model)
                    old, new = metrics(original, model, model, 0), metrics(staging, model, model, 0)
                    delta = {k: [old[k], new[k]] for k in METRICS if old[k] != new[k]}
                    if delta:
                        differences[model] = delta
            write_json(staging / "provenance.json",
                       {"kind": kind, "models": models, "archive_files": archived_artifacts,
                        "archive": str(original) if archive else None,
                        "archived_revisions": archive.get("revisions", {}) if archive else {},
                        "differences_from_archived_summary": differences})
    provenance = read_json(target / "provenance.json")
    assert_fields(provenance, {"models": models, "archive_files": archived_artifacts,
                               "archive": str(original) if archive else None}, target)
    current = config_for(target, dataset, split, models)
    if "per_example.jsonl" not in archived_artifacts:
        assert_fields(current["revisions"], pins, target)
    for model in models:
        verify_summary(target, model, ids)
    if provenance["differences_from_archived_summary"]:
        print(f"{target}: the new run differs from archived aggregates. See provenance.json.", file=sys.stderr)
    return target, current


def validate(args):
    dataset, split = args.data / "val.jsonl", args.results / "validation"
    base, base_cfg = baseline_rows(args, "validation", dataset, MODELS)
    rows = [metrics(base, m, m, 0) for m in MODELS]
    candidates = []
    for model, rank in itertools.product(MODELS, RANKS):
        run = args.runs / name(model, rank)
        training = check_train(run, model, rank, args.data, args.revisions[model])
        adapter, out = str(run / "adapter"), split / run.name
        cfg = evaluate_one(out, dataset, "validation", [adapter], eval_revisions(args.revisions, [adapter]))
        same_environment(base_cfg, cfg, model, adapter)
        candidates.append(metrics(out, adapter, model, rank, training))
    rows.extend(candidates)
    write_csv(args.results / "validation.csv", rows, frozen=(args.results / "selection.json").exists())
    omissions = tie_counts(args.tie_omissions)
    by_model, checks = [], []
    ids = frozen_ids(dataset)
    for model in MODELS:
        group = [c for c in candidates if c["model"] == model]
        winner = select(group, omissions)
        by_model.append(winner)
        checks.append(sensitivity(winner, group, split, ids))
    winner = select(by_model, omissions)
    checks.append(sensitivity(winner, by_model, split, ids))
    payload = {"selected": winner, "by_model": by_model, "common_id_sensitivity": checks,
               "validation_sha256": sha(dataset), "summary_sha256": sha(args.results / "validation.csv"),
               "selected_adapter_hashes": adapter_hash(winner["adapter"]),
               "tie_omissions": [{"model": m, "rank": r, "omitted_conditions": n}
                                 for (m, r), n in sorted(omissions.items())],
               "rule": "Faithfulness, successful deferrals, fewer reviewed omissions, lower peak memory, lower rank, model ID",
               "baseline_source": str(base), "revisions": args.revisions}
    manifest = args.results / "selection.json"
    if manifest.exists() and read_json(manifest) != payload:
        raise ValueError("Validation selection changed. Keep this experiment frozen and use a new results directory.")
    write_json(manifest, payload)
    print(f"Selected {winner['model']} rank {winner['rank']}")


def final_test(args):
    dataset = args.data / "test.jsonl"
    selected = read_json(args.results / "selection.json")
    assert_fields(selected, {"revisions": args.revisions, "summary_sha256": sha(args.results / "validation.csv"),
                             "validation_sha256": sha(args.data / "val.jsonl")}, "selection.json")
    row = selected["selected"]
    model, rank = row["model"], row["rank"]
    run = args.runs / name(model, rank)
    adapter = str(run / "adapter")
    cfg = check_train(run, model, rank, args.data, args.revisions[model])
    if model not in MODELS or rank not in RANKS or row["adapter"] != adapter:
        raise ValueError("Selection and training root identify different candidates")
    if adapter_hash(adapter) != selected["selected_adapter_hashes"]:
        raise ValueError("The selected adapter changed after Validation")
    folder = args.results / "test"
    tuned = folder / "tuned"
    tuned_cfg = evaluate_one(tuned, dataset, "test", [adapter], eval_revisions(args.revisions, [adapter]))
    base, base_cfg = baseline_rows(args, "test", dataset, [model])
    same_environment(base_cfg, tuned_cfg, model, adapter)
    provenance = read_json(base / "provenance.json")
    before, after = metrics(base, model, model, 0), metrics(tuned, adapter, model, rank, cfg)
    write_csv(args.results / "test.csv", [before, after], frozen=True)
    print(f"Test finished. Baseline source: {provenance['kind']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "train", "validate", "test"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--preflight", type=Path, default=Path("runs/preflight.json"),
                        help="Passed server manifest from check_experiment_inputs.py with pinned model revisions")
    parser.add_argument("--runs", type=Path, default=Path("runs/seed42"))
    parser.add_argument("--results", type=Path, default=Path("results/experiment"))
    parser.add_argument("--baseline", type=Path, default=Path("results/baseline-server-seed42"),
                        help="Official same-server baseline folder containing validation/ and test/")
    parser.add_argument("--tie-omissions", type=Path, help="Reviewed CSV: model,rank,omitted_conditions")
    args = parser.parse_args()
    args.data, args.runs, args.results, args.baseline = [p.resolve() for p in
                                                         (args.data, args.runs, args.results, args.baseline)]
    args.revisions = preflight_revisions(args.preflight, args.data)
    args.results.mkdir(parents=True, exist_ok=True)
    args.runs.mkdir(parents=True, exist_ok=True)
    # One allocation of this run root at a time, including across different output directories.
    with ExitStack() as locks:
        for folder in sorted({args.runs, args.results}):
            lock = locks.enter_context((folder / ".experiment.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX)
        if args.stage == "smoke":
            ids = []
            for model in MODELS:
                out = args.runs / "smoke" / name(model, 8)
                train_one(out, model, 8, args.data, args.revisions[model], smoke=True)
                ids.append(str(out / "adapter"))
            evaluate_one(args.results / "smoke", args.data / "val.jsonl", "validation", ids,
                         eval_revisions(args.revisions, ids), limit=2)
        elif args.stage == "train":
            for model, rank in itertools.product(MODELS, RANKS):
                train_one(args.runs / name(model, rank), model, rank, args.data, args.revisions[model])
        elif args.stage == "validate":
            validate(args)
        else:
            final_test(args)


if __name__ == "__main__":
    main()
