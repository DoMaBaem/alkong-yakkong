"""Audit the frozen data and candidate tokenizers without loading model weights.

    python scripts/check_experiment_inputs.py --data data --out runs/preflight.json

Use --baseline DIR to check server package versions and apply available snapshot pins.
The JSON contains per-split digests, repository commits, mask/length checks and
offending row IDs. A failed preflight exits nonzero and records status "failed".
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_eval import ANSWER_PROMPT, JUDGE, MODELS, load_data
from scripts.train_lora import encode, user_payload

MAX_LEN = 1024
FULL_SHA = re.compile(r"[0-9a-f]{40}")
SPLITS = ("train", "val", "test")


def read_baseline_pins(directory, report):
    packages = ("torch", "transformers", "bitsandbytes", "bert-score")
    installed = {}
    for name in packages:
        try:
            installed[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            installed[name] = None
    archive = dict(directory=str(directory), installed=installed, splits={})
    report["baseline"] = archive
    pins, mismatches = {}, []
    for split in ("validation", "test"):
        path = directory / split / "run_config.json"
        if not path.is_file():
            continue
        config = json.loads(path.read_text(encoding="utf-8-sig"))
        versions = {name: config.get("versions", {}).get(name) for name in packages}
        info = dict(versions=versions, missing_revision_ids=[])
        archive["splits"][split] = info
        current_data = report["data"]["val" if split == "validation" else "test"]["sha256"]
        if config.get("dataset_sha256") != current_data:
            mismatches.append(f"{split}: archive dataset SHA-256 differs from the requested data")
        for name, expected in versions.items():
            if not expected or installed[name] != expected:
                mismatches.append(f"{split}: {name} archive={expected!r} installed={installed[name]!r}")
        for model in [*MODELS, JUDGE]:
            sha = config.get("revisions", {}).get(model)
            if sha is None:
                info["missing_revision_ids"].append(model)
            elif not isinstance(sha, str) or not FULL_SHA.fullmatch(sha):
                raise ValueError(f"{path}: invalid recorded revision for {model}: {sha!r}")
            elif model in pins and pins[model] != sha:
                raise ValueError(f"{path}: conflicting revisions for {model}")
            else:
                pins[model] = sha
    if not archive["splits"]:
        raise ValueError(f"{directory}: expected validation/run_config.json or test/run_config.json")
    if mismatches:
        raise ValueError("Server baseline mismatch:\n" + "\n".join(mismatches))
    return pins


def resolve_tokenizer(model, requested):
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    config_file = Path(hf_hub_download(model, filename="config.json", revision=requested))
    # The Hub's returned path is snapshots/<commit>/config.json; resolving
    # symlinks would instead give a content blob, not the repository commit.
    sha = config_file.parent.name
    if config_file.parent.parent.name != "snapshots" or not FULL_SHA.fullmatch(sha):
        raise ValueError(f"{model}: could not resolve a snapshot commit for {config_file}")
    if requested is not None and sha != requested:
        raise ValueError(f"{model}: requested {requested}, resolved {sha}")
    tokenizer = AutoTokenizer.from_pretrained(model, revision=sha)
    reported = tokenizer.init_kwargs.get("_commit_hash")
    if reported and reported != sha:
        raise ValueError(f"{model}: tokenizer revision {reported} differs from {sha}")
    return sha, tokenizer


def audit_rows(tokenizer, rows, model, max_len=MAX_LEN):
    qwen = "qwen3.5" in model.lower()
    options = {"enable_thinking": False} if qwen else {}
    max_tokens = 0
    fallback_ids, issues = [], []
    for row in rows:
        try:
            # Bypass only the trainer's final length guard so every overlong
            # item can be reported alongside its original token count.
            item, matched, text = encode(tokenizer, row, qwen, sys.maxsize)
            ids, labels = item["input_ids"], item["labels"]
            length = len(ids)
            max_tokens = max(max_tokens, length)
            if length > max_len:
                issues.append(dict(id=row["id"], error="sequence_too_long", tokens=length, limit=max_len))
            if not matched:
                fallback_ids.append(row["id"])

            payload = user_payload(row)
            messages = [{"role": "system", "content": ANSWER_PROMPT}, {"role": "user", "content": payload}]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **options)
            if ANSWER_PROMPT not in prompt or payload not in prompt or not text.startswith(prompt):
                raise ValueError("Training prompt does not contain the complete instruction, question and evidence")
            completion = text[len(prompt):]
            if row["reference"] not in completion:
                raise ValueError("Training completion does not contain the entire reference")
            # Generation uses the tokenized chat template. Independently
            # tokenize the entire completion with truncation explicitly off.
            p_ids = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True,
                                                  add_generation_prompt=True, **options)["input_ids"]
            c_ids = tokenizer(completion, add_special_tokens=False, truncation=False)["input_ids"]
            if not p_ids or not c_ids or ids != p_ids + c_ids or labels != [-100] * len(p_ids) + c_ids:
                raise ValueError("Input IDs or response-only loss mask differ from the full prompt and completion")
        except (KeyError, TypeError, ValueError, RuntimeError) as error:
            issues.append(dict(id=row["id"], error=str(error)))
    return dict(n=len(rows), max_full_tokens=max_tokens, template_fallback_ids=fallback_ids, issues=issues)


def inspect(data, baseline, report):
    paths = {split: data / f"{split}.jsonl" for split in SPLITS}
    for split, path in paths.items():
        report["data"][split] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    proc = subprocess.run([sys.executable, ROOT / "scripts/validate_dataset.py", data],
                          capture_output=True, text=True)
    report["dataset_validation"] = dict(exit_code=proc.returncode, output=(proc.stdout + proc.stderr).strip())
    if proc.returncode:
        raise ValueError("Dataset validation failed:\n" + report["dataset_validation"]["output"])
    rows = {split: load_data(paths[split]) for split in ("train", "val")}
    pins = read_baseline_pins(baseline, report) if baseline else {}
    for model in [*MODELS, JUDGE]:
        sha, tokenizer = resolve_tokenizer(model, pins.get(model))
        model_info = dict(base_revision=sha, tokenizer_revision=sha,
                          revision_source="baseline_archive" if model in pins else "current_hub_snapshot")
        report["models"][model] = model_info
        if model in MODELS:
            model_info["splits"] = {split: audit_rows(tokenizer, items, model) for split, items in rows.items()}
            for split, audit in model_info["splits"].items():
                for issue in audit["issues"]:
                    report["errors"].append(f"{model} {split} {issue['id']}: {issue['error']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="Match recorded server package versions and reuse any recorded repository commits")
    args = parser.parse_args()
    report = dict(status="failed", max_len=MAX_LEN, data={}, models={}, errors=[])
    try:
        inspect(args.data, args.baseline, report)
    except Exception as error:
        # Hub/network, template and dataset errors also leave an auditable
        # failed manifest; the runner accepts only an explicit passed status.
        report["errors"].append(str(error))
    if not report["errors"]:
        report["status"] = "passed"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, encoding="utf-8", delete=False) as temp:
        json.dump(report, temp, ensure_ascii=False, indent=2)
        temp.write("\n")
    os.replace(temp.name, args.out)
    print(f"{report['status']}: {args.out}")
    if report["errors"]:
        for message in report["errors"]:
            print(message, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
