"""Generate answers for the frozen Validation diagnostics using the selected model's pinned revision."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import baseline_eval as baseline
from scripts.analyze_triplets import dump, file_hash, new_directory


def frozen_inputs(args):
    manifest = json.loads((args.frozen / "manifest.json").read_text(encoding="utf-8"))
    files = {"validation_sha256": args.validation, "spec_sha256": args.spec,
             "eval_sha256": args.frozen / "eval.jsonl", "rubric_sha256": args.frozen / "rubric.json"}
    for key, path in files.items():
        if manifest[key] != file_hash(path):
            raise ValueError(f"Frozen input fingerprint changed: {path}")
    cases = baseline.load_data(files["eval_sha256"])
    width = 2 if manifest.get("diagnostic") == "evidence_swap" else 3
    if len(cases) != manifest["item_count"] or len(cases) != width * manifest["set_count"]:
        raise ValueError("Frozen cases do not match the recorded set count")
    return manifest, cases


def adapter_info(name, sha):
    if name in baseline.MODELS:
        return name, {}
    folder = Path(name)
    cfg_path = folder / "adapter_config.json"
    if not cfg_path.is_file():
        raise ValueError("Expected a project base model ID or a local LoRA adapter directory")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = config["base_model_name_or_path"]
    if config.get("peft_type") != "LORA" or base not in baseline.MODELS:
        raise ValueError("This adapter does not belong to a project candidate")
    if config.get("revision") and config["revision"] != sha:
        raise ValueError("Adapter configuration and requested revision disagree")
    weights = next((p for p in (folder / "adapter_model.safetensors", folder / "adapter_model.bin")
                    if p.is_file() and p.stat().st_size), None)
    if weights is None:
        raise ValueError(f"Missing adapter weights: {folder}")
    h = hashlib.sha256()
    with weights.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return base, {cfg_path.name: file_hash(cfg_path), weights.name: h.hexdigest()}


def initialize_seed(seed):
    from transformers import set_seed
    set_seed(seed)


def generate(args):
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise ValueError("Use the 40-character HF commit SHA from the experiment manifest")
    manifest, items = frozen_inputs(args)
    base, adapter_hashes = adapter_info(args.model, args.revision)
    with new_directory(args.out) as dest:
        initialize_seed(baseline.DEFAULT_SEED)
        generator = baseline.Generator(args.model, revision=args.revision)
        if generator.revision != args.revision or generator.base_model_name != base:
            raise ValueError("Loaded model or revision differs from the request")
        predictions = []
        for item in items:
            payload = {"question": item["question"], "evidence": item["evidence"] or "제공된 근거 없음"}
            answer, capped = generator(baseline.ANSWER_PROMPT, payload, 256)
            predictions.append(dict(item, model=args.model, prediction=answer, capped=capped, empty=not answer))
        dump(dest / "predictions.jsonl", predictions, jsonl=True)
        dump(dest / "run_config.json", dict(
            model=args.model, base_model=base, revision=generator.revision, revisions={args.model: generator.revision},
            adapter_hashes=adapter_hashes, split="validation_evidence_swap" if manifest.get("diagnostic") == "evidence_swap"
            else "validation_triplets", sample_count=len(items),
            seed=baseline.DEFAULT_SEED, answer_prompt=baseline.ANSWER_PROMPT, max_new_tokens=256,
            decoding="greedy", quantization="4-bit NF4", compute_dtype=generator.dtype,
            frozen=manifest, predictions_sha256=file_hash(dest / "predictions.jsonl")))
    print(f"Wrote {len(items)} generated answers to {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--validation", type=Path, default=ROOT / "data/val.jsonl")
    p.add_argument("--spec", type=Path, default=ROOT / "data/validation_triplet_specs.json")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--out", type=Path, required=True)
    try:
        generate(p.parse_args())
    except (KeyError, ValueError, OSError) as exc:
        p.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
