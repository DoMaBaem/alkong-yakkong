#!/usr/bin/env python3
"""Measure adapter spectra across ranks and response-token CE across adapter strengths."""
import argparse
import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_eval import Generator, MODELS, load_data
from scripts.train_lora import encode

RANKS = (8, 16, 32)
STRENGTHS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Match saved PEFT state-dict names. The language tower in Qwen3.5 has an
# extra prefix, so the layer suffix rather than the model prefix is matched.
FACTOR = re.compile(r"(?:^|\.)(layers\.\d+\.(?:mlp\.down_proj|feed_forward\.w2))\.lora_([AB])\.weight$")


def spectral_metrics(a, b, multiplier):
    """Calculate the spectrum of (alpha/r)*B@A without forming a dense base-sized matrix."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise ValueError(f"Incompatible LoRA A/B shapes: {a.shape} and {b.shape}")
    if not np.any(a) or not np.any(b) or multiplier == 0:
        return None, None
    a, b = a.astype(np.float64), b.astype(np.float64)
    # The outer Q factors have orthonormal columns and leave nonzero singular values unchanged.
    r_b = np.linalg.qr(b, mode="r")
    r_a = np.linalg.qr(a.T, mode="r")
    singular = np.linalg.svd(multiplier * (r_b @ r_a.T), compute_uv=False)
    if not np.isfinite(singular).all():
        raise ValueError("Nonfinite singular value")
    product_bound = abs(multiplier) * np.linalg.norm(r_b) * np.linalg.norm(r_a)
    if singular[0] <= np.finfo(float).eps * a.shape[0] * product_bound:
        # Nonzero factors may cancel exactly. Verify near-zero candidates in small blocks.
        if not any(np.any(b[i:i + 16] @ a) for i in range(0, len(b), 16)):
            return None, None
    scaled_energy = np.square(singular / singular[0])
    p = scaled_energy / scaled_energy.sum()
    k90 = int(np.searchsorted(np.cumsum(p), 0.9 - 4 * np.finfo(float).eps)) + 1
    positive = p[p > 0]
    entropy = float(-(positive * np.log(positive)).sum())
    return k90, entropy


def saved_layers(adapter, model_id, rank):
    from safetensors import safe_open

    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config["base_model_name_or_path"] != model_id or config["r"] != rank:
        raise ValueError(f"{adapter}: unexpected base model or rank")
    if config.get("use_dora") or config.get("use_rslora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError(f"{adapter}: the experiment requires uniform, standard LoRA")
    multiplier = config["lora_alpha"] / rank
    values = {}
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        factors = {}
        for key in weights.keys():
            if re.search(r"(?:^|\.)(?:vision[^.]*|visual)(?:\.|$)", key):
                continue
            found = FACTOR.search(key)
            if found:
                module = key[:key.rindex(".lora_")]
                factors.setdefault(module, {})[found.group(2)] = key
        if not factors:
            raise ValueError(f"{adapter}: no text FFN output projection LoRA factors found")
        for module, pair in sorted(factors.items()):
            if set(pair) != {"A", "B"}:
                raise ValueError(f"{adapter}: incomplete A/B pair for {module}")
            a, b = [weights.get_tensor(pair[side]).float().numpy() for side in ("A", "B")]
            if a.shape[0] != rank or b.shape[1] != rank:
                raise ValueError(f"{adapter}: observed rank differs from {rank} for {module}")
            values[module] = (*spectral_metrics(a, b, multiplier), a.shape[1], b.shape[0])
    return values


def validation_scores(path):
    if path is None:
        return {}
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["rank"] not in {str(r) for r in RANKS}:
                continue
            key = row["model"], int(row["rank"])
            if key in scores:
                raise ValueError(f"{path}: multiple Validation records for {key}")
            scores[key] = row["faithfulness"], row["faithfulness_n"]
    expected = {(model, rank) for model in MODELS for rank in RANKS}
    if scores.keys() != expected:
        raise ValueError(f"{path}: expected one Validation row for each of the six model/rank combinations")
    return scores


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def spectrum(args, directory):
    scores = validation_scores(args.validation_csv)
    layers, summary = [], []
    for model_id in MODELS:
        expected_shapes = None
        for rank in RANKS:
            adapter = args.runs / f"{model_id.split('/')[-1]}-r{rank}" / "adapter"
            values = saved_layers(adapter, model_id, rank)
            shapes = {name: item[2:] for name, item in values.items()}
            if expected_shapes is not None and shapes != expected_shapes:
                raise ValueError(f"{adapter}: text FFN layer names or projection dimensions differ across ranks")
            expected_shapes = shapes
            for name, (k90, entropy, input_dim, output_dim) in values.items():
                layers.append(dict(model=model_id, rank=rank, module=name, input_dim=input_dim,
                                   output_dim=output_dim, k90=k90, spectral_entropy=entropy))
            valid = [item for item in values.values() if item[0] is not None]
            faith, n = scores.get((model_id, rank), (None, None))
            summary.append(dict(model=model_id, rank=rank, total_layers=len(values), nonzero_layers=len(valid),
                                k90_median=median(item[0] for item in valid) if valid else None,
                                spectral_entropy_median=median(item[1] for item in valid) if valid else None,
                                faithfulness=faith, faithfulness_n=n))
    write_csv(directory / "layers.csv", layers)
    write_csv(directory / "summary.csv", summary)


def reference_tokens(tokenizer, row, is_qwen, max_len):
    # Use precisely the training generation prompt but score only the literal human reference:
    # the training completion can also contain chat delimiters, EOS and a trailing newline.
    encoded, _, _ = encode(tokenizer, row, is_qwen, max_len)
    prompt_len = encoded["labels"].count(-100)  # unpadded training encoding masks only the prompt
    answer = tokenizer(row["reference"], add_special_tokens=False)["input_ids"]
    ids = encoded["input_ids"][:prompt_len] + answer
    if not prompt_len or not answer or len(ids) > max_len:
        raise ValueError(f"{row['id']}: invalid prompt or target length")
    return ids, prompt_len


def response_loss(model, examples, device):
    import torch
    import torch.nn.functional as functional

    total_nll, count = 0.0, 0
    with torch.inference_mode():
        for ids, first_target in examples:
            inputs = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False).logits
            # logits at t-1 predict the target at t. Chunk the float32 softmax for large vocabularies.
            for start in range(first_target, len(ids), 32):
                stop = min(start + 32, len(ids))
                predictions = logits[0, start - 1:stop - 1].float()
                total_nll += functional.cross_entropy(predictions, inputs[0, start:stop], reduction="sum").item()
            count += len(ids) - first_target
            del logits, predictions
    if not count or not math.isfinite(total_nll):
        raise ValueError("The evaluation produced no target tokens or a nonfinite loss")
    return total_nll, count


def scale(args, directory):
    from peft.helpers import rescale_adapter_scale
    from transformers import set_seed

    adapter = args.adapter.resolve()
    training = json.loads((adapter.parent / "train_config.json").read_text(encoding="utf-8"))
    val_hash = hashlib.sha256(args.validation.read_bytes()).hexdigest()
    if val_hash != training["data"]["val_sha256"]:
        raise ValueError("Validation data differs from the training run; pass its original Validation JSONL")
    if args.limit is None and training["data"].get("limit") is not None:
        raise ValueError("A subset-trained checkpoint may only be used with an explicit smoke-test --limit")
    if training["method"] != "QLoRA (4-bit NF4)":
        raise ValueError("Use the 4-bit NF4 checkpoint from the planned QLoRA experiment")
    set_seed(training["hyperparameters"]["seed"])
    rows = load_data(args.validation)
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        rows = rows[:args.limit]
    elif len(rows) != 100 or len(rows) != training["data"]["val_n"]:
        raise ValueError("The planned strength sweep requires 100 Validation rows")
    generator = Generator(str(adapter))
    model = generator.model.eval()
    examples = [reference_tokens(generator.tokenizer, row, generator.is_qwen35, training["hyperparameters"]["max_len"])
                for row in rows]
    zero_loss = None
    result = []
    for strength in STRENGTHS:
        adjustment = model.disable_adapter() if strength == 0 else rescale_adapter_scale(model, strength)
        with adjustment:
            nll, count = response_loss(model, examples, "cuda:0")
        loss = nll / count
        if zero_loss is None:
            zero_loss = loss
        result.append(dict(model=training["model"], rank=training["hyperparameters"]["lora_rank"],
                           adapter=str(adapter), validation_sha256=val_hash, **{"lambda": strength},
                           n_items=len(examples), target_tokens=count, summed_nll=nll,
                           validation_loss=loss, delta_loss_vs_base=loss - zero_loss))
    write_csv(directory / "scale.csv", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ranks = commands.add_parser("spectrum", help="CPU spectra for the six trained adapters")
    ranks.add_argument("--runs", type=Path, default=ROOT / "runs/seed42")
    ranks.add_argument("--validation-csv", type=Path, help="Validation summary with model/rank/faithfulness/faithfulness_n")
    strength = commands.add_parser("scale", help="GPU Validation loss for the selected adapter at five strengths")
    strength.add_argument("--adapter", type=Path, required=True)
    strength.add_argument("--validation", type=Path, default=ROOT / "data/val.jsonl")
    strength.add_argument("--limit", type=int, help="smoke test only; omit for reported results")
    for command in (ranks, strength):
        command.add_argument("--out", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "complete"
        stage.mkdir()
        if args.command == "spectrum":
            spectrum(args, stage)
        else:
            scale(args, stage)
        stage.rename(args.out)


if __name__ == "__main__":
    main()
