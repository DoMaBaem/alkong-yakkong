"""Measure single-GPU generation on Validation before and after LoRA."""
import argparse
import csv
from pathlib import Path
from statistics import mean, quantiles
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import baseline_eval as baseline
from scripts.analyze_triplets import dump, file_hash, new_directory
from scripts.generate_triplet_answers import adapter_info, initialize_seed

BUDGET = 256
WARMUP = 5


class TokenTiming:
    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.prompt_pending = True
        self.first = None
        self.last = None

    def put(self, tokens):
        # Transformers sends the entire input prompt in the first callback.
        if self.prompt_pending:
            self.prompt_pending = False
        else:
            self.last = self.clock()
            if self.first is None:
                self.first = self.last

    def end(self):
        pass


def summarize(rows):
    first = quantiles([row["first_token_ms"] for row in rows], n=100, method="inclusive")
    total = quantiles([row["total_ms"] for row in rows], n=100, method="inclusive")
    decoded = sum(row["output_tokens"] - 1 for row in rows)
    decode_seconds = sum(row["after_first_ms"] for row in rows if row["output_tokens"] > 1) / 1000
    return dict(first_token_p50_ms=first[49], first_token_p95_ms=first[94],
                total_p50_ms=total[49], total_p95_ms=total[94],
                decode_tokens_per_second=decoded / decode_seconds if decode_seconds else None,
                mean_output_tokens=mean(row["output_tokens"] for row in rows))


def inputs(generator, row):
    payload = {"question": row["question"], "evidence": row["evidence"] or "제공된 근거 없음"}
    return generator.prepare_inputs(baseline.ANSWER_PROMPT, payload)


def measure(identifier, revision, expected_base, validation, warmup):
    initialize_seed(baseline.DEFAULT_SEED)
    generator = baseline.Generator(identifier, revision=revision)
    if generator.revision != revision or generator.base_model_name != expected_base:
        raise ValueError(f"{identifier}: loaded model or revision differs from the request")
    cuda = generator.torch.cuda
    device = "cuda:0"
    for row in warmup:
        generator.generate_tokens(inputs(generator, row), BUDGET)
    cuda.synchronize(device)
    cuda.reset_peak_memory_stats(device)
    rows = []
    for row in validation:
        prepared = inputs(generator, row)
        timer = TokenTiming()
        cuda.synchronize(device)
        started = perf_counter()
        output = generator.generate_tokens(prepared, BUDGET, streamer=timer)
        # The callback receives CPU token IDs. The last callback includes EOS.
        cuda.synchronize(device)
        if timer.first is None or not output.numel():
            raise ValueError(f"{row['id']}: generation did not emit a token")
        rows.append(dict(id=row["id"], model=identifier, output_tokens=output.numel(),
                         first_token_ms=1000 * (timer.first - started),
                         total_ms=1000 * (timer.last - started),
                         after_first_ms=1000 * (timer.last - timer.first)))
        del output, prepared
    peak = cuda.max_memory_allocated(device) / 1024**3
    return rows, dict(model=identifier, samples=len(rows), **summarize(rows),
                      peak_allocated_gib=peak, gpu=cuda.get_device_name(device), dtype=generator.dtype)


def benchmark(args):
    validation = baseline.load_data(args.validation)
    if len(validation) < 2:
        raise ValueError("At least two Validation questions are needed for latency percentiles")
    questions = {row["question"] for row in validation}
    warmup = [row for row in baseline.load_data(args.train) if row["question"] not in questions][:WARMUP]
    if len(warmup) != WARMUP:
        raise ValueError("Five separate warm-up questions are required")
    adapter_base, hashes = adapter_info(args.adapter, args.revision)
    if adapter_base != args.base or not hashes:
        raise ValueError("The selected adapter must belong to the base model")
    from torch import cuda
    with new_directory(args.out) as dest:
        items, summaries = [], []
        for stage, identifier in (("before", args.base), ("after", args.adapter)):
            cuda.empty_cache()
            rows, summary = measure(identifier, args.revision, args.base, validation, warmup)
            items.extend(dict(row, stage=stage) for row in rows)
            summaries.append(dict(summary, stage=stage))
        dump(dest / "per_example.jsonl", items, jsonl=True)
        with (dest / "inference.csv").open("x", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=summaries[0].keys())
            writer.writeheader()
            writer.writerows(summaries)
        dump(dest / "run_config.json", dict(
            revision=args.revision, seed=baseline.DEFAULT_SEED, decoding="greedy", quantization="4-bit NF4",
            max_new_tokens=BUDGET, batch_size=1, validation_sha256=file_hash(args.validation),
            train_sha256=file_hash(args.train), warmup_ids=[row["id"] for row in warmup], adapter_hashes=hashes,
            timing="generation start after input transfer to first/last CPU token callback",
            percentiles="linear interpolation", memory="peak CUDA allocated bytes including live weights"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("validation", "train", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("base", "adapter", "revision"):
        parser.add_argument("--" + option, required=True)
    args = parser.parse_args()
    try:
        benchmark(args)
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
