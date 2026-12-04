"""Run the selected experiment's additional analyses using its recorded model IDs."""
import argparse
import fcntl
import subprocess
import sys
from pathlib import Path

if __package__:
    from . import run_experiment as experiment
else:
    import run_experiment as experiment

ROOT = experiment.ROOT
MANIFEST = "_checkpoint.json"


def run(script, *args, stdout=None):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, args)], check=True, stdout=stdout)


def checkpoint(folder, inputs, required, build, editable=()):
    """Publish one complete step. Preserve annotations and verify all other files on reuse."""
    if folder.exists():
        metadata = experiment.read_json(folder / MANIFEST)
        if metadata["inputs"] != inputs:
            raise ValueError(f"{folder}: inputs changed since this step. Use a new analysis output directory.")
        if not set(required).issubset(metadata["outputs"]):
            raise ValueError(f"{folder}: incomplete step manifest")
        for name, checksum in metadata["outputs"].items():
            path = folder / name
            if not path.is_file() or (name not in editable and experiment.sha(path) != checksum):
                raise ValueError(f"{path}: missing or changed step output")
        return
    if build is None:
        raise ValueError(f"{folder} is missing. Complete automatic and prepare-review, then finish the reviewer forms.")
    with experiment.new_output(folder) as target:
        build(target)
        paths = {p.relative_to(target).as_posix(): experiment.sha(p) for p in target.rglob("*") if p.is_file()}
        if not set(required).issubset(paths) or MANIFEST in paths:
            raise ValueError(f"{folder}: step did not produce its expected files")
        experiment.write_json(target / MANIFEST, {"inputs": inputs, "outputs": paths})


def frozen_selection(args):
    selected = experiment.read_json(args.results / "selection.json")
    val = args.data / "val.jsonl"
    experiment.assert_fields(selected, {"summary_sha256": experiment.sha(args.results / "validation.csv"),
                                        "validation_sha256": experiment.sha(val)}, "selection.json")
    row = selected["selected"]
    model, rank, adapter = row["model"], row["rank"], row["adapter"]
    if model not in experiment.MODELS or rank not in experiment.RANKS:
        raise ValueError("Selection is outside the six planned candidates")
    directory = Path(adapter)
    if directory.resolve() != (args.runs / experiment.name(model, rank) / "adapter").resolve():
        raise ValueError("Selected adapter path differs from --runs")
    if experiment.adapter_hash(adapter) != selected["selected_adapter_hashes"]:
        raise ValueError("Selected adapter has changed since Validation")
    test_csv = args.results / "test.csv"
    summary = experiment.read_csv(test_csv)
    if len(summary) != 2 or {(r["model"], int(r["rank"]), r["adapter"]) for r in summary} != {
            (model, 0, ""), (model, rank, adapter)}:
        raise ValueError("Test summary must contain the locked base model and its selected adapter")
    before = args.results / "test/base/per_example.jsonl"
    after = args.results / "test/tuned/per_example.jsonl"
    before_cfg = experiment.config_for(before.parent, args.data / "test.jsonl", "test", [model])
    tuned_cfg = experiment.config_for(after.parent, args.data / "test.jsonl", "test", [adapter])
    experiment.same_environment(before_cfg, tuned_cfg, model, adapter)
    revisions = experiment.preflight_revisions(args.preflight, args.data)
    experiment.assert_fields(selected, {"revisions": revisions}, "selection.json")
    revision = revisions[model]
    trained = experiment.read_json(directory.parent / "train_config.json")
    if any(revision != r for r in (trained["base_revision"], trained["tokenizer_revision"], tuned_cfg["revisions"][adapter])):
        raise ValueError("Preflight, selection, training and Test must agree on the base revision")
    ids = experiment.frozen_ids(args.data / "test.jsonl")
    for output, identifier in ((before.parent, model), (after.parent, adapter)):
        experiment.verify_summary(output, identifier, ids)
        expected_rank = 0 if identifier == model else rank
        measured = experiment.metrics(output, identifier, model, expected_rank, trained if expected_rank else None)
        summary_row = next(r for r in summary if int(r["rank"]) == expected_rank)
        for metric in experiment.METRICS:
            recorded = None if summary_row[metric] == "" else float(summary_row[metric])
            if measured[metric] != recorded:
                raise ValueError(f"{test_csv}: {metric} disagrees with {output}")
    return model, adapter, revision, {"selection": experiment.sha(args.results / "selection.json"),
                                      "test_summary": experiment.sha(test_csv),
                                      "test": experiment.sha(args.data / "test.jsonl"),
                                      "before": experiment.sha(before), "after": experiment.sha(after)}


def validated_adapter(args, model, rank):
    label = experiment.name(model, rank)
    path = str((args.runs / label / "adapter").resolve())
    recorded = experiment.read_json(args.results / "validation" / label / "adapter_hashes.json")
    digest = experiment.adapter_hash(path)
    if not digest or recorded.get(path) != digest:
        raise ValueError(f"{label}: adapter weights differ from the Validation evaluation")
    return path, digest


def pipeline(args):
    model, adapter, revision, inputs = frozen_selection(args)
    val = args.data / "val.jsonl"
    test = args.data / "test.jsonl"
    before = args.results / "test/base/per_example.jsonl"
    after = args.results / "test/tuned/per_example.jsonl"
    pair = ("--before", before, "--before-model", model, "--after", after, "--after-model", adapter)

    def step(name, extra, required, action, editable=()):
        checkpoint(args.out / name, {**inputs, **extra}, required,
                   None if args.stage == "finish-review" and name not in {"report", "behavior-scores", "triplets-scores", "evidence-swap-scores"}
                   else action, editable)

    def diagnostic(prefix, frozen, spec, candidates, review_name):
        manifest = frozen / "manifest.json"
        experiment.assert_fields(experiment.read_json(manifest), {
            "spec_sha256": experiment.sha(spec), "validation_sha256": experiment.sha(val),
            "eval_sha256": experiment.sha(frozen / "eval.jsonl"),
            "rubric_sha256": experiment.sha(frozen / "rubric.json")}, frozen)
        case_inputs = {"triplets": experiment.sha(manifest), "revision": revision}
        checksums, generated = {}, []
        for stage, identifier, digest in candidates:
            step_name = f"{prefix}-{stage}"
            candidate_inputs = {**case_inputs, "adapter": digest} if digest else case_inputs
            step(step_name, candidate_inputs, ["predictions.jsonl", "run_config.json"], lambda out:
                 run("generate_triplet_answers.py", "--frozen", frozen, "--validation", val, "--spec", spec,
                     "--model", identifier, "--revision", revision, "--out", out))
            path = args.out / step_name / "predictions.jsonl"
            checksums[stage] = experiment.sha(path)
            generated.append((stage, path, identifier))
        flags = []
        for stage, path, identifier in generated:
            if stage in {"before", "after"}:
                flags.extend((f"--{stage}", path, f"--{stage}-model", identifier))
            else:
                flags.extend(("--candidate", stage, path, identifier))
        step(review_name, {**case_inputs, "predictions": checksums}, ["annotations.jsonl", "private_key.json"],
             lambda out: run("analyze_triplets.py", "review", "--frozen", frozen, *flags, "--out", out),
             ["annotations.jsonl"])

    if args.stage in {"automatic", "finish-review"}:
        def paired(out):
            out.mkdir()
            with (out / "paired_faithfulness.json").open("w", encoding="utf-8") as file:
                run("paired_faithfulness.py", "--left", before, "--left-model", model,
                    "--right", after, "--right-model", adapter, stdout=file)
            run("response_behavior.py", "transitions", "--dataset", test, *pair, "--out", out / "deferral.json")
        step("paired", {}, ["paired_faithfulness.json", "deferral.json"], paired)
        step("split-lengths", {}, ["split_lengths.csv"], lambda out:
             run("compare_split_lengths.py", "--validation", val, "--test", test, "--out", out / "split_lengths.csv"))
        versions = {experiment.name(candidate, rank): validated_adapter(args, candidate, rank)[1]
                    for candidate in experiment.MODELS for rank in experiment.RANKS}
        step("spectrum", {"all_weights": versions}, ["summary.csv", "layers.csv"], lambda out:
             run("analyze_adapters.py", "spectrum", "--runs", args.runs, "--validation-csv",
                 args.results / "validation.csv", "--out", out))
        step("scale", {}, ["scale.csv"], lambda out:
             run("analyze_adapters.py", "scale", "--adapter", adapter, "--validation", val, "--out", out))
        train = args.data / "train.jsonl"
        step("inference", {"validation": experiment.sha(val), "train": experiment.sha(train)},
             ["inference.csv", "per_example.jsonl", "run_config.json"],
             lambda out: run("benchmark_inference.py", "--base", model, "--adapter", adapter,
                             "--revision", revision, "--validation", val, "--train", train, "--out", out))


    if args.stage in {"prepare-review", "finish-review"}:
        step("behavior-review", {}, ["key.json", "review.csv"], lambda out:
             run("response_behavior.py", "prepare", "--dataset", test, *pair, "--out", out), ["review.csv"])
        triplet_spec = args.data / "validation_triplet_specs.json"
        rank_candidates = [("before", model, None), ("after", adapter, None)]
        selected_rank = experiment.read_json(args.results / "selection.json")["selected"]["rank"]
        for rank in experiment.RANKS:
            if rank != selected_rank:
                path, digest = validated_adapter(args, model, rank)
                rank_candidates.append((f"r{rank}", path, digest))
        diagnostic("triplet", args.frozen, triplet_spec, rank_candidates, "triplet-rank-review")

        swap_spec = ROOT / "scripts/freeze_evidence_swap.py"
        swap_files = ["manifest.json", "eval.jsonl", "rubric.json"]
        step("evidence-swap-cases", {"validation": experiment.sha(val), "spec": experiment.sha(swap_spec)},
             swap_files, lambda out: run(swap_spec.name, "--validation", val, "--out", out))
        diagnostic("evidence-swap", args.out / "evidence-swap-cases", swap_spec,
                   rank_candidates[:2], "evidence-swap-review")

    if args.stage == "finish-review":
        behaviors = args.out / "behavior-review"
        key, review = behaviors / "key.json", behaviors / "review.csv"
        step("behavior-scores", {p.name: experiment.sha(p) for p in (key, review)}, ["confusion.csv"],
             lambda out: run("response_behavior.py", "summarize", "--key", key, "--review", review,
                             "--out", out / "confusion.csv"))
        for folder, name in (("triplet-rank-review", "triplets"), ("evidence-swap-review", "evidence-swap")):
            review_dir = args.out / folder
            checksums = {name: experiment.sha(review_dir / name)
                         for name in ("annotations.jsonl", "private_key.json")}
            step(name + "-scores", checksums, [name + ".json"],
                 lambda out: run("analyze_triplets.py", "summarize", "--review", review_dir,
                                 "--out", out / (name + ".json")))
        report_inputs = [args.out / name for name in ("spectrum/summary.csv", "scale/scale.csv", "behavior-scores/confusion.csv")]
        step("report", {"report_inputs": [experiment.sha(p) for p in report_inputs]},
             ["validation_scores.csv", "test_scores.csv", "behavior_before_after.png", "adapter_scale_loss.png"],
             lambda out: run("report_experiment.py", "--validation", args.results / "validation.csv",
                             "--test", args.results / "test.csv", "--spectrum", report_inputs[0],
                             "--scale", report_inputs[1], "--confusion", report_inputs[2], "--out", out))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("automatic", "prepare-review", "finish-review"))
    for option, default in (("results", "results/experiment"), ("runs", "runs/seed42"), ("data", "data"),
                            ("out", "results/analysis"), ("frozen", "runs/triplets"),
                            ("preflight", "runs/preflight.json")):
        parser.add_argument("--" + option, type=Path, default=Path(default))
    args = parser.parse_args()
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        with (args.out / ".analysis.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            pipeline(args)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(f"{args.stage} complete: {args.out}")
    if args.stage == "prepare-review":
        print(f"Reviewer file: {args.out}/behavior-review/review.csv")
        for folder in ("triplet-rank-review", "evidence-swap-review"):
            print(f"Reviewer file: {args.out}/{folder}/annotations.jsonl")


if __name__ == "__main__":
    main()
