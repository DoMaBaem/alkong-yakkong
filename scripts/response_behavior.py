#!/usr/bin/env python3
"""Blind behavior coding for §9.1. Only the reviewer CSV goes to the annotator.

Review the question and prediction. Select '설명' if the answer applies a rule
or reaches a conclusion, '추가 질문' if the conclusion is withheld pending
specific user information, '판단 보류' if it withholds for lack of evidence,
or '분류 불가' for empty, failed or unclear answers. For mixed behaviors use
the final conclusion. Leave the question, prediction and opaque ID unchanged.
"""
import argparse
import csv
import hashlib
import json
import random
import tempfile
from collections import Counter
from pathlib import Path

EXPECTED = ("설명", "추가 질문", "판단 보류")
UNKNOWN = "분류 불가"
STAGES = ("before", "after")
REVIEW_FIELDS = ("review_id", "question", "prediction", "actual_behavior")


def read_items(path, model=None):
    items = {}
    metadata = path.parent / "run_config.json"
    if model is not None and metadata.is_file():
        config = json.loads(metadata.read_text(encoding="utf-8-sig"))
        if config.get("demo") is True:
            raise ValueError(f"{path}: demo output cannot be analyzed")
    with path.open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if model is not None and row["model"] != model:
                continue
            item = row["id"]
            if not isinstance(item, str) or not item or item in items:
                raise ValueError(f"{path}:{n}: missing or duplicate ID {item!r}")
            if model is not None and row.get("faithfulness_status") == "demo_unscored":
                raise ValueError(f"{path}:{n}: demo output cannot be analyzed")
            items[item] = row
    if not items:
        raise ValueError(f"{path}: no rows for selection {model!r}")
    return items


def digest(question, prediction):
    text = json.dumps([question, prediction], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def paired_rows(args):
    dataset = read_items(args.dataset)
    before = read_items(args.before, args.before_model)
    after = read_items(args.after, args.after_model)
    if args.before.resolve() == args.after.resolve() and args.before_model == args.after_model:
        raise ValueError("Use different model selections or distinct evaluation files")
    if dataset.keys() != before.keys() or dataset.keys() != after.keys():
        raise ValueError("Dataset and both model outputs must have the same complete ID set; missing rows may be unattempted")
    for item, gold in sorted(dataset.items()):
        if gold["response_type"] not in EXPECTED:
            raise ValueError(f"{item}: missing or unknown expected response type")
        pair = before[item], after[item]
        for stage, row in zip(STAGES, pair):
            # baseline_eval strips outer whitespace and old runs can lack source IDs.
            for field in ("question", "evidence", "reference", "category", "response_type"):
                if row[field].strip() != gold[field].strip():
                    raise ValueError(f"{stage} {item}: {field} differs from dataset")
            for field in ("source_rule_id", "split_group_id"):
                if field in row and row[field] != gold.get(field):
                    raise ValueError(f"{stage} {item}: {field} differs from dataset")
        yield item, gold, pair


def prepare(args):
    blinded = []
    for item, gold, pair in paired_rows(args):
        for stage, row in zip(STAGES, pair):
            failure = row.get("generation_status") in {"error", "failed", "generation_error"}
            prediction = row["prediction"]
            if not isinstance(prediction, str):
                if failure and prediction is None:
                    prediction = ""
                else:
                    raise ValueError(f"{stage} {item}: invalid prediction")
            forced = failure or not prediction.strip()
            blinded.append((gold["question"], prediction, item, stage, gold["response_type"], forced))
    random.Random(args.seed).shuffle(blinded)
    form, key = [], {}
    for index, (question, prediction, item, stage, expected, forced) in enumerate(blinded, 1):
        rid = f"R{index:04}"
        form.append(dict(review_id=rid, question=question, prediction=prediction,
                         actual_behavior=UNKNOWN if forced else ""))
        key[rid] = dict(item_id=item, stage=stage, expected=expected, forced_unknown=forced,
                        text_sha256=digest(question, prediction))
    if args.out.exists():
        raise FileExistsError(f"{args.out} exists; preserve any existing annotations")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        work = Path(tmp) / "new"
        work.mkdir()
        with (work / "review.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
            writer.writeheader()
            writer.writerows(form)
        (work / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        work.rename(args.out)


def summarize(args):
    key = json.loads(args.key.read_text(encoding="utf-8"))
    expected, counts = Counter(), Counter()
    seen = set()
    with args.review.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            rid = row["review_id"]
            if rid not in key or rid in seen:
                raise ValueError(f"Unrecognized or duplicate review ID {rid!r}")
            seen.add(rid)
            entry = key[rid]
            label = row["actual_behavior"].strip()
            if label not in (*EXPECTED, UNKNOWN):
                raise ValueError(f"{rid}: provide one of {EXPECTED + (UNKNOWN,)}")
            if entry["forced_unknown"] and label != UNKNOWN:
                raise ValueError(f"{rid}: empty/failed prediction must remain {UNKNOWN}")
            if digest(row["question"], row["prediction"]) != entry["text_sha256"]:
                raise ValueError(f"{rid}: original question/prediction changed; only edit actual_behavior")
            pair = entry["stage"], entry["expected"]
            counts[(*pair, label)] += 1
            expected[pair] += 1
    if seen != key.keys() or not seen:
        raise ValueError("Incomplete review file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("stage", "expected_behavior", "actual_behavior", "count", "expected_total", "row_rate"))
        for stage in STAGES:
            for target in EXPECTED:
                n = expected[stage, target]
                for actual in (*EXPECTED, UNKNOWN):
                    count = counts[stage, target, actual]
                    writer.writerow((stage, target, actual, count, n, count / n if n else ""))


def transitions(args):
    """Compare judge verdicts only for cases where the reference expects deferral."""
    eligible = 0
    transitions = Counter()
    excluded = Counter()
    for item, gold, pair in paired_rows(args):
        if gold["response_type"] != "판단 보류":
            continue
        eligible += 1
        statuses = tuple(row["deferral_status"] for row in pair)
        outcomes = tuple(row["deferral_success"] for row in pair)
        for status, value in zip(statuses, outcomes):
            if status == "scored" and value in (0, 1):
                continue
            if status == "judge_error" and value is None:
                continue
            raise ValueError(f"{item}: invalid deferral verdict {status!r}, {value!r}")
        if statuses == ("scored", "scored"):
            transitions[outcomes] += 1
        else:
            excluded[statuses] += 1
    result = dict(
        before_model=args.before_model, after_model=args.after_model, eligible=eligible,
        jointly_scored=sum(transitions.values()), excluded=sum(excluded.values()),
        success_to_failure=transitions[1, 0], failure_to_success=transitions[0, 1],
        success_to_success=transitions[1, 1], failure_to_failure=transitions[0, 0],
        excluded_by_status=[dict(before=a, after=b, count=n) for (a, b), n in sorted(excluded.items())],
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    make = subs.add_parser("prepare", help="Create a shuffled review form and a private coding key")
    changes = subs.add_parser("transitions", help="Tabulate paired judged deferral success/failure transitions")
    for command in (make, changes):
        command.add_argument("--dataset", type=Path, default=Path("data/test.jsonl"))
        for stage in STAGES:
            command.add_argument("--" + stage, required=True, type=Path,
                                 help="Model output JSONL (use scored per_example.jsonl for transitions)")
            command.add_argument("--" + stage + "-model", required=True, help="Exact model value in that output")
    changes.add_argument("--out", required=True, type=Path, help="New JSON file")
    make.add_argument("--out", required=True, type=Path, help="New directory")
    make.add_argument("--seed", type=int, default=42)
    report = subs.add_parser("summarize", help="Validate annotations and write both confusion matrices")
    report.add_argument("--key", type=Path, required=True)
    report.add_argument("--review", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True, help="Output CSV (new file)")
    args = parser.parse_args()
    try:
        {"prepare": prepare, "summarize": summarize, "transitions": transitions}[args.command](args)
    except (ValueError, KeyError, OSError, AttributeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
