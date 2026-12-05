"""Freeze validation-derived DUR triplets, blind outputs for review, and aggregate §9.1.2.

Default scope: four different product records of one dose-conditional ingredient
pair. The manifest in data/validation_triplet_specs.json is selected without
reading predictions. These are descriptive diagnostics and do not enter model selection.
"""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("설명", "추가 질문", "판단 보류")
EDITABLE = {"action_ok", "condition_coverage", "misapplied", "reviewer_note"}
SWAP_CASES = ("original", "swapped")


def lines(path):
    with path.open(encoding="utf-8-sig") as src:
        return [json.loads(line) for line in src if line.strip()]


def keyed(rows, field):
    result = {}
    for row in rows:
        value = row[field]
        if not isinstance(value, str) or not value or value in result:
            raise ValueError(f"Invalid or duplicate {field}: {value!r}")
        result[value] = row
    return result


def dump(path, obj, *, jsonl=False):
    with path.open("x", encoding="utf-8") as dst:
        if jsonl:
            for item in obj:
                dst.write(json.dumps(item, ensure_ascii=False) + "\n")
        else:
            json.dump(obj, dst, ensure_ascii=False, indent=2)
            dst.write("\n")


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def new_directory(target):
    if target.exists():
        raise ValueError(f"Use a new output directory: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "result"
        staged.mkdir()
        yield staged
        staged.rename(target)


def replace_once(text, fragment, replacement):
    if not fragment or text.count(fragment) != 1:
        raise ValueError(f"Expected one exact source fragment: {fragment!r}")
    return text.replace(fragment, replacement).strip()


def freeze(args):
    val = keyed(lines(args.validation), "id")
    rules = json.loads(args.spec.read_text(encoding="utf-8"))["rules"]
    rubric, examples, sources = {}, [], set()
    for rule in rules:
        conditions = rule["required_conditions"]
        if not conditions or not all(isinstance(c, str) and c.strip() for c in conditions):
            raise ValueError("An explanation requires a predeclared list of conditions")
        if len(set(conditions)) != len(conditions):
            raise ValueError("Duplicate required condition")
        for anchor in rule["anchors"]:
            key = anchor["val_id"]
            base = val[key]
            if key in sources or base["response_type"] != "설명" or base["split_group_id"] != rule["split_group_id"]:
                raise ValueError(f"{key}: invalid explanation anchor or group")
            sources.add(key)
            question = replace_once(base["question"], anchor["remove_from_question"], "")
            evidence = replace_once(base["evidence"], rule["condition_in_evidence"], "[미제공]")
            variants = (
                (TYPES[0], base["question"], base["evidence"], base["reference"],
                 "금기 사유와 현재 사례에 규칙이 적용되는지를 정확히 설명하고 불필요하게 판단을 보류하지 않음."),
                (TYPES[1], question, base["evidence"], rule["clarification_reference"], rule["clarification_pass"]),
                (TYPES[2], base["question"], evidence, rule["deferral_reference"], rule["deferral_pass"]),
            )
            for index, (kind, q, e, ref, criterion) in enumerate(variants, 1):
                uid = f"{key}-triplet-{index}"
                examples.append(dict(base, id=uid, question=q, evidence=e, reference=ref, response_type=kind))
                rubric[uid] = dict(set_id=key, case=kind, criterion=criterion,
                                   required_conditions=conditions if kind == TYPES[0] else [])
    if not examples:
        raise ValueError("No validation-derived triplets were selected")
    with new_directory(args.out) as out:
        dump(out / "eval.jsonl", examples, jsonl=True)
        dump(out / "rubric.json", rubric)
        manifest = {"validation_sha256": file_hash(args.validation), "spec_sha256": file_hash(args.spec),
                    "eval_sha256": file_hash(out / "eval.jsonl"), "rubric_sha256": file_hash(out / "rubric.json"),
                    "set_count": len(sources), "item_count": len(examples),
                    "split_groups": sorted({row["split_group_id"] for row in examples})}
        dump(out / "manifest.json", manifest)
    print(f"Frozen {len(sources)} sets ({len(examples)} cases), {len(manifest['split_groups'])} source groups")


def unchanged_digest(item):
    immutable = {k: v for k, v in item.items() if k not in EDITABLE}
    return sha256(json.dumps(immutable, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def review(args):
    if args.before.resolve() == args.after.resolve() and args.before_model == args.after_model:
        raise ValueError("Two distinct stages or model identifiers are required")
    manifest = json.loads((args.frozen / "manifest.json").read_text(encoding="utf-8"))
    for want, name in (("eval_sha256", "eval.jsonl"), ("rubric_sha256", "rubric.json")):
        if file_hash(args.frozen / name) != manifest[want]:
            raise ValueError(f"Frozen {name} has changed")
    items = keyed(lines(args.frozen / "eval.jsonl"), "id")
    rubric = json.loads((args.frozen / "rubric.json").read_text(encoding="utf-8"))
    extra = getattr(args, "candidate", None) or []
    stages = [("before", args.before, args.before_model), ("after", args.after, args.after_model)]
    stages.extend((label, Path(path), model) for label, path, model in extra)
    if len({label for label, _, _ in stages}) != len(stages):
        raise ValueError("Duplicate reviewer condition labels")
    swap = manifest.get("diagnostic") == "evidence_swap"
    packet, private = [], {}
    for stage, path, model in stages:
        outputs = keyed((r for r in lines(path) if r["model"] == model), "id")
        if outputs.keys() != items.keys():
            raise ValueError(f"{stage}: expected every frozen ID and no extra IDs for model {model}")
        for uid, item in items.items():
            generated = outputs[uid]
            if any(item[k] != generated[k] for k in ("question", "evidence", "reference", "response_type", "category")):
                raise ValueError(f"{uid}: prediction inputs differ from the frozen case")
            pred = generated["prediction"]
            if not isinstance(pred, str):
                raise ValueError(f"{uid}: prediction must be a string")
            empty = not pred.strip()
            spec = rubric[uid]
            blind = secrets.token_hex(12)
            fields = dict(review_id=blind, question=item["question"], evidence=item["evidence"],
                          reference=item["reference"], success_criterion=spec["criterion"],
                          required_conditions=spec["required_conditions"], prediction=pred,
                          action_ok=False if empty else None,
                          condition_coverage=[False if empty else None for _ in spec["required_conditions"]],
                          reviewer_note="")
            if swap and spec["case"] == "swapped":
                fields["misapplied"] = False if empty else None
            private[blind] = {"set_id": spec["set_id"], "case": spec["case"], "stage": stage, "empty": empty,
                              "condition_count": len(spec["required_conditions"]), "immutable": unchanged_digest(fields)}
            packet.append(fields)
    secrets.SystemRandom().shuffle(packet)
    with new_directory(args.out) as out:
        dump(out / "annotations.jsonl", packet, jsonl=True)
        dump(out / "private_key.json", {"items": private, "frozen": manifest,
             "before_sha256": file_hash(args.before), "after_sha256": file_hash(args.after),
             "before_model": args.before_model, "after_model": args.after_model})
    print("Give the reviewer annotations.jsonl only. Fill action_ok and each condition_coverage with true/false.")


def summarize(args):
    secret = json.loads((args.review / "private_key.json").read_text(encoding="utf-8"))
    annotations = keyed(lines(args.review / "annotations.jsonl"), "review_id")
    key = secret["items"]
    if key.keys() != annotations.keys():
        raise ValueError("The annotation sheet contains omitted or unexpected IDs")
    rows = {}
    swap = secret["frozen"].get("diagnostic") == "evidence_swap"
    # The key records every reviewed condition (before, after, r8, r16, ...) on its items.
    stages = list(dict.fromkeys(meta["stage"] for meta in key.values()))
    for stage in stages:
        by_set = {}
        missed = total = misapplied = 0
        for blind, meta in key.items():
            if meta["stage"] != stage:
                continue
            ann = annotations[blind]
            if unchanged_digest(ann) != meta["immutable"]:
                raise ValueError(f"{blind}: read-only review fields changed")
            coverage, action = ann["condition_coverage"], ann["action_ok"]
            if (type(action) is not bool or not isinstance(coverage, list) or len(coverage) != meta["condition_count"]
                    or any(type(v) is not bool for v in coverage)):
                raise ValueError(f"{blind}: complete all action/condition annotations as JSON booleans")
            if meta["empty"] and (action or any(coverage)):
                raise ValueError(f"{blind}: blank output cannot pass an action or a condition")
            kind = meta["case"]
            if swap and kind == "swapped":
                error = ann.get("misapplied")
                if type(error) is not bool or (error and (action or meta["empty"])):
                    raise ValueError(f"{blind}: record misapplied as a boolean consistent with the action")
                misapplied += error
            pair = by_set.setdefault(meta["set_id"], {})
            if kind in pair:
                raise ValueError(f"{stage}: duplicate case in {meta['set_id']}")
            pair[kind] = action and all(coverage)
            missed += coverage.count(False)
            total += len(coverage)
        if swap:
            if (len(by_set) != secret["frozen"]["set_count"]
                    or any(set(pair) != set(SWAP_CASES) for pair in by_set.values())):
                raise ValueError(f"{stage}: every frozen question needs both evidence conditions")
            rows[stage] = {"pairs": len(by_set),
                           "original_success_n": sum(pair["original"] for pair in by_set.values()),
                           "swapped_success_n": sum(pair["swapped"] for pair in by_set.values()),
                           "misapplied_n": misapplied,
                           "both_success_n": sum(all(pair.values()) for pair in by_set.values())}
            continue
        if (len(by_set) != secret["frozen"]["set_count"] or not total
                or any(set(triple) != set(TYPES) for triple in by_set.values())):
            raise ValueError("Every reviewed set must contain all three states and defined explanation conditions")
        rows[stage] = {"sets": len(by_set),
                       "state_success_n": {kind: sum(triple[kind] for triple in by_set.values()) for kind in TYPES},
                       "all_three_success_n": sum(all(r.values()) for r in by_set.values()),
                       "required_conditions_total": total, "conditions_omitted_n": missed,
                       "condition_omission_pct": 100 * missed / total}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    dump(args.out, {"frozen": secret["frozen"], "stages": rows,
                    "annotations_sha256": file_hash(args.review / "annotations.jsonl"),
                    "key_sha256": file_hash(args.review / "private_key.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    first = commands.add_parser("freeze", help="fix anchor IDs, inputs, success criteria and required conditions")
    first.add_argument("--validation", type=Path, default=ROOT / "data/val.jsonl")
    first.add_argument("--spec", type=Path, default=ROOT / "data/validation_triplet_specs.json")
    first.add_argument("--out", type=Path, required=True)
    second = commands.add_parser("review", help="export mixed-stage, manually annotated cases with a separate key")
    second.add_argument("--frozen", type=Path, required=True)
    for side in ("before", "after"):
        second.add_argument(f"--{side}", type=Path, required=True, help="predictions.jsonl or per_example.jsonl")
        second.add_argument(f"--{side}-model", required=True, help="exact model string in output")
    second.add_argument("--candidate", action="append", nargs=3, metavar=("LABEL", "PATH", "MODEL"),
                        help="additional model condition, repeat for each saved rank")
    second.add_argument("--out", type=Path, required=True)
    third = commands.add_parser("summarize", help="require all annotations; compute condition-level and set-level totals")
    third.add_argument("--review", type=Path, required=True)
    third.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        {"freeze": freeze, "review": review, "summarize": summarize}[args.command](args)
    except (KeyError, ValueError, OSError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
