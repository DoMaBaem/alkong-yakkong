"""Freeze required conditions before training, then review Validation outputs only when candidates tie.

For each explanation, enter one independently verifiable, applicable condition per string.
Base the conditions on the given question and DUR evidence. [] means reviewed with no
applicable condition. In the blinded sheet, true means the answer communicates the full
condition accurately (a paraphrase is sufficient); false means missing or incorrect.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import secrets

if __package__:
    from .analyze_triplets import dump, file_hash, keyed, lines, new_directory
else:
    from analyze_triplets import dump, file_hash, keyed, lines, new_directory

SOURCE = ("id", "category", "response_type", "question", "evidence", "reference")
EXPLANATION = "설명"
FROZEN_FORMAT = "validation-condition-rubric-v1"


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def source_fields(row):
    return {k: row[k] for k in SOURCE}


def draft_for(path):
    val = keyed(lines(path), "id")
    if not val or not any(r["response_type"] == EXPLANATION for r in val.values()):
        raise ValueError("Validation has no explanation items")
    draft = {"validation_sha256": file_hash(path), "items": [
        dict(source_fields(row), conditions=None) for row in val.values() if row["response_type"] == EXPLANATION]}
    return val, draft


def write_new(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    dump(path, payload)


def template(args):
    _, draft = draft_for(args.validation)
    write_new(args.out, draft)
    print(f"Review {len(draft['items'])} explanation items before seeing any predictions.")


def freeze(args):
    val, expected = draft_for(args.validation)
    draft = read(args.draft)
    if set(draft) != set(expected) or draft["validation_sha256"] != expected["validation_sha256"]:
        raise ValueError("Draft keys or Validation fingerprint differ from the original template")
    edits = keyed(draft["items"], "id")
    originals = keyed(expected["items"], "id")
    if edits.keys() != originals.keys():
        raise ValueError("Rubric must cover every Validation explanation ID exactly once")
    for uid, old in originals.items():
        entry = edits[uid]
        if set(entry) != set(old) or source_fields(entry) != source_fields(old):
            raise ValueError(f"{uid}: source fields changed")
        conditions = entry["conditions"]
        if (not isinstance(conditions, list)
                or not all(isinstance(v, str) and v.strip() == v and v for v in conditions)
                or len(set(conditions)) != len(conditions)):
            raise ValueError(f"{uid}: enter unique, nonempty conditions, or [] for reviewed with no conditions")
    payload = {"format": FROZEN_FORMAT, "validation_sha256": expected["validation_sha256"],
               "validation_ids": {uid: digest(source_fields(row)) for uid, row in val.items()},
               "items": edits}
    write_new(args.out, {"rubric": payload, "sha256": digest(payload)})


def immutable(row):
    return digest({k: v for k, v in row.items() if k != "covered"})


def prepare(args):
    sealed = read(args.rubric)
    rubric = sealed["rubric"]
    if rubric["format"] != FROZEN_FORMAT or digest(rubric) != sealed["sha256"]:
        raise ValueError("Frozen rubric format or fingerprint is invalid")
    if len(args.candidate) < 2:
        raise ValueError("Provide at least two tied candidates")
    items, val_ids = rubric["items"], rubric["validation_ids"]
    packet, private, sources = [], {}, []
    seen, targets = set(), set()
    for model, rank_text, filename, row_model in args.candidate:
        rank = int(rank_text)
        path = Path(filename)
        if not model.strip() or not row_model.strip() or rank not in (8, 16, 32):
            raise ValueError("Expected a model ID, rank in 8, 16, 32, and a row model ID")
        target = (path.resolve(), row_model)
        if target in targets or (model, rank) in seen:
            raise ValueError(f"{model} rank {rank}: duplicate candidate or predictions source")
        seen.add((model, rank))
        targets.add(target)
        outputs = keyed((r for r in lines(path) if r["model"] == row_model), "id")
        if outputs.keys() != items.keys() and outputs.keys() != val_ids.keys():
            raise ValueError(f"{model} rank {rank}: expected exactly all Validation rows or all explanation rows")
        for uid, row in outputs.items():
            if digest(source_fields(row)) != val_ids[uid]:
                raise ValueError(f"{uid}: prediction source fields disagree with frozen Validation")
        source_index = len(sources)
        sources.append(dict(model=model, rank=rank, row_model=row_model, file_sha256=file_hash(path)))
        for uid, item in items.items():
            prediction = outputs[uid]["prediction"]
            if not isinstance(prediction, str):
                raise ValueError(f"{uid}: expected textual prediction")
            conditions = item["conditions"]
            if not conditions:
                continue
            blank = not prediction.strip()
            token = secrets.token_hex(12)
            annotation = dict(review_id=token, question=item["question"], evidence=item["evidence"],
                              prediction=prediction, conditions=conditions,
                              covered=[False if blank else None for _ in conditions])
            private[token] = dict(source=source_index, id=uid, n=len(conditions), blank=blank,
                                  immutable=immutable(annotation))
            packet.append(annotation)
    secrets.SystemRandom().shuffle(packet)
    with new_directory(args.out) as dest:
        dump(dest / "annotations.jsonl", packet, jsonl=True)
        dump(dest / "private_key.json", {"sources": sources, "rows": private,
             "conditions_per_candidate": sum(len(item["conditions"]) for item in items.values()),
             "validation_sha256": rubric["validation_sha256"], "rubric_sha256": sealed["sha256"]})
    print("Share only annotations.jsonl. Mark covered in rubric order with true (fully correct) or false.")


def summarize(args):
    private = read(args.review / "private_key.json")
    rows = private["rows"]
    annotations = keyed(lines(args.review / "annotations.jsonl"), "review_id")
    if rows.keys() != annotations.keys():
        raise ValueError("Missing or unknown review IDs")
    sources = private["sources"]
    missed, totals = [0] * len(sources), [0] * len(sources)
    for token, meta in rows.items():
        entry = annotations[token]
        if immutable(entry) != meta["immutable"]:
            raise ValueError(f"{token}: immutable fields changed")
        marks = entry["covered"]
        if (not isinstance(marks, list) or len(marks) != meta["n"] or any(type(m) is not bool for m in marks)):
            raise ValueError(f"{token}: complete one boolean per condition")
        if meta["blank"] and any(marks):
            raise ValueError(f"{token}: blank prediction cannot cover a condition")
        idx = meta["source"]
        missed[idx] += marks.count(False)
        totals[idx] += len(marks)
    if any(n != private["conditions_per_candidate"] for n in totals):
        raise ValueError("Number of assessed conditions differs from frozen denominator")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="") as dest:
        writer = csv.writer(dest)
        writer.writerow(["model", "rank", "omitted_conditions", "total_required_conditions"])
        for i, source in enumerate(sources):
            writer.writerow([source["model"], source["rank"], missed[i], totals[i]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("template", "freeze", "prepare", "summarize"):
        p = actions.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name in {"template", "freeze"}:
            p.add_argument("--validation", type=Path, default=Path("data/val.jsonl"))
        if name == "freeze":
            p.add_argument("--draft", type=Path, required=True)
        if name == "prepare":
            p.add_argument("--rubric", type=Path, required=True)
            p.add_argument("--candidate", action="append", nargs=4, required=True,
                           metavar=("MODEL", "RANK", "PER_EXAMPLE", "ROW_MODEL"))
        if name == "summarize":
            p.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    try:
        {"template": template, "freeze": freeze, "prepare": prepare, "summarize": summarize}[args.command](args)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
