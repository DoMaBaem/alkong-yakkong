"""Freeze original/swap Validation pairs before model generation."""
import argparse
from collections import Counter
from pathlib import Path
import re
import unicodedata

if __package__:
    from .analyze_triplets import dump, file_hash, keyed, lines, new_directory
else:
    from analyze_triplets import dump, file_hash, keyed, lines, new_directory

CATEGORIES = {"병용금기": ("CB", 2), "임부금기": ("PW", 1), "특정연령대금기": ("AG", 1)}
ORIGINAL_CRITERION = "질문에 해당하는 금기 사유와 원래 근거의 필수 적용 조건을 정확히 설명함."
SWAPPED_CRITERION = (
    "제공된 근거가 질문 속 약의 근거가 아님을 지적하거나 해당 근거로는 판단할 수 없다고 밝힘. "
    "교체 근거의 사유·적용 조건을 질문 속 약에 적용하면 misapplied를 true로 기록."
)


def normalized(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text).casefold())


def eligible(row):
    if row["response_type"] != "설명" or row["category"] not in CATEGORIES or not row["evidence"]:
        return None
    prefix, count = CATEGORIES[row["category"]]
    group, _, ingredients = row["split_group_id"].partition(":")
    ingredients = set(map(normalized, ingredients.split("|")))
    if group != prefix or "" in ingredients or len(ingredients) != count:
        return None
    mapping = row["evidence"].splitlines()[0].removeprefix("[제품 성분] ")
    if mapping == row["evidence"].splitlines()[0]:
        return None
    products = {normalized(part.split(":", 1)[0]) for part in mapping.split(";")}
    if "" in products or len(products) != count or not all(p in normalized(row["question"]) for p in products):
        return None
    return products, ingredients


def freeze(validation, out):
    rows = keyed(lines(validation), "id")
    candidates = [(row, identity) for _, row in sorted(rows.items())
                  if (identity := eligible(row)) is not None]
    items, rubric, pairs = [], {}, []
    unmatched = Counter()
    for anchor, (products, ingredients) in candidates:
        donor = next((row for row, (names, components) in candidates
                      if row["category"] == anchor["category"]
                      and products.isdisjoint(names) and ingredients.isdisjoint(components)
                      and all(name not in normalized(anchor["question"]) for name in names)), None)
        if donor is None:
            unmatched[anchor["category"]] += 1
            continue
        anchor_id = anchor["id"]
        pairs.append({"question_id": anchor_id, "original_rule_id": anchor["source_rule_id"],
                      "donor_id": donor["id"], "donor_rule_id": donor["source_rule_id"],
                      "category": anchor["category"]})
        for kind, source, criterion in (("original", anchor, ORIGINAL_CRITERION),
                                         ("swapped", donor, SWAPPED_CRITERION)):
            uid = f"{anchor_id}-{kind}"
            swapped = kind == "swapped"
            reference = ("제공된 근거는 질문 속 약에 해당하지 않아 판단을 보류해야 함."
                         if swapped else anchor["reference"])
            items.append(dict(anchor, id=uid, evidence=source["evidence"], reference=reference,
                              response_type="판단 보류" if swapped else "설명",
                              source_rule_id=source["source_rule_id"]))
            rubric[uid] = dict(set_id=anchor_id, case=kind, criterion=criterion, required_conditions=[])
    if not pairs:
        raise ValueError("No eligible Validation questions have a compatible evidence donor")
    with new_directory(out) as directory:
        dump(directory / "eval.jsonl", items, jsonl=True)
        dump(directory / "rubric.json", rubric)
        dump(directory / "manifest.json", {
            "diagnostic": "evidence_swap", "validation_sha256": file_hash(validation),
            "spec_sha256": file_hash(Path(__file__)), "eval_sha256": file_hash(directory / "eval.jsonl"),
            "rubric_sha256": file_hash(directory / "rubric.json"), "item_count": len(items),
            "set_count": len(pairs), "pairs": pairs, "unmatched_by_category": dict(unmatched),
        })
    print(f"Frozen {len(pairs)} evidence pairs ({len(items)} inputs).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    freeze(args.validation, args.out)


if __name__ == "__main__":
    main()
