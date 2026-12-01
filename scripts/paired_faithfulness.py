"""Exact, two-sided group-paired comparison on one split of baseline_eval.py output."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
from pathlib import Path


def read_model(path, model):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            # Preserve the scores as written in the JSONL, including exact ties.
            row = json.loads(line, parse_float=Fraction)
            if row["model"] != model:
                continue
            key = row["id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"{path}:{line_number}: invalid or duplicate id {key!r}")
            status, score = row["faithfulness_status"], row["faithfulness"]
            if status == "scored":
                if type(score) not in (int, Fraction) or not 0 <= score <= 1:
                    raise ValueError(f"{path}:{line_number}: invalid scored Faithfulness")
            elif score is not None:
                raise ValueError(f"{path}:{line_number}: score present with status {status!r}")
            if not isinstance(row["split_group_id"], str) or not row["split_group_id"].strip():
                raise ValueError(f"{path}:{line_number}: missing split_group_id")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: no rows for model {model!r}")
    return rows


def compare(left, right):
    if left.keys() != right.keys():
        raise ValueError("ID sets differ: use complete outputs for the same split")
    differences = defaultdict(list)
    excluded = Counter()
    for key in sorted(left):
        a, b = left[key], right[key]
        for field in ("split_group_id", "source_rule_id", "question", "evidence", "reference"):
            if a[field] != b[field]:
                raise ValueError(f"{key}: {field} differs between outputs")
        if a["faithfulness_status"] == b["faithfulness_status"] == "scored":
            differences[a["split_group_id"]].append(b["faithfulness"] - a["faithfulness"])
        else:
            excluded[(a["faithfulness_status"], b["faithfulness_status"])] += 1

    paired = sum(map(len, differences.values()))
    if not paired:
        raise ValueError("No matched IDs with two valid Faithfulness scores")

    # Each item has equal weight. Swap both model labels together within a group.
    group_totals = [sum(differences[k]) for k in sorted(differences)]
    observed = sum(group_totals)
    extreme = 0
    for signs in product((-1, 1), repeat=len(group_totals)):
        permuted = sum(sign * value for sign, value in zip(signs, group_totals))
        if abs(permuted) >= abs(observed):
            extreme += 1
    permutations = 2 ** len(group_totals)
    return {
        "matched_ids": len(left),
        "common_scored_ids": paired,
        "common_scored_groups": len(group_totals),
        "exclusions": [
            {"left_status": a, "right_status": b, "count": count}
            for (a, b), count in sorted(excluded.items())
        ],
        "mean_faithfulness_difference_right_minus_left": float(observed / paired),
        "extreme_permutations": extreme,
        "total_permutations": permutations,
        "p_value_two_sided": extreme / permutations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", type=Path, required=True, help="per_example.jsonl for one split")
    parser.add_argument("--right", type=Path, help="defaults to --left for a two-model run")
    parser.add_argument("--left-model", required=True, help="exact model string in left JSONL")
    parser.add_argument("--right-model", required=True, help="exact model string in right JSONL")
    args = parser.parse_args()
    right_path = args.right or args.left
    if args.left.resolve() == right_path.resolve() and args.left_model == args.right_model:
        parser.error("Select different models or different before/after files")
    try:
        result = compare(read_model(args.left, args.left_model), read_model(right_path, args.right_model))
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    result.update(left_file=str(args.left), right_file=str(right_path),
                  left_model=args.left_model, right_model=args.right_model)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
