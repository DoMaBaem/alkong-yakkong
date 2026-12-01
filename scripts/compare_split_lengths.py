#!/usr/bin/env python3
"""Exact stratified group-label permutation tests for Validation versus Test QA lengths.

Within each split, every source group receives equal weight regardless of how
many questions it generated. The three length outcomes share the same set of
assignments. Inference is conditional on group exchangeability within each
source-rule family, and is exploratory for the deliberately constructed splits.
"""
import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

FIELDS = ("question", "evidence", "reference")
FAMILIES = ("CB", "PW", "AG")


def read_groups(path):
    groups = defaultdict(list)
    ids = set()
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            item, group = row["id"], row["split_group_id"]
            if not isinstance(item, str) or not item or item in ids:
                raise ValueError(f"{path}:{i}: missing or duplicate item ID {item!r}")
            family, sep, identity = group.partition(":")
            if not sep or not identity or family not in FAMILIES:
                raise ValueError(f"{path}:{i}: invalid source group {group!r}")
            if any(not isinstance(row[f], str) for f in FIELDS):
                raise ValueError(f"{path}:{i}: lengths require string question, evidence and reference")
            ids.add(item)
            groups[group].append(tuple(len(row[f]) for f in FIELDS))
    if not groups:
        raise ValueError(f"Empty split: {path}")
    # Twice the median is always an integer for integer-valued lengths.
    doubled = {g: tuple(int(2 * median(column)) for column in zip(*rows))
               for g, rows in groups.items()}
    return ids, doubled


def holm(p_values):
    adjusted = [0.] * len(p_values)
    running = 0.
    for i, key in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, (len(p_values) - i) * p_values[key])
        adjusted[key] = min(1., running)
    return adjusted


def length_tests(validation, test):
    n_val, n_test = len(validation), len(test)
    if not n_val or not n_test or set(validation) & set(test):
        raise ValueError("Provide two nonempty splits with disjoint source group IDs")
    pooled = {**validation, **test}
    # Each stratum contributes the vector sum of all groups assigned to Test.
    # Combinations preserve the observed number of Test groups in each stratum.
    stratum_sums = []
    for family in FAMILIES:
        keys = sorted(g for g in pooled if g.startswith(family + ":"))
        if not keys:
            continue
        k = sum(g in test for g in keys)
        if k == 0 or k == len(keys):
            raise ValueError(f"No between-split comparison within stratum {family}")
        stratum_sums.append([
            tuple(map(sum, zip(*(pooled[g] for g in selected))))
            for selected in itertools.combinations(keys, k)
        ])

    val_sums = list(map(sum, zip(*validation.values())))
    test_sums = list(map(sum, zip(*test.values())))
    total = [v + t for v, t in zip(val_sums, test_sums)]
    observed = [t * n_val - v * n_test for v, t in zip(val_sums, test_sums)]
    # Common denominator 2*n_val*n_test cancels for exact comparisons incl. ties.
    extreme = [0] * len(FIELDS)
    permutations = 0
    for assignment in itertools.product(*stratum_sums):
        swaps = map(sum, zip(*assignment))
        for i, test_sum in enumerate(swaps):
            permuted = test_sum * (n_val + n_test) - total[i] * n_test
            extreme[i] += abs(permuted) >= abs(observed[i])
        permutations += 1
    raw = [x / permutations for x in extreme]
    adjusted = holm(raw)
    return [dict(field=f, validation_chars=val_sums[i] / (2 * n_val),
                 test_chars=test_sums[i] / (2 * n_test),
                 difference_test_minus_validation=observed[i] / (2 * n_val * n_test),
                 p_two_sided=raw[i], p_holm=adjusted[i],
                 n_validation_groups=n_val, n_test_groups=n_test, permutations=permutations)
            for i, f in enumerate(FIELDS)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", type=Path, default=Path("data/val.jsonl"))
    parser.add_argument("--test", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--out", type=Path, required=True, help="Output CSV (new file)")
    args = parser.parse_args()
    try:
        val_ids, val = read_groups(args.validation)
        test_ids, test = read_groups(args.test)
        if val_ids & test_ids:
            raise ValueError("Validation and Test share item IDs")
        result = length_tests(val, test)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
    except (ValueError, OSError, KeyError, AttributeError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
