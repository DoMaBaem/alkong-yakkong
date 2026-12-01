"""§10 제품 조회 시연. 고정 근거를 사용하는 정량 평가와 별도로 실행한다.

python scripts/demo_dur.py --data-dir dur_csv --kind pregnancy --question '…' \
    --output demo.json --adapter runs/selected/adapter --html demo.html
"""
import argparse
import csv
import html
import json
from pathlib import Path
import re
import sys
import unicodedata
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baseline_eval import ANSWER_PROMPT, DEFAULT_SEED, Generator, empty_cache
from collect_dur import include_row
from scripts.build_dataset import SOURCE_FILES, valid_reason

SOURCES = {
    "interaction": ("병용금기", "combo"),
    "pregnancy": ("임부금기", "preg"),
    "age": ("특정연령대금기", "age"),
}
REVIEW = ("원문과 일치하는 조건", "근거 없이 추가한 조건", "정확히 되물은 정보", "판단 보류 표현")
# 조사까지 붙여 쓴 제품명은 인식하되 이름 앞뒤의 용량·제형을 잘라서 매칭하지 않는다.
ENDING = re.compile(r"(?:으로|에서|에게|이랑|하고|이라고|이라는|은|는|이|가|을|를|과|와|도|랑|로)?(?!\w)")


def canon(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def records(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        if path.suffix == ".csv":
            yield from csv.DictReader(f)
        elif path.suffix == ".jsonl":
            yield from (json.loads(line) for line in f if line.strip())
        else:
            yield from json.load(f)


def catalog_files(directory, kind):
    paths = {}
    for category, (_, source) in SOURCES.items():
        candidates = [directory / name for name in (f"dur_{category}.csv", *SOURCE_FILES[source])]
        present = [path for path in candidates if path.is_file()]
        if len(present) > 1:
            raise ValueError(f"동일 유형의 원천이 여러 개입니다. 사용할 스냅샷 하나를 지정하세요: {present}")
        if present:
            paths[category] = present[0]
    if kind not in paths:
        raise ValueError(f"{kind} 원천 파일이 없습니다: {directory} (collect_dur.py 출력 또는 구축 원천 필요)")
    return paths


def products(row, kind):
    prefixes = ("", "MIXTURE_") if kind == "interaction" else ("",)
    items = []
    for prefix in prefixes:
        def field(key):
            return str(row.get(prefix + key) or "").strip()

        items.append({
            "item_id": field("ITEM_SEQ"), "name": field("ITEM_NAME"),
            "ingredient": (field("INGR_KOR_NAME") or field("INGR_NAME") or field("INGR_ENG_NAME")),
            "ingredient_code": field("INGR_CODE"),
        })
    return items


def lookup_names(product):
    """Retain formulation, strength and distinguishing labels in every lookup key."""
    official = canon(product["name"])
    yield official
    suffix = f"({canon(product['ingredient'])})"
    if product["ingredient"] and official.endswith(suffix):
        trade_name = official[:-len(suffix)].rstrip()
        if trade_name:
            yield trade_name


def mentioned_names(question, names):
    """Exact catalogue names at word boundaries with ordinary Korean particles."""
    hits = []
    for name in names:
        pos = question.find(name)
        while pos >= 0:
            end = pos + len(name)
            if (pos == 0 or not (question[pos - 1].isalnum() or question[pos - 1] == "_")) and ENDING.match(question, end):
                hits.append((pos, end, name))
            pos = question.find(name, pos + 1)
    # E.g. a longer product name includes a shorter product name before parentheses.
    return sorted({name for start, end, name in hits
                   if not any(a <= start and b >= end and b - a > end - start for a, b, _ in hits)})


def raw_fields(record):
    return {k: v for k, v in record.items() if v is not None and str(v).strip()}


def retrieve(directory, kind, question):
    paths = catalog_files(directory, kind)
    names = defaultdict(set)
    for category, path in paths.items():
        for row in records(path):
            for item in products(row, category):
                if item["name"] and item["item_id"]:
                    for name in lookup_names(item):
                        names[name].add(item["item_id"])
    matches = {name: sorted(names[name]) for name in mentioned_names(canon(question), names)}
    result = {"kind": kind, "catalogs": {k: str(v) for k, v in paths.items()},
              "name_matches": matches, "records": [], "evidence": ""}
    expected = 2 if kind == "interaction" else 1
    if len(matches) > expected or any(len(ids) != 1 for ids in matches.values()):
        return dict(result, status="ambiguous_product")
    ids = {item_id for values in matches.values() for item_id in values}
    if len(ids) < expected:
        return dict(result, status="missing_product")

    path, seen = paths[kind], set()
    incomplete_rows = []
    for i, row in enumerate(records(path), start=1):
        items = products(row, kind)
        if {p["item_id"] for p in items} != ids or not include_row(kind, row):
            continue
        if not all(p["ingredient"] for p in items) or not valid_reason(row.get("PROHBT_CONTENT")):
            incomplete_rows.append(i)
            continue
        key = json.dumps(raw_fields(row), sort_keys=True, ensure_ascii=False)
        if key in seen:
            continue
        seen.add(key)
        result["records"].append({"file": path.name, "row": i, "products": items, "raw": row})
    result["incomplete_source_rows"] = incomplete_rows
    if not result["records"]:
        return dict(result, status="incomplete_record" if incomplete_rows else "no_matching_rule")

    blocks = []
    for rec in result["records"]:
        chain = ", ".join(f"{p['name']} → {p['ingredient']}" for p in rec["products"])
        # 원천 칼럼명·수치·부정·공란을 보존한다. 새로운 스키마의 조건·예외 필드도 그대로 전달.
        blocks.append(f"[제품 성분] {chain}\n[{SOURCES[kind][0]} 원문] "
                      + json.dumps(rec["raw"], ensure_ascii=False))
    if incomplete_rows:
        blocks.append(f"[조회 범위] 같은 품목의 성분 또는 금기사유가 불완전한 원천 행 {len(incomplete_rows)}건 별도 기록.")
    return dict(result, status="retrieved", evidence="\n\n".join(blocks))


def answer_pair(question, evidence, adapter, *, factory=Generator, release=empty_cache, seed_fn=None):
    config = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("peft_type") != "LORA" or not config.get("base_model_name_or_path"):
        raise ValueError("선정된 LoRA 어댑터의 adapter_config.json을 확인하세요.")
    base = config["base_model_name_or_path"]
    train_path = adapter.parent / "train_config.json"
    trained = json.loads(train_path.read_text(encoding="utf-8")) if train_path.is_file() else {}
    if trained and trained.get("model") != base:
        raise ValueError("학습 설정과 어댑터의 기반 모델이 일치하지 않습니다.")
    revision = trained.get("base_revision") or config.get("revision")
    if seed_fn is None:
        from transformers import set_seed as seed_fn
    payload = {"question": question, "evidence": evidence}
    paired = {}
    for stage, model_id in [("base", base), ("adapter", str(adapter))]:
        seed_fn(DEFAULT_SEED)
        model = factory(model_id, revision)
        try:
            # If the adapter has no training revision, reuse the exact revision resolved by the base load.
            if stage == "base":
                revision = model.revision or revision
            elif revision and revision != model.revision:
                raise ValueError("학습 전후 기반 모델 리비전이 서로 다릅니다.")
            answer, capped = model(ANSWER_PROMPT, payload, 256)
            paired[stage] = dict(model=model_id, revision=model.revision, answer=answer, capped=capped)
        finally:
            del model
            release()
    return paired


STATUS = {
    "retrieved": "제품과 성분이 일치하는 금기 원문 조회",
    "ambiguous_product": "제품명이 여러 품목과 일치함. 정확한 품목 확인 필요",
    "missing_product": "필요한 제품명을 모두 식별할 수 없음. 원천의 전체 제품명 확인 필요",
    "incomplete_record": "일치하는 원천 행의 성분 또는 금기사유 부족",
    "no_matching_rule": "이 스냅샷과 일반약 범위에서 해당 제품 조합의 원문을 확인할 수 없음",
}


def render_html(report):
    def escape(text):
        return html.escape(str(text))

    answers = report.get("answers", {})
    provenance = ", ".join(f"{rec['file']} (자료 행 {rec['row']})"
                           for rec in report["retrieval"]["records"])
    rows = ["<tr><th>학습 전</th><th>어댑터 적용 후</th></tr>",
            "<tr>" + "".join(f"<td>{escape(answers[s]['answer']) if s in answers else '미생성'}</td>"
                             for s in ("base", "adapter")) + "</tr>"]
    for label in REVIEW:
        rows.append(f"<tr><th colspan=2>{escape(label)}</th></tr>"
                    "<tr><td contenteditable='true'></td><td contenteditable='true'></td></tr>")
    return ("<!DOCTYPE html><html lang='ko'><meta charset='utf-8'><title>DUR 근거 조회 시연</title>"
            "<style>body{max-width:68rem;margin:auto;padding:2rem;font:16px/1.6 sans-serif}"
            "pre,td{white-space:pre-wrap;overflow-wrap:anywhere}table{border-collapse:collapse;"
            "width:100%;table-layout:fixed}td,th{border:1px solid #bbb;padding:.6rem;vertical-align:top}"
            "th{background:#edf2f6}td[contenteditable]{height:1.5em}</style>"
            f"<h1>DUR 근거 조회 시연</h1><p>{escape(report['question'])}</p>"
            f"<h2>조회 근거</h2><p>{escape(STATUS[report['retrieval']['status']])}</p>"
            f"<p>{escape(provenance)}</p><pre>{escape(report['retrieval']['evidence'])}</pre>"
            "<h2>동일 입력에 대한 응답</h2><p>판독자가 아래 빈칸에 원문과 대조한 결과를 기록한 뒤 인쇄할 수 있습니다.</p>"
            f"<table>{''.join(rows)}</table></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="collect_dur.py CSV 또는 구축 원천 폴더")
    parser.add_argument("--kind", choices=SOURCES, required=True)
    parser.add_argument("--question", required=True, help="조회 원천에 등록된 전체 제품명을 포함한 질문")
    parser.add_argument("--adapter", type=Path, help="선정 어댑터 경로. 지정하면 실제 학습 전후 답변 생성")
    parser.add_argument("--output", type=Path, required=True, help="조회 기록과 모델 응답 JSON")
    parser.add_argument("--html", type=Path, help="나란히 판독할 시연 화면")
    args = parser.parse_args()
    if args.html is not None and args.html.resolve() == args.output.resolve():
        parser.error("--html과 --output은 서로 다른 경로여야 합니다.")
    for target in [args.output, args.html]:
        if target is not None and target.exists():
            parser.error(f"새 출력 경로를 지정하세요: {target}")
    report = {"question": args.question, "retrieval": retrieve(args.data_dir, args.kind, args.question)}
    retrieval = report["retrieval"]
    if args.adapter and retrieval["status"] == "retrieved":
        report["answers"] = answer_pair(args.question, retrieval["evidence"], args.adapter)
        report["settings"] = dict(seed=DEFAULT_SEED, decoding="greedy", max_new_tokens=256, prompt=ANSWER_PROMPT)
    report["review_fields"] = REVIEW
    for path, body in [(args.output, json.dumps(report, ensure_ascii=False, indent=2)),
                       (args.html, render_html(report) if args.html else "")]:
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as stream:
                stream.write(body + "\n")
    print(f"{STATUS[retrieval['status']]} · 근거 {len(retrieval['records'])}건 · {args.output}")


if __name__ == "__main__":
    main()
