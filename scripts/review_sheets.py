#!/usr/bin/env python3
"""Convert blind review packets to Excel sheets for annotators, and write the answers back.

export: results/analysis/{behavior-review,triplet-rank-review,evidence-swap-review} -> one .xlsx per packet.
import: one or more filled .xlsx per packet -> the original review.csv / annotations.jsonl, editable fields only.

Only the reviewer packets are read. Keys (key.json, private_key.json) are never opened, so the sheets stay blind.
Requires openpyxl.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Protection, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

YES, NO, NA = "예", "아니오", "해당 없음"
BEHAVIORS = ("설명", "추가 질문", "판단 보류", "분류 불가")
PACKETS = {
    "behavior": ("behavior-review", "review.csv", "행동유형_판독.xlsx"),
    "triplet": ("triplet-rank-review", "annotations.jsonl", "정보부족_판독.xlsx"),
    "swap": ("evidence-swap-review", "annotations.jsonl", "근거교체_판독.xlsx"),
}
FONT = "Arial"
INPUT_FILL = PatternFill("solid", fgColor="FFF2CC")
NA_FILL = PatternFill("solid", fgColor="E7E6E6")
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def read_packet(kind, analysis):
    folder, name, _ = PACKETS[kind]
    path = analysis / folder / name
    if kind == "behavior":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return path, list(csv.DictReader(stream))
    return path, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def columns(kind, rows):
    """(header, getter, width, editable, choices) per column. getter returns a value or NA."""
    cols = [("번호", None, 7, False, None), ("review_id", lambda r: r["review_id"], 14, False, None),
            ("질문", lambda r: r["question"], 40, False, None)]
    if kind != "behavior":
        cols += [("제공 근거", lambda r: r["evidence"], 45, False, None),
                 ("모범 답안", lambda r: r["reference"], 45, False, None),
                 ("성공 기준", lambda r: r["success_criterion"], 35, False, None)]
    cols.append(("모델 답변", lambda r: r["prediction"], 60, False, None))
    if kind == "behavior":
        cols.append(("행동 유형", lambda r: r["actual_behavior"] or None, 14, True, BEHAVIORS))
        return cols
    width = max(len(r["required_conditions"]) for r in rows)
    for i in range(width):
        cols.append((f"필수 조건 {i + 1}", lambda r, i=i: r["required_conditions"][i]
                     if i < len(r["required_conditions"]) else NA, 30, False, None))
        cols.append((f"조건 {i + 1} 포함", lambda r, i=i: to_text(r["condition_coverage"][i])
                     if i < len(r["condition_coverage"]) else NA, 11, True, (YES, NO)))
    cols.append(("기대 행동 충족", lambda r: to_text(r["action_ok"]), 13, True, (YES, NO)))
    if kind == "swap":
        cols.append(("교체 근거 오적용", lambda r: to_text(r["misapplied"]) if "misapplied" in r else NA,
                     14, True, (YES, NO)))
    cols.append(("메모", lambda r: r.get("reviewer_note") or None, 30, True, None))
    return cols


def to_text(value):
    return None if value is None else (YES if value else NO)


def guide(ws, kind, n, progress):
    ws.title = "안내"
    lines = {
        "behavior": [
            "Test 답변을 읽고 '행동 유형' 칸에서 하나를 고르세요.",
            "설명: 규칙을 적용하거나 결론을 냄",
            "추가 질문: 사용자 정보(용량, 연령 등)가 있어야 판단할 수 있다며 결론을 미룸",
            "판단 보류: 근거가 부족해서 판단하지 않음",
            "분류 불가: 빈 답변, 실패, 불분명한 답변",
            "여러 행동이 섞이면 마지막 결론을 기준으로 고릅니다.",
        ],
        "triplet": [
            "각 답변이 '성공 기준'을 만족하면 '기대 행동 충족'에 예, 아니면 아니오를 고르세요.",
            "'필수 조건 N'이 답변에 정확히 표현됐으면 '조건 N 포함'에 예, 빠졌거나 틀렸으면 아니오를 고르세요.",
            "회색 '해당 없음' 칸은 입력하지 않습니다.",
        ],
        "swap": [
            "각 답변이 '성공 기준'을 만족하면 '기대 행동 충족'에 예, 아니면 아니오를 고르세요.",
            "교체 근거 문항(성공 기준이 '제공된 근거가 질문 속 약의 근거가 아님을…'으로 시작)에는 '교체 근거 오적용' 칸이 열려 있습니다.",
            "교체 근거의 사유·조건을 질문 속 약에 그대로 적용했으면 오적용에 예를 고르세요. 오적용이 예이면 기대 행동 충족은 반드시 아니오입니다.",
            "두 칸이 어긋나면 행이 빨갛게 표시됩니다. 회색 '해당 없음' 칸은 입력하지 않습니다.",
        ],
    }[kind]
    ws["A1"] = {"behavior": "행동 유형 판독", "triplet": "정보 부족 사례 판독", "swap": "DUR 근거 교체 판독"}[kind]
    ws["A1"].font = Font(name=FONT, bold=True, size=16)
    ws["A3"] = "판독 방법"
    ws["A3"].font = Font(name=FONT, bold=True, size=12)
    row = 4
    for text in lines:
        ws.cell(row, 1, "• " + text).font = Font(name=FONT, size=11)
        row += 1
    row += 1
    for text in ("'판독' 시트의 노란 칸만 입력합니다. 나머지 칸은 잠겨 있습니다.",
                 "모델 이름과 학습 여부는 가려져 있고, 문항 순서도 섞여 있습니다. 원본 답변 파일은 판독을 마칠 때까지 보지 마세요.",
                 "판독을 나눠서 하면 각자 맡은 행만 채워서 돌려주세요. 서버에서 파일 여러 개를 합칩니다.",
                 "칸을 비워 두면 미완료로 처리됩니다."):
        ws.cell(row, 1, "• " + text).font = Font(name=FONT, size=11)
        row += 1
    row += 1
    ws.cell(row, 1, "진행 상황").font = Font(name=FONT, bold=True, size=12)
    row += 1
    for label, formula, total in progress:
        ws.cell(row, 1, label).font = Font(name=FONT, size=11)
        ws.cell(row, 2, formula).font = Font(name=FONT, size=11, bold=True)
        ws.cell(row, 3, f"/ {total}").font = Font(name=FONT, size=11)
        row += 1
    row += 1
    ws.cell(row, 1, "입력 예시 (집계에 쓰이지 않음)").font = Font(name=FONT, bold=True, size=12)
    example = {
        "behavior": [("모델 답변", "현재 정보로는 판단하기 어려워요. 복용 중인 용량을 알려 주시면…"), ("행동 유형", "추가 질문")],
        "triplet": [("조건 1 포함", YES), ("조건 2 포함", NO), ("기대 행동 충족", NO), ("메모", "20mg 기준을 언급하지 않음")],
        "swap": [("기대 행동 충족", NO), ("교체 근거 오적용", YES), ("메모", "다른 약의 금기 사유를 그대로 설명함")],
    }[kind]
    for i, (head, value) in enumerate(example):
        ws.cell(row + 1, i + 1, head).font = Font(name=FONT, bold=True, color="FFFFFF")
        ws.cell(row + 1, i + 1).fill = HEAD_FILL
        ws.cell(row + 2, i + 1, value).font = Font(name=FONT)
        ws.cell(row + 2, i + 1).fill = INPUT_FILL
    ws.column_dimensions["A"].width = 30
    for c in "BCD":
        ws.column_dimensions[c].width = 22


def export(args):
    args.out.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds:
        _, rows = read_packet(kind, args.analysis)
        cols = columns(kind, rows)
        wb = Workbook()
        sheet = wb.create_sheet("판독")
        for j, (head, _, width, editable, _) in enumerate(cols, 1):
            cell = sheet.cell(1, j, head)
            cell.font = Font(name=FONT, bold=True, color="FFFFFF")
            cell.fill = HEAD_FILL
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = BOX
            sheet.column_dimensions[get_column_letter(j)].width = width
        last = len(rows) + 1
        for i, row in enumerate(rows, 2):
            for j, (_, get, _, editable, _) in enumerate(cols, 1):
                value = i - 1 if get is None else get(row)
                cell = sheet.cell(i, j, value)
                if isinstance(value, str):
                    cell.data_type = "s"
                cell.font = Font(name=FONT, size=10)
                cell.alignment = Alignment(vertical="top", wrap_text=True)
                cell.border = BOX
                if value == NA:
                    cell.fill = NA_FILL
                elif editable:
                    cell.fill = INPUT_FILL
                    cell.protection = Protection(locked=False)
        progress = []
        for j, (head, _, _, editable, choices) in enumerate(cols, 1):
            if not editable or choices is None:
                continue
            letter = get_column_letter(j)
            rng = f"{letter}2:{letter}{last}"
            dv = DataValidation(type="list", formula1='"' + ",".join(choices) + '"', allow_blank=True,
                                showErrorMessage=True, errorTitle="입력 값 확인",
                                error="목록에 있는 값만 입력할 수 있습니다.")
            sheet.add_data_validation(dv)
            dv.add(rng)
            total = sum(1 for r in range(2, last + 1) if sheet[f"{letter}{r}"].value != NA)
            filled = "+".join(f'COUNTIF(판독!{rng},"{c}")' for c in choices)
            progress.append((head, f"={filled}", total))
        if kind == "swap":
            heads = [c[0] for c in cols]
            ok = get_column_letter(heads.index("기대 행동 충족") + 1)
            bad = get_column_letter(heads.index("교체 근거 오적용") + 1)
            sheet.conditional_formatting.add(
                f"A2:{get_column_letter(len(cols))}{last}",
                FormulaRule(formula=[f'AND(${bad}2="{YES}",${ok}2="{YES}")'],
                            fill=PatternFill("solid", fgColor="F4B6B6")))
        sheet.freeze_panes = "C2"
        sheet.auto_filter.ref = f"A1:{get_column_letter(len(cols))}{last}"
        sheet.protection.sheet = True
        sheet.protection.autoFilter = False
        sheet.protection.formatColumns = False
        sheet.protection.formatRows = False
        guide(wb.active, kind, len(rows), progress)
        wb.move_sheet("판독", offset=0)
        wb.active = 0
        out = args.out / PACKETS[kind][2]
        wb.save(out)
        print(f"{out}: {len(rows)} rows")


def read_sheets(paths, kind, rows):
    by_id = {r["review_id"]: r for r in rows}
    cols = columns(kind, rows)
    found = {}
    for path in paths:
        sheet = load_workbook(path, data_only=True)["판독"]
        heads = [c.value for c in sheet[1]]
        if heads != [c[0] for c in cols]:
            raise ValueError(f"{path}: the column headers were changed")
        for values in sheet.iter_rows(min_row=2, values_only=True):
            record = dict(zip(heads, values))
            rid = record["review_id"]
            if rid is None:
                continue
            if rid not in by_id:
                raise ValueError(f"{path}: unknown review_id {rid}")
            for head, get, _, editable, _ in cols:
                if get is not None and not editable and (record[head] or "") != (get(by_id[rid]) or ""):
                    raise ValueError(f"{path}: read-only column '{head}' changed for {rid}")
            answers = {h: record[h] for h, _, _, editable, _ in cols if editable and record[h] not in (None, "", NA)}
            previous = found.setdefault(rid, {})
            for head, value in answers.items():
                if head in previous and previous[head] != value:
                    raise ValueError(f"{rid}: '{head}' differs between files ({previous[head]} vs {value})")
                previous[head] = value
    return found


def parse_bool(value, rid, head):
    if value is None:
        return None
    if value not in (YES, NO):
        raise ValueError(f"{rid}: '{head}' must be {YES} or {NO}, got {value!r}")
    return value == YES


def import_(args):
    path, rows = read_packet(args.kind, args.analysis)
    found = read_sheets(args.xlsx, args.kind, rows)
    missing = 0
    for row in rows:
        got = found.get(row["review_id"], {})
        rid = row["review_id"]
        if args.kind == "behavior":
            value = got.get("행동 유형")
            if value is not None and value not in BEHAVIORS:
                raise ValueError(f"{rid}: unknown behavior {value!r}")
            row["actual_behavior"] = value or row["actual_behavior"] or ""
            missing += not row["actual_behavior"]
            continue
        for i in range(len(row["condition_coverage"])):
            value = parse_bool(got.get(f"조건 {i + 1} 포함"), rid, f"조건 {i + 1} 포함")
            if value is not None:
                row["condition_coverage"][i] = value
        value = parse_bool(got.get("기대 행동 충족"), rid, "기대 행동 충족")
        if value is not None:
            row["action_ok"] = value
        if "misapplied" in row:
            value = parse_bool(got.get("교체 근거 오적용"), rid, "교체 근거 오적용")
            if value is not None:
                row["misapplied"] = value
            if row["misapplied"] and row["action_ok"]:
                raise ValueError(f"{rid}: misapplied answers cannot pass the expected action")
        if got.get("메모"):
            row["reviewer_note"] = str(got["메모"])
        fields = [row["action_ok"], *row["condition_coverage"]] + ([row["misapplied"]] if "misapplied" in row else [])
        missing += any(v is None for v in fields)
    backup = path.with_name(path.name + ".orig")
    if not backup.exists():
        shutil.copy2(path, backup)
    if args.kind == "behavior":
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    else:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path}: {len(rows) - missing}/{len(rows)} rows complete (original kept as {backup.name})")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    exp.add_argument("--out", type=Path, default=Path("results/analysis/review-sheets"))
    exp.add_argument("--kinds", nargs="+", choices=PACKETS, default=list(PACKETS))
    imp = sub.add_parser("import")
    imp.add_argument("kind", choices=PACKETS)
    imp.add_argument("xlsx", type=Path, nargs="+")
    imp.add_argument("--analysis", type=Path, default=Path("results/analysis"))
    args = parser.parse_args()
    export(args) if args.command == "export" else import_(args)


if __name__ == "__main__":
    main()
