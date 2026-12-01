"""Match the product form to its own section of a route-specific DUR pregnancy record."""
import re


# These headings are part of the source text. Parentheses inside the medical
# reason (e.g. the explanation of cardiopulmonary toxicity) are not headings.
HEADINGS = {
    "PW:diclofenac": ("경구, 주사", "외용, 점안제", "구강용 스프레이제, 구강용 액제"),
    "PW:ibuprofen": ("경구, 주사", "외용"),
    "PW:povidone-iodine": ("질용좌제, 외용액제, 연고제, 에어로솔제", "가글제", "구강용 스프레이제"),
}

# Only summarize the reviewed paragraph. If its wording changes, quote the
# actual paragraph rather than applying a paraphrase written for another record.
PARAPHRASES = {
    "임신 3기에 투여시 태아에서 심폐독성 및 신장 독성, 산모와 신생아의 출혈 연장 및 산모 분만 지연 유발 가능":
        "임신 3기에 사용하면 태아의 심장·폐와 신장에 해로운 영향을 줄 수 있고, 산모와 신생아의 출혈 시간이 길어지거나 분만이 늦어질 수 있어요.",
    "임부에 대한 안전성 미확립.- 임신 말기에 투여시 태아의 동맥관조기폐쇄 가능성.- 임신 약 20주 이후 비스테로이드성 소염제의 사용은 태아의 신기능 이상을 일으켜 양수 과소증 유발 가능 및 경우에 따라 신생아 신장애 발생 가능":
        "임신 중 안전성이 확립되지 않았어요. 임신 약 20주 이후에는 태아의 신장 기능 이상으로 양수가 줄고, 경우에 따라 신생아에게도 신장 문제가 생길 수 있어요. 임신 말기에는 태아의 동맥관이 일찍 닫힐 수 있어요.",
    "임신 후반기 투여 시 출산 지연, 출산 시 실혈, 신생아 출혈, 태아의 심폐독성(동맥관 조기폐쇄를 수반하는 폐고혈압), 신기능 저하로 양수과소증을 수반하는 신부전 발생 가능":
        "임신 후반기에 사용하면 분만이 지연되거나 출산 시 산모 또는 신생아에게 출혈이 생길 수 있어요. 태아에게는 동맥관 조기 폐쇄를 동반한 폐고혈압과 신장 기능 저하에 따른 양수 감소·신부전 가능성이 기록돼 있어요.",
    "태아나 신생아의 갑상선기능에 영향을 미치거나 갑상선종을 일으킬 수 있음":
        "태아나 신생아의 갑상선 기능에 영향을 주거나 갑상선종을 일으킬 수 있어요.",
    "태아나 신생아의 TSH가 증가하여 일시적인 갑상선기능저하증을 일으킬 수 있음":
        "태아나 신생아의 갑상선자극호르몬(TSH)이 높아져 일시적으로 갑상선 기능이 떨어질 수 있어요.",
}


def product_route(form, item):
    if "가글" in form:
        return "가글제"
    if "인후스프레이" in item or ("구강" in form and "분무" in form):
        return "구강용 스프레이제"
    if "스프레이" in item or "분무" in form:
        # A spray bottle alone doesn't establish the anatomical route.
        return None
    if "질용좌제" in form or "질좌제" in form:
        return "질용좌제"
    if "에어로솔" in form:
        return "에어로솔제"
    if "피부액" in form:
        return "외용액제"
    if "피부연고" in form:
        return "연고제"
    if any(s in form for s in ("피부", "카타플라스마", "첩부", "패취", "패치")):
        return "외용"
    if "점안" in form:
        return "점안제"
    if "주사" in form:
        return "주사"
    if any(s in form for s in ("나정", "필름코팅정", "연질캡슐", "경질캡슐", "시럽", "경구")):
        return "경구"
    return None


def section_for(group, source):
    route = product_route(source["FORM_NAME"], source["ITEM_NAME"])
    # In the diclofenac record gargles belong to the oral-cavity liquid
    # section. In the povidone-iodine record gargles have their own heading.
    if group == "PW:diclofenac" and route == "가글제":
        route = "구강용 액제"
    if group != "PW:povidone-iodine" and route in ("외용액제", "연고제"):
        route = "외용"
    headings = HEADINGS[group]
    pattern = r"\((" + "|".join(re.escape(h) for h in headings) + r")\)"
    parts = re.split(pattern, source["PROHBT_CONTENT"])
    for heading, paragraph in zip(parts[1::2], parts[2::2]):
        if route in heading.split(", "):
            reason = " ".join(paragraph.strip(' \n\r\t"-_').split())
            return heading, reason
    return None, ""


def pregnancy_notes(group, source, default):
    """Use only the reason for the product form; missing reasons require deferral."""
    if group not in HEADINGS:
        return default
    heading, reason = section_for(group, source)
    if not reason:
        scope = (f"제공된 임부금기 기록에는 ‘{heading}’ 항목이 있지만 구체적인 사유가 적혀 있지 않아요."
                 if heading else "제공된 임부금기 기록에서 이 제품의 제형에 해당하는 구체적인 사유를 확인할 수 없어요.")
        return {"missing": scope}
    explanation = PARAPHRASES.get(reason, f"원문에는 ‘{reason}’라고 적혀 있어요.")
    note = f"이 제형에 해당하는 ‘{heading}’ 항목에 따르면, {explanation}"
    return {"long": note, "short": note}


def defer_for_form(scope, opening=""):
    limit = opening or "이 기록만으로는 임신 중 이 제품을 사용해도 되는지 판단하기 어려워요."
    return f"{scope} {limit} 사용 전에는 의사나 약사에게 확인해 주세요."
