"""실시간 시연 서버: 지식그래프 근거 조회 → Kanana 학습 전·선정 어댑터 답변을 브라우저에 스트리밍한다.

서버(GPU):  python scripts/demo_app.py --adapter runs/seed42/kanana-2-3b-instruct-r32/adapter
노트북:     ssh -L 7860:localhost:7860 <서버>  후 http://localhost:7860 접속
화면 확인:  python scripts/demo_app.py --mock   (GPU·torch 없이 조회와 화면만 동작, 답변은 모의 문장)

기반 모델을 한 번만 올리고, 학습 전 답변은 같은 모델에서 어댑터를 끈 상태로 생성한다.
프롬프트·탐욕적 디코딩·최대 256토큰·seed는 정량 평가(baseline_eval.py)와 같다.
"""
import argparse
from collections import defaultdict
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import sys
import threading
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_eval import ANSWER_PROMPT, DEFAULT_SEED  # noqa: E402

GRAPH = ROOT / "results/final-seed42/demo/knowledge-graph/dur-qa-graph.json"
KINDS = {"interaction": "병용금기", "pregnancy": "임부금기", "age": "특정연령대금기"}
STAGES = {"base": "학습 전", "adapter": "학습 후"}
MAX_NEW_TOKENS = 256
# 미리보기 HTML(dur-qa-graph-focus.html)의 제품명 인식 규칙과 같다.
PARTICLE = re.compile(r"(?:이라는|이라고|이랑|하고|에게서|에서는|으로는|까지는|부터는|에서|에게|께서|으로|과는|와는|로는"
                      r"|도|만|랑|과|와|의|은|는|이|가|을|를|에|로|께|부터|까지)(?!\w)")
ATTACHED = re.compile(r"[.%/+·-]\w")
# 유형을 고르지 않으면 질문에서 추정한다. 제품이 둘이면 병용, 아니면 임신·나이 표현을 본다.
PREGNANCY_WORDS = re.compile(r"임신|임부|임산|태아|출산|수유|모유|가임")
AGE_WORDS = re.compile(r"\d+\s*(?:살|세|개월)|나이|연령|아이|애기|아기|어린이|소아|유아|영아|신생아|청소년|노인|어르신|고령|초등|중학생|고등학생")
TOGETHER_WORDS = re.compile(r"같이|함께|병용|추가로|복용 중|먹고 있|쓰고 있|처방약|다른 약")


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", str(text or "")).lower().split())


def word_char(char):
    return char.isalnum() or char == "_" or unicodedata.category(char).startswith("M")


class KnowledgeGraph:
    def __init__(self, path=GRAPH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.aliases = defaultdict(set)
        for name, ids in data.get("product_aliases", {}).items():
            if normalize(name):
                self.aliases[normalize(name)].update(map(str, ids))
        self.products = {n["id"].split(":", 1)[1]: n["label"] for n in data["nodes"] if n["type"] == "product"}
        self.nodes = {n["id"]: n for n in data["nodes"]}
        self.edges = [(e["source"], e["target"]) for e in data["edges"]]
        self.neighbors = defaultdict(set)
        for source, target in self.edges:
            self.neighbors[source].add(target)
            self.neighbors[target].add(source)
        self.rules, self.by_scope = {}, defaultdict(list)
        for node in data["nodes"]:
            if node["type"] == "dur_rule" and node.get("kind") in KINDS:
                self.rules[node["id"]] = node
                self.by_scope[self.scope(node["kind"], node["product_ids"])].append(node)

    def label(self, node_id):
        node = self.nodes[node_id]
        if node["type"] != "dur_rule":
            return node["label"]
        return f"{KINDS[node['kind']]} · " + " + ".join(p["name"] for p in node.get("products", []))

    def _node(self, node_id, on_path):
        return {"id": node_id, "type": self.nodes[node_id]["type"], "label": self.label(node_id), "path": on_path}

    def focus(self, rule_id, context=2):
        """답변에 쓰인 경로(질문 제품 → 성분 → 규칙)와, 경로의 성분에 붙은 이웃 일부."""
        products = [f"product:{i}" for i in self.rules[rule_id]["product_ids"] if f"product:{i}" in self.nodes]
        ingredients = sorted(self.neighbors[rule_id])
        on_path = {rule_id, *products, *ingredients}
        nodes = [self._node(n, True) for n in [*products, *ingredients, rule_id]]
        edges = [[p, i] for p in products for i in ingredients if i in self.neighbors[p]]
        edges += [[i, rule_id] for i in ingredients]
        more, shown = {}, set()
        for ingredient in ingredients:
            others = sorted(n for n in self.neighbors[ingredient] if n not in on_path)
            # 같은 성분의 다른 금기 규칙과 같은 성분을 가진 다른 제품을 종류별로 몇 개씩 보여준다.
            picked = [n for kind in ("dur_rule", "product")
                      for n in [o for o in others if self.nodes[o]["type"] == kind][:context]]
            for node_id in picked:
                if node_id not in shown:
                    shown.add(node_id)
                    nodes.append(self._node(node_id, False))
                edges.append([node_id, ingredient] if self.nodes[node_id]["type"] == "product" else [ingredient, node_id])
            more[ingredient] = len(others) - len(picked)
        return {"nodes": nodes, "edges": edges, "more": more}

    def overview(self):
        """전체 그래프를 그리기 위한 최소 정보."""
        return {"nodes": [[n["id"], n["type"], self.label(n["id"])] for n in self.nodes.values()],
                "edges": [list(edge) for edge in self.edges]}

    @staticmethod
    def scope(kind, ids):
        return (kind, *sorted(map(str, ids)))

    @staticmethod
    def _boundary(text, start, end):
        if start and word_char(text[start - 1]):
            return False
        after = text[end:]
        if not after:
            return True
        if ATTACHED.match(after):
            return False
        return not word_char(after[0]) or bool(PARTICLE.match(after))

    def recognize(self, text):
        spans = []
        for name, ids in self.aliases.items():
            start = text.find(name)
            while start != -1:
                end = start + len(name)
                if self._boundary(text, start, end):
                    spans.append((start, end, name, ids))
                start = text.find(name, start + 1)
        spans.sort(key=lambda s: (-(s[1] - s[0]), s[0]))
        chosen = []
        for span in spans:
            if not any(span[0] < other[1] and span[1] > other[0] for other in chosen):
                chosen.append(span)
        return sorted(chosen)

    @staticmethod
    def guess_kind(question, product_count):
        if product_count >= 2:
            return "interaction"
        for kind, words in [("pregnancy", PREGNANCY_WORDS), ("age", AGE_WORDS), ("interaction", TOGETHER_WORDS)]:
            if words.search(question):
                return kind
        return None

    def lookup(self, question, kind="auto"):
        if not normalize(question):
            return {"status": "invalid", "message": "궁금한 약 이름이 들어간 질문을 입력해 주세요.", "rules": []}
        spans = self.recognize(normalize(question))
        found = [{"name": name, "ids": sorted(ids)} for _, _, name, ids in spans]
        if kind == "auto":
            kind = self.guess_kind(question, len({i for s in found for i in s["ids"]}))
            if kind is None:
                return {"status": "invalid", "products": found, "rules": [],
                        "message": "같이 먹어도 되는지, 임신 중인지, 나이가 어떻게 되는지 질문에 함께 적어 주세요."}
        if kind not in KINDS:
            return {"status": "invalid", "message": "금기 유형을 확인해 주세요.", "rules": []}
        result = self._lookup(found, kind)
        return dict(result, kind=kind, kind_label=KINDS[kind])

    def _lookup(self, found, kind):
        ambiguous = next((s for s in found if len(s["ids"]) > 1), None)
        if ambiguous:
            return {"status": "ambiguous", "products": found, "rules": [],
                    "message": f"‘{ambiguous['name']}’이라는 이름의 제품이 여러 개예요. 함량이나 제형까지 적어 주세요."}
        ids = sorted({i for s in found for i in s["ids"]})
        expected = 2 if kind == "interaction" else 1
        if len(ids) != expected:
            hint = ("함께 먹으려는 두 약의 정확한 제품명을 모두 적어 주세요." if kind == "interaction"
                    else "약의 정확한 제품명을 하나 적어 주세요.")
            return {"status": "missing", "products": found, "rules": [],
                    "message": f"{hint} (알아본 제품 {len(ids)}개)"}
        rules = self.by_scope.get(self.scope(kind, ids), [])
        names = " · ".join(self.products.get(i, i) for i in ids)
        if not rules:
            return {"status": "no_match", "products": found, "rules": [],
                    "message": f"‘{names}’의 {KINDS[kind]} 기록을 찾지 못했어요. 이 시연은 프로젝트 데이터셋에 있는 기록만 찾을 수 있어요."}
        return {"status": "found", "products": found, "message": f"{names} · {KINDS[kind]}",
                "rules": [{"id": r["id"], "source_rule_id": r["source_rule_id"], "evidence": r["evidence"],
                           "path": self.focus(r["id"])} for r in rules]}

    def examples(self, path):
        """학습에 쓰지 않은 Test 문항 중, 그래프 조회로 원래 근거를 그대로 찾는 질문."""
        kinds = {label: kind for kind, label in KINDS.items()}
        out = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            kind = kinds.get(row.get("category"))
            if not kind:
                continue
            result = self.lookup(row["question"], kind)
            rule = next((r for r in result["rules"] if r["evidence"] == row["evidence"]), None)
            if rule:
                out.append({"id": row["id"], "kind": kind, "question": row["question"],
                            "response_type": row["response_type"], "rule_id": rule["id"]})
        return out


class LiveModels:
    """GPU 서버용. 4bit 기반 모델 + LoRA 어댑터를 한 번 올리고 요청을 하나씩 처리한다."""

    def __init__(self, adapter):
        from baseline_eval import Generator
        from transformers import TextIteratorStreamer, set_seed

        self.generator = Generator(str(adapter))
        if self.generator.adapter is None:
            raise ValueError(f"LoRA 어댑터 폴더가 아닙니다: {adapter}")
        self.streamer_class, self.set_seed = TextIteratorStreamer, set_seed
        self.lock = threading.Lock()
        self.label = f"{self.generator.base_model_name} · {Path(adapter).parent.name}"

    def stream(self, stage, question, evidence):
        gen = self.generator
        with self.lock:
            self.set_seed(DEFAULT_SEED)
            inputs = gen.prepare_inputs(ANSWER_PROMPT, {"question": question, "evidence": evidence})
            streamer = self.streamer_class(gen.tokenizer, skip_prompt=True, skip_special_tokens=True)
            failure = []

            def run():
                try:
                    with gen.model.disable_adapter() if stage == "base" else nullcontext():
                        gen.generate_tokens(inputs, MAX_NEW_TOKENS, streamer=streamer)
                except Exception as error:  # 스트림을 닫아 대기 중인 요청이 끝나게 한다.
                    failure.append(error)
                    streamer.end()

            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            yield from streamer
            worker.join()
            if failure:
                raise failure[0]


class MockModels:
    """GPU 없이 화면 흐름을 확인하는 모의 생성기. 실제 모델 출력이 아니다."""
    label = "모의 생성기 (실제 모델 아님)"

    def __init__(self, delay=0.03):
        self.delay = delay

    def stream(self, stage, question, evidence):
        text = (f"[모의 답변 · {STAGES[stage]}] 서버에서 --adapter로 실행하면 이 자리에 실제 모델 답변이 "
                f"한 글자씩 나타납니다. 전달된 근거의 첫 줄: {evidence.splitlines()[0]}")
        for start in range(0, len(text), 4):
            time.sleep(self.delay)
            yield text[start:start + 4]


def make_handler(graph, models, examples):
    page = PAGE.replace("__MODEL__", json.dumps(models.label, ensure_ascii=False))
    overview = json.dumps(graph.overview(), ensure_ascii=False, separators=(",", ":"))

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, kind="application/json; charset=utf-8"):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code, value):
            self._send(code, json.dumps(value, ensure_ascii=False))

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= 20_000:
                raise ValueError("요청 본문이 비었거나 너무 큽니다.")
            return json.loads(self.rfile.read(length))

        def do_GET(self):
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/api/examples":
                self._json(200, examples)
            elif self.path == "/api/graph":
                self._send(200, overview)
            else:
                self._json(404, {"error": "없는 경로입니다."})

        def do_POST(self):
            try:
                body = self._body()
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            if self.path == "/api/lookup":
                return self._json(200, graph.lookup(body.get("question", ""), body.get("kind") or "auto"))
            if self.path != "/api/generate":
                return self._json(404, {"error": "없는 경로입니다."})
            rule = graph.rules.get(body.get("rule_id"))
            stage, question = body.get("stage"), str(body.get("question", "")).strip()
            if stage not in STAGES or rule is None or not question:
                return self._json(400, {"error": "질문, 근거 규칙, 모델 단계를 확인하세요."})
            # 근거는 브라우저가 보낸 문장이 아니라 그래프의 규칙에서 다시 가져온다.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            started, tokens = time.perf_counter(), 0

            def emit(value):
                self.wfile.write((json.dumps(value, ensure_ascii=False) + "\n").encode("utf-8"))
                self.wfile.flush()

            try:
                for piece in models.stream(stage, question, rule["evidence"]):
                    tokens += 1
                    emit({"text": piece})
                emit({"done": True, "seconds": round(time.perf_counter() - started, 1), "chunks": tokens})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                emit({"error": f"{type(error).__name__}: {error}"})

        def log_message(self, fmt, *args):
            sys.stderr.write("[demo] " + (fmt % args) + "\n")

    return Handler


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>알콩약콩 | 학습 전후 실시간 비교</title>
<style>
:root{--ink:#14302b;--muted:#5b716b;--line:#d3e3dd;--page:#f3f8f6;--green:#00745f;--deep:#0a3933;--base:#3d7690;--tuned:#b06a2c;
font-family:"Pretendard","Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--page);color:var(--ink);line-height:1.6}
main{max-width:1120px;margin:0 auto;padding:0 clamp(16px,4vw,40px) 56px}
.hero{text-align:center;padding:56px 0 26px}.brand{color:var(--green);font-weight:800;letter-spacing:.02em}
.hero h1{margin:6px 0 10px;font-size:clamp(2rem,4.6vw,3.1rem);letter-spacing:-.045em;line-height:1.2}
.tips{display:flex;flex-wrap:wrap;justify-content:center;gap:8px;margin:0;padding:0;list-style:none;color:var(--muted);font-size:.95rem}
.tips li{background:#fff;border:1px solid var(--line);border-radius:999px;padding:4px 14px}
.search{display:flex;gap:10px;background:#fff;border:2px solid var(--line);border-radius:20px;padding:10px 10px 10px 22px;
box-shadow:0 10px 30px rgba(10,57,51,.08);transition:border-color .15s}.search:focus-within{border-color:var(--green)}
.search textarea{flex:1;border:0;outline:0;resize:none;font:inherit;font-size:1.2rem;line-height:1.5;padding:10px 0;min-height:64px;color:inherit;background:transparent}
.search button{align-self:flex-end;border:0;border-radius:14px;background:var(--green);color:#fff;font:inherit;font-weight:800;font-size:1.05rem;padding:13px 26px;cursor:pointer}
.search button:disabled{opacity:.45;cursor:not-allowed}
.under{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-top:12px}
.kinds{display:flex;gap:6px;align-items:center;font-size:.9rem;color:var(--muted)}
.kinds button{border:1px solid var(--line);background:#fff;border-radius:999px;padding:4px 12px;font:inherit;color:var(--ink);cursor:pointer}
.kinds button[aria-pressed=true]{background:var(--ink);border-color:var(--ink);color:#fff}
.picker{position:relative}.picker>button{border:1px solid var(--line);background:#fff;border-radius:12px;padding:8px 14px;font:inherit;font-size:.92rem;color:var(--ink);cursor:pointer}
.panel{position:absolute;right:0;top:calc(100% + 6px);width:min(620px,92vw);max-height:340px;overflow-y:auto;background:#fff;border:1px solid var(--line);
border-radius:14px;box-shadow:0 14px 34px rgba(10,57,51,.16);z-index:5;padding:6px}
.panel h3{position:sticky;top:-6px;margin:0;background:#fff;padding:8px 10px 4px;font-size:.8rem;color:var(--muted)}
.panel button{display:flex;gap:10px;align-items:center;width:100%;text-align:left;border:0;background:none;border-radius:10px;padding:8px 10px;font:inherit;font-size:.93rem;color:var(--ink);cursor:pointer}
.panel button:hover,.panel button:focus-visible{background:#eef6f3;outline:0}
.panel .q{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}.tag{flex:none;font-size:.75rem;border-radius:6px;padding:1px 7px;background:#e7f1ee;color:var(--green)}
#status{margin:22px 0 0;text-align:center;color:var(--muted);min-height:1.6em}#status[data-state=error]{color:#b03a2e}
.basis{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(0,1fr);gap:16px;margin-top:14px;align-items:start}
.graph{background:#fff;border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.graph-head{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
.graph-head b{font-size:.85rem;color:var(--green)}.tabs{display:flex;gap:4px}
.tabs button{border:1px solid var(--line);background:#fff;border-radius:8px;padding:2px 10px;font:inherit;font-size:.8rem;color:var(--ink);cursor:pointer}
.tabs button[aria-selected=true]{background:var(--ink);border-color:var(--ink);color:#fff}
#focus{display:block;width:100%;height:auto;margin-top:6px}#overview{display:block;width:100%;height:330px;margin-top:6px}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:.78rem;color:var(--muted);margin-top:4px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:4px;vertical-align:-1px}
.evidence{background:#fff;border:1px solid var(--line);border-left:5px solid var(--green);border-radius:12px;padding:14px 18px}
.evidence b{font-size:.85rem;color:var(--green)}.evidence pre{white-space:pre-wrap;margin:6px 0 0;font:inherit;font-size:.95rem}
#rules{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}#rules button{border:1px solid var(--line);background:#fff;border-radius:8px;padding:2px 10px;font:inherit;font-size:.8rem;cursor:pointer}
#rules button[aria-pressed=true]{background:var(--ink);color:#fff;border-color:var(--ink)}
.answers{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.answer{background:#fff;border:1px solid var(--line);border-top:6px solid var(--base);border-radius:14px;padding:18px 20px;display:flex;flex-direction:column}
.answer.adapter{border-top-color:var(--tuned)}.answer header{display:flex;justify-content:space-between;align-items:baseline;gap:8px}
.answer h2{margin:0;font-size:1.15rem}.answer h2 span{font-weight:500;color:var(--muted);font-size:.9rem;margin-left:4px}
.answer small{color:var(--muted);font-variant-numeric:tabular-nums}
.answer .text{flex:1;white-space:pre-wrap;min-height:200px;margin-top:10px;font-size:1.04rem}
.answer .text.waiting{color:var(--muted)}.cursor::after{content:"▍";animation:blink 1s steps(1) infinite;color:var(--muted)}
@keyframes blink{50%{opacity:0}}
.again{align-self:flex-start;margin-top:10px;border:0;background:none;color:var(--muted);font:inherit;font-size:.85rem;text-decoration:underline;cursor:pointer;padding:0}
.again:disabled{opacity:.4;cursor:not-allowed}
footer{margin-top:26px;text-align:center;font-size:.8rem;color:var(--muted)}
@media(max-width:760px){.answers,.basis{grid-template-columns:1fr}.search{flex-direction:column}.search button{align-self:stretch}}
</style></head><body><main>
<section class="hero">
  <div class="brand">알콩약콩</div>
  <h1>약 먹기 전에, 먹어도 되는지 먼저 물어보세요!</h1>
  <ul class="tips"><li>약 이름은 정확하게</li><li>같이 먹어도 되는지</li><li>임신 중 복용</li><li>아이 나이별 복용</li></ul>
</section>
<form class="search" id="form">
  <textarea id="question" rows="2" placeholder="예) 씨트토린정을 먹으려고 해요. 지금 모모졸액을 사용 중인데 같이 먹어도 괜찮나요?" aria-label="질문"></textarea>
  <button id="ask" type="submit">질문하기</button>
</form>
<div class="under">
  <div class="kinds" role="group" aria-label="금기 유형">유형
    <button type="button" data-kind="auto" aria-pressed="true">자동</button><button type="button" data-kind="interaction" aria-pressed="false">같이 복용</button>
    <button type="button" data-kind="pregnancy" aria-pressed="false">임신</button><button type="button" data-kind="age" aria-pressed="false">나이</button></div>
  <div class="picker"><button type="button" id="open" aria-expanded="false">예시 질문 고르기 ▾</button>
    <div class="panel" id="panel" hidden></div></div>
</div>
<p id="status"></p>
<section id="result" hidden>
  <div class="basis">
    <div class="graph"><div class="graph-head"><b>지식그래프에서 근거를 찾은 경로</b>
      <div class="tabs" role="tablist"><button type="button" role="tab" data-view="focus" aria-selected="true">답변에 쓰인 경로</button>
        <button type="button" role="tab" data-view="overview" aria-selected="false">전체 그래프</button></div></div>
      <svg id="focus" role="img" aria-label="답변에 쓰인 지식그래프 경로"></svg><canvas id="overview" hidden></canvas>
      <div class="legend"><span><i style="background:var(--base)"></i>제품</span><span><i style="background:var(--green)"></i>성분</span>
        <span><i style="background:var(--tuned)"></i>DUR 금기 규칙</span><span id="graph-note"></span></div></div>
    <div class="evidence"><b>찾은 DUR 근거 · 두 모델에 똑같이 전달해요</b><div id="rules"></div><pre id="evidence"></pre></div>
  </div>
  <div class="answers">
    <article class="answer base"><header><h2>Kanana<span>학습 전</span></h2><small id="base-time"></small></header>
      <div class="text waiting" id="base-text"></div><button type="button" class="again" data-stage="base">이 답변만 다시 생성</button></article>
    <article class="answer adapter"><header><h2>Kanana r32<span>학습 후</span></h2><small id="adapter-time"></small></header>
      <div class="text waiting" id="adapter-text"></div><button type="button" class="again" data-stage="adapter">이 답변만 다시 생성</button></article>
  </div>
</section>
<footer><span id="model"></span> · 예시는 학습에 쓰지 않은 Test 문항이에요 · 이 시연은 의료 판단을 대신하지 않아요</footer>
</main>
<script>
const MODEL = __MODEL__;
const $ = id => document.getElementById(id);
const LABELS = {interaction: "같이 복용", pregnancy: "임신", age: "나이"};
$("model").textContent = MODEL;
let examples = [], current = null, busy = false, kind = "auto";
function setStatus(text, state) { $("status").textContent = text; $("status").dataset.state = state || ""; }
function setBusy(value) {
  busy = value; $("ask").disabled = value;
  for (const b of document.querySelectorAll(".again")) b.disabled = value || !current;
}
function setKind(value) { kind = value; for (const b of document.querySelectorAll(".kinds button")) b.setAttribute("aria-pressed", String(b.dataset.kind === value)); }
function clearAnswer(stage, text) { const box = $(stage + "-text"); box.textContent = text || ""; box.className = "text waiting"; $(stage + "-time").textContent = ""; }
function choose(rule) {
  current = rule; $("evidence").textContent = rule.evidence; drawGraph();
  for (const b of $("rules").children) b.setAttribute("aria-pressed", String(b.dataset.id === rule.id));
}
async function ask(preferred, forcedKind) {
  if (busy) return;
  const question = $("question").value.trim();
  if (!question) { $("question").focus(); setStatus("궁금한 약 이름이 들어간 질문을 입력해 주세요.", "error"); return; }
  current = null; $("result").hidden = true; setBusy(true); setStatus("지식그래프에서 근거를 찾고 있어요…");
  let result;
  try {
    const response = await fetch("/api/lookup", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question, kind: forcedKind || kind})});
    result = await response.json();
  } catch (error) { setStatus("근거를 찾지 못했어요: " + error, "error"); setBusy(false); return; }
  if (result.status !== "found") { setStatus(result.message || result.error, "error"); setBusy(false); return; }
  setStatus(result.message);
  $("rules").replaceChildren();
  if (result.rules.length > 1) for (const rule of result.rules) {
    const b = document.createElement("button"); b.type = "button"; b.dataset.id = rule.id; b.textContent = rule.source_rule_id;
    b.addEventListener("click", () => { if (!busy) { choose(rule); generate(["base", "adapter"]); } });
    $("rules").append(b);
  }
  choose(result.rules.find(r => r.id === preferred) || result.rules[0]);
  $("result").hidden = false;
  await generate(["base", "adapter"], true);
}
async function stream(stage) {
  const box = $(stage + "-text"), timer = $(stage + "-time");
  box.textContent = ""; box.className = "text cursor"; timer.textContent = "0.0초";
  const started = performance.now();
  const tick = setInterval(() => { timer.textContent = ((performance.now() - started) / 1000).toFixed(1) + "초"; }, 100);
  try {
    const response = await fetch("/api/generate", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({stage, question: $("question").value.trim(), rule_id: current.id})});
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.getReader(), decoder = new TextDecoder(); let buffer = "";
    for (;;) {
      const {value, done} = await reader.read(); if (done) break;
      buffer += decoder.decode(value, {stream: true}); const lines = buffer.split("\n"); buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue; const event = JSON.parse(line);
        if (event.text) box.textContent += event.text;
        if (event.error) throw new Error(event.error);
        if (event.done) { clearInterval(tick); timer.textContent = event.seconds + "초"; }
      }
    }
  } catch (error) { box.textContent += "\n[오류] " + error.message; timer.textContent = "실패"; }
  clearInterval(tick); box.className = "text";
}
async function generate(stages, locked) {
  if (!current || (busy && !locked)) return;
  setBusy(true);
  for (const stage of stages) clearAnswer(stage, "차례를 기다리는 중…");
  for (const stage of stages) await stream(stage);
  setBusy(false);
}
const COLORS = {product: "#3d7690", ingredient: "#00745f", dur_rule: "#b06a2c"};
const SVGNS = "http://www.w3.org/2000/svg";
let view = "focus", overview = null, layout = null;
function svg(tag, attrs, text) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== undefined) el.textContent = text;
  return el;
}
function shorten(text, n) { return text.length > n ? text.slice(0, n - 1) + "…" : text; }
function drawFocus() {
  const {nodes, edges, more} = current.path, box = $("focus"), W = 540, row = 40, column = {product: 0, ingredient: 1, dur_rule: 2};
  const xs = [78, 268, 448], counts = [0, 0, 0], at = {};
  for (const node of nodes) { const c = column[node.type]; at[node.id] = {x: xs[c], y: 34 + counts[c]++ * row, node}; }
  const H = Math.max(...counts) * row + 30;
  box.setAttribute("viewBox", `0 0 ${W} ${H}`); box.replaceChildren();
  ["질문 속 제품", "성분", "DUR 금기 규칙"].forEach((t, i) => box.append(svg("text", {x: xs[i], y: 13, "text-anchor": "middle", "font-size": 12, fill: "#5b716b"}, t)));
  for (const [a, b] of edges) {
    const p = at[a], q = at[b], hot = p.node.path && q.node.path, mid = (p.x + q.x) / 2;
    box.append(svg("path", {d: `M${p.x} ${p.y} C${mid} ${p.y} ${mid} ${q.y} ${q.x} ${q.y}`, fill: "none",
      stroke: hot ? "#00745f" : "#c9d8d3", "stroke-width": hot ? 3 : 1.2, "stroke-dasharray": hot ? "" : "4 4"}));
  }
  for (const {x, y, node} of Object.values(at)) {
    const w = node.type === "ingredient" ? 120 : 150, g = svg("g", {opacity: node.path ? 1 : .55});
    g.append(svg("title", {}, node.label));
    g.append(svg("rect", {x: x - w / 2, y: y - 14, width: w, height: 28, rx: node.type === "ingredient" ? 14 : 7,
      fill: node.path ? COLORS[node.type] : "#fff", stroke: COLORS[node.type], "stroke-width": node.path ? 0 : 1.2}));
    g.append(svg("text", {x, y: y + 4.5, "text-anchor": "middle", "font-size": 13, "font-weight": node.path ? 700 : 400,
      fill: node.path ? "#fff" : "#14302b"}, shorten(node.label, node.type === "ingredient" ? 9 : 11)));
    box.append(g);
  }
  const hidden = Object.values(more).reduce((a, b) => a + b, 0);
  $("graph-note").textContent = hidden ? `· 같은 성분에 연결된 노드 ${hidden}개는 생략` : "";
}
function computeLayout() {
  const pos = {}, nb = {}, type = {}, label = {};
  for (const [id, t, l] of overview.nodes) { type[id] = t; label[id] = l; nb[id] = []; }
  for (const [a, b] of overview.edges) { nb[a].push(b); nb[b].push(a); }
  const ingredients = overview.nodes.filter(n => n[1] === "ingredient").map(n => n[0]).sort((a, b) => nb[b].length - nb[a].length);
  ingredients.forEach((id, k) => { const r = 26 * Math.sqrt(k + .5), t = k * 2.39996; pos[id] = [r * Math.cos(t), r * Math.sin(t)]; });
  const hash = s => { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return (h >>> 0) / 4294967296; };
  for (const [id, t] of overview.nodes) {
    if (t === "ingredient") continue;
    const anchors = nb[id].filter(n => pos[n] && type[n] === "ingredient");
    const cx = anchors.reduce((s, n) => s + pos[n][0], 0) / (anchors.length || 1), cy = anchors.reduce((s, n) => s + pos[n][1], 0) / (anchors.length || 1);
    const a = hash(id) * 6.283, d = 6 + hash(id + "r") * (anchors.length > 1 ? 10 : 24);
    pos[id] = [cx + d * Math.cos(a), cy + d * Math.sin(a)];
  }
  // 격자로 가까운 노드끼리만 밀어내는 간단한 힘 기반 배치. 한 번만 계산한다.
  const ids = Object.keys(pos), cell = 18;
  for (let step = 0; step < 160; step++) {
    const heat = 1 - step / 160, grid = new Map(), move = {};
    for (const id of ids) { move[id] = [0, 0]; const key = Math.floor(pos[id][0] / cell) + "," + Math.floor(pos[id][1] / cell); (grid.get(key) || grid.set(key, []).get(key)).push(id); }
    for (const id of ids) {
      const [x, y] = pos[id], gx = Math.floor(x / cell), gy = Math.floor(y / cell);
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (const other of grid.get((gx + dx) + "," + (gy + dy)) || []) {
        if (other === id) continue;
        const ox = x - pos[other][0], oy = y - pos[other][1], d2 = ox * ox + oy * oy + .01;
        if (d2 < cell * cell) { const f = 60 / d2; move[id][0] += ox * f; move[id][1] += oy * f; }
      }
    }
    for (const [a, b] of overview.edges) {
      const ox = pos[b][0] - pos[a][0], oy = pos[b][1] - pos[a][1], d = Math.hypot(ox, oy) + .01, f = (d - 14) * .04 / d;
      move[a][0] += ox * f; move[a][1] += oy * f; move[b][0] -= ox * f; move[b][1] -= oy * f;
    }
    for (const id of ids) {
      const m = move[id], g = .004, len = Math.hypot(m[0], m[1]) || 1, cap = Math.min(len, 6 * heat + .5);
      pos[id][0] += m[0] / len * cap - pos[id][0] * g; pos[id][1] += m[1] / len * cap - pos[id][1] * g;
    }
  }
  const xs = Object.values(pos).map(p => p[0]), ys = Object.values(pos).map(p => p[1]);
  return {pos, type, label, nb, bounds: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]};
}
async function drawOverview() {
  if (!overview) { overview = await fetch("/api/graph").then(r => r.json()); layout = computeLayout(); }
  const canvas = $("overview"), ratio = devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * ratio; canvas.height = H * ratio;
  const ctx = canvas.getContext("2d"); ctx.scale(ratio, ratio); ctx.clearRect(0, 0, W, H);
  const [x0, y0, x1, y1] = layout.bounds, k = Math.min((W - 30) / (x1 - x0), (H - 30) / (y1 - y0));
  const P = id => [15 + (layout.pos[id][0] - x0) * k + (W - 30 - (x1 - x0) * k) / 2, 15 + (layout.pos[id][1] - y0) * k];
  const hot = new Set(current ? current.path.nodes.filter(n => n.path).map(n => n.id) : []);
  ctx.strokeStyle = "rgba(20,48,43,.08)"; ctx.lineWidth = .6; ctx.beginPath();
  for (const [a, b] of overview.edges) { const p = P(a), q = P(b); ctx.moveTo(...p); ctx.lineTo(...q); }
  ctx.stroke();
  for (const [id, t] of overview.nodes) { const [x, y] = P(id); ctx.fillStyle = COLORS[t] + (hot.size ? "66" : "aa"); ctx.beginPath(); ctx.arc(x, y, t === "ingredient" ? 2.8 : 1.6, 0, 6.283); ctx.fill(); }
  ctx.strokeStyle = "#e0262d"; ctx.lineWidth = 3; ctx.lineCap = "round"; ctx.beginPath();
  for (const [a, b] of overview.edges) if (hot.has(a) && hot.has(b)) { ctx.moveTo(...P(a)); ctx.lineTo(...P(b)); }
  ctx.stroke();
  for (const id of hot) {
    const [x, y] = P(id); ctx.fillStyle = COLORS[layout.type[id]]; ctx.strokeStyle = "#fff"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.arc(x, y, 6, 0, 6.283); ctx.fill(); ctx.stroke();
  }
  // 이름표는 경로 오른쪽 바깥에 세로로 겹치지 않게 놓고 가는 선으로 잇는다.
  ctx.font = "600 12px Pretendard, 'Noto Sans KR', sans-serif";
  const marks = [...hot].map(id => ({id, p: P(id)})).sort((a, b) => a.p[1] - b.p[1]);
  const right = Math.max(...marks.map(m => m.p[0])) + 26, lx = Math.min(right, W - 150);
  let last = -Infinity;
  for (const m of marks) {
    const ly = Math.max(m.p[1], last + 20); last = ly;
    const text = shorten(layout.label[m.id], 15), w = ctx.measureText(text).width + 12;
    ctx.strokeStyle = "#e0262d88"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(...m.p); ctx.lineTo(lx, ly); ctx.stroke();
    ctx.fillStyle = "#fff"; ctx.strokeStyle = COLORS[layout.type[m.id]]; ctx.lineWidth = 1.5;
    ctx.beginPath(); ctx.roundRect(lx, ly - 10, w, 20, 6); ctx.fill(); ctx.stroke();
    ctx.fillStyle = "#14302b"; ctx.fillText(text, lx + 6, ly + 4);
  }
  $("graph-note").textContent = `· 전체 노드 ${overview.nodes.length.toLocaleString()}개 · 연결 ${overview.edges.length.toLocaleString()}개 중 빨간 선이 이번 근거`;
}
function drawGraph() {
  if (!current) return;
  $("focus").toggleAttribute("hidden", view !== "focus"); $("overview").hidden = view !== "overview";
  for (const b of document.querySelectorAll(".tabs button")) b.setAttribute("aria-selected", String(b.dataset.view === view));
  if (view === "focus") drawFocus(); else drawOverview();
}
for (const b of document.querySelectorAll(".tabs button")) b.addEventListener("click", () => { view = b.dataset.view; drawGraph(); });
addEventListener("resize", () => { if (view === "overview" && current) drawOverview(); });
$("form").addEventListener("submit", event => { event.preventDefault(); ask(); });
$("question").addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask(); }
});
for (const b of document.querySelectorAll(".kinds button")) b.addEventListener("click", () => setKind(b.dataset.kind));
for (const b of document.querySelectorAll(".again")) b.addEventListener("click", () => generate([b.dataset.stage]));
function togglePanel(open) { $("panel").hidden = !open; $("open").setAttribute("aria-expanded", String(open)); }
$("open").addEventListener("click", event => { event.stopPropagation(); togglePanel($("panel").hidden); });
document.addEventListener("click", event => { if (!$("panel").contains(event.target)) togglePanel(false); });
document.addEventListener("keydown", event => { if (event.key === "Escape") togglePanel(false); });
fetch("/api/examples").then(r => r.json()).then(list => {
  examples = list;
  for (const [k, label] of Object.entries(LABELS)) {
    const items = list.filter(e => e.kind === k); if (!items.length) continue;
    const head = document.createElement("h3"); head.textContent = label + " · " + items.length + "개"; $("panel").append(head);
    for (const ex of items) {
      const b = document.createElement("button"); b.type = "button"; b.title = ex.question;
      const tag = document.createElement("span"); tag.className = "tag"; tag.textContent = ex.response_type;
      const q = document.createElement("span"); q.className = "q"; q.textContent = ex.question;
      b.append(tag, q);
      b.addEventListener("click", () => { togglePanel(false); $("question").value = ex.question; ask(ex.rule_id, ex.kind); });
      $("panel").append(b);
    }
  }
});
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--adapter", type=Path, help="선정 LoRA 어댑터 폴더 (adapter_config.json 포함)")
    mode.add_argument("--mock", action="store_true", help="GPU 없이 모의 답변으로 화면만 확인")
    parser.add_argument("--graph", type=Path, default=GRAPH)
    parser.add_argument("--examples", type=Path, default=ROOT / "data/test.jsonl")
    parser.add_argument("--host", default="127.0.0.1", help="기본값은 서버 내부에서만 접속. SSH 포트 포워딩 권장")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    graph = KnowledgeGraph(args.graph)
    examples = graph.examples(args.examples)
    models = MockModels() if args.mock else LiveModels(args.adapter)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(graph, models, examples))
    print(f"{models.label} · 예시 {len(examples)}개 · http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
