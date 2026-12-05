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
        self.rules, self.by_scope = {}, defaultdict(list)
        for node in data["nodes"]:
            if node["type"] == "dur_rule" and node.get("kind") in KINDS:
                self.rules[node["id"]] = node
                self.by_scope[self.scope(node["kind"], node["product_ids"])].append(node)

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

    def lookup(self, question, kind):
        if kind not in KINDS or not normalize(question):
            return {"status": "invalid", "message": "제품명이 들어간 질문과 금기 유형을 입력해 주세요.", "rules": []}
        spans = self.recognize(normalize(question))
        found = [{"name": name, "ids": sorted(ids)} for _, _, name, ids in spans]
        ambiguous = next((s for s in found if len(s["ids"]) > 1), None)
        if ambiguous:
            return {"status": "ambiguous", "products": found, "rules": [],
                    "message": f"‘{ambiguous['name']}’에 품목이 여러 개 연결돼 있어요. 함량이나 제형까지 넣어 주세요."}
        ids = sorted({i for s in found for i in s["ids"]})
        expected = 2 if kind == "interaction" else 1
        if len(ids) != expected:
            return {"status": "missing", "products": found, "rules": [],
                    "message": f"{KINDS[kind]} 조회에는 정확한 제품명 {expected}개가 필요해요. 확인된 제품은 {len(ids)}개예요."}
        rules = self.by_scope.get(self.scope(kind, ids), [])
        names = " · ".join(self.products.get(i, i) for i in ids)
        if not rules:
            return {"status": "no_match", "products": found, "rules": [],
                    "message": f"‘{names}’에 해당하는 {KINDS[kind]} 기록을 우리 데이터셋에서 찾지 못했어요."}
        return {"status": "found", "products": found, "message": f"{names} · {KINDS[kind]} 근거 {len(rules)}건",
                "rules": [{"id": r["id"], "source_rule_id": r["source_rule_id"], "evidence": r["evidence"]}
                          for r in rules]}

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
            else:
                self._json(404, {"error": "없는 경로입니다."})

        def do_POST(self):
            try:
                body = self._body()
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            if self.path == "/api/lookup":
                return self._json(200, graph.lookup(body.get("question", ""), body.get("kind", "")))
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
:root{--ink:#16322e;--muted:#516862;--line:#c6dbd4;--page:#eef5f3;--green:#006755;--base:#39738b;--tuned:#a8642a;
font-family:"Pretendard","Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif}
*{box-sizing:border-box}body{margin:0;background:var(--page);color:var(--ink);line-height:1.6}
header{background:#0a3933;color:#fff;padding:20px clamp(16px,4vw,48px)}header h1{margin:0;font-size:1.7rem;letter-spacing:-.03em}
header p{margin:4px 0 0;color:#cfe8e0;font-size:.92rem}main{max-width:1280px;margin:0 auto;padding:20px clamp(16px,4vw,48px) 48px}
.card{background:#fff;border:1px solid var(--line);border-radius:12px;padding:18px}
label{font-weight:700;font-size:.9rem}textarea,select{width:100%;font:inherit;border:1px solid var(--line);border-radius:8px;padding:10px;color:inherit;background:#fff}
textarea{min-height:76px;resize:vertical}.row{display:grid;grid-template-columns:1fr 200px;gap:12px;margin-top:6px}
.actions{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;align-items:center}
button{font:inherit;border:0;border-radius:8px;padding:9px 16px;cursor:pointer;background:var(--green);color:#fff;font-weight:700}
button.secondary{background:#e3eeea;color:var(--ink)}button:disabled{opacity:.45;cursor:not-allowed}
#status{color:var(--muted);font-size:.92rem}#status[data-state=found]{color:var(--green)}#status[data-state=error]{color:#a33}
.evidence{margin-top:14px}.evidence pre{white-space:pre-wrap;background:#f4f8f7;border:1px solid var(--line);border-radius:8px;padding:12px;margin:6px 0 0;font:inherit;font-size:.93rem}
#rules{display:flex;flex-wrap:wrap;gap:6px;margin-top:6px}#rules button{background:#e3eeea;color:var(--ink);font-weight:500;padding:5px 10px;font-size:.85rem}
#rules button[aria-pressed=true]{background:var(--ink);color:#fff}
.answers{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.answer{border-top:5px solid var(--base)}.answer.adapter{border-top-color:var(--tuned)}
.answer h2{margin:0;font-size:1.15rem;display:flex;justify-content:space-between;align-items:center;gap:8px}
.answer h2 small{font-weight:500;color:var(--muted);font-size:.85rem}
.answer .text{white-space:pre-wrap;min-height:180px;margin-top:10px;font-size:1rem}
.answer .text.waiting{color:var(--muted)}.cursor::after{content:"▍";animation:blink 1s steps(1) infinite;color:var(--muted)}
@keyframes blink{50%{opacity:0}}.meta{font-size:.82rem;color:var(--muted);margin-top:8px}
footer{margin-top:18px;font-size:.82rem;color:var(--muted)}
@media(max-width:820px){.row,.answers{grid-template-columns:1fr}}
</style></head><body>
<header><h1>알콩약콩 · 학습 전후 실시간 비교</h1>
<p>같은 질문과 지식그래프에서 찾은 같은 DUR 근거를 두 모델에 넣습니다 · <span id="model"></span></p></header>
<main>
<section class="card">
  <label for="example">Test 문항 예시 (학습에 쓰지 않은 질문)</label>
  <select id="example"><option value="">직접 입력하거나 예시를 고르세요</option></select>
  <div class="row">
    <div><label for="question">질문</label><textarea id="question" placeholder="제품명이 들어간 질문을 입력하세요"></textarea></div>
    <div><label for="kind">금기 유형</label><select id="kind">
      <option value="interaction">병용금기</option><option value="pregnancy">임부금기</option><option value="age">특정연령대금기</option></select></div>
  </div>
  <div class="actions"><button id="lookup" type="button" class="secondary">근거 찾기</button>
    <button id="both" type="button" disabled>두 모델 답변 생성</button><span id="status"></span></div>
  <div class="evidence" id="evidence-box" hidden><label>지식그래프 DUR 근거 (두 모델에 똑같이 전달)</label>
    <div id="rules"></div><pre id="evidence"></pre></div>
</section>
<section class="answers">
  <article class="card answer base"><h2>Kanana 학습 전 <small id="base-time"></small></h2>
    <div class="text waiting" id="base-text">근거를 찾은 뒤 답변을 생성하세요.</div>
    <div class="actions"><button type="button" class="secondary one" data-stage="base" disabled>이 모델만 생성</button></div></article>
  <article class="card answer adapter"><h2>Kanana r32 학습 후 <small id="adapter-time"></small></h2>
    <div class="text waiting" id="adapter-text">근거를 찾은 뒤 답변을 생성하세요.</div>
    <div class="actions"><button type="button" class="secondary one" data-stage="adapter" disabled>이 모델만 생성</button></div></article>
</section>
<footer>탐욕적 디코딩 · 최대 256토큰 · seed 42 · 정량 평가와 같은 프롬프트. 근거는 프로젝트 QA 데이터셋에 포함된 제품만 찾을 수 있습니다. 의료 판단을 대신하지 않습니다.</footer>
</main>
<script>
const MODEL = __MODEL__;
const $ = id => document.getElementById(id);
$("model").textContent = MODEL;
let examples = [], current = null, busy = false;
const buttons = () => [$("both"), ...document.querySelectorAll("button.one")];
function setStatus(text, state) { $("status").textContent = text; $("status").dataset.state = state || ""; }
function setBusy(value) { busy = value; $("lookup").disabled = value; for (const b of buttons()) b.disabled = value || !current; }
function resetAnswers(text) {
  for (const stage of ["base", "adapter"]) { $(stage + "-text").textContent = text; $(stage + "-text").className = "text waiting"; $(stage + "-time").textContent = ""; }
}
function choose(rule) {
  current = rule; $("evidence").textContent = rule.evidence;
  for (const b of $("rules").children) b.setAttribute("aria-pressed", String(b.dataset.id === rule.id));
}
async function lookup(preferred) {
  current = null; $("evidence-box").hidden = true; setBusy(true); resetAnswers("근거를 찾은 뒤 답변을 생성하세요.");
  try {
    const response = await fetch("/api/lookup", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: $("question").value, kind: $("kind").value})});
    const result = await response.json();
    setStatus(result.message || result.error, result.status === "found" ? "found" : "error");
    if (result.status === "found") {
      $("rules").replaceChildren();
      if (result.rules.length > 1) for (const rule of result.rules) {
        const b = document.createElement("button"); b.type = "button"; b.dataset.id = rule.id; b.textContent = rule.source_rule_id;
        b.addEventListener("click", () => { if (!busy) { choose(rule); resetAnswers("근거를 바꿨어요. 답변을 다시 생성하세요."); } });
        $("rules").append(b);
      }
      choose(result.rules.find(r => r.id === preferred) || result.rules[0]); $("evidence-box").hidden = false;
    }
  } catch (error) { setStatus("조회 실패: " + error, "error"); }
  setBusy(false);
}
async function generate(stage) {
  const box = $(stage + "-text"), timer = $(stage + "-time");
  box.textContent = ""; box.className = "text cursor"; timer.textContent = "생성 중…";
  const started = performance.now();
  const tick = setInterval(() => { timer.textContent = ((performance.now() - started) / 1000).toFixed(1) + "초"; }, 100);
  try {
    const response = await fetch("/api/generate", {method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({stage, question: $("question").value, rule_id: current.id})});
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
async function run(stages) {
  if (!current || busy) return; setBusy(true);
  for (const stage of ["base", "adapter"]) if (!stages.includes(stage)) { $(stage + "-text").textContent = ""; $(stage + "-time").textContent = ""; }
  for (const stage of stages) await generate(stage);
  setBusy(false);
}
$("lookup").addEventListener("click", () => lookup());
$("both").addEventListener("click", () => run(["base", "adapter"]));
for (const b of document.querySelectorAll("button.one")) b.addEventListener("click", () => run([b.dataset.stage]));
$("question").addEventListener("input", () => { current = null; setBusy(false); });
$("kind").addEventListener("change", () => { current = null; setBusy(false); });
$("example").addEventListener("change", () => {
  const ex = examples.find(e => e.id === $("example").value); if (!ex) return;
  $("question").value = ex.question; $("kind").value = ex.kind; lookup(ex.rule_id);
});
fetch("/api/examples").then(r => r.json()).then(list => {
  examples = list; const labels = {interaction: "병용금기", pregnancy: "임부금기", age: "특정연령대금기"};
  for (const [kind, label] of Object.entries(labels)) {
    const group = document.createElement("optgroup"); group.label = label;
    for (const ex of list.filter(e => e.kind === kind)) {
      const option = document.createElement("option"); option.value = ex.id;
      option.textContent = ex.id + " · " + ex.response_type + " · " + ex.question; group.append(option);
    }
    $("example").append(group);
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
