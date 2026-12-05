"""실시간 시연 서버: 지식그래프 근거 조회 → Kanana 학습 전·선정 어댑터 답변을 브라우저에 스트리밍한다.

서버(GPU):  python scripts/demo_app.py --adapter runs/seed42/kanana-2-3b-instruct-r32/adapter
노트북:     ssh -L 7860:localhost:7860 <서버>  후 http://localhost:7860 접속
화면 확인:  python scripts/demo_app.py --mock   (GPU·torch 없이 조회와 화면만 동작, 답변은 모의 문장)
화면 수정:  scripts/demo_app.html을 고친 뒤 브라우저 새로고침 (파이썬을 고쳤을 때만 서버 재시작)

기반 모델을 한 번만 올리고, 학습 전 답변은 같은 모델에서 어댑터를 끈 상태로 생성한다.
프롬프트·탐욕적 디코딩·최대 256토큰·seed는 정량 평가(baseline_eval.py)와 같다.
"""
import argparse
import html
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
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baseline_eval import ANSWER_PROMPT, DEFAULT_SEED  # noqa: E402

GRAPH = ROOT / "results/final-seed42/demo/knowledge-graph/dur-qa-graph.json"
# 화면은 요청마다 이 파일을 다시 읽는다. HTML·CSS·JS만 고쳤다면 서버를 다시 켜지 않고 새로고침하면 된다.
PAGE = Path(__file__).with_name("demo_app.html")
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
        node = self.nodes[node_id]
        return {"id": node_id, "type": node["type"], "label": self.label(node_id), "path": on_path,
                "degree": len(self.neighbors[node_id])}

    def focus(self, rule_id):
        """답변에 쓰인 경로: 질문 속 제품 → 성분 → 규칙. 이웃은 화면에서 노드를 눌러 펼친다."""
        products = [f"product:{i}" for i in self.rules[rule_id]["product_ids"] if f"product:{i}" in self.nodes]
        ingredients = sorted(self.neighbors[rule_id])
        edges = [[p, i] for p in products for i in ingredients if i in self.neighbors[p]]
        edges += [[i, rule_id] for i in ingredients]
        return {"nodes": [self._node(n, True) for n in [*products, *ingredients, rule_id]], "edges": edges,
                "total": {"nodes": len(self.nodes), "edges": len(self.edges)}}

    def node(self, node_id):
        """노드 하나의 정보와 모든 이웃. 규칙이면 근거 문장과 데이터셋에서 쓰인 문항 수를 함께 준다."""
        if node_id not in self.nodes:
            return None
        order = {"dur_rule": 0, "product": 1, "ingredient": 2}
        neighbors = sorted(self.neighbors[node_id], key=lambda n: (order[self.nodes[n]["type"]], self.label(n), n))
        info = dict(self._node(node_id, False), neighbors=[self._node(n, False) for n in neighbors])
        node = self.nodes[node_id]
        if node["type"] == "dur_rule":
            splits = defaultdict(int)
            for source in node.get("qa_sources", []):
                splits[source["split"]] += 1
            info.update(kind_label=KINDS[node["kind"]], evidence=node["evidence"],
                        source_rule_id=node["source_rule_id"], splits=dict(splits))
        return info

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


def render_page(path, label):
    try:
        page = Path(path).read_text(encoding="utf-8")
    except OSError as error:
        return 500, f"<!DOCTYPE html><meta charset='utf-8'><p>시연 화면 파일을 읽지 못했습니다: {html.escape(str(error))}</p>"
    return 200, page.replace("__MODEL__", json.dumps(label, ensure_ascii=False))


def make_handler(graph, models, examples, page_path=PAGE):

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, body, kind="application/json; charset=utf-8"):
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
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
                self._send(*render_page(page_path, models.label), "text/html; charset=utf-8")
            elif self.path == "/api/examples":
                self._json(200, examples)
            elif self.path.startswith("/api/node?"):
                info = graph.node(parse_qs(urlparse(self.path).query).get("id", [""])[0])
                self._json(200, info) if info else self._json(404, {"error": "없는 노드입니다."})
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
