"""No GPU required: graph lookup, Test examples and the streaming HTTP flow with the mock generator."""
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen

from scripts.demo_app import GRAPH, KnowledgeGraph, MockModels, make_handler, render_page

GRAPH_DATA = {
    "product_aliases": {"가상하나정": ["1"], "가상둘액": ["2"], "같은이름정": ["3", "4"], "가상셋정": ["5"]},
    "nodes": [
        {"id": "product:1", "type": "product", "label": "가상하나정"},
        {"id": "product:2", "type": "product", "label": "가상둘액"},
        {"id": "product:5", "type": "product", "label": "가상셋정"},
        {"id": "ingredient:A", "type": "ingredient", "label": "성분A"},
        {"id": "ingredient:B", "type": "ingredient", "label": "성분B"},
        {"id": "rule:ab", "type": "dur_rule", "kind": "interaction", "product_ids": ["2", "1"],
         "products": [{"name": "가상둘액"}, {"name": "가상하나정"}],
         "source_rule_id": "CB:1", "evidence": "[병용금기] 성분A – 성분B: 가상 사유"},
        {"id": "rule:a", "type": "dur_rule", "kind": "pregnancy", "product_ids": ["1"],
         "products": [{"name": "가상하나정"}], "source_rule_id": "PW:1", "evidence": "[임부금기] 성분A: 첫째 기록"},
        {"id": "rule:a2", "type": "dur_rule", "kind": "pregnancy", "product_ids": ["1"],
         "products": [{"name": "가상하나정"}], "source_rule_id": "PW:2", "evidence": "[임부금기] 성분A: 둘째 기록"},
    ],
    "edges": [
        {"source": "product:1", "target": "ingredient:A", "type": "contains"},
        {"source": "product:2", "target": "ingredient:B", "type": "contains"},
        {"source": "product:5", "target": "ingredient:A", "type": "contains"},
        {"source": "ingredient:A", "target": "rule:ab", "type": "has_dur_rule"},
        {"source": "ingredient:B", "target": "rule:ab", "type": "has_dur_rule"},
        {"source": "ingredient:A", "target": "rule:a", "type": "has_dur_rule"},
        {"source": "ingredient:A", "target": "rule:a2", "type": "has_dur_rule"},
    ],
}


class GraphLookupTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "graph.json").write_text(json.dumps(GRAPH_DATA, ensure_ascii=False), encoding="utf-8")
        self.graph = KnowledgeGraph(self.root / "graph.json")

    def test_interaction_needs_both_products_in_any_order(self):
        result = self.graph.lookup("가상둘액을 쓰는데 가상하나정이랑 같이 먹어도 돼요?", "interaction")
        self.assertEqual(result["status"], "found")
        self.assertEqual([r["id"] for r in result["rules"]], ["rule:ab"])
        self.assertEqual(self.graph.lookup("가상하나정만 먹어요", "interaction")["status"], "missing")

    def test_name_boundaries_ambiguity_and_unknown_scope(self):
        self.assertEqual(self.graph.lookup("가상하나정이 임신 중에 괜찮나요?", "pregnancy")["status"], "found")
        self.assertEqual(self.graph.lookup("가상하나정제를 먹어요", "pregnancy")["status"], "missing")
        self.assertEqual(self.graph.lookup("같은이름정을 먹어요", "pregnancy")["status"], "ambiguous")
        self.assertEqual(self.graph.lookup("가상셋정을 먹어요", "pregnancy")["status"], "no_match")
        self.assertEqual(self.graph.lookup("가상하나정", "unknown")["status"], "invalid")

    def test_automatic_kind_from_product_count_and_question_words(self):
        self.assertEqual(self.graph.lookup("가상둘액이랑 가상하나정 괜찮아요?")["kind"], "interaction")
        self.assertEqual(self.graph.lookup("임신 중인데 가상하나정 먹어도 돼요?")["kind"], "pregnancy")
        together = self.graph.lookup("다른 약을 먹고 있는데 가상하나정을 같이 먹어도 되나요?")
        self.assertEqual((together["kind"], together["status"]), ("interaction", "missing"))
        self.assertEqual(self.graph.lookup("가상하나정 괜찮아요?")["status"], "invalid")

    def test_focus_is_the_answer_path_with_neighbour_counts(self):
        path = self.graph.focus("rule:ab")
        self.assertTrue(all(n["path"] for n in path["nodes"]))
        self.assertEqual({n["id"] for n in path["nodes"]},
                         {"product:1", "product:2", "ingredient:A", "ingredient:B", "rule:ab"})
        self.assertIn(["product:1", "ingredient:A"], path["edges"])
        self.assertIn(["ingredient:B", "rule:ab"], path["edges"])
        degree = {n["id"]: n["degree"] for n in path["nodes"]}
        self.assertEqual(degree["ingredient:A"], 5)  # 제품 2개 + 규칙 3개, 경로 밖 3개는 화면에서 펼친다.
        self.assertEqual(path["total"], {"nodes": 8, "edges": 7})

    def test_node_lists_every_neighbour_and_rule_details(self):
        ingredient = self.graph.node("ingredient:A")
        self.assertEqual([n["id"] for n in ingredient["neighbors"]],
                         ["rule:ab", "rule:a", "rule:a2", "product:5", "product:1"])
        rule = self.graph.node("rule:a2")
        self.assertEqual((rule["label"], rule["evidence"]), ("임부금기 · 가상하나정", "[임부금기] 성분A: 둘째 기록"))
        self.assertIsNone(self.graph.node("rule:none"))

    def test_examples_keep_only_test_rows_whose_evidence_is_found(self):
        rows = [
            {"id": "test_1", "category": "임부금기", "question": "가상하나정을 임신 중에 먹어도 되나요?",
             "evidence": "[임부금기] 성분A: 둘째 기록", "response_type": "설명"},
            {"id": "test_2", "category": "임부금기", "question": "가상하나정 괜찮나요?",
             "evidence": "그래프에 없는 근거", "response_type": "설명"},
            {"id": "test_3", "category": "기타", "question": "가상하나정", "evidence": "", "response_type": "설명"},
        ]
        path = self.root / "test.jsonl"
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        examples = self.graph.examples(path)
        self.assertEqual([(e["id"], e["rule_id"]) for e in examples], [("test_1", "rule:a2")])


class StreamingServerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "graph.json"
        path.write_text(json.dumps(GRAPH_DATA, ensure_ascii=False), encoding="utf-8")
        handler = make_handler(KnowledgeGraph(path), MockModels(delay=0), [])
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def post(self, path, body):
        request = Request(self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urlopen(request) as response:
            return response.read().decode("utf-8")

    def test_page_lookup_and_streamed_answer_use_graph_evidence(self):
        with urlopen(self.url + "/") as response:
            self.assertIn("학습 전후 실시간 비교", response.read().decode("utf-8"))
        found = json.loads(self.post("/api/lookup", {"question": "가상하나정 임신 중 괜찮나요?", "kind": "pregnancy"}))
        self.assertEqual(len(found["rules"]), 2)
        events = [json.loads(line) for line in self.post(
            "/api/generate", {"stage": "adapter", "question": "질문", "rule_id": "rule:a2"}).splitlines()]
        text = "".join(e.get("text", "") for e in events)
        self.assertIn("학습 후", text)
        self.assertIn("둘째 기록", text)
        self.assertTrue(events[-1]["done"])

    def test_node_endpoint_returns_neighbours_or_404(self):
        with urlopen(self.url + "/api/node?id=ingredient%3AB") as response:
            info = json.loads(response.read())
        self.assertEqual([n["id"] for n in info["neighbors"]], ["rule:ab", "product:2"])
        with self.assertRaises(Exception) as caught:
            urlopen(self.url + "/api/node?id=none")
        self.assertEqual(caught.exception.code, 404)

    def test_generate_rejects_unknown_rule_or_stage(self):
        for body in [{"stage": "adapter", "question": "질문", "rule_id": "rule:none"},
                     {"stage": "other", "question": "질문", "rule_id": "rule:a"}]:
            with self.assertRaises(Exception) as caught:
                self.post("/api/generate", body)
            self.assertEqual(caught.exception.code, 400)


class PageFileTests(unittest.TestCase):
    def test_page_is_read_again_on_every_request(self):
        with tempfile.TemporaryDirectory() as temp:
            page = Path(temp) / "page.html"
            page.write_text("<p>first</p><script>const MODEL = __MODEL__;</script>", encoding="utf-8")
            self.assertEqual(render_page(page, "모델"), (200, '<p>first</p><script>const MODEL = "모델";</script>'))
            page.write_text("<p>second</p>", encoding="utf-8")
            self.assertEqual(render_page(page, "모델")[1], "<p>second</p>")
            page.unlink()
            code, body = render_page(page, "모델")
            self.assertEqual(code, 500)
            self.assertIn("시연 화면 파일을 읽지 못했습니다", body)


class ProjectGraphTests(unittest.TestCase):
    def test_project_examples_are_test_questions_with_their_own_evidence(self):
        root = Path(__file__).resolve().parents[1]
        graph = KnowledgeGraph(GRAPH)
        examples = graph.examples(root / "data/test.jsonl")
        self.assertGreaterEqual(len(examples), 60)
        self.assertTrue(all(e["id"].startswith("test_") for e in examples))
        first = graph.lookup("씨트토린정을 먹으려고 해요. 지금 모모졸액을 사용 중인데 같이 먹어도 괜찮나요?", "interaction")
        self.assertIn("심바스타틴", first["rules"][0]["evidence"])


if __name__ == "__main__":
    unittest.main()
