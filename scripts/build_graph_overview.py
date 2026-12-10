"""구축한 DUR 지식그래프 전체를 한 장의 HTML로 그린다 (외부 라이브러리·인터넷 없이 열림).

사용: python scripts/build_graph_overview.py
결과: results/final-seed42/demo/knowledge-graph/dur-qa-graph-overview.html
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.demo_app import GRAPH, KINDS, KnowledgeGraph  # noqa: E402

OUTPUT = GRAPH.with_name("dur-qa-graph-overview.html")
TYPE_CODE = {"product": 0, "ingredient": 1, "dur_rule": 2}
KIND_CODE = {"interaction": 0, "pregnancy": 1, "age": 2}


def graph_payload(graph):
    ids = sorted(graph.nodes, key=lambda n: (TYPE_CODE[graph.nodes[n]["type"]], graph.label(n), n))
    index = {node_id: i for i, node_id in enumerate(ids)}
    nodes, rules = [], {}
    for node_id in ids:
        node = graph.nodes[node_id]
        kind = KIND_CODE.get(node.get("kind"), -1) if node["type"] == "dur_rule" else -1
        nodes.append([graph.label(node_id), TYPE_CODE[node["type"]], kind, len(graph.neighbors[node_id])])
        if node["type"] == "dur_rule":
            splits = Counter(source["split"] for source in node.get("qa_sources", []))
            products = [index[f"product:{i}"] for i in node.get("product_ids", []) if f"product:{i}" in index]
            rules[index[node_id]] = {"evidence": node["evidence"], "source": node["source_rule_id"],
                                     "splits": dict(splits), "products": products}
    edges = [[index[s], index[t]] for s, t in graph.edges]
    kinds = Counter(graph.nodes[n].get("kind") for n in ids if graph.nodes[n]["type"] == "dur_rule")
    types = Counter(graph.nodes[n]["type"] for n in ids)
    stats = {"nodes": len(nodes), "edges": len(edges), "product": types["product"],
             "ingredient": types["ingredient"], "dur_rule": types["dur_rule"],
             "kinds": {KINDS[k]: kinds[k] for k in KINDS}}
    return {"nodes": nodes, "edges": edges, "rules": rules, "stats": stats}


def render(payload):
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return PAGE.replace("__DATA__", data)


PAGE = r"""<!DOCTYPE html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>알콩약콩 | DUR 지식그래프 전체</title>
<style>
:root{--ink:#14302b;--muted:#5b716b;--line:#d3e3dd;--page:#f3f8f6;--green:#00745f}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{font-family:"Pretendard","Noto Sans KR","Apple SD Gothic Neo","Malgun Gothic",system-ui,sans-serif;color:var(--ink);background:var(--page);display:flex;flex-direction:column}
header{padding:16px 22px 12px;border-bottom:1px solid var(--line);background:#fff;display:flex;flex-wrap:wrap;gap:10px 24px;align-items:center}
h1{margin:0;font-size:1.25rem}h1 small{display:block;font-size:.8rem;color:var(--muted);font-weight:500;margin-top:3px}
.stats{display:flex;gap:8px;flex-wrap:wrap}.stat{background:var(--page);border:1px solid var(--line);border-radius:9px;padding:5px 11px;font-size:.82rem}
.stat b{font-size:1rem;margin-right:3px}
.tools{margin-left:auto;display:flex;gap:10px;align-items:center;flex-wrap:wrap}
input[type=search]{width:240px;padding:8px 12px;border:1px solid var(--line);border-radius:9px;font:inherit;font-size:.9rem}
label.f{font-size:.82rem;display:flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
button{font:inherit;font-size:.82rem;padding:7px 12px;border:1px solid var(--line);border-radius:9px;background:#fff;cursor:pointer}
main{flex:1;display:flex;min-height:0}
#wrap{flex:1;position:relative;min-width:0}canvas{display:block;width:100%;height:100%;cursor:grab}canvas.drag{cursor:grabbing}
#legend{position:absolute;left:14px;bottom:14px;background:rgba(255,255,255,.92);border:1px solid var(--line);border-radius:10px;padding:9px 12px;font-size:.78rem;line-height:1.75}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:-1px}
#tip{position:absolute;pointer-events:none;background:var(--ink);color:#fff;font-size:.78rem;padding:4px 8px;border-radius:6px;white-space:nowrap;display:none}
#busy{position:absolute;top:14px;left:50%;transform:translateX(-50%);background:#fff;border:1px solid var(--line);border-radius:20px;padding:5px 14px;font-size:.8rem;color:var(--muted)}
aside{width:340px;flex:none;border-left:1px solid var(--line);background:#fff;overflow:auto;padding:18px 18px 30px;font-size:.88rem}
aside h2{font-size:1.05rem;margin:4px 0 6px;line-height:1.4}aside h3{font-size:.85rem;margin:16px 0 6px;color:var(--muted)}
.kind{font-size:.75rem;font-weight:700}.muted{color:var(--muted)}
.ev{background:var(--page);border-radius:9px;padding:10px 12px;line-height:1.6;white-space:pre-wrap;word-break:keep-all}
ul.nb{list-style:none;padding:0;margin:0}ul.nb li{padding:4px 6px;border-radius:6px;cursor:pointer;display:flex;gap:7px;align-items:baseline}
ul.nb li:hover{background:var(--page)}ul.nb .dot{flex:none}
.hint{color:var(--muted);line-height:1.7}
</style></head><body>
<header>
  <h1>알콩약콩 DUR 지식그래프 전체<small>제품 → 성분 → DUR 금기 규칙 · 데이터셋 1,000문항의 근거에서 구축</small></h1>
  <div class="stats" id="stats"></div>
  <div class="tools">
    <input type="search" id="q" list="names" placeholder="제품·성분 이름 검색 (예: 나프록신정)">
    <datalist id="names"></datalist>
    <label class="f"><input type="checkbox" data-kind="0" checked>병용</label>
    <label class="f"><input type="checkbox" data-kind="1" checked>임부</label>
    <label class="f"><input type="checkbox" data-kind="2" checked>연령</label>
    <button id="fit">전체 보기</button>
  </div>
</header>
<main>
  <div id="wrap"><canvas id="c"></canvas><div id="tip"></div><div id="busy">배치 계산 중…</div>
    <div id="legend"><div><span class="dot" style="background:#3d7690"></span>제품</div><div><span class="dot" style="background:#00745f"></span>성분</div>
    <div><span class="dot" style="background:#b06a2c"></span>병용금기 규칙</div><div><span class="dot" style="background:#b8487a"></span>임부금기 규칙</div><div><span class="dot" style="background:#7a5bb5"></span>특정연령대금기 규칙</div>
    <div class="muted">원 크기 = 연결 수 · 휠 확대 · 빈 곳 드래그 이동 · 노드 끌어당기기</div></div>
  </div>
  <aside id="side"></aside>
</main>
<script>
const DATA = __DATA__;
const TYPE = ["제품", "성분", "DUR 규칙"], KIND = ["병용금기", "임부금기", "특정연령대금기"];
const KCOL = ["#b06a2c", "#b8487a", "#7a5bb5"], TCOL = ["#3d7690", "#00745f"];
const N = DATA.nodes.length;
const nodes = DATA.nodes.map(([label, type, kind, degree], i) => ({i, label, type, kind, degree,
  r: type === 1 ? 4 + Math.sqrt(degree) * 1.6 : type === 0 ? 3 : 3.4, x: 0, y: 0, vx: 0, vy: 0}));
const color = n => n.type === 2 ? KCOL[n.kind] : TCOL[n.type];
const adj = nodes.map(() => []);
DATA.edges.forEach(([a, b]) => { adj[a].push(b); adj[b].push(a); });
const shown = [true, true, true];
const rulesOf = nodes.map(() => []);      // 제품이 질문에 나왔을 때 쓰이는 규칙
Object.entries(DATA.rules).forEach(([r, rule]) => rule.products.forEach(p => rulesOf[p].push(+r)));
// 선택한 노드에서 이어지는 근거 경로: 제품 → 성분 → 규칙 (규칙의 상대 제품·성분 포함)
function related(n) {
  const set = new Set([n.i]);
  const addRule = r => { set.add(r); adj[r].forEach(j => set.add(j)); DATA.rules[r].products.forEach(j => set.add(j)); };
  if (n.type === 0) { adj[n.i].forEach(j => set.add(j)); rulesOf[n.i].filter(r => visible(nodes[r])).forEach(addRule); }
  else if (n.type === 2) addRule(n.i);
  else adj[n.i].forEach(j => set.add(j));
  return set;
}
const visible = n => n.type !== 2 || shown[n.kind];

// 같은 그림이 나오도록 시드 고정 난수로 시작해 힘 기반 배치를 계산한다.
let seed = 42; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
nodes.forEach(n => { const a = rand() * Math.PI * 2, d = Math.sqrt(rand()) * 900; n.x = Math.cos(a) * d; n.y = Math.sin(a) * d; });
let alpha = 1, ticks = 0;
function tick() {
  for (let i = 0; i < N; i++) {           // 반발력
    const a = nodes[i];
    for (let j = i + 1; j < N; j++) {
      const b = nodes[j]; let dx = b.x - a.x, dy = b.y - a.y, d2 = dx * dx + dy * dy;
      if (d2 > 40000) continue; if (d2 < 1) { dx = rand() - .5; dy = rand() - .5; d2 = 1; }
      const f = 260 * alpha / Math.max(d2, 64); a.vx -= dx * f; a.vy -= dy * f; b.vx += dx * f; b.vy += dy * f;
    }
  }
  for (const [s, t] of DATA.edges) {      // 연결 스프링
    const a = nodes[s], b = nodes[t], len = b.type === 2 || a.type === 2 ? 34 : 26;
    const dx = b.x - a.x, dy = b.y - a.y, d = Math.sqrt(dx * dx + dy * dy) || 1, f = (d - len) / d * .08 * alpha;
    a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
  }
  for (const n of nodes) {                // 중심 인력과 감쇠
    n.vx -= n.x * .004 * alpha; n.vy -= n.y * .004 * alpha;
    n.vx *= .6; n.vy *= .6;
    const v = Math.hypot(n.vx, n.vy); if (v > 25) { n.vx *= 25 / v; n.vy *= 25 / v; }
    if (n === held) { n.x = held.fx; n.y = held.fy; n.vx = n.vy = 0; } else { n.x += n.vx; n.y += n.vy; }
  }
  alpha = Math.max(alpha * .985, .02); ticks++;
}
// 노드를 끌면 그 노드를 손에 고정하고 배치를 다시 데워 이웃이 따라오게 한다.
let held = null, warm = 0;

const canvas = document.getElementById("c"), ctx = canvas.getContext("2d"), wrap = document.getElementById("wrap");
let view = {k: .4, x: 0, y: 0}, W = 0, H = 0, selected = null, hover = null, dirty = true;
function resize() {
  const dpr = devicePixelRatio || 1; W = wrap.clientWidth; H = wrap.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0); dirty = true;
}
addEventListener("resize", resize); resize();
const toScreen = n => [n.x * view.k + view.x, n.y * view.k + view.y];
function fit(list = nodes.filter(visible), pad = 60) {
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const n of list) { x0 = Math.min(x0, n.x); y0 = Math.min(y0, n.y); x1 = Math.max(x1, n.x); y1 = Math.max(y1, n.y); }
  const k = Math.min((W - pad * 2) / Math.max(x1 - x0, 60), (H - pad * 2) / Math.max(y1 - y0, 60), 3);
  view = {k, x: W / 2 - (x0 + x1) / 2 * k, y: H / 2 - (y0 + y1) / 2 * k}; dirty = true;
}

function draw() {
  ctx.clearRect(0, 0, W, H);
  const focus = selected ? related(selected) : null;
  ctx.lineWidth = 1;
  for (const [s, t] of DATA.edges) {
    const a = nodes[s], b = nodes[t]; if (!visible(a) || !visible(b)) continue;
    const on = focus && focus.has(s) && focus.has(t) && (selected.type !== 1 || s === selected.i || t === selected.i);
    ctx.strokeStyle = on ? "rgba(20,48,43,.75)" : focus ? "rgba(20,48,43,.04)" : "rgba(20,48,43,.13)";
    ctx.lineWidth = on ? 1.6 : 1;
    const [x1, y1] = toScreen(a), [x2, y2] = toScreen(b);
    ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
  }
  const scale = Math.max(.7, Math.min(view.k * 1.4, 2.4));
  for (const n of nodes) {
    if (!visible(n)) continue;
    const [x, y] = toScreen(n); if (x < -20 || y < -20 || x > W + 20 || y > H + 20) continue;
    ctx.globalAlpha = focus && !focus.has(n.i) ? .12 : 1;
    ctx.fillStyle = color(n); ctx.beginPath(); ctx.arc(x, y, n.r * scale, 0, Math.PI * 2); ctx.fill();
    if (n === selected || n === hover) { ctx.lineWidth = 2.5; ctx.strokeStyle = "#14302b"; ctx.stroke(); }
  }
  ctx.globalAlpha = 1; ctx.textAlign = "center"; ctx.textBaseline = "bottom";
  for (const n of nodes) {                 // 이름: 성분은 기본, 나머지는 확대하거나 선택했을 때
    if (!visible(n)) continue;
    const show = focus ? focus.has(n.i) : (n.type === 1 && n.degree >= (view.k > .9 ? 1 : view.k > .5 ? 20 : 45)) || view.k > 2.2;
    if (!show) continue;
    const [x, y] = toScreen(n); if (x < -80 || y < -20 || x > W + 80 || y > H + 20) continue;
    const text = n.label.length > 22 ? n.label.slice(0, 21) + "…" : n.label;
    ctx.font = `${n.type === 1 ? 700 : 500} ${n.type === 1 ? 12 : 11}px Pretendard,"Apple SD Gothic Neo",sans-serif`;
    ctx.lineWidth = 3.5; ctx.strokeStyle = "rgba(243,248,246,.95)"; ctx.strokeText(text, x, y - n.r * scale - 2);
    ctx.fillStyle = "#14302b"; ctx.fillText(text, x, y - n.r * scale - 2);
  }
}

function loop() {
  if (ticks < 320) {
    const end = performance.now() + 24;
    while (performance.now() < end && ticks < 320) tick();
    fit(); if (ticks >= 320) document.getElementById("busy").remove();
  }
  else if (held || warm > 0) { tick(); warm--; dirty = true; }
  if (dirty || ticks < 320) { draw(); dirty = false; }
  requestAnimationFrame(loop);
}

function pick(mx, my) {
  let best = null, bd = 14 * 14;
  for (const n of nodes) {
    if (!visible(n)) continue; const [x, y] = toScreen(n), d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < Math.max(bd, 0) && d < Math.max((n.r * 2.4) ** 2, 64)) { bd = d; best = n; }
  }
  return best;
}
let drag = null;
const toWorld = (mx, my) => [(mx - view.x) / view.k, (my - view.y) / view.k];
canvas.addEventListener("mousedown", e => {
  const node = ticks >= 320 ? pick(e.offsetX, e.offsetY) : null;
  drag = {x: e.offsetX, y: e.offsetY, vx: view.x, vy: view.y, moved: false, node};
  if (node) { held = node; [node.fx, node.fy] = [node.x, node.y]; }
  canvas.classList.add("drag");
});
addEventListener("mouseup", e => {
  canvas.classList.remove("drag"); if (!drag) return;
  if (!drag.moved && e.target === canvas) select(drag.node || pick(e.offsetX, e.offsetY));
  if (held) { held = null; warm = 90; }
  drag = null;
});
canvas.addEventListener("mousemove", e => {
  if (drag) {
    const dx = e.offsetX - drag.x, dy = e.offsetY - drag.y; if (Math.abs(dx) + Math.abs(dy) > 3) drag.moved = true;
    if (drag.node) { if (drag.moved) { [held.fx, held.fy] = toWorld(e.offsetX, e.offsetY); alpha = Math.max(alpha, .25); } return; }
    view.x = drag.vx + dx; view.y = drag.vy + dy; dirty = true; return;
  }
  const n = pick(e.offsetX, e.offsetY), tip = document.getElementById("tip");
  if (n !== hover) { hover = n; dirty = true; }
  if (n) { tip.style.display = "block"; tip.textContent = `${n.label} · ${n.type === 2 ? KIND[n.kind] : TYPE[n.type]} · 연결 ${n.degree}`;
    tip.style.left = e.offsetX + 14 + "px"; tip.style.top = e.offsetY + 12 + "px"; } else tip.style.display = "none";
});
canvas.addEventListener("wheel", e => {
  e.preventDefault(); const f = Math.exp(-e.deltaY * .0015), k = Math.min(Math.max(view.k * f, .08), 12);
  view.x = e.offsetX - (e.offsetX - view.x) * k / view.k; view.y = e.offsetY - (e.offsetY - view.y) * k / view.k; view.k = k; dirty = true;
}, {passive: false});

const side = document.getElementById("side");
const esc = s => s.replace(/[&<>]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;"}[c]));
function intro() {
  const s = DATA.stats;
  side.innerHTML = `<h2>그래프 구성</h2><p class="hint">질문 속 <b>제품</b>이 어떤 <b>성분</b>을 담고 있는지, 그 성분에 어떤 <b>DUR 금기 규칙</b>이 걸려 있는지를 잇는 그래프예요.
  시연 화면은 이 그래프에서 질문에 맞는 경로 하나를 찾아 근거로 써요.</p>
  <h3>노드 ${s.nodes.toLocaleString()}개</h3><p>제품 ${s.product} · 성분 ${s.ingredient} · DUR 규칙 ${s.dur_rule}<br>
  <span class="muted">${Object.entries(s.kinds).map(([k, v]) => `${k} ${v}`).join(" · ")}</span></p>
  <h3>연결 ${s.edges.toLocaleString()}개</h3><p>제품 → 성분 (포함) · 성분 → 규칙 (금기 대상)</p>
  <h3>둘러보기</h3><p class="hint">노드를 누르면 연결된 제품·성분·규칙과 근거 문장이 여기에 나와요. 큰 초록 원이 여러 제품과 규칙이 모이는 성분이에요.</p>
  <h3>연결이 많은 성분</h3><ul class="nb">${nodes.filter(n => n.type === 1).sort((a, b) => b.degree - a.degree).slice(0, 10)
    .map(n => `<li data-i="${n.i}"><span class="dot" style="background:${color(n)}"></span>${esc(n.label)} <span class="muted">· ${n.degree}</span></li>`).join("")}</ul>`;
}
function select(n) {
  selected = n; dirty = true;
  if (!n) return intro();
  const groups = [[], [], []], seen = new Set();
  const own = n.type === 0 ? [...adj[n.i], ...rulesOf[n.i]] : n.type === 2 ? [...adj[n.i], ...DATA.rules[n.i].products] : adj[n.i];
  for (const j of own) if (!seen.has(j) && visible(nodes[j])) { seen.add(j); groups[nodes[j].type].push(nodes[j]); }
  const rule = DATA.rules[n.i];
  const head = n.type === 2 ? `<span class="kind" style="color:${color(n)}">${KIND[n.kind]} 규칙</span>` : `<span class="kind" style="color:${color(n)}">${TYPE[n.type]}</span>`;
  let html = `${head}<h2>${esc(n.label)}</h2><p class="muted">연결 ${n.degree}개</p>`;
  if (rule) {
    const splits = Object.entries(rule.splits).map(([k, v]) => `${{train: "Train", validation: "Validation", test: "Test"}[k] || k} ${v}`).join(" · ");
    html += `<h3>근거 문장</h3><div class="ev">${esc(rule.evidence)}</div><p class="muted">원천 규칙 ${esc(rule.source)}${splits ? ` · 사용 문항 ${splits}` : ""}</p>`;
  }
  [[1, "성분"], [0, n.type === 2 ? "규칙이 적용되는 제품" : "제품"], [2, n.type === 0 ? "이 제품이 질문에 나올 때 쓰이는 DUR 규칙" : "DUR 규칙"]].forEach(([t, name]) => {
    const list = groups[t].sort((a, b) => a.label.localeCompare(b.label, "ko"));
    if (list.length) html += `<h3>${name} ${list.length}</h3><ul class="nb">${list.map(m =>
      `<li data-i="${m.i}"><span class="dot" style="background:${color(m)}"></span>${esc(m.label)}</li>`).join("")}</ul>`;
  });
  side.innerHTML = html + `<p style="margin-top:18px"><button id="clear">선택 해제</button></p>`;
}
side.addEventListener("click", e => {
  if (e.target.id === "clear") return select(null);
  const li = e.target.closest("li[data-i]"); if (!li) return;
  const n = nodes[+li.dataset.i]; select(n); fit([...related(n)].map(j => nodes[j]), 120);
});

const byName = new Map();
nodes.filter(n => n.type !== 2).forEach(n => { if (!byName.has(n.label)) byName.set(n.label, n); });
document.getElementById("names").innerHTML = [...byName.keys()].sort().map(s => `<option value="${esc(s)}">`).join("");
document.getElementById("q").addEventListener("change", e => {
  const v = e.target.value.trim(), n = byName.get(v) || [...byName.values()].find(m => m.label.includes(v));
  if (n) { select(n); fit([...related(n)].map(j => nodes[j]), 120); }
});
document.querySelectorAll("[data-kind]").forEach(box => box.addEventListener("change", () => {
  shown[+box.dataset.kind] = box.checked; if (selected && !visible(selected)) select(null); else if (selected) select(selected); dirty = true;
}));
document.getElementById("fit").onclick = () => fit();
const s = DATA.stats;
document.getElementById("stats").innerHTML = `<span class="stat"><b>${s.nodes.toLocaleString()}</b>노드</span><span class="stat"><b>${s.edges.toLocaleString()}</b>연결</span>
<span class="stat"><b>${s.product}</b>제품</span><span class="stat"><b>${s.ingredient}</b>성분</span><span class="stat"><b>${s.dur_rule}</b>DUR 규칙</span>`;
intro(); loop();
</script></body></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--graph", type=Path, default=GRAPH)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    payload = graph_payload(KnowledgeGraph(args.graph))
    args.output.write_text(render(payload), encoding="utf-8")
    print(f"{args.output} ({args.output.stat().st_size / 1024:.0f} KB): "
          f"노드 {payload['stats']['nodes']}, 연결 {payload['stats']['edges']}")


if __name__ == "__main__":
    main()
