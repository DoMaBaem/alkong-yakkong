# 알콩약콩 (Alkong Yakkong)

식품의약품안전처 의약품안전사용서비스(DUR) 데이터로 한국어 복약 안전 QA 데이터셋을 만들고, 소형 LLM을 QLoRA로 미세조정한 프로젝트입니다. 병용금기, 임부금기, 특정연령대금기에 대해 **주어진 DUR 근거에 충실하게 설명**하고, 근거나 사용자 정보가 부족하면 **추가 질문 또는 판단 보류**로 답하도록 학습했습니다. DUR 지식그래프로 근거를 조회해 학습 전후 답변을 비교하는 실시간 데모도 함께 제공합니다.

![질문 속 제품을 지식그래프에서 찾아 DUR 근거를 조회하고, 학습 전후 답변을 비교하는 시연](assets/demo/1-explain-interaction.gif)

<sub>병용금기 질문 시연. 질문 속 제품을 DUR 지식그래프에서 찾아 근거를 조회하고, 같은 근거로 Kanana 학습 전과 r32 답변을 나란히 생성합니다. 다른 응답 유형의 시연은 [데모](#4-데모) 절에 있습니다.</sub>

> 이 저장소의 모델과 데모는 연구·교육용이며 의료 조언을 대신하지 않습니다.

## 연구 개요

식약처 DUR 규칙을 바탕으로 병용금기, 임부금기, 특정연령대금기와 정보가 부족한 사례를 포함한 한국어 QA 1,000문항을 구축했습니다. 원천 기록 그룹 단위로 Train 800, Validation 100, Test 100문항으로 나눴습니다. 후보 2개(Kanana-2-3B-Instruct, Qwen3.5-2B) × LoRA rank 3개(8/16/32), 총 6회를 QLoRA로 학습했습니다. Validation Faithfulness를 기준으로 **Kanana-2-3B-Instruct + rank 32**를 선정했고, 이 모델 하나만 Test에서 학습 전후를 비교했습니다. 시드는 42입니다.

## 주요 실험 결과

**Test 100문항, 학습 전후 비교 (Kanana-2-3B-Instruct)**

| 지표 | 학습 전 | 학습 후 (r32) |
|---|---:|---:|
| ROUGE-L F1 | 0.040 | **0.502** |
| BERTScore F1 | 0.635 | **0.853** |
| Faithfulness | 0.408 (88문항) | **0.923** (92문항) |
| 자동 판단 보류 성공률 | 69.0% (20/29) | **96.6%** (28/29) |
| 최대 토큰(256) 도달 | 34건 | 0건 |

- Faithfulness 뒤의 괄호는 유효 채점 문항 수입니다. 두 상태에서 모두 채점된 84문항(9개 원천 그룹)을 같은 ID끼리 짝지어 그룹 단위 양측 순열검정을 했고, 평균 차이는 **+0.515**(p = 0.0039)였습니다. [Test 결과 CSV](results/final-seed42/test.csv) · [대응 분석 JSON](results/final-seed42/analysis/paired/paired_faithfulness.json)
- 판단 보류 문항 29개 가운데 실패→성공 9건, 성공→실패 1건입니다. [판단 보류 전환 JSON](results/final-seed42/analysis/paired/deferral.json)
- 금기 유형별 Faithfulness(학습 후)는 병용 0.977, 연령 0.971, 임부 0.902, 기타 0.800입니다. [유형별 CSV](results/final-seed42/test/tuned/by_category.csv)
- 블라인드 판독에서 기대 응답 유형(설명, 추가 질문, 판단 보류)과 일치한 답변은 학습 전 36/100건, 학습 후 74/100건이었습니다. 문항 배치는 고정 시드로 재현했으며, 서버 원본 판독 키와의 대조는 남아 있습니다. [혼동행렬](results/final-seed42/analysis/behavior-scores/confusion.csv) · [판독 자료](results/final-seed42/analysis/review-sheets/README.md)

**한계: 근거 교체 실험.** Validation 설명 문항에 다른 약의 DUR 근거를 넣었을 때, 그 근거를 질문 속 약에 잘못 적용한 응답이 학습 전 14/39건에서 r32 32/39건으로 늘었습니다. 학습 후 모델은 주어진 근거를 그대로 따르는 경향이 강해지므로, 질문 속 약물과 조회한 근거의 적용 대상이 일치하는지 앞 단계에서 확인해야 합니다. 데모가 지식그래프로 근거를 조회하는 이유이기도 합니다. [근거 교체 분석](https://docs.google.com/document/d/1sbQ0Y9Mh-w4vWR9Q0mH16GCaKOJ-rm2h74yIp7-LLPw/edit?tab=t.0#heading=h.jzco3kevqm94)

**Validation 100문항, 선정 과정**

| 모델 | rank | Faithfulness | 판단 보류 성공 | ROUGE-L |
|---|---|---:|---:|---:|
| Kanana-2-3B-Instruct | 학습 전 | 0.268 | 19/29 | 0.034 |
| Kanana-2-3B-Instruct | 8 | 0.954 | 28/29 | 0.639 |
| Kanana-2-3B-Instruct | 16 | 0.928 | 28/29 | 0.643 |
| **Kanana-2-3B-Instruct** | **32** | **0.957** | **28/29** | 0.542 |
| Qwen3.5-2B | 학습 전 | 0.774 | 18/29 | 0.075 |
| Qwen3.5-2B | 8 | 0.893 | 27/29 | 0.629 |
| Qwen3.5-2B | 16 | 0.884 | 29/29 | 0.645 |
| Qwen3.5-2B | 32 | 0.933 | 27/29 | 0.532 |

전체 집계와 학습 기록은 [`results/final-seed42/`](results/final-seed42/)에, 보고서용 그림은 [`results/report/figures/`](results/report/figures/)에 있습니다.

## 코드 구성

| 단계 | 파일 | 설명 |
|---|---|---|
| 데이터 수집 | `collect_dur.py` | 공공데이터포털 DUR API 3종(병용, 임부, 연령)에서 일반의약품 기록 수집 |
| 데이터 구축 | `scripts/build_dataset.py`, `scripts/generate_triplet_answers.py`, `scripts/pregnancy_references.py` | 원천 기록을 그룹 단위로 나눠 QA 문항과 모범 답변 생성 |
| 데이터 검증 | `scripts/validate_dataset.py`, `scripts/review_sheets.py`, `scripts/compare_split_lengths.py` | 형식, split 간 누수, 구성 수치 검증과 검수 시트 생성 |
| 학습 | `scripts/train_lora.py`, `run_finetuning.sh` | 4비트 NF4 QLoRA, 답변 토큰만 지도학습, Validation loss 기준 조기 종료 |
| 실험 실행 | `scripts/run_experiment.py`, `scripts/check_experiment_inputs.py` | 사전 점검 → 6회 학습 → Validation 선정 → Test까지 순서대로 실행 |
| 평가 | `baseline_eval.py`, `run_baseline.sh`, `scripts/response_behavior.py` | ROUGE-L, BERTScore, LLM 채점 Faithfulness, 판단 보류 성공률, 응답 유형 판독 |
| 추가 분석 | `scripts/run_additional.py`, `scripts/paired_faithfulness.py`, `scripts/analyze_adapters.py`, `scripts/analyze_triplets.py`, `scripts/freeze_evidence_swap.py`, `scripts/benchmark_inference.py`, `scripts/review_tie_conditions.py` | 대응 순열검정, 어댑터 스펙트럼, 정보 부족·근거 교체 실험, 추론 비용 측정 |
| 결과 정리 | `scripts/report_experiment.py`, `scripts/plot_report_figures.py`, `scripts/plot_result_table_figures.py`, `scripts/plot_loss_curves.py` | 성능표와 보고서용 그림 |
| 데모 | `scripts/demo_app.py`, `scripts/demo_app.html`, `scripts/demo_dur.py`, `scripts/build_graph_overview.py` | 지식그래프 근거 조회와 학습 전후 답변 실시간 비교 |
| 테스트 | `tests/` | 위 스크립트들의 단위 테스트 (`python -m pytest tests`) |

## 실행 방법

### 환경

CUDA를 지원하는 PyTorch가 필요합니다. 실험은 RTX 4090 한 장에서 진행했습니다. 서버에서 쓴 패키지 버전은 `constraints-server.txt`에 고정해 두었습니다.

```bash
git clone https://github.com/DoMaBaem/alkong-yakkong.git
cd alkong-yakkong
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -c constraints-server.txt torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -c constraints-server.txt
```

### 1. 데이터

`data/`에 완성된 데이터셋이 있어 바로 학습과 평가에 쓸 수 있습니다. 원천부터 다시 만드는 방법은 [원천 데이터](#원천-데이터) 절에 있습니다.

```bash
python scripts/build_dataset.py --data-dir <원천 파일 폴더> --out-dir out
python scripts/validate_dataset.py out
```

### 2. 학습과 평가

사전 점검부터 Test까지 한 번에 재현하는 절차는 [EXPERIMENTS.md](EXPERIMENTS.md)에 정리했습니다. 조합 하나만 학습하려면 아래처럼 실행합니다.

```bash
python scripts/train_lora.py --model kakaocorp/kanana-2-3b-instruct --rank 32 \
  --out runs/seed42/kanana-2-3b-instruct-r32
```

### 3. 선정 모델 불러오기

어댑터는 [Hugging Face](https://huggingface.co/w0ne23/kanana-2-3b-alkong-yakkong-lora-r32)에 있습니다. 학습과 평가는 4비트(NF4)로 불러온 기반 모델 위에서 했으므로, 같은 방식과 같은 기반 모델 revision으로 불러와야 평가 결과와 같은 답변이 나옵니다.

```python
import json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from baseline_eval import ANSWER_PROMPT

base_id = "kakaocorp/kanana-2-3b-instruct"
revision = "6a5d7889964c4c590299d16e309eabab1f73f8a9"  # 학습에 쓴 기반 모델 버전
adapter_id = "w0ne23/kanana-2-3b-alkong-yakkong-lora-r32"

tokenizer = AutoTokenizer.from_pretrained(adapter_id)
model = AutoModelForCausalLM.from_pretrained(
    base_id, revision=revision, device_map={"": 0}, dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.bfloat16),
)
model = PeftModel.from_pretrained(model, adapter_id).eval()

payload = {"question": "임산부인데 ○○정 먹어도 돼요?", "evidence": "<조회한 DUR 규칙 원문>"}
messages = [{"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, return_tensors="pt").to("cuda:0")
output = model.generate(**inputs, max_new_tokens=256, do_sample=False,
                        pad_token_id=tokenizer.eos_token_id)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip())
```

모델은 근거를 직접 찾지 않습니다. 질문에 맞는 DUR 규칙을 따로 조회해 `evidence`에 함께 넣어야 합니다. 데모(`scripts/demo_app.py`)는 지식그래프로 이 조회를 자동으로 합니다.

### 4. 데모

질문을 입력하면 제품명과 금기 유형을 판단하고, DUR 지식그래프에서 제품 → 성분 → 금기 규칙 경로로 근거를 찾습니다. 찾은 근거를 학습 전 모델과 r32에 똑같이 전달해 두 답변을 실시간으로 비교하고, 답변에 쓰인 근거 경로를 그래프에서 탐색할 수 있습니다. 시연 예시는 학습에 쓰지 않은 Test 문항입니다.

**설명 (병용금기):** 두 제품의 성분 조합이 병용금기 기록과 맞으면 금기 사유와 함께 설명합니다.

![병용금기 질문에 금기 사유를 설명하는 시연](assets/demo/1-explain-interaction.gif)

**추가 질문 (임부금기):** 임신 여부가 확실하지 않은 질문에는 금기 사유를 알려주면서 필요한 정보를 되묻습니다.

![임부금기 질문에 필요한 정보를 되묻는 시연](assets/demo/2-ask-pregnancy.gif)

**판단 보류 (특정연령대금기):** 근거에 구체적인 적용 연령이 없으면 단정하지 않고 판단을 보류합니다.

![특정연령대금기 질문에 판단을 보류하는 시연](assets/demo/3-defer-age.gif)

실행 방법은 아래와 같습니다.

```bash
# GPU 서버: 기반 모델을 한 번 올리고, 어댑터를 켜고 끄며 학습 전후 답변을 생성
huggingface-cli download w0ne23/kanana-2-3b-alkong-yakkong-lora-r32 --local-dir adapter-r32
python scripts/demo_app.py --adapter adapter-r32
# 노트북에서 ssh -L 7860:localhost:7860 <서버> 후 http://localhost:7860 접속

# GPU 없이 화면과 근거 조회만 확인 (답변은 모의 문장)
python scripts/demo_app.py --mock
```

미리 만든 시연 결과(`A1-age`, `I1-interaction`, `P4-pregnancy`)와 지식그래프 시각화는 [`results/final-seed42/demo/`](results/final-seed42/demo/)에 있습니다.

## Dataset

| 파일 | 내용 |
|---|---|
| `data/train.jsonl` | 학습용 800문항 |
| `data/val.jsonl` | 검증용 100문항 (모델·rank 선정에 사용, 동결본) |
| `data/test.jsonl` | 테스트용 100문항 (최종 전후 비교에만 사용, 동결본) |
| `data/stats.json` | split별 구성 수치 |

각 문항에는 금기 유형, 질문, DUR 근거, 모범 답변, 응답 유형(설명, 추가 질문, 판단 보류)이 들어 있습니다. 원천 기록 그룹 단위로 split을 나눠 Train과 Validation·Test 사이에 그룹, 원천 기록, 제품명이 겹치지 않습니다. 컬럼 정의, 구성, 생성 규칙은 [data/README.md](data/README.md)에 있습니다.

### 원천 데이터

원천 DUR 데이터는 용량과 이용 약관 때문에 저장소에 넣지 않았습니다. 공공데이터포털의 식품의약품안전처 「의약품안전사용서비스(DUR) 품목정보」 API(`DURPrdlstInfoService03`)에서 **2026-11-17**에 아래 세 엔드포인트의 응답을 받아 JSON/JSONL로 변환해 사용했습니다.

| 금기 유형 | API 엔드포인트 | 파일명 | SHA-256 |
|---|---|---|---|
| 병용금기 (일반의약품) | `getUsjntTabooInfoList03` | `dur_병용금기_일반약.jsonl` | `67ae8c7de7552a0d7d98d982ab5a11efd7a182e99560d23a7bd2bc3f73fff7f8` |
| 임부금기 | `getPwnmTabooInfoList03` | `dur_임부금기.json` | `9a504852ae29f595753d7081b00ec60f36c2ce5d795c8f34ca803c38a3001ca5` |
| 특정연령대금기 | `getSpcifyAgrdeTabooInfoList03` | `dur_특정연령대금기.json` | `db6c7a0c427d39364e6f4067dc7dfd05899c1376bf867050588a902857b3f14b` |

세 파일을 한 폴더에 두고 `scripts/build_dataset.py`를 실행하면 Train을 만들고, Validation·Test는 `data/`의 동결본을 그대로 복사합니다. 시드(`20261122`)가 고정되어 있어 위 해시와 같은 원천 파일에서는 `data/train.jsonl`과 같은 800문항이 나옵니다(제출 전 재실행으로 확인했으며, 커밋된 파일은 끝 줄바꿈 하나만 다릅니다).

API 데이터는 식약처가 기록을 갱신하면 함께 바뀝니다. 지금 다시 받은 원천으로는 다른 Train이 만들어질 수 있습니다. 공공데이터포털에서 활용 신청으로 API 키를 발급받으면 `collect_dur.py`로 현재 기록을 수집할 수 있습니다. 수집 결과는 금기 유형별 CSV(`dur_csv/`)로 저장되며, 데모의 근거 조회(`scripts/demo_dur.py`)에 바로 쓸 수 있습니다.

```bash
python collect_dur.py dur_csv   # API 키를 입력받아 현재 DUR 기록을 수집
```

## 라이선스

선정 어댑터는 Kanana의 파생물이며 [Kanana Open License Agreement](https://huggingface.co/w0ne23/kanana-2-3b-alkong-yakkong-lora-r32/blob/main/LICENSE)를 따릅니다. 상업적 이용에는 카카오의 별도 라이선스가 필요합니다. 자세한 조건과 수정 사항 표시는 모델 카드에 있습니다. 원천 데이터는 공공데이터포털의 이용 조건을 따릅니다.

## 참고 문서

- [EXPERIMENTS.md](EXPERIMENTS.md): 최종 실험 서버 실행 가이드 (학습 설정, 선정 규칙, 추가 분석)
- [data/README.md](data/README.md): 데이터셋 명세
- [results/final-seed42/analysis/review-sheets/README.md](results/final-seed42/analysis/review-sheets/README.md): 블라인드 판독 자료
- [results/report/README.md](results/report/README.md): 보고서 그림 재생성
- [results/dataset_stats/README.md](results/dataset_stats/README.md): split별 문항 길이 탐색 분석
- 중간 발표용 기준선 평가 결과: [`results/baseline-server-seed42/`](results/baseline-server-seed42/), 실행은 `bash run_baseline.sh data/val.jsonl data/test.jsonl <출력 폴더> --seed 42`