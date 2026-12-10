# 알콩약콩 (Alkong Yakkong)

식품의약품안전처 의약품안전사용서비스(DUR) 지식그래프와 미세조정 LLM을 활용한 근거 기반 복약 질의응답 프로젝트입니다. 병용금기, 임부금기, 특정연령대금기의 사유와 적용 조건을 설명하는 데모를 개발합니다.

## 연구 개요

식약처 DUR 규칙을 바탕으로 병용금기·임부금기·특정연령대금기와 정보가 부족한 사례를 포함한 한국어 QA 1,000문항을 구축했습니다. 학습 800문항, 검증 100문항, Test 100문항으로 나눴습니다. Kanana-2-3B-Instruct와 Qwen3.5-2B를 각각 LoRA rank 8·16·32로 QLoRA 미세조정하고, 검증 세트의 Faithfulness를 기준으로 Kanana r32를 최종 모델로 선정했습니다. [데이터셋 안내](data/README.md) · [검증 결과](results/final-seed42/validation.csv)

## 주요 실험 결과

시드 42에서 동일한 Test 100문항의 질문과 DUR 근거를 제공해 Kanana 학습 전과 r32를 비교했습니다.

| Test 지표 | Kanana 학습 전 | Kanana r32 |
| --- | ---: | ---: |
| ROUGE-L F1 | 0.040 | **0.502** |
| BERTScore F1 | 0.635 | **0.853** |
| Faithfulness | 0.408 (88문항) | **0.923** (92문항) |
| 자동 판단 보류 성공률 | 69.0% (20/29) | **96.6% (28/29)** |

Faithfulness 점수 뒤의 괄호는 유효 채점 문항 수입니다. 두 상태에서 모두 채점된 84문항(9개 원천 그룹)의 Faithfulness 평균 차이는 **+0.515**였습니다(그룹 단위 양측 순열검정, p = 0.0039). [Test 결과 CSV](results/final-seed42/test.csv) · [대응 분석 JSON](results/final-seed42/analysis/paired/paired_faithfulness.json)

별도의 검증셋 근거 교체 실험에서는 다른 약의 DUR 근거를 오적용한 응답이 학습 전 14/39건에서 r32 32/39건으로 증가했습니다. 질문 속 약물과 조회 근거의 적용 대상 일치 여부도 점검해야 한다는 결과입니다. [근거 교체 분석](https://docs.google.com/document/d/1sbQ0Y9Mh-w4vWR9Q0mH16GCaKOJ-rm2h74yIp7-LLPw/edit?tab=t.0#heading=h.jzco3kevqm94)

## 최종 산출물

- 금기 유형별 한국어 QA 데이터셋과 데이터 선정 근거
- 데이터 처리, 모델 학습 및 평가 코드
- 미세조정 모델 또는 LoRA 어댑터
- DUR 지식그래프와 조회 코드
- DUR 근거 기반 복약 질의응답 데모
- 발표자료와 실험 보고서

## 최종 발표 실험

두 후보의 QLoRA 학습, Validation 선정, 동일 Test 전후 비교와 추가 분석을 서버에서 순서대로 실행합니다. [서버 실행 가이드](EXPERIMENTS.md)

## 중간 발표용 베이스라인 평가

미세조정 전 모델을 저장소의 Validation 및 Test 데이터로 평가할 수 있습니다. 이를 통해 응답 유형별 오류를 확인하고 미세조정이 필요한 부분을 파악합니다.

```bash
git clone https://github.com/DoMaBaem/alkong-yakkong.git
cd alkong-yakkong
python3 -m pip install -r requirements.txt
bash run_baseline.sh data/val.jsonl data/test.jsonl results_seed42 --seed 42
```

GPU 서버에 CUDA를 지원하는 PyTorch 환경을 준비합니다. 입력은 CSV 또는 JSONL이며, 위 명령의 결과는 `results_seed42/validation/`과 `results_seed42/test/`에 각각 저장합니다. 평가 스크립트는 ROUGE-L F1, BERTScore F1, Faithfulness, 판단 보류 성공률의 집계표와 그래프를 생성합니다. `baseline_eval.ipynb`에서도 합성 데이터로 실행을 점검하고 평가 결과를 확인할 수 있습니다.

실측 평가는 분할별로 시작할 때 Python, NumPy, PyTorch의 난수 시드를 설정합니다. 기본값은 `42`이며, 명령에서 `--seed`로 지정한 값은 각 분할의 `run_config.json`에 기록됩니다.
