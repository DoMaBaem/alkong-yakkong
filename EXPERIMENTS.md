# 알콩약콩 최종 실험 실행 가이드

실행 기준은 [최종 발표자료 4–10절](https://docs.google.com/document/d/1sbQ0Y9Mh-w4vWR9Q0mH16GCaKOJ-rm2h74yIp7-LLPw/edit)이다.

실행 단위는 **후보 2개 × LoRA rank 3개 = 독립 학습 6회**다. 각 조합의 체크포인트는 Validation loss로 고르고, 최종 후보와 rank는 같은 Validation 100문항의 생성 성능으로 고른다. 최종 Test에서는 선정 모델 하나의 학습 전후를 비교한다.

## 1. 같은 서버 환경 준비

RTX 4090에서 서버 Baseline을 측정했던 가상환경을 활성화한 뒤 저장소 루트에서 실행한다. 실험 브랜치를 처음 받을 때는 다음 명령을 사용한다.

```bash
git fetch origin experiment/reproducible-suite
git switch experiment/reproducible-suite
```

기존 가상환경에서는 아래 두 명령으로 설치 상태를 맞춘다. 새 환경을 만드는 경우에는 먼저 `python3 -m venv .venv`, `source .venv/bin/activate`를 실행하고, CUDA용 PyTorch와 torchvision을 `python -m pip install -c constraints-server.txt torch torchvision --index-url https://download.pytorch.org/whl/cu128`으로 설치한다. 서버 재측정에서 기록된 네 패키지의 버전은 `constraints-server.txt`에 있다.

```bash
python -m pip install -r requirements.txt -c constraints-server.txt
python -m pip check
```

비교 기준은 [PR #10의 서버 Baseline](https://github.com/DoMaBaem/alkong-yakkong/pull/10)이다. 서버에 해당 실행의 전체 출력이 있으면 `validation/`과 `test/`를 담은 상위 디렉터리를 `BASELINE_DIR`로 지정한다. 저장소의 중간 발표용 결과는 `results/baseline-seed42`에 별도로 있다.

```bash
export BASELINE_DIR="results/baseline-server-seed42"
```

해당 디렉터리가 없는 새 체크아웃에서는 아래 명령으로 PR #10의 게시본을 재현한다. 이미 원래의 문항별 파일을 가지고 있다면 해당 디렉터리를 그대로 사용한다.

```bash
if [ ! -e "$BASELINE_DIR" ]; then
  git fetch origin 0acc00d1bb8cc91b5104a42ea2ecd932baff2fa9 &&
    git archive FETCH_HEAD results/baseline-server-seed42 | tar -x
fi
```

게시본에는 집계 결과와 실행 설정이 들어 있다. 같은 실행의 문항별 결과가 없으면 실행기가 같은 서버에서 Base 답변을 다시 생성하고 출처와 기존 집계 대비 차이를 기록한다. PR #10에는 후보·채점 모델의 당시 가중치 revision이 기록되지 않았다. 사전 점검에서 이번 실험에 사용할 실제 revision을 고정하고, 그 정보로 새로 생성한 결과를 식별한다.

## 2. 입력과 판독 기준 고정

```bash
python scripts/check_experiment_inputs.py --data data --baseline "$BASELINE_DIR" --out runs/preflight.json
python scripts/analyze_triplets.py freeze --validation data/val.jsonl --out runs/triplets
python scripts/review_tie_conditions.py freeze --validation data/val.jsonl \
  --draft data/validation_required_conditions.json --out runs/conditions.json
```

- 사전 점검은 분할별 해시, 그룹 간 누수, 두 후보의 Train·Validation 토큰 길이와 학습 대상 마스크, 후보·채점 모델의 revision을 기록한다. 길이 1,024토큰을 넘거나 모범답안이 잘리면 해당 문항을 먼저 확인한다.
- `runs/triplets`에는 용량 조건이 있는 한 성분 쌍에서 선정한 제품 조합 4건을 각각 세 상태로 바꾼 12문항과 판정 기준이 저장된다. 설명 가능, 사용자 정보 부족, 제공 근거 부족을 같은 원천에서 비교하는 사례 분석이다.
- `runs/conditions.json`은 Validation 설명 문항 48개의 사전 지정 판독 기준이다. 28문항에서 총 55개 조건을 확인했고, 별도 적용 조건이 없는 20문항은 빈 목록으로 기록했다. 최종 선정에서 Faithfulness와 판단 보류 성공 건수가 모두 동점일 때만 답변별 누락 여부를 판독한다. 사례 분석용 12문항은 이 동점 판정에 쓰지 않는다.

## 3. 시험 학습 → 6회 본 학습 → Validation 선정 → Test

아래 명령을 순서대로 실행한다. 시험 학습은 두 후보에서 소량의 문항으로 어댑터 저장·재로딩·생성·채점을 점검한다. 본 학습은 각 후보의 원본 가중치에서 새로 시작한다. 같은 서버·경로에서 명령을 다시 실행하면 완료된 조합을 검증해 재사용한다.

```bash
python scripts/run_experiment.py smoke --baseline "$BASELINE_DIR"
python scripts/run_experiment.py train --baseline "$BASELINE_DIR"
python scripts/run_experiment.py validate --baseline "$BASELINE_DIR"
python scripts/run_experiment.py test --baseline "$BASELINE_DIR"
```

| 항목 | 고정 설정 |
| --- | --- |
| 학습·검증·최종 평가 | Train 800 / Validation 100 / Test 100 |
| 후보 | Kanana-2-3B-Instruct, Qwen3.5-2B |
| LoRA rank 및 alpha | (8, 16), (16, 32), (32, 64) |
| 학습 | 4비트 NF4 QLoRA, 답변 토큰 지도학습, dropout 0.05 |
| 옵티마이저 | AdamW, 최대 학습률 0.0001 |
| 학습률 변화 | warmup 5%, 이후 cosine decay |
| 배치 | GPU당 1문항, 기울기 누적 8회 |
| 학습 상한 | 1,024토큰, 최대 10 epoch |
| 조기 종료 | 매 epoch Validation loss 평가, 연속 2회 개선 없으면 종료 |
| 모델별 최적 체크포인트 | 최저 Validation loss |
| 생성 | 시드 42, greedy, 답변 최대 256토큰 |
| 채점 모델 | Qwen3.5-4B, Faithfulness·판단 보류 판정 |

**선정 순서.** 각 후보에서 반올림 전 Validation Faithfulness가 가장 높은 rank를 고른 후, 두 후보를 같은 규칙으로 비교한다. 동점이면 판단 보류 성공 건수, 사전 지정 필수 조건의 누락 건수, 최대 GPU 메모리 순서로 결정한다. 이 기준까지 같으면 낮은 rank와 모델 ID 사전순을 적용한다. 선정 시 유효 문항 수와 상위 조합들이 공통으로 채점된 문항의 차이도 기록한다.

필수 조건 판독이 필요한 동점이면 `validate`가 대상 조합을 출력한다. `validation.csv`의 해당 행에서 모델 ID와 어댑터 절대 경로를 확인한다. `review_tie_conditions.py prepare --rubric runs/conditions.json --out runs/tie-review`에 각 대상의 `--candidate 모델ID rank 문항별JSONL 행의모델명`을 붙인다. 문항별 JSONL은 `results/experiment/validation/<어댑터 상위 폴더명>/per_example.jsonl`, 행의 모델명은 CSV의 어댑터 경로다. 판독자는 `runs/tie-review/annotations.jsonl`의 각 조건이 정확히 표현됐는지 `covered`에 true/false로 기록한다. 이후 두 명령으로 선정을 마친 뒤 Test를 실행한다.

```bash
python scripts/review_tie_conditions.py summarize --review runs/tie-review --out runs/omissions.csv
python scripts/run_experiment.py validate --baseline "$BASELINE_DIR" --tie-omissions runs/omissions.csv
```

| 서버 출력 | 발표자료에서의 용도 |
| --- | --- |
| `runs/seed42/<조합>/adapter/` | 해당 조합의 최적 어댑터 |
| `runs/seed42/<조합>/train_config.json`, `log_history.json` | 학습 비용, 최적 epoch, 종료 시점 |
| `results/experiment/validation.csv` | 학습 전 2개와 미세조정 6개의 Validation 비교 |
| `results/experiment/selection.json` | 최종 모델·rank·선정 기준·공통 ID 비교 기록 |
| `results/experiment/test.csv` | 선정 모델의 학습 전후 Test 성능 |
| `results/experiment/test/{base,tuned}/per_example.jsonl` | 동일 문항을 짝지은 분석·오류 판독용 원자료 |

## 4. 추가 분석과 발표용 그림

```bash
python scripts/run_additional.py automatic
python scripts/run_additional.py prepare-review
```

첫 명령은 Test의 학습 전후 Faithfulness를 같은 ID끼리 연결해 그룹 단위 양측 대응 순열검정을 수행하고, 판단 보류 성공↔실패 전환을 집계한다. 여섯 어댑터의 가중치 스펙트럼과 선정 어댑터의 적용률 5단계별 모범답안 토큰 손실도 계산한다.

`automatic`은 별도 Train 문항 5개로 워밍업한 뒤 원본과 선정 어댑터를 각각 로드해 동일 Validation 100문항에서 추론 비용을 계측한다. `results/analysis/inference/inference.csv`에 첫 토큰과 마지막 토큰까지의 지연 p50·p95, 첫 토큰 이후 생성 속도, 평균 출력 길이, 최대 할당 GPU 메모리를 저장한다. 입력을 GPU로 옮긴 직후부터 재며, 동일 GPU·4비트 NF4·greedy·배치 1·최대 256토큰을 사용한다.

`prepare-review`는 모델명과 학습 상태를 가린 판독 파일을 만든다. 정보 부족 실험은 같은 12문항을 Kanana 학습 전·r8·r16·r32에 적용한다. 근거 교체는 제품명이 명시된 Validation 설명 문항을 대상으로 같은 금기 유형 안에서 제품과 모든 성분이 겹치지 않는 근거를 문항 ID 순으로 고른다. 적합한 교체 근거가 없는 문항 수와 사용한 문항·근거 ID는 `evidence-swap-cases/manifest.json`에 기록한다. 판독자에게 전달하는 파일은 아래와 같다.

| 파일 | 판독할 항목 |
| --- | --- |
| `results/analysis/behavior-review/review.csv` | `actual_behavior`에 설명·추가 질문·판단 보류·분류 불가 중 하나 입력 |
| `results/analysis/triplet-rank-review/annotations.jsonl` | `action_ok`에 기대 행동 충족 여부, `condition_coverage`에 사전 지정 필수 조건별 포함 여부를 JSON 불리언으로 입력 |
| `results/analysis/evidence-swap-review/annotations.jsonl` | 원래 근거는 정확한 설명 여부를, 교체 근거는 불일치 지적 또는 판단 보류 여부를 `action_ok`에 입력. 교체 근거의 사유·조건을 질문 속 약에 적용한 경우 `misapplied`도 표시 |

학습과 Test를 마친 직후 발표용 성능표와 비용 산점도만 먼저 보려면 다음 명령을 실행한다.

```bash
python scripts/report_experiment.py --validation results/experiment/validation.csv \
  --test results/experiment/test.csv --out results/analysis/initial-report
```

판독을 완료한 뒤 다음 명령으로 결과를 집계한다. 정보 부족 실험은 `triplets-scores/triplets.json`, 근거 교체 실험은 `evidence-swap-scores/evidence-swap.json`에 기록된다. JSON의 `before`와 `after`는 원본과 선정 어댑터를 가리킨다. 근거 교체의 각 성공·오적용 건수 분모는 해당 모델의 전체 질문 쌍 수이며 빈 응답도 분모에 포함한다. 파일 경로는 `--out` 아래 기준이다. 발표 표에는 점수는 소수 셋째 자리, 판단 보류 성공률은 소수 첫째 자리와 성공/유효 건수를 함께 쓴다.

```bash
python scripts/run_additional.py finish-review
```

### 선택적 탐색 분석: 데이터셋 분할별 문항 길이

Validation·Test의 문항 길이 비교는 데이터셋의 특성을 보조적으로 확인하는 탐색 분석이며, 모델 학습·성능 비교의 필수 단계가 아니다. 원천 유형별 그룹 수를 보존한 양측 정확 순열검정과 세 검정의 Holm 보정 결과는 [results/dataset_stats](results/dataset_stats/README.md)에 보존한다. 기본 `automatic` 및 `finish-review`에서는 이 분석을 실행하거나 결과 파일을 요구하지 않는다. 기존 분석 결과 디렉터리는 삭제할 필요가 없다.

재현이 필요한 경우에만 CPU 환경에서 별도로 실행한다(기존 파일을 덮어쓰지 않도록 새로운 출력 경로 지정).

```bash
python scripts/compare_split_lengths.py --validation data/val.jsonl --test data/test.jsonl \
  --out results/dataset_stats/split_lengths_reproduced.csv
```

## 5. 제품명→성분→DUR 규칙 시연

최종 선정 후 원천 API에서 수집한 CSV 또는 데이터 구축에 사용한 JSON/JSONL과 선정 어댑터로 실행한다. 질문에는 원천 품목에 있는 제품명을 넣는다. 유형은 병용금기 `interaction`, 임부금기 `pregnancy`, 특정연령대금기 `age` 중에서 고른다.

```bash
ADAPTER=$(python -c "import json; print(json.load(open('results/experiment/selection.json'))['selected']['adapter'])")
read -r -p '병용 여부를 묻는 실제 시연 질문: ' DEMO_QUESTION
python scripts/demo_dur.py --data-dir dur_csv --kind interaction --question "$DEMO_QUESTION" \
  --adapter "$ADAPTER" --output results/analysis/demo.json --html results/analysis/demo.html
```

수집 CSV를 사용할 경우 `dur_csv`에 전체 원천을 `dur_interaction.csv`, `dur_pregnancy.csv`, `dur_age.csv`로 준비한다. 연결 확인용 소량 파일과 전체 원본의 파일명이 비슷할 수 있으므로 수집 행 수를 확인한다.

HTML에서 조회된 원천 기록과 같은 질문·근거에 대한 실제 학습 전후 답변을 대조한다. `--adapter`를 생략하면 CPU에서 근거 조회만 확인할 수 있다. 원천 파일과 최종 모델의 실제 출력이 있어야 시연 화면을 발표에 사용할 수 있다.
