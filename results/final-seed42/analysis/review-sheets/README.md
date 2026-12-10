# 시드 42 블라인드 판독 결과

| 분석 | 검수 완료 엑셀 | 변환본 | 완료 행 |
| --- | --- | --- | ---: |
| 행동유형 | [행동유형_판독완료.xlsx](행동유형_판독완료.xlsx) | [review.csv](../behavior-review/review.csv) | 200 / 200 |
| 정보부족 | [정보부족_판독완료.xlsx](정보부족_판독완료.xlsx) | [annotations.jsonl](../triplet-rank-review/annotations.jsonl) | 48 / 48 |
| 근거교체 | [근거교체_판독완료.xlsx](근거교체_판독완료.xlsx) | [annotations.jsonl](../evidence-swap-review/annotations.jsonl) | 156 / 156 |

Drive에서 받은 검수 완료 엑셀 3개의 바이트를 그대로 보관했다. 각 엑셀의 판독자용 필드로 가져오기 입력을 복원한 뒤 Python 3.12 가상환경에서 저장소의 `scripts/review_sheets.py import`를 실행했다. 변환 후 404개 행의 `review_id`와 각 판독값을 엑셀과 대조했다. 서버 원본 판독 파일과의 비교는 별도로 필요하다.

## 행동유형 집계

[혼동행렬](../behavior-scores/confusion.csv)은 동결 Test 문항을 ID순으로 정렬하고 `response_behavior.py prepare`와 동일하게 학습 전·후 행을 배치한 뒤 시드 42로 섞어 재현했다. 재현한 `R0001`–`R0200`의 질문이 엑셀과 모두 일치했으며, 저장소의 `response_behavior.py summarize`로 집계했다. 기대 유형과 일치한 답변은 학습 전 36/100건, 학습 후 74/100건이었다. 원본 서버 키와의 일치 여부는 확인 대기 중이다.

## 서버에서 남은 집계

정보부족·근거교체의 모델·rank 연결에는 서버에서 최초로 생성한 `triplet-rank-review/private_key.json`과 `evidence-swap-review/private_key.json`이 필요하다. 원본 서버 판독 폴더에서 다음 명령으로 엑셀 입력을 반영한 뒤 최종 집계를 실행할 수 있다. 키 파일은 서버에서 사용한다.

```bash
workbooks=results/final-seed42/analysis/review-sheets
python scripts/review_sheets.py import behavior "$workbooks/행동유형_판독완료.xlsx"
python scripts/review_sheets.py import triplet "$workbooks/정보부족_판독완료.xlsx"
python scripts/review_sheets.py import swap "$workbooks/근거교체_판독완료.xlsx"
python scripts/run_additional.py finish-review
```
