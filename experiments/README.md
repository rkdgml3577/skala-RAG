# Naive RAG → 단계별 개선 실험

교수님 피드백에서 제시된 파이프라인을 단계별로 쌓으며 검색 성능을 측정한 기록.

```
질문 → 규칙으로 조건 추출 → 정규화 metadata 필터 → Vector Search
     → keyword(BM25) 결합 → reranking → 부족하면 fallback → LLM 답변 생성
```

## 실행

```bash
.venv/bin/python experiments/run_ablation.py --rebuild   # 색인 재생성 + 전체 측정
.venv/bin/python experiments/run_ablation.py --skip-rerank  # LLM 호출 없는 단계만
.venv/bin/python experiments/answer_compare.py           # 최종 답변 비교
```

## 파일

| 파일 | 역할 |
|---|---|
| `data.py` | region 정규화(`경기/강원`→`['강원','경기']`), 확장 metadata(coast·category), 임베딩 텍스트 보강 |
| `evalset.py` | 평가 질문 15개 + 정답 문서 라벨, Recall@K / Hit@1 |
| `pipeline.py` | 규칙 기반 조건 추출, Chroma 필터 생성, 한국어 BM25, RRF 결합, LLM 리랭킹 |
| `run_ablation.py` | 단계별 ablation 측정 |
| `answer_compare.py` | baseline vs 개선 파이프라인의 최종 답변 비교 |

평가셋: explicit 8 / implicit 6 / ambiguous 1. Recall@5는 상위 5개 청크가 커버한 정답 **문서** 비율.

## 결과

| 단계 | Recall@5 | Hit@1 | explicit | implicit |
|---|---|---|---|---|
| A. 원본 임베딩 + 벡터검색 (노트북 baseline) | 0.644 | 0.467 | 0.521 | 0.833 |
| B. + 보강 임베딩 (관광지명·지역 포함) | **0.544** | 0.667 | 0.375 | 0.778 |
| C. + 지역 필터 (규칙 + 정규화 metadata) | 0.711 | 0.800 | 0.688 | 0.778 |
| D. + 확장 metadata 필터 (coast·category) | **0.678** | 0.867 | 0.625 | 0.778 |
| E. + 키워드 검색 결합 (BM25, RRF) | 0.722 | 0.867 | 0.667 | 0.833 |
| E2. + 문서 단위 중복 제거 *(LLM 없는 통제군)* | 0.900 | 0.867 | 0.812 | 1.000 |
| F. + LLM 리랭킹 | 0.956 | 1.000 | 0.917 | 1.000 |
| G. + fallback | 0.956 | 1.000 | 0.917 | 1.000 |

## 관찰

1. **B에서 Recall이 떨어지고 Hit@1은 오른다.** 보강 임베딩은 정답 문서를 1위로 올리는 데는
   효과적이지만, 같은 문서의 청크가 상위를 독식해 여러 문서를 찾아야 하는 질문에서 손해를 본다.
2. **D에서 Recall이 또 떨어진다.** `해안`→`category=해수욕장` 규칙이 자갈치시장(`시장`)을,
   `불교`→`사찰` 규칙이 경주(`역사도시`)를 후보에서 제거한다. hard filter의 전형적 위험.
3. **F의 상승분 대부분은 리랭킹이 아니라 중복 제거였다.** 통제군 E2가 0.900,
   LLM 리랭킹을 얹은 F가 0.956 — LLM의 순 기여는 Recall +0.056, Hit@1 +0.133.
4. **fallback은 7회 작동했지만 지표를 바꾸지 못했다.** 뒤에 리랭킹이 있어 후보만 넓히고
   최종 순위에는 영향이 없었다.

## 최종 답변 비교

`"제주도에서 꼭 방문해야 할 관광 명소는?"`

- baseline: 상위 5개가 전주한옥마을 3 + 명동 + 경주 → **"해당 정보를 찾을 수 없습니다"**
- 개선(G): 한라산 · 성산일출봉 · 만장굴 → 세 곳 모두 근거와 함께 답변
