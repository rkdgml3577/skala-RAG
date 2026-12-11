"""교수님이 제시한 순서를 단계별로 구현.

  질문 -> 규칙으로 조건 추출 -> 정규화 metadata 필터 -> Vector Search
       -> keyword(BM25) 결합 -> reranking -> 부족하면 fallback -> 생성
"""
import json, re, os
from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------- 1) 조건 추출
REGION_ALIASES = {
    "서울특별시": "서울", "서울": "서울",
    "부산광역시": "부산", "부산": "부산",
    "인천광역시": "인천", "인천": "인천",
    "제주특별자치도": "제주", "제주도": "제주", "제주": "제주",
    "강원특별자치도": "강원", "강원도": "강원", "강원": "강원",
    "경기도": "경기", "경기": "경기",
    "경상북도": "경북", "경북": "경북",
    "경상남도": "경남", "경남": "경남",
    "전라북도": "전북", "전북": "전북",
    "전라남도": "전남", "전남": "전남",
}
# 도시명 -> 광역 지역 (규칙으로 처리 가능한 범위를 넓힌다)
CITY_TO_REGION = {
    "경주": "경북", "안동": "경북", "전주": "전북", "순천": "전남",
    "속초": "강원", "강릉": "강원", "수원": "경기", "해운대": "부산",
}
# 이 표현이 있으면 hard filter를 걸지 않는다 (교수님 지적: '부산 근처' 위험)
AMBIGUOUS_MARKERS = ["근처", "인근", "가까운", "주변", "부근"]
COASTS = ["동해안", "서해안", "남해안"]
CATEGORY_KEYWORDS = {
    "해수욕장": ["해수욕장", "해변", "해안"],
    "산": ["국립공원", "등산"],
    "시장": ["재래시장", "시장"],
    "전망대": ["전망대", "야경"],
    "테마파크": ["놀이공원", "테마파크"],
    "궁궐": ["궁궐", "고궁"],
    "사찰": ["사찰", "불교"],
}


def analyze_query(q: str) -> dict:
    """LLM 없이 규칙만으로 질문에서 검색 조건을 뽑는다."""
    ambiguous = any(m in q for m in AMBIGUOUS_MARKERS)

    regions = set()
    for alias, canon in REGION_ALIASES.items():
        if alias in q:
            regions.add(canon)
    for city, canon in CITY_TO_REGION.items():
        if city in q:
            regions.add(canon)

    coast = next((c for c in COASTS if c in q), None)
    category = next((cat for cat, kws in CATEGORY_KEYWORDS.items()
                     if any(k in q for k in kws)), None)

    return {"regions": sorted(regions), "coast": coast,
            "category": category, "ambiguous": ambiguous}


def build_filter(cond: dict, use_region=True, use_extra=True):
    """Chroma where 절. 애매한 질문이면 region 조건을 포기한다."""
    clauses = []
    if use_region and cond["regions"] and not cond["ambiguous"]:
        reg = [{f"reg_{r}": True} for r in cond["regions"]]
        clauses.append(reg[0] if len(reg) == 1 else {"$or": reg})
    if use_extra:
        if cond["coast"]:
            clauses.append({"coast": cond["coast"]})
        if cond["category"]:
            clauses.append({"category": cond["category"]})
    if not clauses:
        return None
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# ---------------------------------------------------------------- 2) 키워드 검색
def ko_tokenize(text: str) -> list[str]:
    """형태소 분석기 없이 쓰는 한국어 토크나이저.
    어절 + 문자 bigram을 같이 낸다. '제주도에서' -> 제주도에서, 제주, 주도, 도에, 에서"""
    words = re.findall(r"[가-힣]+|[a-zA-Z]+|[0-9]+", text)
    toks = list(words)
    for w in words:
        if len(w) >= 2:
            toks += [w[i:i + 2] for i in range(len(w) - 1)]
    return toks


class KeywordIndex:
    def __init__(self, docs):
        self.docs = docs
        self.bm25 = BM25Okapi([ko_tokenize(d.page_content) for d in docs])

    def search(self, query: str, k: int):
        scores = self.bm25.get_scores(ko_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.docs[i], float(scores[i])) for i in order]


# ---------------------------------------------------------------- 3) 결합 / 재정렬
def rrf_fuse(rankings: list[list], k: int, const: int = 60):
    """Reciprocal Rank Fusion. 점수 스케일이 다른 검색기를 순위로만 합친다."""
    score, keep = {}, {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            key = (doc.metadata["title"], doc.page_content[:60])
            score[key] = score.get(key, 0.0) + 1.0 / (const + rank + 1)
            keep[key] = doc
    best = sorted(score, key=lambda x: -score[x])[:k]
    return [keep[x] for x in best]


RERANK_PROMPT = """질문에 답하는 데 실제로 도움이 되는 순서로 문서를 재정렬하세요.

[질문]
{query}

[후보 문서]
{candidates}

가장 관련 높은 것부터 최대 {k}개의 번호만 JSON 배열로 출력하세요. 예: [3, 0, 7]
다른 설명은 쓰지 마세요."""


def llm_rerank(query: str, docs: list, k: int, model: str = "gpt-5.2"):
    """cross-encoder 대신 LLM으로 재정렬 (torch 설치 없이 실험하기 위한 선택)."""
    from langchain_openai import ChatOpenAI
    if not docs:
        return docs
    listing = "\n".join(
        f"[{i}] {d.metadata['title']}({d.metadata['region_raw']}) :: "
        f"{d.page_content[:160].replace(chr(10), ' ')}"
        for i, d in enumerate(docs))
    msg = ChatOpenAI(model=model, temperature=0).invoke(
        RERANK_PROMPT.format(query=query, candidates=listing, k=k))
    try:
        idx = json.loads(re.search(r"\[.*\]", msg.content, re.S).group())
        picked = [docs[i] for i in idx if isinstance(i, int) and 0 <= i < len(docs)]
    except Exception:
        return docs[:k]
    seen, out = set(), []
    for d in picked + docs:                      # LLM이 빠뜨린 건 원래 순서로 보충
        key = (d.metadata["title"], d.page_content[:60])
        if key not in seen:
            seen.add(key); out.append(d)
    return out[:k]
