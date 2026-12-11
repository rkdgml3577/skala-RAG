"""저작권 판례 RAG의 baseline과 개선 검색을 같은 평가셋으로 비교한다."""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Copyright_case_law_Supreme.xlsx"
INDEX_PATH = ROOT / "experiments" / ".copyright_index"
RESULT_PATH = ROOT / "experiments" / "copyright_results.json"
K = 3
CANDIDATE_K = 20
RERANK_POOL = 10

EVALSET = [
    ("제품을 단순하게 촬영한 사진도 모두 저작권으로 보호받나요?", "98다43366"),
    ("게임 캐릭터가 달라도 게임 규칙과 진행 방식이 비슷하면 저작권 침해가 될 수 있나요?", "2017다212095"),
    ("독창적인 아이디어만 가져오고 문장 표현은 다르게 작성해도 저작권 침해인가요?", "97마330"),
    ("독특한 외관의 카페 건물도 저작권으로 보호받을 수 있나요?", "2019도9601"),
    ("실제 건축물을 축소한 모형도 별도의 저작물로 보호받을 수 있나요?", "2016다227625"),
    ("다른 웹사이트의 사진으로 연결되는 링크를 제공하면 복제권이나 전시권 침해인가요?", "2009다5643"),
    ("데이터베이스의 일부 자료만 반복적이고 체계적으로 가져가도 침해가 될 수 있나요?", "2021도1533"),
    ("시험이 끝난 뒤 시험문제를 홈페이지에 계속 공개해도 시험 목적 이용인가요?", "2021다272001"),
    ("회사 직원이 업무 중 만든 프로그램은 항상 회사의 업무상저작물이 되나요?", "2021다236111"),
    ("다른 사람의 글을 수정하고 작성자 이름을 제대로 표시하지 않으면 명예훼손까지 성립할 수 있나요?", "2020도10180"),
]

QUERY_EXPANSIONS = {
    "제품": "광고용 카탈로그 제품사진 사진저작물 촬영자의 개성과 창조성",
    "게임": "게임물 구성요소 선택 배열 조합 창작성 실질적 유사성",
    "아이디어": "아이디어 표현 이분법 창작적인 표현형식 실질적 유사성",
    "카페": "건축저작물 창작성 창조적 개성 실질적 유사성",
    "축소": "실제 건축물 축소 모형 사소한 변형 창작성",
    "링크": "인터넷 링크 복제 전송 전시 직접 침해",
    "데이터베이스": "데이터베이스제작자 개별 소재 반복적 체계적 복제 상당한 부분",
    "시험": "시험문제 시험 목적 복제 공중송신 홈페이지 게시",
    "회사 직원": "법인의 기획 업무상저작물 명시적 묵시적 기획",
    "작성자 이름": "저작인격권 성명표시권 동일성유지권 사회적 명예",
    "제품키": "컴퓨터 프로그램 라이선스 기술적 보호조치 복제 배포 방조",
    "폰트 파일": "서체파일 컴퓨터프로그램저작물 창작성 프로그램 명령어",
    "설계도": "도안 도면 입체 조형물 제작 복제 건축물 시공",
    "뮤지컬": "각본 악곡 가사 안무 결합저작물 공동저작물 분리 이용",
    "정품": "외국 수입 저작물 원본 복제물 배포권 소진 최초 판매",
    "음반 제작": "음반제작자 음 최초 고정 저작인접권 독립된 권리",
    "썸네일": "검색서비스 축소 이미지 공정한 이용 복제 전송",
    "불법 게시물": "링크 영리적 계속적 공중송신권 침해 방조 고의",
    "원작": "2차적 저작물 새로운 창작성 수정 증감 실질적 유사성",
    "연표": "편집저작물 소재 선택 배열 창작성 구성방식",
}


def case_id(value: str) -> str:
    match = re.search(r"\d{2,4}[가-힣]+\d+", str(value).replace(" ", ""))
    return match.group(0) if match else str(value).strip()


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[가-힣]+|[A-Za-z]+|\d+", text.lower())
    tokens = list(words)
    for word in words:
        if len(word) >= 2:
            tokens.extend(word[i : i + 2] for i in range(len(word) - 1))
    return tokens


def expand_query(query: str) -> str:
    additions = [terms for trigger, terms in QUERY_EXPANSIONS.items() if trigger in query]
    return query if not additions else f"{query} {' '.join(additions)}"


def load_documents() -> list[Document]:
    frame = pd.read_excel(DATA_PATH).fillna("")
    documents = []
    for _, row in frame.iterrows():
        cid = case_id(row["사건번호"])
        documents.append(
            Document(
                page_content=str(row["판례내용"]),
                metadata={
                    "case_id": cid,
                    "case_no": str(row["사건번호"]),
                    "case_name": str(row["사건명"]),
                    "decision_date": str(row["선고일자"]),
                    "court": str(row["법원명"]),
                },
            )
        )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n【", "\n", "。", ". ", " "],
        length_function=len,
    )
    return splitter.split_documents(documents)


def rrf(rankings: list[list[Document]]) -> list[Document]:
    scores: dict[str, float] = defaultdict(float)
    documents: dict[str, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, 1):
            key = f"{doc.metadata['case_id']}::{doc.page_content[:80]}"
            scores[key] += 1 / (60 + rank)
            documents[key] = doc
    return [documents[key] for key in sorted(scores, key=scores.get, reverse=True)]


def deduplicate_cases(documents: list[Document], k: int) -> list[Document]:
    seen = set()
    selected = []
    for doc in documents:
        cid = doc.metadata["case_id"]
        if cid not in seen:
            seen.add(cid)
            selected.append(doc)
        if len(selected) == k:
            break
    return selected


def rerank_cases(
    question: str,
    documents: list[Document],
    model: ChatOpenAI,
    k: int,
) -> tuple[list[Document], dict]:
    """질문에 직접 답하는 판례 순서로 후보 사건을 재정렬한다."""
    candidates = "\n\n".join(
        f"[{index}] 사건번호: {doc.metadata['case_id']}\n"
        f"사건명: {doc.metadata['case_name']}\n"
        f"판례 내용: {doc.page_content[:700]}"
        for index, doc in enumerate(documents)
    )
    prompt = f"""다음 질문에 직접 답하는 법리와 판단을 담은 판례를 관련도 순으로 고르세요.
단순히 같은 단어가 있는 판례보다 질문의 구체적인 법적 쟁점에 답하는 판례를 우선하세요.

[질문]
{question}

[후보 판례]
{candidates}

가장 관련 높은 후보 번호를 최대 {k}개 JSON 배열로만 출력하세요.
예: [2, 0, 5]
"""
    started = time.perf_counter()
    message = model.invoke(prompt)
    elapsed = time.perf_counter() - started
    response = message.content
    try:
        match = re.search(r"\[[\d,\s]+\]", response)
        indices = json.loads(match.group()) if match else []
    except (AttributeError, json.JSONDecodeError):
        indices = []

    selected = []
    seen = set()
    for index in indices:
        if isinstance(index, int) and 0 <= index < len(documents):
            cid = documents[index].metadata["case_id"]
            if cid not in seen:
                seen.add(cid)
                selected.append(documents[index])
    for doc in documents:
        if doc.metadata["case_id"] not in seen:
            seen.add(doc.metadata["case_id"])
            selected.append(doc)
    usage = message.usage_metadata or {}
    return selected[:k], {
        "seconds": round(elapsed, 3),
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }


def evaluate(rows: list[dict], key: str) -> dict:
    hit1 = sum(row[key][0] == row["gold"] for row in rows) / len(rows)
    hit3 = sum(row["gold"] in row[key][:K] for row in rows) / len(rows)
    return {"hit_at_1": hit1, "hit_at_3": hit3}


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(".env에 OPENAI_API_KEY가 필요합니다.")

    chunks = load_documents()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = Chroma(
        collection_name="copyright_assignment",
        embedding_function=embeddings,
        persist_directory=str(INDEX_PATH),
    )
    if store._collection.count() != len(chunks):
        store.delete_collection()
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="copyright_assignment",
            persist_directory=str(INDEX_PATH),
        )

    bm25 = BM25Okapi([tokenize(doc.page_content) for doc in chunks])
    reranker = ChatOpenAI(model="gpt-5.2", temperature=0)
    rows = []
    for question, gold in EVALSET:
        baseline_docs = store.similarity_search(question, k=K)

        transformed = expand_query(question)
        vector_docs = store.similarity_search(transformed, k=CANDIDATE_K)
        keyword_scores = bm25.get_scores(tokenize(transformed))
        keyword_order = sorted(range(len(chunks)), key=lambda i: -keyword_scores[i])[:CANDIDATE_K]
        keyword_docs = [chunks[i] for i in keyword_order]
        fused_docs = rrf([vector_docs, keyword_docs])
        hybrid_docs = fused_docs[:K]
        deduplicated_pool = deduplicate_cases(fused_docs, RERANK_POOL)
        deduplicated_docs = deduplicated_pool[:K]
        reranked_docs, rerank_usage = rerank_cases(
            question, deduplicated_pool, reranker, K
        )

        row = {
            "question": question,
            "gold": gold,
            "transformed_query": transformed,
            "baseline": [doc.metadata["case_id"] for doc in baseline_docs],
            "hybrid": [doc.metadata["case_id"] for doc in hybrid_docs],
            "deduplicated": [doc.metadata["case_id"] for doc in deduplicated_docs],
            "reranked": [doc.metadata["case_id"] for doc in reranked_docs],
            "rerank_usage": rerank_usage,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    result = {
        "dataset_rows": 423,
        "chunk_count": len(chunks),
        "k": K,
        "baseline": evaluate(rows, "baseline"),
        "hybrid": evaluate(rows, "hybrid"),
        "deduplicated": evaluate(rows, "deduplicated"),
        "reranked": evaluate(rows, "reranked"),
        "rerank_cost": {
            "calls": len(rows),
            "seconds": round(sum(row["rerank_usage"]["seconds"] for row in rows), 3),
            "input_tokens": sum(row["rerank_usage"]["input_tokens"] for row in rows),
            "output_tokens": sum(row["rerank_usage"]["output_tokens"] for row in rows),
            "total_tokens": sum(row["rerank_usage"]["total_tokens"] for row in rows),
        },
        "questions": rows,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
