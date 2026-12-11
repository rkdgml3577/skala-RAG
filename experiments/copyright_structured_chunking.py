"""고정 길이 청킹과 판례 구조 기반 청킹을 비교한다."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.copyright_ablation import (
    CANDIDATE_K,
    DATA_PATH,
    EVALSET,
    K,
    ROOT,
    RERANK_POOL,
    case_id,
    deduplicate_cases,
    evaluate,
    expand_query,
    rerank_cases,
    rrf,
    tokenize,
)


INDEX_PATH = ROOT / "experiments" / ".copyright_structured_index"
RESULT_PATH = ROOT / "experiments" / "copyright_structured_results.json"

ADDITIONAL_EVALSET = [
    ("정식 라이선스 없이 제품키만 판매해도 프로그램 저작권 침해를 도운 책임이 생길 수 있나요?", {"2021다303134"}),
    ("폰트 파일도 컴퓨터프로그램저작물로 보호받을 수 있나요?", {"98도732"}),
    ("저작권이 있는 설계도나 도안에 따라 입체 조형물을 만들면 복제에 해당하나요?", {"2016도15974"}),
    ("여러 사람이 만든 뮤지컬은 항상 하나의 공동저작물로 보나요?", {"2004마639"}),
    ("저작권자의 허락을 받아 외국에서 판매된 정품을 국내에서 다시 판매하면 배포권 침해인가요?", {"2020도17863"}),
    ("음반 제작자의 권리는 작사·작곡가의 저작권과 별도로 인정되나요?", {"2020다244672"}),
    ("이미지 검색을 위해 사진을 작은 썸네일로 제공하는 것은 공정한 이용이 될 수 있나요?", {"2005도7793"}),
    ("저작권 침해 불법 게시물의 링크를 영리적으로 계속 제공하면 방조 책임이 생길 수 있나요?", {"2017도19025"}),
    ("원작을 조금 수정하면 모두 새로운 2차적 저작물로 보호받나요?", {"2004다18736"}),
    ("역사적 사실을 정리한 연표는 소재를 모아 배열했다는 이유만으로 편집저작물이 되나요?", {"92마1081"}),
]

FULL_EVALSET = [
    (question, {"2021도1533", "2023도17354"} if gold == "2021도1533" else {gold})
    for question, gold in EVALSET
] + ADDITIONAL_EVALSET

# 사건번호 적중만으로는 청킹 품질을 볼 수 없어, 질문별 핵심 법리 문구도 확인한다.
EVIDENCE_TERMS = {
    "98다43366": ["사진저작물", "촬영자의 개성과 창조성"],
    "2017다212095": ["구성요소", "선택·배열", "실질적 유사"],
    "97마330": ["아이디어", "표현"],
    "2019도9601": ["카페", "창조적 개성"],
    "2016다227625": ["축소한 모형", "사소한 변형"],
    "2009다5643": ["인터넷 링크", "복제", "전송", "전시"],
    "2021도1533": ["반복적", "체계적", "상당한 부분"],
    "2023도17354": ["반복적", "체계적", "상당한 부분"],
    "2021다272001": ["시험의 목적", "정당한 범위", "해당하지"],
    "2021다236111": ["법인 등의 기획", "묵시적인 기획", "업무상저작물"],
    "2020도10180": ["저작인격권", "사회적 가치", "위험"],
    "2021다303134": ["제품키", "복제 또는 배포행위", "방조"],
    "98도732": ["서체파일", "컴퓨터프로그램", "창작성"],
    "2016도15974": ["도안이나 도면", "입체적인 조형물", "복제"],
    "2004마639": ["뮤지컬", "결합저작물", "공동저작물"],
    "2020도17863": ["외국에서", "배포권", "소진"],
    "2020다244672": ["음반제작자", "저작인접권", "독립된 권리"],
    "2005도7793": ["썸네일", "검색서비스", "공정한 이용"],
    "2017도19025": ["링크", "영리적", "공중송신권 침해의 방조"],
    "2004다18736": ["2차적 저작물", "새로운 창작성", "실질적 유사성"],
    "92마1081": ["연표", "선택이나 배열", "창작성"],
}


def normalize(text: str) -> str:
    return re.sub(r"[\s·'‘’\"“”]", "", text)


def section_type(heading: str, body: str) -> str:
    sample = f"{heading} {body[:250]}"
    if "주 문" in sample or "주문" in sample:
        return "주문"
    if any(word in sample for word in ["사안의 개요", "사실관계", "다음 사실"]):
        return "사실관계"
    if any(word in sample for word in ["법리", "규정하고", "요건", "판단기준"]):
        return "법리"
    if any(word in sample for word in ["원심", "판단", "살펴본다", "비추어"]):
        return "구체적 판단"
    if any(word in sample for word in ["결론", "그러므로", "상고를 기각"]):
        return "결론"
    return "이유"


def split_sections(text: str) -> list[tuple[str, str]]:
    """판결문의 큰 표지와 항 번호를 보존한 논리 단위로 나눈다."""
    cleaned = re.sub(r"\s+", " ", str(text)).strip()
    marker = re.compile(
        r"(?P<heading>【\s*주\s*문\s*】|【\s*이\s*유\s*】|"
        r"(?<!\d)(?:[1-9])\.\s+(?!\d))"
    )
    matches = list(marker.finditer(cleaned))
    if not matches:
        return [("판결문", cleaned)]

    sections = []
    if matches[0].start() > 0:
        sections.append(("서두", cleaned[: matches[0].start()].strip()))
    for index, match in enumerate(matches):
        start = match.start()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(cleaned)
        block = cleaned[start:end].strip()
        heading = match.group("heading").strip()
        if block:
            sections.append((heading, block))
    return sections


def load_structured_documents() -> list[Document]:
    frame = pd.read_excel(DATA_PATH).fillna("")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=180,
        separators=[". ", "다. ", "고, ", "; ", " "],
        length_function=len,
    )
    chunks = []
    for _, row in frame.iterrows():
        cid = case_id(row["사건번호"])
        base_meta = {
            "case_id": cid,
            "case_no": str(row["사건번호"]),
            "case_name": str(row["사건명"]),
            "decision_date": str(row["선고일자"]),
            "court": str(row["법원명"]),
        }
        for section_index, (heading, body) in enumerate(split_sections(row["판례내용"])):
            kind = section_type(heading, body)
            prefix = (
                f"사건번호: {cid}\n사건명: {row['사건명']}\n"
                f"판결문 구조: {kind} ({heading})\n"
            )
            for part_index, part in enumerate(splitter.split_text(body)):
                metadata = {
                    **base_meta,
                    "section_type": kind,
                    "section_heading": heading,
                    "section_index": section_index,
                    "part_index": part_index,
                }
                chunks.append(Document(page_content=prefix + part, metadata=metadata))
    return chunks


def evidence_hit(documents: list[Document], golds: set[str]) -> bool:
    for gold in golds:
        terms = [normalize(term) for term in EVIDENCE_TERMS[gold]]
        content = normalize(
            " ".join(
                doc.page_content
                for doc in documents
                if doc.metadata["case_id"] == gold
            )
        )
        if content and all(term in content for term in terms):
            return True
    return False


def evaluate_multi(rows: list[dict], key: str) -> dict:
    hit1 = sum(row[key][0] in row["gold"] for row in rows) / len(rows)
    hit3 = sum(bool(set(row[key][:K]) & set(row["gold"])) for row in rows) / len(rows)
    return {"hit_at_1": hit1, "hit_at_3": hit3}


def restore_context(
    question: str,
    ranked_cases: list[Document],
    structured_chunks: list[Document],
    chunks_per_case: int = 2,
) -> list[Document]:
    """검색된 사건 안에서 질문과 가까운 구조 조각을 복원한다."""
    chunks_by_case: dict[str, list[Document]] = {}
    for chunk in structured_chunks:
        chunks_by_case.setdefault(chunk.metadata["case_id"], []).append(chunk)

    query_tokens = tokenize(expand_query(question))
    restored = []
    for ranked in ranked_cases:
        case_chunks = chunks_by_case.get(ranked.metadata["case_id"], [])
        if not case_chunks:
            restored.append(ranked)
            continue
        local_bm25 = BM25Okapi([tokenize(doc.page_content) for doc in case_chunks])
        scores = local_bm25.get_scores(query_tokens)
        order = sorted(range(len(case_chunks)), key=lambda i: -scores[i])
        seen = set()
        for index in order:
            doc = case_chunks[index]
            key = (doc.metadata["section_index"], doc.metadata["part_index"])
            if key not in seen:
                seen.add(key)
                restored.append(doc)
            if len(seen) == chunks_per_case:
                break
    return restored


def search(
    question: str,
    chunks: list[Document],
    store: Chroma,
    bm25: BM25Okapi,
    reranker: ChatOpenAI,
) -> tuple[list[Document], list[Document], dict]:
    transformed = expand_query(question)
    vector_docs = store.similarity_search(transformed, k=CANDIDATE_K)
    scores = bm25.get_scores(tokenize(transformed))
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])[:CANDIDATE_K]
    keyword_docs = [chunks[i] for i in order]
    fused = rrf([vector_docs, keyword_docs])
    candidates = deduplicate_cases(fused, RERANK_POOL)
    ranked_cases, usage = rerank_cases(question, candidates, reranker, K)

    # 사건 다양성을 위한 중복 제거는 유지하되, 최종 선택된 사건마다 검색 점수가
    # 높은 구조 조각을 최대 2개까지 복원해 사실관계와 법리를 함께 전달한다.
    expanded_context = []
    for ranked in ranked_cases:
        same_case = [
            doc for doc in fused if doc.metadata["case_id"] == ranked.metadata["case_id"]
        ]
        seen = set()
        for doc in [ranked, *same_case]:
            key = (doc.metadata["section_index"], doc.metadata["part_index"])
            if key not in seen:
                seen.add(key)
                expanded_context.append(doc)
            if len(seen) == 2:
                break
    return ranked_cases, expanded_context, usage


def main() -> None:
    load_dotenv(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(".env에 OPENAI_API_KEY가 필요합니다.")

    chunks = load_structured_documents()
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    store = Chroma(
        collection_name="copyright_structured",
        embedding_function=embeddings,
        persist_directory=str(INDEX_PATH),
    )
    if store._collection.count() != len(chunks):
        store.delete_collection()
        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name="copyright_structured",
            persist_directory=str(INDEX_PATH),
        )

    from experiments.copyright_ablation import INDEX_PATH as FLAT_INDEX, load_documents

    flat_chunks = load_documents()
    flat_store = Chroma(
        collection_name="copyright_assignment",
        embedding_function=embeddings,
        persist_directory=str(FLAT_INDEX),
    )
    flat_bm25 = BM25Okapi([tokenize(doc.page_content) for doc in flat_chunks])
    structured_bm25 = BM25Okapi([tokenize(doc.page_content) for doc in chunks])
    reranker = ChatOpenAI(model="gpt-5.2", temperature=0)

    rows = []
    for question, golds in FULL_EVALSET:
        baseline_docs = flat_store.similarity_search(question, k=K)

        transformed = expand_query(question)
        vector_docs = flat_store.similarity_search(transformed, k=CANDIDATE_K)
        scores = flat_bm25.get_scores(tokenize(transformed))
        order = sorted(range(len(flat_chunks)), key=lambda i: -scores[i])[:CANDIDATE_K]
        flat_candidates = deduplicate_cases(
            rrf([vector_docs, [flat_chunks[i] for i in order]]), RERANK_POOL
        )
        flat_docs, flat_usage = rerank_cases(
            question, flat_candidates, reranker, K
        )
        combined_context = restore_context(question, flat_docs, chunks)

        structured_docs, structured_context, structured_usage = search(
            question, chunks, store, structured_bm25, reranker
        )
        row = {
            "question": question,
            "gold": sorted(golds),
            "baseline": [doc.metadata["case_id"] for doc in baseline_docs],
            "flat_reranked": [doc.metadata["case_id"] for doc in flat_docs],
            "structured": [doc.metadata["case_id"] for doc in structured_docs],
            "sections": [doc.metadata["section_type"] for doc in structured_docs],
            "context_sections": [
                f"{doc.metadata['case_id']}:{doc.metadata['section_type']}"
                for doc in structured_context
            ],
            "flat_evidence_hit": evidence_hit(flat_docs, golds),
            "combined_context_evidence_hit": evidence_hit(combined_context, golds),
            "structured_evidence_hit": evidence_hit(structured_context, golds),
            "flat_rerank_usage": flat_usage,
            "structured_rerank_usage": structured_usage,
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    initial_rows = rows[: len(EVALSET)]
    result = {
        "question_count": len(rows),
        "initial_10_evaluation": {
            "baseline_retrieval": evaluate_multi(initial_rows, "baseline"),
            "flat_retrieval": evaluate_multi(initial_rows, "flat_reranked"),
            "structured_retrieval": evaluate_multi(initial_rows, "structured"),
            "flat_evidence_hit_at_3": sum(
                row["flat_evidence_hit"] for row in initial_rows
            ) / len(initial_rows),
            "structured_evidence_hit_at_3": sum(
                row["structured_evidence_hit"] for row in initial_rows
            ) / len(initial_rows),
            "combined_context_evidence_hit_at_3": sum(
                row["combined_context_evidence_hit"] for row in initial_rows
            ) / len(initial_rows),
        },
        "flat_chunk_count": len(flat_chunks),
        "structured_chunk_count": len(chunks),
        "baseline_retrieval": evaluate_multi(rows, "baseline"),
        "flat_retrieval": evaluate_multi(rows, "flat_reranked"),
        "structured_retrieval": evaluate_multi(rows, "structured"),
        "flat_evidence_hit_at_3": sum(row["flat_evidence_hit"] for row in rows) / len(rows),
        "combined_context_evidence_hit_at_3": sum(
            row["combined_context_evidence_hit"] for row in rows
        ) / len(rows),
        "structured_evidence_hit_at_3": sum(
            row["structured_evidence_hit"] for row in rows
        ) / len(rows),
        "rerank_cost": {
            "calls": len(rows) * 2,
            "seconds": round(
                sum(
                    row["flat_rerank_usage"]["seconds"]
                    + row["structured_rerank_usage"]["seconds"]
                    for row in rows
                ),
                3,
            ),
            "total_tokens": sum(
                row["flat_rerank_usage"]["total_tokens"]
                + row["structured_rerank_usage"]["total_tokens"]
                for row in rows
            ),
        },
        "questions": rows,
    }
    RESULT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
