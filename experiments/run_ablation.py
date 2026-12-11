"""단계별 ablation: 교수님이 제시한 파이프라인을 하나씩 쌓으며 Recall@5를 측정."""
import os, sys, shutil, argparse
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from experiments.data import build_documents, PROJECT_DIR
from experiments.evalset import EVALSET, recall_at_k, hit_at_1
from experiments.pipeline import (analyze_query, build_filter, KeywordIndex,
                                  rrf_fuse, llm_rerank)

INDEX_DIR = os.path.join(PROJECT_DIR, "experiments", ".index")
K = 5          # 최종 반환 개수
POOL = 20      # 결합/재정렬에 쓸 후보 수


def get_store(name: str, enrich: bool, emb, rebuild: bool):
    path = os.path.join(INDEX_DIR, name)
    docs = build_documents(enrich=enrich)
    if rebuild:
        shutil.rmtree(path, ignore_errors=True)
    if os.path.exists(path):
        return Chroma(persist_directory=path, embedding_function=emb,
                      collection_name=name), docs
    return Chroma.from_documents(documents=docs, embedding=emb,
                                 persist_directory=path, collection_name=name), docs


def dedup_by_title(docs):
    """같은 관광지의 청크가 상위를 독식하는 것을 막는다 (LLM 없이)."""
    seen, out = set(), []
    for d in docs:
        t = d.metadata["title"]
        if t not in seen:
            seen.add(t); out.append(d)
    return out


def search(store, kw_index, query, *, use_region, use_extra, hybrid,
           rerank, fallback, model, dedup=False):
    cond = analyze_query(query)
    where = build_filter(cond, use_region=use_region, use_extra=use_extra) \
        if (use_region or use_extra) else None

    n = POOL if (hybrid or rerank) else K
    vec = store.similarity_search(query, k=n, filter=where) if where \
        else store.similarity_search(query, k=n)

    used_fallback = False
    if fallback and where and len(vec) < n:
        # 필터가 과하게 좁혔을 때 조건을 풀어 후보를 보충
        used_fallback = True
        extra = store.similarity_search(query, k=n)
        seen = {(d.metadata["title"], d.page_content[:60]) for d in vec}
        vec += [d for d in extra
                if (d.metadata["title"], d.page_content[:60]) not in seen]

    cands = rrf_fuse([vec, [d for d, _ in kw_index.search(query, n)]], n) if hybrid else vec
    if dedup:
        cands = dedup_by_title(cands)
    if rerank:
        cands = llm_rerank(query, cands[:POOL], K, model=model)
    return [d.metadata["title"] for d in cands[:K]], used_fallback


def evaluate(label, store, kw_index, model, **opts):
    rec, hit, fb, per_type = [], [], 0, {}
    for q, gold, qtype in EVALSET:
        titles, used = search(store, kw_index, q, model=model, **opts)
        r = recall_at_k(titles, gold, K)
        rec.append(r); hit.append(hit_at_1(titles, gold)); fb += used
        per_type.setdefault(qtype, []).append(r)
    return {
        "label": label,
        "recall": sum(rec) / len(rec),
        "hit1": sum(hit) / len(hit),
        "fallback": fb,
        "by_type": {t: sum(v) / len(v) for t, v in per_type.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--model", default="gpt-5.2")
    ap.add_argument("--skip-rerank", action="store_true")
    args = ap.parse_args()

    emb = OpenAIEmbeddings(model="text-embedding-3-small")
    os.makedirs(INDEX_DIR, exist_ok=True)
    base_store, base_docs = get_store("baseline", False, emb, args.rebuild)
    rich_store, rich_docs = get_store("enriched", True, emb, args.rebuild)
    kw = KeywordIndex(rich_docs)
    print(f"색인 완료: baseline {base_store._collection.count()} / "
          f"enriched {rich_store._collection.count()}\n")

    off = dict(use_region=False, use_extra=False, hybrid=False,
               rerank=False, fallback=False, dedup=False)
    stages = [
        ("A. 원본 임베딩 + 벡터검색 (노트북 baseline)", base_store, {**off}),
        ("B. + 보강 임베딩 (관광지명·지역 포함)",        rich_store, {**off}),
        ("C. + 지역 필터 (규칙 추출 + 정규화 metadata)", rich_store, {**off, "use_region": True}),
        ("D. + 확장 metadata 필터 (coast·category)",    rich_store, {**off, "use_region": True, "use_extra": True}),
        ("E. + 키워드 검색 결합 (BM25, RRF)",           rich_store, {**off, "use_region": True, "use_extra": True, "hybrid": True}),
        ("E2. + 문서 단위 중복 제거 (LLM 없는 통제군)",   rich_store, {**off, "use_region": True, "use_extra": True, "hybrid": True, "dedup": True}),
    ]
    if not args.skip_rerank:
        stages += [
            ("F. + LLM 리랭킹",                         rich_store, {**off, "use_region": True, "use_extra": True, "hybrid": True, "rerank": True}),
            ("G. + fallback (필터 과잉 시 해제)",        rich_store, {**off, "use_region": True, "use_extra": True, "hybrid": True, "rerank": True, "fallback": True}),
        ]

    rows = []
    for label, store, opts in stages:
        r = evaluate(label, store, kw, args.model, **opts)
        rows.append(r)
        print(f"  {label:<44} Recall@5 {r['recall']:.3f}  Hit@1 {r['hit1']:.3f}")

    print("\n" + "=" * 92)
    print(f"{'단계':<46}{'Recall@5':>10}{'Hit@1':>8}{'explicit':>10}{'implicit':>10}{'ambig':>8}{'FB':>5}")
    print("-" * 92)
    for r in rows:
        b = r["by_type"]
        print(f"{r['label']:<46}{r['recall']:>10.3f}{r['hit1']:>8.3f}"
              f"{b.get('explicit',0):>10.3f}{b.get('implicit',0):>10.3f}"
              f"{b.get('ambiguous',0):>8.3f}{r['fallback']:>5}")
    print("=" * 92)


if __name__ == "__main__":
    main()
