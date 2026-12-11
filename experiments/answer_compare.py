"""baseline 파이프라인 vs 개선 파이프라인의 최종 '답변' 비교."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env"))

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from experiments.data import build_documents, PROJECT_DIR
from experiments.pipeline import analyze_query, build_filter, KeywordIndex, rrf_fuse, llm_rerank
from experiments.run_ablation import INDEX_DIR, dedup_by_title, K, POOL

PROMPT = ChatPromptTemplate.from_template("""
당신은 한국 관광 전문 안내원입니다.
아래 [참고 문서]만을 근거로 질문에 답변하세요.
참고 문서에 없는 내용은 "해당 정보를 찾을 수 없습니다"라고 답하세요.

[참고 문서]
{context}

[질문]
{question}

[답변]
""")

def fmt(docs):
    return "\n\n".join(f"[{d.metadata['title']} | {d.metadata['region_raw']}]\n{d.page_content}"
                       for d in docs)

emb = OpenAIEmbeddings(model="text-embedding-3-small")
base = Chroma(persist_directory=os.path.join(INDEX_DIR, "baseline"),
              embedding_function=emb, collection_name="baseline")
rich = Chroma(persist_directory=os.path.join(INDEX_DIR, "enriched"),
              embedding_function=emb, collection_name="enriched")
kw = KeywordIndex(build_documents(enrich=True))
llm = ChatOpenAI(model="gpt-5.2", temperature=0.2)
chain = PROMPT | llm | StrOutputParser()

QUESTIONS = ["부산의 대표적인 해안 관광지를 알려주세요.",
             "제주도에서 꼭 방문해야 할 관광 명소는 어디인가요?"]

for q in QUESTIONS:
    print("=" * 78); print(f"Q. {q}\n")

    b = base.similarity_search(q, k=K)
    print(f"[A. baseline] 검색: {[d.metadata['title'] for d in b]}")
    print(chain.invoke({"context": fmt(b), "question": q}).strip(), "\n")

    cond = analyze_query(q)
    where = build_filter(cond)
    vec = rich.similarity_search(q, k=POOL, filter=where) if where else rich.similarity_search(q, k=POOL)
    if where and len(vec) < POOL:
        seen = {(d.metadata["title"], d.page_content[:60]) for d in vec}
        vec += [d for d in rich.similarity_search(q, k=POOL)
                if (d.metadata["title"], d.page_content[:60]) not in seen]
    cands = dedup_by_title(rrf_fuse([vec, [d for d, _ in kw.search(q, POOL)]], POOL))
    g = llm_rerank(q, cands[:POOL], K)
    print(f"[G. 개선] 검색: {[d.metadata['title'] for d in g]}")
    print(chain.invoke({"context": fmt(g), "question": q}).strip(), "\n")
