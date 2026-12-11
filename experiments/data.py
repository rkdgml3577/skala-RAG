"""데이터 로딩 / region 정규화 / 메타데이터 확장 / 임베딩 텍스트 구성.

교수님 피드백 반영 지점
  - region 값(`강원/경기`, `경기/강원`)을 적재 전에 정규화한다.
  - Chroma는 metadata 값으로 list를 허용하지 않으므로, 다중 지역은
    `reg_<지역>: True` 플래그로 펼쳐 저장한다. (`$or`로 다중 조건 검색 가능)
  - coast / category 같은 확장 메타데이터를 붙여 "동해안 해수욕장" 같은
    행정구역으로 표현 불가능한 질문에 대응한다.
  - title, region을 page_content에 포함시켜 임베딩한다.
"""
import os
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(PROJECT_DIR, "korea_tour_spots_wiki.csv")

# 29개 관광지에 대한 확장 메타데이터 (수작업 큐레이션)
# 실제 서비스라면 이 테이블을 LLM 자동 태깅으로 만들어야 하고,
# 그때는 태깅 오류가 그대로 검색 오류가 된다 -- 교수님께 여쭌 지점.
EXTRA = {
    "경복궁":        ("궁궐", ""),
    "창덕궁":        ("궁궐", ""),
    "북촌한옥마을":   ("전통마을", ""),
    "남산서울타워":   ("전망대", ""),
    "명동":          ("번화가", ""),
    "동대문디자인플라자": ("현대건축", ""),
    "롯데월드":      ("테마파크", ""),
    "에버랜드":      ("테마파크", ""),
    "수원 화성":     ("성곽", ""),
    "인천 차이나타운": ("번화가", "서해안"),
    "송도 센트럴파크": ("공원", "서해안"),
    "남이섬":        ("섬", ""),
    "비무장지대":     ("안보유적", ""),
    "설악산 국립공원": ("산", ""),
    "속초해수욕장":   ("해수욕장", "동해안"),
    "경포해변":      ("해수욕장", "동해안"),
    "안동 하회마을":  ("전통마을", ""),
    "불국사":        ("사찰", ""),
    "석굴암":        ("사찰", ""),
    "경주":          ("역사도시", ""),
    "해운대해수욕장":  ("해수욕장", "남해안"),
    "감천문화마을":   ("전통마을", ""),
    "자갈치시장":     ("시장", "남해안"),
    "전주한옥마을":   ("전통마을", ""),
    "순천만":        ("습지", "남해안"),
    "지리산 국립공원": ("산", ""),
    "한라산":        ("산", ""),
    "성산일출봉":     ("자연경관", ""),
    "만장굴":        ("동굴", ""),
}

ALL_REGIONS = ["서울", "경기", "인천", "강원", "경북", "경남", "부산", "전북", "전남", "제주"]


def normalize_regions(raw: str) -> list[str]:
    """'경기/강원' -> ['강원', '경기'] (순서 무관하게 동일한 집합으로)"""
    return sorted({p.strip() for p in raw.split("/") if p.strip()})


def load_chunks(chunk_size: int = 500, chunk_overlap: int = 50):
    loader = CSVLoader(
        file_path=CSV_PATH, source_column="url",
        metadata_columns=["title", "region"], content_columns=["content"],
        encoding="utf-8-sig", csv_args={"delimiter": ","},
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, length_function=len)
    return splitter.split_documents(loader.load())


def build_documents(enrich: bool):
    """enrich=False -> 노트북 원본과 동일한 형태 (대조군)
       enrich=True  -> 관광지명/지역/분류를 본문에 포함 (실험군)"""
    docs = []
    for d in load_chunks():
        title = d.metadata["title"]
        regions = normalize_regions(d.metadata["region"])
        category, coast = EXTRA.get(title, ("", ""))

        body = d.page_content
        if body.startswith("content: "):     # CSVLoader가 붙이는 컬럼명 접두사 제거
            body = body[len("content: "):]

        meta = {
            "title": title,
            "region_raw": d.metadata["region"],
            "regions": "|".join(regions),
            "category": category,
            "coast": coast,
            "source": d.metadata.get("source", ""),
        }
        for r in regions:                    # Chroma가 list를 못 받으므로 플래그로 펼침
            meta[f"reg_{r}"] = True

        if enrich:
            head = f"관광지명: {title}\n지역: {' '.join(regions)}"
            if category:
                head += f"\n분류: {category}"
            if coast:
                head += f"\n해안: {coast}"
            content = f"{head}\n내용: {body}"
        else:
            content = d.page_content

        new = d.model_copy()
        new.page_content = content
        new.metadata = meta
        docs.append(new)
    return docs
