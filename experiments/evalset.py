"""평가용 질문 + 정답 문서(문서 단위 라벨).

threshold나 개선 효과를 '감'으로 판단하지 않기 위한 최소 평가셋.
type
  explicit  : 질문에 행정구역명이 직접 등장 -> 규칙 기반 추출 + 필터 가능
  implicit  : 행정구역으로 표현 불가 -> 확장 메타데이터(coast/category)나 벡터 검색에 의존
  ambiguous : '근처' 처럼 해석이 필요 -> hard filter를 걸면 위험한 케이스
"""

EVALSET = [
    # --- explicit ---
    ("부산의 대표적인 해안 관광지를 알려주세요.",
     {"해운대해수욕장", "자갈치시장"}, "explicit"),
    ("제주도에서 꼭 방문해야 할 관광 명소는 어디인가요?",
     {"한라산", "성산일출봉", "만장굴"}, "explicit"),
    ("서울에서 전통 문화를 체험할 수 있는 관광지를 추천해 주세요.",
     {"경복궁", "창덕궁", "북촌한옥마을"}, "explicit"),
    ("강원도에 있는 자연 관광지의 특징은 무엇인가요?",
     {"설악산 국립공원", "속초해수욕장", "경포해변"}, "explicit"),
    ("경주에 있는 불교 문화유산을 알려주세요.",
     {"불국사", "석굴암", "경주"}, "explicit"),
    ("인천에서 가볼 만한 곳은 어디인가요?",
     {"인천 차이나타운", "송도 센트럴파크"}, "explicit"),
    ("경기도에 있는 놀이공원을 알려주세요.",
     {"에버랜드"}, "explicit"),
    ("전주 한옥마을은 어떤 곳인가요?",
     {"전주한옥마을"}, "explicit"),

    # --- implicit ---
    ("동해안에 있는 해수욕장을 추천해 주세요.",
     {"속초해수욕장", "경포해변"}, "implicit"),
    ("국립공원으로 지정된 산을 알려주세요.",
     {"설악산 국립공원", "지리산 국립공원", "한라산"}, "implicit"),
    ("야경을 보기 좋은 전망대가 있나요?",
     {"남산서울타워"}, "implicit"),
    ("분단의 역사를 느낄 수 있는 장소는 어디인가요?",
     {"비무장지대"}, "implicit"),
    ("재래시장을 구경하고 싶어요.",
     {"자갈치시장"}, "implicit"),
    ("조선 시대 궁궐에 대해 알려주세요.",
     {"경복궁", "창덕궁"}, "implicit"),

    # --- ambiguous ---
    ("부산 근처 바다 여행지를 추천해 주세요.",
     {"해운대해수욕장", "자갈치시장"}, "ambiguous"),
]


def recall_at_k(retrieved_titles: list[str], gold: set[str], k: int) -> float:
    """상위 k개 청크가 커버한 정답 '문서'의 비율."""
    found = set(retrieved_titles[:k]) & gold
    return len(found) / len(gold)


def hit_at_1(retrieved_titles: list[str], gold: set[str]) -> float:
    return 1.0 if retrieved_titles and retrieved_titles[0] in gold else 0.0
