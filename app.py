
# 필요한 라이브러리 불러오기
import os
import re
import json
import time
import requests
import xmltodict
import pandas as pd
import streamlit as st
from datetime import datetime
from google import genai

# ------------------------------------------------------------
# 1. 기본 설정
# ------------------------------------------------------------

st.set_page_config(
    page_title="LostFinder",
    page_icon="🔎",
    layout="wide"
)

MODEL_NAME = "gemini-3.1-flash-lite"
API_BASE_URL = "http://apis.data.go.kr/1320000/LosPtfundInfoInqireService/getPtLosfundInfoAccTpNmCstdyPlace"

# ------------------------------------------------------------
# 2. API 키 불러오기
# ------------------------------------------------------------

def get_secret_key(key_name):
    # 1. Streamlit Community Cloud secrets에서 불러오기
    try:
        if key_name in st.secrets:
            return st.secrets[key_name]
    except:
        pass

    # 2. 환경변수에서 불러오기
    value = os.getenv(key_name)
    if value:
        return value

    # 3. Colab Secrets에서 불러오기
    try:
        from google.colab import userdata
        return userdata.get(key_name)
    except:
        return None


GEMINI_API_KEY = get_secret_key("GEMINI_API_KEY")
POL_API = get_secret_key("POL_API")

# ------------------------------------------------------------
# 3. 공통 함수
# ------------------------------------------------------------

def safe_text(value):
    """
    결측값을 빈 문자열로 바꾸고 문자열로 정리하는 함수
    """
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except:
        pass
    return str(value).strip()


def clean_json_text(text):
    """
    Gemini 응답에서 JSON 부분만 추출하는 함수
    """
    text = safe_text(text)

    # 코드블록 형태 제거
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # 중간에 설명이 섞일 경우 JSON 객체만 추출
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        text = match.group(0)

    return text


def normalize_place_word(text):
    """
    지역명 비교를 위해 끝의 행정구역 표현을 간단히 정리하는 함수
    예: 창원시 → 창원
    """
    text = safe_text(text)
    text = re.sub(r"(특별시|광역시|자치시|자치도|시|군|구)$", "", text)
    return text


KNOWN_REGIONS = [
    "서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종",
    "수원", "성남", "고양", "용인", "부천", "안산", "안양", "평택",
    "시흥", "김포", "화성", "남양주", "파주", "의정부", "광명",
    "춘천", "원주", "강릉", "청주", "충주", "천안", "아산", "공주",
    "전주", "군산", "익산", "목포", "여수", "순천", "포항", "경주",
    "구미", "안동", "창원", "김해", "진주", "양산", "거제", "제주",
    "김포공항", "인천공항", "인천국제공항"
]


def find_regions_in_text(text):
    """
    후보 텍스트 안에 포함된 지역명을 찾는 함수
    """
    text = safe_text(text)
    found = []

    for region in KNOWN_REGIONS:
        if region in text and region not in found:
            found.append(region)

    return found


def unique_list(values):
    """
    빈 값과 중복 값을 제거한 리스트를 만드는 함수
    """
    result = []

    for value in values:
        value = safe_text(value)

        if value and value != "알 수 없음" and value not in result:
            result.append(value)

    return result


def get_location_parts(lost_info):
    """
    Gemini 분석 결과에서 지역명과 장소명을 안전하게 꺼내는 함수
    """

    region = normalize_place_word(lost_info.get("region", ""))
    place_name = safe_text(lost_info.get("place_name", ""))
    place = safe_text(lost_info.get("place", ""))

    if region == "알 수 없음":
        region = ""
    if place_name == "알 수 없음":
        place_name = ""
    if place == "알 수 없음":
        place = ""

    # region 필드가 비어 있으면 place 문장에서 지역명을 한 번 더 찾음
    if not region and place:
        found_regions = find_regions_in_text(place)
        if found_regions:
            region = normalize_place_word(found_regions[0])

    # place_name이 비어 있으면 place에서 region을 제거한 나머지를 장소명으로 활용
    if not place_name and place:
        place_name = place.replace(region, "").strip()
        place_name = re.sub(r"(에 있는|에서|근처|부근)", "", place_name).strip()

    return region, place_name, place


# ------------------------------------------------------------
# 4. Gemini 자연어 분석 함수
# ------------------------------------------------------------

def extract_lost_item_info(user_text):
    """
    Gemini를 이용하여 자연어 분실물 설명에서 검색 정보를 추출하는 함수
    """

    if not GEMINI_API_KEY:
        raise ValueError("Gemini API 키를 불러오지 못했습니다.")

    client = genai.Client(api_key=GEMINI_API_KEY)

    prompt = f"""
너는 분실물 검색을 도와주는 AI야.
아래 사용자의 분실물 설명에서 검색에 필요한 정보를 JSON 형식으로 추출해줘.

사용자 입력:
{user_text}

반드시 아래 JSON 형식으로만 답변해줘.
설명 문장은 쓰지 말고 JSON만 출력해줘.

{{
  "item_name": "분실한 물품명",
  "color": "색상 또는 알 수 없음",
  "region": "지역명 또는 알 수 없음",
  "place_name": "장소명 또는 알 수 없음",
  "place": "전체 분실 장소 또는 알 수 없음",
  "lost_date": "분실 날짜 또는 알 수 없음",
  "search_keywords": ["물품 검색어1", "물품 검색어2", "물품 검색어3"],
  "place_keywords": ["장소 검색어1", "장소 검색어2", "장소 검색어3"],
  "api_keyword": "공공데이터 API 검색에 사용할 가장 짧고 적절한 물품명"
}}

작성 규칙:
1. item_name은 사용자가 말한 물품명을 최대한 그대로 정리해줘.
2. color는 색상이 없으면 "알 수 없음"으로 써줘.
3. region은 도시, 구, 역명처럼 지역을 나타내는 말이 있으면 분리해줘.
4. place_name은 CGV, 공항, 지하철, 백화점처럼 장소 또는 기관명을 정리해줘.
5. place는 사용자가 말한 전체 장소 표현을 정리해줘.
6. 예를 들어 "부산 전철"이라면 region은 "부산", place_name은 "전철", place는 "부산 전철"로 써줘.
7. lost_date는 날짜가 없으면 "알 수 없음"으로 써줘.
8. 날짜에 연도가 포함되어 있으면 lost_date에 연도까지 포함해줘. 예: "26년 5월 말", "2025년 8월 말"
9. search_keywords에는 물품 중심 검색어를 넣고, 장소 표현은 가능하면 제외해줘.
10. place_keywords에는 region, place_name, region+place_name 조합을 넣어줘.
11. api_keyword는 너무 길지 않게, API 검색에 잘 맞는 짧은 물품 단어로 정해줘.
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt
    )

    raw_text = response.text
    cleaned_text = clean_json_text(raw_text)

    return json.loads(cleaned_text)


# ------------------------------------------------------------
# 5. 포털기관 습득물 API 검색 함수
# ------------------------------------------------------------

def parse_lost_item_xml(xml_text):
    """
    포털기관 습득물 API XML 응답을 DataFrame으로 변환하는 함수
    오류가 발생하면 빈 DataFrame을 반환한다.
    """
    try:
        data = xmltodict.parse(xml_text)

        response_data = data.get("response", {})
        body = response_data.get("body", {})
        items = body.get("items", {})

        if not items:
            return pd.DataFrame()

        item = items.get("item", [])

        if item is None:
            return pd.DataFrame()

        if isinstance(item, dict):
            item = [item]

        return pd.DataFrame(item)

    except:
        return pd.DataFrame()


def make_product_keyword_list(lost_info):
    """
    Gemini 분석 결과에서 API 검색에 사용할 물품 검색어 목록을 만드는 함수
    """

    keywords = []

    api_keyword = safe_text(lost_info.get("api_keyword", ""))
    item_name = safe_text(lost_info.get("item_name", ""))

    keywords.append(api_keyword)
    keywords.append(item_name)

    for kw in lost_info.get("search_keywords", []):
        kw = safe_text(kw)

        if "분실" in kw:
            continue
        if len(kw) > 15:
            continue

        keywords.append(kw)

    target_text = item_name + " " + api_keyword

    if "지갑" in target_text:
        keywords.append("지갑")
    if "카드" in target_text:
        keywords.append("카드지갑")
        keywords.append("카드")
    if "이어폰" in target_text or "에어팟" in target_text:
        keywords.append("이어폰")
    if "가방" in target_text:
        keywords.append("가방")
    if "우산" in target_text:
        keywords.append("우산")
    if "휴대폰" in target_text or "핸드폰" in target_text:
        keywords.append("휴대폰")

    return unique_list(keywords)


def make_place_keyword_list(lost_info):
    """
    Gemini 분석 결과에서 API 검색에 사용할 장소 검색어 목록을 만드는 함수
    """

    region, place_name, place = get_location_parts(lost_info)

    keywords = []

    keywords.extend([place, region, place_name])

    if region and place_name:
        keywords.append(f"{region} {place_name}")
        keywords.append(f"{place_name} {region}")

    for word in place.split():
        if len(word) >= 2:
            keywords.append(word)

    for kw in lost_info.get("place_keywords", []):
        keywords.append(kw)

    return unique_list(keywords)


def search_lost_items_by_condition(product_keyword="", place_keyword="", num_rows=50):
    """
    물품명과 보관장소 조건으로 포털기관 습득물 API를 호출하는 함수
    DNS 오류, 연결 오류, timeout 등이 발생해도 앱 전체가 죽지 않게 빈 DataFrame을 반환한다.
    """

    if not POL_API:
        return pd.DataFrame()

    params = {
        "serviceKey": POL_API,
        "pageNo": 1,
        "numOfRows": num_rows
    }

    if product_keyword:
        params["PRDT_NM"] = product_keyword

    if place_keyword:
        params["DEP_PLACE"] = place_keyword

    try:
        response = requests.get(
            API_BASE_URL,
            params=params,
            timeout=20
        )

        if response.status_code != 200:
            return pd.DataFrame()

        df = parse_lost_item_xml(response.text)

        if len(df) > 0:
            df["search_product_keyword"] = product_keyword
            df["search_place_keyword"] = place_keyword

        return df

    except requests.exceptions.RequestException:
        return pd.DataFrame()

    except:
        return pd.DataFrame()


def search_lost_items(lost_info):
    """
    여러 검색 조건을 이용하여 API 결과를 모으는 함수
    """

    product_keywords = make_product_keyword_list(lost_info)
    place_keywords = make_place_keyword_list(lost_info)

    result_list = []
    tried_conditions = []
    used_conditions = set()

    # 1단계: 물품명 + 장소명 조합 검색
    for product_kw in product_keywords[:3]:
        for place_kw in place_keywords[:4]:
            condition_key = (product_kw, place_kw)

            if condition_key in used_conditions:
                continue

            used_conditions.add(condition_key)

            df = search_lost_items_by_condition(
                product_keyword=product_kw,
                place_keyword=place_kw,
                num_rows=50
            )

            tried_conditions.append({
                "물품 검색어": product_kw,
                "장소 검색어": place_kw,
                "검색 결과 수": len(df)
            })

            if len(df) > 0:
                result_list.append(df)

            time.sleep(0.3)

    # 2단계: 장소 조건 결과가 없으면 물품명 단독 검색
    if len(result_list) == 0:
        for product_kw in product_keywords[:3]:
            condition_key = (product_kw, "")

            if condition_key in used_conditions:
                continue

            used_conditions.add(condition_key)

            df = search_lost_items_by_condition(
                product_keyword=product_kw,
                place_keyword="",
                num_rows=100
            )

            tried_conditions.append({
                "물품 검색어": product_kw,
                "장소 검색어": "전체",
                "검색 결과 수": len(df)
            })

            if len(df) > 0:
                result_list.append(df)

            time.sleep(0.3)

    if len(result_list) == 0:
        return pd.DataFrame(), tried_conditions

    merged_df = pd.concat(result_list, ignore_index=True)

    if "atcId" in merged_df.columns and "fdSn" in merged_df.columns:
        merged_df = merged_df.drop_duplicates(subset=["atcId", "fdSn"])
    elif "atcId" in merged_df.columns:
        merged_df = merged_df.drop_duplicates(subset=["atcId"])
    else:
        merged_df = merged_df.drop_duplicates()

    return merged_df.reset_index(drop=True), tried_conditions


# ------------------------------------------------------------
# 6. 유사도 점수 계산 함수
# ------------------------------------------------------------

def parse_lost_date_range(lost_date_text, reference_year=None):
    """
    사용자가 말한 날짜 표현을 대략적인 날짜 범위로 변환하는 함수
    예: '5월 말' → 현재 연도 5월 21일 ~ 5월 31일
    """

    if reference_year is None:
        reference_year = datetime.today().year

    text = safe_text(lost_date_text)

    if text == "" or text == "알 수 없음":
        return None

    year = reference_year
    year_match = re.search(r"(\d{2,4})\s*년", text)

    if year_match:
        year_value = int(year_match.group(1))
        if year_value < 100:
            year = 2000 + year_value
        else:
            year = year_value

    month_match = re.search(r"(\d{1,2})\s*월", text)

    if not month_match:
        return None

    month = int(month_match.group(1))

    if month < 1 or month > 12:
        return None

    if "초" in text:
        start_day, end_day = 1, 10
    elif "중" in text:
        start_day, end_day = 11, 20
    elif "말" in text:
        start_day, end_day = 21, 31
    else:
        start_day, end_day = 1, 31

    last_day_by_month = {
        1: 31, 2: 28, 3: 31, 4: 30, 5: 31, 6: 30,
        7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31
    }

    end_day = min(end_day, last_day_by_month.get(month, 31))

    start_date = datetime(year, month, start_day)
    end_date = datetime(year, month, end_day)

    return start_date, end_date


def extract_explicit_year(lost_date_text):
    """
    사용자가 날짜 표현에 연도를 명시한 경우 연도만 추출하는 함수
    예: '24년 5월 말' -> 2024
        '2024년 5월 말' -> 2024
        '5월 말' -> None
    """

    text = safe_text(lost_date_text)

    year_match = re.search(r"(\d{2,4})\s*년", text)

    if not year_match:
        return None

    year_value = int(year_match.group(1))

    if year_value < 100:
        return 2000 + year_value

    return year_value


def calculate_color_score(color, candidate_text):
    """
    색상 일치 여부를 점수화하는 함수
    """

    color = safe_text(color)
    candidate_text = safe_text(candidate_text)

    if not color or color == "알 수 없음":
        return 0, []

    reasons = []
    color_core = color.replace("색", "")

    if color in candidate_text or color_core in candidate_text:
        reasons.append("색상 일치")
        return 20, reasons

    color_groups = {
        "베이지": ["베이지", "아이보리", "크림", "피치", "오렌지", "연갈", "브라운", "갈색"],
        "검정": ["검정", "블랙", "흑색"],
        "하양": ["하양", "화이트", "흰색", "백색", "아이보리"],
        "파랑": ["파랑", "블루", "남색", "네이비"],
        "빨강": ["빨강", "레드", "분홍", "핑크"],
        "초록": ["초록", "그린", "녹색"],
        "노랑": ["노랑", "옐로우", "황색"]
    }

    for base_color, similar_colors in color_groups.items():
        if base_color in color or color_core in similar_colors:
            if any(c in candidate_text for c in similar_colors):
                reasons.append("색상 유사")
                return 12, reasons

    return 0, reasons


def calculate_candidate_score(row, lost_info):
    """
    후보 1개에 대해 유사도 점수와 매칭 이유를 계산하는 함수
    """

    score = 0
    penalty = 0
    reasons = []

    item_name = safe_text(lost_info.get("item_name", ""))
    color = safe_text(lost_info.get("color", ""))
    lost_date = safe_text(lost_info.get("lost_date", ""))
    api_keyword = safe_text(lost_info.get("api_keyword", ""))

    region, place_name, place = get_location_parts(lost_info)

    fdPrdtNm = safe_text(row.get("fdPrdtNm", ""))
    fdSbjt = safe_text(row.get("fdSbjt", ""))
    clrNm = safe_text(row.get("clrNm", ""))
    depPlace = safe_text(row.get("depPlace", ""))
    fdYmd = safe_text(row.get("fdYmd", ""))
    prdtClNm = safe_text(row.get("prdtClNm", ""))

    candidate_text = " ".join([fdPrdtNm, fdSbjt, clrNm, depPlace, prdtClNm])

    # 1. 물품명 점수
    if item_name and item_name != "알 수 없음" and item_name in candidate_text:
        score += 25
        reasons.append("물품명 일치")
    elif api_keyword and api_keyword in candidate_text:
        score += 20
        reasons.append("검색 물품명 일치")
    elif "지갑" in item_name and "지갑" in candidate_text:
        score += 15
        reasons.append("물품 종류 유사")
    elif "가방" in item_name and "가방" in candidate_text:
        score += 15
        reasons.append("물품 종류 유사")
    elif ("이어폰" in item_name or "에어팟" in item_name) and "이어폰" in candidate_text:
        score += 15
        reasons.append("물품 종류 유사")

    # 2. 색상 점수
    color_score, color_reasons = calculate_color_score(color, candidate_text)
    score += color_score
    reasons.extend(color_reasons)

    # 3. 장소 점수
    location_score = 0
    candidate_regions = find_regions_in_text(depPlace + " " + fdSbjt)

    if region:
        if region in depPlace or region in fdSbjt or region in candidate_text:
            location_score += 22
            reasons.append("지역 일치")
        else:
            other_regions = [r for r in candidate_regions if normalize_place_word(r) != region]
            if other_regions:
                penalty += 35
                reasons.append(f"지역 불일치({other_regions[0]})")
            elif place_name and place_name in candidate_text:
                location_score += 5
                reasons.append("장소명만 부분 일치")

    if place_name and place_name != "알 수 없음":
        if place_name in depPlace or place_name in fdSbjt or place_name in candidate_text:
            if region and location_score >= 22:
                location_score += 13
                reasons.append("장소명 일치")
            elif not region:
                location_score += 25
                reasons.append("장소명 일치")
            elif location_score < 5:
                location_score += 5
                reasons.append("장소명만 부분 일치")

    if place and place != "알 수 없음" and place in candidate_text:
        location_score = max(location_score, 30)
        reasons.append("전체 장소 표현 일치")

    location_score = min(location_score, 35)
    score += location_score

    # 4. 날짜 점수
    try:
        candidate_date = pd.to_datetime(fdYmd)

        date_range = parse_lost_date_range(lost_date, reference_year=datetime.today().year)

        if date_range is not None:
            start_date, end_date = date_range

            if start_date <= candidate_date <= end_date:
                score += 20
                reasons.append("날짜 범위 일치")
            else:
                if candidate_date < start_date:
                    diff_days = (start_date - candidate_date).days
                else:
                    diff_days = (candidate_date - end_date).days

                if diff_days <= 7:
                    score += 10
                    reasons.append("날짜가 가까움")
    except:
        pass

    score -= penalty

    score = max(0, min(100, score))

    if not reasons:
        reasons.append("기본 검색 결과")

    return score, ", ".join(reasons)


def score_candidates(df, lost_info):
    """
    전체 후보 DataFrame에 유사도 점수를 부여하는 함수

    사용자가 연도를 명시한 경우에는 해당 연도의 후보만 남긴다.
    """

    if len(df) == 0:
        return df

    scored_df = df.copy()

    # 사용자가 명시한 연도 확인
    lost_date = safe_text(lost_info.get("lost_date", ""))
    requested_year = extract_explicit_year(lost_date)

    # 연도가 명시된 경우 해당 연도의 후보만 필터링
    if requested_year is not None and "fdYmd" in scored_df.columns:
        candidate_dates = pd.to_datetime(
            scored_df["fdYmd"],
            errors="coerce"
        )

        scored_df = scored_df[
            candidate_dates.dt.year == requested_year
        ].copy()

        # 해당 연도의 후보가 없으면 빈 DataFrame 반환
        if len(scored_df) == 0:
            return scored_df.reset_index(drop=True)

    # 각 후보에 대해 점수와 이유 계산
    scores = scored_df.apply(
        lambda row: calculate_candidate_score(row, lost_info),
        axis=1
    )

    scored_df["match_score"] = scores.apply(lambda x: x[0])
    scored_df["match_reason"] = scores.apply(lambda x: x[1])

    scored_df = scored_df.sort_values(
        by="match_score",
        ascending=False
    ).reset_index(drop=True)

    return scored_df


# ------------------------------------------------------------
# 7. Streamlit 화면 구성
# ------------------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 20px;
        font-weight: 600;
        color: #374151;
        margin-bottom: 0.5rem;
    }
    .description {
        font-size: 15px;
        color: #4b5563;
        line-height: 1.6;
    }
    .section-title {
        font-size: 26px;
        font-weight: 800;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
    }
    .notice-box {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        background-color: #f0f9ff;
        border: 1px solid #bae6fd;
        color: #075985;
        font-size: 14px;
        line-height: 1.6;
    }
    .warning-box {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        background-color: #fff7ed;
        border: 1px solid #fed7aa;
        color: #9a3412;
        font-size: 14px;
        line-height: 1.6;
    }
    .score-high {
        color: #15803d;
        font-weight: 800;
    }
    .score-mid {
        color: #b45309;
        font-weight: 800;
    }
    .score-low {
        color: #b91c1c;
        font-weight: 800;
    }
    </style>
    """,
    unsafe_allow_html=True
)


def ui_text(value, default="정보 없음"):
    """
    화면 출력용 텍스트 정리 함수
    """
    text = safe_text(value)
    if text == "":
        return default
    return text


def score_class(score):
    """
    점수에 따라 색상 클래스를 정하는 함수
    """
    try:
        score = int(score)
    except:
        score = 0

    if score >= 80:
        return "score-high"
    elif score >= 60:
        return "score-mid"
    else:
        return "score-low"


def make_condition_dataframe(conditions):
    """
    검색 조건 목록을 표로 보여주기 위한 함수
    """
    if conditions is None or len(conditions) == 0:
        return pd.DataFrame()

    if isinstance(conditions[0], dict):
        return pd.DataFrame(conditions)

    return pd.DataFrame({"검색 조건": [str(c) for c in conditions]})


def render_candidate_card(row, rank):
    """
    후보 1개를 카드 형태로 출력하는 함수
    """

    score = int(row.get("match_score", 0))
    score_css = score_class(score)

    product_name = ui_text(row.get("fdPrdtNm", ""))
    color_name = ui_text(row.get("clrNm", ""))
    found_date = ui_text(row.get("fdYmd", ""))
    place_name = ui_text(row.get("depPlace", ""))
    category = ui_text(row.get("prdtClNm", ""))
    subject = ui_text(row.get("fdSbjt", ""))
    reason = ui_text(row.get("match_reason", ""))
    img_url = ui_text(row.get("fdFilePathImg", ""), default="")

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div style="font-size:22px; font-weight:800;">후보 {rank}</div>
                <div class="{score_css}" style="font-size:22px;">{score}점</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        st.progress(min(score / 100, 1.0))

        st.caption(f"매칭 이유: {reason}")

        img_col, info_col = st.columns([0.8, 1.7])

        with img_col:
            if img_url.startswith("http"):
                try:
                    # 카드 폭에 맞춰 이미지가 자동으로 줄어들도록 설정
                    st.image(img_url, caption="습득물 이미지", use_container_width=True)
                except:
                    st.info("이미지를 불러올 수 없습니다.")
            else:
                st.info("이미지 정보 없음")

        with info_col:
            st.markdown(f"**물품명:** {product_name}")
            st.markdown(f"**색상:** {color_name}")
            st.markdown(f"**습득일자:** {found_date}")
            st.markdown(f"**보관장소:** {place_name}")
            st.markdown(f"**분류:** {category}")
            st.markdown(f"**게시 제목:** {subject}")

            if img_url.startswith("http"):
                st.markdown(f"[이미지 또는 상세 정보 확인]({img_url})")


# ------------------------------------------------------------
# 7-1. 사이드바 구성
# ------------------------------------------------------------

example_inputs = [
    "5월 말 부산 전철에서 베이지색 지갑을 잃어버렸어.",
    "5월 말에 부산대 근처에서 흰색 학생증 하나카드를 잃어버렸어.",
    "서울역 근처에서 검정색 지갑을 잃어버렸어요.",
    "지하철에서 파란색 우산을 두고 내렸습니다.",
    "공항에서 검정색 무선 이어폰을 잃어버렸습니다."
]

if "lostfinder_input" not in st.session_state:
    st.session_state.lostfinder_input = example_inputs[0]

with st.sidebar:
    st.markdown("## 🔎 LostFinder")
    st.caption("AI 기반 포털기관 습득물 매칭 서비스")

    st.divider()

    st.markdown("### 사용 방법")
    st.markdown(
        """
        1. 분실물 설명을 자연어로 입력합니다.
        2. AI가 물품명, 색상, 장소, 날짜를 추출합니다.
        3. 공공데이터 API에서 후보를 검색합니다.
        4. 유사도 점수가 높은 후보를 확인합니다.
        """
    )

    st.divider()

    selected_example = st.selectbox(
        "예시 문장 선택",
        example_inputs,
        index=0
    )

    if st.button("예시 문장 적용", use_container_width=True):
        st.session_state.lostfinder_input = selected_example

    top_n = st.slider(
        "표시할 후보 개수",
        min_value=3,
        max_value=10,
        value=5,
        step=1
    )

    show_debug = st.checkbox(
        "AI 분석 결과와 검색 조건 자세히 보기",
        value=True
    )

    st.divider()

    st.markdown("### 데이터 기준")
    st.caption(
        "경찰청_포털기관 습득물정보 조회 서비스를 사용합니다. "
        "API에 등록된 포털기관 보관 습득물만 검색됩니다."
    )


# ------------------------------------------------------------
# 7-2. 메인 화면 구성
# ------------------------------------------------------------

st.markdown('<div class="main-title">🔎 LostFinder</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">AI 기반 포털기관 습득물 매칭 서비스</div>', unsafe_allow_html=True)
st.markdown(
    """
    <div class="description">
    분실물 설명을 자연어로 입력하면, Gemini AI가 검색 조건을 추출하고
    경찰청 포털기관 습득물 데이터에서 유사한 후보를 찾아줍니다.
    </div>
    """,
    unsafe_allow_html=True
)

st.divider()

st.markdown(
    """
    <div class="notice-box">
    예시처럼 입력해보세요: <b>“5월 말 부산 전철에서 베이지색 지갑을 잃어버렸어”</b><br>
    장소와 색상, 시기를 함께 입력하면 더 정확한 후보를 찾는 데 도움이 됩니다.
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

input_col, button_col = st.columns([5.5, 1])

with input_col:
    user_input = st.text_area(
        "분실물 설명을 입력하세요.",
        key="lostfinder_input",
        height=120,
        placeholder="예: 5월 말 부산 전철에서 베이지색 지갑을 잃어버렸어"
    )

with button_col:
    st.write("")
    st.write("")
    search_button = st.button(
        "🔎 후보 찾기",
        type="primary",
        use_container_width=True
    )


# ------------------------------------------------------------
# 7-3. 검색 실행 및 결과 출력
# ------------------------------------------------------------

if search_button:
    if not user_input.strip():
        st.warning("분실물 설명을 입력해주세요.")

    elif not GEMINI_API_KEY or not POL_API:
        st.error("API 키를 불러오지 못했습니다. Colab Secrets 또는 환경변수 설정을 확인해주세요.")

    else:
        try:
            with st.spinner("AI가 분실물 설명을 분석하는 중입니다..."):
                lost_info = extract_lost_item_info(user_input)

            with st.spinner("포털기관 습득물 데이터를 검색하는 중입니다.  \n" "약 1~2분이 소요될 수 있습니다. 잠시만 기다려주세요...", show_time=True):
                api_df, tried_conditions = search_lost_items(lost_info)

            if len(api_df) == 0:
                st.warning("검색 결과가 없습니다. 물품명을 더 일반적으로 입력하거나 장소명을 줄여서 다시 시도해보세요.")

            else:
                with st.spinner("후보별 유사도 점수를 계산하는 중입니다..."):
                    scored_df = score_candidates(api_df, lost_info)

                if len(scored_df) == 0:
                    st.warning(
                        "유사도 점수를 계산할 후보가 없습니다."
                        "연도를 제외하거나 검색 조건을 더 간단하게 입력해보세요."
                    )

                else:
                    top_score = int(scored_df["match_score"].max())
                    total_count = len(scored_df)
                    condition_count = len(tried_conditions) if tried_conditions else 0

                    st.success("분실물 후보 검색이 완료되었습니다.")

                    metric_cols = st.columns(4)

                    metric_cols[0].metric("검색 후보 수", f"{total_count}개")
                    metric_cols[1].metric("최고 유사도", f"{top_score}점")
                    metric_cols[2].metric("검색 조건 수", f"{condition_count}개")
                    metric_cols[3].metric("출력 후보 수", f"{min(top_n, total_count)}개")

                    tab_recommend, tab_ai, tab_data = st.tabs(
                        ["🏆 추천 후보", "🧠 AI 분석 / 검색 조건", "📊 전체 검색 결과"]
                    )

                    with tab_recommend:
                        st.markdown('<div class="section-title">Top 후보</div>', unsafe_allow_html=True)

                        top_df = scored_df.head(top_n)

                        st.markdown("### 가장 유사한 후보")
                        render_candidate_card(top_df.iloc[0], 1)

                        if len(top_df) > 1:
                            st.markdown("### 추가 후보")

                            other_df = top_df.iloc[1:]

                            for start_idx in range(0, len(other_df), 2):
                                cols = st.columns(2)

                                for col_idx in range(2):
                                    row_idx = start_idx + col_idx

                                    if row_idx < len(other_df):
                                        with cols[col_idx]:
                                            render_candidate_card(
                                                other_df.iloc[row_idx],
                                                row_idx + 2
                                            )

                        st.markdown("### 문의 전 확인 체크리스트")

                        check_cols = st.columns(2)

                        with check_cols[0]:
                            st.markdown(
                                """
                                - 물품명과 색상이 본인 물건과 유사한지 확인하기
                                - 습득일자가 실제 분실 시기와 가까운지 확인하기
                                - 보관장소가 방문했던 장소와 관련 있는지 확인하기
                                """
                            )

                        with check_cols[1]:
                            st.markdown(
                                """
                                - 문의 시 물품 특징, 분실 시기, 분실 장소 설명하기
                                - 신분 확인 또는 소유 증명에 필요한 정보 준비하기
                                - 사진만 보고 확정하지 말고 기관에 직접 확인하기
                                """
                            )

                    with tab_ai:
                        st.markdown('<div class="section-title">AI 분석 결과</div>', unsafe_allow_html=True)
                        st.json(lost_info)

                        st.markdown('<div class="section-title">검색 조건</div>', unsafe_allow_html=True)

                        condition_df = make_condition_dataframe(tried_conditions)

                        if len(condition_df) > 0:
                            st.dataframe(condition_df, use_container_width=True, hide_index=True)
                        else:
                            st.info("검색 조건 기록이 없습니다.")

                        st.markdown(
                            """
                            <div class="warning-box">
                            검색 결과는 사용자의 입력 문장과 API 데이터의 텍스트 정보를 기준으로 정렬됩니다.
                            실제 본인 물건 여부는 보관기관에 문의하여 최종 확인해야 합니다.
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    with tab_data:
                        st.markdown('<div class="section-title">전체 검색 결과</div>', unsafe_allow_html=True)

                        show_cols = [
                            "match_score",
                            "match_reason",
                            "fdPrdtNm",
                            "clrNm",
                            "fdYmd",
                            "depPlace",
                            "prdtClNm",
                            "fdSbjt",
                            "fdFilePathImg"
                        ]

                        available_cols = [col for col in show_cols if col in scored_df.columns]

                        st.dataframe(
                            scored_df[available_cols],
                            use_container_width=True,
                            hide_index=True
                        )

        except Exception as e:
            st.error("처리 중 오류가 발생했습니다. 잠시 후 다시 시도하거나 Colab 런타임을 다시 실행해주세요.")
            st.caption(f"오류 종류: {type(e).__name__}")
