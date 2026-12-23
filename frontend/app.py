# app.py
# 영화 리뷰 감성 분석 서비스 - 프론트엔드 (Streamlit)
# 실행: frontend 폴더에서  python -m streamlit run app.py
# 주의: 백엔드(FastAPI) 서버가 먼저 켜져 있어야 함
# 모든 데이터는 백엔드에서 관리함 (Streamlit 안에는 따로 저장하지 않음)

import os
import time
from datetime import date, datetime
import pandas as pd        # 리뷰 목록을 표로 보여줄 때 사용
import requests            # 백엔드에 요청을 보내는 라이브러리
import streamlit as st

# 1. 기본 설정
# 백엔드 서버 주소
# - 내 컴퓨터에서 개발할 때: http://127.0.0.1:8000 (기본값)
# - 배포할 때: API_URL 환경변수에 배포된 백엔드 주소를 넣으면 그 주소를 사용
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 60   # 백엔드가 이 시간(초) 안에 대답 안 하면 포기 (무료 서버는 잠들었다 깨어나는 데 시간이 걸려서 넉넉하게)

st.set_page_config(page_title="영화 리뷰 서비스", layout="wide")


# 2. 백엔드와 통신하는 함수들
def api_get(path, params=None):
    """GET 요청을 보내고 결과(JSON)를 돌려준다. 실패하면 None."""
    try:
        response = requests.get(f"{API_URL}{path}", params=params, timeout=TIMEOUT)
        response.raise_for_status()   # 200번대가 아니면 오류로 처리
        return response.json()        # JSON 글자 -> 파이썬 리스트/딕셔너리
    except requests.exceptions.RequestException:
        return None


def api_post(path, data):
    """POST 요청을 보낸다. 돌려주는 값: (성공 여부, 결과 또는 오류 메시지)"""
    try:
        response = requests.post(f"{API_URL}{path}", json=data, timeout=TIMEOUT)
        if response.status_code in (200, 201):
            return True, response.json()
        return False, f"요청 실패 (상태 코드 {response.status_code}): {response.text}"
    except requests.exceptions.RequestException as error:
        return False, f"백엔드 서버에 연결할 수 없음: {error}"


def api_delete(path):
    """DELETE 요청을 보낸다. 성공하면 True."""
    try:
        response = requests.delete(f"{API_URL}{path}", timeout=TIMEOUT)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


def wait_for_server(max_wait=120, interval=5):
    """
    백엔드 서버가 대답할 때까지 기다린다. 대답하면 서버 상태(JSON), 끝내 대답이 없으면 None.
    무료 서버(Render)는 잠들어 있다가 깨어나는 동안 502/503 오류를 바로 돌려주기 때문에,
    한 번 실패했다고 바로 포기하지 않고 interval초마다 다시 물어봄 (최대 max_wait초)
    """
    start = time.time()
    while time.time() - start < max_wait:
        status = api_get("/")
        if status is not None:
            return status
        time.sleep(interval)   # 잠깐 쉬었다가 다시 시도
    return None


def format_datetime(text):
    """'2026-12-22T10:05:31.123' 같은 글자를 '2026-12-22 10:05'로 바꾼다."""
    try:
        return datetime.fromisoformat(text).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return text


def format_sentiment(label, score):
    """감성 결과를 '긍정 (97.1%)' 형태의 글자로 바꾼다. 분석 결과가 없으면 '-'"""
    if label is None or score is None:
        return "-"
    # score는 긍정 확률이라서, 부정일 때는 (1 - score)가 부정 확률
    confidence = score if label == "긍정" else 1 - score
    return f"{label} ({confidence * 100:.1f}%)"


# 3. 화면 제목 + 서버 상태 확인
st.title("영화 리뷰 서비스")
st.caption("영화 정보와 사용자 리뷰를 모으고, 리뷰의 감성(긍정/부정)을 AI가 자동으로 분석합니다.")

# 무료 서버는 한동안 요청이 없으면 잠들어서, 첫 접속 때 깨어나는 데 최대 1분 정도 걸릴 수 있음
with st.spinner("백엔드 서버에 연결하는 중... (처음 접속하면 최대 1~2분 정도 걸릴 수 있음)"):
    server_status = wait_for_server()
if server_status is None:
    st.error(f"백엔드 서버({API_URL})에 연결할 수 없습니다. FastAPI 서버가 켜져 있는지 확인해 주세요.")
    st.stop()   # 서버가 없으면 아래 화면은 그리지 않음

if not server_status.get("sentiment_model_ready"):
    st.warning("감성 분석 모델이 준비되지 않아 리뷰의 감성 결과가 비어 있게 저장됩니다. (backend 폴더에서 convert_model.py 실행 필요)")


# 4. 사이드바: 영화 추가
# 사이드바를 영화 목록보다 먼저 실행해야, 영화를 등록한 바로 그 실행에서 목록에 새 영화가 보임
with st.sidebar:
    st.header("영화 추가")

    # st.form: 입력칸을 다 채우고 버튼을 눌렀을 때 한 번에 처리
    # clear_on_submit=True: 등록 후 입력칸을 비워줌
    with st.form("movie_form", clear_on_submit=True):
        title = st.text_input("제목 (필수)")
        release_date = st.date_input("개봉일", value=date.today(), min_value=date(1900, 1, 1))
        director = st.text_input("감독")
        genre = st.text_input("장르")
        poster_url = st.text_input("포스터 이미지 URL", help="나무위키 포스터 이미지에서 마우스 오른쪽 클릭 -> 이미지 주소 복사")
        movie_submitted = st.form_submit_button("등록하기")

    if movie_submitted:
        if not title.strip():
            st.warning("제목을 입력해 주세요.")
        else:
            movie_data = {
                "title": title.strip(),
                "release_date": release_date.isoformat(),   # date -> "2019-05-30" 글자
                "director": director.strip() or None,       # 빈칸이면 None
                "genre": genre.strip() or None,
                "poster_url": poster_url.strip() or None,
            }
            ok, result = api_post("/movies", movie_data)
            if ok:
                st.success(f"'{result['title']}' 등록 완료 (영화 ID {result['id']})")
            else:
                st.error(result)


# 5. 영화 목록 불러오기 (모든 탭에서 같이 사용)
movies = api_get("/movies") or []
movie_titles = {movie["id"]: movie["title"] for movie in movies}   # {영화 ID: 제목}

tab_movies, tab_review, tab_recent = st.tabs(["영화 목록", "리뷰 등록", "최근 리뷰"])


# 6. 탭 1: 영화 목록 (포스터, 제목, 평균 평점)
with tab_movies:
    if len(movies) == 0:
        st.info("등록된 영화가 없습니다. 왼쪽 사이드바에서 영화를 추가해 보세요.")
    else:
        st.write(f"총 {len(movies)}편")

        COLUMNS_PER_ROW = 4   # 한 줄에 카드 4개
        for start in range(0, len(movies), COLUMNS_PER_ROW):
            row_movies = movies[start:start + COLUMNS_PER_ROW]
            cols = st.columns(COLUMNS_PER_ROW)

            for col, movie in zip(cols, row_movies):
                with col, st.container(border=True):
                    # 포스터 (주소가 있을 때만)
                    if movie["poster_url"]:
                        st.image(movie["poster_url"], width="stretch")
                    else:
                        st.caption("포스터 없음")

                    st.subheader(movie["title"])

                    # 평균 평점: 리뷰 감성 점수(긍정 확률) 평균 x 5
                    rating = api_get(f"/movies/{movie['id']}/rating")
                    if rating and rating["rating"] is not None:
                        st.metric("평균 평점", f"{rating['rating']} / 5", help=f"리뷰 {rating['review_count']}개의 긍정 확률 평균")
                        st.caption(f"리뷰 {rating['review_count']}개 기준")
                    else:
                        st.metric("평균 평점", "-")
                        st.caption("아직 리뷰가 없음")

                    st.caption(f"영화 ID: {movie['id']}")
                    st.write(f"개봉일: {movie['release_date'] or '-'}")
                    st.write(f"감독: {movie['director'] or '-'}")
                    st.write(f"장르: {movie['genre'] or '-'}")

                    # 삭제 버튼 (버튼마다 다른 이름표 key가 필요함)
                    if st.button("영화 삭제", key=f"delete_movie_{movie['id']}"):
                        if api_delete(f"/movies/{movie['id']}"):
                            st.rerun()   # 목록 새로고침
                        else:
                            st.error("삭제 실패")


# 7. 탭 2: 리뷰 등록 (등록하면 감성 분석이 자동 실행됨)
with tab_review:
    if len(movies) == 0:
        st.info("먼저 영화를 등록해 주세요.")
    else:
        # 저장된 영화 중에서 선택 (화면에는 "제목 (ID 3)" 형태로 보여줌)
        selected_id = st.selectbox(
            "리뷰를 남길 영화",
            options=list(movie_titles.keys()),
            format_func=lambda movie_id: f"{movie_titles[movie_id]} (ID {movie_id})",
        )

        with st.form("review_form", clear_on_submit=True):
            author = st.text_input("작성자 이름")
            content = st.text_area("리뷰 내용", height=120)
            review_submitted = st.form_submit_button("리뷰 등록")

        if review_submitted:
            if not author.strip() or not content.strip():
                st.warning("작성자 이름과 리뷰 내용을 모두 입력해 주세요.")
            else:
                ok, result = api_post(
                    f"/movies/{selected_id}/reviews",
                    {"author": author.strip(), "content": content.strip()},
                )
                if ok:
                    sentiment_text = format_sentiment(result["sentiment_label"], result["sentiment_score"])
                    st.success(f"리뷰 등록 완료 / 감성 분석 결과: {sentiment_text}")
                else:
                    st.error(result)

        # 선택한 영화의 리뷰 목록 (특정 영화 리뷰 조회)
        st.subheader(f"'{movie_titles[selected_id]}' 리뷰 목록")
        movie_reviews = api_get(f"/movies/{selected_id}/reviews") or []
        if len(movie_reviews) == 0:
            st.caption("아직 리뷰가 없습니다.")
        for review in movie_reviews:
            with st.container(border=True):
                left, right = st.columns([5, 1])
                with left:
                    st.write(f"**{review['author']}** | {format_datetime(review['created_at'])} | {format_sentiment(review['sentiment_label'], review['sentiment_score'])}")
                    st.write(review["content"])
                with right:
                    if st.button("삭제", key=f"delete_review_{review['id']}"):
                        if api_delete(f"/reviews/{review['id']}"):
                            st.rerun()
                        else:
                            st.error("삭제 실패")


# 8. 탭 3: 최근 리뷰 10개 (영화 ID, 등록일, 리뷰 내용, 감성 분석 결과)
with tab_recent:
    st.subheader("최근 리뷰 10개")
    recent_reviews = api_get("/reviews", params={"limit": 10}) or []

    if len(recent_reviews) == 0:
        st.info("등록된 리뷰가 없습니다.")
    else:
        table = pd.DataFrame([
            {
                "영화 ID": review["movie_id"],
                "영화 제목": movie_titles.get(review["movie_id"], "-"),
                "등록일": format_datetime(review["created_at"]),
                "작성자": review["author"],
                "리뷰 내용": review["content"],
                "감성 분석 결과": review["sentiment_label"] or "-",
                "긍정 확률": f"{review['sentiment_score'] * 100:.1f}%" if review["sentiment_score"] is not None else "-",
            }
            for review in recent_reviews
        ])
        st.dataframe(table, hide_index=True, width="stretch")
