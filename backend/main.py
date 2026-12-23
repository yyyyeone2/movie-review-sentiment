# main.py
# FastAPI 백엔드 서버 (영화 관리 API)
# 실행: backend 폴더에서  uvicorn main:app --reload

from typing import List
from fastapi import FastAPI, Depends, HTTPException, Query, status
from sqlalchemy import func
from sqlalchemy.orm import Session

from database import engine, Base, get_db
import models
import schemas
import sentiment

# 1. 서버 시작 시 DB 테이블 만들기 (이미 있으면 건너뜀)
Base.metadata.create_all(bind=engine)

# 서버 시작 시 감성 분석 모델을 미리 불러옴 (첫 리뷰 등록이 느려지지 않게)
# 모델 파일이 아직 없으면 경고만 출력하고 서버는 정상 실행됨
sentiment.load_model()

# 2. FastAPI 앱 만들기
# title, description은 /docs 화면 맨 위에 표시됨 (보고서 캡처용)
app = FastAPI(
    title="영화 리뷰 감성 분석 API",
    description="영화 정보와 사용자 리뷰를 관리하고, 리뷰의 감성(긍정/부정)을 분석하는 백엔드 API",
    version="1.0.0",
)

# 3. 서버 상태 확인용 주소
@app.get("/", tags=["기본"], summary="서버 상태 확인")
def root():
    """서버가 잘 켜져 있는지, 감성 분석 모델이 준비됐는지 확인한다."""
    return {
        "message": "영화 리뷰 API 서버가 실행 중입니다.",
        "sentiment_model_ready": sentiment.is_ready(),
    }

# 4. 영화 등록 (POST /movies)
@app.post(
    "/movies",
    response_model=schemas.MovieOut,
    status_code=status.HTTP_201_CREATED,
    tags=["영화"],
    summary="영화 등록",
)
def create_movie(movie: schemas.MovieCreate, db: Session = Depends(get_db)):
    """제목, 개봉일, 감독, 장르, 포스터 URL을 받아 새 영화를 등록한다."""
    # (1) 받은 데이터(movie)를 DB용 Movie 객체로 바꾸기
    #     movie.model_dump(): {"title": "기생충", "director": "봉준호", ...} 형태의 딕셔너리
    #     **딕셔너리: 딕셔너리 내용을 이름=값 형태로 풀어서 넣어줌
    db_movie = models.Movie(**movie.model_dump())
    # (2) 저장
    db.add(db_movie)
    db.commit()
    db.refresh(db_movie)   # 자동으로 붙은 id, 등록 시각 다시 읽기
    return db_movie

# 5. 전체 영화 조회 (GET /movies)
@app.get("/movies", response_model=List[schemas.MovieOut], tags=["영화"], summary="전체 영화 조회")
def read_movies(db: Session = Depends(get_db)):
    """등록된 모든 영화를 최근 등록 순으로 돌려준다."""
    return db.query(models.Movie).order_by(models.Movie.id.desc()).all()


# 6. 특정 영화 조회 (GET /movies/{movie_id})
@app.get("/movies/{movie_id}", response_model=schemas.MovieOut, tags=["영화"], summary="특정 영화 조회")
def read_movie(movie_id: int, db: Session = Depends(get_db)):
    """영화 ID로 영화 한 개를 찾아 돌려준다. 없으면 404 오류."""
    movie = db.get(models.Movie, movie_id)   # 기본 키(id)로 한 줄 찾기
    if movie is None:
        raise HTTPException(status_code=404, detail="해당 영화를 찾을 수 없습니다.")
    return movie


# 7. 특정 영화 삭제 (DELETE /movies/{movie_id})
@app.delete("/movies/{movie_id}", response_model=schemas.Message, tags=["영화"], summary="특정 영화 삭제")
def delete_movie(movie_id: int, db: Session = Depends(get_db)):
    """영화 ID로 영화를 삭제한다. 그 영화의 리뷰도 함께 삭제된다. 없으면 404 오류."""
    movie = db.get(models.Movie, movie_id)
    if movie is None:
        raise HTTPException(status_code=404, detail="해당 영화를 찾을 수 없습니다.")
    db.delete(movie)
    db.commit()
    return {"message": f"영화 {movie_id}번이 삭제되었습니다."}


# 8. 리뷰 등록 + 자동 감성 분석 (POST /movies/{movie_id}/reviews)
@app.post(
    "/movies/{movie_id}/reviews",
    response_model=schemas.ReviewOut,
    status_code=status.HTTP_201_CREATED,
    tags=["리뷰"],
    summary="리뷰 등록 (감성 분석 자동 실행)",
)
def create_review(movie_id: int, review: schemas.ReviewCreate, db: Session = Depends(get_db)):
    """
    영화에 리뷰를 등록한다. 등록과 동시에 감성 분석 모델이 자동으로 실행되어
    감성 결과(긍정/부정)와 긍정 확률이 함께 저장된다. 영화가 없으면 404 오류.
    """
    # (1) 영화가 있는지 확인
    if db.get(models.Movie, movie_id) is None:
        raise HTTPException(status_code=404, detail="해당 영화를 찾을 수 없습니다.")

    # (2) 감성 분석 실행 -> ("긍정", 0.97) 형태
    label, score = sentiment.analyze(review.content)

    # (3) 리뷰 + 분석 결과 저장
    db_review = models.Review(
        movie_id=movie_id,
        author=review.author,
        content=review.content,
        sentiment_label=label,
        sentiment_score=score,
    )
    db.add(db_review)
    db.commit()
    db.refresh(db_review)
    return db_review


# 9. 전체 리뷰 조회 (GET /reviews)
@app.get("/reviews", response_model=List[schemas.ReviewOut], tags=["리뷰"], summary="전체 리뷰 조회 (최근 순)")
def read_reviews(
    limit: int = Query(10, ge=1, le=100, description="가져올 리뷰 개수 (기본 10개)"),
    db: Session = Depends(get_db),
):
    """모든 영화의 리뷰를 최근 등록 순으로 limit개만큼 돌려준다."""
    return (
        db.query(models.Review)
        .order_by(models.Review.id.desc())
        .limit(limit)
        .all()
    )


# 10. 특정 영화의 리뷰 조회 (GET /movies/{movie_id}/reviews)
@app.get(
    "/movies/{movie_id}/reviews",
    response_model=List[schemas.ReviewOut],
    tags=["리뷰"],
    summary="특정 영화 리뷰 조회",
)
def read_movie_reviews(movie_id: int, db: Session = Depends(get_db)):
    """영화 ID로 그 영화의 리뷰를 최근 등록 순으로 모두 돌려준다. 영화가 없으면 404 오류."""
    if db.get(models.Movie, movie_id) is None:
        raise HTTPException(status_code=404, detail="해당 영화를 찾을 수 없습니다.")
    return (
        db.query(models.Review)
        .filter(models.Review.movie_id == movie_id)
        .order_by(models.Review.id.desc())
        .all()
    )


# 11. 리뷰 삭제 (DELETE /reviews/{review_id})
@app.delete("/reviews/{review_id}", response_model=schemas.Message, tags=["리뷰"], summary="리뷰 삭제")
def delete_review(review_id: int, db: Session = Depends(get_db)):
    """리뷰 ID로 리뷰를 삭제한다. 없으면 404 오류."""
    review = db.get(models.Review, review_id)
    if review is None:
        raise HTTPException(status_code=404, detail="해당 리뷰를 찾을 수 없습니다.")
    db.delete(review)
    db.commit()
    return {"message": f"리뷰 {review_id}번이 삭제되었습니다."}


# 12. 영화 평점 조회 (GET /movies/{movie_id}/rating)
@app.get("/movies/{movie_id}/rating", response_model=schemas.RatingOut, tags=["평점"], summary="영화 평점 조회")
def read_movie_rating(movie_id: int, db: Session = Depends(get_db)):
    """
    영화 리뷰들의 감성 점수(긍정 확률) 평균을 평점으로 돌려준다.
    - average_score: 긍정 확률 평균 (0.0~1.0)
    - rating: 5점 만점으로 바꾼 값 (average_score x 5)
    감성 분석이 안 된 리뷰(점수 없음)는 계산에서 뺀다.
    """
    if db.get(models.Movie, movie_id) is None:
        raise HTTPException(status_code=404, detail="해당 영화를 찾을 수 없습니다.")

    # SQL의 AVG(평균), COUNT(개수)를 DB에서 바로 계산
    average, count = (
        db.query(func.avg(models.Review.sentiment_score), func.count(models.Review.sentiment_score))
        .filter(models.Review.movie_id == movie_id)
        .one()
    )

    if count == 0:
        return {"movie_id": movie_id, "review_count": 0, "average_score": None, "rating": None}

    return {
        "movie_id": movie_id,
        "review_count": count,
        "average_score": round(average, 4),
        "rating": round(average * 5, 1),
    }


# 13. 문장 감성 분석만 하기 (POST /sentiment)
@app.post("/sentiment", response_model=schemas.SentimentOut, tags=["감성 분석"], summary="문장 감성 분석 (저장 안 함)")
def analyze_sentiment(request: schemas.SentimentRequest):
    """문장 하나를 감성 분석 모델에 넣어 결과만 돌려준다. DB에는 저장하지 않는다."""
    if not sentiment.is_ready():
        raise HTTPException(status_code=503, detail="감성 분석 모델이 준비되지 않았습니다.")
    label, score = sentiment.analyze(request.text)
    return {"text": request.text, "sentiment_label": label, "sentiment_score": score}
