# schemas.py
# API로 주고받는 데이터의 모양(형식) 정의
# - 요청(Request): 프론트엔드 -> 백엔드로 보내는 데이터
# - 응답(Response): 백엔드 -> 프론트엔드로 돌려주는 데이터

from datetime import date, datetime
from typing import Optional
from pydantic import BaseModel, ConfigDict, Field

# 1. 영화 등록 요청 형식
class MovieCreate(BaseModel):
    """영화를 등록할 때 보내야 하는 데이터"""
    title: str = Field(..., min_length=1, description="영화 제목", examples=["기생충"])
    release_date: Optional[date] = Field(None, description="개봉일 (YYYY-MM-DD)", examples=["2019-05-30"])
    director: Optional[str] = Field(None, description="감독", examples=["봉준호"])
    genre: Optional[str] = Field(None, description="장르", examples=["드라마"])
    poster_url: Optional[str] = Field(None, description="포스터 이미지 URL", examples=["https://example.com/poster.jpg"])

# 2. 영화 응답 형식
class MovieOut(MovieCreate):
    """영화 정보를 돌려줄 때의 데이터 (등록 형식 + id, 등록 시각)"""
    id: int = Field(..., description="영화 ID")
    created_at: datetime = Field(..., description="등록 시각")

    # from_attributes=True:
    #   DB에서 꺼낸 Movie 객체(movie.title처럼 점으로 꺼내는 형태)를
    #   그대로 이 응답 형식으로 바꿀 수 있게 해줌
    model_config = ConfigDict(from_attributes=True)

# 3. 단순 메시지 응답 형식 (삭제 완료 등)
class Message(BaseModel):
    message: str = Field(..., description="처리 결과 메시지")


# 4. 리뷰 등록 요청 형식
class ReviewCreate(BaseModel):
    """리뷰를 등록할 때 보내야 하는 데이터 (영화 ID는 주소에 넣음)"""
    author: str = Field(..., min_length=1, max_length=50, description="작성자 이름", examples=["예원"])
    content: str = Field(..., min_length=1, description="리뷰 내용", examples=["배우들 연기가 정말 좋았어요"])


# 5. 리뷰 응답 형식
class ReviewOut(BaseModel):
    """리뷰 정보를 돌려줄 때의 데이터 (감성 분석 결과 포함)"""
    id: int = Field(..., description="리뷰 ID")
    movie_id: int = Field(..., description="영화 ID")
    author: str = Field(..., description="작성자 이름")
    content: str = Field(..., description="리뷰 내용")
    sentiment_label: Optional[str] = Field(None, description="감성 분석 결과 (긍정/부정)")
    sentiment_score: Optional[float] = Field(None, description="긍정 확률 (0.0~1.0)")
    created_at: datetime = Field(..., description="등록 시각")

    model_config = ConfigDict(from_attributes=True)


# 6. 평점 응답 형식
class RatingOut(BaseModel):
    """영화 평점: 리뷰 감성 점수(긍정 확률)의 평균"""
    movie_id: int = Field(..., description="영화 ID")
    review_count: int = Field(..., description="감성 분석된 리뷰 수")
    average_score: Optional[float] = Field(None, description="긍정 확률 평균 (0.0~1.0), 리뷰가 없으면 null")
    rating: Optional[float] = Field(None, description="5점 만점 평점 (= 평균 x 5), 리뷰가 없으면 null")


# 7. 감성 분석 요청/응답 형식 (리뷰 저장 없이 문장만 분석)
class SentimentRequest(BaseModel):
    text: str = Field(..., min_length=1, description="분석할 문장", examples=["기대 안 했는데 생각보다 괜찮았어요"])


class SentimentOut(BaseModel):
    text: str = Field(..., description="분석한 문장")
    sentiment_label: Optional[str] = Field(None, description="감성 분석 결과 (긍정/부정)")
    sentiment_score: Optional[float] = Field(None, description="긍정 확률 (0.0~1.0)")
