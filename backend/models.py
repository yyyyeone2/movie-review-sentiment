# models.py
# 데이터베이스 테이블 설계도 (영화 테이블, 리뷰 테이블)

from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, Date, DateTime, Float, ForeignKey
from sqlalchemy.orm import relationship
from database import Base

# 1. 영화 테이블 (movies)
class Movie(Base):
    __tablename__ = "movies"   # DB 안에서 쓰일 테이블 이름

    id = Column(Integer, primary_key=True, index=True)    # 영화 번호 (자동으로 1, 2, 3... 증가)
    title = Column(String(200), nullable=False)           # 제목 (필수)
    release_date = Column(Date, nullable=True)            # 개봉일 (예: 2019-05-30)
    director = Column(String(100), nullable=True)         # 감독
    genre = Column(String(100), nullable=True)            # 장르
    poster_url = Column(String(500), nullable=True)       # 포스터 이미지 주소
    created_at = Column(DateTime, default=datetime.now)   # 등록 시각 (자동 입력)

    # 이 영화에 달린 리뷰 목록 (Review 테이블과 연결)
    # cascade="all, delete-orphan": 영화를 삭제하면 그 영화의 리뷰도 같이 삭제
    reviews = relationship("Review", back_populates="movie", cascade="all, delete-orphan")

# 2. 리뷰 테이블 (reviews)
class Review(Base):
    __tablename__ = "reviews"

    id = Column(Integer, primary_key=True, index=True)                  # 리뷰 번호
    movie_id = Column(Integer, ForeignKey("movies.id"), nullable=False) # 어느 영화의 리뷰인지 (movies.id를 가리킴)
    author = Column(String(50), nullable=False)                         # 작성자 이름
    content = Column(Text, nullable=False)                              # 리뷰 내용 (긴 글이라 Text)
    sentiment_label = Column(String(20), nullable=True)                 # 감성 분석 결과 (긍정/부정) - 6단계에서 채움
    sentiment_score = Column(Float, nullable=True)                      # 감성 점수 (0.0~1.0) - 6단계에서 채움
    created_at = Column(DateTime, default=datetime.now)                 # 등록 시각 (자동 입력)

    # 이 리뷰가 달린 영화 (Movie 테이블과 연결)
    movie = relationship("Movie", back_populates="reviews")