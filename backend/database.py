# database.py
# 데이터베이스(SQLite) 연결 설정

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# 1. DB 파일 위치 정하기
# 이 파일(database.py)이 있는 폴더(backend)의 절대 경로
# 터미널을 어느 폴더에서 실행하든 항상 backend 폴더 안에 DB 파일이 생기도록 하기 위함
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# SQLite DB 주소: "sqlite:///파일경로" 형식
DATABASE_URL = "sqlite:///" + os.path.join(BASE_DIR, "movies.db")

# 2. 엔진 만들기 (DB와 실제로 연결해 주는 통로)
# check_same_thread=False:
#   SQLite는 기본적으로 "처음 연결한 작업 줄(스레드)에서만 사용 가능"하다는 규칙이 있음
#   FastAPI는 요청을 여러 스레드에서 처리할 수 있어서 이 규칙을 꺼줌
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})

# 3. 세션 만들기 도구
# 세션: DB에 데이터를 넣고, 찾고, 지우는 "작업 창구"
# autocommit=False: 저장(commit)을 직접 명령해야 실제로 저장됨 (실수 방지)
# autoflush=False: 저장 전에 자동으로 DB에 보내지 않음
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

# 4. 테이블 설계도의 부모 클래스
# models.py에서 만들 Movie, Review 클래스가 이걸 상속받으면 "DB 테이블"로 인식됨
Base = declarative_base()

# 5. 요청마다 세션을 열고 닫아 주는 함수 (3단계 API에서 사용)
def get_db():
    """API 요청이 들어오면 세션을 하나 열어 주고, 요청이 끝나면 닫는다."""
    db = SessionLocal()
    try:
        yield db      # 세션을 API 함수에 빌려줌
    finally:
        db.close()    # 오류가 나도 반드시 세션을 닫음