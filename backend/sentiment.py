# sentiment.py
# 리뷰 감성 분석 (경량화된 ONNX INT8 모델 사용)
# - 서버에서는 PyTorch 없이 onnxruntime + tokenizers 만으로 실행 (가볍게)
# - 모델 파일은 convert_model.py를 실행하면 sentiment_model 폴더에 생김
# - 모델 파일이나 라이브러리가 없어도 서버가 멈추지 않도록, 그때는 분석 결과를 비워 둠

import os
import numpy as np

# 라이브러리가 아직 설치되지 않았어도 서버 전체가 꺼지지 않게 try로 불러옴
try:
    import onnxruntime as ort
    from tokenizers import Tokenizer
    LIBRARIES_READY = True
except ImportError:
    LIBRARIES_READY = False

# 1. 기본 설정
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "sentiment_model")
MODEL_PATH = os.path.join(MODEL_DIR, "model_int8.onnx")    # 양자화된 모델
TOKENIZER_PATH = os.path.join(MODEL_DIR, "tokenizer.json")  # 토크나이저
MAX_LENGTH = 128                                            # 최대 토큰 수 (convert_model.py와 같게)
LABELS = {0: "부정", 1: "긍정"}                              # 모델의 0번, 1번 정답 이름

# 모델과 토크나이저를 한 번만 불러와서 보관해 두는 변수 (캐싱)
_session = None
_tokenizer = None
_input_names = []


def load_model():
    """모델과 토크나이저를 불러온다. 성공하면 True, 준비가 안 됐으면 False."""
    global _session, _tokenizer, _input_names

    if _session is not None:   # 이미 불러왔으면 다시 안 불러옴
        return True
    if not LIBRARIES_READY:
        print("[감성 분석] onnxruntime 또는 tokenizers가 설치되지 않음")
        return False
    if not (os.path.exists(MODEL_PATH) and os.path.exists(TOKENIZER_PATH)):
        print("[감성 분석] 모델 파일이 없음 -> backend 폴더에서 python convert_model.py 실행 필요")
        return False

    # 토크나이저: 글자를 숫자 조각(토큰)으로 바꾸는 도구
    _tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    _tokenizer.enable_truncation(max_length=MAX_LENGTH)   # 너무 긴 리뷰는 뒷부분을 자름

    # ONNX 모델 불러오기 (CPU 사용)
    _session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    _input_names = [i.name for i in _session.get_inputs()]   # 모델이 받는 입력 이름들
    print("[감성 분석] 모델 불러오기 완료:", _input_names)
    return True


def is_ready():
    """감성 분석을 할 수 있는 상태인지 알려준다."""
    return load_model()


def softmax(scores):
    """점수(logits) 2개를 확률 2개로 바꾼다 (합 = 1)."""
    exp_scores = np.exp(scores - np.max(scores))
    return exp_scores / np.sum(exp_scores)


def analyze(text):
    """
    리뷰 한 개의 감성을 분석한다.
    돌려주는 값: (감성 이름, 긍정 확률)  예: ("긍정", 0.97)
    모델이 준비되지 않았으면 (None, None)
    """
    if not load_model():
        return None, None

    # (1) 토큰화: "정말 재밌어요" -> ids [2, 6789, 4521, 3] 같은 숫자 목록
    encoding = _tokenizer.encode(text)

    # (2) 모델 입력 만들기: 모양 (1, 토큰 수) 짜리 정수 배열 3개
    all_inputs = {
        "input_ids": np.array([encoding.ids], dtype=np.int64),
        "attention_mask": np.array([encoding.attention_mask], dtype=np.int64),
        "token_type_ids": np.array([encoding.type_ids], dtype=np.int64),
    }
    feed = {name: all_inputs[name] for name in _input_names}   # 모델이 실제로 받는 것만 넣기

    # (3) 모델 실행 -> 점수 2개 [부정 점수, 긍정 점수]
    logits = _session.run(None, feed)[0][0]

    # (4) 확률로 바꾸고, 긍정 확률이 0.5 이상이면 긍정
    probabilities = softmax(logits)
    positive_score = float(probabilities[1])
    label = LABELS[1] if positive_score >= 0.5 else LABELS[0]
    return label, round(positive_score, 4)
