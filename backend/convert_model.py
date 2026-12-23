# convert_model.py
# 감성 분석 모델 경량화 스크립트 (내 컴퓨터에서 딱 한 번만 실행)
# 하는 일:
#   1) Hugging Face에서 원본 모델(PyTorch)과 토크나이저를 내려받음
#   2) ONNX 형식으로 변환 (PyTorch 없이 onnxruntime만으로 실행 가능해짐)
#   3) INT8 동적 양자화 (숫자를 32비트 -> 8비트로 줄여서 파일 크기를 약 1/4로)
#   4) 원본 / ONNX / 양자화 ONNX 세 가지를 크기, 속도, 결과로 비교
# 결과물: backend/sentiment_model/ 폴더 (서버는 이 폴더만 있으면 됨)
# 실행: backend 폴더에서  python convert_model.py
# 필요한 라이브러리 (서버에는 필요 없음): torch, transformers, onnx, onnxscript, onnxruntime

import os
import time
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# 1. 기본 설정
MODEL_NAME = "daekeun-ml/koelectra-small-v3-nsmc"   # Hugging Face 모델 이름
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "sentiment_model")   # 결과물을 저장할 폴더
ONNX_PATH = os.path.join(OUTPUT_DIR, "model.onnx")            # 변환만 한 모델 (32비트)
QUANT_PATH = os.path.join(OUTPUT_DIR, "model_int8.onnx")      # 양자화까지 한 모델 (8비트)
MAX_LENGTH = 128   # 리뷰를 최대 몇 개의 토큰까지 볼지 (너무 긴 리뷰는 뒷부분을 자름)

# 비교에 쓸 예시 리뷰 (0 = 부정, 1 = 긍정 이 정답)
TEST_REVIEWS = [
    ("정말 재밌어요. 또 보고 싶은 영화입니다", 1),
    ("시간 낭비였다. 돈이 아깝네요", 0),
    ("배우들 연기가 미쳤다 소름 돋음", 1),
    ("스토리가 너무 지루하고 뻔해요", 0),
    ("기대 안 했는데 생각보다 괜찮았어요", 1),
    ("영상미는 좋은데 내용이 너무 별로", 0),
    ("인생 영화 등극", 1),
    ("중간에 잠들었습니다", 0),
]

os.makedirs(OUTPUT_DIR, exist_ok=True)


def softmax(scores):
    """점수(logits)를 확률로 바꾼다. 가장 큰 값을 빼서 계산이 터지지 않게 함"""
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    return exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)


def file_size_mb(path):
    """파일 크기를 MB 단위로 돌려준다."""
    return os.path.getsize(path) / (1024 * 1024)


# 2. 원본 모델과 토크나이저 내려받기
print("[1/4] 원본 모델 내려받는 중...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()   # 학습 모드가 아닌 평가(추론) 모드로 전환 (dropout 끄기)

# 토크나이저 저장 -> tokenizer.json 파일이 생김 (서버에서는 tokenizers 라이브러리로 이 파일만 읽음)
tokenizer.save_pretrained(OUTPUT_DIR)
print("정답 이름표:", model.config.id2label)

# 원본 모델 크기 = 파라미터 수 x 4바이트(float32)
param_count = sum(p.numel() for p in model.parameters())
original_size_mb = param_count * 4 / (1024 * 1024)
print(f"파라미터 수: {param_count:,}개 / 원본 크기(추정): {original_size_mb:.1f} MB")


# 3. ONNX로 변환
print("\n[2/4] ONNX로 변환 중...")
# 변환할 때 모델에 한 번 흘려보낼 예시 입력
dummy = tokenizer("변환용 예시 문장입니다", return_tensors="pt")
input_names = ["input_ids", "attention_mask", "token_type_ids"]

# dynamic_shapes: 문장 길이(두 번째 차원)와 개수(첫 번째 차원)가 매번 달라도 되도록 설정
batch = torch.export.Dim("batch")
sequence = torch.export.Dim("sequence", max=MAX_LENGTH)
dynamic_shapes = {name: {0: batch, 1: sequence} for name in input_names}

with torch.no_grad():
    torch.onnx.export(
        model,
        (),                                              # 위치 인자는 없음
        ONNX_PATH,
        kwargs={name: dummy[name] for name in input_names},  # 이름으로 입력 전달
        input_names=input_names,
        output_names=["logits"],
        dynamic_shapes=dynamic_shapes,
        dynamo=True,                                     # 최신 변환 방식 사용
        external_data=False,                             # 모델을 파일 하나에 저장
    )
print(f"ONNX 저장 완료: {ONNX_PATH} ({file_size_mb(ONNX_PATH):.1f} MB)")


# 4. INT8 동적 양자화
print("\n[3/4] INT8 양자화 중...")
# 가중치(학습된 숫자)를 float32(4바이트) -> int8(1바이트)로 바꿈
quantize_dynamic(ONNX_PATH, QUANT_PATH, weight_type=QuantType.QInt8)
print(f"양자화 모델 저장 완료: {QUANT_PATH} ({file_size_mb(QUANT_PATH):.1f} MB)")


# 5. 세 모델 비교 (크기, 속도, 결과)
print("\n[4/4] 원본 / ONNX / 양자화 ONNX 비교")
texts = [text for text, _ in TEST_REVIEWS]
answers = [answer for _, answer in TEST_REVIEWS]


def run_torch(text):
    """원본 PyTorch 모델로 긍정 확률을 구한다."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    with torch.no_grad():
        logits = model(**inputs).logits.numpy()[0]
    return softmax(logits)[1]


def make_onnx_runner(path):
    """ONNX 모델 파일로 긍정 확률을 구하는 함수를 만들어 돌려준다."""
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    needed = [i.name for i in session.get_inputs()]   # 모델이 실제로 받는 입력 이름

    def run(text):
        inputs = tokenizer(text, return_tensors="np", truncation=True, max_length=MAX_LENGTH)
        feed = {name: inputs[name].astype(np.int64) for name in needed}
        logits = session.run(None, feed)[0][0]
        return softmax(logits)[1]

    return run


runners = {
    "원본 PyTorch": (run_torch, original_size_mb),
    "ONNX (FP32)": (make_onnx_runner(ONNX_PATH), file_size_mb(ONNX_PATH)),
    "ONNX (INT8)": (make_onnx_runner(QUANT_PATH), file_size_mb(QUANT_PATH)),
}

results = {}
for name, (run, size) in runners.items():
    run(texts[0])   # 첫 실행은 준비 시간이 섞여서 한 번 미리 돌려 둠 (워밍업)
    start = time.time()
    probs = [run(text) for text in texts]
    avg_ms = (time.time() - start) / len(texts) * 1000
    predictions = [1 if p >= 0.5 else 0 for p in probs]
    correct = sum(int(p == a) for p, a in zip(predictions, answers))
    results[name] = probs
    print(f"{name:<14} | 크기 {size:6.1f} MB | 1개당 {avg_ms:6.1f} ms | 예시 정답 {correct}/{len(texts)}")

# 리뷰별 긍정 확률 비교 (원본과 거의 같으면 경량화해도 성능이 유지된 것)
print("\n[리뷰별 긍정 확률]")
print(f"{'원본':>6} {'FP32':>6} {'INT8':>6} | 리뷰")
for i, text in enumerate(texts):
    row = [results[name][i] * 100 for name in runners]
    print(f"{row[0]:5.1f}% {row[1]:5.1f}% {row[2]:5.1f}% | {text}")

print("\n완료: 서버에서는 sentiment_model 폴더의 model_int8.onnx 와 tokenizer.json 을 사용함")
