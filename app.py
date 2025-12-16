import streamlit as st
import onnxruntime as ort  # ONNX 모델 추론 엔진
import numpy as np

from streamlit_drawable_canvas import st_canvas
from PIL import Image
import cv2

# 모델 로딩 함수 (캐싱)
@st.cache_resource  # 앱이 다시 렌더링될 때마다 모델을 계속 다시 읽지 말고, 한 번만 로딩해서 재사용해라
def load_model():
    # model/mnist-8.onnx 경로의 모델을 로딩
    session = ort.InferenceSession(
        "model/mnist-8.onnx",
        providers=["CPUExecutionProvider"]
    )
    return session

# 전처리 함수
def preprocess(img_array: np.ndarray) -> np.ndarray:
    """
    캔버스에서 나온 RGBA 이미지를
    MNIST 모델 입력(1, 1, 28, 28) 형태로 전처리합니다.
    """
    # uint8로 변환, RGBA → RGB (투명 배경은 흰색으로 채우기)
    rgba = Image.fromarray(img_array.astype("uint8"))
    rgb = Image.new("RGB", rgba.size, (255, 255, 255))
    rgb.paste(rgba, mask=rgba.split()[3])  # 알파 채널 기준으로 붙이기
    img_rgb = np.array(rgb)

    # grayscale
    img_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # 색 반전 (검정 배경 + 흰 글씨로)
    img_inv = 255 - img_gray

    # 여백 제거 (노이즈 방지)
    coords = cv2.findNonZero(img_inv)
    if coords is None:
        blank = np.zeros((1,1,28,28),dtype="float32")
        return blank, img_rgb, img_gray, img_inv, None, None

    x, y, w, h = cv2.boundingRect(coords)
    
    # 여백 추가 (잘림 방지)
    margin = 20
    x1 = max(x - margin, 0)
    y1 = max(y - margin, 0)
    x2 = min(x + w + margin, img_inv.shape[1])
    y2 = min(y + h + margin, img_inv.shape[0])

    img_bbox = img_inv[y1:y2, x1:x2]

    # MNIST처럼 정사각형 패딩해서 가운대로
    h2, w2 = img_bbox.shape
    size = max(h2, w2)
    square = np.zeros((size, size), dtype="uint8")
    ys = (size - h2) // 2
    xs = (size - w2) // 2
    square[ys:ys+h2, xs:xs+w2] = img_bbox

    # 28x28로 리사이즈
    img_28 = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    # Gaussian blur (MNIST 스타일과 유사하게)
    img_blur = cv2.GaussianBlur(img_28, (3, 3), 0)

    # 0~1로 정규화
    normalized = img_blur.astype("float32") / 255.0

    # (1, 1, 28, 28) 모양으로 변경
    final_input = normalized.reshape(1, 1, 28, 28)

    # (중간 결과 모두 반환)
    return (
        final_input,   # 모델 입력용 28×28
        img_rgb,       # 1) 원본 RGB
        img_gray,      # 2) grayscale
        img_inv,       # 3) 색 반전 이미지
        img_bbox,      # 4) bbox 자른 이미지
        square         # 5) 패딩 완료 이미지
    )

# 추론 함수
def predict(session, input_arr: np.ndarray) -> np.ndarray:
    """
    전처리된 입력(1, 1, 28, 28)을 받아 
    길이 10의 예측 확률 벡터를 반환합니다.
    """
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    outputs = session.run([output_name], {input_name: input_arr})[0]  # (1, 10)
    probs = outputs[0]  # (10,)
    return probs

# ===================================
# ========== Streamlit UI ===========

# 앱 실행 시 한 번만 모델 로딩
session = load_model()

# 예측 결과 히스토리 저장용
if "history" not in st.session_state:
    st.session_state["history"] = []  # 각 원소: {"image": ..., "pred": int, "probs": list}

# 화면에 표시
st.title("MNIST 숫자 인식 웹 에플리케이션")
st.markdown("""
이 웹 애플리케이션은 사용자가 직접 숫자를 입력하면  
ONNX Runtime 기반 MNIST 모델을 통해 숫자를 예측합니다.

아래에서 숫자를 그린 후 예측 결과와 확률 분포를 확인할 수 있습니다.
""")
st.success("✅ MNIST ONNX 모델 로딩 완료!")

st.header("1. 숫자를 그려보세요") 

canvas_result = st_canvas(
    fill_color="rgba(255, 255, 255, 1)",  # 채워지는 색 (흰색)
    stroke_width=10,  # 선 굵기
    stroke_color="#000000",  # 선 색 (검정)
    background_color="#FFFFFF",  # 배경색 (흰색)
    height=200,
    width=200,
    drawing_mode="freedraw",
    key="canvas",
)

# 예측 버튼 UI
st.header("2. 전처리된 이미지 & 예측 결과")

if st.button("예측하기"):
    if canvas_result.image_data is None:
        st.warning("먼저 캔버스에 숫자를 그려주세요!")
    else:
        # 전처리 + 중간 단계 받기
        processed, img_rgb, img_gray, img_inv, img_bbox, img_pad = preprocess(canvas_result.image_data)

        # 전처리 시각화
        st.subheader("📌 전처리 전체 과정 시각화")

        cols = st.columns(3)

        with cols[0]:
            st.caption("① 캔버스 원본")
            st.image(img_rgb)

            st.caption("② Grayscale")
            st.image(img_gray, clamp=True)

        with cols[1]:
            st.caption("③ 색 반전")
            st.image(img_inv, clamp=True)

            if img_bbox is not None:
                st.caption("④ bbox(여백 제거)")
                st.image(img_bbox, clamp=True)

        with cols[2]:
            if img_pad is not None:
                st.caption("⑤ 정사각 패딩")
                st.image(img_pad, clamp=True)

            st.caption("⑥ 최종 28×28")
            st.image(processed.reshape(28, 28), width=120, clamp=True)

        # 모델 추론
        probs = predict(session, processed)
        pred_label = int(np.argmax(probs))

        st.subheader(f"🎯 예측된 숫자: **{pred_label}**")

        st.write("0~9 확률 분포")
        st.bar_chart({"digit": list(range(10)), "prob": probs})

        # history 저장
        st.session_state["history"].append(
            {
                "image": processed.reshape(28, 28),
                "pred": pred_label,
                "probs": probs.tolist()
            }
        )

# 화면 아래에 이미지 저장소 영역 만들기
st.header("3. 이미지 저장소")

if len(st.session_state["history"]) == 0:
    st.info("아직 저장된 이미지가 없습니다. 숫자를 그리고 예측을 시도해보세요")
else:
    for idx, item in enumerate(st.session_state["history"]):
        st.write(f"이미지 #{idx + 1} - 예측 결과: {item['pred']}")

        cols = st.columns([1, 2])
        with cols[0]:
            st.image(item["image"], width=80, clamp=True)
        with cols[1]:
            st.bar_chart({"digit": list(range(10)), "prob": item["probs"]})

# 히스토리 비우기 버튼
if len(st.session_state["history"]) > 0:
    if st.button("이미지 저장소 초기화"):
        st.session_state["history"] = []
        st.experimental_rerun()