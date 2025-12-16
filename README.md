# MNIST Digit Recognition Web App

이 프로젝트는 ONNX 기반 MNIST 숫자 인식 모델을 Streamlit 기반 웹 애플리케이션으로 구현하여, 사용자가 직접 숫자를 그려보고 추론 결과를 확인할 수 있도록 구성되었습니다.

---

## Model
- MNIST ONNX model from ONNX Model Zoo

---

## Features
- 손글씨 숫자 캔버스 입력
- ONNX MNIST 모델 추론
- 예측 결과 시각화
- Docker 기반 실행 환경

---

## Tech Stack
- Python 3.10
- Streamlit
- ONNX Runtime
- OpenCV
- Docker

---

## Project Structure
```text
mission17_mnist_webapp/
├─ app.py
├─ Dockerfile
├─ requirements.txt
├─ model/
│ └─ mnist-8.onnx
├─ images/
│  ├─ demo_1.png
│  └─ demo_2.png
└─ README.md
```

---

## How to Run (Docker)

```bash
docker pull jiyunpark1147/mnist-webapp
docker run -p 8501:8501 jiyunpark1147/mnist-webapp
```

이후 브라우저에서 아래 주소로 접속합니다.

http://localhost:8501

---

## How to Run (Local)

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Demo

웹앱 첫 화면입니다.

![MNIST 숫자 인식 웹앱 첫 화면](images/demo_1.png)

숫자 0을 그린 후 예측 데모 화면 입니다.

![MNIST 숫자 인식 웹앱 데모](images/demo_2.png)g