FROM python:3.10-slim

# 작업 디렉토리 설정
WORKDIR /app

# 필수 라이브러리 설치 (OpenCV가 필요로 하는 libgl1)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 필요한 파일 복사
COPY requirements.txt .
COPY app.py .
COPY model/ model/

# 패키지 설치
RUN pip install --no-cache-dir -r requirements.txt

# Streamlit 설정 (브라우저 안 열리도록)
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# 컨테이너 실행 시 실행될 명령어
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]