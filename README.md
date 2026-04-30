# VOC Agent (고객 리뷰 자동화 분석 시스템)

**고객 리뷰의 감성을 분석하고, LLM Agent를 통해 부정 리뷰의 핵심 원인을 파악하여 인사이트 보고서를 자동 생성하는 하이브리드 VOC(Voice of Customer) 분석 시스템**

---

## 🏗️ 시스템 아키텍처

```mermaid
graph TD
    A[Customer Reviews CSV] -->|Upload| B[Streamlit Dashboard / CLI]
    B -->|Preprocessing| C[ML Sentiment Analysis<br/>TF-IDF + XGBoost]
    C --> D{Negative Score >= 0.8?}
    D -- No --> F[Skip]
    D -- Yes --> E[LangGraph Agent]
    E -->|Analyze Root Cause| G[LLM Insight Analysis<br/>Google Gemini]
    G -->|Generate| H[Insight Report]
    H -->|Send Alert| I[Slack Notification]
    H -->|Visualize| J[Streamlit Dashboard]
```

---

## 🛠️ 기술 스택

- **Language:** Python 3.12+
- **Machine Learning:** Scikit-learn, XGBoost, Pandas
- **LLM & Agent:** LangChain, LangGraph, Google Gemini (langchain-google-genai)
- **Frontend / UI:** Streamlit, Plotly
- **Testing:** Pytest
- **Package Management:** uv

---

## ✨ 주요 기능

1. **하이브리드 분석 파이프라인:** 
   - **1차 (ML):** 대량의 리뷰를 XGBoost 모델로 고속 감성 분석 (긍정/부정 스코어링)
   - **2차 (LLM):** 설정한 임계값(Threshold) 이상의 심각한 부정 리뷰만 필터링하여 LLM으로 심층 분석
2. **LangGraph 기반 Agent:** 상태 기반(Stateful) 워크플로우를 통해 부정 리뷰 카테고리 분류 및 대책 보고서 자동 작성
3. **Streamlit 대시보드:** 리뷰 데이터 통계 시각화(파이차트 등) 및 분석 파이프라인 제어 UI 제공
4. **실시간 알림 (Slack):** 생성된 인사이트 보고서를 담당자에게 즉시 전송하는 Slack Webhook 연동

---

## 🚀 실행 방법

### 1. 프로젝트 클론 및 환경 설정
```bash
git clone <repository-url>
cd voc-agent

# uv를 사용한 가상환경 생성 및 의존성 설치
uv venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
```

### 2. 환경 변수 설정
프로젝트 루트 디렉토리에 `.env` 파일을 생성하고 아래 값을 입력합니다. (참고: `.env.example`)
```env
GEMINI_API_KEY="your-google-gemini-api-key"
SLACK_WEBHOOK_URL="your-slack-webhook-url"
```

### 3. ML 모델 사전 준비
`models/` 디렉토리에 학습된 모델(`tfidf_vectorizer.pkl`, `xgboost_model.pkl`)이 필요합니다.
*(모델 학습 노트북 `notebooks/01_eda.ipynb` 등 참조)*

### 4. 어플리케이션 실행

**A. Streamlit 대시보드 실행 (UI 기반)**
```bash
streamlit run app/dashboard.py
```
> 브라우저에서 `http://localhost:8501`로 접속하여 CSV 파일을 업로드하고 분석을 실행합니다.

**B. CLI 기반 파이프라인 실행**
```bash
python src/pipeline/main.py --csv data/your_reviews.csv
```

---

## 📊 성과 지표

- **단위 테스트 및 통합 테스트 통과:** `pytest` 기준 **10/10 통과** (ML 추론, Agent 워크플로우, 파이프라인 검증 완료)
- **처리 속도 최적화:** 모든 텍스트를 LLM에 넘기는 대신, XGBoost를 통해 1차 필터링을 수행하여 API 호출 비용 최소화 및 대량 데이터 고속 처리 달성

---

## 📸 스크린샷

### 1. Streamlit 데이터 대시보드
![준비 중](https://via.placeholder.com/800x400.png?text=Streamlit+Dashboard+UI)
*(고객 리뷰 통계 및 파이차트 시각화 화면)*

### 2. 상세 분석 및 생성된 보고서
![준비 중](https://via.placeholder.com/800x400.png?text=Agent+Analysis+Report)
*(임계값 이상의 부정 리뷰 원인 분석 및 해결책 보고서 화면)*

### 3. Slack 실시간 알림
![준비 중](https://via.placeholder.com/800x200.png?text=Slack+Alert+Message)
*(자동으로 전송되는 Slack 웹훅 메시지 화면)*
