import os
import sys
import pandas as pd
import streamlit as st
import plotly.express as px
import json
from dotenv import load_dotenv

# 프로젝트 루트 경로를 sys.path에 추가하여 src 모듈을 임포트할 수 있도록 함
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.ml.sentiment_model import predict
from src.agent.voc_agent import voc_agent

# 환경변수 로드
load_dotenv()

# 페이지 설정
st.set_page_config(page_title="VOC 자동화 분석 시스템", layout="wide")

# 스타일 설정
st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stMetric {
        background-color: #ffffff;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    </style>
    """, unsafe_allow_html=True)

# 1. 상단 헤더
st.title("🚀 VOC 자동화 분석 시스템")
st.subheader("고객 리뷰 감성 분석 및 인사이트 자동 생성")
st.markdown("---")

# 2. 사이드바
st.sidebar.header("📂 분석 설정")
uploaded_file = st.sidebar.file_uploader("CSV 파일 업로드", type=["csv"])
threshold = st.sidebar.slider("부정 리뷰 필터 임계값", 0.5, 1.0, 0.8)
execute_button = st.sidebar.button("🔍 분석 실행", use_container_width=True)

# 모델 파일 존재 여부 확인
MODEL_DIR = os.path.join(BASE_DIR, 'models')
vectorizer_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
model_path = os.path.join(MODEL_DIR, 'xgboost_model.pkl')

if not os.path.exists(vectorizer_path) or not os.path.exists(model_path):
    st.error("❌ models/ 폴더에 학습된 모델이 없습니다. 먼저 ML 모델을 학습시켜주세요.")
    st.stop()

# 3. 메인 영역
if uploaded_file is not None:
    # 데이터 로드
    df = pd.read_csv(uploaded_file)
    
    # CSV 형식 확인 (title, text 컬럼이 있는지)
    if 'text' not in df.columns:
        st.warning("CSV 파일에 'text' 컬럼이 포함되어야 합니다.")
        st.stop()
    
    # ML 스코어링 (세션 상태를 활용해 중복 계산 방지)
    if 'scored_df' not in st.session_state or st.sidebar.button("데이터 다시 로드"):
        with st.spinner("🔄 리뷰 감성 분석 중..."):
            results = []
            for text in df['text']:
                results.append(predict(text))
            st.session_state.scored_df = pd.DataFrame(results)

    scored_df = st.session_state.scored_df
    
    # [섹션 1 - 데이터 개요]
    st.header("📊 데이터 개요")
    col1, col2, col3 = st.columns(3)
    
    total_count = len(scored_df)
    pos_count = len(scored_df[scored_df['sentiment'] == 'positive'])
    neg_count = len(scored_df[scored_df['sentiment'] == 'negative'])
    
    col1.metric("전체 리뷰 수", f"{total_count}건")
    col2.metric("긍정 리뷰", f"{pos_count}건", delta=f"{(pos_count/total_count)*100:.1f}%", delta_color="normal")
    col3.metric("부정 리뷰", f"{neg_count}건", delta=f"-{(neg_count/total_count)*100:.1f}%", delta_color="inverse")
    
    # 감성 비율 파이차트
    fig_pie = px.pie(scored_df, names='sentiment', title='감성 분포', 
                     color='sentiment', color_discrete_map={'positive': '#28a745', 'negative': '#dc3545'})
    st.plotly_chart(fig_pie, use_container_width=True)
    
    # [섹션 2 & 3 - 분석 실행 결과]
    if execute_button:
        with st.spinner("🤖 Agent 분석 중... Slack 전송 준비 중..."):
            # Agent 실행
            initial_state = {
                "reviews": df['text'].tolist(),
                "threshold": threshold
            }
            # voc_agent는 scored_reviews가 없으면 score_node부터 시작함
            # 하지만 이미 대시보드에서 스코어링을 했으므로 효율을 위해 결과를 넘겨줄 수 있음
            # 여기서는 단순하게 initial_state에 scored_reviews를 직접 넣어줌
            initial_state["scored_reviews"] = scored_df.to_dict('records')
            
            # 그래프 실행
            result = voc_agent.invoke(initial_state)
            
            st.session_state.agent_result = result

    if 'agent_result' in st.session_state:
        result = st.session_state.agent_result
        
        st.markdown("---")
        
        # [섹션 2 - 부정 리뷰 분석]
        st.header("🔍 부정 리뷰 상세 분석")
        
        filtered_neg = result.get("filtered_reviews", [])
        if filtered_neg:
            # 카테고리별 통계 (분석 결과가 JSON 형태라고 가정)
            raw_analysis = result.get("analysis", {}).get("raw_response", "{}")
            try:
                # Gemini 응답이 JSON 형식이 아닐 수 있으므로 예외처리
                # 만약 코드에서 parse_llm_response를 썼다면 텍스트일 것임
                # 여기서는 간단히 카운트만 표시하거나 텍스트 출력
                st.subheader(f"필터링된 부정 리뷰 (임계값 {threshold} 이상): {len(filtered_neg)}건")
                
                # 테이블 표시
                neg_table_df = pd.DataFrame(filtered_neg)[['text', 'score']]
                st.dataframe(neg_table_df, use_container_width=True)
                
            except Exception as e:
                st.write("상세 분석 데이터를 불러오는 중 오류가 발생했습니다.")
        else:
            st.info("설정한 임계값 이상의 부정 리뷰가 없습니다.")
            
        st.markdown("---")
        
        # [섹션 3 - Agent 보고서]
        st.header("📝 AI 생성 보고서")
        
        report_text = result.get("report", "보고서가 생성되지 않았습니다.")
        st.text_area("VOC 분석 보고서", value=report_text, height=400)
        
        # Slack 전송 여부
        slack_status = result.get("slack_sent", False)
        if slack_status:
            st.success("✅ Slack으로 보고서가 전송되었습니다.")
        else:
            st.warning("⚠️ Slack 전송에 실패했거나 설정되지 않았습니다.")
else:
    st.info("사이드바에서 CSV 파일을 업로드하여 분석을 시작하세요.")
    st.image("https://via.placeholder.com/800x400.png?text=Upload+CSV+to+Start+Analysis", use_container_width=True)
