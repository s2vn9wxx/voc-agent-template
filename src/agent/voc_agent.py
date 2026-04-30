import os
import sys
import json
import requests
from datetime import datetime
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv

# LangGraph & LangChain imports
from langgraph.graph import StateGraph, END
from langchain_google_genai.chat_models import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Add 'src' directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.sentiment_model import predict

# 환경변수 로드 (.env 파일에서 GOOGLE_API_KEY, SLACK_WEBHOOK_URL 등 로드)
load_dotenv()

# LLM 설정 (429 에러 방지를 위해 재시도 횟수 및 타임아웃 설정 추가)
def get_llm(model_name="gemini-3-flash-preview", temperature=0.0):
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=temperature,
        max_retries=10,  # 429 에러 발생 시 최대 10번 재시도
        request_timeout=60.0 # 요청 타임아웃 설정
    )

# LLM 응답에서 텍스트만 추출하는 유틸리티
def parse_llm_response(response_content):
    if isinstance(response_content, str):
        return response_content
    if isinstance(response_content, list):
        # [{ 'type': 'text', 'text': '...' }, ...] 형태에서 텍스트만 합침
        return "".join([c.get("text", "") for c in response_content if isinstance(c, dict) and c.get("type") == "text"])
    return str(response_content)

# State 정의
class AgentState(TypedDict):
    reviews: list[str]
    scored_reviews: list[dict]
    filtered_reviews: list[dict]
    analysis: dict
    report: str
    slack_sent: bool
    threshold: float # 신규 추가: 부정 리뷰 필터링 임계값

# 노드 1: score_node
def score_node(state: AgentState) -> dict:
    reviews = state.get("reviews", [])
    scored_reviews = []
    
    for review in reviews:
        # src.ml.sentiment_model.predict() 사용
        result = predict(review)
        scored_reviews.append(result)
        
    return {"scored_reviews": scored_reviews}

# 노드 2: filter_node
def filter_node(state: AgentState) -> dict:
    scored_reviews = state.get("scored_reviews", [])
    filtered_reviews = []
    # state에서 threshold를 가져오고 없으면 기본값 0.8 사용
    threshold = state.get("threshold", 0.8)
    
    for r in scored_reviews:
        # sentiment가 "negative"이고 score가 threshold 이상인 것만 필터링
        if r.get("sentiment") == "negative" and r.get("score", 0.0) >= threshold:
            filtered_reviews.append(r)
            
    return {"filtered_reviews": filtered_reviews}

# 노드 3: analyze_node
def analyze_node(state: AgentState) -> dict:
    filtered_reviews = state.get("filtered_reviews", [])
    
    llm = get_llm(temperature=0.0)

    prompt = f"""
다음은 제품/서비스에 대한 심각한 부정적인 리뷰 목록입니다.
각 리뷰를 읽고, 다음 카테고리 중 하나로 분류하세요: [배송, 품질, 기능오류, 고객서비스, 가격, 기타]
그리고 각 카테고리별로 리뷰 수와 대표적인 불만 내용을 요약해 주세요.

리뷰 목록:
{json.dumps(filtered_reviews, ensure_ascii=False, indent=2)}

JSON 형식으로 응답해주세요.
예시:
{{
  "배송": {{"count": 1, "summary": "배송이 너무 늦음"}},
  "품질": {{"count": 0, "summary": ""}}
}}
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    
    # 응답 텍스트만 추출
    text_content = parse_llm_response(response.content)
    
    analysis_result = {
        "raw_response": text_content,
        "review_count": len(filtered_reviews)
    }
    
    return {"analysis": analysis_result}

# 노드 4: report_node
def report_node(state: AgentState) -> dict:
    analysis = state.get("analysis", {}).get("raw_response", "")
    filtered_count = len(state.get("filtered_reviews", []))
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    llm = get_llm(temperature=0.7)
    
    prompt = f"""
당신은 VOC(Voice of Customer) 분석 보고서를 작성하는 AI입니다.
다음 분석 결과를 바탕으로 아래 형식에 정확히 맞춰서 보고서를 작성해주세요.

[VOC 분석 보고서]
분석 일시: {current_time}
총 부정 리뷰 수: {filtered_count}건

## 핵심 요약 (3줄)
- 
- 
- 

## 카테고리별 상세
(분석 결과를 바탕으로 카테고리별 요약을 서술)

## 개선 제안
(불만 내용을 바탕으로 한 구체적인 개선 방안 2~3가지)

---
분석 결과:
{analysis}
"""
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"report": parse_llm_response(response.content)}

# 노드 5: notify_node
def notify_node(state: AgentState) -> dict:
    report = state.get("report", "")
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    
    slack_sent = False
    
    if not report:
        return {"slack_sent": False}
        
    if webhook_url and webhook_url.startswith("http"):
        # report가 확실히 문자열인지 확인
        report_text = str(report)
        payload = {"text": report_text}
        try:
            response = requests.post(webhook_url, json=payload)
            if response.status_code == 200:
                slack_sent = True
            else:
                print(f"Failed to send to slack. Status code: {response.status_code}")
        except Exception as e:
            print(f"Error sending to slack: {e}")
    else:
        print("Valid SLACK_WEBHOOK_URL is not set. Skipping real slack notification.")
        
    return {"slack_sent": slack_sent}

# 조건부 엣지 함수
def should_analyze(state: AgentState) -> str:
    # 필터된 게 0개면 "no_issue" 상태로 간주하고 종료
    if not state.get("filtered_reviews"):
        print("\n필터링된 심각한 부정 리뷰가 없습니다. (no_issue) -> 프로세스 종료")
        return "end"
    return "analyze"

# 그래프 구성
workflow = StateGraph(AgentState)

# 노드 추가
workflow.add_node("score_node", score_node)
workflow.add_node("filter_node", filter_node)
workflow.add_node("analyze_node", analyze_node)
workflow.add_node("report_node", report_node)
workflow.add_node("notify_node", notify_node)

# 엣지 연결
workflow.set_entry_point("score_node")
workflow.add_edge("score_node", "filter_node")

# 조건부 엣지
workflow.add_conditional_edges(
    "filter_node",
    should_analyze,
    {
        "end": END,
        "analyze": "analyze_node"
    }
)

workflow.add_edge("analyze_node", "report_node")
workflow.add_edge("report_node", "notify_node")
workflow.add_edge("notify_node", END)

# 에이전트 컴파일
voc_agent = workflow.compile()


if __name__ == "__main__":
    # 테스트용 코드 (부정 3개, 긍정 2개)
    sample_reviews = [
        "The screen was completely shattered when I opened the box. Terrible shipping and packaging.", # 부정 (배송/품질)
        "Customer service is useless. I've been waiting for a refund for a month and no one replies to my emails.", # 부정 (고객서비스)
        "It stopped working after just two days of use. Absolute garbage.", # 부정 (기능오류/품질)
        "I am very happy with this purchase! The quality is amazing and it arrived early.", # 긍정
        "Works exactly as expected. Highly recommend it to everyone." # 긍정
    ]
    
    print("="*50)
    print("Starting VOC Agent Test...")
    print("="*50)
    
    initial_state = {"reviews": sample_reviews}
    
    # 에이전트 실행
    result = voc_agent.invoke(initial_state)
    
    print("\n[ Scored Reviews ]")
    for r in result.get("scored_reviews", []):
        print(f"Sentiment: {r['sentiment']:<8} | Score: {r['score']:.4f} | Text: {r['text'][:40]}...")
        
    filtered = result.get("filtered_reviews", [])
    print(f"\n[ Filtered Reviews (Score >= 0.8) ]: {len(filtered)} 건")
    
    if result.get("report"):
        print("\n" + "="*50)
        print("[ Generated Report ]")
        print("="*50)
        print(result["report"])
        
    print(f"\n[ Slack Notification Sent ]: {result.get('slack_sent', False)}")
