import pytest
import os
import pandas as pd
from unittest.mock import patch, MagicMock
from src.agent.voc_agent import voc_agent

def test_full_pipeline_runs():
    """sample.csv를 로드하여 전체 에이전트 실행이 에러 없이 완료되는지 확인"""
    # sample.csv 경로 설정
    sample_csv = os.path.join("data", "sample.csv")
    assert os.path.exists(sample_csv)
    
    # 데이터 로드 (main.py 로직 모사)
    df = pd.read_csv(sample_csv, names=['polarity', 'title', 'text'], skiprows=1)
    reviews = (df['title'].fillna('') + " " + df['text'].fillna('')).tolist()[:5] # 테스트용으로 5개만
    
    # LLM 및 Slack 호출 Mock 처리
    with patch("src.agent.voc_agent.ChatGoogleGenerativeAI") as mock_llm, \
         patch("src.agent.voc_agent.requests.post") as mock_post:
        
        # Mock LLM 응답 (분석 노드와 보고서 노드 두 번 호출됨)
        mock_instance = mock_llm.return_value
        mock_instance.invoke.side_effect = [
            MagicMock(content='{"배송": {"count": 1, "summary": "느림"}}'), # analyze_node
            MagicMock(content='[VOC 분석 보고서]\n총 1건\n핵심 요약: ...')         # report_node
        ]
        
        # Mock Slack 응답
        mock_post.return_value = MagicMock(status_code=200)
        
        # 에이전트 실행
        initial_state = {"reviews": reviews, "threshold": 0.8}
        result = voc_agent.invoke(initial_state)
        
        # 검증
        assert "scored_reviews" in result
        assert "filtered_reviews" in result
        assert "analysis" in result
        assert "report" in result
        assert "slack_sent" in result

def test_output_has_report():
    """파이프라인 결과에 report 키가 존재하는지 확인"""
    with patch("src.agent.voc_agent.ChatGoogleGenerativeAI") as mock_llm:
        mock_instance = mock_llm.return_value
        mock_instance.invoke.return_value = MagicMock(content="Final Report Content")
        
        # 최소한의 데이터로 실행
        initial_state = {
            "reviews": ["This is a terrible product."], 
            "threshold": 0.1 # 필터링 통과를 위해 낮게 설정
        }
        result = voc_agent.invoke(initial_state)
        
        assert "report" in result
        assert result["report"] == "Final Report Content"
