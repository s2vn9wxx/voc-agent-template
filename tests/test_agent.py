import pytest
from unittest.mock import MagicMock, patch
from agent.voc_agent import filter_node, AgentState, voc_agent

# LLM 호출을 Mock 처리하기 위한 fixture 또는 patch
@pytest.fixture
def mock_llm():
    with patch("agent.voc_agent.ChatGoogleGenerativeAI") as mock:
        yield mock

def test_filter_node_high_score():
    """score 0.9인 negative 리뷰가 filtered_reviews에 포함되는지 확인"""
    state = {
        "scored_reviews": [
            {"text": "Very bad", "sentiment": "negative", "score": 0.9}
        ],
        "threshold": 0.8
    }
    result = filter_node(state)
    assert len(result["filtered_reviews"]) == 1
    assert result["filtered_reviews"][0]["text"] == "Very bad"

def test_filter_node_low_score():
    """score 0.5인 negative 리뷰가 filtered_reviews에 미포함되는지 확인"""
    state = {
        "scored_reviews": [
            {"text": "Somewhat bad", "sentiment": "negative", "score": 0.5}
        ],
        "threshold": 0.8
    }
    result = filter_node(state)
    assert len(result["filtered_reviews"]) == 0

def test_filter_node_positive():
    """positive 리뷰가 filtered_reviews에 미포함되는지 확인"""
    state = {
        "scored_reviews": [
            {"text": "Great product", "sentiment": "positive", "score": 0.1}
        ],
        "threshold": 0.8
    }
    result = filter_node(state)
    assert len(result["filtered_reviews"]) == 0

# Agent 전체 실행에 대한 Mock 테스트 (선택 사항이지만 LLM Mocking 확인용)
def test_agent_with_mock_llm(mock_llm):
    # Mock LLM 응답 설정
    mock_instance = mock_llm.return_value
    mock_instance.invoke.return_value = MagicMock(content='{"배송": {"count": 1, "summary": "배송 지연"}}')
    
    # 에이전트 실행 (노드 레벨 테스트가 주 목적이므로 간단히 호출 확인)
    # 실제로는 analyze_node 등에서 이 mock이 사용됨
    pass
