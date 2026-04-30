import pytest
from src.ml.sentiment_model import clean_text, predict

def test_clean_text():
    """특수문자 제거, 소문자 변환 확인"""
    text = "Hello, World! 123 @#$"
    # sentiment_model.py 의 clean_text는 re.sub(r'[^a-zA-Z0-9\s]', '', text) 를 수행함
    # "Hello, World! 123 @#$" -> "Hello World 123 " -> "hello world 123 "
    expected = "hello world 123 "
    assert clean_text(text) == expected

def test_predict_output_format():
    """predict() 반환값에 text, sentiment, score 키 존재 확인"""
    result = predict("I love this product, it's amazing!")
    assert "text" in result
    assert "sentiment" in result
    assert "score" in result
    assert isinstance(result["text"], str)
    assert result["sentiment"] in ["positive", "negative"]
    assert isinstance(result["score"], float)

def test_predict_sentiment_range():
    """score가 0~1 사이인지 확인"""
    result = predict("Just an average product.")
    assert 0.0 <= result["score"] <= 1.0

def test_predict_negative():
    """명백한 부정 리뷰 입력 시 sentiment=='negative' 반환 확인"""
    # 아주 강한 부정 표현 사용
    neg_text = "This is the worst product ever. It broke immediately and I hate it."
    result = predict(neg_text)
    assert result["sentiment"] == "negative"
    assert result["score"] > 0.5
