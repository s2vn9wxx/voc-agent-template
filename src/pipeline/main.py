import os
import sys
import argparse
import logging
import time
import pandas as pd

# Add 'src' directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ml.sentiment_model import predict
from src.agent.voc_agent import voc_agent

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="VOC Analysis Pipeline CLI")
    parser.add_argument("--csv", type=str, required=True, help="Path to the CSV file containing reviews")
    args = parser.parse_args()

    start_time = time.time()

    # 1. CSV 로드 및 전처리
    if not os.path.exists(args.csv):
        logger.error(f"Error: File not found at {args.csv}")
        sys.exit(1)

    try:
        # 데이터셋 형식: polarity, title, text
        df = pd.read_csv(args.csv, names=['polarity', 'title', 'text'])
    except Exception as e:
        logger.error(f"Error loading CSV: {e}")
        sys.exit(1)

    # 텍스트 결합 (title + text)
    df['title'] = df['title'].fillna("")
    df['text'] = df['text'].fillna("")
    df['combined_text'] = df['title'] + " " + df['text']
    
    logger.info(f"[1/4] CSV 로드 완료 - 총 {len(df)}건")

    # 2. ML 모델로 전체 리뷰 스코어링
    scoring_start = time.time()
    scored_reviews = []
    for text in df['combined_text']:
        res = predict(text)
        scored_reviews.append(res)
    scoring_duration = time.time() - scoring_start
    logger.info(f"[2/4] ML 스코어링 완료 - 소요시간 {scoring_duration:.2f}s")

    # 3. 부정 리뷰 필터링 (임계값 0.8)
    threshold = 0.8
    # predict() 결과에서 sentiment="negative"이고 score >= 0.8인 것 필터링
    filtered_reviews = [r for r in scored_reviews if r['sentiment'] == 'negative' and r['score'] >= threshold]
    logger.info(f"[3/4] 필터링 완료 - 부정 리뷰 {len(filtered_reviews)}건")

    # 4. Agent 실행 (분석 → 보고서 → Slack 전송)
    if not filtered_reviews:
        logger.info("[4/4] Agent 실행 건너뜀 - 분석할 부정 리뷰가 없습니다.")
    else:
        # Agent는 "reviews" 키로 텍스트 리스트를 받음
        # 분석 성능 및 토큰 제한을 위해 최대 50건만 전달
        agent_input = {
            "reviews": [r['text'] for r in filtered_reviews[:50]],
            "threshold": threshold
        }
        
        try:
            result = voc_agent.invoke(agent_input)
            slack_success = result.get('slack_sent', False)
            logger.info(f"[4/4] Agent 실행 완료 - Slack 전송 {'성공' if slack_success else '실패/건너뜀'}")
        except Exception as e:
            logger.error(f"[4/4] Agent 실행 중 오류 발생: {e}")

    total_duration = time.time() - start_time
    logger.info(f"\n전체 소요시간: {total_duration:.2f}s")

if __name__ == "__main__":
    main()
