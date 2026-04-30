import os
import re
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# 프로젝트 루트 디렉토리 설정
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(BASE_DIR, 'data')
MODEL_DIR = os.path.join(BASE_DIR, 'models')

# 전역 모델 & 벡터라이저 변수 (lazy loading 용도)
_model = None
_vectorizer = None

def clean_text(text):
    """
    텍스트 전처리: 결측치 처리, 특수문자 제거, 소문자 변환
    """
    if pd.isna(text):
        text = ""
    else:
        text = str(text)
        
    # 특수문자 제거
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    # 소문자 변환
    text = text.lower()
    
    return text

def preprocess_df(df):
    """
    데이터 프레임 전처리: polarity 변환, 텍스트 합치기 및 정제
    """
    # polarity 1->0(부정), 2->1(긍정) 변환
    df['label'] = df['polarity'].map({1: 0, 2: 1})
    
    # 결측치를 빈 문자열로 대체하고 title + text 합치기
    df['title'] = df['title'].fillna("")
    df['text'] = df['text'].fillna("")
    df['combined_text'] = df['title'] + " " + df['text']
    
    # 텍스트 정제
    df['combined_text'] = df['combined_text'].apply(clean_text)
    
    return df

def train_model(sample_size=100000):
    """
    모델 학습 파이프라인
    """
    train_path = os.path.join(DATA_DIR, 'train.csv')
    print(f"Loading {sample_size} samples from {train_path}...")
    
    # 원본이 360만 행이므로, 무작위 10만 행 샘플링
    # (주의: 전체 파일을 읽은 후 샘플링하면 시간이 걸릴 수 있으나 메모리는 충분하다고 가정)
    df = pd.read_csv(train_path, names=['polarity', 'title', 'text'])
    df = df.sample(n=sample_size, random_state=42)
    
    print("Preprocessing data...")
    df = preprocess_df(df)
    
    X = df['combined_text']
    y = df['label']
    
    print("Extracting TF-IDF features (max_features=50000)...")
    vectorizer = TfidfVectorizer(max_features=50000)
    X_tfidf = vectorizer.fit_transform(X)
    
    print("Training XGBoost Classifier...")
    model = xgb.XGBClassifier(
        eval_metric='logloss',
        random_state=42
    )
    model.fit(X_tfidf, y)
    
    print("Evaluating model...")
    y_pred = model.predict(X_tfidf)
    print(f"Accuracy : {accuracy_score(y, y_pred):.4f}")
    print(f"Precision: {precision_score(y, y_pred):.4f}")
    print(f"Recall   : {recall_score(y, y_pred):.4f}")
    print(f"F1 Score : {f1_score(y, y_pred):.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y, y_pred))
    
    print("\nSaving model and vectorizer...")
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    joblib.dump(vectorizer, os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl'))
    joblib.dump(model, os.path.join(MODEL_DIR, 'xgboost_model.pkl'))
    print("Models saved successfully to the 'models/' folder.")

def predict(text):
    """
    주어진 텍스트의 감성을 예측하는 함수
    반환 형태:
    {
      "text": "원본 텍스트",
      "sentiment": "negative" or "positive",
      "score": 0.87  # 부정일 확률
    }
    """
    global _model, _vectorizer
    
    # Lazy loading
    if _model is None or _vectorizer is None:
        vectorizer_path = os.path.join(MODEL_DIR, 'tfidf_vectorizer.pkl')
        model_path = os.path.join(MODEL_DIR, 'xgboost_model.pkl')
        
        if not os.path.exists(vectorizer_path) or not os.path.exists(model_path):
            raise FileNotFoundError("Model files not found. Please train the model first.")
            
        _vectorizer = joblib.load(vectorizer_path)
        _model = joblib.load(model_path)
    
    cleaned = clean_text(text)
    
    # 텍스트가 비어있을 경우 예외처리
    if not cleaned.strip():
        # 빈 텍스트면 중립적으로 판단하거나 예외 반환
        return {
            "text": text,
            "sentiment": "negative",
            "score": 0.5
        }
        
    features = _vectorizer.transform([cleaned])
    
    # predict_proba 반환값은 [부정확률, 긍정확률] (0이 부정, 1이 긍정)
    proba = _model.predict_proba(features)[0]
    neg_score = float(proba[0])
    pos_score = float(proba[1])
    
    sentiment = "positive" if pos_score >= 0.5 else "negative"
    
    return {
        "text": text,
        "sentiment": sentiment,
        "score": round(neg_score, 4)
    }

if __name__ == "__main__":
    # 1. 모델 학습 및 평가
    train_model(sample_size=100000)
    
    print("\n" + "="*50)
    print("Testing predict() with sample rows from test.csv")
    print("="*50)
    
    # 2. test.csv 로 predict 테스트
    test_path = os.path.join(DATA_DIR, 'test.csv')
    test_df = pd.read_csv(test_path, names=['polarity', 'title', 'text'], nrows=5)
    
    for idx, row in test_df.iterrows():
        title = str(row['title']) if pd.notnull(row['title']) else ""
        text_content = str(row['text']) if pd.notnull(row['text']) else ""
        combined = title + " " + text_content
        
        # 예측 수행
        result = predict(combined)
        
        print(f"\n--- Sample {idx+1} ---")
        print(f"True Polarity: {'positive' if row['polarity']==2 else 'negative'} (Original label: {row['polarity']})")
        print("Prediction Result:")
        print(result)
