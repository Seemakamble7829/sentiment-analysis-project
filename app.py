"""
Streamlit app for Sentiment Analysis

Supports prediction with saved ML (TF-IDF + LogisticRegression) or DL (Embedding+LSTM) models.
"""
import os
import pickle
from pathlib import Path
import streamlit as st
import numpy as np

from preprocess import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / 'models'


@st.cache_resource
def load_ml_artifacts():
    tfidf_path = MODELS_DIR / 'tfidf_vectorizer.pkl'
    model_path = MODELS_DIR / 'logreg_model.pkl'
    if not tfidf_path.exists() or not model_path.exists():
        return None, None
    with open(tfidf_path, 'rb') as f:
        tfidf = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return tfidf, model


@st.cache_resource
def load_dl_artifacts():
    try:
        import tensorflow as tf
        from tensorflow.keras.models import load_model
    except Exception:
        return None, None
    tokenizer_path = MODELS_DIR / 'tokenizer.pkl'
    model_path = MODELS_DIR / 'dl_model.h5'
    if not tokenizer_path.exists() or not model_path.exists():
        return None, None
    with open(tokenizer_path, 'rb') as f:
        tokenizer = pickle.load(f)
    model = load_model(model_path)
    return tokenizer, model


def predict_ml(text: str, tfidf, model):
    cleaned = clean_text(text)
    X = tfidf.transform([cleaned])
    prob = model.predict_proba(X)[0][1]
    label = 'Positive' if prob >= 0.5 else 'Negative'
    return label, float(prob)


def predict_dl(text: str, tokenizer, model, maxlen=200):
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=maxlen, padding='post', truncating='post')
    prob = float(model.predict(padded)[0][0])
    label = 'Positive' if prob >= 0.5 else 'Negative'
    return label, prob


def emoji_for_label(label: str):
    return '😊' if label.lower().startswith('p') else '😡'


def main():
    st.set_page_config(page_title='Sentiment Analyzer', layout='centered')
    st.title('Deep Learning Based Sentiment Analysis')
    st.write('Choose the model and enter a movie review to predict sentiment.')

    col1, col2 = st.columns([3, 1])
    with col1:
        review = st.text_area('Enter review text', height=200)
    with col2:
        model_choice = st.radio('Model', ('Deep Learning (LSTM)', 'Machine Learning (LogReg)'), index=0)
        if st.button('Predict'):
            if not review or review.strip() == '':
                st.error('Please enter some text to analyze.')
            else:
                if model_choice.startswith('Machine'):
                    tfidf, ml_model = load_ml_artifacts()
                    if tfidf is None or ml_model is None:
                        st.error('ML artifacts not found. Run train.py first.')
                        return
                    label, prob = predict_ml(review, tfidf, ml_model)
                else:
                    tokenizer, dl_model = load_dl_artifacts()
                    if tokenizer is None or dl_model is None:
                        st.error('DL artifacts not found or TensorFlow unavailable. Run train.py first and ensure TensorFlow is installed.')
                        return
                    label, prob = predict_dl(review, tokenizer, dl_model)

                emoji = emoji_for_label(label)
                st.markdown(f"### Prediction: {label} {emoji}")
                st.write(f"Confidence: {prob:.2%}")

    st.markdown('---')
    st.write('Notes:')
    st.write('- Models are loaded from the `models/` folder created by `train.py`.')
    st.write('- Preprocessing uses a consistent pipeline (lowercase, strip HTML, remove punctuation & stopwords).')


if __name__ == '__main__':
    main()
