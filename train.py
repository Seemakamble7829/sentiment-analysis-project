"""
train.py

End-to-end training script for:
- TF-IDF + Logistic Regression (ML)
- Embedding + LSTM (DL)

Produces:
- saved models in ./models/
- visualizations in ./outputs/

Usage: python train.py

This script will try to locate 'IMDB Dataset.csv' or 'dataset.csv' in the project
root. It prints exploration outputs and saves artifacts.
"""
import os
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from wordcloud import WordCloud

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping

from preprocess import preprocess_series, get_tokenizer_and_pad

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / 'models'
OUTPUTS_DIR = PROJECT_ROOT / 'outputs'
MODELS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def find_dataset():
    candidates = ['IMDB Dataset.csv', 'dataset.csv', 'IMDB_Dataset.csv', 'IMDB.csv']
    for name in candidates:
        p = PROJECT_ROOT / name
        if p.exists():
            return p
    raise FileNotFoundError('Could not find dataset file. Place IMDB Dataset.csv or dataset.csv in project root.')


def explore(df: pd.DataFrame):
    print('\nDATA EXPLORATION')
    print('Head:')
    print(df.head())
    print('\nShape:', df.shape)
    print('\nColumns:', df.columns.tolist())
    print('\nNull values:')
    print(df.isnull().sum())
    print('\nClass distribution:')
    print(df['sentiment'].value_counts())


def plot_history(history, out_path: Path):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history.get('accuracy', []), label='train_acc')
    val_acc = history.history.get('val_accuracy', [])
    if val_acc:
        plt.plot(val_acc, label='val_acc')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history.get('loss', []), label='train_loss')
    val_loss = history.history.get('val_loss', [])
    if val_loss:
        plt.plot(val_loss, label='val_loss')
    plt.title('Loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion(y_true, y_pred, out_path: Path, labels=['negative', 'positive']):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def make_wordclouds(df: pd.DataFrame, outdir: Path):
    pos_text = ' '.join(df[df['sentiment'] == 'positive']['cleaned_text'].astype(str).tolist())
    neg_text = ' '.join(df[df['sentiment'] == 'negative']['cleaned_text'].astype(str).tolist())

    wc_pos = WordCloud(width=800, height=400, background_color='white').generate(pos_text)
    wc_neg = WordCloud(width=800, height=400, background_color='white').generate(neg_text)

    wc_pos.to_file(outdir / 'wordcloud_positive.png')
    wc_neg.to_file(outdir / 'wordcloud_negative.png')


def main():
    dataset_path = find_dataset()
    print(f'Using dataset: {dataset_path}')
    df = pd.read_csv(dataset_path)

    # Standardize column names if necessary
    # Many Kaggle IMDB datasets have 'review' and 'sentiment'
    if 'review' not in df.columns and 'text' in df.columns:
        df = df.rename(columns={'text': 'review'})

    explore(df)

    # Preprocessing
    print('\nPreprocessing texts...')
    df['cleaned_text'] = preprocess_series(df['review'])

    # Feature engineering: TF-IDF
    print('\nFitting TF-IDF vectorizer...')
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1, 2))
    X_tfidf = tfidf.fit_transform(df['cleaned_text'].astype(str))

    # Prepare labels
    y = (df['sentiment'] == 'positive').astype(int).values

    # Train/test split for ML
    X_train_tfidf, X_test_tfidf, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )

    # ML Model: Logistic Regression
    print('\nTraining Logistic Regression (TF-IDF)...')
    ml_model = LogisticRegression(max_iter=1000)
    ml_model.fit(X_train_tfidf, y_train)

    y_pred_ml = ml_model.predict(X_test_tfidf)
    print('\nML Evaluation:')
    print('Accuracy:', accuracy_score(y_test, y_pred_ml))
    print(classification_report(y_test, y_pred_ml, target_names=['negative', 'positive']))
    plot_confusion(y_test, y_pred_ml, OUTPUTS_DIR / 'confusion_ml.png')

    # Save ML model and vectorizer
    with open(MODELS_DIR / 'tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    with open(MODELS_DIR / 'logreg_model.pkl', 'wb') as f:
        pickle.dump(ml_model, f)

    # DL: Tokenization and padding
    print('\nPreparing tokenizer and padded sequences for DL model...')
    NUM_WORDS = 20000
    MAXLEN = 200
    tokenizer, padded = get_tokenizer_and_pad(df['cleaned_text'].tolist(), num_words=NUM_WORDS, maxlen=MAXLEN)

    # Split padded sequences in same stratified manner
    X_train_pad, X_test_pad, y_train_pad, y_test_pad = train_test_split(
        padded, y, test_size=0.2, random_state=42, stratify=y
    )

    # Build DL model
    print('\nBuilding DL model (Embedding + Bi-LSTM)...')
    EMBED_DIM = 100
    model = Sequential([
        Embedding(NUM_WORDS, EMBED_DIM, input_length=MAXLEN),
        Bidirectional(LSTM(128, return_sequences=False)),
        Dropout(0.5),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()

    # Train DL model with early stopping
    print('\nTraining DL model... (this may take a few minutes)')
    es = EarlyStopping(monitor='val_loss', patience=2, restore_best_weights=True)
    history = model.fit(
        X_train_pad, y_train_pad,
        validation_split=0.1,
        epochs=4,
        batch_size=128,
        callbacks=[es],
        verbose=1
    )

    # Evaluate DL
    y_prob_dl = model.predict(X_test_pad).ravel()
    y_pred_dl = (y_prob_dl >= 0.5).astype(int)
    print('\nDL Evaluation:')
    print('Accuracy:', accuracy_score(y_test_pad, y_pred_dl))
    print(classification_report(y_test_pad, y_pred_dl, target_names=['negative', 'positive']))
    plot_confusion(y_test_pad, y_pred_dl, OUTPUTS_DIR / 'confusion_dl.png')
    plot_history(history, OUTPUTS_DIR / 'training_history.png')

    # Save DL model and tokenizer
    model.save(MODELS_DIR / 'dl_model.h5')
    with open(MODELS_DIR / 'tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)

    # Save TF results summary
    with open(OUTPUTS_DIR / 'metrics_summary.txt', 'w') as f:
        f.write('ML Accuracy: ' + str(accuracy_score(y_test, y_pred_ml)) + '\n')
        f.write('DL Accuracy: ' + str(accuracy_score(y_test_pad, y_pred_dl)) + '\n')

    # Visualizations: WordClouds
    print('\nGenerating WordClouds...')
    make_wordclouds(df, OUTPUTS_DIR)

    print('\nAll artifacts saved:')
    print('-', MODELS_DIR)
    print('-', OUTPUTS_DIR)


if __name__ == '__main__':
    main()
