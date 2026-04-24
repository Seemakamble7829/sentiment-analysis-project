"""
preprocess.py
Reusable preprocessing utilities for training and inference.

Provides:
- clean_text(text): single-text cleaning pipeline
- preprocess_series(series): apply cleaning to pandas Series
- get_tokenizer_and_pad(texts, num_words, maxlen): fit tokenizer and return padded sequences

This module keeps preprocessing logic in one place so the same steps are used
at training and inference time.
"""
import re
import html
from typing import List, Tuple

import nltk
from nltk.corpus import stopwords

from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Ensure NLTK resources are available when this module is imported.
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

STOPWORDS = set(stopwords.words('english'))


def clean_text(text: str) -> str:
    """Clean a single text string.

    Steps:
    - convert to str and lowercase
    - unescape HTML entities
    - remove HTML tags
    - remove non-alphanumeric characters (keep spaces)
    - remove stopwords

    Returns cleaned string (tokens joined by space).
    """
    if not isinstance(text, str):
        text = str(text)
    # Lowercase
    text = text.lower()
    # Unescape HTML entities
    text = html.unescape(text)
    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)
    # Remove non-alpha-numeric characters (keep spaces)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Remove stopwords
    tokens = [w for w in text.split() if w not in STOPWORDS]
    return ' '.join(tokens)


def preprocess_series(series) -> List[str]:
    """Apply `clean_text` to a pandas Series-like of texts.

    Returns a list of cleaned strings.
    """
    return [clean_text(x) for x in series]


def get_tokenizer_and_pad(texts: List[str], num_words: int = 20000, maxlen: int = 200) -> Tuple[Tokenizer, any]:
    """Fit a Keras Tokenizer on texts and return (tokenizer, padded_sequences).

    - num_words: top vocabulary size
    - maxlen: sequence max length used for padding/truncation
    """
    tokenizer = Tokenizer(num_words=num_words, oov_token='<OOV>')
    tokenizer.fit_on_texts(texts)
    sequences = tokenizer.texts_to_sequences(texts)
    padded = pad_sequences(sequences, maxlen=maxlen, padding='post', truncating='post')
    return tokenizer, padded
