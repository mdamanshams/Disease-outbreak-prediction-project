"""
utils.py
Shared helpers used by every module: paths, feature constants, NLTK setup
and the single text-cleaning function (used for both training and prediction,
so the two can never drift apart).
"""

import os
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

NUMERIC_COLS = ["temperature", "humidity", "rainfall", "wind_speed"]

# Valid input ranges (also enforced by the web form and the API)
FEATURE_RANGES = {
    "temperature": (-10.0, 60.0),
    "humidity": (0.0, 100.0),
    "rainfall": (0.0, 1000.0),
    "wind_speed": (0.0, 200.0),
}

_NLTK_RESOURCES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}


def ensure_nltk_resources():
    """Download required NLTK data only if it is missing."""
    for name, path in _NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_resources()

_STOPWORDS = set(stopwords.words("english"))
_LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    """Lowercase, strip URLs/non-letters, remove stopwords, lemmatize."""
    if not isinstance(text, str) or not text.strip():
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    # After the regex above only letters and spaces remain, so a plain
    # split() is equivalent to word_tokenize() and needs no punkt data.
    tokens = [
        _LEMMATIZER.lemmatize(t)
        for t in text.split()
        if len(t) > 2 and t not in _STOPWORDS
    ]
    return " ".join(tokens)