"""Shared text preprocessing for the ticket-triage lab."""
import re

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

PLACEHOLDERS = [
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
     " EMAILTOKEN "),
    (re.compile(r"\bORD-\d{6}\b", re.IGNORECASE),
     " ORDERIDTOKEN "),
    (re.compile(r"\bE-\d{3}\b", re.IGNORECASE),
     " ERRORCODETOKEN "),
    (re.compile(r"\$\d+(?:\.\d{2})?"),
     " MONEYTOKEN "),
]

CONTRACTIONS = {
    "n't": "not",
    "ca": "can",
    "wo": "will",
}

KEEP = {"not", "no", "nor"}
STOPWORDS = set(stopwords.words("english")) - KEEP

_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()


def normalize(text: str) -> str:
    """Replace business entities with placeholders, then lowercase."""
    for pattern, replacement in PLACEHOLDERS:
        text = pattern.sub(replacement, text)
    return text.lower()


def preprocess(text: str, method: str = "lemma") -> list:
    """Return normalized tokens using lemma, stem, or none."""
    if method not in {"lemma", "stem", "none"}:
        raise ValueError("method must be 'lemma', 'stem', or 'none'")

    tokens = word_tokenize(normalize(text))

    mapped = [CONTRACTIONS.get(token, token) for token in tokens]

    tokens = [
        token for token in mapped
        if token.isalnum() and token not in STOPWORDS
    ]

    if method == "lemma":
        tokens = [
            _lemmatizer.lemmatize(
                _lemmatizer.lemmatize(token, pos="v"), pos="n"
            )
            for token in tokens
        ]
    elif method == "stem":
        tokens = [_stemmer.stem(token) for token in tokens]

    return tokens
