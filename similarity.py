import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nlp_utils import preprocess

df = pd.read_csv("data/tickets.csv").drop_duplicates("text").reset_index(drop=True)
docs = [" ".join(preprocess(t)) for t in df["text"]]

bow = CountVectorizer()
X_bow = bow.fit_transform(docs)

tfidf = TfidfVectorizer(
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)
X_tfidf = tfidf.fit_transform(docs)


def density(X):
    return X.nnz / (X.shape[0] * X.shape[1])


print(f"Documents after de-duplication: {len(df)}")
print(f"BoW matrix   : {X_bow.shape}, density={density(X_bow):.4f}")
print(f"TF-IDF matrix: {X_tfidf.shape}, density={density(X_tfidf):.4f}")

idf = dict(zip(tfidf.get_feature_names_out(), tfidf.idf_))

print("\nIDF weights (higher = rarer = more discriminative):")
for term in ["order", "not", "crash", "password", "wrong address", "orderidtoken"]:
    print(f"  {term:15s} {idf.get(term, float('nan')):.3f}")


def search(query, k=3):
    q = tfidf.transform([" ".join(preprocess(query))])
    sims = cosine_similarity(q, X_tfidf).ravel()
    top = np.argsort(-sims)[:k]
    return [
        (sims[i], df.loc[i, "category"], df.loc[i, "text"])
        for i in top
    ]


queries = sys.argv[1:] or [
    "package delivered to the wrong address",
    "app keeps crashing after the update",
    "I am still waiting for my purchase to show up at my door",
]

for q in queries:
    print(f"\nQuery: {q}")
    for score, cat, text in search(q):
        print(f"  {score:.3f}  [{cat}]  {text[:80]}")
