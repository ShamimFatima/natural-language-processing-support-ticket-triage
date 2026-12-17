import json
import time

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

from nlp_utils import preprocess

df = pd.read_csv("data/tickets.csv").drop_duplicates("text").reset_index(drop=True)
texts = df["text"].tolist()
y = df["category"].values

print("Loading MiniLM sentence-transformer...")
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
)

t0 = time.time()
emb = model.encode(
    texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True
)
print(f"Encoded {len(texts)} tickets -> {emb.shape} in {time.time() - t0:.1f}s")
np.save("data/embeddings.npy", emb)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
X = tfidf.fit_transform([" ".join(preprocess(t)) for t in texts])

QUERIES = [
    ("I am still waiting for my purchase to show up at my door", "shipping"),
    ("you took money from me two times", "billing"),
    ("the gadget freezes and reboots by itself", "technical"),
    ("I would like to close my profile and erase my information", "account"),
]

K = 5
hits = {"tfidf": [], "embed": []}

for q, expected in QUERIES:
    s_t = cosine_similarity(
        tfidf.transform([" ".join(preprocess(q))]), X
    ).ravel()
    q_emb = model.encode([q], normalize_embeddings=True)[0]
    s_e = emb @ q_emb

    print(f"\nQuery ({expected}): {q}")
    for name, scores in [("tfidf", s_t), ("embed", s_e)]:
        top = np.argsort(-scores)[:K]
        rate = float(np.mean(y[top] == expected))
        hits[name].append(rate)
        print(
            f"  {name:5s} hit@{K}={rate:.2f} "
            f"top1 {scores[top[0]]:.3f} [{y[top[0]]}] "
            f"{texts[top[0]][:60]}"
        )

print(
    f"\nMean hit@{K}: TF-IDF={np.mean(hits['tfidf']):.2f} "
    f"embeddings={np.mean(hits['embed']):.2f}"
)

idx_tr, idx_te = train_test_split(
    np.arange(len(df)), test_size=0.2, stratify=y, random_state=42
)
lr = LogisticRegression(max_iter=2000).fit(emb[idx_tr], y[idx_tr])
f1_emb = f1_score(y[idx_te], lr.predict(emb[idx_te]), average="macro")

with open("models/metrics.json") as f:
    metrics = json.load(f)
f1_tfidf = metrics.get("macro_f1", metrics.get("test_macro_f1"))
if f1_tfidf is None:
    raise KeyError("Neither macro_f1 nor test_macro_f1 exists in metrics.json")

print(
    f"\nTest macro-F1  TF-IDF+LR (Task 4): {f1_tfidf:.3f} "
    f"MiniLM embeddings+LR: {f1_emb:.3f}"
)
