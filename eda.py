from collections import Counter

import pandas as pd
from nltk.util import ngrams

from nlp_utils import preprocess

df = pd.read_csv("data/tickets.csv")

print("Shape:", df.shape)
print("\nClass distribution:")
print(df["category"].value_counts().to_string())

df["n_chars"] = df["text"].str.len()
df["tokens"] = df["text"].apply(preprocess)
df["n_tokens"] = df["tokens"].apply(len)

print("\nMean length per class (characters / tokens after preprocessing):")
print(df.groupby("category")[["n_chars", "n_tokens"]].mean().round(1).to_string())

print(f"\nExact duplicate texts: {df['text'].duplicated().sum()}")
conflict = df.groupby("text")["category"].nunique()
print(f"Distinct texts with conflicting labels: {(conflict > 1).sum()}")

print("\nTop 8 unigrams per class:")
for cat, grp in df.groupby("category"):
    c = Counter(t for toks in grp["tokens"] for t in toks)
    print(f"  {cat:10s}", ", ".join(w for w, _ in c.most_common(8)))

print("\nTop 10 bigrams overall:")
bg = Counter(b for toks in df["tokens"] for b in ngrams(toks, 2))
for (a, b), n in bg.most_common(10):
    print(f"  {a} {b}: {n}")

vocab = Counter(t for toks in df["tokens"] for t in toks)
hapax = sum(1 for v in vocab.values() if v == 1)
print(f"\nVocabulary size: {len(vocab)} | hapax legomena (frequency 1): {hapax}")
print("Sample hapax:", [w for w, n in vocab.items() if n == 1][:10])
