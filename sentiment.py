import time
import pandas as pd
from transformers import pipeline

MODEL_ID = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

print("Loading DistilBERT sentiment model...")
clf = pipeline("sentiment-analysis", model=MODEL_ID, device=-1)

samples = [
    "Thank you, the replacement FitBand 5 works perfectly.",
    "This is very frustrating! My order ORD-583920 still has not arrived.",
    "The package for order ORD-120934 was delivered to the wrong address.",
    "I am not unhappy with how quickly you fixed my invoice.",
    "Great, the app crashed again. Just what I needed.",
    "How do I change the email address on my account?"
]

print("\nSample sentiment predictions:")
for text, result in zip(samples, clf(samples, truncation=True)):
    print(f"{result['label']:8s} {result['score']:.3f}  {text}")

df = (
    pd.read_csv("data/tickets.csv")
    .drop_duplicates("text")
    .sample(300, random_state=42)
)

print("\nScoring 300 tickets on CPU...")
start = time.time()
results = clf(df["text"].tolist(), truncation=True, batch_size=16)
elapsed = time.time() - start

df["sentiment"] = [result["label"] for result in results]

print(
    f"\nScored {len(df)} tickets in {elapsed:.1f}s "
    f"({len(df)/elapsed:.1f} tickets/s on CPU)"
)
print("\nShare NEGATIVE per category:")
print(
    df.groupby("category")["sentiment"]
    .apply(lambda values: (values == "NEGATIVE").mean())
    .round(2).to_string()
)

clf.model.save_pretrained("models/sentiment")
clf.tokenizer.save_pretrained("models/sentiment")
print("\nSaved model + tokenizer to models/sentiment")
