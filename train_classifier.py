import json
import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score, recall_score

from nlp_utils import preprocess

os.makedirs("models", exist_ok=True)

print("\n===== 1. DIAGNOSE DUPLICATE-TEXT LEAKAGE =====")
raw = pd.read_csv("data/tickets.csv")
tr_raw, te_raw = train_test_split(
    raw, test_size=0.2, stratify=raw["category"], random_state=42
)
leak = te_raw["text"].isin(set(tr_raw["text"])).sum()
print(f"Test rows whose exact text also appears in train: {leak} of {len(te_raw)} ({leak/len(te_raw):.1%})")

print("\n===== 2. REMOVE EXACT DUPLICATES =====")
df = raw.drop_duplicates("text").reset_index(drop=True)
print(f"Unique tickets: {len(df)}")
X = df["text"].astype(str).tolist()
y = df["category"].astype(str).tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            tokenizer=preprocess,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )),
        ("clf", classifier)
    ])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
candidates = {
    "MultinomialNB": MultinomialNB(),
    "LogisticRegression": LogisticRegression(max_iter=2000),
    "LinearSVC": LinearSVC()
}

print("\n===== 3. COMPARE CLASSIFIERS (5-FOLD MACRO-F1) =====")
for name, clf in candidates.items():
    scores = cross_val_score(
        make_pipeline(clf), X_train, y_train,
        cv=cv, scoring="f1_macro", n_jobs=-1
    )
    print(f"{name:20s}: {scores.mean():.4f} ± {scores.std():.4f}")

print("\n===== 4. TUNE LOGISTIC REGRESSION =====")
pipeline = make_pipeline(LogisticRegression(max_iter=2000))
param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "clf__C": [0.5, 2.0, 10.0],
    "clf__class_weight": [None, "balanced"]
}
search = GridSearchCV(
    pipeline, param_grid, cv=cv, scoring="f1_macro",
    n_jobs=-1, refit=True, verbose=1
)
search.fit(X_train, y_train)

best = search.best_estimator_
pred = best.predict(X_test)
labels = sorted(set(y))

print("\nBest parameters:", search.best_params_)
print(f"Best CV macro-F1: {search.best_score_:.4f}")
print(f"Test accuracy:    {accuracy_score(y_test, pred):.4f}")
print(f"Test macro-F1:    {f1_score(y_test, pred, average='macro'):.4f}")

print("\n===== 5. TEST CLASSIFICATION REPORT =====")
print(classification_report(y_test, pred, labels=labels, zero_division=0))
print("Confusion matrix (labels:", labels, ")")
print(confusion_matrix(y_test, pred, labels=labels))

print("\n===== 6. COMPARE ACCOUNT RECALL WITH CLASS WEIGHTS =====")
chosen_ngram = search.best_params_["tfidf__ngram_range"]
chosen_c = search.best_params_["clf__C"]

for weight in [None, "balanced"]:
    comparison = make_pipeline(
        LogisticRegression(max_iter=2000, C=chosen_c, class_weight=weight)
    )
    comparison.set_params(tfidf__ngram_range=chosen_ngram)
    comparison.fit(X_train, y_train)
    comparison_pred = comparison.predict(X_test)
    account_recall = recall_score(
        y_test, comparison_pred, labels=["account"],
        average=None, zero_division=0
    )[0]
    print(f"class_weight={str(weight):8s} account recall: {account_recall:.4f}")

print("\n===== 7. TOP FEATURES PER CATEGORY =====")
vectorizer = best.named_steps["tfidf"]
classifier = best.named_steps["clf"]
feature_names = np.array(vectorizer.get_feature_names_out())

for i, category in enumerate(classifier.classes_):
    top = np.argsort(classifier.coef_[i])[-6:][::-1]
    print(f"{category}: {', '.join(feature_names[top])}")

print("\n===== 8. MISCLASSIFIED EXAMPLES =====")
errors = []
for text, actual, predicted in zip(X_test, y_test, pred):
    if actual != predicted:
        errors.append({
            "text": text,
            "actual": actual,
            "predicted": predicted
        })

print(f"Misclassified: {len(errors)} of {len(y_test)}")
for item in errors[:15]:
    print(f"\nActual: {item['actual']} | Predicted: {item['predicted']}")
    print("Text:", item["text"])

print("\n===== 9. SAVE MODEL AND METRICS =====")
import joblib
joblib.dump(best, "models/ticket_clf.joblib")

metrics = {
    "best_parameters": search.best_params_,
    "cv_macro_f1": float(search.best_score_),
    "test_accuracy": float(accuracy_score(y_test, pred)),
    "test_macro_f1": float(f1_score(y_test, pred, average="macro")),
    "test_size": len(y_test),
    "unique_ticket_count": len(df),
    "misclassified_count": len(errors),
    "misclassified_examples": errors
}
with open("models/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print("Saved models/ticket_clf.joblib")
print("Saved models/metrics.json")

print("\n===== 10. VERIFY SAVED MODEL ON SAMPLE TICKETS =====")
samples = [
    "My order has not arrived and the package is missing.",
    "I was charged twice for my recent purchase.",
    "The app crashes whenever I open the settings screen.",
    "I cannot log in because my password reset does not work."
]
for sample in samples:
    print(f"{best.predict([sample])[0]:10s} | {sample}")

print("\n===== TASK 4 TRAINING COMPLETED =====")
