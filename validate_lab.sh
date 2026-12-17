#!/usr/bin/env bash
cd ~/nlp-lab || exit 1
source .venv/bin/activate
PASS=0
FAIL=0

run_check () {
  local name="$1"; shift
  if "$@" > /tmp/nlp_check.out 2>&1; then
    echo "PASS  $name"
    PASS=$((PASS+1))
  else
    echo "FAIL  $name"
    tail -3 /tmp/nlp_check.out | sed 's/^/        /'
    FAIL=$((FAIL+1))
  fi
}

t1 () { python test_nlp_utils.py; }

t2 () {
python - <<'PY'
import pandas as pd
df = pd.read_csv("data/tickets.csv")
assert len(df) == 2000
assert set(df.category) == {"account", "billing", "shipping", "technical"}
assert sum(1 for _ in open("data/entities.jsonl")) == 2000
PY
}

t3 () {
python similarity.py "my order arrived damaged and the box was crushed" |
tail -3 | grep -c "\[shipping\]" | grep -qE "^[23]$"
}

t4 () {
python - <<'PY'
import json, joblib
m = joblib.load("models/ticket_clf.joblib")
assert json.load(open("models/metrics.json"))["macro_f1"] >= 0.85
assert m.predict(["My package never arrived and tracking is stuck"])[0] == "shipping"
PY
}

t5 () {
python - <<'PY'
import spacy
nlp = spacy.load("models/ner_pipeline")
assert nlp.pipe_names.index("entity_ruler") < nlp.pipe_names.index("ner")
labels = {e.label_ for e in nlp("order ord-123456 for my fitband 5 shows E-777, mail hugo3@example.com").ents}
assert {"ORDER_ID", "DEVICE", "ERROR_CODE", "EMAIL"} <= labels, labels
PY
}

t6 () {
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python - <<'PY'
import numpy as np
from transformers import pipeline
p = pipeline("sentiment-analysis", model="models/sentiment", device=-1)
assert p("This is very frustrating!")[0]["label"] == "NEGATIVE"
e = np.load("data/embeddings.npy")
assert e.shape[1] == 384
PY
}

t7 () {
  curl -sf localhost:8080/health | jq -e '.status=="ok"' >/dev/null &&
  curl -s -X POST localhost:8080/analyze \
    -H "Content-Type: application/json" \
    -d '{"text":"urgent: the package for order ord-654321 was delivered to the wrong address"}' |
    jq -e '.category=="shipping" and .priority=="high"' >/dev/null &&
  [ "$(curl -s -o /dev/null -w '%{http_code}' \
    -X POST localhost:8080/analyze \
    -H 'Content-Type: application/json' \
    -d '{"text":"x"}')" = "422" ]
}

run_check "Task 1: preprocessing module passes unit tests" t1
run_check "Task 2: corpus and gold entities generated" t2
run_check "Task 3: TF-IDF similarity search works" t3
run_check "Task 4: classifier saved, macro-F1 >= 0.85" t4
run_check "Task 5: hybrid NER pipeline saved and correct" t5
run_check "Task 6: offline sentiment + embeddings exist" t6
run_check "Task 7: containerized API healthy and valid" t7

echo "----------------------------------------"
echo "Passed: $PASS  Failed: $FAIL"
[ "$FAIL" -eq 0 ]
