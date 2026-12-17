import json
from collections import defaultdict

import spacy

DEVICES = ["SmartHub X2", "AeroBuds", "HomeCam Pro", "FitBand 5", "PowerDock"]
LABELS = ["ORDER_ID", "ERROR_CODE", "EMAIL", "DEVICE", "MONEY"]


def build_patterns():
    patterns = [
        {
            "label": "ORDER_ID",
            "pattern": [{"TEXT": {"REGEX": r"(?i)^ORD-\d{6}$"}}]
        },
        {
            "label": "ERROR_CODE",
            "pattern": [{"TEXT": {"REGEX": r"(?i)^E-\d{3}$"}}]
        },
        {
            "label": "EMAIL",
            "pattern": [{"LIKE_EMAIL": True}]
        }
    ]

    for device in DEVICES:
        patterns.append({
            "label": "DEVICE",
            "pattern": [{"LOWER": word.lower()} for word in device.split()]
        })

    return patterns


def build_nlp():
    nlp = spacy.load("en_core_web_sm")
    ruler = nlp.add_pipe("entity_ruler", before="ner")
    ruler.add_patterns(build_patterns())
    return nlp


def norm(label, text):
    value = text.lower().strip()
    if label == "MONEY":
        value = value.replace("$", "").replace(" ", "")
    return value


def evaluate(nlp, records, title):
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    texts = [record["text"] for record in records]

    for record, doc in zip(records, nlp.pipe(texts, batch_size=64)):
        predicted = {
            (ent.label_, norm(ent.label_, ent.text))
            for ent in doc.ents if ent.label_ in LABELS
        }

        gold = {
            (label, norm(label, value))
            for label, values in record["entities"].items()
            for value in values
        }

        for label in LABELS:
            p = {item for item in predicted if item[0] == label}
            g = {item for item in gold if item[0] == label}

            tp[label] += len(p & g)
            fp[label] += len(p - g)
            fn[label] += len(g - p)

    print(f"\n{title}")
    print(f"  {'label':11s} {'P':>6s} {'R':>6s} {'F1':>6s} {'gold':>6s}")

    for label in LABELS:
        precision = tp[label] / (tp[label] + fp[label]) if tp[label] + fp[label] else 0.0
        recall = tp[label] / (tp[label] + fn[label]) if tp[label] + fn[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

        print(
            f"  {label:11s} {precision:6.3f} {recall:6.3f} "
            f"{f1:6.3f} {tp[label] + fn[label]:6d}"
        )


if __name__ == "__main__":
    with open("data/entities.jsonl") as file:
        records = [json.loads(line) for line in file]

    baseline = spacy.load("en_core_web_sm")
    evaluate(baseline, records, "Baseline: en_core_web_sm only")

    nlp = build_nlp()
    evaluate(nlp, records, "Hybrid: EntityRuler + en_core_web_sm")

    print("\nSample extractions:")
    samples = [
        "URGENT: order ORD-583920 arrived damaged and the HomeCam Pro box was crushed. I paid $59.99 on March 3.",
        "after the update on march 3 my smarthub x2 keeps showing error code e-503.",
        "Please delete my account and all personal data linked to grace12@example.com. Worst service ever."
    ]

    for sample in samples:
        print("  ", [(ent.label_, ent.text) for ent in nlp(sample).ents])

    nlp.to_disk("models/ner_pipeline")
    print("\nSaved hybrid pipeline:", nlp.pipe_names)
