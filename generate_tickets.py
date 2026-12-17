#!/usr/bin/env python3
"""Generate a reproducible synthetic support-ticket corpus."""
import csv
import json
import random
from collections import Counter
from pathlib import Path

random.seed(42)
OUT = Path("data")
OUT.mkdir(exist_ok=True)

DEVICES = ["SmartHub X2", "AeroBuds", "HomeCam Pro", "FitBand 5", "PowerDock"]
NAMES = ["anna", "brian", "chen", "divya", "elena", "farid", "grace", "hugo"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

TEMPLATES = {
    "billing": [
        "I was charged {amount} twice for order {order} on {date}. Please fix the invoice.",
        "My credit card was billed {amount} but my subscription plan should be cheaper. Why is the invoice wrong?",
        "Can you explain the extra fee of {amount} on my statement from {date}?",
        "The payment for order {order} failed but {amount} was still taken from my bank account.",
        "I need a refund of {amount} because I cancelled my subscription on {date}.",
        "The billing page shows an error when I try to download my invoice for {date}.",
    ],
    "technical": [
        "The {device} app crashes every time I open the settings screen.",
        "After the update on {date} my {device} keeps showing error code {code}.",
        "I cannot connect my {device} to the wifi network, it times out after a few seconds.",
        "The {device} firmware update failed and now the device will not turn on.",
        "Sync between the mobile app and my {device} stopped working on {date}.",
        "My {device} shows error {code} and the battery drains in one hour.",
    ],
    "shipping": [
        "My order {order} has not arrived yet and the tracking has not changed since {date}.",
        "The package for order {order} was delivered to the wrong address.",
        "The courier says my {device} was delivered but I never received the parcel.",
        "Order {order} arrived damaged and the {device} box was crushed.",
        "When will order {order} ship? I paid {amount} for express delivery.",
    ],
    "account": [
        "I forgot my password and the reset email never arrives.",
        "Please delete my account and all personal data linked to {email}.",
        "I cannot log in because my account is locked after too many attempts.",
        "How do I change the email address on my account from {email}?",
        "The two-factor authentication codes stopped working on my account on {date}.",
    ],
}

COUNTS = {"billing": 600, "technical": 700, "shipping": 450, "account": 250}
OPENERS = ["", "", "Hi team, ", "Hello, ", "Good morning, ", "URGENT: "]
CLOSERS = [
    "", " Thanks in advance!", " Thank you, you are great.", " Regards.",
    " This is very frustrating!", " I am really angry about this.",
    " Worst service ever.", " Please help as soon as possible."
]
GOLD_KEYS = {
    "order": "ORDER_ID", "amount": "MONEY", "device": "DEVICE",
    "code": "ERROR_CODE", "email": "EMAIL"
}
PROTECTED = {w for d in DEVICES for w in d.split()}
LABEL_NOISE = 0.03


def make_slots():
    return {
        "amount": f"${random.randint(5, 400)}.{random.choice(['00', '49', '99'])}",
        "order": f"ORD-{random.randint(100000, 999999)}",
        "date": f"{random.choice(MONTHS)} {random.randint(1, 28)}",
        "device": random.choice(DEVICES),
        "code": f"E-{random.randint(100, 999)}",
        "email": f"{random.choice(NAMES)}{random.randint(1, 99)}@example.com",
    }


def add_typo(text):
    """Swap two adjacent letters in one ordinary word."""
    words = text.split(" ")
    idx = [
        i for i, w in enumerate(words)
        if w.isalpha() and len(w) > 3 and w not in PROTECTED
    ]
    if not idx:
        return text
    i = random.choice(idx)
    w = words[i]
    j = random.randint(0, len(w) - 2)
    words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2:]
    return " ".join(words)


records = []
for category, n in COUNTS.items():
    for _ in range(n):
        tpl = random.choice(TEMPLATES[category])
        slots = make_slots()
        text = random.choice(OPENERS) + tpl.format(**slots) + random.choice(CLOSERS)

        if random.random() < 0.10:
            text = add_typo(text)
        if random.random() < 0.15:
            text = text.lower()

        label = category
        if random.random() < LABEL_NOISE:
            label = random.choice([c for c in COUNTS if c != category])

        ents = {
            lab: [slots[k]]
            for k, lab in GOLD_KEYS.items()
            if "{" + k + "}" in tpl
        }
        records.append((text, label, ents))

random.shuffle(records)

with open(OUT / "tickets.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["ticket_id", "text", "category"])
    for i, (text, label, _) in enumerate(records, 1):
        w.writerow([f"T{i:05d}", text, label])

with open(OUT / "entities.jsonl", "w") as f:
    for i, (text, _, ents) in enumerate(records, 1):
        f.write(json.dumps({
            "ticket_id": f"T{i:05d}",
            "text": text,
            "entities": ents
        }) + "\n")

print(f"Wrote {len(records)} tickets to data/tickets.csv and data/entities.jsonl")
print("Label counts:", dict(Counter(r[1] for r in records)))
