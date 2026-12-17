from nlp_utils import preprocess

s = "Hi team, I was charged $49.99 twice for order ORD-482913! Not happy."

assert preprocess(s) == [
    "hi", "team", "charge", "moneytoken", "twice",
    "order", "orderidtoken", "not", "happy"
]

assert preprocess(s, method="stem") == [
    "hi", "team", "charg", "moneytoken", "twice",
    "order", "orderidtoken", "not", "happi"
]

assert preprocess("I can't log in") == ["not", "log"]

assert preprocess(
    "Error E-503 on anna7@example.com."
) == ["error", "errorcodetoken", "emailtoken"]

assert preprocess("The packages were delivered") == [
    "package", "deliver"
]

assert preprocess("Running fast", method="none") == [
    "running", "fast"
]

try:
    preprocess("x", method="bogus")
    raise SystemExit("FAIL: invalid method did not raise ValueError")
except ValueError:
    pass

print("All preprocessing tests passed.")
