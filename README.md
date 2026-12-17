# Natural Language Processing: Support-Ticket Triage Pipeline

End-to-end NLP pipeline for customer support ticket classification, entity extraction, sentiment analysis, semantic search and priority assignment.

## Features
- NLTK and spaCy text preprocessing
- 2,000 synthetic support tickets across four categories
- Bag-of-Words, TF-IDF and cosine similarity
- Near-duplicate detection
- Classical machine-learning classification
- Hybrid spaCy NER with EntityRuler and statistical NER
- DistilBERT sentiment analysis
- Sentence-transformer semantic search
- FastAPI single-ticket and batch endpoints
- Docker deployment and validation

## Results
- Accuracy: 0.9789
- Macro-F1: 0.9754
- Semantic search mean hit@5: 1.00
- Hybrid NER F1: 1.00 on synthetic gold data

## Run
Run ./validate_lab.sh to validate the project. Expected: Passed: 7 Failed: 0.

The downloaded sentiment model is excluded from Git because of its size.
