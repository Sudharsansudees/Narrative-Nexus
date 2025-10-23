import re
from sklearn.feature_extraction.text import TfidfVectorizer

def extractive_summary(text: str, sentences_max=3):
    sents = [s.strip() for s in re.split(r'(?<=[.!?])\s+', text) if s.strip()]
    if len(sents) <= sentences_max:
        return " ".join(sents)
    vec = TfidfVectorizer().fit(sents)
    X = vec.transform(sents).toarray()
    scores = X.sum(axis=1)
    top = scores.argsort()[::-1][:sentences_max]
    top_sorted = sorted(top)
    return " ".join(sents[i] for i in top_sorted)
