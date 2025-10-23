import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_nltk_ready = False
def _prep_nltk():
    global _nltk_ready
    if _nltk_ready:
        return
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    _nltk_ready = True

def clean_text(text: str) -> str:
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'[^A-Za-z0-9.,;:!?\'\"()\-\s]', ' ', text)
    return text.strip()

def normalize_tokens(tokens):
    _prep_nltk()
    stop = set(stopwords.words('english'))
    lem  = WordNetLemmatizer()
    out = []
    for t in tokens:
        t = t.lower()
        if t in stop or len(t) < 2:
            continue
        out.append(lem.lemmatize(t))
    return out

def tokenize(text: str):
    _prep_nltk()
    return nltk.word_tokenize(text)

def preprocess(text: str):
    txt = clean_text(text)
    toks = tokenize(txt)
    toks = normalize_tokens(toks)
    return txt, toks
