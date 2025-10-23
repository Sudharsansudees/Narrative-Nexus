from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

def nmf_topics(docs, n_topics=5, n_words=8):
    """
    Topic modeling that works for single-doc and small corpora:
    - Single doc: min_df=1, max_df=1.0
    - Multi doc:  min_df=2, max_df=0.95
    - Cap n_components <= min(n_samples, n_features)
    - Fallback to init='random' if 'nndsvda' is not allowed
    """
    n_docs = len(docs)

    # Vectorizer tuned for single vs multi doc
    if n_docs <= 1:
        vec = TfidfVectorizer(min_df=1, max_df=1.0)
    else:
        vec = TfidfVectorizer(min_df=2, max_df=0.95)

    X = vec.fit_transform(docs)
    n_samples, n_features = X.shape

    # If no features after cleaning, return empty topics
    if n_features == 0:
        return [], [0] * n_docs, None, vec

    # NMF constraint: n_components <= min(n_samples, n_features)
    max_components = max(1, min(n_topics, n_features, n_samples))
    init_method = "nndsvda" if max_components <= min(n_samples, n_features) else "random"

    # Try nndsvda first (when allowed); otherwise random
    try:
        model = NMF(n_components=max_components, random_state=42, init=init_method, max_iter=400)
        W = model.fit_transform(X)
    except ValueError:
        # Safety fallback in any edge case
        model = NMF(n_components=max_components, random_state=42, init="random", max_iter=400)
        W = model.fit_transform(X)

    H = model.components_
    terms = vec.get_feature_names_out()

    topics = []
    for i, comp in enumerate(H):
        top_k = min(n_words, comp.size)
        top_idx = comp.argsort()[::-1][:top_k]
        topics.append({
            "topic_id": i,
            "keywords": [terms[j] for j in top_idx],
            "weight": float(W[:, i].mean())
        })

    doc_topic = W.argmax(axis=1) if W.size else [0] * n_docs
    return topics, doc_topic, model, vec
