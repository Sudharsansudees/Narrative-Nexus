from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

def nmf_topics(docs, n_topics=5, n_words=8):
    vec = TfidfVectorizer(min_df=1, max_df=0.95)
    X = vec.fit_transform(docs)
    model = NMF(n_components=n_topics, random_state=42, init="nndsvda", max_iter=400)
    W = model.fit_transform(X)
    H = model.components_
    terms = vec.get_feature_names_out()

    topics = []
    for i, comp in enumerate(H):
        top_idx = comp.argsort()[::-1][:n_words]
        topics.append({
            "topic_id": i,
            "keywords": [terms[j] for j in top_idx],
            "weight": float(W[:, i].mean())
        })
    doc_topic = W.argmax(axis=1)  # dominant topic per doc
    return topics, doc_topic, model, vec
