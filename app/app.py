import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


import streamlit as st
from wordcloud import WordCloud
import matplotlib.pyplot as plt

from core.preprocess import preprocess
from core.topics import nmf_topics
from core.sentiment import sentiment_label
from core.summarize import extractive_summary
from core.report import save_json_report

st.set_page_config(page_title="NarrativeNexus", layout="wide")

st.title("NarrativeNexus — Dynamic Text Analysis")
st.caption("Upload or paste text to discover topics, sentiment, and a concise summary.")

uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
raw = st.text_area("Or paste text here", height=200, placeholder="Paste any article, post, or report...")

col1, col2 = st.columns([1,1])
with col1:
    n_topics = st.slider("Number of Topics", 3, 10, 5, 1)
with col2:
    n_words = st.slider("Keywords per Topic", 5, 15, 8, 1)

if st.button("Analyze", type="primary"):
    if not (uploaded or (raw and raw.strip())):
        st.warning("Please upload or paste some text.")
        st.stop()

    if uploaded is not None:
        text = uploaded.read().decode("utf-8", errors="ignore")
    else:
        text = raw

    cleaned, tokens = preprocess(text)
    topics, doc_topic, model, vec = nmf_topics([cleaned], n_topics=n_topics, n_words=n_words)
    senti = sentiment_label(cleaned)
    summary = extractive_summary(cleaned, sentences_max=3)

    # Word Cloud
    st.subheader("Word Cloud")
    if tokens:
        wc = WordCloud(width=900, height=400).generate(" ".join(tokens))
        fig = plt.figure(figsize=(9,4))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis("off")
        st.pyplot(fig)
    else:
        st.info("No tokens to display in word cloud (text may be too short after preprocessing).")

    # Topics
    st.subheader("Topics")
    for t in topics:
        st.write(f"**Topic {t['topic_id']}** — " + ", ".join(t['keywords']))

    # Sentiment
    st.subheader("Sentiment")
    st.write(f"**Label:** {senti['label']}  |  **Compound Score:** {senti['compound']:.3f}")

    # Summary
    st.subheader("Summary")
    st.write(summary)

    # Report
    path = save_json_report({
        "summary": summary,
        "sentiment": senti,
        "topics": topics
    })
    st.success(f"Saved JSON report → {path}")
