import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

st.set_page_config(
    page_title="RAG & Vector Search Inspector",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; }
    .chunk-card {
        border: 1px solid #d0d7de;
        border-radius: 8px;
        padding: 12px 14px;
        margin-bottom: 10px;
        background-color: #f8fafc;
        color: #0f172a;
    }
    .chunk-top {
        border-left: 5px solid #2563eb;
        background-color: #eff6ff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

SAMPLE_DOCUMENT = """1. Remote Work & Hybrid Schedule Policy
Employees in engineering and data science roles may work remotely up to three days per week. Core collaboration hours are 10:00 AM to 3:00 PM PKT. Any international remote work exceeding 14 consecutive days requires prior approval from People Operations and Information Security.

2. Expense Reimbursement & Hardware Stipend
Full-time staff receive an annual learning and home-office allowance of $600 USD. Receipts must be uploaded to the finance portal within 30 calendar days of purchase. Equipment bought using the stipend remains company property if an employee leaves within 12 months.

3. Data Privacy, LLM Usage & Security Guardrails
Customer personally identifiable information (PII) and production database credentials must never be pasted into public generative AI web interfaces. Approved internal LLM endpoints automatically redact national IDs, emails, and API tokens before inference.

4. Incident Response & SLA Escalation
Severity-1 production outages require acknowledgment within 15 minutes and a root-cause postmortem within 48 hours. On-call engineers receive compensatory time off for weekend incident response."""

st.title("RAG & Vector Search Inspector")
st.caption(
    "Diagnostic sandbox for Retrieval-Augmented Generation (RAG): inspect document chunking, "
    "compare Dense Vector vs. BM25 Keyword retrieval, and visualize query-chunk geometry."
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("1. Chunking Strategy")
    split_mode = st.selectbox("Splitting Method", ["Sentence-Aware", "Fixed Character Window"])
    chunk_size = st.slider("Chunk Size (characters)", 120, 450, 220, step=20)
    chunk_overlap = st.slider("Chunk Overlap (characters)", 0, 120, 40, step=10)

    st.header("2. Retrieval & Ranking")
    retriever_mode = st.selectbox(
        "Primary Scoring Metric",
        ["Cosine Similarity (Dense TF-IDF)", "BM25 Lexical Ranking", "Euclidean Distance"],
    )
    top_k = st.slider("Top-K Chunks to Retrieve", 1, 5, 2)
    ngram_max = st.selectbox("N-Gram Semantic Window", [1, 2], index=1, format_func=lambda x: f"1 to {x}-grams")

    st.header("3. Context Budget")
    cost_per_1k = st.number_input("LLM Input Cost ($ / 1K tokens)", value=0.0015, format="%.4f", step=0.0005)


# --- Chunking Functions ---
def chunk_document(text: str, mode: str, size: int, overlap: int):
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []

    overlap = min(overlap, size - 20)
    chunks = []

    if mode == "Fixed Character Window":
        step = max(1, size - overlap)
        for idx, start in enumerate(range(0, len(text), step)):
            piece = text[start : start + size].strip()
            if piece:
                chunks.append({"id": f"Chunk {idx + 1}", "text": piece, "start": start, "end": start + len(piece)})
            if start + size >= len(text):
                break
    else:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
        current = ""
        cursor = 0
        idx = 1
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(current) + len(sent) + 1 <= size or not current:
                current = f"{current} {sent}".strip()
            else:
                chunks.append({"id": f"Chunk {idx}", "text": current, "start": cursor, "end": cursor + len(current)})
                idx += 1
                tail = current[-overlap:] if overlap > 0 else ""
                cursor += max(1, len(current) - len(tail))
                current = f"{tail} {sent}".strip()
        if current:
            chunks.append({"id": f"Chunk {idx}", "text": current, "start": cursor, "end": cursor + len(current)})

    return chunks


# --- BM25 Implementation from Scratch ---
def compute_bm25_scores(corpus_texts, query_text, k1=1.5, b=0.75):
    tokenized_docs = [re.findall(r"\w+", doc.lower()) for doc in corpus_texts]
    query_tokens = re.findall(r"\w+", query_text.lower())
    n_docs = len(tokenized_docs)
    avgdl = np.mean([len(d) for d in tokenized_docs]) if n_docs > 0 else 1.0

    scores = np.zeros(n_docs)
    for term in query_tokens:
        df = sum(1 for doc in tokenized_docs if term in doc)
        if df == 0:
            continue
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        for i, doc in enumerate(tokenized_docs):
            tf = doc.count(term)
            denom = tf + k1 * (1 - b + b * (len(doc) / avgdl))
            scores[i] += idf * ((tf * (k1 + 1)) / (denom + 1e-9))
    return scores


# --- Main Input Area ---
input_col, query_col = st.columns([1.35, 1])

with input_col:
    doc_text = st.text_area(
        "Knowledge Base Document (Paste any policy, article, or lecture notes)",
        value=SAMPLE_DOCUMENT,
        height=210,
    )

with query_col:
    user_query = st.text_input(
        "Test Search Query",
        value="Can I paste customer emails into ChatGPT or public AI tools?",
    )
    st.markdown("**Try these diagnostic queries:**")
    preset_cols = st.columns(2)
    if preset_cols[0].button("Query: Laptop stipend rules", use_container_width=True):
        user_query = "How much money do we get for home office equipment and when do receipts expire?"
    if preset_cols[1].button("Query: Weekend outage SLA", use_container_width=True):
        user_query = "How fast must on-call engineers respond to a critical severity 1 crash?"

chunks = chunk_document(doc_text, split_mode, chunk_size, chunk_overlap)

if len(chunks) < 2 or not user_query.strip():
    st.warning("Please provide a longer document (producing at least 2 chunks) and a non-empty query.")
    st.stop()

chunk_texts = [c["text"] for c in chunks]

# --- Vectorization & Scoring ---
vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, ngram_max), sublinear_tf=True)
all_vectors = vectorizer.fit_transform(chunk_texts + [user_query])
doc_vecs = all_vectors[:-1]
query_vec = all_vectors[-1]

cos_scores = cosine_similarity(query_vec, doc_vecs).ravel()
euc_dists = euclidean_distances(query_vec, doc_vecs).ravel()
euc_sim_scores = 1.0 / (1.0 + euc_dists)
bm25_raw = compute_bm25_scores(chunk_texts, user_query)
bm25_norm = bm25_raw / (bm25_raw.max() + 1e-9) if bm25_raw.max() > 0 else bm25_raw

if retriever_mode == "Cosine Similarity (Dense TF-IDF)":
    active_scores = cos_scores
elif retriever_mode == "BM25 Lexical Ranking":
    active_scores = bm25_norm
else:
    active_scores = euc_sim_scores

ranked_indices = np.argsort(active_scores)[::-1]
top_indices = set(ranked_indices[:top_k])

# --- KPI Strip ---
total_raw_chars = len(doc_text.strip())
total_indexed_chars = sum(len(c["text"]) for c in chunks)
redundancy_pct = max(0.0, ((total_indexed_chars - total_raw_chars) / max(1, total_raw_chars)) * 100)
retrieved_tokens = int(sum(len(chunks[i]["text"].split()) * 1.33 for i in ranked_indices[:top_k]))
est_cost = (retrieved_tokens / 1000.0) * cost_per_1k

m1, m2, m3, m4 = st.columns(4)
m1.metric("Total Indexed Chunks", f"{len(chunks)}")
m2.metric("Index Overlap Overhead", f"+{redundancy_pct:.1f}%")
m3.metric(f"Top-{top_k} Context Tokens", f"~{retrieved_tokens} tok")
m4.metric("Est. Prompt Retrieval Cost", f"${est_cost:.5f}")

st.divider()

# --- Middle Row: Retrieved Chunks vs. 2D Vector Space ---
left_panel, right_panel = st.columns([1.15, 1])

with left_panel:
    st.subheader(f"Ranked Retrieval Results ({retriever_mode})")
    for rank, idx in enumerate(ranked_indices, start=1):
        c = chunks[idx]
        is_top = idx in top_indices
        badge = "RETRIEVED FOR LLM CONTEXT" if is_top else "Below Top-K Cutoff"
        card_class = "chunk-card chunk-top" if is_top else "chunk-card"
        st.markdown(
            f"""
            <div class="{card_class}">
                <div style="display:flex; justify-content:space-between; font-size:0.85rem; margin-bottom:4px;">
                    <strong>Rank #{rank} — {c['id']} ({len(c['text'])} chars)</strong>
                    <span><strong>Score: {active_scores[idx]:.3f}</strong> | {badge}</span>
                </div>
                <div style="font-size:0.92rem; line-height:1.45;">{c['text']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_panel:
    st.subheader("2D Vector Embedding Projection (SVD)")
    dense_matrix = all_vectors.toarray()
    n_components = min(2, dense_matrix.shape[1], dense_matrix.shape[0] - 1)
    if n_components == 2:
        coords = TruncatedSVD(n_components=2, random_state=42).fit_transform(dense_matrix)
    else:
        coords = np.column_stack([np.arange(len(dense_matrix)), np.zeros(len(dense_matrix))])

    chunk_coords = coords[:-1]
    query_coord = coords[-1]

    fig_space = go.Figure()
    non_top = [i for i in range(len(chunks)) if i not in top_indices]
    top_list = list(top_indices)

    if non_top:
        fig_space.add_trace(
            go.Scatter(
                x=chunk_coords[non_top, 0],
                y=chunk_coords[non_top, 1],
                mode="markers+text",
                text=[chunks[i]["id"] for i in non_top],
                textposition="top center",
                name="Unselected Chunks",
                marker=dict(size=11, color="#94a3b8", line=dict(width=1, color="#334155")),
            )
        )

    fig_space.add_trace(
        go.Scatter(
            x=chunk_coords[top_list, 0],
            y=chunk_coords[top_list, 1],
            mode="markers+text",
            text=[chunks[i]["id"] for i in top_list],
            textposition="top center",
            name=f"Top-{top_k} Retrieved",
            marker=dict(size=14, color="#2563eb", line=dict(width=1.5, color="white")),
        )
    )

    fig_space.add_trace(
        go.Scatter(
            x=[query_coord[0]],
            y=[query_coord[1]],
            mode="markers+text",
            text=["USER QUERY"],
            textposition="bottom center",
            name="Query Vector",
            marker=dict(symbol="star", size=18, color="#dc2626", line=dict(width=1.2, color="black")),
        )
    )

    fig_space.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Latent Semantic Dimension 1",
        yaxis_title="Latent Semantic Dimension 2",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_space, use_container_width=True)

    # Side-by-side Retriever Benchmark Table
    st.subheader("Cross-Retriever Score Comparison")
    comp_df = pd.DataFrame(
        {
            "Chunk": [c["id"] for c in chunks],
            "Cosine Sim": np.round(cos_scores, 3),
            "BM25 (Norm)": np.round(bm25_norm, 3),
            "Euclidean Sim": np.round(euc_sim_scores, 3),
        }
    ).sort_values(by="Cosine Sim", ascending=False)
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

# --- Assembled LLM Prompt Preview ---
with st.expander("Inspect Final Augmented Prompt Sent to LLM"):
    context_block = "\n\n".join([f"[{chunks[i]['id']}]: {chunks[i]['text']}" for i in ranked_indices[:top_k]])
    st.code(
        f"SYSTEM: Answer the user strictly using the retrieved context below.\n\n"
        f"CONTEXT:\n{context_block}\n\n"
        f"USER QUESTION: {user_query}",
        language="text",
    )
