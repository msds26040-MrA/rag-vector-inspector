# RAG & Vector Search Inspector

An interactive Retrieval-Augmented Generation (RAG) diagnostic tool built with **Streamlit**, **Scikit-Learn**, **NumPy**, and **Plotly**. It visualizes how document chunking strategies, overlap windows, and retrieval algorithms affect semantic search accuracy and LLM context token budgets.

## Key Capabilities
- **Chunking Strategy Diagnostics:** Compare `Sentence-Aware` splitting against `Fixed Character Window` chunking with real-time overlap redundancy metrics.
- **Multi-Retriever Benchmarking:** Evaluates **Cosine Similarity**, **BM25 Lexical Ranking** (implemented from scratch), and **Euclidean Distance** side-by-side.
- **2D Latent Vector Space Projection:** Projects high-dimensional query and document vectors via Truncated SVD to inspect geometric proximity between user questions and retrieved passages.
- **LLM Context & Cost Estimator:** Calculates Top-K prompt token counts, overlap index overhead, and exact augmented prompt assembly.

## Installation & Local Execution
```bash
git clone [https://github.com/](https://github.com/)<your-username>/rag-vector-inspector.git
cd rag-vector-inspector
pip install -r requirements.txt
streamlit run app.py
