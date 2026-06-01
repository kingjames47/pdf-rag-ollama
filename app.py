import streamlit as st
import os
import time
import hashlib
from utils.pdf_processor import extract_text_from_pdf, chunk_text
from utils.vector_store import VectorStore
from utils.ollama_client import OllamaClient, get_available_models
from utils.config import APP_CONFIG

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PDF RAG Chatbot",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #1a1d27 !important; border-right: 1px solid rgba(255,255,255,0.08); }
[data-testid="stSidebar"] * { color: #e8e9f0 !important; }

h1, h2, h3 { color: #e8e9f0 !important; }

.user-bubble {
    background: rgba(108,99,255,0.15);
    border: 1px solid rgba(108,99,255,0.35);
    border-radius: 14px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e8e9f0;
}
.ai-bubble {
    background: #1a1d27;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 12px 16px;
    margin: 8px 0;
    color: #e8e9f0;
}
.source-chip {
    display: inline-block;
    background: rgba(52,211,153,0.12);
    border: 1px solid rgba(52,211,153,0.3);
    color: #34d399;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 12px;
    margin: 2px 3px;
}
.stat-card {
    background: #22263a;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px;
    padding: 12px;
    text-align: center;
}
.stat-val { font-size: 28px; font-weight: 700; color: #a78bfa; }
.stat-lbl { font-size: 11px; color: #7c7f96; text-transform: uppercase; letter-spacing: 0.5px; }
.welcome-box {
    background: #1a1d27;
    border: 1px solid rgba(108,99,255,0.3);
    border-radius: 16px;
    padding: 32px;
    text-align: center;
    margin: 48px auto;
    max-width: 560px;
}
.chunk-meta { font-size: 11px; color: #7c7f96; margin-top: 6px; }
.reindex-warning {
    background: rgba(251,191,36,0.1);
    border: 1px solid rgba(251,191,36,0.35);
    border-radius: 8px;
    padding: 8px 12px;
    color: #fbbf24;
    font-size: 12px;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ──────────────────────────────────────────────────────────────────
def file_hash(uploaded_file) -> str:
    """SHA-256 hash of the file bytes — used to detect duplicates."""
    uploaded_file.seek(0)
    h = hashlib.sha256(uploaded_file.read()).hexdigest()
    uploaded_file.seek(0)
    return h


# ── Session state init ───────────────────────────────────────────────────────
def init_session():
    defaults = {
        "messages": [],           # [{role, content, sources?, scores?}]
        "vector_store": None,
        "processed_files": [],    # display names of indexed PDFs
        "indexed_hashes": set(),  # SHA-256 hashes to prevent duplicates
        "total_chunks": 0,
        "ollama_client": None,
        "selected_model": None,
        # RAG settings snapshot at index time (for change detection)
        "indexed_chunk_size": APP_CONFIG["chunk_size"],
        "indexed_chunk_overlap": APP_CONFIG["chunk_overlap"],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## PDF RAG Chatbot")
    st.divider()

    # PDF Upload
    st.markdown("### Upload PDFs")
    uploaded_files = st.file_uploader(
        "PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        # Filter: only files not already indexed (by hash)
        new_files = []
        for f in uploaded_files:
            h = file_hash(f)
            if h not in st.session_state.indexed_hashes:
                new_files.append((f, h))

        if new_files:
            if st.button("Process & Index", use_container_width=True, type="primary"):
                if st.session_state.vector_store is None:
                    st.session_state.vector_store = VectorStore()

                # Read current slider values
                cs = st.session_state.get("_chunk_size", APP_CONFIG["chunk_size"])
                co = st.session_state.get("_chunk_overlap", APP_CONFIG["chunk_overlap"])

                progress = st.progress(0, text="Starting...")
                total = len(new_files)

                for i, (file, fhash) in enumerate(new_files):
                    progress.progress(i / total, text=f"Reading {file.name}...")
                    raw_text = extract_text_from_pdf(file)

                    progress.progress(i / total + 0.3 / total, text=f"Chunking {file.name}...")
                    chunks = chunk_text(raw_text, file.name, chunk_size=cs, overlap=co)

                    progress.progress(i / total + 0.6 / total, text=f"Indexing {file.name}...")
                    st.session_state.vector_store.add_documents(chunks, file.name)

                    st.session_state.processed_files.append(file.name)
                    st.session_state.indexed_hashes.add(fhash)
                    st.session_state.total_chunks += len(chunks)

                # Snapshot the settings used for this index run
                st.session_state.indexed_chunk_size = cs
                st.session_state.indexed_chunk_overlap = co

                progress.progress(1.0, text="Done!")
                time.sleep(0.6)
                progress.empty()
                st.rerun()
        else:
            st.caption("All uploaded PDFs are already indexed.")

    # Indexed doc list
    if st.session_state.processed_files:
        st.divider()
        st.markdown("### Indexed Documents")
        for fname in st.session_state.processed_files:
            st.markdown(f"<small>📄 {fname}</small>", unsafe_allow_html=True)

        if st.button("Clear All", use_container_width=True):
            st.session_state.vector_store = None
            st.session_state.processed_files = []
            st.session_state.indexed_hashes = set()
            st.session_state.total_chunks = 0
            st.session_state.messages = []
            st.rerun()

    st.divider()

    # Ollama model selector
    st.markdown("### Model")
    available_models = get_available_models()
    if not available_models:
        st.error("Ollama not running.\n\nStart it with:\n```\nollama serve\n```")
        st.stop()
    else:
        selected_model = st.selectbox(
            "Model",
            available_models,
            index=0,
            label_visibility="collapsed",
        )
        if selected_model != st.session_state.selected_model:
            st.session_state.selected_model = selected_model
            st.session_state.ollama_client = OllamaClient(model=selected_model)

    st.divider()

    # RAG settings
    st.markdown("### RAG Settings")
    chunk_size    = st.slider("Chunk size (words)",  100, 500, APP_CONFIG["chunk_size"],    50,   label_visibility="visible", key="_chunk_size")
    chunk_overlap = st.slider("Overlap (words)",       0, 100, APP_CONFIG["chunk_overlap"],  10,   label_visibility="visible", key="_chunk_overlap")
    top_k         = st.slider("Top-K chunks",          1,  10, APP_CONFIG["top_k"],                label_visibility="visible", key="_top_k")
    temperature   = st.slider("Temperature",         0.0, 1.0, APP_CONFIG["temperature"],  0.05,   label_visibility="visible", key="_temperature", format="%.2f")

    # Warn if chunk settings changed after indexing
    if st.session_state.processed_files:
        cs_changed = chunk_size    != st.session_state.indexed_chunk_size
        co_changed = chunk_overlap != st.session_state.indexed_chunk_overlap
        if cs_changed or co_changed:
            st.markdown(
                '<div class="reindex-warning">⚠️ Chunk settings changed. '
                'Re-upload PDFs and click <strong>Process & Index</strong> '
                'to apply the new settings.</div>',
                unsafe_allow_html=True,
            )

    # Stats
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""<div class="stat-card">
            <div class="stat-val">{st.session_state.total_chunks}</div>
            <div class="stat-lbl">Chunks</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="stat-card">
            <div class="stat-val">{len(st.session_state.processed_files)}</div>
            <div class="stat-lbl">Docs</div>
        </div>""", unsafe_allow_html=True)


# ── Main Chat Area ───────────────────────────────────────────────────────────
st.markdown("## Chat with your PDFs")

ready = st.session_state.vector_store is not None and st.session_state.processed_files

if not ready:
    st.markdown("""
    <div class="welcome-box">
        <h2 style="color:#e8e9f0">Ask your documents anything</h2>
        <p style="color:#7c7f96;line-height:1.6">
            Upload PDFs in the sidebar, click <strong>Process &amp; Index</strong>,
            then start chatting. All processing runs locally via Ollama — no data leaves your machine.
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    # Display chat history
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            st.markdown(f"""<div class="user-bubble"><strong>You:</strong><br>{msg["content"]}</div>""", unsafe_allow_html=True)
        else:
            sources_html = ""
            if msg.get("sources"):
                chips = "".join(f'<span class="source-chip">{s}</span>' for s in msg["sources"])
                scores = msg.get("scores", [])
                score_str = ", ".join(f"{s:.1%}" for s in scores)
                sources_html = f"""<div style="margin-top:10px;padding-top:10px;border-top:1px solid rgba(255,255,255,0.08)">
                    <small style="color:#7c7f96;text-transform:uppercase;letter-spacing:0.5px">Sources</small><br>
                    {chips}
                    <div class="chunk-meta">Similarity: {score_str}</div>
                </div>"""
            st.markdown(f"""<div class="ai-bubble"><strong>Assistant:</strong><br>{msg["content"]}{sources_html}</div>""", unsafe_allow_html=True)

    # Suggestion chips (only when no messages yet)
    if not st.session_state.messages:
        st.markdown("<br>", unsafe_allow_html=True)
        suggestions = [
            "What is this document about?",
            "Summarize the key findings",
            "What are the main conclusions?",
            "List all important facts or numbers",
        ]
        cols = st.columns(len(suggestions))
        for col, sug in zip(cols, suggestions):
            if col.button(sug, use_container_width=True):
                st.session_state._pending_query = sug
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)
    query = st.chat_input("Ask a question about your documents…", disabled=not ready)

    # Handle suggestion click
    if hasattr(st.session_state, "_pending_query"):
        query = st.session_state._pending_query
        del st.session_state._pending_query

    if query:
        st.session_state.messages.append({"role": "user", "content": query})

        # Retrieve
        with st.spinner("Retrieving relevant chunks..."):
            results = st.session_state.vector_store.search(query, top_k=top_k)

        if not results:
            answer = "I couldn't find relevant information in the uploaded documents for your query."
            st.session_state.messages.append({"role": "assistant", "content": answer, "sources": [], "scores": []})
        else:
            context = "\n\n---\n\n".join(
                f"[Chunk {i+1} from \"{r['doc_name']}\"]\n{r['text']}"
                for i, r in enumerate(results)
            )
            source_names = list(dict.fromkeys(r["doc_name"] for r in results))
            scores = [r["score"] for r in results]

            system_prompt = (
                "You are a precise document Q&A assistant. "
                "Answer questions ONLY based on the retrieved document chunks provided. "
                "If the answer is not present in the context, clearly say so. "
                "Be concise, factual, and cite which document contains the information."
            )

            # Build multi-turn conversation history for context
            history_text = ""
            if len(st.session_state.messages) > 1:
                history_lines = []
                for m in st.session_state.messages[:-1]:  # exclude current user message
                    role_label = "User" if m["role"] == "user" else "Assistant"
                    history_lines.append(f"{role_label}: {m['content']}")
                history_text = "\n".join(history_lines[-10:])  # cap at last 5 turns

            user_prompt = (
                f"{('Previous conversation:\n' + history_text + chr(10) + chr(10)) if history_text else ''}"
                f"User Question: {query}\n\n"
                f"Retrieved Context (top {top_k} chunks):\n\n{context}\n\n"
                "Answer based strictly on the above context:"
            )

            # Stream the response
            st.markdown('<div class="ai-bubble"><strong>Assistant:</strong><br>', unsafe_allow_html=True)
            response_placeholder = st.empty()
            full_response = ""

            for token in st.session_state.ollama_client.stream_generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
            ):
                full_response += token
                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

            # Sources footer
            if source_names:
                chips = "".join(f'<span class="source-chip">{s}</span>' for s in source_names)
                score_str = ", ".join(f"{s:.1%}" for s in scores)
                st.markdown(f"""<div style="margin-top:6px;padding-top:8px;border-top:1px solid rgba(255,255,255,0.08)">
                    <small style="color:#7c7f96;text-transform:uppercase;letter-spacing:0.5px">Sources</small><br>
                    {chips}
                    <div class="chunk-meta">Similarity: {score_str}</div>
                </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "sources": source_names,
                "scores": scores,
            })

        st.rerun()
