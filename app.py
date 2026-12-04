# with feedback logging
import streamlit as st
import time
import os
import json
import shutil
import tempfile
from datetime import datetime
import pymupdf  # PyMuPDF for rendering exact PDF pages
import chromadb

# =====================================================================
# TEAM BACKEND MODULES
# =====================================================================
from ingestion import process_and_index_pdfs, reset_chromadb
from rag_engine import query_rag_system

# Feedback log file path
FEEDBACK_FILE = os.path.join("data", "feedback.jsonl")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aero_docs"

# =====================================================================
# BILINGUAL UI DICTIONARY (EN / FR)
# =====================================================================
TEXTS = {
    "EN": {
        "subtitle": "Offline Aeronautical RAG System • CUDA Accelerated",
        "upload_header": "📂 Knowledge Base Ingestion",
        "upload_label": "Drop aeronautical PDFs here (max 2 GB)",
        "index_btn": "⚡ Index into ChromaDB",
        "indexing_spinner": "Saving in session & extracting vectors on GPU...",
        "index_success": "Indexed in **{:.2f}s**",
        "active_docs_header": "📚 Active Manuals",
        "select_docs_label": "Scope for Q&A & Cross-Checking:",
        "no_manuals_info": "No manuals indexed yet. Upload PDFs above to begin.",
        "reset_btn": "🔄 Reset Entire Session",
        "kpi_docs": "Active Manuals",
        "kpi_latency": "Last Query Time",
        "welcome_title": "Technical Documentation Assistant",
        "welcome_desc": "Ask technical questions, cross-check revisions, or click on citations to inspect the exact manual page.",
        "quick_prompts_label": "💡 Quick Test Scenarios (Click to run):",
        "quick_prompts": [
            "What is the nominal hydraulic pressure before engine start?",
            "Cross-check bypass valve position across all active manuals.",
            "What is the weather forecast in Paris tomorrow? (Hallucination Test)"
        ],
        "chat_placeholder": "Ask a technical question or cross-check selected manuals...",
        "no_doc_warning": "⚠️ Please upload and select at least one manual in the sidebar to start querying.",
        "query_spinner": "Searching ChromaDB vectors & synthesizing answer...",
        "metrics": "⏱️ Latency: {:.2f}s  •  📑 Manuals queried: {}",
        "sources_expander": "🔍 Verified Sources & Direct Links ({} extracts found)",
        "open_page_btn": "📖 Open {} at Page {}",
        "viewer_title": "📄 Manual Inspector: {} — Page {} of {}",
        "close_viewer": "✖️ Close Manual Viewer",
        "download_pdf": "⬇️ Download Full Manual",
        "file_not_found": "⚠️ Session PDF file not found. Please re-upload it in the sidebar.",
        "page": "Page",
        "useful_btn": "👍 Useful",
        "wrong_btn": "👎 Wrong",
        "feedback_saved": "✅ Feedback saved",
        "wrong_section_header": "⚠️ Wrong Answers Log ({})",
        "no_wrong_answers": "No answers marked as 'Wrong' yet."
    },
    "FR": {
        "subtitle": "Système RAG Aéronautique Hors-Ligne • Accéléré CUDA",
        "upload_header": "📂 Ingestion Base de Connaissances",
        "upload_label": "Déposez vos manuels PDF ici (max 2 Go)",
        "index_btn": "⚡ Indexer dans ChromaDB",
        "indexing_spinner": "Sauvegarde en session et extraction vectorielle sur GPU...",
        "index_success": "Indexé en **{:.2f}s**",
        "active_docs_header": "📚 Manuels Actifs",
        "select_docs_label": "Périmètre Q&R et Vérification Croisée :",
        "no_manuals_info": "Aucun manuel indexé. Importez des PDF ci-dessus pour commencer.",
        "reset_btn": "🔄 Réinitialiser la Session",
        "kpi_docs": "Manuels Actifs",
        "kpi_latency": "Dernière Latence",
        "welcome_title": "Assistant Documentation Technique",
        "welcome_desc": "Posez vos questions techniques, comparez des révisions ou cliquez sur les citations pour ouvrir le manuel à la bonne page.",
        "quick_prompts_label": "💡 Scénarios de Test Rapides (Cliquer pour lancer) :",
        "quick_prompts": [
            "Quelle est la pression hydraulique nominale avant le démarrage ?",
            "Comparer la position de la vanne bypass entre les manuels actifs.",
            "Quelle est la météo à Paris demain ? (Test Anti-Hallucination)"
        ],
        "chat_placeholder": "Posez une question technique ou comparez les manuels sélectionnés...",
        "no_doc_warning": "⚠️ Veuillez importer et sélectionner au moins un manuel dans la barre latérale.",
        "query_spinner": "Recherche vectorielle ChromaDB et synthèse LLM...",
        "metrics": "⏱️ Latence : {:.2f}s  •  📑 Manuels interrogés : {}",
        "sources_expander": "🔍 Sources Vérifiées & Liens Directs ({} extraits trouvés)",
        "open_page_btn": "📖 Ouvrir {} à la Page {}",
        "viewer_title": "📄 Inspecteur de Manuel : {} — Page {} sur {}",
        "close_viewer": "✖️ Fermer l'aperçu du manuel",
        "download_pdf": "⬇️ Télécharger le manuel complet",
        "file_not_found": "⚠️ Fichier PDF introuvable en session. Veuillez le réimporter dans la barre latérale.",
        "page": "Page",
        "useful_btn": "👍 Useful",
        "wrong_btn": "👎 Wrong",
        "feedback_saved": "✅ Feedback saved",
        "wrong_section_header": "⚠️ Réponses Marquées 'Wrong' ({})",
        "no_wrong_answers": "Aucune réponse marquée comme 'Wrong' pour le moment."
    }
}

# =====================================================================
# CHROMA PERSISTENCE & FEEDBACK LOGGING HELPERS
# =====================================================================
def load_persisted_docs():
    """Returns sorted document names already stored in ChromaDB."""
    try:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        col = client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
        metas = col.get(include=["metadatas"]).get("metadatas") or []
        return sorted({m["source"] for m in metas if m and m.get("source")})
    except Exception:
        return []

def save_feedback(question, answer, sources, response_time, rating):
    """Appends a single feedback entry as a JSON line in data/feedback.jsonl."""
    os.makedirs(os.path.dirname(FEEDBACK_FILE), exist_ok=True)
    entry = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": answer,
        "sources": sources,
        "response_time": round(response_time, 3),
        "rating": rating
    }
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")

def load_wrong_feedback():
    """Reads data/feedback.jsonl and returns all entries rated as 'Wrong'."""
    if not os.path.exists(FEEDBACK_FILE):
        return []
    wrong_entries = []
    with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if record.get("rating") == "Wrong":
                    wrong_entries.append(record)
            except json.JSONDecodeError:
                continue
    return wrong_entries

# =====================================================================
# SESSION-ISOLATED PDF STORAGE & PAGE RENDERING HELPERS
# =====================================================================
def save_uploaded_files(uploaded_files, session_dir):
    """Saves uploaded PDFs into the temporary session directory."""
    saved_paths = []
    for f in uploaded_files:
        file_path = os.path.join(session_dir, f.name)
        with open(file_path, "wb") as out:
            out.write(f.getbuffer())
        saved_paths.append(file_path)
    return saved_paths

def render_pdf_page(doc_name, page_num, session_dir):
    """Renders a specific PDF page as a high-resolution PNG byte stream."""
    file_path = os.path.join(session_dir, doc_name)
    if not os.path.exists(file_path):
        return None, 0, None
    with pymupdf.open(file_path) as doc:
        total_pages = len(doc)
        safe_page = max(1, min(page_num, total_pages))
        page = doc.load_page(safe_page - 1)
        pix = page.get_pixmap(dpi=150)
        img_bytes = pix.tobytes("png")
    return img_bytes, total_pages, file_path

# =====================================================================
# PAGE CONFIG & CUSTOM CSS STYLING
# =====================================================================
st.set_page_config(
    page_title="AeroDoc AI | Offline Technical RAG",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    div[data-testid="stMetric"] {
        background-color: #1C2541;
        border: 1px solid #3A506B;
        padding: 12px 16px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.2);
    }
    code {
        color: #00B4D8 !important;
        background-color: #16213E !important;
        padding: 2px 6px !important;
        border-radius: 4px !important;
        border: 1px solid #2A3F5F;
    }
    .source-card {
        background-color: #16213E;
        border-left: 4px solid #00B4D8;
        padding: 10px 14px;
        border-radius: 6px;
        margin-bottom: 6px;
    }
    .source-badge {
        background-color: #00B4D8;
        color: #0B132B;
        font-weight: 700;
        font-size: 0.75rem;
        padding: 2px 8px;
        border-radius: 12px;
        margin-left: 8px;
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "session_dir" not in st.session_state:
    st.session_state.session_dir = tempfile.mkdtemp(prefix="aerodoc_session_")

if "indexed_docs" not in st.session_state:
    st.session_state.indexed_docs = load_persisted_docs()
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "last_latency" not in st.session_state:
    st.session_state.last_latency = "—"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None
if "active_citation" not in st.session_state:
    st.session_state.active_citation = None
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "last_index_msg" not in st.session_state:
    st.session_state.last_index_msg = None

# =====================================================================
# SIDEBAR: KNOWLEDGE BASE & CONTROLS
# =====================================================================
with st.sidebar:
    st.markdown("## ✈️ AeroDoc **AI**")

    language = st.radio(
        "🌐 Language / Langue",
        options=["EN", "FR"],
        horizontal=True
    )
    t = TEXTS[language]
    st.caption(t["subtitle"])
    st.divider()

    # 1. PDF Upload & Indexing
    st.subheader(t["upload_header"])
    uploaded_files = st.file_uploader(
        t["upload_label"],
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}"
    )

    progress_placeholder = st.empty()

    if st.button(t["index_btn"], type="primary", use_container_width=True, disabled=not uploaded_files):
        start_time = time.time()

        def on_page_progress(doc_name, current_page, total_pages):
            progress_placeholder.markdown(
                f"⏳ **{doc_name}** — `{t['page']} {current_page} / {total_pages}`"
            )

        with st.spinner(t["indexing_spinner"]):
            save_uploaded_files(uploaded_files, st.session_state.session_dir)
            index_report = []
            process_and_index_pdfs(
                uploaded_files,
                st.session_state.session_dir,
                progress_callback=on_page_progress,
                report=index_report,
            )
            # Reload from ChromaDB: a replaced revision may have removed an old file name
            st.session_state.indexed_docs = load_persisted_docs()
        progress_placeholder.empty()
        elapsed = time.time() - start_time
        st.session_state.uploader_key += 1
        st.session_state.last_index_msg = t["index_success"].format(elapsed)
        st.session_state.last_index_report = index_report
        st.rerun()

    if st.session_state.last_index_msg:
        st.success(st.session_state.last_index_msg)
        st.session_state.last_index_msg = None
    for line in st.session_state.get("last_index_report", []):
        st.info(line)
    st.session_state.last_index_report = []

    st.divider()

    # 2. Active Document Scope Filter
    st.subheader(t["active_docs_header"])
    if not st.session_state.indexed_docs:
        st.info(t["no_manuals_info"])
        selected_docs = []
    else:
        selected_docs = st.multiselect(
            t["select_docs_label"],
            options=st.session_state.indexed_docs,
            default=st.session_state.indexed_docs
        )

    st.write("")
    # Full Session Reset Button (Wipes files, ChromaDB, and chat history)
    if st.button(t["reset_btn"], use_container_width=True):
        shutil.rmtree(st.session_state.session_dir, ignore_errors=True)
        reset_chromadb()
        st.session_state.clear()
        st.rerun()

    st.divider()

    # 3. Section listing answers marked as "Wrong"
    wrong_items = load_wrong_feedback()
    with st.expander(t["wrong_section_header"].format(len(wrong_items)), expanded=False):
        if not wrong_items:
            st.caption(t["no_wrong_answers"])
        else:
            for w_idx, item in enumerate(reversed(wrong_items)):
                st.markdown(f"**#{len(wrong_items) - w_idx}** • `{item.get('date', '')}` ({item.get('response_time', '?')}s)")
                st.markdown(f"**Q:** {item.get('question', '')}")
                st.markdown(f"**A:** {item.get('answer', '')}")
                if item.get("sources"):
                    src_names = ", ".join(
                        f"{s.get('doc', '?')} (p.{s.get('page', '?')})" for s in item["sources"]
                    )
                    st.caption(f"Sources: {src_names}")
                st.divider()

# =====================================================================
# MAIN DASHBOARD: TOP KPI BAR (2 METRICS)
# =====================================================================
col1, col2 = st.columns(2)
with col1:
    st.metric(label=t["kpi_docs"], value=f"{len(selected_docs)} / {len(st.session_state.indexed_docs)}")
with col2:
    st.metric(label=t["kpi_latency"], value=st.session_state.last_latency)

st.divider()

# =====================================================================
# SPLIT LAYOUT: CHAT ON LEFT, PDF INSPECTOR ON RIGHT (WHEN CLICKED)
# =====================================================================
if st.session_state.active_citation:
    chat_col, viewer_col = st.columns([1.15, 0.85], gap="large")
else:
    chat_col = st.container()
    viewer_col = None

# ---------------------------------------------------------------------
# RIGHT COLUMN: INTEGRATED PDF VIEWER AT CITED PAGE
# ---------------------------------------------------------------------
if viewer_col:
    with viewer_col:
        cit = st.session_state.active_citation
        img_bytes, total_pages, pdf_path = render_pdf_page(
            cit["doc"], cit["page"], st.session_state.session_dir
        )

        st.subheader(t["viewer_title"].format(cit["doc"], cit["page"], total_pages or "?"))

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button(t["close_viewer"], use_container_width=True):
                st.session_state.active_citation = None
                st.rerun()
        with btn_c2:
            if pdf_path and os.path.exists(pdf_path):
                with open(pdf_path, "rb") as f:
                    st.download_button(
                        label=t["download_pdf"],
                        data=f.read(),
                        file_name=cit["doc"],
                        mime="application/pdf",
                        use_container_width=True
                    )

        if img_bytes:
            nav1, nav2, nav3 = st.columns([1, 2, 1])
            with nav1:
                if st.button("⬅️ Prev", disabled=(cit["page"] <= 1), use_container_width=True):
                    st.session_state.active_citation["page"] -= 1
                    st.rerun()
            with nav2:
                st.markdown(
                    f"<div style='text-align:center; padding-top:6px;'><b>{t['page']} {cit['page']} / {total_pages}</b></div>",
                    unsafe_allow_html=True
                )
            with nav3:
                if st.button("Next ➡️", disabled=(cit["page"] >= total_pages), use_container_width=True):
                    st.session_state.active_citation["page"] += 1
                    st.rerun()

            st.image(img_bytes, use_container_width=True)
        else:
            st.warning(t["file_not_found"])

# ---------------------------------------------------------------------
# LEFT / MAIN COLUMN: Q&A CHAT & CLICKABLE CITATIONS
# ---------------------------------------------------------------------
with chat_col:
    if not st.session_state.chat_history:
        st.subheader(t["welcome_title"])
        st.markdown(t["welcome_desc"])
        st.write("")
        st.caption(t["quick_prompts_label"])

        q_cols = st.columns(3)
        for idx, qp in enumerate(t["quick_prompts"]):
            with q_cols[idx]:
                if st.button(qp, use_container_width=True):
                    st.session_state.pending_prompt = qp
                    st.rerun()

    for m_idx, msg in enumerate(st.session_state.chat_history):
        avatar = "🧑‍🔧" if msg["role"] == "user" else "✈️"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
                with st.expander(t["sources_expander"].format(len(msg["sources"])), expanded=True):
                    for s_idx, src in enumerate(msg["sources"]):
                        st.markdown(
                            f"""<div class="source-card">
                            <strong>[{src.get('label', '')}] 📄 {src['doc']}</strong> — <em>{t['page']} {src.get('page_imprimee', src['page'])}</em>
                            <span class="source-badge">{src['type']}</span><br>
                            <small>{src['content']}</small>
                            </div>""",
                            unsafe_allow_html=True
                        )
                        if st.button(
                            t["open_page_btn"].format(src["doc"], src.get("page_imprimee", src["page"])),
                            key=f"cit_btn_{m_idx}_{s_idx}"
                        ):
                            st.session_state.active_citation = {"doc": src["doc"], "page": src["page"]}
                            st.rerun()

            st.markdown(msg["content"])
            if "metrics" in msg:
                st.caption(msg["metrics"])

            # Rating buttons under each assistant answer (one rating per answer)
            if msg["role"] == "assistant":
                if msg.get("rated"):
                    st.success(t["feedback_saved"])
                else:
                    fb_c1, fb_c2, _ = st.columns([1, 1, 4])
                    with fb_c1:
                        if st.button(t["useful_btn"], key=f"useful_btn_{m_idx}"):
                            save_feedback(
                                question=msg.get("question", ""),
                                answer=msg["content"],
                                sources=msg.get("sources", []),
                                response_time=msg.get("response_time", 0.0),
                                rating="Useful"
                            )
                            st.session_state.chat_history[m_idx]["rated"] = True
                            st.rerun()
                    with fb_c2:
                        if st.button(t["wrong_btn"], key=f"wrong_btn_{m_idx}"):
                            save_feedback(
                                question=msg.get("question", ""),
                                answer=msg["content"],
                                sources=msg.get("sources", []),
                                response_time=msg.get("response_time", 0.0),
                                rating="Wrong"
                            )
                            st.session_state.chat_history[m_idx]["rated"] = True
                            st.rerun()

# =====================================================================
# CHAT INPUT & EXECUTION
# =====================================================================
typed_query = st.chat_input(t["chat_placeholder"])
user_query = typed_query or st.session_state.pending_prompt

if user_query:
    st.session_state.pending_prompt = None
    if not selected_docs:
        st.warning(t["no_doc_warning"])
    else:
        st.session_state.chat_history.append({"role": "user", "content": user_query})

        start_q = time.time()
        with st.spinner(t["query_spinner"]):
            res = query_rag_system(user_query, selected_docs, language)
        elapsed_q = time.time() - start_q
        st.session_state.last_latency = f"{elapsed_q:.2f}s"

        metrics_str = t["metrics"].format(elapsed_q, len(selected_docs)) + f"  •  🌐 {res.get('language', language)}"
        st.session_state.chat_history.append({
            "role": "assistant",
            "question": user_query,
            "content": res["answer"],
            "sources": res["sources"],
            "metrics": metrics_str,
            "response_time": elapsed_q,
            "rated": False
        })
        st.rerun()