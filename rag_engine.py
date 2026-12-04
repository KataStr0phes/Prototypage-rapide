import re
import requests
import chromadb

# % partie 1 : configuration
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "mistral"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aero_docs"


# % partie 2 : prompt systeme strict et factuel
def get_system_prompt(language: str) -> str:
    if language == "EN":
        return """You are a strictly factual aeronautical technical documentation assistant.
Rules:
1. Answer ONLY using explicit facts, numbers, and tables present in CONTEXT.
2. You may match equivalent FR/EN terms and section/diagram labels (e.g., MTOW = MAX DESIGN TAKEOFF WEIGHT, pilot eye = PILOT'S EYE POSITION, fuselage centerline/axis = LONGITUDINAL AXIS / AIRPLANE CENTERLINE).
3. NEVER infer, estimate, or invent numerical values from graphs or missing data. If the exact value is not explicitly written in CONTEXT, state clearly that it is not explicitly stated in the provided extracts.
4. Be direct and concise. Cite exact sources as [Document_Name, Page X]."""

    return """Tu es un assistant technique aéronautique strictement factuel.
Règles :
1. Réponds UNIQUEMENT à partir des faits, chiffres et tableaux explicitement présents dans le CONTEXTE.
2. Tu peux faire la correspondance entre termes FR/EN et libellés techniques (ex. MTOW = MAX DESIGN TAKEOFF WEIGHT, yeux du pilote = PILOT'S EYE POSITION, axe du fuselage = LONGITUDINAL AXIS / CENTERLINE).
3. N'invente, n'estime et ne déduis JAMAIS de valeur numérique à partir d'un graphique ou d'une donnée absente. Si la valeur exacte n'est pas écrite explicitement dans le CONTEXTE, dis-le simplement et directement.
4. Sois concis, direct, et cite chaque source exacte sous la forme [Nom_du_Document, Page X]."""


# % partie 3 : filtrage du bruit et recherche hybride ciblee
def is_noisy_chunk(text: str) -> bool:
    if not text or len(text.strip()) < 20:
        return True
    if text.count(".....") > 4 or text.count("~") > 3:
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        short_pipe_lines = sum(1 for ln in lines if ln.startswith("|") and len(ln) < 20)
        if short_pipe_lines > 8:
            return True
    return False


def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": text,
            "options": {"num_ctx": 4096},
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"][0]


def expand_keywords(question: str) -> list[str]:
    prompt = (
        "Extract 5 to 8 concise uppercase English aviation technical terms or acronyms "
        "for this query (include official manual terms like MAX DESIGN TAKEOFF WEIGHT, MTOW, "
        "PILOT'S EYE POSITION, LONGITUDINAL AXIS, VISIBILITY when relevant). "
        "Output ONLY comma-separated items.\n"
        f"Query: {question}"
    )
    resp = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "15m",
            "options": {"temperature": 0.0, "top_p": 0.1, "num_ctx": 1024},
        },
        timeout=60,
    )
    resp.raise_for_status()
    raw = resp.json().get("response", "").upper()
    return [w.strip() for w in re.split(r"[,\n;]+", raw) if len(w.strip()) >= 2][:8]


# % partie 4 : requete rag et generation de la reponse
def query_rag_system(question: str, selected_docs: list[str], language: str = "FR", top_k: int = 10) -> dict:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    empty_msg = (
        "This information is not present in the loaded documentation."
        if language == "EN" else
        "Cette information n'est pas présente dans la documentation chargée."
    )

    if collection.count() == 0 or not selected_docs:
        return {"answer": empty_msg, "sources": []}

    where_filter = (
        {"source": selected_docs[0]}
        if len(selected_docs) == 1
        else {"source": {"$in": selected_docs}}
    )

    keywords = expand_keywords(question)
    search_str = f"{question} {' '.join(keywords)}"

    scoped_data = collection.get(where=where_filter, include=["documents", "metadatas"])
    if not scoped_data["ids"]:
        return {"answer": empty_msg, "sources": []}

    keyword_hits = []
    for doc_id, doc_text, meta in zip(
        scoped_data["ids"], scoped_data["documents"], scoped_data["metadatas"]
    ):
        if is_noisy_chunk(doc_text):
            continue
        upper_doc = doc_text.upper()
        score = sum(1 for kw in keywords if kw in upper_doc)
        if score > 0:
            keyword_hits.append((score, doc_id, doc_text, meta))

    keyword_hits.sort(key=lambda x: x[0], reverse=True)

    q_emb = get_embedding(search_str)
    n_res = min(top_k * 2, len(scoped_data["ids"]))
    vec_results = collection.query(
        query_embeddings=[q_emb],
        n_results=n_res,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    selected_chunks = []
    seen_ids = set()

    for _, doc_id, doc_text, meta in keyword_hits[:5]:
        seen_ids.add(doc_id)
        selected_chunks.append((doc_text, meta))

    for doc_id, doc_text, meta, _ in zip(
        vec_results["ids"][0],
        vec_results["documents"][0],
        vec_results["metadatas"][0],
        vec_results["distances"][0],
    ):
        if doc_id in seen_ids or is_noisy_chunk(doc_text):
            continue
        if len(selected_chunks) >= top_k:
            break
        seen_ids.add(doc_id)
        selected_chunks.append((doc_text, meta))

    if not selected_chunks:
        return {"answer": empty_msg, "sources": []}

    context_blocks = []
    formatted_sources = []

    for doc_text, meta in selected_chunks:
        src = meta["source"]
        page = meta["page"]
        context_blocks.append(f"--- SOURCE: [{src}, Page {page}] ---\n{doc_text}")

        if meta.get("has_table"):
            chunk_type = "TABLE" if language == "EN" else "TABLEAU"
        elif meta.get("has_image"):
            chunk_type = "DIAGRAM" if language == "EN" else "SCHÉMA"
        else:
            chunk_type = "TEXT" if language == "EN" else "TEXTE"

        snippet = doc_text.replace("\n", " ").strip()[:240] + "..."
        formatted_sources.append({
            "doc": src,
            "page": page,
            "type": chunk_type,
            "content": snippet,
        })

    user_prompt = "CONTEXT:\n\n" + "\n\n".join(context_blocks) + f"\n\nQUESTION: {question}"

    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": get_system_prompt(language)},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "keep_alive": "15m",
            "options": {
                "temperature": 0.0,
                "top_p": 0.1,
                "num_ctx": 4096,
            },
        },
        timeout=180,
    )
    resp.raise_for_status()
    answer = resp.json()["message"]["content"].strip()

    return {
        "answer": answer,
        "sources": formatted_sources,
    }