import re
import requests
import chromadb
from rank_bm25 import BM25Okapi

# % partie 1 : configuration
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
LLM_MODEL = "mistral"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "aero_docs"

LLM_NUM_CTX = 8192      # context window of the LLM (system prompt + passages + answer)
TOP_K = 6               # passages sent to the LLM
CANDIDATES = 30         # candidates taken from each retriever before fusion
RRF_K = 60              # Reciprocal Rank Fusion constant (standard value)
MIN_SIMILARITY = 0.45   # refusal threshold on the best cosine similarity: calibrate it!


# % partie 2 : prompt systeme strict et factuel
def get_system_prompt(language: str) -> str:
    if language == "EN":
        return """You are a strictly factual aeronautical technical documentation assistant.
Rules:
1. Answer ONLY using explicit facts, numbers, and tables present in CONTEXT.
2. You may match equivalent FR/EN terms and section/diagram labels (e.g., MTOW = MAX DESIGN TAKEOFF WEIGHT, pilot eye = PILOT'S EYE POSITION, fuselage centerline/axis = LONGITUDINAL AXIS / AIRPLANE CENTERLINE).
3. NEVER infer, estimate, or invent numerical values from graphs or missing data. If the exact value is not explicitly written in CONTEXT, state clearly that it is not explicitly stated in the provided extracts.
4. If the relevant extract is marked [FIGURE], say that the value must be read on that figure and give its page. Do not guess the value.
5. Be direct and concise. Cite exact sources as [Document_Name, Page X], using the page shown in the SOURCE line."""

    return """Tu es un assistant technique aéronautique strictement factuel.
Règles :
1. Réponds UNIQUEMENT à partir des faits, chiffres et tableaux explicitement présents dans le CONTEXTE.
2. Tu peux faire la correspondance entre termes FR/EN et libellés techniques (ex. MTOW = MAX DESIGN TAKEOFF WEIGHT, yeux du pilote = PILOT'S EYE POSITION, axe du fuselage = LONGITUDINAL AXIS / CENTERLINE).
3. N'invente, n'estime et ne déduis JAMAIS de valeur numérique à partir d'un graphique ou d'une donnée absente. Si la valeur exacte n'est pas écrite explicitement dans le CONTEXTE, dis-le simplement et directement.
4. Si l'extrait utile est marqué [FIGURE], dis que la valeur se lit sur cette figure et donne sa page. Ne devine pas la valeur.
5. Sois concis, direct, et cite chaque source exacte sous la forme [Nom_du_Document, Page X], avec la page indiquée dans la ligne SOURCE."""


# % partie 3 : filtrage du bruit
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


# % partie 4 : recherche par mots (BM25)
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-./][a-z0-9]+)*")
# Same word written in full in the question and abbreviated in the manuals
ABBREVIATIONS = {"maximum": "max", "minimum": "min", "approximately": "approx"}
# Very frequent words: they favour long prose passages over tables
STOP_WORDS = set("""
a an the of to in on at for by with from and or is are was be what which who how many much
does do this that these those it its as into per than then there
le la les un une des du de d l au aux et ou est sont quel quelle quels quelles qui que quoi
combien comment pour par sur dans avec en ce cette ces il elle y a
""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase tokens; '777-300er' also gives '777' and '300er'."""
    tokens = []
    for tok in TOKEN_RE.findall(text.lower().replace("**", "")):
        tok = ABBREVIATIONS.get(tok, tok)
        if tok in STOP_WORDS:
            continue
        tokens.append(tok)
        parts = re.split(r"[-./]", tok)
        if len(parts) > 1:
            tokens.extend(p for p in parts if p)
    return tokens


_bm25_cache: dict = {"key": None}


def get_bm25_index(collection, where_filter: dict, selected_docs: list[str]) -> dict:
    """Build the BM25 index once, rebuild only if the scope or the collection changes."""
    key = (tuple(sorted(selected_docs)), collection.count())
    if _bm25_cache["key"] != key:
        data = collection.get(where=where_filter, include=["documents", "metadatas"])
        rows = [
            (i, t, m)
            for i, t, m in zip(data["ids"], data["documents"], data["metadatas"])
            if not is_noisy_chunk(t)
        ]
        _bm25_cache.update(
            key=key,
            ids=[r[0] for r in rows],
            docs=[r[1] for r in rows],
            metas=[r[2] for r in rows],
            bm25=BM25Okapi([tokenize(r[1]) for r in rows]) if rows else None,
        )
    return _bm25_cache


def bm25_search(index: dict, question: str, n: int) -> list[str]:
    if index["bm25"] is None:
        return []
    scores = index["bm25"].get_scores(tokenize(question))
    best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
    return [index["ids"][i] for i in best if scores[i] > 0]


# % partie 5 : recherche par le sens (embeddings)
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


def vector_search(collection, where_filter: dict, question: str, n: int) -> tuple[list[str], dict]:
    """Returns ids ordered by similarity, and {id: cosine similarity}."""
    res = collection.query(
        query_embeddings=[get_embedding(question)],
        n_results=n,
        where=where_filter,
        include=["documents", "distances"],
    )
    ids, sims = [], {}
    for doc_id, text, dist in zip(res["ids"][0], res["documents"][0], res["distances"][0]):
        if is_noisy_chunk(text):
            continue
        ids.append(doc_id)
        sims[doc_id] = 1.0 - dist  # collection uses cosine distance
    return ids, sims


# % partie 6 : fusion des deux classements (Reciprocal Rank Fusion)
def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def retrieve(question: str, selected_docs: list[str], top_k: int = TOP_K) -> dict:
    """Hybrid search. Returns passages, best similarity, and whether to refuse."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    if collection.count() == 0 or not selected_docs:
        return {"passages": [], "best_similarity": 0.0, "refuse": True}

    where_filter = (
        {"source": selected_docs[0]}
        if len(selected_docs) == 1
        else {"source": {"$in": selected_docs}}
    )
    index = get_bm25_index(collection, where_filter, selected_docs)
    if not index["ids"]:
        return {"passages": [], "best_similarity": 0.0, "refuse": True}

    n = min(CANDIDATES, len(index["ids"]))
    vec_ids, sims = vector_search(collection, where_filter, question, n)
    kw_ids = bm25_search(index, question, n)
    best_similarity = max(sims.values(), default=0.0)

    by_id = {i: (t, m) for i, t, m in zip(index["ids"], index["docs"], index["metas"])}
    fused = [i for i in rrf_fuse([vec_ids, kw_ids]) if i in by_id][:top_k]
    passages = [
        {"id": i, "text": by_id[i][0], "meta": by_id[i][1], "similarity": sims.get(i)}
        for i in fused
    ]
    return {
        "passages": passages,
        "best_similarity": best_similarity,
        "refuse": best_similarity < MIN_SIMILARITY or not passages,
    }


# % partie 7 : requete rag et generation de la reponse
def query_rag_system(question: str, selected_docs: list[str], language: str = "FR", top_k: int = TOP_K) -> dict:
    empty_msg = (
        "This information is not present in the loaded documentation."
        if language == "EN" else
        "Cette information n'est pas présente dans la documentation chargée."
    )

    found = retrieve(question, selected_docs, top_k)
    if found["refuse"]:
        # No passage close enough: refuse without calling the LLM (EX-05)
        return {"answer": empty_msg, "sources": [], "refused": True,
                "best_similarity": found["best_similarity"]}

    context_blocks = []
    formatted_sources = []

    for p in found["passages"]:
        meta = p["meta"]
        src = meta["source"]
        printed = meta.get("page_imprimee") or meta["page"]
        context_blocks.append(f"--- SOURCE: [{src}, Page {printed}] ---\n{p['text']}")

        if meta.get("is_figure"):
            chunk_type = "FIGURE"
        elif meta.get("has_table"):
            chunk_type = "TABLE" if language == "EN" else "TABLEAU"
        elif meta.get("has_image"):
            chunk_type = "DIAGRAM" if language == "EN" else "SCHÉMA"
        else:
            chunk_type = "TEXT" if language == "EN" else "TEXTE"

        # Drop the context header line from the preview shown in the UI
        body = p["text"].split("\n", 1)[-1]
        snippet = body.replace("\n", " ").strip()[:240] + "..."
        formatted_sources.append({
            "doc": src,
            "page": meta["page"],              # PDF index, used by the page viewer
            "page_imprimee": str(printed),     # page number printed on the document
            "section": meta.get("section", ""),
            "type": chunk_type,
            "similarity": p["similarity"],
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
                "num_ctx": LLM_NUM_CTX,
            },
        },
        timeout=180,
    )
    resp.raise_for_status()
    data = resp.json()
    answer = data["message"]["content"].strip()

    # Ollama silently cuts the prompt when it is longer than num_ctx: detect it
    prompt_tokens = data.get("prompt_eval_count", 0)
    if prompt_tokens >= LLM_NUM_CTX - 50:
        print(f"[WARNING] prompt probably truncated: {prompt_tokens} tokens for num_ctx={LLM_NUM_CTX}")

    return {
        "answer": answer,
        "sources": formatted_sources,
        "refused": False,
        "best_similarity": found["best_similarity"],
        "prompt_tokens": prompt_tokens,
    }
