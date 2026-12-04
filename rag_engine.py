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
TOP_K = 8               # passages sent to the LLM
KEEP_BEST_MEANING = 3   # the 3 best passages of the meaning search are always sent
KEEP_BEST_WORDS = 2     # the 2 best passages of the word search are always sent
CANDIDATES = 30         # candidates taken from each retriever before fusion
RRF_K = 60              # Reciprocal Rank Fusion constant (standard value)
# Refusal threshold on the best cosine similarity, calibrated with calibrer_seuil.py on the 777:
# questions in the document 0.595-0.751, clearly off-topic questions 0.351-0.495
MIN_SIMILARITY = 0.55


# % partie 1b : langue de la question (EX-07)
FR_HINTS = set("""
le la les un une des du de au aux et ou est sont quel quelle quels quelles qui que quoi
combien comment pourquoi pour par sur dans avec ce cette ces il elle je nous vous on
moteur avion aile train roue pression masse poids carburant envergure longueur porte piste
""".split())
EN_HINTS = set("""
the a an of to in on at for by with and or is are was what which who how why many much
does do this that these it engine aircraft airplane wing gear wheel pressure weight fuel
span length door runway radius clearance turning takeoff landing capacity seats
""".split())


def detect_language(question: str, default: str = "FR") -> str:
    """'FR' or 'EN' from the words of the question; `default` (UI choice) when unsure."""
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", question.lower())
    words = [w.split("'")[-1] for w in words]  # "l'envergure" -> "envergure"
    fr = sum(w in FR_HINTS for w in words) + 2 * bool(re.search(r"[àâçéèêëîïôûùüœ]", question.lower()))
    en = sum(w in EN_HINTS for w in words)
    if fr > en:
        return "FR"
    if en > fr:
        return "EN"
    return default


# % partie 2 : prompt systeme strict et factuel
NOT_FOUND = "NOT_FOUND"  # exact word the LLM must answer when the sources do not contain the answer


def get_system_prompt(language: str) -> str:
    if language == "EN":
        return f"""You are a strictly factual aeronautical technical documentation assistant.
The CONTEXT contains numbered sources [S1], [S2], ...
Rules:
1. Answer ONLY using explicit facts, numbers, and tables present in the sources.
2. After EVERY fact or number, cite its source with its label, e.g. "766,000 lb [S2]". Use only labels that exist in CONTEXT.
3. You may match equivalent FR/EN terms and section/diagram labels (e.g., MTOW = MAX DESIGN TAKEOFF WEIGHT, pilot eye = PILOT'S EYE POSITION, fuselage centerline/axis = LONGITUDINAL AXIS / AIRPLANE CENTERLINE).
4. NEVER infer, estimate, convert, or invent numerical values. Copy numbers exactly as written in the sources, with their units.
5. If a relevant source is marked [FIGURE], say that the value must be read on that figure, give its page, and cite it. Do not guess the value.
   If it is marked [FIGURE TEXT], it lists text printed on the figure. Never say what a value measures unless that name is printed next to it: say that the figure on that page gives the value.
6. If the sources do not contain the answer, reply only with the word {NOT_FOUND}.
7. Answer in English, even if the sources are in French. Keep technical terms and values as written.
8. Be direct and concise."""

    return f"""Tu es un assistant technique aéronautique strictement factuel.
Le CONTEXTE contient des sources numérotées [S1], [S2], ...
Règles :
1. Réponds UNIQUEMENT à partir des faits, chiffres et tableaux explicitement présents dans les sources.
2. Après CHAQUE fait ou chiffre, cite sa source avec son étiquette, par ex. « 766,000 lb [S2] ». N'utilise que des étiquettes présentes dans le CONTEXTE.
3. Tu peux faire la correspondance entre termes FR/EN et libellés techniques (ex. MTOW = MAX DESIGN TAKEOFF WEIGHT, yeux du pilote = PILOT'S EYE POSITION, axe du fuselage = LONGITUDINAL AXIS / CENTERLINE).
4. N'invente, n'estime, ne convertis et ne déduis JAMAIS de valeur numérique. Recopie les chiffres exactement comme dans les sources, avec leurs unités.
5. Si une source utile est marquée [FIGURE], dis que la valeur se lit sur cette figure, donne sa page et cite-la. Ne devine pas la valeur.
   Si elle est marquée [FIGURE TEXT], elle liste le texte imprimé sur la figure. N'affirme jamais ce que mesure une valeur si ce nom n'est pas imprimé à côté : dis que la valeur se lit sur la figure de cette page.
6. Si les sources ne contiennent pas la réponse, réponds uniquement par le mot {NOT_FOUND}.
7. Réponds en français, même si les sources sont en anglais. Garde les termes techniques et les valeurs tels qu'ils sont écrits.
8. Sois concis et direct."""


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
    # Passage ids contain the file hash: a new revision gives a new key, even with the same name
    ids = collection.get(where=where_filter, include=[])["ids"]
    key = (tuple(sorted(selected_docs)), hash(tuple(sorted(ids))))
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
            vocabulary={tok for r in rows for tok in tokenize(r[1])},
        )
    return _bm25_cache


# Aircraft / equipment designations: letters AND digits, e.g. A320, ALX-200, 777-300ER, GE90-115BL
# or a model number "3 digits - digits" (787-9, 737-800); page numbers like 2-3 are not matched
DESIGNATION_RE = re.compile(
    r"\b(?:(?=[A-Za-z0-9-]*\d)(?=[A-Za-z0-9-]*[A-Za-z])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|\d{3}-\d{1,3}[A-Za-z]*)\b"
)
NUMBER_WITH_UNIT_RE = re.compile(r"\d+(?:[.,]\d+)?[a-z]{1,3}")  # 64.8m, 10ft, 1st: not designations


def unknown_designations(question: str, vocabulary: set[str]) -> list[str]:
    """Designations of the question found in none of the selected documents.

    Similarity alone cannot refuse 'tire pressure of an A320' on a 777 manual (0.637,
    higher than some real questions): a tire is a tire. The model name is the clue.
    """
    unknown = []
    for d in DESIGNATION_RE.findall(question):
        tok = d.lower()
        if NUMBER_WITH_UNIT_RE.fullmatch(tok):
            continue
        if tok not in vocabulary:
            unknown.append(d)
    return unknown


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


def get_collection():
    """Open the collection; a new one is created with the cosine distance."""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})


def distance_to_similarity(dist: float, space: str) -> float:
    """Cosine similarity from a ChromaDB distance.

    'cosine' space: distance = 1 - cos. 'l2' space (ChromaDB default, used by collections
    created without metadata): distance = squared euclidean = 2 - 2 cos (bge-m3 vectors
    are normalised). Using 1 - distance on an l2 collection gave 0.43 instead of 0.71.
    """
    if space in ("cosine", "ip"):
        return 1.0 - dist
    return 1.0 - dist / 2.0


def vector_search(collection, where_filter: dict, question: str, n: int) -> tuple[list[str], dict]:
    """Returns ids ordered by similarity, and {id: cosine similarity}."""
    space = (collection.metadata or {}).get("hnsw:space", "l2")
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
        sims[doc_id] = distance_to_similarity(dist, space)
    return ids, sims


# % partie 6 : fusion des deux classements (Reciprocal Rank Fusion)
def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


TRANSLATE_PROMPT = """Translate this question about aircraft technical documentation into {target}.
Keep model numbers, units, values and acronyms unchanged. Use the words of aircraft manuals
(e.g. envergure = wing span, masse maximale au decollage = maximum takeoff weight,
pression des pneus = tire pressure). Output only the translated question.

Question: {question}"""


def translate_question(question: str, target: str) -> str:
    """Translate the question for retrieval only (target 'EN' or 'FR'). Returns '' on error."""
    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": TRANSLATE_PROMPT.format(
                    target="English" if target == "EN" else "French", question=question),
                "stream": False,
                "keep_alive": "15m",
                "options": {"temperature": 0.0, "num_predict": 120, "num_ctx": 1024},
            },
            timeout=60,
        )
        resp.raise_for_status()
        text = resp.json().get("response", "").strip().strip('"').strip()
        return text.splitlines()[0].strip() if text else ""
    except Exception as exc:  # retrieval still works with the original question only
        print(f"[WARNING] translation failed: {exc}")
        return ""


def retrieve(question: str, selected_docs: list[str], top_k: int = TOP_K) -> dict:
    """Hybrid search (meaning + words), on the question AND its translation (FR <-> EN).

    Manuals and questions are not always in the same language: 'envergure' never
    matches 'wing span' by words, and only weakly by meaning across languages.
    """
    empty = {"passages": [], "best_similarity": 0.0, "refuse": True, "translation": ""}
    collection = get_collection()
    if collection.count() == 0 or not selected_docs:
        return empty

    where_filter = (
        {"source": selected_docs[0]}
        if len(selected_docs) == 1
        else {"source": {"$in": selected_docs}}
    )
    index = get_bm25_index(collection, where_filter, selected_docs)
    if not index["ids"]:
        return empty

    # The question names an aircraft or equipment absent from every document: refuse
    unknown = unknown_designations(question, index["vocabulary"])
    if unknown:
        return empty | {"unknown": unknown}

    other = "EN" if detect_language(question) == "FR" else "FR"
    translation = translate_question(question, other)
    queries = [question] + ([translation] if translation and translation != question else [])

    n = min(CANDIDATES, len(index["ids"]))
    sims = {}
    for q in queries:
        _, q_sims = vector_search(collection, where_filter, q, n)
        for i, s in q_sims.items():
            sims[i] = max(s, sims.get(i, 0.0))  # best similarity over both languages
    # One ranking per retriever, so that neither counts twice in the fusion:
    # - meaning: by best similarity over the two languages
    # - words: one BM25 query with the words of both versions (only matching words score)
    vec_ranking = sorted(sims, key=sims.get, reverse=True)[:n]
    word_ranking = bm25_search(index, " ".join(queries), n)
    best_similarity = max(sims.values(), default=0.0)

    by_id = {i: (t, m) for i, t, m in zip(index["ids"], index["docs"], index["metas"])}
    # The very best passages of each search are always kept: with fusion alone, a passage
    # 1st in one search but absent from the other one lost against average passages
    forced = []
    for i in vec_ranking[:KEEP_BEST_MEANING] + word_ranking[:KEEP_BEST_WORDS]:
        if i in by_id and i not in forced:
            forced.append(i)
    fused = forced + [i for i in rrf_fuse([vec_ranking, word_ranking]) if i in by_id and i not in forced]
    fused = fused[:top_k]
    passages = [
        {"id": i, "text": by_id[i][0], "meta": by_id[i][1], "similarity": sims.get(i)}
        for i in fused
    ]
    return {
        "passages": passages,
        "best_similarity": best_similarity,
        "refuse": best_similarity < MIN_SIMILARITY or not passages,
        "translation": translation,
    }


# % partie 7 : controles de la reponse (citations et chiffres)
CITATION_GROUP_RE = re.compile(r"\[([^\[\]]*S\s*\d+[^\[\]]*)\]")
NUMBER_RE = re.compile(r"\d(?:[\d\u202f\u00a0 ,.]*\d)?")


def extract_citations(answer: str) -> list[int]:
    """'[S1]', '[S1, S3]' or '[S2][S4]' -> [1, 3, 2, 4] (order of first appearance)."""
    found = []
    for group in CITATION_GROUP_RE.findall(answer):
        for num in re.findall(r"S\s*(\d+)", group):
            if int(num) not in found:
                found.append(int(num))
    return found


def remove_invalid_citations(answer: str, valid: set[int]) -> str:
    """Drop citation labels that do not match a source given to the LLM."""
    def fix(match: re.Match) -> str:
        nums = [int(n) for n in re.findall(r"S\s*(\d+)", match.group(1))]
        kept = [f"S{n}" for n in nums if n in valid]
        return f"[{', '.join(kept)}]" if kept else ""
    return CITATION_GROUP_RE.sub(fix, answer)


def number_forms(token: str) -> set[str]:
    """'766,000' -> {'766000', '766.000'}; '64,80' -> {'6480', '64.80'}: tolerant to FR/EN writing."""
    t = re.sub(r"[\u202f\u00a0 ]", "", token)
    forms = {t.replace(",", ""), t.replace(",", ".")}
    return {f.rstrip(".") for f in forms}


def unsupported_numbers(answer: str, source_texts: list[str], question: str) -> list[str]:
    """Numbers of the answer (3+ digits or decimals) found in none of the cited sources."""
    known = set()
    for text in source_texts + [question]:
        for tok in NUMBER_RE.findall(text):
            known |= number_forms(tok)
    answer_wo_labels = CITATION_GROUP_RE.sub(" ", answer)
    missing = []
    for tok in NUMBER_RE.findall(answer_wo_labels):
        digits = re.sub(r"\D", "", tok)
        if len(digits) < 3 and not re.search(r"\d[.,]\d", tok):
            continue  # small integers (flaps 25, 3 classes...) are too common to check
        if not (number_forms(tok) & known):
            missing.append(tok.strip())
    return missing


# % partie 8 : requete rag et generation de la reponse
def query_rag_system(question: str, selected_docs: list[str], language: str = "FR", top_k: int = TOP_K) -> dict:
    # Answer in the language of the question; the UI language is only the fallback
    language = detect_language(question, default=language)
    empty_msg = (
        "This information is not present in the loaded documentation."
        if language == "EN" else
        "Cette information n'est pas présente dans la documentation chargée."
    )

    found = retrieve(question, selected_docs, top_k)
    # Pages of every passage found (not only the cited ones): used by evaluation.py
    retrieved_pages = [p["meta"].get("page_imprimee") for p in found["passages"]]
    if found["refuse"]:
        # No passage close enough, or unknown designation: refuse without calling the LLM (EX-05)
        if found.get("unknown"):
            empty_msg += (
                f" ({', '.join(found['unknown'])}: absent from the loaded documents.)"
                if language == "EN" else
                f" ({', '.join(found['unknown'])} : absent des documents chargés.)"
            )
        return {"answer": empty_msg, "sources": [], "refused": True,
                "best_similarity": found["best_similarity"], "language": language,
                "retrieved_pages": retrieved_pages}

    context_blocks = []
    all_sources = []

    for n, p in enumerate(found["passages"], start=1):
        meta = p["meta"]
        src = meta["source"]
        printed = meta.get("page_imprimee") or meta["page"]
        # p["text"] already starts with "[document | section | page | REV]"
        context_blocks.append(f"=== [S{n}] ===\n{p['text']}")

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
        all_sources.append({
            "label": f"S{n}",
            "doc": src,
            "page": meta["page"],              # PDF index, used by the page viewer
            "page_imprimee": str(printed),     # page number printed on the document
            "section": meta.get("section", ""),
            "revision": meta.get("revision", ""),
            "vlm": bool(meta.get("vlm")),       # text read on a figure by the vision model
            "type": chunk_type,
            "similarity": p["similarity"],
            "content": snippet,
            "full_text": p["text"],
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
    raw_answer = data["message"]["content"].strip()

    # Ollama silently cuts the prompt when it is longer than num_ctx: detect it
    prompt_tokens = data.get("prompt_eval_count", 0)
    if prompt_tokens >= LLM_NUM_CTX - 50:
        print(f"[WARNING] prompt probably truncated: {prompt_tokens} tokens for num_ctx={LLM_NUM_CTX}")

    return check_answer(raw_answer, all_sources, question, language, empty_msg) | {
        "best_similarity": found["best_similarity"],
        "prompt_tokens": prompt_tokens,
        "language": language,
        "retrieved_pages": retrieved_pages,
    }


def check_answer(raw_answer: str, all_sources: list[dict], question: str,
                 language: str, empty_msg: str) -> dict:
    """Controls done in code, not trusted to the LLM (EX-03, EX-04, EX-05)."""
    valid = set(range(1, len(all_sources) + 1))
    cited = extract_citations(raw_answer)
    valid_cited = [n for n in cited if n in valid]
    invalid_cited = [n for n in cited if n not in valid]

    # 1. The LLM says the answer is not in the sources -> standard refusal
    if NOT_FOUND in raw_answer.upper().replace(" ", "_") and not valid_cited:
        return {"answer": empty_msg, "sources": [], "refused": True,
                "citation_ok": True, "warnings": []}

    answer = remove_invalid_citations(raw_answer, valid).replace(NOT_FOUND, "").strip()
    warnings = []

    # 2. Citations: at least one, and only existing labels
    if invalid_cited:
        warnings.append(
            ("Removed citations to non-existent sources: " if language == "EN"
             else "Citations vers des sources inexistantes retirées : ")
            + ", ".join(f"S{n}" for n in invalid_cited)
        )
    if not valid_cited:
        warnings.append(
            "No valid citation: check this answer against the sources below."
            if language == "EN" else
            "Aucune citation valide : vérifiez cette réponse dans les sources ci-dessous."
        )

    # 3. Every number of the answer must be written in a cited source
    cited_sources = [all_sources[n - 1] for n in valid_cited] or all_sources
    missing = unsupported_numbers(answer, [s["full_text"] for s in cited_sources], question)
    if missing:
        warnings.append(
            ("Values not found in the cited sources: " if language == "EN"
             else "Valeurs introuvables dans les sources citées : ")
            + ", ".join(missing)
        )

    # 4. Values read on a figure by the vision model must be checked by a human
    vlm_pages = [s["page_imprimee"] for s in cited_sources if s.get("vlm")]
    if vlm_pages and valid_cited:
        warnings.append(
            ("Values read automatically on a figure: check them on page " if language == "EN"
             else "Valeurs lues automatiquement sur une figure : vérifiez-les page ")
            + ", ".join(dict.fromkeys(vlm_pages))
        )

    if warnings:
        answer += "\n\n" + "\n".join(f"⚠️ {w}" for w in warnings)

    return {
        "answer": answer,
        # Show only the sources actually cited (all of them if none is cited)
        "sources": cited_sources,
        "refused": False,
        "citation_ok": bool(valid_cited) and not invalid_cited,
        "warnings": warnings,
    }
