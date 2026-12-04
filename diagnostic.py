# Explains why a question gets a given answer: retrieval scores, passages sent, raw LLM answer.
# Usage: py -3.13 diagnostic.py "Quelle est l'envergure du 777-200LR ?" 2-3
#        (the second argument, optional, is the printed page where the answer should be)
import sys
import chromadb
import rag_engine as r

question = sys.argv[1]
expected_page = sys.argv[2] if len(sys.argv) > 2 else None

col = chromadb.PersistentClient(path=r.CHROMA_PATH).get_collection(r.COLLECTION_NAME)
docs = sorted({m["source"] for m in col.get(include=["metadatas"])["metadatas"]})
print(f"Documents: {docs}")
print(f"Collection distance: {(col.metadata or {}).get('hnsw:space', 'l2 (default)')}")
print(f"Language detected: {r.detect_language(question)}")

# 1. Is the expected page indexed, and what does its passage contain?
if expected_page:
    d = col.get(where={"page_imprimee": expected_page}, include=["documents", "metadatas"])
    print(f"\n=== Passages of page {expected_page} in the index: {len(d['ids'])}")
    for t, m in zip(d["documents"], d["metadatas"]):
        print(f"--- is_figure={m.get('is_figure')} vlm={m.get('vlm')}\n{t[:700]}")

# 2. Retrieval, without the refusal threshold
threshold = r.MIN_SIMILARITY
r.MIN_SIMILARITY = 0.0
found = r.retrieve(question, docs)
r.MIN_SIMILARITY = threshold
best = found["best_similarity"]
print(f"\n=== Translation used for retrieval: {found.get('translation') or '(none)'}")
print(f"=== Retrieval: best similarity = {best:.3f} (threshold MIN_SIMILARITY = {threshold})")
if found.get("unknown"):
    print(f"    -> REFUSED BEFORE THE LLM: unknown designation(s) {found['unknown']}")
print("    -> REFUSED BEFORE THE LLM" if best < threshold else "    -> passed to the LLM")
for n, p in enumerate(found["passages"], start=1):
    m = p["meta"]
    sim = f"{p['similarity']:.3f}" if p["similarity"] is not None else "  -  "
    flag = " <== expected page" if m.get("page_imprimee") == expected_page else ""
    print(f"  S{n}  sim={sim}  page {m.get('page_imprimee'):>5}  vlm={m.get('vlm')}  {m.get('section', '')[:60]}{flag}")

# 3. Raw answer of the LLM, before the checks done in code
if best >= threshold:
    original = r.check_answer

    def spy(raw_answer, *args, **kwargs):
        print(f"\n=== Raw LLM answer:\n{raw_answer}")
        return original(raw_answer, *args, **kwargs)

    r.check_answer = spy
    res = r.query_rag_system(question, docs, "FR")
    print(f"\n=== Final answer shown:\n{res['answer']}")
    print(f"prompt_tokens={res.get('prompt_tokens')}")

# 4. Where is the expected page in each search, taken separately?
if expected_page:
    import math
    target = col.get(where={"page_imprimee": expected_page}, include=["embeddings"])
    target_ids = set(target["ids"])
    all_data = col.get(include=["embeddings", "metadatas"])
    queries = [question] + ([found["translation"]] if found.get("translation") else [])

    def cosine(a, b):
        return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))

    print(f"\n=== Page {expected_page} in each search ({len(all_data['ids'])} passages in total)")
    for q in queries:
        q_emb = r.get_embedding(q)
        sims = sorted(((cosine(q_emb, e), i) for i, e in zip(all_data["ids"], all_data["embeddings"])), reverse=True)
        for rank, (s, i) in enumerate(sims, start=1):
            if i in target_ids:
                print(f"  meaning, '{q[:45]}': rank {rank}, similarity {s:.3f} (best: {sims[0][0]:.3f})")
    index = r._bm25_cache
    words = " ".join(queries)
    scores = index["bm25"].get_scores(r.tokenize(words))
    order = sorted(range(len(scores)), key=lambda k: scores[k], reverse=True)
    print(f"  words, tokens {r.tokenize(words)}")
    for rank, k in enumerate(order, start=1):
        if index["ids"][k] in target_ids:
            print(f"  words: rank {rank}, score {scores[k]:.2f} (best: {scores[order[0]]:.2f}, page {index['metas'][order[0]].get('page_imprimee')})")
    for rank, k in enumerate(order[:5], start=1):
        print(f"    words top {rank}: page {index['metas'][k].get('page_imprimee')}  score {scores[k]:.2f}")
