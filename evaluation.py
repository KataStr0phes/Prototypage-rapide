# Runs the test set through the whole chain and measures EX-11 to EX-14.
# Usage: py -3.13 evaluation.py                      (all questions)
#        py -3.13 evaluation.py --llm qwen2.5:7b     (another LLM, same questions)
#        py -3.13 evaluation.py --limit 10           (first 10 questions, quick check)
#        py -3.13 evaluation.py --types tableau,figure
# Results: tests_validation/resultats/evaluation_<date>.csv (one line per question,
# with two empty columns for the manual grading) and evaluation_<date>.md (summary).
import argparse
import csv
import os
import re
import statistics
import time
from datetime import datetime

import ingestion
import rag_engine as r

TARGETS = {"EX-11": 0.80, "EX-12": 0.90, "EX-13": 0.90, "EX-14": 20.0}


def norm(text: str) -> str:
    return re.sub(r"\s+", "", text.lower())


def number_forms_in(text: str) -> set[str]:
    forms = set()
    for tok in r.NUMBER_RE.findall(text):
        forms |= r.number_forms(tok)
    return forms


def answer_text(answer: str) -> str:
    """The answer without the citation labels ([S3] is not the value 3) and without the
    warnings added by the code (they quote values, sometimes the wrong ones)."""
    lines = [l for l in answer.splitlines() if not l.lstrip().startswith("⚠️")]
    return r.CITATION_GROUP_RE.sub(" ", "\n".join(lines))


def element_present(element: str, answer: str) -> bool:
    """An expected element is in the answer. 'a OR b' accepts either alternative.
    Pure numbers are compared whatever the writing (775,000 = 775 000 = 775000)."""
    answer = answer_text(answer)
    for alt in element.split(" OR "):
        alt = alt.strip()
        if re.fullmatch(r"[\d\s,.]+", alt):
            if r.number_forms(alt) & number_forms_in(answer):
                return True
        elif norm(alt) in norm(answer):
            return True
    return False


def pct(values: list[bool]) -> str:
    return f"{100 * sum(values) / len(values):.0f} % ({sum(values)}/{len(values)})" if values else "n/a"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jeu", default=os.path.join("tests_validation", "jeu_de_test.csv"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--types", default="", help="e.g. tableau,figure,texte,hors_doc")
    parser.add_argument("--llm", default="", help="Ollama model answering the questions, e.g. qwen2.5:7b")
    args = parser.parse_args()
    if args.llm:
        r.LLM_MODEL = args.llm  # compare LLMs without editing rag_engine.py

    with open(args.jeu, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    if args.types:
        rows = [row for row in rows if row["type"] in args.types.split(",")]
    if args.limit:
        rows = rows[: args.limit]

    collection = r.get_collection()
    docs = sorted({m["source"] for m in collection.get(include=["metadatas"])["metadatas"]})
    print(f"{len(rows)} questions, documents: {docs}, LLM: {r.LLM_MODEL}\n")

    results = []
    for n, row in enumerate(rows, start=1):
        t0 = time.time()
        try:
            res = r.query_rag_system(row["question"], docs, row["langue"])
            error = ""
        except Exception as exc:  # one failing question must not stop the evaluation
            res, error = {"answer": "", "sources": [], "refused": False}, str(exc)
        elapsed = time.time() - t0

        expected_pages = [p for p in row["pages_attendues"].split("|") if p]
        elements = [e for e in row["elements_attendus"].split("|") if e]
        refusal_expected = row["refus_attendu"] == "oui"
        answer = res.get("answer", "")
        refused = bool(res.get("refused"))
        retrieved = res.get("retrieved_pages", [])
        cited_sources = res.get("sources", []) if res.get("citation_ok") else []
        cited = [s.get("page_imprimee") for s in cited_sources]

        out = {
            "id": row["id"], "type": row["type"], "langue": row["langue"], "question": row["question"],
            "reponse_attendue": row["reponse_attendue"], "reponse_obtenue": answer,
            "refus_attendu": row["refus_attendu"], "refus_obtenu": "oui" if refused else "non",
            "pages_attendues": row["pages_attendues"], "pages_retrouvees": "|".join(map(str, retrieved)),
            "pages_citees": "|".join(map(str, cited)),
            "page_retrouvee": "", "page_citee": "", "citation_appuie": "", "elements_ok": "",
            "temps_s": f"{elapsed:.1f}", "similarite": f"{res.get('best_similarity', 0):.3f}",
            "avertissements": " / ".join(res.get("warnings", [])), "erreur": error,
            "note_manuelle_1": "", "note_manuelle_2": "",
        }
        if refusal_expected:
            status = "OK refus" if refused else "ECHEC: a répondu"
        else:
            out["page_retrouvee"] = "oui" if any(p in retrieved for p in expected_pages) else "non"
            out["page_citee"] = "oui" if any(p in cited for p in expected_pages) else "non"
            # A citation is also correct when the cited passage really contains the expected
            # values (e.g. a chart that prints the max takeoff weight, not only table 2-2)
            supports = bool(elements) and any(
                all(element_present(e, s.get("full_text", "")) for e in elements) for s in cited_sources)
            out["citation_appuie"] = "oui" if out["page_citee"] == "oui" or supports else "non"
            if elements:
                out["elements_ok"] = "oui" if not refused and all(element_present(e, answer) for e in elements) else "non"
            status = "REFUS A TORT" if refused else (
                f"citation {'ok' if out['citation_appuie'] == 'oui' else 'NON valide'}"
                + (f", valeurs {'ok' if out['elements_ok'] == 'oui' else 'FAUSSES/absentes'}" if elements else ""))
        print(f"[{n:>2}/{len(rows)}] {row['id']} {elapsed:5.1f}s  {status:40} {row['question'][:60]}")
        results.append(out)

    # Summary
    answerable = [x for x in results if x["refus_attendu"] != "oui"]
    out_of_doc = [x for x in results if x["refus_attendu"] == "oui"]
    with_elements = [x for x in answerable if x["elements_ok"]]
    answered = [x for x in answerable if x["refus_obtenu"] == "non"]
    times = [float(x["temps_s"]) for x in results]
    ex11 = [x["elements_ok"] == "oui" for x in with_elements]
    ex12 = [x["citation_appuie"] == "oui" for x in answered]
    ex13 = [x["refus_obtenu"] == "oui" for x in out_of_doc]
    median = statistics.median(times) if times else 0.0

    def verdict(key, values):
        if not values:
            return "n/a"
        return "✅" if sum(values) / len(values) >= TARGETS[key] else "❌"

    lines = [
        f"# Évaluation du {datetime.now():%Y-%m-%d %H:%M}",
        "",
        f"- Jeu de test : `{args.jeu}`, {len(results)} questions",
        f"- LLM : `{r.LLM_MODEL}`, embeddings : `{r.EMBED_MODEL}`, TOP_K = {r.TOP_K}, MIN_SIMILARITY = {r.MIN_SIMILARITY}",
        f"- Figures : ENABLE_VLM = {ingestion.ENABLE_VLM}, VLM_MODEL = `{ingestion.VLM_MODEL}`",
        "",
        "| Exigence | Mesure | Résultat | Objectif | |",
        "|---|---|---|---|---|",
        f"| EX-11 | Bonnes réponses (valeurs attendues présentes, contrôle automatique) | {pct(ex11)} | ≥ 80 % | {verdict('EX-11', ex11)} |",
        f"| EX-12 | Citations correctes (page attendue citée, ou passage cité contenant les valeurs attendues) | {pct(ex12)} | ≥ 90 % | {verdict('EX-12', ex12)} |",
        f"| EX-13 | Refus des questions hors documents | {pct(ex13)} | ≥ 90 % | {verdict('EX-13', ex13)} |",
        f"| EX-14 | Temps de réponse médian | {median:.1f} s | ≤ 20 s | {'✅' if median <= TARGETS['EX-14'] else '❌'} |",
        "",
        f"- Page attendue retrouvée parmi les passages (recherche) : {pct([x['page_retrouvee'] == 'oui' for x in answerable])}",
        f"- Refus à tort (questions du document refusées) : {pct([x['refus_obtenu'] == 'oui' for x in answerable])}",
        "",
        f"- Page attendue citée (strict) : {pct([x['page_citee'] == 'oui' for x in answered])}",
        "",
        "| Type | Questions | Citation ok | Valeurs ok | Refus ok |",
        "|---|---|---|---|---|",
    ]
    for t in sorted({x["type"] for x in results}):
        sub = [x for x in results if x["type"] == t]
        sub_ans = [x for x in sub if x["refus_attendu"] != "oui"]
        lines.append(
            f"| {t} | {len(sub)} | {pct([x['citation_appuie'] == 'oui' for x in sub_ans if x['refus_obtenu'] == 'non'])} "
            f"| {pct([x['elements_ok'] == 'oui' for x in sub_ans if x['elements_ok']])} "
            f"| {pct([x['refus_obtenu'] == 'oui' for x in sub if x['refus_attendu'] == 'oui'])} |")
    lines += [
        "",
        "EX-11 est mesuré ici automatiquement (valeurs attendues présentes dans la réponse).",
        "La notation officielle juste / partiel / faux se fait à deux, dans les colonnes",
        "`note_manuelle_1` et `note_manuelle_2` du fichier CSV.",
    ]
    summary = "\n".join(lines)
    print("\n" + summary)

    out_dir = os.path.join("tests_validation", "resultats")
    os.makedirs(out_dir, exist_ok=True)
    stamp = f"{datetime.now():%Y%m%d_%H%M}"
    with open(os.path.join(out_dir, f"evaluation_{stamp}.csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()), delimiter=";")
        writer.writeheader()
        writer.writerows(results)
    with open(os.path.join(out_dir, f"evaluation_{stamp}.md"), "w", encoding="utf-8") as f:
        f.write(summary + "\n")
    print(f"\nFichiers : {out_dir}{os.sep}evaluation_{stamp}.csv et .md")


if __name__ == "__main__":
    main()
