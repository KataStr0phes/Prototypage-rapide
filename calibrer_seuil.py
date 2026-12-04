# Prints the best similarity found for questions that ARE in the documents
# and questions that are NOT, to choose MIN_SIMILARITY in rag_engine.py.
# Usage: py -3.13 calibrer_seuil.py   (Ollama running, 777test.pdf indexed)
import rag_engine as r

DOC = "777test.pdf"
r.MIN_SIMILARITY = 0.0  # never refuse here: we want to see every score

IN_DOCS = [
    "What is the maximum design takeoff weight of the 777-300ER?",
    "Quelle est la masse maximale au décollage du 777-300ER ?",
    "Usable fuel capacity in liters?",
    "Quelle est la capacité de carburant utilisable en litres ?",
    "Clearance radius R3 of the 777-300ER",
    "Radius of relative stiffness for k = 200 and d = 10",
    "Payload range 777F",
    "Takeoff runway length 777-300ER standard day",
    "Combien de sièges en première classe sur le 777-300ER en configuration trois classes ?",
    "Main entry door clearances 777-200LR",
    "Quelle est l'envergure du 777-200LR ?",
]
OUT_OF_DOCS = [
    "What is the weather forecast in Paris tomorrow?",
    "Quelle est la météo à Paris demain ?",
    "What is the tire pressure of an Airbus A320 main gear?",
    "Comment remplacer une plaquette de frein sur un ATR 72 ?",
    "Who won the football world cup in 2018?",
    "What is the hydraulic pressure before engine start on the ALX-200?",
]

for label, questions in (("IN", IN_DOCS), ("OUT", OUT_OF_DOCS)):
    print(f"\n===== {label} =====")
    for q in questions:
        res = r.retrieve(q, [DOC])
        pages = [p["meta"].get("page_imprimee") for p in res["passages"][:3]]
        unknown = f"  UNKNOWN DESIGNATION {res['unknown']}" if res.get("unknown") else ""
        print(f"{res['best_similarity']:.3f}  top3={pages}  {q}{unknown}")
