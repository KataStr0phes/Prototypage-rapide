import os
import re
import json
import base64
import shutil
import hashlib
import time
from collections import Counter
import requests
import pymupdf
import pymupdf4llm
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# % partie 1 : configuration et chemins
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"

# Vision model used to transcribe drawing/chart pages at indexing time (runs locally in Ollama)
ENABLE_VLM = True
VLM_MODEL = "qwen2.5vl:7b"      # Apache 2.0 licence
VLM_DPI = 150                   # resolution of the page image sent to the model
VLM_CACHE_DIR = "./data/vlm_cache"  # transcriptions are kept: re-indexing does not redo them
MD_CACHE_DIR = "./data/md_cache"    # PDF read by pymupdf4llm, kept per file: the slowest step

CHROMA_PATH = "./chroma_db"
IMAGES_DIR = "./extracted_images"
COLLECTION_NAME = "aero_docs"

os.makedirs(CHROMA_PATH, exist_ok=True)
os.makedirs(IMAGES_DIR, exist_ok=True)

# Header / footer zones, as a fraction of the page height (tuned on Boeing ACAP docs)
HEADER_ZONE = 0.08
FOOTER_ZONE = 0.915
# A page whose body (headings excluded) is shorter than this is treated as a figure
FIGURE_MAX_BODY_CHARS = 80

# "2-3", "ii" or "12" (plain numbers limited to 3 digits so that years like 2024 are ignored)
PRINTED_PAGE_RE = re.compile(r"^(\d{1,2}-\d{1,3}|[ivxlc]{1,6}|\d{1,3})$")
REVISION_RE = re.compile(r"\bREV(?:ISION)?\s*:?\s*(?:REV\s+)?([A-Z0-9]{1,3})\b")
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


# % partie 1b : en-tetes, pieds de page et metadonnees
def _zone_text(page: pymupdf.Page, y0: float, y1: float) -> str:
    rect = pymupdf.Rect(0, y0, page.rect.width, y1)
    return " ".join(page.get_text(clip=rect).split())


def read_page_margins(page: pymupdf.Page) -> dict:
    """Read header/footer text and extract revision + printed page number."""
    h = page.rect.height
    header = _zone_text(page, 0, HEADER_ZONE * h)
    footer = _zone_text(page, FOOTER_ZONE * h, h)

    # Printed page number = rightmost footer word that looks like "2-3", "ii" or "12"
    words = page.get_text("words", clip=pymupdf.Rect(0, FOOTER_ZONE * h, page.rect.width, h))
    candidates = [w for w in words if PRINTED_PAGE_RE.match(w[4])]
    printed = max(candidates, key=lambda w: w[2])[4] if candidates else ""

    rev = REVISION_RE.search(footer) or REVISION_RE.search(header)
    return {
        "header": header,
        "footer": footer,
        "page_imprimee": printed,
        "revision": rev.group(1) if rev else "",
    }


def strip_margins(md_text: str, margins: dict) -> str:
    """Remove from the page markdown every line that belongs to the header or footer."""
    margin_txt = f"{margins['header']} {margins['footer']}".replace("**", "")
    kept = []
    for line in md_text.splitlines():
        norm = " ".join(line.replace("**", "").split())
        # Whole-token match, so that "A" does not match inside "All Rights"
        if norm and f" {norm} " in f" {margin_txt} ":
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def clean_heading(h: str) -> str:
    return " ".join(h.replace("**", "").replace("_", "").split())


def leading_heading(chunk: str) -> str:
    """Most specific heading among those at the very top of a chunk ("" if none)."""
    last = ""
    for line in chunk.splitlines():
        if not line.strip():
            continue
        m = HEADING_RE.match(line)
        if not m:
            break
        last = clean_heading(m.group(1))
    return last


def is_figure_page(page: pymupdf.Page, clean_md: str) -> bool:
    """Little text besides headings + vector drawings or images = drawing/chart page."""
    body = HEADING_RE.sub("", clean_md)
    body = " ".join(body.split())
    has_graphics = len(page.get_cdrawings()) > 50 or len(page.get_images()) > 0
    return len(body) < FIGURE_MAX_BODY_CHARS and has_graphics


# % partie 1c : decoupage en passages sans casser les tableaux
CHUNK_SIZE = 1400
TEXT_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=220,
    separators=["\n## ", "\n### ", "\n\n", "\n", " "],
)
TABLE_SEPARATOR_RE = re.compile(r"\|?(\s*:?-{3,}:?\s*\|)+\s*:?-*\s*")


def split_blocks(md_text: str) -> list[tuple[str, str]]:
    """Cut the page into ("table", ...) and ("text", ...) blocks, in reading order."""
    blocks, buf, in_table = [], [], False
    for line in md_text.splitlines():
        is_row = line.lstrip().startswith("|")
        if is_row != in_table and buf:
            blocks.append(("table" if in_table else "text", "\n".join(buf).strip()))
            buf = []
        in_table = is_row
        buf.append(line)
    if buf:
        blocks.append(("table" if in_table else "text", "\n".join(buf).strip()))
    return [(kind, b) for kind, b in blocks if b]


def fill_down_first_column(table: str) -> str:
    """'||LITERS|181,283|' under '|USABLE FUEL|U.S. GALLONS|...' gets 'USABLE FUEL' back."""
    out, previous = [], ""
    for line in table.splitlines():
        row = line.strip()
        # Remove exactly one border pipe on each side ("||LITERS|" keeps its empty 1st cell)
        row = row[1:] if row.startswith("|") else row
        row = row[:-1] if row.endswith("|") else row
        cells = row.split("|")
        if TABLE_SEPARATOR_RE.fullmatch(line.strip()) or len(cells) < 2:
            out.append(line)
            continue
        if cells[0].strip():
            previous = cells[0]
        elif previous:
            cells[0] = previous
            line = "|" + "|".join(cells) + "|"
        out.append(line)
    return "\n".join(out)


TABLE_MARK = "[TABLE]"
NUMERIC_CELL_RE = re.compile(r"[\d\s,.()\-/%*]+|N/A|-")


def _cells(line: str) -> list[str]:
    row = line.strip()
    row = row[1:] if row.startswith("|") else row
    row = row[:-1] if row.endswith("|") else row
    return [" ".join(c.replace("**", "").replace("<br>", " ").split()) for c in row.split("|")]


def page_words(page: pymupdf.Page) -> set[str]:
    return {w.strip(".,:;()*'\"").upper() for w in page.get_text().split()}


def _header_is_clean(header: list[str], first_row: list[str], n_label: int, words: set[str] | None) -> bool:
    """Reject headers cut in the middle of words ('PRESSUR | E ALTITUDE', 'R1 IN GE | NER AR')
    and headers spread over two rows (the first 'data' row holds FT / M / units)."""
    values = [c for c in first_row[n_label:] if c]
    if not values or sum(bool(NUMERIC_CELL_RE.fullmatch(v)) for v in values) < 0.5 * len(values):
        return False
    if words is None:
        return True
    for cell in header:
        for tok in cell.split():
            tok = tok.strip(".,:;()*'\"").upper()
            if tok and tok != "=" and tok not in words:
                return False
    return True


def linearize_table(table: str, words: set[str] | None = None) -> list[str] | None:
    """One line per row, every value next to its column name:
        - MAX DESIGN TAKEOFF WEIGHT, POUNDS: 777-200LR = 766,000 | 777-300ER = 775,000 | ...
    A 7B LLM reading the markdown grid picked the wrong row or column (777,000, the taxi
    weight, for the takeoff weight of the 777-300ER). Returns None when the header row is
    not clean (empty or merged header cells): the markdown table is then kept."""
    lines = [l for l in table.splitlines() if l.strip()]
    if len(lines) < 3 or not TABLE_SEPARATOR_RE.fullmatch(lines[1].strip()):
        return None
    header = _cells(lines[0])
    rows = [_cells(l) for l in lines[2:]]
    if len(header) < 2 or any(not h for h in header) or any(len(r) != len(header) for r in rows):
        return None

    def numeric(col: int) -> bool:
        values = [r[col] for r in rows if r[col]]
        return bool(values) and sum(bool(NUMERIC_CELL_RE.fullmatch(v)) for v in values) >= 0.6 * len(values)

    n_label = 1  # label columns: the first one, plus the next text columns
    while n_label < len(header) and not numeric(n_label):
        n_label += 1
    if n_label == len(header):
        return None  # text-only table: the markdown is clearer
    if not _header_is_clean(header, rows[0], n_label, words):
        return None
    records = []
    for r in rows:
        label = ", ".join(c for c in r[:n_label] if c)
        if n_label == 1 and numeric(0):
            label = f"{header[0]} = {label}"  # e.g. "d = 10.0" in the 7-20 table
        values = " | ".join(f"{h} = {v}" for h, v in zip(header[n_label:], r[n_label:]) if v)
        if values:
            records.append(f"- {label}: {values}")
    return records or None


def split_table(table: str, max_chars: int = CHUNK_SIZE, words: set[str] | None = None) -> list[str]:
    """Tables as self-contained rows when possible, otherwise as markdown.
    Never cut without the header: rows are grouped under a reminder of the columns."""
    table = fill_down_first_column(table)
    records = linearize_table(table, words)
    if records:
        head = f"{TABLE_MARK} Columns: {' | '.join(_cells(table.splitlines()[0]))}"
        pieces, current = [], []
        for rec in records:
            if current and len("\n".join([head] + current + [rec])) > max_chars:
                pieces.append("\n".join([head] + current))
                current = []
            current.append(rec)
        if current:
            pieces.append("\n".join([head] + current))
        return pieces
    if len(table) <= max_chars:
        return [table]
    lines = table.splitlines()
    n_head = 2 if len(lines) > 1 and TABLE_SEPARATOR_RE.fullmatch(lines[1].strip()) else 1
    header, rows = lines[:n_head], lines[n_head:]

    pieces, current = [], []
    for row in rows:
        if current and len("\n".join(header + current + [row])) > max_chars:
            pieces.append("\n".join(header + current))
            current = []
        current.append(row)
    if current:
        pieces.append("\n".join(header + current))
    return pieces


def split_row_labels(page: pymupdf.Page) -> list[list[str]]:
    """Row labels written on several lines inside ONE merged cell, as PyMuPDF's table
    detection sees them: 'MAX DESIGN\nTAKEOFF WEIGHT' spanning the POUNDS and KILOGRAMS rows."""
    labels = []
    try:
        tables = page.find_tables().tables
    except Exception:
        return labels
    for table in tables:
        for row in table.extract():
            cell = row[0] if row else None
            if cell and "\n" in cell:
                parts = [" ".join(p.split()) for p in cell.split("\n") if p.strip()]
                # Word labels only: on page 7-20 the detection merges number cells
                # ("6.0\n6.5\n7.0\n7.5"), which must not become one label
                if 2 <= len(parts) <= 4 and all(re.search(r"[A-Za-z]{2}", p) for p in parts):
                    labels.append(parts)
    return labels


def _first_cell(line: str) -> str | None:
    row = line.strip()
    if not row.startswith("|") or TABLE_SEPARATOR_RE.fullmatch(row):
        return None
    cell = row[1:].split("|")[0].replace("**", "").replace("<br>", " ")
    return " ".join(cell.split())


def merge_split_row_labels(md_text: str, labels: list[list[str]]) -> str:
    """The markdown spreads the lines of a merged label over several rows:
        |MAX DESIGN|POUNDS|766,000|...         <- says only "MAX DESIGN"
        |TAKEOFF WEIGHT|KILOGRAMS|347,451|...
    and the LLM picked the first "MAX DESIGN" row (taxi weight) for the takeoff weight.
    Every row of such a label gets the full label: "MAX DESIGN TAKEOFF WEIGHT".
    Rows are matched on their joined text (a cell may hold two lines: 'A<br>B')."""
    lines = md_text.splitlines()
    for parts in labels:
        full = " ".join(parts)
        i = 0
        while i < len(lines):
            joined, j = "", i
            while j < len(lines):
                cell = _first_cell(lines[j])
                if not cell:
                    break
                joined = f"{joined} {cell}".strip()
                if not full.startswith(joined):
                    break
                if joined == full:
                    if j > i:  # only labels really split over 2 rows or more
                        for k in range(i, j + 1):
                            row = lines[k].strip()[1:]
                            lines[k] = "|" + full + "|" + row.split("|", 1)[1]
                    break
                j += 1
            i += 1
    return "\n".join(lines)


def ends_with_heading(text: str) -> str:
    """Return the trailing heading lines of a chunk (to move them to the next one)."""
    lines = text.rstrip().splitlines()
    tail = []
    while lines and (HEADING_RE.match(lines[-1]) or not lines[-1].strip()):
        tail.insert(0, lines.pop())
    return "\n".join(tail).strip() if any(l.strip() for l in tail) else ""


def chunk_page(md_text: str, max_chars: int = CHUNK_SIZE, words: set[str] | None = None) -> list[str]:
    """Split one page into passages: tables are never cut without their header.
    `words`: the words printed on the page, to check table headers before linearizing."""
    pieces = []
    for kind, block in split_blocks(md_text):
        if kind == "table":
            pieces.extend(split_table(block, max_chars, words))
        else:
            pieces.extend(TEXT_SPLITTER.split_text(block))

    # Pack small consecutive pieces together, up to max_chars
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > max_chars:
            # Do not leave a heading alone at the end of a chunk: it belongs to what follows
            tail = ends_with_heading(current)
            if tail:
                current = current.rstrip()[: -len(tail)].rstrip()
                piece = f"{tail}\n\n{piece}"  # may slightly exceed max_chars: acceptable
            if current:
                chunks.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]


def document_revision(doc: pymupdf.Document) -> str:
    """Fallback revision read on the first pages (cover / revision record)."""
    for i in range(min(3, len(doc))):
        m = REVISION_RE.search(" ".join(doc[i].get_text().split()))
        if m:
            return m.group(1)
    return ""


# % partie 1d : identite du document et comparaison des revisions
# Document number: letters + digits + dash, e.g. "D6-58329-2" (a page number like "2-3" has no letter)
DOC_TOKEN_RE = re.compile(r"^(?=.*[A-Z])(?=.*\d)[A-Z0-9]+(?:-[A-Z0-9]+)+$")


def identify_document(doc: pymupdf.Document, doc_name: str) -> tuple[str, str]:
    """Return (doc_id, revision) of the whole document.

    doc_id = token repeated in the header/footer of most pages (the document number),
    otherwise the file name. revision = most frequent footer revision, otherwise the cover one.
    """
    step = max(1, len(doc) // 30)
    sample = range(0, len(doc), step)
    id_counts, rev_counts = Counter(), Counter()
    for i in sample:
        m = read_page_margins(doc[i])
        tokens = (m["header"] + " " + m["footer"]).split()
        id_counts.update({t for t in tokens if DOC_TOKEN_RE.match(t)})
        if m["revision"]:
            rev_counts[m["revision"]] += 1

    doc_id = ""
    if id_counts:
        token, count = id_counts.most_common(1)[0]
        if count >= 0.6 * len(sample):
            doc_id = token
    if not doc_id:
        doc_id = os.path.splitext(doc_name)[0]

    revision = rev_counts.most_common(1)[0][0] if rev_counts else document_revision(doc)
    return doc_id, revision


def revision_key(rev: str) -> tuple:
    """Sortable key: '9' < '10' (numbers), 'G' < 'H' < 'AA' (letters)."""
    rev = (rev or "").strip().upper()
    if rev.isdigit():
        return (0, int(rev), "")
    return (1, len(rev), rev)


def remove_document(collection, doc_id: str) -> None:
    """Delete every passage and extracted image of a document."""
    old = collection.get(where={"doc_id": doc_id}, include=["metadatas"])
    for prefix in {m["doc_hash"][:8] for m in old["metadatas"] if m.get("doc_hash")}:
        if os.path.isdir(IMAGES_DIR):
            for f in os.listdir(IMAGES_DIR):
                if f.startswith(prefix + "_"):
                    os.remove(os.path.join(IMAGES_DIR, f))
    if old["ids"]:
        collection.delete(ids=old["ids"])


# % partie 1e : lecture des figures par un modele de vision local
# v1 guessed names ("Height" for a horizontal dimension), v2 invented dimension ends, looped and
# copied the example value onto a chart. The 7B model reads printed text well, but cannot say
# reliably what a dimension measures: v3 only asks it to COPY printed text.
VLM_PROMPT = """Copy the text printed on this page of an aircraft technical manual.
Page title: {title}

Rules:
- Copy ONLY text that is printed on the image, exactly as printed. Do not describe the drawing.
- Dimension values: list each value printed on the drawing once, as printed, without saying what it measures.
- Charts: copy the title, axis titles, legend and notes. Never read values from the curves.
- Tables: copy them as markdown tables.
- Never repeat a line. Ignore the graphic scale bar.
Answer as a markdown list, without introduction."""
VLM_MAX_LINES = 60  # safety net against repetition loops


def vlm_available() -> bool:
    """True if Ollama answers and the vision model is pulled."""
    try:
        resp = requests.get(f"{OLLAMA_URL}/api/tags", timeout=5)
        names = {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception:
        return False
    return VLM_MODEL in names or f"{VLM_MODEL}:latest" in names


def describe_figure(page: pymupdf.Page, title: str) -> str:
    """Send the page body (without header/footer) as an image to the vision model."""
    h, w = page.rect.height, page.rect.width
    body = pymupdf.Rect(0, HEADER_ZONE * h, w, FOOTER_ZONE * h)
    png = page.get_pixmap(dpi=VLM_DPI, clip=body).tobytes("png")
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": VLM_MODEL,
            "messages": [{
                "role": "user",
                "content": VLM_PROMPT.format(title=title or "unknown"),
                "images": [base64.b64encode(png).decode("ascii")],
            }],
            "stream": False,
            "keep_alive": "2m",
            # num_predict stops a repetition loop (v2 looped until the context was full)
            "options": {"temperature": 0.0, "num_ctx": 8192, "num_predict": 800, "repeat_penalty": 1.2},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return clean_transcription(resp.json()["message"]["content"])


def clean_transcription(text: str) -> str:
    """Drop repeated lines and cut overly long outputs (repetition loops)."""
    seen, kept = set(), []
    for line in text.strip().splitlines():
        key = " ".join(line.lower().split())
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(line.rstrip())
        if len(kept) >= VLM_MAX_LINES:
            break
    return "\n".join(kept)


def vlm_cache_path(doc_hash: str) -> str:
    """One cache file per document AND per prompt/model/dpi: changing the prompt redoes the figures."""
    settings = hashlib.md5(f"{VLM_MODEL}|{VLM_DPI}|{VLM_PROMPT}".encode()).hexdigest()[:8]
    return os.path.join(VLM_CACHE_DIR, f"{doc_hash}_{settings}.json")


def load_vlm_cache(doc_hash: str) -> dict:
    path = vlm_cache_path(doc_hash)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_vlm_cache(doc_hash: str, cache: dict) -> None:
    os.makedirs(VLM_CACHE_DIR, exist_ok=True)
    with open(vlm_cache_path(doc_hash), "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=1)


def read_markdown_pages(pdf_path: str, doc_hash: str) -> list[str]:
    """Markdown of every page. pymupdf4llm takes ~1 min for 178 pages (4+ min for 1,506):
    the result is cached per file and per pymupdf4llm version, so re-indexing after a
    change of the cleaning/chunking code does not read the PDF again."""
    path = os.path.join(MD_CACHE_DIR, f"{doc_hash}_{pymupdf4llm.__version__}.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    pages = [p["text"] for p in pymupdf4llm.to_markdown(pdf_path, page_chunks=True)]
    os.makedirs(MD_CACHE_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(pages, f, ensure_ascii=False)
    return pages


# % partie 2 : embeddings et extraction d'images
def get_embeddings_batch(texts: list[str]) -> list[list[float]]:
    resp = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={
            "model": EMBED_MODEL,
            "input": texts,
            "options": {"num_ctx": 4096},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["embeddings"]


def extract_page_images(doc: pymupdf.Document, page_num: int, doc_prefix: str) -> list[str]:
    page = doc[page_num]
    saved_paths = []

    for img_idx, img_info in enumerate(page.get_images(full=True)):
        xref = img_info[0]
        base_image = doc.extract_image(xref)
        if not base_image or base_image["width"] < 150 or base_image["height"] < 150:
            continue

        filename = f"{doc_prefix}_p{page_num + 1}_fig{img_idx + 1}.png"
        filepath = os.path.join(IMAGES_DIR, filename)

        pix = pymupdf.Pixmap(base_image["image"])
        if pix.n - pix.alpha > 3:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
        pix.save(filepath)
        saved_paths.append(filepath)

    return saved_paths


def reset_chromadb():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    if os.path.exists(IMAGES_DIR):
        shutil.rmtree(IMAGES_DIR, ignore_errors=True)
        os.makedirs(IMAGES_DIR, exist_ok=True)


# % partie 3 : indexation incrementale sans re-traiter l'existant
def process_and_index_pdfs(uploaded_files, session_dir: str, progress_callback=None,
                           report: list[str] | None = None, force: bool = False) -> list[str]:
    """Index new PDFs. A new revision of an indexed document replaces the old one (EX-09).
    force=True re-indexes a file already indexed (after a change of the indexing code).
    Messages for the user are appended to `report` when it is given."""
    if report is None:
        report = []
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_meta = collection.get(include=["metadatas"])["metadatas"] or []
    already_indexed_hashes = {
        m.get("doc_hash") for m in existing_meta if m and m.get("doc_hash")
    }

    indexed_names = []

    use_vlm = ENABLE_VLM and vlm_available()
    if ENABLE_VLM and not use_vlm:
        report.append(
            f"Vision model {VLM_MODEL} not available in Ollama (ollama pull {VLM_MODEL}): "
            "figures are indexed with their title only."
        )

    for uf in uploaded_files:
        doc_name = uf.name
        pdf_path = os.path.join(session_dir, doc_name)
        if not os.path.exists(pdf_path):
            continue

        with open(pdf_path, "rb") as f:
            doc_hash = hashlib.md5(f.read()).hexdigest()

        if doc_hash in already_indexed_hashes and not force:
            indexed_names.append(doc_name)
            continue

        with pymupdf.open(pdf_path) as doc:
            doc_id, doc_rev = identify_document(doc, doc_name)

        # Same document already indexed? Keep only the most recent revision (EX-09)
        previous = collection.get(where={"doc_id": doc_id}, include=["metadatas"])["metadatas"]
        old_revs = sorted({m.get("doc_revision", "") for m in previous}, key=revision_key)
        if old_revs:
            newest_old = old_revs[-1]
            if revision_key(newest_old) > revision_key(doc_rev):
                report.append(
                    f"{doc_name}: REV {doc_rev} is older than the indexed REV {newest_old} "
                    f"of {doc_id}. Not indexed."
                )
                continue
            remove_document(collection, doc_id)
            if old_revs == [doc_rev]:
                report.append(f"{doc_id} REV {doc_rev}: re-indexed ({doc_name}).")
            else:
                report.append(f"{doc_id}: REV {', '.join(old_revs)} replaced by REV {doc_rev} ({doc_name}).")
        if force:
            old_ids = collection.get(where={"doc_hash": doc_hash})["ids"]
            if old_ids:  # passages indexed before doc_id existed
                collection.delete(ids=old_ids)

        # The time in the ids makes every indexing run unique: the search cache (BM25)
        # of a running app notices that the passages changed, even for the same file
        doc_prefix = f"{doc_hash[:8]}_{int(time.time())}"
        md_pages = [{"text": t} for t in read_markdown_pages(pdf_path, doc_hash)]
        total_pages = len(md_pages)

        vlm_cache = load_vlm_cache(doc_hash) if use_vlm else {}

        with pymupdf.open(pdf_path) as doc:
            current_section = ""  # last heading seen, carried over from page to page

            for page_num, page_data in enumerate(md_pages, start=1):
                if progress_callback:
                    progress_callback(doc_name, page_num, total_pages)

                page = doc[page_num - 1]
                margins = read_page_margins(page)
                md_text = strip_margins(page_data["text"], margins)
                if "|" in md_text:  # tables: repair labels split over several rows
                    md_text = merge_split_row_labels(md_text, split_row_labels(page))
                image_paths = extract_page_images(doc, page_num - 1, doc_prefix)

                if not md_text:
                    continue

                revision = margins["revision"] or doc_rev
                printed = margins["page_imprimee"] or str(page_num)
                figure = is_figure_page(page, md_text)

                transcription = ""
                if figure and use_vlm:
                    key = str(page_num)
                    if key not in vlm_cache:
                        titles = [clean_heading(t) for t in HEADING_RE.findall(md_text)]
                        try:
                            vlm_cache[key] = describe_figure(page, titles[-1] if titles else current_section)
                            save_vlm_cache(doc_hash, vlm_cache)  # saved page by page
                        except Exception as exc:  # one failing page must not stop the indexing
                            print(f"[VLM] page {page_num}: {exc}")  # not cached: retried next time
                    transcription = vlm_cache.get(key, "")

                if figure and transcription:
                    # Text read on the image by the vision model: useful, but may contain errors
                    md_text += (
                        f"\n\n[FIGURE TEXT] Text printed on the figure on page {printed}, copied by a "
                        f"vision model. What each dimension value measures is NOT stated here: "
                        f"it must be read on the figure.\n"
                        f"{transcription}"
                    )
                elif figure:
                    # Values drawn as vector paths or raster images are not in the text:
                    # say so explicitly, so the LLM points to the page instead of guessing.
                    md_text += (
                        f"\n\n[FIGURE] This page is a drawing or chart. Its values are not "
                        f"available as text. Refer to the figure on page {printed}."
                    )

                raw_chunks = chunk_page(md_text, words=page_words(page))

                chunks, sections = [], []
                for raw in raw_chunks:
                    headings = [clean_heading(h) for h in HEADING_RE.findall(raw)]
                    # A chunk that starts with headings belongs to the most specific one
                    section = leading_heading(raw) or current_section
                    if headings:
                        current_section = headings[-1]

                    # Context header: makes each passage understandable on its own
                    ctx = f"[{doc_name} | {section or 'n/a'} | page {printed} | REV {revision or '?'}]"
                    chunks.append(f"{ctx}\n{raw}")
                    sections.append(section)

                embeddings = get_embeddings_batch(chunks)

                ids = [f"{doc_prefix}_p{page_num}_c{idx}" for idx in range(len(chunks))]
                metadatas = [
                    {
                        "source": doc_name,
                        "doc_id": doc_id,
                        "doc_revision": doc_rev,
                        "doc_hash": doc_hash,
                        "page": int(page_num),
                        "page_imprimee": printed,
                        "revision": revision,
                        "section": section,
                        "is_figure": figure,
                        "vlm": bool(transcription),  # passage text partly written by the vision model
                        "has_table": "|---" in raw or raw.lstrip().startswith("|") or TABLE_MARK in raw,
                        "has_image": len(image_paths) > 0,
                        "image_paths": json.dumps(image_paths),
                    }
                    for raw, section in zip(raw_chunks, sections)
                ]

                collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    documents=chunks,
                    metadatas=metadatas,
                )

        already_indexed_hashes.add(doc_hash)
        indexed_names.append(doc_name)

    return indexed_names