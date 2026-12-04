import os
import re
import json
import shutil
import hashlib
import requests
import pymupdf
import pymupdf4llm
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

# % partie 1 : configuration et chemins
OLLAMA_URL = "http://localhost:11434"
EMBED_MODEL = "bge-m3"
ENABLE_VLM = False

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


def document_revision(doc: pymupdf.Document) -> str:
    """Fallback revision read on the first pages (cover / revision record)."""
    for i in range(min(3, len(doc))):
        m = REVISION_RE.search(" ".join(doc[i].get_text().split()))
        if m:
            return m.group(1)
    return ""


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
def process_and_index_pdfs(uploaded_files, session_dir: str, progress_callback=None) -> list[str]:
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    existing_meta = collection.get(include=["metadatas"])["metadatas"] or []
    already_indexed_hashes = {
        m.get("doc_hash") for m in existing_meta if m and m.get("doc_hash")
    }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1400,
        chunk_overlap=220,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    indexed_names = []

    for uf in uploaded_files:
        doc_name = uf.name
        pdf_path = os.path.join(session_dir, doc_name)
        if not os.path.exists(pdf_path):
            continue

        with open(pdf_path, "rb") as f:
            doc_hash = hashlib.md5(f.read()).hexdigest()

        if doc_hash in already_indexed_hashes:
            indexed_names.append(doc_name)
            continue

        doc_prefix = doc_hash[:8]
        md_pages = pymupdf4llm.to_markdown(pdf_path, page_chunks=True)
        total_pages = len(md_pages)

        with pymupdf.open(pdf_path) as doc:
            doc_rev = document_revision(doc)
            current_section = ""  # last heading seen, carried over from page to page

            for page_num, page_data in enumerate(md_pages, start=1):
                if progress_callback:
                    progress_callback(doc_name, page_num, total_pages)

                page = doc[page_num - 1]
                margins = read_page_margins(page)
                md_text = strip_margins(page_data["text"], margins)
                image_paths = extract_page_images(doc, page_num - 1, doc_prefix)

                if not md_text:
                    continue

                revision = margins["revision"] or doc_rev
                printed = margins["page_imprimee"] or str(page_num)
                figure = is_figure_page(page, md_text)

                if figure:
                    # Values drawn as vector paths or raster images are not in the text:
                    # say so explicitly, so the LLM points to the page instead of guessing.
                    md_text += (
                        f"\n\n[FIGURE] This page is a drawing or chart. Its values are not "
                        f"available as text. Refer to the figure on page {printed}."
                    )

                raw_chunks = splitter.split_text(md_text)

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
                        "doc_hash": doc_hash,
                        "page": int(page_num),
                        "page_imprimee": printed,
                        "revision": revision,
                        "section": section,
                        "is_figure": figure,
                        "has_table": "|---" in raw or raw.lstrip().startswith("|"),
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