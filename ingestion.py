import os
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
            for page_num, page_data in enumerate(md_pages, start=1):
                if progress_callback:
                    progress_callback(doc_name, page_num, total_pages)

                md_text = page_data["text"].strip()
                image_paths = extract_page_images(doc, page_num - 1, doc_prefix)

                if not md_text:
                    continue

                chunks = splitter.split_text(md_text)
                embeddings = get_embeddings_batch(chunks)

                ids = [f"{doc_prefix}_p{page_num}_c{idx}" for idx in range(len(chunks))]
                metadatas = [
                    {
                        "source": doc_name,
                        "doc_hash": doc_hash,
                        "page": int(page_num),
                        "has_table": "|" in md_text,
                        "has_image": len(image_paths) > 0,
                        "image_paths": json.dumps(image_paths),
                    }
                    for _ in chunks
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