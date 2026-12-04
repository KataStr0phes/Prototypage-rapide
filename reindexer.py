# Re-indexes PDFs without the web interface, e.g. after a change of the indexing code.
# The old passages of each document are replaced; other documents are not touched.
# Usage: py -3.13 reindexer.py 777test.pdf [other.pdf ...]
# The PDF reading (pymupdf4llm) and the figure transcriptions are taken from the caches
# in data/: only the cleaning, the chunking and the embeddings are redone.
import os
import sys
import time

import ingestion


class _File:
    """What process_and_index_pdfs expects from an uploaded file: its name."""

    def __init__(self, name: str):
        self.name = name


def main():
    paths = sys.argv[1:]
    if not paths:
        print("Usage: py -3.13 reindexer.py file.pdf [other.pdf ...]")
        sys.exit(1)
    for path in paths:
        if not os.path.isfile(path):
            print(f"File not found: {path}")
            continue
        folder, name = os.path.split(os.path.abspath(path))
        report: list[str] = []
        t0 = time.time()

        def progress(doc, page, total):
            print(f"\r{doc}: page {page}/{total}", end="", flush=True)

        ingestion.process_and_index_pdfs(
            [_File(name)], folder, progress_callback=progress, report=report, force=True
        )
        print(f"\r{name}: indexed in {time.time() - t0:.0f} s" + " " * 20)
        for line in report:
            print(f"  {line}")


if __name__ == "__main__":
    main()
