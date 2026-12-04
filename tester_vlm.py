# Try the vision-model prompt on a few pages, without indexing anything.
# Usage: py -3.13 tester_vlm.py 777test.pdf 17 18 19 43   (PDF page numbers, not printed ones)
import sys
import time
import pymupdf
import ingestion

pdf_path, pages = sys.argv[1], [int(p) for p in sys.argv[2:]]
with pymupdf.open(pdf_path) as doc:
    for n in pages:
        page = doc[n - 1]
        h, w = page.rect.height, page.rect.width
        # Titles are at the top of the body: use them as context for the model
        top = pymupdf.Rect(0, ingestion.HEADER_ZONE * h, w, 0.22 * h)
        title = " ".join(page.get_text(clip=top).split())
        t0 = time.time()
        text = ingestion.describe_figure(page, title)
        print(f"\n===== PDF page {n} ({time.time() - t0:.1f} s): {title}\n{text}")
