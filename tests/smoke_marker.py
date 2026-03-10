"""Smoke test for Marker parser on Jane Eyre PDF."""
import multiprocessing
import sys
import time

sys.path.insert(0, "A:/ML_WORK/ML_WORK/AirRag-v2/src")


def main():
    from pathlib import Path
    from airrag.ingest.parsers.marker_parser import parse_marker

    pdf_path = Path("A:/ML_WORK/ML_WORK/Data_for_AirRag/jane-eyre-charlotte-bronte.pdf")
    print(f"Testing Marker on: {pdf_path.name}")
    t0 = time.perf_counter()

    pages = list(parse_marker(pdf_path))
    elapsed = time.perf_counter() - t0

    print(f"Pages: {len(pages)}")
    print(f"Time: {elapsed:.1f}s")
    if pages:
        print(f"\n--- First page (page {pages[0].page_number}, {len(pages[0].text)} chars) ---")
        print(pages[0].text[:300])
        print(f"Chapter: {pages[0].chapter!r}")

        mid = len(pages) // 2
        print(f"\n--- Mid page (page {pages[mid].page_number}, {len(pages[mid].text)} chars) ---")
        print(pages[mid].text[:300])
        print(f"Chapter: {pages[mid].chapter!r}")

        print(f"\n--- Last page (page {pages[-1].page_number}, {len(pages[-1].text)} chars) ---")
        print(pages[-1].text[:300])
        print(f"Chapter: {pages[-1].chapter!r}")

        total_chars = sum(len(p.text) for p in pages)
        print(f"\nTotal chars: {total_chars:,}")
        print(f"Avg chars/page: {total_chars // len(pages):,}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
