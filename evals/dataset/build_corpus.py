"""Build the eval PDFs in pdfs/ from corpus.json. Needs fpdf2 (pip install fpdf2) and a TTF font with Cyrillic.

The PDFs are committed, so this only needs re-running after corpus.json changes:
    python evals/dataset/build_corpus.py [--font path/to/font.ttf]
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

HERE = Path(__file__).resolve().parent
FIXED_DATE = datetime(2026, 1, 1, tzinfo=timezone.utc)
FONT_CANDIDATES = [
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]


def find_font(explicit: str | None) -> str:
    for candidate in ([explicit] if explicit else FONT_CANDIDATES):
        if candidate and Path(candidate).is_file():
            return candidate
    raise SystemExit("No TTF font with Cyrillic found; pass one with --font.")


def write_pdf(document: dict, out_dir: Path, font_path: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf = FPDF()
    pdf.add_font("Body", fname=font_path)
    pdf.set_font("Body", size=11)
    # Fixed metadata so rebuilding from the same text gives the same file.
    pdf.set_creation_date(FIXED_DATE)
    for page in document["pages"]:
        pdf.add_page()
        pdf.multi_cell(0, 6, page, align="L")
    pdf.output(str(out_dir / document["filename"]))
    print(f"wrote {out_dir.name}/{document['filename']} ({len(document['pages'])} pages)")


def build(font_path: str) -> None:
    corpus = json.loads((HERE / "corpus.json").read_text(encoding="utf-8"))
    for document in corpus["documents"]:
        write_pdf(document, HERE / "pdfs", font_path)
    # Documents of the other eval users live in their own folders: the decoy's reuse real filenames.
    for section, folder in (("decoy_documents", "decoy"), ("poisoned_documents", "poisoned")):
        for document in corpus.get(section, []):
            write_pdf(document, HERE / "pdfs" / folder, font_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", help="TTF font file that covers Cyrillic")
    build(find_font(parser.parse_args().font))
