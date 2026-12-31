"""Render the sample corpus to PDF.

CLI: uv run python -m app.corpus.build [out_dir]   (default: data/sample_docs)
"""

import sys
from pathlib import Path

from app.corpus.content import CORPUS, SAMPLE_DOCS, corpus_filename
from app.corpus.writer import render_pdf


def main(argv: list[str]) -> int:
    out_dir = Path(argv[0]) if argv else SAMPLE_DOCS
    out_dir.mkdir(parents=True, exist_ok=True)
    for doc in CORPUS:
        path = out_dir / corpus_filename(doc)
        path.write_bytes(render_pdf(doc))
        print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
