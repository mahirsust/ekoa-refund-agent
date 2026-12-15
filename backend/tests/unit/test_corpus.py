from pathlib import Path

import pytest

from app.rag.chunking import chunk_document

SAMPLE_DOCS = Path(__file__).resolve().parents[3] / "data" / "sample_docs"

pytestmark = pytest.mark.unit


def _chunks(name: str):  # type: ignore[no-untyped-def]
    return chunk_document((SAMPLE_DOCS / name).read_text(encoding="utf-8"))


def test_refund_policy_v3_parses() -> None:
    chunks = _chunks("refund-policy-v3.md")

    assert len(chunks) >= 9
    ids = {c.clause_id for c in chunks}
    assert {"§2.1", "§2.3", "§3.4"} <= ids
    evidence = next(c for c in chunks if c.clause_id == "§3.4")
    assert "photo" in evidence.text
    assert "7 days" in evidence.text
    assert all(c.is_current and c.version == "v3" for c in chunks)
    assert set(chunks[0].allowed_roles) == {"employee", "support_agent", "finance_manager", "admin"}


def test_finance_doc_restricted() -> None:
    chunks = _chunks("finance-refund-controls.md")

    assert 4 <= len(chunks) <= 6
    for c in chunks:
        assert c.allowed_roles == ["finance_manager", "admin"]
        assert c.department == "finance"
