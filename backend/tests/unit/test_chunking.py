from pathlib import Path

import pytest

from app.rag.chunking import chunk_document, split_front_matter

FIXTURES = Path(__file__).parent.parent / "fixtures"
MINI = (FIXTURES / "mini_policy.md").read_text(encoding="utf-8")

pytestmark = pytest.mark.unit


def test_one_chunk_per_clause() -> None:
    chunks = chunk_document(MINI)

    assert [c.clause_id for c in chunks] == ["§2.1", "§2.2", "§3.4"]


def test_header_format() -> None:
    evidence = next(c for c in chunk_document(MINI) if c.clause_id == "§3.4")

    assert evidence.header == (
        "Refund Policy v3 (effective 2026-09-01) > §3 Damaged items > §3.4 Evidence"
    )
    assert evidence.embed_text == evidence.header + "\n" + evidence.text


def test_clause_kept_whole() -> None:
    chunk = next(c for c in chunk_document(MINI) if "unless" in c.text)

    assert "Unactivated keys are refunded in full." in chunk.text


def test_metadata_inherited() -> None:
    for c in chunk_document(MINI):
        assert c.doc_id == "refund-policy"
        assert c.version == "v3"
        assert c.is_current is True
        assert c.allowed_roles == ["employee", "support_agent", "finance_manager", "admin"]
        assert c.effective_date == "2026-09-01"


def test_parent_and_section_path() -> None:
    evidence = next(c for c in chunk_document(MINI) if c.clause_id == "§3.4")

    assert evidence.parent_id == "§3"
    assert evidence.section_path == ["§3 Damaged items", "§3.4 Evidence"]


def test_char_spans_cover_clause_text() -> None:
    _, body = split_front_matter(MINI)

    for c in chunk_document(MINI):
        assert body[c.char_start : c.char_end].strip() == c.text


def test_chunk_ids_stable_and_unique() -> None:
    first = [c.chunk_id for c in chunk_document(MINI)]
    second = [c.chunk_id for c in chunk_document(MINI)]

    assert first == second
    assert len(set(first)) == 3


def test_missing_front_matter_raises() -> None:
    with pytest.raises(ValueError, match="front matter"):
        chunk_document("## §2 Refund window\n### §2.1 Standard window\nText.\n")


def test_unknown_role_raises() -> None:
    bad = MINI.replace("allowed_roles: [employee,", "allowed_roles: [intern,")

    with pytest.raises(ValueError, match="intern"):
        chunk_document(bad)
