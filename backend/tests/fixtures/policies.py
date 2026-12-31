"""Small policy documents for tests, held as data and rendered to PDF on demand."""

from app.corpus.model import PolicyClause, PolicyDoc, PolicySection
from app.corpus.writer import render_pdf
from app.rag.chunking import chunk_parsed
from app.rag.models import Chunk, DocumentMeta
from app.rag.pdf_parser import parse_pdf

ALL_ROLES = ["employee", "support_agent", "finance_manager", "admin"]


def _meta(**overrides: object) -> DocumentMeta:
    base: dict[str, object] = {
        "doc_id": "refund-policy",
        "title": "Refund Policy",
        "version": "v3",
        "effective_date": "2026-09-01",
        "is_current": True,
        "allowed_roles": ALL_ROLES,
        "department": "customer-service",
    }
    return DocumentMeta.model_validate(base | overrides)


MINI = PolicyDoc(
    meta=_meta(),
    sections=[
        PolicySection(
            number="§2",
            title="Refund window",
            clauses=[
                PolicyClause(
                    number="§2.1",
                    title="Standard window",
                    paragraphs=["Customers may request a refund within 30 days of delivery."],
                ),
                PolicyClause(
                    number="§2.2",
                    title="Opened software",
                    paragraphs=[
                        "Opened software is not refundable unless the licence key was never "
                        "activated. Unactivated keys are refunded in full."
                    ],
                ),
            ],
        ),
        PolicySection(
            number="§3",
            title="Damaged items",
            clauses=[
                PolicyClause(
                    number="§3.4",
                    title="Evidence",
                    paragraphs=[
                        "Refunds for damaged items require a photo of the damage taken within "
                        "7 days of delivery."
                    ],
                )
            ],
        ),
    ],
)

FINANCE_ONLY = PolicyDoc(
    meta=_meta(
        doc_id="finance-controls-test",
        title="Finance Controls",
        version="v1",
        effective_date="2026-07-01",
        allowed_roles=["finance_manager", "admin"],
        department="finance",
    ),
    sections=[
        PolicySection(
            number="§1",
            title="Chargebacks",
            clauses=[
                PolicyClause(
                    number="§1.1",
                    title="Chargeback reconciliation",
                    paragraphs=[
                        "Every Thursday finance reconciles the processor chargeback report "
                        "against ERP refunds."
                    ],
                ),
                PolicyClause(
                    number="§1.2",
                    title="Write-off reserve",
                    paragraphs=["The monthly write-off reserve is booked to ledger account 4790."],
                ),
            ],
        )
    ],
)

MINI_V2_SUPERSEDED = PolicyDoc(
    meta=_meta(version="v2", effective_date="2025-01-01", is_current=False),
    sections=[
        PolicySection(
            number="§2",
            title="Refund window",
            clauses=[
                PolicyClause(
                    number="§2.1",
                    title="Legacy window",
                    paragraphs=[
                        "Under the legacy rules customers had a grace period of 45 days after "
                        "delivery."
                    ],
                )
            ],
        )
    ],
)

# One clause whose single paragraph is long enough to run onto page 2.
LONG_CLAUSE = PolicyDoc(
    meta=_meta(doc_id="long-test", title="Long Clause Test", version="v1"),
    sections=[
        PolicySection(
            number="§1",
            title="Regional rules",
            clauses=[
                PolicyClause(
                    number="§1.1",
                    title="Every region",
                    paragraphs=[
                        " ".join(
                            f"Rule {i} applies to orders shipped to region {i}." for i in range(160)
                        )
                    ],
                )
            ],
        )
    ],
)

_rendered: dict[int, bytes] = {}


def pdf(doc: PolicyDoc) -> bytes:
    """`render_pdf`, cached per document object (these fixtures are module constants)."""
    if id(doc) not in _rendered:
        _rendered[id(doc)] = render_pdf(doc)
    return _rendered[id(doc)]


def chunks_of(doc: PolicyDoc) -> list[Chunk]:
    return chunk_parsed(parse_pdf(pdf(doc)))


def with_meta(doc: PolicyDoc, **updates: object) -> PolicyDoc:
    """A copy of `doc` with some metadata changed (e.g. version="v2")."""
    return doc.model_copy(update={"meta": doc.meta.model_copy(update=updates)})
