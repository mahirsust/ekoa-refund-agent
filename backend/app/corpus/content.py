# ruff: noqa: E501  (policy text is prose data; long string literals are kept whole)
"""The sample corpus: six policy documents held as data.

`uv run python -m app.corpus.build` renders them to `data/sample_docs/*.pdf`; a unit test
fails if the committed PDFs drift from this file. Refund Policy v3 and Finance Refund
Controls are word for word the slice 1 documents, so the seed cases still mean what they say.
"""

from app.core.config import REPO_ROOT
from app.corpus.model import PolicyClause, PolicyDoc, PolicySection
from app.rag.models import DocumentMeta

SAMPLE_DOCS = REPO_ROOT / "data" / "sample_docs"

ALL_ROLES = ["employee", "support_agent", "finance_manager", "admin"]
STAFF_ROLES = ["support_agent", "finance_manager", "admin"]
FINANCE_ROLES = ["finance_manager", "admin"]


def _clause(number: str, title: str, *paragraphs: str) -> PolicyClause:
    return PolicyClause(number=number, title=title, paragraphs=list(paragraphs))


def _section(number: str, title: str, clauses: list[PolicyClause]) -> PolicySection:
    return PolicySection(number=number, title=title, clauses=clauses)


def corpus_filename(doc: PolicyDoc) -> str:
    return f"{doc.meta.doc_id}-{doc.meta.version}.pdf"


_REFUND_V3_SECTIONS = [
    _section(
        "§1",
        "Scope",
        [
            _clause(
                "§1.1",
                "Who this policy covers",
                "This policy applies to every order placed on the Company's online store and delivered to a customer in a country where the Company sells. It does not apply to orders placed through third-party marketplaces, which follow the marketplace's own refund rules.",
            ),
            _clause(
                "§1.2",
                "Definitions",
                '"Delivery date" is the date the carrier records the parcel as delivered. "Amount paid" is the total the customer was charged for the item, including tax and excluding shipping, after any discounts and store credit were applied.',
            ),
        ],
    ),
    _section(
        "§2",
        "Refund window",
        [
            _clause(
                "§2.1",
                "Standard window",
                "Customers may request a refund within 30 days of the delivery date. A request made on day 31 or later is outside the refund window and is declined, unless §3 applies because the item arrived damaged and the damage was reported in time.",
            ),
            _clause(
                "§2.2",
                "Proof of purchase",
                "Every refund needs an order number from the Company's store. Receipts from other retailers are not accepted, and an order number that does not match the customer's account is treated as missing.",
            ),
            _clause(
                "§2.3",
                "Amount cap",
                "A refund may never exceed the amount paid for the item. Partial refunds are allowed when only part of an order is returned. Shipping charges are refunded only when the item arrived damaged or the Company sent the wrong item.",
            ),
            _clause(
                "§2.4",
                "Refund method",
                "Refunds go back to the original payment method. Card refunds usually appear within 5 to 10 business days of approval. If the original card has expired, the customer receives store credit for the same amount.",
            ),
        ],
    ),
    _section(
        "§3",
        "Damaged items",
        [
            _clause(
                "§3.1",
                "What counts as damaged",
                "An item is damaged if it arrives physically broken, cracked, dented or with parts missing, or if it does not power on out of the box. Wear caused after delivery, such as drops or water exposure, is not damage under this policy.",
            ),
            _clause(
                "§3.2",
                "Reporting damage",
                "Customers report damage through the order page or by contacting support. The report must name the order number and describe the damage. Support agents log the report on the order before any refund is considered.",
            ),
            _clause(
                "§3.3",
                "Replacement or refund",
                "For a damaged item the customer may choose a replacement or a refund. If the item is out of stock, a refund is offered. A damaged item does not need to be returned unless support asks for it.",
            ),
            _clause(
                "§3.4",
                "Evidence",
                "Refunds for damaged items require a photo of the damage taken within 7 days of delivery. Without a photo, support asks the customer to send one; the refund stays on hold until it arrives. A photo taken after the 7-day period is not accepted as evidence of damage on arrival.",
            ),
        ],
    ),
    _section(
        "§4",
        "Exclusions",
        [
            _clause(
                "§4.1",
                "Opened software",
                "Opened software is not refundable unless the licence key was never activated. Unactivated keys are refunded in full; activated keys are not refunded.",
            ),
            _clause(
                "§4.2",
                "Final-sale items",
                'Items marked "final sale" at checkout cannot be refunded, unless they arrived damaged as defined in §3.1.',
            ),
            _clause(
                "§4.3",
                "Gift cards",
                "Gift cards and store credit are never refundable or exchangeable for cash.",
            ),
        ],
    ),
    _section(
        "§5",
        "Approval",
        [
            _clause(
                "§5.1",
                "Approval limits",
                "A support agent may approve a refund of up to $500.00 on their own. A refund above $500.00 must be approved by a finance manager before it is issued.",
            ),
            _clause(
                "§5.2",
                "Escalation",
                "When a refund needs finance approval, the support agent submits it with the order details and the policy checks. The customer is told the request is under review and receives an answer within 2 business days.",
            ),
        ],
    ),
]

_FINANCE_SECTIONS = [
    _section(
        "§1",
        "Reserves",
        [
            _clause(
                "§1.1",
                "Monthly write-off reserve",
                "Finance holds a monthly refund write-off reserve of $18,500, booked to general ledger account 4790. Refunds that cannot be recovered from a carrier or supplier are written off against this reserve.",
            ),
            _clause(
                "§1.2",
                "Reserve review",
                "The finance manager reviews reserve usage on the third business day of each month. If usage passes 80% of the reserve before the 20th of the month, the finance manager notifies the CFO and approves every further refund above $200.00 personally.",
            ),
        ],
    ),
    _section(
        "§2",
        "Chargebacks",
        [
            _clause(
                "§2.1",
                "Chargeback reconciliation",
                "Every Thursday, finance matches the payment processor's chargeback report against the refunds recorded in the ERP. A chargeback with no matching refund is disputed with the processor within 10 days; a chargeback that matches an issued refund is flagged as a possible double refund.",
            ),
            _clause(
                "§2.2",
                "Double-refund recovery",
                "When a customer has received both a refund and a chargeback for the same order, finance contacts the customer within 5 business days to recover the duplicate amount. Unrecovered amounts after 60 days are written off against the reserve in §1.1.",
            ),
        ],
    ),
    _section(
        "§3",
        "Controls",
        [
            _clause(
                "§3.1",
                "Segregation of duties",
                "The person who submits a refund may not approve it when approval by a finance manager is required. Finance managers may not approve refunds on orders placed with their own accounts.",
            ),
            _clause(
                "§3.2",
                "Monthly sample audit",
                "Each month, finance audits a random sample of 25 approved refunds, checking the order details, the cited policy clauses and the approver against the audit log.",
            ),
        ],
    ),
]


# Refund Policy v2: the v3 layout with the rules that v3 changed.
_V2_CHANGES = {
    "§2.1": (
        "Customers may request a refund within 14 days of the delivery date. A request made "
        "on day 15 or later is outside the refund window and is declined, unless §3 applies "
        "because the item arrived damaged and the damage was reported in time."
    ),
    "§3.4": (
        "Refunds for damaged items require a photo of the damage taken within 3 days of "
        "delivery. Without a photo taken in that period, the damage refund is declined."
    ),
    "§5.1": (
        "A support agent may approve a refund of up to $300.00 on their own. A refund above "
        "$300.00 must be approved by a finance manager before it is issued."
    ),
}

_REFUND_V2_SECTIONS = [
    _section(
        s.number,
        s.title,
        [
            _clause(c.number, c.title, _V2_CHANGES[c.number])
            if c.number in _V2_CHANGES
            else c.model_copy(deep=True)
            for c in s.clauses
        ],
    )
    for s in _REFUND_V3_SECTIONS
]

_RETURNS_SECTIONS = [
    _section(
        "§1",
        "Starting a return",
        [
            _clause(
                "§1.1",
                "Return requests",
                "To return a product, the customer starts a return from the order page and chooses "
                "the items being returned. Starting a return does not by itself approve a refund; "
                "refunds follow the Refund Policy.",
            ),
            _clause(
                "§1.2",
                "Prepaid return label",
                "Once a return is started, the customer receives a prepaid return label by email. "
                "The label is valid for 14 days from the day it is issued, and an expired label can "
                "be reissued once from the order page.",
            ),
            _clause(
                "§1.3",
                "Products that cannot be returned",
                "Gift cards, opened software with an activated licence key and items marked final "
                "sale cannot be returned. The order page does not offer a return label for them.",
            ),
        ],
    ),
    _section(
        "§2",
        "Packing and drop-off",
        [
            _clause(
                "§2.1",
                "Packing",
                "Products should be returned in their original packaging where possible, with all "
                "accessories, manuals and cables. A product returned with missing parts may be "
                "refunded only in part.",
            ),
            _clause(
                "§2.2",
                "Drop-off",
                "The customer drops the parcel at any partner carrier location within 14 days of "
                "the label being issued. The carrier scans the label at drop-off, and that scan "
                "date counts as the return date.",
            ),
            _clause(
                "§2.3",
                "Home collection",
                "Customers returning a large item over 20 kg can book a home collection instead of "
                "a drop-off. Collection is free and must be booked from the order page at least 2 "
                "business days ahead.",
            ),
        ],
    ),
    _section(
        "§3",
        "Return shipping costs",
        [
            _clause(
                "§3.1",
                "Who pays return shipping",
                "Return shipping is paid by the customer and deducted from the refund, unless the "
                "item arrived damaged or the Company sent the wrong item, in which case return "
                "shipping is free.",
            ),
            _clause(
                "§3.2",
                "Restocking fee",
                "The Company does not charge a restocking fee on any return.",
            ),
        ],
    ),
    _section(
        "§4",
        "After the return arrives",
        [
            _clause(
                "§4.1",
                "Warehouse inspection",
                "Returned products are inspected at the returns warehouse within 3 business days of "
                "arrival. The inspection result is recorded on the order before a refund is issued.",
            ),
            _clause(
                "§4.2",
                "Exchanges",
                "An exchange for a different size or colour is handled as a return followed by a "
                "new order. The new order is paid when it is placed, and the returned product is "
                "refunded after inspection.",
            ),
        ],
    ),
]

_PROCEDURES_SECTIONS = [
    _section(
        "§1",
        "Before a refund",
        [
            _clause(
                "§1.1",
                "Identity check",
                "Before discussing or issuing any refund, the support agent confirms the customer's "
                "identity by matching the order number and the email address on the customer's "
                "account. If either does not match, the agent stops and asks the customer to write "
                "in from the account email.",
            ),
            _clause(
                "§1.2",
                "Order review",
                "The agent opens the order in the ERP and checks the delivery date, the amount paid "
                "and any earlier refunds on the same order before applying the Refund Policy.",
            ),
        ],
    ),
    _section(
        "§2",
        "Reason codes",
        [
            _clause(
                "§2.1",
                "Recording a reason",
                "Every refund request is recorded with exactly one reason code. The code drives "
                "reporting and must match the policy clause the decision relies on.",
            ),
            _clause(
                "§2.2",
                "Code list",
                "Use RC-DMG for an item that arrived damaged, RC-LATE for a request made outside "
                "the refund window, RC-WRONG when the Company sent the wrong item, and RC-SW for "
                "opened or activated software.",
            ),
            _clause(
                "§2.3",
                "Declined requests",
                "A request declined under the policy is still recorded with its reason code and "
                "the clause that caused the decline, for example RC-LATE with Refund Policy §2.1.",
            ),
        ],
    ),
    _section(
        "§3",
        "Escalation",
        [
            _clause(
                "§3.1",
                "Finance escalation",
                "A refund above the support agent's approval limit is escalated with code ESC-FIN. "
                "The agent attaches the order details, the reason code and the policy checks, and "
                "does not promise the customer an outcome.",
            ),
            _clause(
                "§3.2",
                "Escalation timing",
                "ESC-FIN escalations are submitted on the same business day the request is "
                "received, and finance answers within 2 business days.",
            ),
            _clause(
                "§3.3",
                "Suspected fraud",
                "If the agent suspects fraud, such as three or more damage claims on one account "
                "within 90 days, the agent escalates to a finance manager instead of issuing the "
                "refund, even when the amount is within the agent's own limit.",
            ),
        ],
    ),
    _section(
        "§4",
        "Customer communication",
        [
            _clause(
                "§4.1",
                "Refund confirmation",
                "After a refund is approved, the agent sends the standard confirmation email. It "
                "states the amount, the payment method and that card refunds take 5 to 10 business "
                "days to appear.",
            ),
        ],
    ),
]

_MATRIX_SECTIONS = [
    _section(
        "§1",
        "Approval levels",
        [
            _clause(
                "§1.1",
                "Support agent",
                "A support agent may approve refunds of up to $500.00 per order.",
            ),
            _clause(
                "§1.2",
                "Finance manager",
                "A finance manager may approve refunds of up to $5,000.00 per order, including "
                "refunds escalated by support agents.",
            ),
            _clause(
                "§1.3",
                "Chief Financial Officer",
                "A refund above $5,000.00 requires approval by the Chief Financial Officer (CFO), "
                "after a finance manager has reviewed it.",
            ),
        ],
    ),
    _section(
        "§2",
        "Special cases",
        [
            _clause(
                "§2.1",
                "Damaged items",
                "The approval levels apply to damaged-item refunds too: a damaged-item refund above "
                "$500.00 still needs a finance manager, even when the damage is fully documented.",
            ),
            _clause(
                "§2.2",
                "Several refunds on one order",
                "Refunds on the same order are added together. When the running total for an "
                "order passes an approval level, the refund that crosses it needs approval at the "
                "higher level.",
            ),
            _clause(
                "§2.3",
                "Store credit",
                "Store credit issued instead of a card refund counts toward the approval levels in "
                "the same way as a refund of the same amount.",
            ),
        ],
    ),
]


def _doc(sections: list[PolicySection], **meta: object) -> PolicyDoc:
    return PolicyDoc(meta=DocumentMeta.model_validate(meta), sections=sections)


CORPUS: list[PolicyDoc] = [
    _doc(
        _REFUND_V3_SECTIONS,
        doc_id="refund-policy",
        title="Refund Policy",
        version="v3",
        effective_date="2026-09-01",
        is_current=True,
        allowed_roles=ALL_ROLES,
        department="customer-service",
    ),
    _doc(
        _REFUND_V2_SECTIONS,
        doc_id="refund-policy",
        title="Refund Policy",
        version="v2",
        effective_date="2025-11-01",
        is_current=False,
        allowed_roles=ALL_ROLES,
        department="customer-service",
    ),
    _doc(
        _RETURNS_SECTIONS,
        doc_id="returns-and-shipping",
        title="Returns and Shipping",
        version="v1",
        effective_date="2026-09-01",
        is_current=True,
        allowed_roles=ALL_ROLES,
        department="logistics",
    ),
    _doc(
        _PROCEDURES_SECTIONS,
        doc_id="support-refund-procedures",
        title="Support Refund Procedures",
        version="v1",
        effective_date="2026-10-01",
        is_current=True,
        allowed_roles=STAFF_ROLES,
        department="customer-service",
    ),
    _doc(
        _MATRIX_SECTIONS,
        doc_id="refund-approval-matrix",
        title="Refund Approval Matrix",
        version="v1",
        effective_date="2026-10-01",
        is_current=True,
        allowed_roles=STAFF_ROLES,
        department="finance",
    ),
    _doc(
        _FINANCE_SECTIONS,
        doc_id="finance-refund-controls",
        title="Finance Refund Controls",
        version="v1",
        effective_date="2026-07-01",
        is_current=True,
        allowed_roles=FINANCE_ROLES,
        department="finance",
    ),
]
