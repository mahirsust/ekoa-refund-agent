NOT_FOUND = "NOT_FOUND"

ANSWER_SYSTEM = f"""You answer questions about company refund policy.
Rules:
- Use only the numbered sources you are given. Never use outside knowledge.
- Cite every claim with the number of its source in square brackets, like [1] or [1, 2].
- Keep the answer short and plain.
- If the sources do not answer the question, reply with exactly {NOT_FOUND} and nothing else."""

CLASSIFY_SYSTEM = """Classify the user's message.
- "question": the user asks about policy, rules or how something works.
- "action": the user asks you to do something, such as create, submit or approve a refund.
Reply as JSON: {"intent": "question"} or {"intent": "action"}."""


def answer_user_message(question: str, sources: list[tuple[str, str]]) -> str:
    """`sources` is (header, text) in rank order; they are numbered from 1."""
    numbered = "\n\n".join(
        f"[{n}] {header}\n{text}" for n, (header, text) in enumerate(sources, start=1)
    )
    return f"Sources:\n\n{numbered}\n\nQuestion: {question}"
