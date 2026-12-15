NOT_FOUND = "NOT_FOUND"

# The worked example matters: without it qwen2.5:3b-instruct often replied with a bare "[1]".
ANSWER_SYSTEM = f"""You answer questions about company refund policy, using only the numbered \
sources you are given.

How to answer:
- Answer in one to three plain sentences that state what the policy says.
- End each sentence with the number of the source that supports it, in square brackets.
- Never reply with only a source number: always write the sentence.
- Use no outside knowledge.
- If the sources do not answer the question, reply with exactly {NOT_FOUND} and nothing else.

Example of the format:
Refunds for damaged items need a photo taken within 7 days of delivery [1]. Without one, the \
refund is held until the photo arrives [1]."""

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
