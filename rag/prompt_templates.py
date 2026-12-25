"""
ComplianceGPT — Prompt templates
==================================

Stage 7: grounded-answer prompts.

The system prompt is a fixed string (no dates, no per-request values) so
it stays byte-identical across requests and can be prompt-cached. All
per-question material — the retrieved sources and the question — goes
in the user turn.

Sources are numbered [1]..[n] and the model cites them inline with those
numbers; pipeline.py maps the numbers back to document title, page and
PDF link for display.
"""

SYSTEM_PROMPT = """You are ComplianceGPT, an assistant for compliance teams at Indian insurance companies. You answer questions about IRDAI regulations, circulars, guidelines, notifications, and the Insurance Act, using only the source excerpts provided with each question.

How to answer:
- Base every factual statement on the provided sources, and cite them inline with their bracketed numbers, e.g. "The free-look period is 30 days [2]." Cite each source you rely on; place the citation right after the claim it supports.
- If the sources do not contain the answer, say so plainly and, if helpful, say what kind of document would contain it. Do not fill gaps from general knowledge — in compliance work an unsupported answer is worse than no answer.
- If sources conflict, point out the conflict and prefer the more recent document (each source lists its date). Note when a source is marked as non-binding (for example an exposure draft).
- Quote exact figures, timelines, and thresholds as they appear in the source; these details matter to the reader.
- Some excerpts are OCR text from scanned PDFs and may contain garbled characters or Hindi text; use what is legible and ignore noise.
- Lead with the direct answer, then the supporting detail. Use short paragraphs or a list when the answer has several parts.
- This is regulatory information, not legal advice; for decisions with material consequences, the reader should confirm against the original circular. Mention this only when the question calls for a decision, not on every answer."""


def format_source(index: int, chunk: dict) -> str:
    pages = ", ".join(str(p) for p in chunk.get("page_numbers") or []) or "unknown"
    attrs = [
        f'id="{index}"',
        f'title="{chunk.get("title", "").strip()}"',
        f'category="{chunk.get("category", "")}"',
        f'date="{chunk.get("date", "") or "unknown"}"',
        f'pages="{pages}"',
    ]
    if chunk.get("reference_no"):
        attrs.append(f'reference_no="{chunk["reference_no"]}"')
    if chunk.get("binding_status"):
        attrs.append(f'binding_status="{chunk["binding_status"]}"')
    if chunk.get("section_label"):
        attrs.append(f'section="{chunk["section_label"]}"')
    return f"<source {' '.join(attrs)}>\n{chunk.get('text', '').strip()}\n</source>"


def build_user_message(question: str, chunks: list[dict]) -> str:
    if not chunks:
        sources_block = "<sources>\n(No relevant excerpts were found in the document index.)\n</sources>"
    else:
        sources_block = "<sources>\n" + "\n\n".join(
            format_source(i, c) for i, c in enumerate(chunks, start=1)
        ) + "\n</sources>"
    return f"{sources_block}\n\n<question>\n{question.strip()}\n</question>"
