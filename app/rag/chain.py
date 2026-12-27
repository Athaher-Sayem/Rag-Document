"""LCEL RAG chain: condense -> retrieve -> answer, with streaming + citations.

The answer is streamed token-by-token over SSE. Citations are derived from the
retrieved chunks themselves (each carries source, page, and verbatim text), so
every citation's quote is guaranteed to be an exact span from the indexed PDF.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator

from langchain_core.documents import Document

from app.config import get_llm
from app.memory.store import add_turn, get_history
from app.models.schemas import AnswerWithCitations, Citation
from app.rag.prompts import ANSWER_PROMPT, CONDENSE_PROMPT, format_context
from app.rag.retriever import retrieve


def _text(message) -> str:
    """The answer text of a message. Claude also sends thinking blocks, which are skipped."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") in ("text", "text_delta")
    )


def _condense_question(history: list, question: str) -> str:
    """Rewrite a follow-up into a standalone query using chat history."""
    if not history:
        return question
    chain = CONDENSE_PROMPT | get_llm()
    result = chain.invoke({"history": history, "question": question})
    return _text(result).strip() or question


logger = logging.getLogger(__name__)


def _to_citations(chunks: list[Document]) -> list[Citation]:
    """Dedupe retrieved chunks by (source, page); use chunk text as the quote."""
    seen: dict[tuple[str, int], Citation] = {}
    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = int(chunk.metadata.get("page", 0) or 0)
        key = (source, page)
        if key in seen:
            continue
        seen[key] = Citation(source=source, page=page, quote=chunk.page_content.strip())
    return list(seen.values())


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event)}\n\n"


def answer(session_id: str, message: str, source: str | None = None) -> AnswerWithCitations:
    """Synchronous (non-streaming) answer with structured citations."""
    history = get_history(session_id)
    standalone = _condense_question(history, message)
    chunks = retrieve(standalone, source=source)
    context = format_context(chunks)
    chain = ANSWER_PROMPT | get_llm()
    result = chain.invoke(
        {"context": context, "history": history, "question": message}
    )
    full_answer = _text(result)
    add_turn(session_id, message, full_answer)
    return AnswerWithCitations(answer=full_answer, citations=_to_citations(chunks))


async def answer_stream(
    session_id: str, message: str, source: str | None = None
) -> AsyncIterator[str]:
    """Stream an answer over SSE: token events, then a citations event, then done.

    The response has already started when something fails, so a failure is sent
    as an ``error`` event. Details stay in the server log.
    """
    try:
        async for event in _answer_events(session_id, message, source):
            yield event
    except Exception:  # noqa: BLE001 - every provider raises its own types
        logger.exception("Answering failed")
        yield _sse({"type": "error", "text": "The answer could not be created. Check the API key and the server log."})


async def _answer_events(session_id: str, message: str, source: str | None) -> AsyncIterator[str]:
    history = get_history(session_id)
    # These two wait for the network, so they run outside the event loop.
    standalone = await asyncio.to_thread(_condense_question, history, message)
    chunks = await asyncio.to_thread(retrieve, standalone, source=source)
    context = format_context(chunks)

    chain = ANSWER_PROMPT | get_llm()
    parts: list[str] = []
    async for event in chain.astream(
        {"context": context, "history": history, "question": message}
    ):
        token = _text(event)
        if not token:
            continue
        parts.append(token)
        yield _sse({"type": "token", "text": token})

    full_answer = "".join(parts)
    add_turn(session_id, message, full_answer)

    citations = _to_citations(chunks)
    yield _sse({"type": "citations", "citations": [c.model_dump() for c in citations]})
    yield _sse({"type": "done"})
